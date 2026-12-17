#!/usr/bin/env python
"""Upload run records from results/runs to Weights & Biases, idempotently.

scripts/run_suite.py logs each run to W&B while it runs. This script rebuilds a
W&B run from the run directory alone, for runs that were never uploaded (GCP L4
runs, runs made with --no-wandb, offline runs that were lost) or to fill a new
project from the records committed to the repository.

Idempotence: every run directory gets a fixed run id derived from its path
(results/runs/<suite>/<engine>/<workload>), and the run's summary stores a
digest of config.json, summary.json and jobs.jsonl.gz. On a second invocation a
run whose digest matches is skipped; a run whose records changed is resumed and
only its config and summary are rewritten (time series and the jobs table are
logged once, when the run is created, so they are never duplicated). With
--skip-named-existing (default), a run that run_suite.py already logged under
the same group (suite) and name (<engine>/<workload>) is also skipped, so
records are not duplicated in the team project.

Logged per run: config (as run_suite.py, plus the record path and digest),
scalar summary (plus per-round token means flattened as per_round/<r>/<key>),
time series of vLLM gauges (gauges/*) and NVML samples (nvml/*), downsampled to
--series-hz and plotted against <prefix>/elapsed_s, and a "jobs" table.

    python scripts/wandb_from_records.py --dry-run                    # no W&B needed
    wandb login                                                       # once, own API key
    python scripts/wandb_from_records.py --entity <entity> --project <project> [--suites ...]
    python scripts/wandb_from_records.py --self-test                  # fake W&B module, asserts

Team project: every run is tagged with the module that owns its suite
(module-A ... module-E, or module-midterm), and config.module holds the same
value. Suites are mapped in MODULE_OF_SUITE; an upload stops if a suite is not
mapped, because tags are written only when a run is created. Records on a branch
that is not checked out can be uploaded from an export of that branch:

    git archive origin/<branch> results/runs | tar -x -C <dir>
    python scripts/wandb_from_records.py --root <dir>/results/runs --entity <entity>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_records import REPO, RUNS, find_runs, load_jobs, load_json, load_nvml  # noqa: E402

GAUGE_FILE = "gauges.csv.gz"
# Team module that owns each final suite. Add a suite here before its first upload.
MODULE_OF_SUITE = {
    "final_openloop": "B", "final_openloop_smoke": "B",
    "final_c2_layouts": "C", "final_c3_routing": "C",
    "final_t1_scaling": "E", "final_e2_quorum": "E",
    "final_t3_profile": "D", "final_t3_l4_fp8": "D", "final_t3_l4_latency": "D", "final_t3_l4_throughput": "D",
}
NVML_COLS = ("t", "power_w", "util_gpu", "util_mem", "mem_used_gb", "energy_j", "sm_clock_mhz")


# ------------------------------------------------------------------ payload
# Tags that say which optimizations a run has on, so baseline and optimized runs
# are easy to filter and compare. Baseline = sequential dispatch, per-agent
# prompt layout, vLLM's default attention backend and a BF16 KV cache.
COMPARISON_TAGS = ("baseline", "optimized", "opt-T1-dispatch", "opt-T2-layout",
                   "opt-T3-flashinfer", "opt-T3-fp8-kv")


LAYOUTS = ("baseline", "shared", "shared_revision", "shared_revision_concise")


def run_tags(old: list[str], cfg: dict) -> list[str]:
    """Old tags with the layout written as layout-<name> (a bare "baseline" layout tag would
    clash with the comparison tag) and the comparison tags recomputed from the config."""
    keep = [t for t in old if t not in COMPARISON_TAGS and t not in LAYOUTS]
    if cfg.get("layout"):
        keep.append(f"layout-{cfg['layout']}")
    return sorted(set(keep + comparison_tags(cfg)))


def comparison_tags(cfg: dict) -> list[str]:
    eng = cfg.get("engine") or {}
    on = []
    if cfg.get("dispatch") not in (None, "sequential"):
        on.append("opt-T1-dispatch")
    if cfg.get("layout") not in (None, "baseline"):
        on.append("opt-T2-layout")
    if eng.get("attention_backend") == "FLASHINFER":
        on.append("opt-T3-flashinfer")
    if str(eng.get("kv_cache_dtype") or "").startswith("fp8"):
        on.append("opt-T3-fp8-kv")
    return (["optimized"] if on else ["baseline"]) + on


def module_of(suite: str) -> str | None:
    if suite in MODULE_OF_SUITE:
        return MODULE_OF_SUITE[suite]
    if suite.startswith("midterm_") or suite == "smoke":
        return "midterm"
    return None


def run_identity(run_dir: str, root: str, namespace: str = "") -> dict:
    rel = os.path.relpath(run_dir, root).replace(os.sep, "/")
    suite, engine, workload = rel.split("/")
    h = hashlib.sha1((namespace + rel).encode()).hexdigest()[:16]
    return {"rel": rel, "suite": suite, "engine": engine, "workload": workload,
            "id": f"rec-{h}", "name": f"{engine}/{workload}", "group": suite}


def record_digest(run_dir: str) -> str:
    h = hashlib.sha1()
    for f in ("config.json", "summary.json", "jobs.jsonl.gz"):
        p = os.path.join(run_dir, f)
        if os.path.exists(p):
            with open(p, "rb") as fh:
                h.update(f.encode())
                h.update(fh.read())
    return h.hexdigest()[:20]


def read_csv_gz(path: str) -> tuple[list[str], list[list[float]]]:
    import csv
    import gzip

    if not os.path.exists(path):
        return [], []
    with gzip.open(path, "rt") as f:
        r = csv.reader(f)
        cols = next(r, [])
        rows = []
        for row in r:
            try:
                rows.append([float(x) if x != "" else float("nan") for x in row])
            except ValueError:
                continue
        return cols, rows


def downsample(rows: list[list[float]], hz: float) -> list[list[float]]:
    if not rows or hz <= 0:
        return rows
    out, nxt = [], rows[0][0]
    for r in rows:
        if r[0] >= nxt:
            out.append(r)
            nxt = r[0] + 1.0 / hz
    return out


def flat_summary(s: dict) -> dict:
    out = {k: v for k, v in s.items() if isinstance(v, (int, float, str, bool))}
    for r, d in (s.get("per_round") or {}).items():
        for k, v in d.items():
            out[f"per_round/{r}/{k}"] = v
    return out


CURVES_VERSION = 1


def curve_series(run_dir: str, gauge_rows: list[list[float]], gauge_cols: list[str]) -> list[dict]:
    """Per-run curves derived from the record.

    progress/*: one row per completed question in completion order, with the
    running accuracy (the inference counterpart of a validation curve), the
    question's completion time and the cumulative throughput.
    throughput/*: server prompt and generation tokens per second, from the
    differences of vLLM's cumulative counters between gauge samples."""
    out = []
    jobs = sorted((j for j in load_jobs(run_dir) if j.get("t_end")), key=lambda j: j["t_end"])
    if jobs:
        t0 = min(j["t_start"] for j in jobs)
        correct = 0
        for i, j in enumerate(jobs, 1):
            correct += bool(j.get("correct"))
            el = j["t_end"] - t0
            out.append({"progress/questions_done": i, "progress/elapsed_s": el,
                        "progress/accuracy": correct / i, "progress/jct_s": j.get("jct"),
                        "progress/questions_per_min": 60.0 * i / el if el > 0 else None})
    if gauge_rows and "prompt_tokens" in gauge_cols and "generation_tokens" in gauge_cols:
        it, ip, ig = gauge_cols.index("t"), gauge_cols.index("prompt_tokens"), gauge_cols.index("generation_tokens")
        g0 = gauge_rows[0][it]
        for a, b in zip(gauge_rows, gauge_rows[1:]):
            dt = b[it] - a[it]
            if dt <= 0:
                continue
            out.append({"throughput/elapsed_s": b[it] - g0,
                        "throughput/prompt_tok_per_s": max(0.0, (b[ip] - a[ip]) / dt),
                        "throughput/generation_tok_per_s": max(0.0, (b[ig] - a[ig]) / dt)})
    return out


def define_series_metrics(run) -> None:
    for prefix, step in (("gauges", "elapsed_s"), ("nvml", "elapsed_s"), ("throughput", "elapsed_s"),
                         ("progress", "questions_done")):
        run.define_metric(f"{prefix}/*", step_metric=f"{prefix}/{step}")


def build_payload(run_dir: str, root: str, series_hz: float, namespace: str = "") -> dict:
    ident = run_identity(run_dir, root, namespace)
    cfg = load_json(os.path.join(run_dir, "config.json"))
    summ = load_json(os.path.join(run_dir, "summary.json"))
    digest = record_digest(run_dir)
    env = cfg.get("env", {})
    config = {k: v for k, v in cfg.items() if k != "env"} | {"env": env, "record_dir": f"results/runs/{ident['rel']}",
                                                             "record_digest": digest}
    module = module_of(ident["suite"]) or "unassigned"
    config["module"] = module
    tags = [f"module-{module}", cfg["topology"], cfg["dispatch"], f"layout-{cfg['layout']}", cfg["engine"]["tag"],
            cfg["dataset"], "from-records"] + comparison_tags(cfg)
    if cfg.get("arrival_rate"):
        tags.append("open-loop")
    gcols, grows = read_csv_gz(os.path.join(run_dir, GAUGE_FILE))
    nrows = load_nvml(run_dir)
    series = []
    for prefix, cols, rows in (("gauges", gcols, downsample(grows, series_hz)),
                               ("nvml", list(NVML_COLS), downsample(nrows, series_hz))):
        if not rows:
            continue
        t0 = rows[0][0]
        for r in rows:
            series.append({f"{prefix}/{c}": v for c, v in zip(cols, r)} | {f"{prefix}/elapsed_s": r[0] - t0})
    series += curve_series(run_dir, downsample(grows, series_hz), gcols)
    jobs = load_jobs(run_dir)
    summary = flat_summary(summ) | {"record_digest": digest, "uploaded_by": "wandb_from_records",
                                    "curves_version": CURVES_VERSION}
    return {**ident, "config": config, "summary": summary, "tags": tags, "digest": digest,
            "series": series, "jobs": jobs}


# ------------------------------------------------------------------ upload
def private_settings(wandb) -> dict:
    """Do not record the uploading machine (host, user email, local paths) or its system metrics:
    the project is readable by course staff, and the run's own config already holds the GPU node."""
    if not hasattr(wandb, "Settings"):
        return {}
    return {"settings": wandb.Settings(x_disable_meta=True, x_disable_stats=True, save_code=False)}


def lookup(api, path: str):
    """The W&B run at entity/project/id, or None if it does not exist (or cannot be read)."""
    try:
        return api.run(path)
    except Exception:  # CommError / ValueError for a missing run; resume handles the rest
        return None


def named_elsewhere(api, project_path: str, p: dict) -> str | None:
    """Id of a run with the same group and name that this script did not create."""
    try:
        for r in api.runs(project_path, filters={"display_name": p["name"], "group": p["group"]}):
            if r.id != p["id"]:
                return r.id
    except Exception:
        return None
    return None


def upload(p: dict, wandb, api, entity: str | None, project: str, wandb_dir: str, skip_named: bool) -> str:
    project_path = f"{entity}/{project}" if entity else project
    existing = lookup(api, f"{project_path}/{p['id']}") if api else None
    if existing is not None and existing.summary.get("record_digest") == p["digest"]:
        return "skip (up to date)"
    if existing is None and skip_named and api:
        other = named_elsewhere(api, project_path, p)
        if other:
            return f"skip (already logged by run_suite.py as {other})"
    run = wandb.init(entity=entity, project=project, id=p["id"], resume="allow", name=p["name"], group=p["group"],
                     job_type="benchmark", tags=p["tags"], config=p["config"], dir=wandb_dir,
                     **private_settings(wandb))
    try:
        resumed = bool(getattr(run, "resumed", False)) or existing is not None
        if resumed:
            run.config.update(p["config"], allow_val_change=True)
        else:
            define_series_metrics(run)
            for row in p["series"]:
                run.log(row)
            if p["jobs"]:
                cols = list(p["jobs"][0].keys())

                def cell(v):
                    return json.dumps(v) if isinstance(v, (list, dict)) or v is None else v
                run.log({"jobs": wandb.Table(columns=cols, data=[[cell(j.get(c)) for c in cols] for j in p["jobs"]])})
        run.summary.update(p["summary"])
    finally:
        run.finish()
    return "updated config/summary (existing run)" if resumed else f"created ({len(p['series'])} series rows)"


def main_upload(args) -> int:
    dirs = find_runs(args.root, suites=args.suites, exclude_suites=args.exclude_suites)
    if args.limit:
        dirs = dirs[:args.limit]
    if not dirs:
        print("no run records found")
        return 1
    unmapped = sorted({run_identity(d, args.root)["suite"] for d in dirs} - {
        run_identity(d, args.root)["suite"] for d in dirs if module_of(run_identity(d, args.root)["suite"])})
    if unmapped:
        print(f"suites without a module (add them to MODULE_OF_SUITE): {', '.join(unmapped)}")
        if not args.dry_run:
            return 2
    if args.dry_run:
        n_series = 0
        ids = set()
        for d in dirs:
            p = build_payload(d, args.root, args.series_hz, args.id_namespace)
            assert p["id"] not in ids, p["rel"]
            ids.add(p["id"])
            n_series += len(p["series"])
            if args.verbose:
                print(f"{p['id']}  group={p['group']}  name={p['name']}  series={len(p['series'])}  "
                      f"jobs={len(p['jobs'])}  digest={p['digest']}")
        again = {run_identity(d, args.root, args.id_namespace)["id"] for d in dirs}
        per_module: dict[str, int] = {}
        for d in dirs:
            m = module_of(run_identity(d, args.root)["suite"]) or "unassigned"
            per_module[m] = per_module.get(m, 0) + 1
        print("runs per module:", ", ".join(f"{k} {v}" for k, v in sorted(per_module.items())))
        print(f"dry run: {len(dirs)} runs, {len(ids)} distinct ids (stable on rerun: {again == ids}), "
              f"{n_series} series rows at {args.series_hz} Hz, target "
              f"{args.entity or '<default entity>'}/{args.project}")
        return 0
    import wandb

    api = wandb.Api()
    counts: dict[str, int] = {}
    for k, d in enumerate(dirs, 1):
        p = build_payload(d, args.root, args.series_hz, args.id_namespace)
        status = upload(p, wandb, api, args.entity, args.project, args.wandb_dir, args.skip_named_existing)
        counts[status.split(" (")[0]] = counts.get(status.split(" (")[0], 0) + 1
        print(f"[{k}/{len(dirs)}] {p['group']}/{p['name']}: {status}", flush=True)
    print("done:", ", ".join(f"{v} {k}" for k, v in counts.items()))
    return 0


# ------------------------------------------------------------------ self-test (fake W&B)
def fake_wandb():
    """Minimal stand-in for the parts of the wandb API this script uses."""
    store: dict[str, dict] = {}
    calls = {"init": 0, "log": 0}

    class Summary(dict):
        pass

    class Config(dict):
        def update(self, d, allow_val_change=False):
            super().update(d)

    class Run:
        def __init__(self, path, rec, resumed):
            self.id = path.rsplit("/", 1)[-1]
            self.rec, self.resumed = rec, resumed
            self.summary, self.config = rec["summary"], rec["config"]

        def define_metric(self, *a, **k):
            pass

        def log(self, row):
            calls["log"] += 1
            self.rec["history"].append(row)

        def finish(self):
            pass

    def init(entity=None, project=None, id=None, resume=None, name=None, group=None, config=None, **kw):
        calls["init"] += 1
        path = f"{entity}/{project}/{id}"
        resumed = path in store
        if not resumed:
            store[path] = {"summary": Summary(), "config": Config(config or {}), "history": [], "name": name,
                           "group": group, "id": id}
        return Run(path, store[path], resumed)

    class Api:
        def run(self, path):
            if path not in store:
                raise ValueError(f"Could not find run {path}")
            return types.SimpleNamespace(id=store[path]["id"], summary=store[path]["summary"])

        def runs(self, project_path, filters=None):
            return [types.SimpleNamespace(id=r["id"]) for p, r in store.items()
                    if p.startswith(project_path + "/") and r["name"] == filters["display_name"]
                    and r["group"] == filters["group"]]

    mod = types.SimpleNamespace(init=init, Api=Api, Table=lambda columns, data: ("table", len(data)))
    return mod, store, calls


def main_add_curves(args) -> int:
    """Add the progress and throughput curves and the comparison tags to runs already in the project.

    Each record is matched to its W&B run by id, or by group and name for runs
    logged directly by run_suite.py. A run whose summary already has the
    current curves_version is skipped, so the pass can be rerun or sharded."""
    import wandb
    api = wandb.Api(timeout=120)
    path = f"{args.entity}/{args.project}" if args.entity else args.project
    dirs = find_runs(args.root, suites=args.suites, exclude_suites=args.exclude_suites)
    k, n = (int(x) for x in args.shard.split("/"))
    dirs = [d for i, d in enumerate(dirs) if i % n == k]
    index = {}
    if args.index_cache and os.path.exists(args.index_cache):
        with open(args.index_cache) as f:
            index = {tuple(k.split("\t")) if "\t" in k else k: v for k, v in json.load(f).items()}
    else:
        for r in api.runs(path, per_page=200):
            index[(r.group, r.name)] = r.id
            index[r.id] = r.id
        if args.index_cache:
            with open(args.index_cache, "w") as f:
                json.dump({"\t".join(k) if isinstance(k, tuple) else k: v for k, v in index.items()}, f)
    done = added = missing = 0
    for d in dirs:
        ident = run_identity(d, args.root, args.id_namespace)
        rid = index.get(ident["id"]) or index.get((ident["group"], ident["name"]))
        if rid is None:
            missing += 1
            print("no W&B run for", ident["rel"])
            continue
        old = lookup(api, f"{path}/{rid}")
        if old is not None and (old.summary.get("curves_version") or 0) >= CURVES_VERSION:
            done += 1
            continue
        gcols, grows = read_csv_gz(os.path.join(d, GAUGE_FILE))
        rows = curve_series(d, downsample(grows, args.series_hz), gcols)
        cfg = load_json(os.path.join(d, "config.json"))
        if args.dry_run:
            added += 1
            continue
        run = wandb.init(entity=args.entity, project=args.project, id=rid, resume="must", dir=args.wandb_dir,
                         **private_settings(wandb))
        try:
            define_series_metrics(run)
            for row in rows:
                run.log(row)
            run.tags = tuple(run_tags(list(old.tags) if old is not None else [], cfg))
            run.summary["curves_version"] = CURVES_VERSION
        finally:
            run.finish()
        added += 1
        print(f"curves added: {ident['rel']} ({len(rows)} rows)", flush=True)
    print(f"add-curves shard {args.shard}: {added} {'to add' if args.dry_run else 'added'}, "
          f"{done} already done, {missing} without a W&B run")
    return 1 if missing else 0


def main_retag(args) -> int:
    """Set the layout and comparison tags on every run already in the project, from its own config.

    Tags are written only when a run is created, so runs uploaded before the
    comparison tags existed (and runs logged directly by run_suite.py) get
    them here. Other tags are left as they are."""
    import wandb
    api = wandb.Api(timeout=120)
    path = f"{args.entity}/{args.project}" if args.entity else args.project
    changed = same = 0
    for run in api.runs(path, per_page=200):
        tags = run_tags(list(run.tags), dict(run.config))
        if sorted(tags) == sorted(run.tags):
            same += 1
            continue
        changed += 1
        if not args.dry_run:
            run.tags = tags
            run.update()
        if args.verbose:
            print(run.id, tags)
    print(f"retag: {changed} {'would change' if args.dry_run else 'updated'}, {same} already tagged")
    return 0


def self_test(root: str) -> None:
    dirs = find_runs(root, suites=["midterm_latency"])[:3]
    assert len(dirs) == 3
    wb, store, calls = fake_wandb()
    api = wb.Api()
    tmp = tempfile.mkdtemp(prefix="wandb_selftest_")
    first = [upload(build_payload(d, root, 1.0), wb, api, "ent", "proj", tmp, True) for d in dirs]
    assert all(s.startswith("created") for s in first), first
    assert all(r["config"]["module"] == "midterm" for r in store.values())
    assert module_of("final_openloop") == "B" and module_of("final_e2_quorum") == "E"
    assert module_of("midterm_fp8kv") == "midterm" and module_of("final_unknown") is None
    logs_after_first = calls["log"]
    second = [upload(build_payload(d, root, 1.0), wb, api, "ent", "proj", tmp, True) for d in dirs]
    assert all(s == "skip (up to date)" for s in second), second
    assert calls["log"] == logs_after_first and len(store) == 3
    # records changed after the first upload: config/summary rewritten, history not duplicated
    p = build_payload(dirs[0], root, 1.0)
    p["digest"] = p["summary"]["record_digest"] = "changed"
    assert upload(p, wb, api, "ent", "proj", tmp, True).startswith("updated")
    assert calls["log"] == logs_after_first and store[f"ent/proj/{p['id']}"]["summary"]["record_digest"] == "changed"
    # a run that run_suite.py logged under the same group and name is not duplicated
    q = build_payload(dirs[1], root, 1.0, namespace="other")
    store["ent/proj/abc123"] = {"summary": {}, "config": {}, "history": [], "name": q["name"], "group": q["group"],
                                "id": "abc123"}
    st = upload(q, wb, api, "ent", "proj", tmp, True)
    assert st.startswith("skip (already logged by run_suite.py"), st
    # ids are stable and unique
    ids = [run_identity(d, root)["id"] for d in find_runs(root)]
    assert len(ids) == len(set(ids)) and ids == [run_identity(d, root)["id"] for d in find_runs(root)]
    print(f"self-test passed: 3 runs created ({logs_after_first} log calls), rerun skipped all 3 with no new "
          f"log calls, changed records updated config/summary only, run_suite duplicate skipped, "
          f"{len(ids)} stable distinct ids")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--entity", default=None, help="W&B entity (user or team); default: your default entity")
    ap.add_argument("--project", default="tokens-are-not-time")
    ap.add_argument("--root", default=RUNS)
    ap.add_argument("--suites", nargs="*", default=None)
    ap.add_argument("--exclude-suites", nargs="*", default=[])
    ap.add_argument("--series-hz", type=float, default=1.0, help="downsample gauges and NVML to this rate")
    ap.add_argument("--skip-named-existing", action=argparse.BooleanOptionalAction, default=True,
                    help="skip a run if a run with the same group and name already exists (default: on)")
    ap.add_argument("--id-namespace", default="",
                    help="change only if the fixed ids must be replaced (W&B may refuse ids of deleted runs)")
    ap.add_argument("--wandb-dir", default=os.path.join(REPO, "results", "wandb"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true", help="build every payload, upload nothing")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--add-curves", action="store_true",
                    help="add progress/throughput curves and comparison tags to runs already in the project")
    ap.add_argument("--index-cache", default=None, help="JSON file caching the W&B run index (listing is slow)")
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th record starting at k")
    ap.add_argument("--retag", action="store_true",
                    help="only set the baseline/optimized comparison tags on runs already in the project")
    args = ap.parse_args()
    if args.self_test:
        self_test(args.root)
        return
    if args.add_curves:
        sys.exit(main_add_curves(args))
    if args.retag:
        sys.exit(main_retag(args))
    sys.exit(main_upload(args))


if __name__ == "__main__":
    main()
