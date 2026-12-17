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
    tags = [f"module-{module}", cfg["topology"], cfg["dispatch"], cfg["layout"], cfg["engine"]["tag"],
            cfg["dataset"], "from-records"]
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
    jobs = load_jobs(run_dir)
    summary = flat_summary(summ) | {"record_digest": digest, "uploaded_by": "wandb_from_records"}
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
            for prefix in ("gauges", "nvml"):
                run.define_metric(f"{prefix}/*", step_metric=f"{prefix}/elapsed_s")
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
    args = ap.parse_args()
    if args.self_test:
        self_test(args.root)
        return
    sys.exit(main_upload(args))


if __name__ == "__main__":
    main()
