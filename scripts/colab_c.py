"""Run and import matched Module C cohorts. See docs/module_c_colab.md."""
import argparse
import asyncio
import gzip
import json
import math
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

import yaml
from run_suite import (DEFAULTS, VLLMServer, env_metadata, find_free_port,
                       run_one, workload_name)
from mas.topologies import call_seed

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("final_c2_layouts", "final_c3_routing")
FILES = ("config.json", "summary.json", "metrics_delta.json", "jobs.jsonl.gz",
         "calls.jsonl.gz", "nvml.csv.gz", "gauges.csv.gz")
MATCH = ("source_commit", "gpu_name", "gpu_memory_gb", "gpu_power_limit_w",
         "driver_version", "cuda_driver_version", "cuda_runtime", "python",
         "torch", "vllm", "transformers", "flashinfer")


def plan(suite, smoke=False):
    spec = yaml.safe_load((ROOT / "configs" / (suite + ".yaml")).read_text())
    engine = spec["engine"] | spec["engines"][0]
    for seed in range(1 if smoke else 3):
        # Rotate order while keeping controls close to their treatments.
        for concurrency in (1, 32):
            group = [DEFAULTS | spec["defaults"] | w for w in spec["workloads"]]
            group = [w for w in group if w["concurrency"] == concurrency]
            for w in group[seed:] + group[:seed]:
                w["seed"] = seed
                if smoke:
                    w["n_questions"] = 3
                path = Path(suite, engine["tag"], workload_name(w))
                yield path, dict(w, suite=suite, engine=engine, sampling=spec["sampling"])


def require(ok, message):
    if not ok:
        raise ValueError(message)


def signature(env):
    return {k: env[k] for k in MATCH}


def validate(folder, expected, cohort, questions, *, lab=False):
    for name in FILES:
        require((folder / name).stat().st_size > 0, f"Empty {folder / name}")
    config = json.loads((folder / "config.json").read_text())
    env = config["env"]
    require(all(config[k] == v for k, v in expected.items()) and config["n_gpus"] == 1
            and config["warmup_jobs"] == 2, f"Configuration mismatch in {folder}")
    if lab:
        env = dict(env, source_commit=env["git"]["commit"],
                   gpu_uuid=(env["hostname"], env["gpu_index"]))
        require(not env["git"]["dirty"], f"Dirty lab checkout in {folder}")
    require(signature(env) == cohort, f"Hardware, software or commit changed in {folder}")
    block = (config["suite"], config["seed"], config["concurrency"], config["n_questions"])
    require(questions.setdefault(block, env["gpu_uuid"]) == env["gpu_uuid"],
            f"Physical GPU changed within matched block {block}")
    summary = json.loads((folder / "summary.json").read_text())
    n = expected["n_questions"]
    require(summary["n_jobs"] == n and summary["n_calls"] == 18*n and not summary["n_errors"],
            f"Wrong job/call count or request errors in {folder}")
    for key in ("accuracy", "truncated_frac", "gpu_s_per_q", "gpu_s_per_q_steady",
                "jct_mean_s", "srv_prefix_hit_rate", "kv_usage_max", "srv_preemptions"):
        require(math.isfinite(summary[key]), f"Invalid {key} in {folder}")
    with gzip.open(folder / "jobs.jsonl.gz", "rt", encoding="utf-8") as fh:
        jobs = [json.loads(line) for line in fh]
    ids = {j["qid"]: j["gold"] for j in jobs}
    require(len(ids) == len(jobs) == n and questions.setdefault(n, ids) == ids,
            f"Duplicate or unmatched questions in {folder}")
    require(all(j["n_calls"] == 18 and not j["n_errors"] and type(j["correct"]) is bool
                for j in jobs) and any(j["pred"] is not None for j in jobs)
            and math.isclose(sum(j["correct"] for j in jobs)/n, summary["accuracy"]),
            f"Invalid grading in {folder}")
    remaining = {(qid, r, i) for qid in ids for r in range(3) for i in range(6)}
    with gzip.open(folder / "calls.jsonl.gz", "rt", encoding="utf-8") as fh:
        for line in fh:
            call = json.loads(line)
            key = (call["qid"], call["round"], call["agent"])
            require(key in remaining and not call["error"] and call["completion_tokens"] > 0
                    and call["seed"] == call_seed(config["seed"], key[0], key[1:]),
                    f"Unexpected, duplicate, failed or mis-seeded call {key} in {folder}")
            remaining.remove(key)
    require(not remaining, f"Missing calls in {folder}")
    for name in ("gauges.csv.gz", "nvml.csv.gz"):
        with gzip.open(folder / name, "rb") as fh:
            require(sum(1 for _ in fh) >= 2, f"No samples in {folder / name}")
    counters = json.loads((folder / "metrics_delta.json").read_text())
    queries = counters["vllm:prefix_cache_queries_total"]
    hits = counters["vllm:prefix_cache_hits_total"]
    require(queries > 0 and 0 <= hits <= queries
            and math.isclose(summary["srv_prefix_hit_rate"], hits / queries)
            and counters["vllm:num_preemptions_total"] == summary["srv_preemptions"],
            f"Cache counters do not match summary in {folder}")
    print(folder.name, "accuracy", round(summary["accuracy"], 4),
          "truncated", round(summary["truncated_frac"], 4), flush=True)


def run(args):
    from mas.monitor import NvmlSampler
    meta = env_metadata(0, str(ROOT))
    NvmlSampler(0).read()
    meta["source_commit"] = args.commit
    meta["gpu_uuid"] = subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-gpu=uuid", "--format=csv,noheader"], text=True).strip()
    cohort = signature(meta)
    print(cohort, flush=True)
    questions = {}
    # Reject incompatible prior sessions even when resuming just one suite.
    for saved in (args.root / "runs").glob("*/*/*/config.json"):
        previous = json.loads(saved.read_text())["env"]
        require(signature(previous) == cohort, f"Runtime mismatch with {saved}")
    for suite in SUITES:
        if args.suite and args.suite != suite:
            continue
        todo = []
        for smoke in (True, False):
            if args.smoke_only and not smoke:
                continue
            for path, config in plan(suite, smoke):
                dest = args.root / ("smoke" if smoke else "runs") / path
                if dest.exists():
                    validate(dest, config, cohort, questions)
                else:
                    todo.append((dest, config))
        for _, config in todo:
            block = (suite, config["seed"], config["concurrency"], config["n_questions"])
            require(questions.get(block, meta["gpu_uuid"]) == meta["gpu_uuid"],
                    f"Move the incomplete block {block} out of this campaign before resuming.")
        if not todo:
            continue
        log = Path("/content") / (suite + ".log")
        print("Server log", log, flush=True)
        server = VLLMServer(todo[0][1]["engine"], 0, find_free_port(28100), str(log))
        try:
            server.start()
            for dest, config in todo:
                print("Running", dest.name, flush=True)
                w = {k: v for k, v in config.items() if k not in ("suite", "sampling", "engine")}
                with tempfile.TemporaryDirectory() as tmp:
                    local = Path(tmp) / dest.name
                    asyncio.run(run_one(server, config["engine"], w, config["sampling"],
                                        str(local), meta, suite, False, 0))
                    validate(local, config, cohort, questions)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    stage = Path(tempfile.mkdtemp(prefix=".partial-", dir=dest.parent))
                    for name in FILES:
                        shutil.copyfile(local / name, stage / name)
                    stage.rename(dest)
        finally:
            server.stop()


def check(root, commit):
    cohort, questions = None, {}
    for suite in SUITES:
        for path, config in plan(suite):
            folder = root / path
            if cohort is None:
                cohort = signature(json.loads((folder / "config.json").read_text())["env"])
                require(cohort["source_commit"] == commit, "Unexpected source commit")
                print(cohort)
            validate(folder, config, cohort, questions)


def members():
    for suite in SUITES:
        for path, _ in plan(suite):
            for name in FILES:
                yield path / name


def pack(root, commit):
    check(root / "runs", commit)
    target = root / "module_c_results.zip"
    stage = target.with_suffix(".partial")
    with zipfile.ZipFile(stage, "w") as z:
        for p in members():
            z.write(root / "runs" / p, p.as_posix())
    stage.replace(target)
    print(target, target.stat().st_size, "bytes")


def restore(archive, commit):
    target = ROOT / "results/runs"
    require(not any((target / s).exists() for s in SUITES), "Refusing to overwrite existing suites")
    with tempfile.TemporaryDirectory(dir=target) as tmp:
        stage = Path(tmp)
        with zipfile.ZipFile(archive) as z:
            names = sorted(p.as_posix() for p in members())
            require(sorted(z.namelist()) == names, "Unexpected archive contents")
            require(sum(i.file_size for i in z.infolist()) < 4*1024**3, "Archive too large")
            for name in names:
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                with z.open(name) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)
        check(stage, commit)
        for suite in SUITES:
            (stage / suite).rename(target / suite)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "pack", "import"))
    parser.add_argument("root", type=Path, help="Drive folder or downloaded results ZIP")
    parser.add_argument("--commit", required=True)
    parser.add_argument("--suite", choices=SUITES)
    parser.add_argument("--smoke-only", action="store_true")
    args = parser.parse_args()
    if args.action == "run":
        run(args)
    elif args.action == "pack":
        pack(args.root, args.commit)
    else:
        restore(args.root, args.commit)
