#!/usr/bin/env python
"""Run a suite of MAS workloads against one or more vLLM engine configurations.

Each engine config starts a fresh vLLM server on the chosen GPU; every workload
then runs warm-up jobs (discarded), resets the prefix cache, and runs the
measured jobs while sampling NVML and vLLM metrics.

    python scripts/run_suite.py configs/midterm_latency.yaml --gpu 2
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import json
import math
import os
import socket
import sys
import time

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from mas.client import ChatClient  # noqa: E402
from mas.data import load_questions  # noqa: E402
from mas.driver import run_workload  # noqa: E402
from mas.monitor import GaugeSampler, NvmlSampler, parse_prometheus  # noqa: E402
from mas.quorum import validate_quorum  # noqa: E402
from mas.server import VLLMServer, find_free_port  # noqa: E402
from mas.summarize import summarize  # noqa: E402
from mas.topologies import build_topology  # noqa: E402
from mas.tracking import WandbRun, env_metadata, write_csv_gz, write_json, write_jsonl_gz  # noqa: E402

DEFAULTS = {
    "dataset": "gsm8k", "n_questions": 30, "subset_seed": 0, "seed": 0,
    "topology": "dense_mad", "n_agents": 6, "rounds": 3, "layout": "baseline",
    "routing": "ring", "degree": 2, "dispatch": "sequential", "concurrency": 1,
    "arrival_rate": None, "warmup_requests": 20, "profile": False,
}


def workload_name(w: dict) -> str:
    load = f"rate{w['arrival_rate']}" if w.get("arrival_rate") else f"C{w['concurrency']}"
    name = (f"{w['dataset']}-{w['topology']}-N{w['n_agents']}R{w['rounds']}-{w['dispatch']}-"
            f"{w['layout']}-{load}-q{w['n_questions']}-s{w['seed']}")
    if w["topology"] == "sparse_mad" and w.get("routing") != "ring":
        name += f"-{w['routing']}"
    if w["dispatch"] == "quorum":
        name += f"-k{w['quorum_k']}"
    return name


def claim(run_dir: str) -> bool:
    """Atomically claim a workload so that several GPUs can share one suite.
    A lock whose owner process is gone (same host) is treated as stale."""
    os.makedirs(run_dir, exist_ok=True)
    lock = os.path.join(run_dir, ".lock")
    host = socket.gethostname()
    for _ in range(2):
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{host} {os.getpid()} {time.time()}".encode())
            os.close(fd)
            return True
        except FileExistsError:
            try:
                owner_host, pid, _ = open(lock).read().split()
                if owner_host == host and not os.path.exists(f"/proc/{pid}"):
                    os.remove(lock)  # stale
                    continue
            except (OSError, ValueError):
                pass
            return False
    return False


def release(run_dir: str) -> None:
    try:
        os.remove(os.path.join(run_dir, ".lock"))
    except FileNotFoundError:
        pass


def is_done(run_dir: str) -> bool:
    return os.path.exists(os.path.join(run_dir, "summary.json"))


def calls_per_job(w: dict) -> int:
    n, r = w["n_agents"], w["rounds"]
    return {"sc": n, "dense_mad": n * r, "sparse_mad": n * r, "moa": n * (r - 1) + 1}[w["topology"]]


async def run_one(server: VLLMServer, engine: dict, w: dict, sampling: dict, run_dir: str,
                  meta: dict, suite: str, use_wandb: bool, gpu: int) -> dict:
    topo = build_topology(w["topology"], w["n_agents"], w["rounds"], w["layout"], w["routing"], w["degree"])
    questions = load_questions(w["dataset"], w["n_questions"], w["subset_seed"])
    n_warm = max(1, math.ceil(w["warmup_requests"] / calls_per_job(w)))
    warm_q = load_questions(w["dataset"], n_warm, w["subset_seed"], offset=1000)
    model_name = engine.get("served_model_name") or engine["model"]
    apc = engine.get("enable_prefix_caching", True)

    async with ChatClient(server.base_url, model_name, sampling) as client:
        await run_workload(client, topo, warm_q, w["dispatch"], w["seed"] + 999,
                           concurrency=min(w["concurrency"] or 1, n_warm), tag="warmup",
                           quorum_k=w.get("quorum_k"))
        if apc:
            server.reset_prefix_cache()
        time.sleep(1.0)
        m_before = parse_prometheus(server.metrics())
        nv = NvmlSampler(gpu)
        gs = GaugeSampler(server.base_url + "/metrics")
        nv.start()
        gs.start()
        if w.get("profile"):
            server.post("/start_profile")
        done = [0]

        def progress(res):
            done[0] += 1
            if done[0] % max(1, len(questions) // 10) == 0 or done[0] == len(questions):
                print(f"    {done[0]}/{len(questions)} jobs", flush=True)

        try:
            jobs, calls = await run_workload(client, topo, questions, w["dispatch"], w["seed"],
                                             concurrency=w["concurrency"], arrival_rate=w.get("arrival_rate"),
                                             tag="job", progress=progress, quorum_k=w.get("quorum_k"))
            if w.get("profile"):
                server.post("/stop_profile")
            time.sleep(1.0)
        finally:
            nv.stop()
            gs.stop()
        m_after = parse_prometheus(server.metrics())

    cfg = {**w, "engine": engine, "sampling": sampling, "suite": suite, "env": meta,
           "warmup_jobs": n_warm, "n_gpus": 1}
    summary = summarize(cfg, jobs, calls, nv.samples, gs.samples, m_before, m_after)

    os.makedirs(run_dir, exist_ok=True)
    write_json(os.path.join(run_dir, "config.json"), cfg)
    write_json(os.path.join(run_dir, "summary.json"), summary)
    write_jsonl_gz(os.path.join(run_dir, "calls.jsonl.gz"), [c.row(with_text=True) for c in calls])
    write_jsonl_gz(os.path.join(run_dir, "jobs.jsonl.gz"), [j.row() for j in jobs])
    write_csv_gz(os.path.join(run_dir, "nvml.csv.gz"), NvmlSampler.COLS, nv.samples)
    write_csv_gz(os.path.join(run_dir, "gauges.csv.gz"), GaugeSampler.COLS, gs.samples)
    write_json(os.path.join(run_dir, "metrics_delta.json"),
               {k: m_after.get(k, 0.0) - m_before.get(k, 0.0) for k in m_after if k.startswith("vllm:")})

    wb = WandbRun(use_wandb, project="tokens-are-not-time", group=suite,
                  name=f"{engine['tag']}/{workload_name(w)}", root=os.path.join(REPO, "results", "wandb"),
                  config={k: v for k, v in cfg.items() if k != "env"} | {"env": meta},
                  tags=[w["topology"], w["dispatch"], w["layout"], engine["tag"], w["dataset"]])
    wb.log_series("gauges", GaugeSampler.COLS, gs.samples)
    wb.log_table("jobs", [j.row() for j in jobs])
    wb.finish(summary)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("suite")
    ap.add_argument("--gpu", type=int, required=True)
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--engines", nargs="*", help="only run these engine tags")
    ap.add_argument("--only", nargs="*", help="only run workloads whose name contains one of these strings")
    ap.add_argument("--n-questions", type=int, default=None, help="override n_questions")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "runs"))
    ap.add_argument("--no-wandb", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--nsys-output", default=None, help="launch the server under nsys (CUDA profiler range)")
    args = ap.parse_args()

    with open(args.suite, encoding="utf-8") as handle:
        spec = yaml.safe_load(handle)
    suite = spec["suite"]
    base_engine = spec["engine"]
    sampling = spec["sampling"]
    meta = env_metadata(args.gpu, REPO)
    print(f"[{suite}] GPU {args.gpu}: {meta['gpu_name']}  vllm {meta['vllm']}  torch {meta['torch']}", flush=True)

    for eng in spec.get("engines", [{"tag": "default"}]):
        engine = {**base_engine, **eng}
        if args.engines and engine["tag"] not in args.engines:
            continue
        workloads = []
        for wl in spec["workloads"]:
            w = {**DEFAULTS, **spec.get("defaults", {}), **wl}
            validate_quorum(w["topology"], w["n_agents"], w["rounds"], w["dispatch"], w.get("quorum_k"))
            if args.n_questions:
                w["n_questions"] = args.n_questions
            if args.only and not any(s in workload_name(w) for s in args.only):
                continue
            workloads.append(w)
        if not workloads:
            continue
        engine_dir = os.path.join(args.out, suite, engine["tag"])
        os.makedirs(engine_dir, exist_ok=True)
        # One item per (workload, repetition); repetition k uses seed + k.
        items = []
        for w in workloads:
            for rep in range(args.repeat):
                wr = copy.deepcopy(w)
                if args.repeat > 1:
                    wr["seed"] = w["seed"] + rep
                items.append(wr)
        pending = [wr for wr in items
                   if not (args.skip_existing and is_done(os.path.join(engine_dir, workload_name(wr))))
                   and not os.path.exists(os.path.join(engine_dir, workload_name(wr), ".lock"))]
        if not pending:
            print(f"[{suite}/{engine['tag']}] nothing left to run", flush=True)
            continue
        nsys = {"output": args.nsys_output} if args.nsys_output else None
        if nsys:
            engine = {**engine, "profiler_config": {"profiler": "cuda"}}
        # Shared machines: other users' servers may hold nearby ports, so pick a free one per server.
        port = args.port or find_free_port(28100 + 10 * args.gpu)
        server = VLLMServer(engine, args.gpu, port, os.path.join(engine_dir, "server.log"), nsys=nsys)
        print(f"[{suite}/{engine['tag']}] starting vLLM on GPU {args.gpu} port {port}", flush=True)
        server.start()
        print(f"[{suite}/{engine['tag']}] ready after {server.startup_s:.0f}s", flush=True)
        try:
            for wr in items:
                name = workload_name(wr)
                run_dir = os.path.join(engine_dir, name)
                if args.skip_existing and is_done(run_dir):
                    print(f"  skip {name}", flush=True)
                    continue
                if not claim(run_dir):
                    print(f"  skip {name} (claimed by another worker)", flush=True)
                    continue
                print(f"  run {name}", flush=True)
                t0 = time.time()
                try:
                    s = asyncio.run(run_one(server, engine, wr, sampling, run_dir, meta, suite,
                                            not args.no_wandb, args.gpu))
                finally:
                    release(run_dir)
                print(f"  done {name} in {time.time() - t0:.0f}s: acc={s['accuracy']:.3f} "
                      f"gpu_s/q={s['gpu_s_per_q']:.2f} jct={s['jct_mean_s']:.2f}s "
                      f"tok/q={s['total_tok_per_q']:.0f} hit={s['srv_prefix_hit_rate']:.2f}", flush=True)
                with open(os.path.join(args.out, suite, "index.jsonl"), "a") as f:
                    f.write(json.dumps({"engine": engine["tag"], "workload": name, "run_dir": run_dir,
                                        "finished": time.time()}) + "\n")
        finally:
            server.stop()


if __name__ == "__main__":
    main()
