"""Per-run summary metrics.

GPU-seconds per question is makespan x (number of GPUs) / questions, i.e. the GPU
time a run occupies divided by the work it completes. In the latency setting
(one job at a time) it includes mean job completion time, gaps between jobs
and, for quorum dispatch, any proposer work that outlives the answer.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .data import is_correct
from .monitor import metric_delta

PRICE_OUTPUT_TO_INPUT = 4.0  # common API price ratio of output to input tokens


def phase_breakdown(calls, t0: float, t1: float) -> dict:
    """Split a job's wall time into: some call waiting for its first token ("prefill",
    which includes queueing), only decoding calls in flight ("decode"), and no call
    in flight ("idle", i.e. client-side orchestration between dependent calls)."""
    ev = []
    for c in calls:
        ev.append((c.t_submit, 0, 1, 0))
        ev.append((c.t_first, 1, -1, 1))
        ev.append((c.t_end, 2, 0, -1))
    ev.sort()
    acc = {"prefill": 0.0, "decode": 0.0, "idle": 0.0}
    prev, n_p, n_d = t0, 0, 0
    for t, _, dp, dd in ev:
        if t > t1:
            break  # An unused quorum proposal may finish after the job has returned its answer.
        state = "prefill" if n_p > 0 else ("decode" if n_d > 0 else "idle")
        acc[state] += max(0.0, t - prev)
        n_p += dp
        n_d += dd
        prev = max(prev, t)
    state = "prefill" if n_p > 0 else ("decode" if n_d > 0 else "idle")
    acc[state] += max(0.0, t1 - prev)
    return acc


def _window(samples, t0, t1):
    return [s for s in samples if t0 <= s[0] <= t1]


def summarize(cfg: dict, jobs, calls, nvml_samples, gauge_samples, m_before: dict, m_after: dict) -> dict:
    n = len(jobs)
    t0 = min(j.t_start for j in jobs)
    t1 = max(j.t_end for j in jobs)
    if cfg.get("dispatch") == "quorum":
        t1 = max(t1, max(c.t_end for c in calls))  # Count even unused proposers in GPU time.
    makespan = t1 - t0
    jct = np.array([j.jct for j in jobs])
    s: dict = {"n_jobs": n, "n_calls": len(calls)}

    # quality
    s["accuracy"] = float(np.mean([j.correct for j in jobs]))
    agent_hits = [is_correct(cfg["dataset"], p, j.gold) for j in jobs for p in j.agent_preds]
    s["agent_accuracy"] = float(np.mean(agent_hits)) if agent_hits else float("nan")
    s["n_errors"] = int(sum(j.n_errors for j in jobs))
    s["truncated_frac"] = float(np.mean([c.finish_reason == "length" for c in calls]))

    # time and cost
    s["makespan_s"] = makespan
    s["questions_per_min"] = n / makespan * 60.0
    s["gpu_s_per_q"] = makespan * cfg.get("n_gpus", 1) / n
    s["jct_mean_s"] = float(jct.mean())
    s["jct_p50_s"] = float(np.percentile(jct, 50))
    s["jct_p95_s"] = float(np.percentile(jct, 95))
    # Steady state: GPU time per completed job between the 10th and 90th percentile
    # completion times, which excludes the ramp-up and drain at the ends of a run.
    ends = np.sort([j.t_end for j in jobs])
    if n >= 10:
        a, b = int(0.1 * n), int(0.9 * n)
        span = ends[b - 1] - ends[a - 1]
        s["gpu_s_per_q_steady"] = float(span * cfg.get("n_gpus", 1) / (b - a)) if span > 0 else float("nan")
    else:
        s["gpu_s_per_q_steady"] = s["gpu_s_per_q"]

    # tokens (client-side usage)
    P = sum(c.prompt_tokens for c in calls)
    C = sum(c.completion_tokens for c in calls)
    K = sum(c.cached_tokens for c in calls)
    s["prompt_tok_per_q"] = P / n
    s["completion_tok_per_q"] = C / n
    s["cached_tok_per_q"] = K / n
    s["uncached_prompt_tok_per_q"] = (P - K) / n
    s["total_tok_per_q"] = (P + C) / n
    s["price_tok_per_q"] = (P + PRICE_OUTPUT_TO_INPUT * C) / n
    s["cache_hit_frac_client"] = K / P if P else 0.0

    # client-side latency per call
    ttft = np.array([c.ttft for c in calls])
    dec = np.array([c.decode_time for c in calls])
    ntok = np.array([max(c.completion_tokens - 1, 1) for c in calls])
    s["ttft_mean_s"] = float(ttft.mean())
    s["ttft_p50_s"] = float(np.percentile(ttft, 50))
    s["ttft_p95_s"] = float(np.percentile(ttft, 95))
    s["itl_mean_ms"] = float(dec.sum() / ntok.sum() * 1000)
    s["call_latency_mean_s"] = float((ttft + dec).mean())

    # wall-time phases per job
    by_job = defaultdict(list)
    for c in calls:
        by_job[c.job_id].append(c)
    phases = [phase_breakdown(by_job[j.job_id], j.t_start, j.t_end) for j in jobs]
    for k in ("prefill", "decode", "idle"):
        s[f"phase_{k}_s"] = float(np.mean([p[k] for p in phases]))

    # per-round token profile
    per_round = defaultdict(lambda: [0, 0, 0, 0])
    for c in calls:
        pr = per_round[c.round]
        pr[0] += 1
        pr[1] += c.prompt_tokens
        pr[2] += c.cached_tokens
        pr[3] += c.completion_tokens
    s["per_round"] = {int(r): {"calls": v[0], "prompt_mean": v[1] / v[0], "cached_mean": v[2] / v[0],
                               "completion_mean": v[3] / v[0]} for r, v in sorted(per_round.items())}

    # server counters
    d = lambda name: metric_delta(m_before, m_after, name)  # noqa: E731
    s["srv_prompt_tokens"] = d("vllm:prompt_tokens_total")
    s["srv_generation_tokens"] = d("vllm:generation_tokens_total")
    q, h = d("vllm:prefix_cache_queries_total"), d("vllm:prefix_cache_hits_total")
    s["srv_prefix_hit_rate"] = h / q if q else 0.0
    s["srv_preemptions"] = d("vllm:num_preemptions_total")
    s["srv_steps"] = d("vllm:iteration_tokens_total_count")
    s["srv_tokens_per_step"] = d("vllm:iteration_tokens_total_sum") / s["srv_steps"] if s["srv_steps"] else 0.0
    s["srv_queue_s_per_q"] = d("vllm:request_queue_time_seconds_sum") / n
    s["srv_prefill_s_per_q"] = d("vllm:request_prefill_time_seconds_sum") / n
    s["srv_decode_s_per_q"] = d("vllm:request_decode_time_seconds_sum") / n
    s["srv_prefill_computed_tok_per_q"] = d("vllm:request_prefill_kv_computed_tokens_sum") / n
    flops = d("vllm:estimated_flops_per_gpu_total")
    rbytes = d("vllm:estimated_read_bytes_per_gpu_total")
    wbytes = d("vllm:estimated_write_bytes_per_gpu_total")
    s["srv_tflop_per_q"] = flops / n / 1e12
    s["srv_achieved_tflops"] = flops / makespan / 1e12
    s["srv_achieved_gbps"] = (rbytes + wbytes) / makespan / 1e9
    s["srv_gb_moved_per_q"] = (rbytes + wbytes) / n / 1e9

    # gauges
    g = np.array(_window(gauge_samples, t0, t1), dtype=float) if gauge_samples else np.zeros((0, 7))
    if len(g):
        s["running_mean"] = float(np.nanmean(g[:, 1]))
        s["running_max"] = float(np.nanmax(g[:, 1]))
        s["waiting_mean"] = float(np.nanmean(g[:, 2]))
        s["waiting_max"] = float(np.nanmax(g[:, 2]))
        s["kv_usage_mean"] = float(np.nanmean(g[:, 3]))
        s["kv_usage_max"] = float(np.nanmax(g[:, 3]))
        s["busy_frac"] = float(np.mean(g[:, 1] > 0))

    # NVML
    v = np.array(_window(nvml_samples, t0, t1), dtype=float) if nvml_samples else np.zeros((0, 7))
    if len(v) > 1:
        energy = v[-1, 5] - v[0, 5]
        s["energy_j"] = float(energy)
        s["energy_j_per_q"] = float(energy / n)
        s["power_mean_w"] = float(energy / (v[-1, 0] - v[0, 0]))
        s["gpu_util_mean"] = float(v[:, 2].mean())
        s["gpu_util_zero_frac"] = float(np.mean(v[:, 2] == 0))
        s["mem_used_max_gb"] = float(v[:, 4].max())
    return s
