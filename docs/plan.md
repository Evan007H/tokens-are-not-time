# Project plan after the proposal review

Team 21, HPML Fall 2026. This document records how the project changed after the
proposal feedback, what we deliver at the midpoint checkpoint (November 13), and
the experiment matrix. The team split for the second half is in
[team_plan.md](team_plan.md).

## 1. Question

How much of the token-based efficiency ranking of multi-agent system (MAS)
topologies survives on an optimized serving stack, and which serving
optimizations recover the most GPU time at unchanged accuracy?

Following the instructor's feedback, the main results are **GPU-seconds per
question** and **goodput at fixed accuracy**. We profile first and apply only
the optimizations the profile supports.

## 2. Changes from the proposal

| Item | Proposal | Now | Reason |
|---|---|---|---|
| Platform | 1x NVIDIA L4 (24 GB) on Google Cloud | 1x NVIDIA A100-SXM4-80GB on the lead's lab server | The A100 is available at any time without quota requests, which matters for matched before/after runs. The study stays single-GPU, as the feedback asked. |
| KV-cache pressure | Comes from the L4's ~11 GB KV budget | Same A100, vLLM KV cache capped at 11 GiB (`--kv-cache-memory-bytes`) as a second engine configuration | Keeps the capacity regime from the proposal while holding compute fixed. The A100 has about 6.8x the L4's memory bandwidth (2.0 vs 0.3 TB/s), so this reproduces the L4's KV budget, not its speed. |
| L4 runs | Primary platform | Optional cross-platform check of the main configurations (class GCP credits) | |
| Multi-GPU routing and TP (old O3) | Planned | Optional | Instructor feedback |
| CacheBlend / LMCache (T3) | Planned | Optional; only if recomputed peer text still dominates prefill after T2 | Instructor feedback; recent work reports quality loss from non-prefix reuse (LatentRemedy, 2026) |
| Software | One pinned vLLM release | vLLM 0.32.0 (released 2026-10-18), PyTorch 2.13 + CUDA 13.0, Python 3.12 | Newest release older than two weeks at the time of setup |
| Hardware counters | Nsight Systems, NVML | Also vLLM's MFU counters (estimated FLOPs and bytes moved per GPU) | Gives achieved TFLOP/s and GB/s per run for compute vs. bandwidth attribution |
| Throughput metric | GPU-seconds per question | Also a steady-state version (10th to 90th percentile of job completions) | Removes the ramp-up and drain at the ends of a closed-loop run |

## 3. Related work added since the proposal

The literature check (November 2026) found that the systems side of MAS serving
moved quickly in 2026. None of the papers below answers our question: they
propose serving mechanisms and report speedups for their own system, while we
measure whether token counts rank MAS topologies correctly on a standard engine
and which standard optimizations close the gap.

* **Workflow-aware KV-cache management.** KVFlow (NeurIPS 2025) uses the agent
  step graph to guide prefix-cache eviction; Continuum (ICLR 2026) pins the KV
  cache of tool-calling agents with a time-to-live and schedules at program
  level; CacheScout (arXiv 2608.14624) learns agent transitions to drive
  eviction and prefetching; PBKV (arXiv 2605.06472) predicts KV reuse in
  dynamic agent workflows. These target multi-turn agents, not debate rounds.
* **Sharing KV across agents.** TokenDance (arXiv 2604.03143) treats each
  all-gather round of a multi-agent workload as the unit of optimization and
  stores per-agent caches as differences; KVCOMM (NeurIPS 2025) and KVCMAS
  (arXiv 2609.34060) correct reused KV for shifted prefixes; LatentRemedy
  (arXiv 2610.18014) reports large quality drops from naive non-prefix reuse.
  Our T2 is the cheap end of this space: change the prompt layout so that plain
  prefix caching applies, then check accuracy.
* **Latency of layered MAS.** Staircase streaming (ICML 2026, arXiv 2510.05059)
  starts the MoA aggregator on partial proposer outputs and reports up to 93%
  lower time to first token. This is a stronger form of our T1 for MoA and a
  candidate follow-up.
* **Is debate worth its cost?** Debate or Vote (NeurIPS 2025 spotlight) finds
  that majority voting explains most of the gains attributed to debate, and
  2026 compute-matched studies disagree on whether debate beats
  self-consistency at equal token budgets. This is why self-consistency is a
  first-class topology in our matrix and why the budget unit (tokens or GPU
  time) matters.
* **Tokens versus time.** A 2026 study of context compression in coding agents
  (Satish et al., arXiv 2609.32961, about 35,000 runs) finds that compression
  policies using roughly a third of the tokens can take 20 to 80% longer than
  the uncompressed agent. The ML.ENERGY benchmark (NeurIPS 2025 D&B) gives the
  methodology we follow for per-request energy.

## 4. Midpoint checkpoint (November 13)

The course asks for a running baseline, a profile in hand, and the first
optimization under way. Concretely:

1. **Baseline.** vLLM server and asyncio MAS driver for self-consistency (SC),
   dense multi-agent debate (dense MAD), sparse MAD (ring, two peers), and
   Mixture-of-Agents (MoA); GSM8K and MMLU-Pro; sequential dispatch as in the
   original MAD code; APC off and on.
2. **Profile.** Per-call client spans, vLLM metrics (prefix-cache hits, KV
   usage, batch size, queueing, preemptions, estimated FLOPs/bytes), NVML power
   and energy, and Nsight Systems traces of one dense MAD job. From these: the
   wall-time split of a job into prefill, decode, and idle time; the share of
   prefill that is recomputed; and whether the GPU is bound by compute,
   bandwidth, or KV capacity in each setting.
3. **First optimization.** T1 (dependency-aware concurrent dispatch) measured in
   the latency and throughput settings with an accuracy check. T2 (cache-aware
   layout for dense MAD) implemented with first measurements.
4. **First answer to the main question.** Token cost versus measured
   GPU-seconds per question for the four topologies in each setting.

**Status on November 7:** items 1 to 4 are done (see the README summary and
`report/main.pdf`). The profile also chose a third technique: under load the
attention kernel dominates, and switching vLLM from FlashAttention 2 to
FlashInfer cuts 30 to 42% of GPU time for the communicating topologies, while an
FP8 KV cache helps only when KV capacity binds. MMLU-Pro with APC off,
FlashInfer at 11 GiB, and the agent-count and round sweep
(`configs/midterm_scaling.yaml`) finished the same morning and are in the report.

## 5. Midterm experiment matrix

Model Qwen3-4B-Instruct-2507, bf16; sampling temperature 0.7, top-p 0.8,
top-k 20; max 1024 new tokens (GSM8K) or 512 (MMLU-Pro); N = 6 agents (or
samples) and 3 rounds (or MoA layers: 6 + 6 + 1 aggregator); warm-up of at
least 20 requests discarded per run; prefix cache reset before each measured
run; one seed at the midpoint (three for the final report).

| Suite | Setting | Questions | Engines | Workloads |
|---|---|---|---|---|
| `midterm_latency` | 1 job at a time | 50 GSM8K | APC off, APC on | 4 topologies x sequential; on APC-on also T1 (dag), round-synchronous, and T1+T2 |
| `midterm_throughput` | 32 jobs in flight | 300 GSM8K | APC off, APC on, APC on with 11 GiB KV | 4 topologies x {sequential, T1}, T1+T2 |
| `midterm_mmlupro` | 32 jobs in flight | 300 MMLU-Pro | APC on, APC off | 4 topologies x T1, T1+T2, dense/sparse sequential |
| `midterm_profile` | Nsight Systems | 2 and 32 GSM8K | APC on | dense MAD sequential, T1, T1 at 32 jobs |

Accuracy is measured on the 300-question runs (same prompts and per-call seeds
in every setting); the 50-question latency runs measure job completion time.

## 6. After the midpoint

* Three seeds for the main matrix; N in {4, 8}; rounds sweep.
* Open-loop Poisson arrivals and goodput under a job-level latency target.
* Accuracy validation of T2 with paired McNemar tests over 300 questions and
  three seeds.
* Cost model (GPU-seconds from uncached prefill tokens, decode tokens, decode
  context length, and concurrency), fitted on half the configurations.
* Choice of the third optimization from the profile: FP8 KV cache if decode
  bandwidth dominates, staircase-style streaming for MoA if idle time
  dominates, or non-prefix KV reuse if recomputed peer text still dominates.
* Optional: L4 cross-platform runs, Qwen3-8B scale check.

The final-phase modules, owners, and schedule (including the real-L4 runs, now
part of module D) are in [final_plan_zh.md](final_plan_zh.md) (in Chinese).
