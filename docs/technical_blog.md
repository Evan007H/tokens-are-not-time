# Tokens Are Not Time: Why Fewer LLM Tokens Do Not Always Mean Faster Inference

*Columbia University, High-Performance Machine Learning (COMS 6998), Fall 2026 — Team 21*

Would you choose a system that processes 46,202 tokens per math problem over one that processes 26,301? On our GPU, the longer conversation used 15.2% less time per problem. The key was how much of the conversation the agents shared.

We ran several agents on the same model. Each agent was a separate conversation, and all of them shared one inference server. That gave us two ways to improve performance. We could change what the agents said, or change how the server handled their requests.

## Four ways to solve the same problem

We compared four ways of organizing LLM calls. Self-consistency generates independent answers and combines them by majority vote. Dense multi-agent debate lets each agent read every other agent's answer before revising its own. Sparse debate limits communication to a small set of neighbors. Mixture-of-Agents combines multiple proposals through successive layers of aggregation.

Our experiments use Qwen3-4B-Instruct-2507 on vLLM. We study mathematical reasoning with GSM8K and multiple-choice reasoning with MMLU-Pro, using brief answers for the latter. Unless indicated otherwise, we ran on one NVIDIA A100-SXM4-80GB with a BF16 KV cache. Debate used six agents and three rounds. Self-consistency used six independent answers, and Mixture-of-Agents ended with a single aggregator.

## Why the GPU sees tokens differently

Generating a response has two main phases. During **prefill**, the model processes the input prompt. Much of that computation can be performed in parallel. During **decode**, it generates output tokens autoregressively, one step at a time. A small decode batch can leave a GPU's computational capacity underused while repeatedly loading model weights.

An inference engine also keeps attention keys and values (the KV cache) for tokens it has already processed. With automatic prefix caching, requests that begin with the same sequence of tokens can reuse cached blocks. The GPU can therefore avoid recomputing portions of a prompt, although decode still needs to attend to the relevant context.

These effects mean that input length, output length, batching, and memory pressure can all change serving cost.

## Three optimizations

**1. Dispatch independent calls concurrently.** Instead of submitting one agent's request at a time, we allow requests to run as soon as their dependencies have finished. The engine can then batch ready requests. In the three-seed single-job measurements, this reduced job completion time by a factor of 3.69 to 4.87 across the four designs (50 GSM8K questions with prefix caching, ratio of mean times).

**2. Put shared context first.** In dense debate, each agent sees much of the same conversation. We arrange earlier answers in a fixed order and place agent-specific instructions at the end. This gives agents a longer identical token prefix that can be cached. The design also changes how agents see their own previous answers, so its effect on answer length and accuracy needs to be measured.

**3. Optimize the KV-cache data path.** Under concurrent workloads, attention and KV memory can become bottlenecks. We compare attention backends and cache precision to understand when faster attention or smaller KV blocks reduce GPU time.

## More tokens, less GPU time

Here is the comparison behind the opening numbers. We allowed up to 32 math problems in flight, used FlashInfer and capped the A100’s KV cache at 11 GiB. Each token count includes both inputs and outputs across every call.

| Comparison | Change in tokens per question | Change in full-run GPU time per question |
| --- | ---: | ---: |
| Dense debate + shared layout vs. sparse debate | +75.7% | -15.2% |

The denser communication pattern consumed substantially more tokens, but its shared context achieved a 79.8% prefix-cache hit rate versus 11.3% for sparse debate. Across the full run, the two systems used 1.92 and 2.26 GPU-seconds per question, respectively. Between the 10th and 90th percentiles of job completion times, the figures were 1.94 and 2.28. This steady-state measure leaves out the initial ramp-up and the final drain. Both filled the cache at peak load. The server preempted requests an average of 2,787 times per dense run and 1,257 times per sparse run. A preemption pauses a request to free cache space for other work. Cache reuse and the amount of work repeated after eviction matter alongside the number of preemptions. This comparison changes both communication and prompt layout, so it cannot isolate the effect of caching. Limiting cache capacity on an A100 also leaves its bandwidth and compute power unchanged.

![Cache reuse, preemptions and GPU time for five workloads](../report/figures/c_cache.png)

*Figure: 300 GSM8K questions, six agents, three rounds, 32 concurrent jobs, one A100 with FlashInfer, BF16 and 11 GiB KV cache. Bars show means and error bars show sample standard deviations across three seeds. Some configurations used different driver versions.*

The ranking also held on a real NVIDIA L4: with FlashInfer and BF16 KV cache, dense debate with T2 took 6.94 steady-state GPU-seconds per question versus 10.18 for sparse debate (150 GSM8K questions, 32 concurrent jobs, three seeds).

## Does a higher hit rate always help?

With just one dense debate running at a time on the A100, sharing the prompt raised the cache hit rate from 47.8% to 84.8%. But the agents also wrote longer answers. They generated 5,433 tokens per question on average, up from 4,626. The wait grew from 8.44 to 8.90 seconds. With 32 debates in flight, the same change cut steady-state GPU time from 4.52 to 2.55 seconds per question. These earlier tests used FlashAttention 2 and the default cache budget, with 50 and 300 GSM8K questions respectively.

## What if we ask agents to be brief?

We tested two changes on the lab A100 with FlashInfer and the default cache budget. The first told each agent exactly which previous answer to revise. The second added one sentence to that instruction. “Be concise: avoid repeating reasoning that is unnecessary for the final answer.” Both kept the shared prefix intact in controlled Qwen tokenizer tests.

At 32 concurrent jobs, telling agents to revise made their answers longer. Adding the brevity request changed the result.

| Dense debate layout | Generated tokens per question | Mean wait | Prefix hit rate | Accuracy |
|---|---:|---:|---:|---:|
| Baseline | 5,115 | 83.55 s | 27.5% | 92.44% |
| Shared (T2) | 5,973 | 45.71 s | 85.2% | 92.44% |
| Explicit revision | 6,721 | 54.07 s | 84.4% | 91.78% |
| Revision plus brevity | 3,282 | 21.59 s | 84.3% | 92.33% |

**Why does a 21.59-second wait cost only 0.740 GPU-seconds?** The server works on many questions at once. The wait is the average time from starting one question to its answer. To measure GPU cost, we divide the elapsed time for the entire batch by 300 completed questions on one GPU. Throughput counts how many finish per minute. With concise revision, throughput rose from 38.42 to 81.05 questions per minute. That is a closed-loop benchmark with a fixed number of jobs in flight, not a guarantee about incoming traffic.

Compared with shared T2, concise revision cut full-run cost from 1.562 to 0.740 GPU-seconds per question, **52.6% less**, while its prefix hit rate fell by less than one percentage point. Steady-state cost fell from 1.515 to 0.709 GPU-seconds per question. The fraction of calls hitting the output limit fell from 3.51% to 1.83%. With one question at a time, the mean wait fell from 8.17 to 4.49 seconds over 50 questions. A shorter response leaves less work for the model to generate and less text for other agents to read. We did not test a brevity instruction on its own.

![GPU time for four dense layouts and two sparse routes](../report/figures/c_final.png)

*Each panel compares 300 GSM8K questions at 32 concurrent jobs on the same A100 with FlashInfer, BF16 and prefix caching. Bars show full-run means and error bars show sample standard deviations over three seeds. Dense runs used the default cache budget. Sparse runs used an 11 GiB cap.*

## Does it matter who reads whose answer?

For this separate experiment we capped the cache at 11 GiB. In sparse debate, each agent read two peers using the same baseline layout. We compared fixed neighbors on a ring with two randomly selected peers per agent, question and round. Random routing used 2.23 GPU-seconds per question versus 2.28 for the ring, a 2.1% reduction. Both filled the cache. Hit rates were 11.44% and 11.07%, and preemptions averaged 1,122 and 1,120 per run. Changing neighbors did little to relieve cache pressure. The three decoding seeds used the same random peer schedule, so this small timing difference may depend on which peers were drawn.

## What happened to accuracy?

Compared with the shared prompt, concise revision changed accuracy by −0.11 percentage points (95% paired bootstrap interval −1.22 to +1.00). Random routing scored 92.67% versus 92.22% for the ring, a difference of +0.44 points before rounding the scores (interval −0.22 to +1.22). Both intervals include zero.

We also compared the original shared and baseline prompts on FlashAttention 2 with caching enabled. The change was −0.33 points on GSM8K (−1.44 to +0.67) and zero on MMLU-Pro (−1.33 to +1.33). Each comparison used the same 300 questions per dataset over three seeds. We resampled whole questions, keeping the three outcomes together.

None of the 42 layout or three routing McNemar tests detected a difference after adjustment. To ask how large a change the data could rule out, we also tested for equivalence within ±3 percentage points. All 14 layout comparisons and the separate routing comparison passed. The margin was exploratory. One historical layout comparison used different drivers for two seeds. All 30 new runs used the same driver.

If you run a debate system, try moving identical text to the front, then measure how much the agents generate. Check both latency and throughput at the load you expect. In our tests, the best layout for GPU time had a slightly lower cache hit rate than the original shared prompt. Choosing by hit rate alone would have missed it.

## Reproducing the experiments

The benchmark harness defines agent topologies and prompt layouts, runs configured workloads and stores per-call timings, per-question outcomes, engine counters, cache usage and energy measurements. It also includes CPU-only scripts for analyzing saved records and comparing configurations.

Start with the [benchmark instructions](../README.md#benchmark-your-own-multi-agent-workflow) or [reproduce the cache and accuracy results](module_c.md) from the saved records on a CPU.
