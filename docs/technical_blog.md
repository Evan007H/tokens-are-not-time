# Tokens Are Not Time: Why Fewer LLM Tokens Do Not Always Mean Faster Inference

*Columbia University, High-Performance Machine Learning (COMS 6998), Fall 2026 — Team 21*

When several language models work together on a problem, it is natural to count the tokens they consume. Fewer tokens seem to mean less computation, lower cost, and shorter waiting times. But what happens when the agents share a GPU running a modern inference engine?

In our course project, we measured how the design of a multi-agent system interacts with the way its requests are served. We found cases in which agents exchanged more text yet consumed less GPU time. Understanding why requires looking at the work the GPU performs.

## Four ways to solve the same problem

We compared four ways of organizing LLM calls. Self-consistency generates independent answers and combines them by majority vote. Dense multi-agent debate lets each agent read every other agent's answer before revising its own. Sparse debate limits communication to a small set of neighbors. Mixture-of-Agents combines multiple proposals through successive layers of aggregation.

Our experiments use Qwen3-4B-Instruct-2507 on vLLM. We study mathematical reasoning with GSM8K and multiple-choice reasoning with MMLU-Pro, using brief answers for the latter. Unless indicated otherwise, we ran on one NVIDIA A100-SXM4-80GB with a BF16 KV cache. Debate used six agents and three rounds. Self-consistency used six independent answers, and Mixture-of-Agents ended with a single aggregator.

## Why the GPU sees tokens differently

Generating a response has two main phases. During **prefill**, the model processes the input prompt. Much of that computation can be performed in parallel. During **decode**, it generates output tokens autoregressively, one step at a time. A small decode batch can leave a GPU's computational capacity underused while repeatedly loading model weights.

An inference engine also keeps attention keys and values (the KV cache) for tokens it has already processed. With automatic prefix caching, requests that begin with the same sequence of tokens can reuse cached blocks. The GPU can therefore avoid recomputing portions of a prompt, although decode still needs to attend to the relevant context.

These effects mean that input length, output length, batching, and memory pressure can all change serving cost.

## Three optimizations

**1. Dispatch independent calls concurrently.** Instead of submitting one agent's request at a time, we allow requests to run as soon as their dependencies have finished. The engine can then batch ready requests. In the three-seed single-job measurements, this reduced job completion time by a factor of 3.69 to 4.87 across the four topologies (50 GSM8K questions, prefix caching on, three seeds, ratio of mean times).

**2. Put shared context first.** In dense debate, each agent sees much of the same conversation. We arrange earlier answers in a fixed order and place agent-specific instructions at the end. This gives agents a longer identical token prefix that can be cached. The design also changes how agents see their own previous answers, so its effect on answer length and accuracy needs to be measured.

**3. Optimize the KV-cache data path.** Under concurrent workloads, attention and KV memory can become bottlenecks. We compare attention backends and cache precision to understand when faster attention or smaller KV blocks reduce GPU time.

## More tokens, less GPU time

Imagine choosing between two debate systems by counting tokens. Sparse debate looks cheaper at 26,301 tokens per question. Dense debate with shared context uses 46,202. The timing results reverse that ranking. With 32 jobs in flight, FlashInfer, and the KV cache capped at 11 GiB on the A100, the three-seed means showed:

| Comparison | Change in tokens per question | Change in full-run GPU time per question |
| --- | ---: | ---: |
| Dense debate + shared layout vs. sparse debate | +75.7% | -15.2% |

The denser communication pattern consumed substantially more tokens, but its shared context achieved a 79.8% prefix-cache hit rate versus 11.3% for sparse debate. Across the full run, the two systems used 1.92 and 2.26 GPU-seconds per question, respectively. Between the 10th and 90th percentiles of job completion times, the figures were 1.94 and 2.28. This steady-state measure leaves out the initial ramp-up and the final drain. Both filled the cache at peak load. The server preempted requests an average of 2,787 times per dense run and 1,257 times per sparse run. A preemption pauses a request to free cache space for other work. Cache reuse and the amount of work repeated after eviction matter alongside the number of preemptions. The comparison illustrates how an optimization can change the relative efficiency of two multi-agent designs. A cap on A100 cache capacity models one constraint of a smaller GPU; bandwidth and compute differ across hardware.

![Cache reuse, preemptions and GPU time for five workloads](../report/figures/c_cache.png)

*Figure: 300 GSM8K questions, six agents, three rounds, 32 concurrent jobs, one A100 with FlashInfer, BF16 and 11 GiB KV cache. Bars show means and error bars show sample standard deviations across three seeds. Some configurations used different driver versions.*

The ranking also held on a real NVIDIA L4: with FlashInfer and BF16 KV cache, dense debate with T2 took 6.94 steady-state GPU-seconds per question versus 10.18 for sparse debate (150 GSM8K questions, 32 concurrent jobs, three seeds).

## Does a higher hit rate always help?

With just one dense debate running at a time on the A100, sharing the prompt raised the cache hit rate from 47.8% to 84.8%. But the agents also wrote longer answers. They generated 5,433 tokens per question on average, up from 4,626. The wait grew from 8.44 to 8.90 seconds. With 32 debates in flight, the same change cut steady-state GPU time from 4.52 to 2.55 seconds per question. These tests used FlashAttention 2 and the default cache budget, with 50 and 300 GSM8K questions respectively.

We designed two follow-ups that explicitly tell each agent which answer to revise. One also asks for brevity. Both preserved the shared token prefix in controlled tokenizer checks. We still need GPU measurements to learn whether they shorten answers or improve latency.

## What happened to accuracy?

We use GPU-seconds per completed question to quantify hardware time. Under load, job latency and goodput (correct answers delivered within a latency target per unit time) give additional information about serving behavior. We also track answer quality and pair the same evaluation questions across configurations. On 300 GSM8K questions, original dense debate with T1 achieved 92.22% accuracy and the shared layout 91.89%; on 300 MMLU-Pro questions both achieved 66.22%. These are means over three seeds with FA2, BF16 and prefix caching enabled. Across all nine settings, none of the 27 paired McNemar tests detected a difference after correction for multiple comparisons. That alone cannot show that any loss is small.

The paired 95% bootstrap intervals for the accuracy change were −1.44 to +0.67 percentage points on GSM8K and −1.33 to +1.33 on MMLU-Pro. All nine tested A100 layout comparisons passed an exploratory equivalence test with a ±3 percentage-point margin after adjustment for multiple comparisons. We could not verify that the team chose this margin before running the experiments. One of the nine comparisons used different drivers for two seeds. The two examples above used matching drivers.

For practitioners, the lesson is to evaluate computation, memory use, latency, and correctness together when comparing agent architectures. A smaller prompt may help, but the way its tokens are processed can be equally important.

## Reproducing the experiments

The benchmark harness defines agent topologies and prompt layouts, runs configured workloads and stores per-call timings, per-question outcomes, engine counters, cache usage and energy measurements. It also includes CPU-only scripts for analyzing saved records and comparing configurations.

Start with the [benchmark instructions](../README.md#benchmark-your-own-multi-agent-workflow) or [reproduce the cache and accuracy results](module_c.md) from the saved records on a CPU.
