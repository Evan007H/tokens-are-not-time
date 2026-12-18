# Tokens Are Not Time: Making Multi-Agent LLM Systems More Efficient

*High Performance Machine Learning | Columbia University | Fall 2026*

[Read the published article on Medium](https://medium.com/@lzx201012023/tokens-are-not-time-making-multi-agent-llm-systems-more-efficient-3b9e54f1539e)

## Why are multi-agent LLM systems expensive?

Large language models (LLMs) can solve complex problems by working together. Instead of relying on a single answer, multiple agents can generate different solutions, compare their reasoning, and revise their answers.

While this approach can improve answer quality, it also requires multiple LLM calls. This increases computational cost, GPU memory usage, and response time.

A common way to estimate the cost of LLM inference is to count the number of tokens processed. However, this does not always reflect how efficiently the underlying hardware is being used.

In our High Performance Machine Learning project at Columbia University, we investigated a simple question:

**Does using fewer tokens always mean using less GPU time, and how can we reduce the GPU cost of multi-agent LLM systems without sacrificing accuracy?**

## How do multi-agent systems work?

We studied four multi-agent approaches:

- **Self-consistency:** Multiple agents independently solve the same problem, and the most common answer is selected.
- **Dense debate:** Each agent reviews the answers of all other agents and revises its own answer.
- **Sparse debate:** Each agent reviews answers from only a subset of other agents.
- **Mixture of Agents (MoA):** Multiple agents generate proposals, which are combined by another agent.

These approaches differ in how agents communicate, how many tokens they process, and how their requests are scheduled.

We used Qwen3-4B-Instruct-2507 with vLLM and evaluated performance on reasoning benchmarks including GSM8K and MMLU-Pro. Our team conducted experiments on NVIDIA A100 and L4 GPUs.

Rather than measuring token count alone, we examined GPU time, latency, throughput, memory usage, energy consumption, and answer accuracy.

## Why token count can be misleading

LLM inference consists of two main stages:

- **Prefill:** The model processes the input prompt.
- **Decode:** The model generates output tokens one at a time.

During inference, the model stores intermediate attention information in a key-value (KV) cache.

When different requests share the same beginning of a prompt, the inference engine can reuse previously computed information. This technique is called prefix caching.

This means that not every token has the same computational cost. A system processing more tokens may still be faster if it can reuse more computation or process requests more efficiently.

## Improving GPU efficiency through parallel execution

One way to improve multi-agent inference is to execute independent requests concurrently instead of sequentially.

For example, when several agents are generating their initial answers, they do not need to wait for one another. Running them concurrently allows the GPU to process multiple requests together.

On 30 GSM8K questions processed one at a time, sparse debate with eight agents and three rounds was 5.68× faster on average when we ran independent calls in parallel instead of sequentially.

However, parallel execution also increases memory demand. As more requests are processed together, GPU memory and KV-cache capacity can become important bottlenecks.

This motivated us to investigate not only when requests are executed, but also how their prompts are organized.

## Can longer prompts actually be faster?

In multi-agent debate, agents often receive overlapping information, including the original question and answers from other agents.

We reorganized prompts so that shared information appeared first and agent-specific instructions appeared later. This allowed the inference engine to reuse more cached information.

We tested 300 GSM8K questions on one NVIDIA A100 with an 11 GiB KV-cache budget and 32 concurrent jobs. We averaged the results over three seeds. Full-run GPU-seconds per question equal the total elapsed time on that GPU divided by the number of completed questions.

| Metric | Dense debate with shared prompts | Sparse debate |
|---|---:|---:|
| Input and output tokens per question | 46,202 | 26,301 |
| Full-run GPU-seconds per question | 1.915 | 2.257 |
| Prefix cache hit rate | 79.8% | 11.3% |

Dense debate processed approximately 76% more tokens but used 15.2% less GPU time.

Although this comparison involves differences in both communication patterns and prompt organization, it clearly demonstrates that token count alone cannot explain inference performance.

![Cache reuse, preemptions and GPU time for five workloads](../report/figures/c_cache.png)

*Figure 1. Prefix-cache reuse, preemptions and steady-state GPU time on the A100 with an 11 GiB cache. Error bars show sample standard deviations across three seeds. Driver versions varied across some configurations.*

## Making agents more concise

Improving cache reuse is helpful, but agents can still spend a significant amount of time generating unnecessarily long answers.

During debate, agents may repeat reasoning from earlier rounds instead of focusing on what needs to be changed.

We explored several prompt designs to address this problem:

- The original baseline prompt.
- A shared prompt designed to improve cache reuse.
- A prompt that explicitly tells agents which answer to revise.
- A revision prompt that also encourages concise responses.

We tested all four designs on an A100 with six agents, three rounds and 32 concurrent jobs. We used the same 300 GSM8K questions across three seeds and the default cache budget.

| Prompt design | Full-run GPU-seconds per question | Accuracy |
|---|---:|---:|
| Baseline | 2.806 | 92.44% |
| Shared prompt | 1.562 | 92.44% |
| Explicit revision | 1.823 | 91.78% |
| Concise revision | **0.740** | **92.33%** |

Explicit revision alone increased output length and GPU time. We then asked agents to avoid repeating unnecessary reasoning.

Compared with the shared prompt, concise revision reduced generated tokens by 45.1% and full-run GPU time per question by 52.6%. Average job latency fell from 45.71 to 21.59 seconds. Accuracy fell by 0.11 percentage points, and the prefix-cache hit rate stayed high at 84.3%, down from 85.2%. We did not test the brevity instruction on its own.

Why did an answer take 21.59 seconds when the GPU cost was only 0.740 seconds per question? Several questions ran at once. Latency measures how long one question took, while GPU time per question spreads the elapsed time across all completed questions.

## Reducing unnecessary communication

Another potential optimization is to reduce how much information agents exchange.

In sparse debate, each agent communicates with only a subset of other agents. We compared two routing strategies:

- **Ring routing:** Agents communicate with fixed neighboring agents.
- **Random routing:** Agents communicate with randomly selected peers according to the routing schedule.

Both strategies used the same sparse debate baseline prompt, and each agent read two peers. With an 11 GiB KV-cache budget, random routing averaged 2.1% less GPU time per question than ring routing. All three seeds used the same random peer schedule, so the small difference may depend on which peers were chosen.

Both strategies reached 100% peak cache occupancy and averaged about 1,120 preemptions per run. Changing neighbors did little to ease memory pressure.

![GPU time for four dense layouts and two sparse routes](../report/figures/c_final.png)

*Figure 2. Full-run GPU time per question for dense prompts (left) and sparse routes (right). Compare within each panel because cache budgets differed. Error bars show sample standard deviations across three seeds.*

Our team also explored an optimization for Mixture of Agents: combining the first four available proposals instead of waiting for all six.

At 32 concurrent jobs, this reduced full-run GPU time per question by 16.6%. After Holm correction, the four- and six-proposal variants met the prespecified criterion for equivalent accuracy (±3 percentage points).

Together, these experiments show that reducing communication or waiting time can improve performance, but the benefits depend on the workload and serving conditions.

## Looking beyond speed

A faster system is not necessarily a better system if it produces less accurate answers.

We compared answers to the same questions using paired McNemar tests and bootstrap 95% confidence intervals. None of the 45 tests across prompt layouts and routing strategies detected a statistically significant accuracy difference after correction for multiple comparisons.

We also tested whether accuracy differences fell within an exploratory margin of ±3 percentage points. All 14 prompt comparisons and the separate routing comparison passed. This supports similar accuracy within that margin, but does not establish identical performance.

Our team also investigated GPU profiling, different attention implementations, lower-precision KV caches, serving loads, and energy consumption to better understand the trade-offs between performance and resource usage.

These measurements helped us understand not only whether an optimization worked, but also why it worked and under what conditions.

## What we learned

The main takeaway from our project is that **tokens are not time**.

The performance of a multi-agent LLM system depends on several factors:

- How requests are scheduled and executed.
- How effectively computation and KV caches are reused.
- How much unnecessary text agents generate.
- How agents communicate with one another.
- How efficiently GPU resources are utilized.

Our experiments demonstrate that optimizing the serving system and prompt design can substantially reduce GPU time while maintaining similar answer accuracy in the tested settings.

However, these results depend on the model, hardware, workload, and memory configuration. Further experiments are needed to determine how well these optimizations generalize to larger models and more complex tasks.

Ultimately, building efficient multi-agent systems requires looking beyond token count and understanding how the underlying inference system actually works.

## Reproducing our experiments

Our benchmarking framework lets you change how agents communicate, schedule requests and organize prompts. You can also reproduce the statistical analyses on a CPU using the saved records. See the [README](../README.md) for setup and usage instructions.

## About the Project

This work was completed as part of the High Performance Machine Learning course taught by Dr. Kaoutar El Maghraoui at Columbia University.

**Project Team:** Xinyan Hu, Haoxiang Guo, Forrest Zhu, Chenrui Yan, Zixuan Lu, and Tuo Zhang.

**GitHub:** [Tokens Are Not Time: Measuring and Reducing the Serving Cost of LLM Multi-Agent Systems](https://github.com/Evan007H/tokens-are-not-time)
