# Team 21 | Presentation and TA questions

## The one-minute handoff

> We asked whether counting tokens tells us how long a multi-agent system will occupy a GPU. On a memory-constrained A100, dense debate with a shared prompt processed 76% more tokens than sparse debate but used 15% less GPU time. The server could reuse a much larger fraction of the prompt.
>
> We then held the dense communication pattern fixed. Telling each agent which answer to revise made responses longer. Adding a request for brevity cut generated tokens from about 6,000 to 3,300 per question. At 32 concurrent jobs, average wait fell from 46 to 22 seconds. Full-run GPU time per question fell by 53%, even though the cache hit rate slipped slightly. Accuracy moved from 92.44% to 92.33%.
>
> Switching sparse routing from ring to random saved only about 2% in this setup. Our recommendation is to measure answer length, cache reuse, latency and accuracy together, under the load you expect.

**Slide cue.** Point to shared and concise revision on the left. Then compare only the two bars on the right. The historical 76% comparison uses the [other figure](../report/figures/c_cache.png).

![Full-run GPU-seconds per question, mean and seed SD](../report/figures/c_final.png)

## Numbers to remember

GSM8K, 300 questions per seed, 32 jobs, one A100-SXM4-80GB, FlashInfer, BF16 and automatic prefix caching. All entries are means over seeds 0–2. JCT is a user's wait in seconds. Cost is full-run GPU-seconds per question. Rate is completed questions per minute. Peak is the mean of each run's maximum sampled KV use.

| Setup | Output tokens | JCT | Cost | Steady cost | Rate | Hits | Peak | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense baseline | 5,115 | 83.55 | 2.806 | 2.758 | 21.39 | 27.49% | 100% | 92.44% |
| Shared T2 | 5,973 | 45.71 | 1.562 | 1.515 | 38.42 | 85.20% | 42.08% | 92.44% |
| Revision | 6,721 | 54.07 | 1.823 | 1.794 | 32.92 | 84.42% | 46.61% | 91.78% |
| Revision + concise | 3,282 | 21.59 | 0.740 | 0.709 | 81.05 | 84.28% | 25.08% | 92.33% |
| Sparse ring, 11 GiB | 5,041 | 68.69 | 2.277 | 2.308 | 26.35 | 11.07% | 100% | 92.22% |
| Sparse random, 11 GiB | 5,010 | 67.46 | 2.229 | 2.270 | 26.91 | 11.44% | 100% | 92.67% |

At **one job**, the four dense layouts took 8.14, 8.17, 9.43 and 4.49 seconds respectively (50 questions). Use the 300-question runs for statistical claims. The historical dense-versus-sparse reversal used an 11 GiB cap on **both** arms. The new dense runs above use the default budget.

## How the team project fits together

- **A — Predicting cost.** Compare observed GPU time with token counts, weighted token prices and a fitted model. Held-out MAPE was 45.88% for the model and 172.11% for total tokens. All three averaged Kendall τ-b of 1.00 in the 16 held-out groups. Better magnitude estimates can coexist with identical rankings. Inputs include measurements made during execution.
- **B — Serving under load.** Closed-loop users replace completed jobs. Open-loop arrivals can build a queue. Goodput counts correct answers meeting the latency deadline per unit time. Energy per question uses the GPU energy counter. Refer to the latest B results for final rates.
- **C — Layout and quality.** I implemented two revision suffixes and the prefix check, prepared matched configurations, validated lab records, ran paired analyses and wrote the results and blog. The lead ran the GPU campaign. The team statistics and serving tools were shared.
- **D — Backend and hardware.** Profiling identified attention costs. In the matched profile, FA2 to FlashInfer lowered cumulative kernel time from 99.18 to 83.12 seconds. Attention accounted for about 88% of the drop. Kernel totals and end-to-end job time measure different things. The L4 tested whether the ranking survived a real hardware change.
- **E — Dispatch.** A dependency graph releases calls as soon as their parents complete. Quorum lets a Mixture-of-Agents aggregator start from the first four or five proposals. It changes input selection as well as scheduling. The four-of-six setting saved 13.03% mean latency at one job and 16.56% full-run GPU cost at 32 jobs versus six-of-six.

## Likely TA questions

### Design and implementation

**1. Are these six different models?** No. Independent conversations share one Qwen3-4B-Instruct-2507 model served by vLLM. A debate job has six agents × three rounds = 18 calls. A question is one job. We grade the majority vote of the last round.

**2. How do the four architectures differ?** Self-consistency votes on independent samples. Dense debate reads all other answers. Sparse debate reads a subset plus its own history. Mixture-of-Agents synthesizes proposals through aggregation. Their dependency graphs expose different opportunities for batching.

**3. What is the difference between T1, T2 and T3?** T1 schedules ready requests concurrently. T2 rearranges dense prompts. T3 changes the attention implementation or KV precision. Every new C2/C3 arm already uses T1 and FlashInfer. The dense baseline here means the original prompt under concurrent dispatch.

**4. What did you change in code?** In [topologies.py](../mas/topologies.py), round one is unchanged. Later rounds serialize the question and completed rounds in fixed agent order. In [prompts.py](../mas/prompts.py) the final instruction identifies the agent's latest answer. The concise variant adds one sentence about avoiding unnecessary repetition. No extra calls, training or early stopping.

**5. Why does order matter if agents read the same words?** Prefix caching reuses consecutive matching token blocks from the start. Different early assistant messages break the match. Sorting complete answers and delaying identity moves divergence later. Generated output still needs autoregressive decoding.

**6. How did you verify the shared prefix?** The pinned Qwen tokenizer applied the chat template and generation marker to six prompts with controlled prior answers. We compared token IDs. Shared variants retained 198 and 336 tokens on the math example and 212 and 350 on the multiple-choice example in rounds two and three. The 16 rows cover two examples × two rounds × four layouts. They demonstrate potential reuse. Server counters measure actual hits.

**7. Why did hit rate fall if the prefix is identical?** The controlled test holds history fixed. Real outputs change, suffixes add unshared tokens, and reuse depends on block boundaries, scheduling and eviction. A ratio can fall while the absolute work also falls.

**8. Why would shorter answers have such a large effect?** Each generated token requires a decode step, and answers reappear as inputs in later rounds. Shorter responses can reduce both costs. The 52.6% figure compares concise revision with shared T2. Revision alone was slower. We did not test brevity alone on the original shared prompt.

**9. Could the result just be truncation?** All arms use the same 1,024-token call limit. The fraction ending at the limit fell from 3.51% to 1.83% versus shared. This argues against extra cutoff as the explanation. Exact-answer grading cannot assess reasoning quality.

**10. How did you control the runs?** Same A100 GPU 7, driver 620.70.10, model revision, GSM8K subset seed 0, temperature 0.7, top-p 0.8, top-k 20, engine seed 0, three decoding seeds, two warm-up jobs and a prefix reset. Call seeds derive from seed, question, round and agent. Different prompts can still generate different responses.

**11. Why 30 runs but only 6,000 jobs?** Four layouts × two loads × three seeds gives 24. Two sparse routes × three seeds adds six. Twelve runs have 50 questions and 18 have 300. That gives 6,000 jobs and 108,000 calls. Repeated questions are paired observations, not 6,000 independent items.

### Timing and cache behavior

**12. How can a user wait 21.59 seconds if each job costs 0.740 GPU-seconds?** Jobs overlap. For one GPU we divide the interval from first start to last finish by completions. At 0.740 seconds per completion that is roughly 81 per minute. JCT times one job from its own start to finish. Neither measure is a sum of kernel durations.

**13. Why show full and steady cost?** Full-run cost includes filling and draining the queue. For 300 jobs the steady estimate is the time between completions 30 and 270 divided by 240. It can be higher or lower. The headline uses full-run means. We calculate throughput for each run before averaging.

**14. Does 81 questions per minute mean an API can promise that rate?** No. It is closed-loop throughput at up to 32 concurrent jobs. Open-loop arrival bursts, tail latency, accuracy and deadlines determine sustainable goodput.

**15. What does a cache hit mean?** We divide the change in the server's prefix-hit token counter by the change in queried prefix tokens. This is not the percentage of requests answered from cache. The model still generates answers and attends to context.

**16. Why can preemptions rise while time falls?** A count misses the amount of work recomputed. In the older capped experiment dense T2 had 2,787 preemptions per run versus 1,257 for sparse, yet its hit rate was 79.8% versus 11.3%. We did not directly isolate the cost of each eviction.

**17. What exactly changed in C3?** Both arms used sparse MAD baseline, two peers, sorted peer order and an 11 GiB KV budget. Ring takes the adjacent agents. Random draws two distinct other peers without replacement per question, round and agent. Routing can also change which calls become ready first.

**18. Is random routing better?** It had lower full-run GPU cost in each of three paired seeds, averaging 2.1% less. Both routes peaked at 100% occupancy and averaged about 1,120 preemptions. Peer draws were fixed across decoding seeds. More independent graphs and repeat runs would help establish robustness.

**19. Is 11 GiB on A100 equivalent to an L4?** It approximates one cache capacity constraint. Compute, bandwidth and scheduling differ. On the actual L4 with 150 questions per seed, dense T2 took 6.94 versus 10.18 steady GPU-seconds per question for sparse. Do not compare these absolute times as a controlled hardware effect.

### Statistics and limitations

**20. Why McNemar?** Both layouts answer the same questions. For one seed count correct-to-wrong and wrong-to-correct switches. Under the null, each discordant pair favors either arm with probability one half. For concise versus shared at seed zero there were six losses and four gains. The two-sided exact p-value was 0.754 before adjustment.

**21. Why not pool 900 observations?** The same 300 problems recur across seeds. For each question we average the three paired correctness differences. The bootstrap resamples 300 whole questions with replacement 10,000 times and takes the 2.5th and 97.5th percentiles. This captures variation across questions conditional on these seeds. It does not fully capture hardware or new-seed variation.

**22. How do you interpret the accuracy interval?** Concise minus shared was −0.11 percentage points, 95% CI [−1.22, +1.00]. A modest loss and a modest gain are both compatible with the data. Random minus ring was +0.44 points [−0.22, +1.22]. Compute differences before rounding.

**23. Does a nonsignificant test prove equivalence?** No. McNemar tests for a difference. TOST tests whether the mean change is inside a chosen band. We ran paired one-sided t tests against −3 and +3 points and used the larger p-value. Both sides must pass. The margin came from an example and is exploratory. A tighter tolerance could change the conclusion.

**24. Why 14 layout comparisons?** Nine historical conditions plus three new layouts versus baseline and two revision layouts versus shared. Holm correction controls family-wise error separately for 14 layout TOSTs and 42 seed-level McNemar tests. Routing has one TOST and three McNemar tests. The bootstrap intervals are pointwise. The headline timing savings are descriptive.

**25. What deviations mattered?** The lab ran the rotated order in the Colab planner on an A100. Recorded job start times agree with the planned sequence. Rotation reduces the association between arm and time but cannot rule out drift. Other GPUs shared the host. Delivering records directly to main did not change the experiment. One older dense comparison used different drivers on two seeds. The 30 new runs matched.

**26. What would you try next?** Add a brevity-only control, repeat with independent routing seeds, test the new layouts on MMLU-Pro and another model, and measure open-loop goodput. Choose a practically justified accuracy margin before collecting new results.

**27. How can we reproduce it?** Start with [Module C reproduction](module_c.md), the [formal runs](../results/runs/final_c2_layouts) and [routing records](../results/runs/final_c3_routing). The verifier checks environment, questions, call seeds, counters and grades. The [paired table](../results/tables/module_c/followup/accuracy.csv) and [performance summary](../results/tables/module_c/performance_summary.csv) support the numbers above.
