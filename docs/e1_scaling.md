# E1 single-job debate scaling

How does the speedup from dispatching ready calls change with the number of agents and rounds? Compare sequential dispatch with the same debate graph under DAG dispatch (T1). Dense debate waits for all agents in the preceding round. Sparse debate uses each agent's answer and those of its two ring neighbors.

## Formal measurements

The [suite](../configs/final_t1_scaling.yaml) runs Qwen3-4B-Instruct-2507 on one A100-SXM4-80GB using vLLM 0.32.0, FlashInfer, BF16 model and KV, and prefix caching. Each run uses the same 30 GSM8K questions at concurrency 1. We vary agents (4, 6, 8) with three rounds, then rounds (2, 3, 4) with six agents. The shared midpoint occurs once per topology, policy and sampling seed. Five settings, two graphs, two policies and three seeds give 60 formal runs.

- The team ran [source revision 418243b](https://github.com/Evan007H/tokens-are-not-time/commit/418243b790c2b479b77c24297f3d02f716540fb9). The [saved records](../results/runs/final_t1_scaling/apc_on_flashinfer_bf16/) were added in [4d1fd92](https://github.com/Evan007H/tokens-are-not-time/commit/4d1fd924ba3b4b250cf645fc8a0e467207405245).
- The [W&B index](e1_wandb_runs.csv) maps each formal directory name to its archived run. The offline test checks identities and local coverage. Access rights on W&B are independent of that test.

## Rebuild on CPU

Run these commands from the repository root. The saved records are sufficient.

```bash
python -m pip install -r requirements-analysis.txt
python scripts/analyze_e1_scaling.py --margin-pp 3
python -m unittest discover -s tests -p "test_e*.py"
```

The script checks source revision, engine settings, questions, agent sampling seeds, call counts, timing and error status. It selects only 30-question runs for seeds 0, 1 and 2. The three-question smoke runs do not enter the analysis.

| Output | Contents |
|---|---|
| [Per seed](../results/tables/t1_scaling/per_seed.csv) and [conditions](../results/tables/t1_scaling/conditions.csv) | Run metadata, timing, accuracy, phase shares, overlap and length-limit counts per seed, with means and sample SDs for the primary metrics |
| [Paired times](../results/tables/t1_scaling/paired_times.csv) and [speedup](../results/tables/t1_scaling/speedup.csv) | Sequential mean JCT divided by DAG mean JCT separately for each seed, then mean and sample SD over those ratios |
| [A1 outputs](../results/tables/t1_scaling/) | Comparison manifest, summary, accuracy with paired bootstrap intervals, and per-seed McNemar tests |
| [Speedup](../report/figures/e1_scaling.pdf), [waiting share](../report/figures/e1_phases.pdf) and [IEEE table](../report/tables/e1_scaling.tex) | Generated inputs for the [results section](../report/sections/final/parts/e1_results.tex) |

For a fresh GPU measurement, use the [lab setup](../README.md#setup) on a clean checkout of the measured revision in a separate output environment. Set `GPU` to the assigned device. Running the following command measures the entire matrix.

```bash
python scripts/run_suite.py configs/final_t1_scaling.yaml --gpu "${GPU:?Set GPU to the assigned device number}" --repeat 3 --no-wandb
```

The team mirrors committed records to W&B using the [shared tracking plan](https://github.com/Evan007H/tokens-are-not-time/issues/9).

## Interpretation

- A phase share divides mean phase time by mean job time within each run. The prefill category includes every interval in which any call awaits its first token, including queueing. Decode-only intervals have active calls and no such wait. Idle means the client has no call in flight. These shares cannot establish a hardware bottleneck.
- Overlap at a round boundary is the positive part of the previous round's last completion time minus the next round's first submission time. Average over all boundaries, including zero overlap. Sparse debate also changes prompt content. The measured difference between graphs combines these effects.
- A1 resamples 30 distinct questions 10,000 times, retaining each question's three seeds together. The 95% intervals are pointwise. The 30 paired McNemar tests use Holm correction in the T1 family. A1 also requires a margin for its equivalence output. The E1 margin of three percentage points is exploratory. A zero-width interval for matching observations does not establish exact population equality.
- The model has a 1,024-token generation cap. Calls that reached it remain in the records. Conclusions are limited to the tested sizes, model, serving stack and load. Higher concurrency or longer answers can change the benefit of dispatching ready calls.
