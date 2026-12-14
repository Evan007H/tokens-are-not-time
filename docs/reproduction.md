# Reproduction guide

This guide covers the 14 suite files on main at commit 3919643 (checked
December 14, 2026), the proposed L4 smoke configuration and Module A's
available-data analysis. The repository currently
contains the midpoint run records; a final-suite YAML file by itself does
not mean that the corresponding experiments have been completed. The CPU analysis below does not start a GPU server or require W&B access.
A combined final-figure reproduction command will be added after the other
modules finish their experiment records and figure generators.

The commands assume a checkout containing both the module A updates and the
listed team suite files. Before the branch is merged, use the module A branch
for the available-data analysis and the latest main branch for the other
modules' suite files. Do not expect a feature branch to contain configs that
were added later on main.

## 1. Reproduce figures on a CPU

From a fresh clone, use Python 3.12:

```bash
git clone https://github.com/Evan007H/tokens-are-not-time.git
cd tokens-are-not-time
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
python scripts/tokens_vs_gpu_time.py --complete-only
```

The figure script writes `tokens_vs_gpu_time_available.{pdf,png,svg}` to
`report/figures/` and its points and ranking CSVs to `results/tables/`.
At this snapshot 17 of 20 plotted series have all three seeds; 31
comparisons use matched seeds. SC, MoA, and Dense MAD with T1 under the
11 GiB FlashInfer KV cap still need two additional seeds each. The default
mode excludes those three series rather than treating single measurements
as three-seed means.

For a preview including the incomplete series, or the strict final figure
after all required seeds have been committed:

```bash
python scripts/tokens_vs_gpu_time.py --preview
python scripts/tokens_vs_gpu_time.py
```

The strict mode refuses incomplete or mismatched seed coverage. For a
different panel selection, supply `--panels path/to/panels.json` as
described in the README. To reproduce without modifying the checked-in
figures or tables, direct the outputs to a separate directory:

```bash
python scripts/tokens_vs_gpu_time.py --complete-only --figure-dir /tmp/hpml-figures --table-dir /tmp/hpml-tables
```

Additional CPU analysis:

```bash
python scripts/analyze.py
python scripts/make_tables.py
python scripts/make_figures.py
python scripts/cost_model.py --gpu "NVIDIA A100-SXM4-80GB"
python scripts/stats.py results/tables/stats/available/comparisons.csv --margin-pp 3 --out-dir results/tables/stats/reproduced
```

The last command requires the updated stats implementation from main and
uses the illustrative three-percentage-point margin from the available
snapshot; a final equivalence analysis must use the margin specified
before examining results. The older midpoint tables/figures and A2
predictions are separate analyses. New module-specific figures requiring
uncommitted run records cannot yet be reproduced from this snapshot.

For the interactive cost explorer:

```bash
python -m pip install jupyterlab ipywidgets
jupyter lab notebooks/cost_explorer.ipynb
```

## 2. GPU environment (A100 or GCP L4)

For a fresh Linux GPU machine, use Python 3.12 and an NVIDIA driver that
supports CUDA 13.0, as required by the pinned vLLM/PyTorch environment.
Check the actual hardware and driver before installing:

```bash
nvidia-smi
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch, vllm; assert torch.cuda.is_available(); print(torch.__version__, vllm.__version__, torch.cuda.get_device_name(0))'
```

The team GCP setup is a `g2-standard-8` VM with one NVIDIA L4,
32 GB host memory and at least 100 GB disk. Obtain GPU quota in the
chosen region and choose an image/driver supporting CUDA 13.0. The
driver's advertised CUDA capability in `nvidia-smi` is separate from
the CUDA version bundled in PyTorch. Do not assume an 11 GiB cap on
an A100 is a real L4 result.

Download the pinned model and datasets while the machine has network access:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
hf download openai/gsm8k --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866
hf download TIGER-Lab/MMLU-Pro --repo-type dataset --revision b189ec765aa7ed75c8acfea42df31fdae71f97be
export HF_HUB_OFFLINE=1
```

If HF access is gated, authenticate with an account that has access
before going offline. Do not commit credentials. To log official runs
to the team W&B project, authenticate and set the team entity as agreed
with the W&B owner. Use `--no-wandb` for smoke tests.

## 3. Smoke test on a fresh L4

The dedicated `configs/l4_smoke.yaml` configuration mirrors the existing
three-question smoke matrix with FlashInfer BF16, no artificial KV-cache cap
and the original pinned model. It checks the four topologies, both layouts,
single-job and concurrent dispatch, and both datasets. It does not replace
module D's formal L4 measurements.

Run a short SC workload first. Keep smoke outputs separate from the
A100 experiment records so that `--skip-existing` cannot accidentally skip
a workload or overwrite an A100 run:

```bash
python scripts/run_suite.py configs/l4_smoke.yaml --gpu 0 --only gsm8k-sc --no-wandb --skip-existing --out results/smoke_checks
```

Then run the complete smoke suite (three questions per workload), if the
short check succeeds:

```bash
python scripts/run_suite.py configs/l4_smoke.yaml --gpu 0 --no-wandb --skip-existing --out results/smoke_checks
find results/smoke_checks/l4_smoke -name summary.json
```

Check that each requested workload wrote `config.json`, `summary.json`,
`calls.jsonl.gz`, and `jobs.jsonl.gz`; open the configuration and confirm
the hardware, driver, version, and seed. Check the recorded GPU seconds,
accuracy, and job counts. A three-question smoke test checks execution,
not quality equivalence or performance conclusions. Use a distinct
L4-named suite and no artificial KV cap for formal cross-platform runs.

**Validation status:** the recorded-run CPU reproduction has been tested
with Python 3.12, NumPy 2.3.5, pandas 3.1.1, and Matplotlib 3.10.8; a
clean install of all pinned dependencies has not been verified here.
The L4 smoke YAML and its workload names have been checked offline. Fresh
GCP L4 installation and GPU execution have not yet been performed. Record the actual VM setup, commit, command, GPU, driver,
result and any fixes after that smoke succeeds. Stop the VM after the
test to avoid unnecessary GPU charges.

## 4. Experiment suites

Use the exact current suite YAMLs. A typical full run is:

```bash
python scripts/run_suite.py configs/<suite>.yaml --gpu 0 --repeat 3 --skip-existing
```

The table gives the command suffix after `python scripts/run_suite.py`.
Select a specific engine or workload using `--engines TAG ...` and
`--only SUBSTRING ...`. Run smoke first. Use `--out` with a separate root
when testing on a new GPU, or with an appropriate distinct suite name
for formal runs. A run completed on one GPU is not a resume target for
another GPU.

| Suite | Purpose | Command suffix |
| --- | --- | --- |
| smoke | End-to-end validation, 3 questions/workload | `configs/smoke.yaml --gpu 0 --no-wandb` |
| l4_smoke | Fresh L4 FlashInfer BF16 smoke, 3 questions/workload | `configs/l4_smoke.yaml --gpu 0 --no-wandb --skip-existing --out results/smoke_checks` |
| midterm_latency | GSM8K, 1 job, 50 questions | `configs/midterm_latency.yaml --gpu 0 --repeat 3 --skip-existing` |
| midterm_throughput | GSM8K, 32 jobs, 300 questions | `configs/midterm_throughput.yaml --gpu 0 --repeat 3 --skip-existing` |
| midterm_mmlupro | MMLU-Pro, 32 jobs, 300 questions | `configs/midterm_mmlupro.yaml --gpu 0 --repeat 3 --skip-existing` |
| midterm_scaling | Agent/round scaling at 32 jobs | `configs/midterm_scaling.yaml --gpu 0 --repeat 3 --skip-existing` |
| midterm_fp8kv | FP8 KV and FlashInfer BF16, full/11 GiB KV | `configs/midterm_fp8kv.yaml --gpu 0 --repeat 3 --skip-existing` |
| midterm_profile | Nsight dense-debate profiles | See profiling commands below |
| final_openloop_smoke | Open-loop smoke before full B experiments | `configs/final_openloop_smoke.yaml --gpu 0 --no-wandb` |
| final_openloop | Open-loop goodput/energy, full KV | `configs/final_openloop.yaml --gpu 0 --repeat 3 --skip-existing` |
| final_openloop_kv11g | Open-loop goodput/energy, 11 GiB KV | `configs/final_openloop_kv11g.yaml --gpu 0 --repeat 3 --skip-existing` |
| final_openloop_baseline | Open-loop baseline controls | `configs/final_openloop_baseline.yaml --gpu 0 --repeat 3 --skip-existing` |
| final_t1_scaling | T1 scaling comparison | `configs/final_t1_scaling.yaml --gpu 0 --repeat 3 --skip-existing` |
| final_e2_quorum | E2 quorum scheduling | `configs/final_e2_quorum.yaml --gpu 0 --repeat 3 --skip-existing` |
| final_t3_profile | FA2/FlashInfer BF16/FlashInfer FP8 profiling | See profiling commands below |

Profiling: install Nsight Systems (`nsys --version`) and give each capture
its own output path. For the midpoint profiles:

```bash
mkdir -p results/profiles
python scripts/run_suite.py configs/midterm_profile.yaml --gpu 0 --only sequential --nsys-output results/profiles/dense_seq
python scripts/run_suite.py configs/midterm_profile.yaml --gpu 0 --only dag-baseline-C1-q2 --nsys-output results/profiles/dense_dag_c1
python scripts/run_suite.py configs/midterm_profile.yaml --gpu 0 --only dag-baseline-C32-q32 --nsys-output results/profiles/dense_dag_c32
```

For D1, isolate the backend and KV dtype:

```bash
for engine in fa2_bf16 flashinfer_bf16 flashinfer_fp8; do
    python scripts/run_suite.py configs/final_t3_profile.yaml --gpu 0 --engines "$engine" --nsys-output "results/profiles/t3_${engine}"
done
```

Use `scripts/nsys_summary.py` with each `.nsys-rep:run_directory` pair to
summarize the captured kernels against the corresponding measured run.
Profiling increases overhead; do not mix profile runs with ordinary
throughput results.

Beyond the proposed smoke configuration, a formal L4 benchmark suite is
not present in the inspected main commit. The module D
owner should supply the L4-specific configuration and runs before its
results are incorporated into the cross-platform analysis.

## 5. GPU time reference

Approximate *measured A100 minutes per run* from the team midpoint plan,
excluding an additional 3–5 minutes of server startup/warmup per engine.
These times are not guarantees for a different seed, backend or GPU.

| Condition | SC | Dense MAD | Sparse MAD | MoA |
| --- | ---: | ---: | ---: | ---: |
| GSM8K 50, 1 job, baseline | 11 | 29 | 28 | 24 |
| GSM8K 50, 1 job, T1 | 2 | 7 (T2: 7) | 6 | 6 |
| GSM8K 300, 32 jobs, FA2 baseline | 3 | 26 | 16 | 13 |
| GSM8K 300, 32 jobs, FA2 T1 | 1 | 22 (T2: 13) | 10 | 7 |
| GSM8K 300, 32 jobs, FlashInfer T1 | 1 | 14 (T2: 8) | 7 | 5 |
| MMLU-Pro 300, 32 jobs, FA2 T1 | 0.5 | 4 (T2: 2.5) | 2.4 | 1.7 |

Compute budget for repeated runs is approximately time per run times
workload/engine/seed count plus startup and warmup. For open-loop runs,
lower arrival rates lengthen the run: the arrival span alone is roughly
(number of questions − 1) / arrival rate for a Poisson process in expectation.
The team plan estimates about 30 A100 hours for B, 5 for C, 1 for D1/D2,
10 for E and 20 L4 hours for D3. These are planning estimates rather than
measured final totals. L4 was estimated to be 3–6 times slower at 32 jobs,
and about 5 times slower in decode-heavy single-job workloads; update
these estimates only after measuring on a real L4.

## 6. Troubleshooting and provenance

- CUDA unavailable: verify the driver, GPU attachment, and PyTorch CUDA
  availability before starting vLLM.
- OOM during startup or cache allocation: keep the L4 smoke workload
  small, check other GPU processes and the server log. Do not silently
  alter the formal experiment's cache, model, backend or batch settings.
- Missing model/data in offline mode: download the exact pinned revisions
  before setting `HF_HUB_OFFLINE=1`. Check disk space and HF cache paths.
- No new records with `--skip-existing`: check the selected suite/engine,
  workload filter and output directory for existing summary files.
- Missing seeds: use the available or preview figure mode; complete the
  recorded runs before claiming a full three-seed figure.
- Record commit, GPU name, driver, library versions, suite, engine,
  workload and seed alongside results. Keep official runs under the
  appropriate `results/runs/<suite>/<engine>/<workload>/` hierarchy and
  upload to the agreed W&B project. Never merge A100 and L4 records under
  the same path or report them as the same hardware condition.
