# Reproduction guide

The final A100 figures and cost evaluation use the run records on main at
`fdf32e7f013bbd84fae81fec331f1c24f1ab3371`. That snapshot also includes
the A100 open-loop sweep and Module D's L4 benchmark records. The suite
reference below lists 20 YAML files from that snapshot and the supplementary
`l4_smoke.yaml` from the reproduction branch.

Use a checkout containing those run records. The published A2 and A3 files,
Notebook selector and supplementary smoke YAML are on `a1-stats` until
the updates are merged. The commands for A2 and A3 can also generate new
outputs from the records on main. Keep outputs in a separate directory
when checking reproduction.

## CPU analysis

Use Python 3.12. From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt

repro_dir="$(mktemp -d)"
bash scripts/reproduce_figures.sh "$repro_dir"
python scripts/cost_model.py --gpu "NVIDIA A100-SXM4-80GB" --split-seed 42 \
    --out-dir "$repro_dir/cost_model"
printf 'Reproduced outputs: %s\n' "$repro_dir"
```

- **A3:** The strict default figure uses all 20 series with three matched
  seeds each (60 A100 runs). The two CSVs contain 20 plotted points and
  40 pairwise comparisons. The script produces PDF, PNG, and SVG.
  The checked-in figure is `report/figures/tokens_vs_gpu_time.pdf`.
  Source tables and conditions are documented in
  [the A3 result note](../results/tables/tokens_vs_gpu_time.md).
- **A2:** The checked-in evaluation uses 352 A100 closed-loop runs and 124
  configurations, split 62/62 by comparison group. See
  [the final evaluation](../results/tables/cost_model/final/README.md)
  for metrics, predictions, and rankings. Use
  `--out-dir results/tables/cost_model/final` to regenerate that snapshot
  in its standard location.
- **A1:** The shared statistics tool remains `scripts/stats.py`.
  [The available-data statistics](../results/tables/stats/available/README.md)
  record the snapshot and comparison list. For a new analysis, supply the
  intended comparisons and the prespecified equivalence margin.
- **Notebook:** Install `jupyterlab` and `ipywidgets` in the CPU environment,
  open `notebooks/cost_explorer.ipynb`, and select
  `prediction_snapshot = "final"` in its first code cell to view the final
  A100 evaluation.

For the main figure alone, run `bash scripts/reproduce_figures.sh` after
installing the CPU dependencies. The command prints the temporary directory
containing `figures/` and `tables/`. Pass a path as its only argument for
a persistent output directory. Use `PYTHON` to select a Python executable
if needed. The A3 script checks seed coverage before writing any figures.

The CPU reproduction of A2 and A3 has been checked against the recorded runs.
The legacy midpoint figures and tables use `scripts/make_figures.py` and
`scripts/make_tables.py`. For other report analyses and source files, see
[the report guide](../report/README.md).

## GPU setup and fresh L4 check

Use a Linux machine with Python 3.12, the pinned [GPU requirements](../requirements.txt),
and an NVIDIA driver that supports the CUDA version used by the pinned PyTorch
wheel. The recorded D3 VM used an NVIDIA L4, driver 580.196.07, Python 3.12.3,
vLLM 0.32.0, and torch 2.13.0. The team's planned GCP shape is one L4 on
`g2-standard-8` with 32 GB host memory and a disk of at least 100 GB.
Confirm availability in a region where the project has quota.

For a fresh Ubuntu 24.04 x86-64 VM, the following steps consolidate the
setup fixes used in our GCP check. On kernel `7.0.0-1021-gcp`, we installed
the matching Ubuntu precompiled NVIDIA module with the corresponding
userspace libraries. The generic DKMS driver build failed on that kernel.
Use a module package that matches the booted kernel and keep the driver
utilities and libraries on the same branch.

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends \
    build-essential ca-certificates curl python3.12-dev python3.12-venv \
    "linux-modules-nvidia-620-open-$(uname -r)" nvidia-utils-620 libnvidia-compute-620
sudo modprobe nvidia
sudo modprobe nvidia_uvm
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
```

Triton compiles a Python extension, so it needs the Python 3.12 headers.
FlashInfer compiles CUDA kernels at runtime and needs NVCC and development
headers from the same CUDA release. For the pinned `torch 2.13.0+cu130`
environment, use CUDA 13.0. If the NVIDIA CUDA APT repository is missing,
enable the [Ubuntu network repository](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)
before installing the toolkit packages.

```bash
cuda_repo_dir="$(mktemp -d)"
curl -fL https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb \
    -o "$cuda_repo_dir/cuda-keyring.deb"
sudo dpkg -i "$cuda_repo_dir/cuda-keyring.deb"
sudo apt-get update
```

```bash
sudo apt-get install -y --no-install-recommends \
    cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 \
    libcurand-dev-13-0 libcublas-dev-13-0 cuda-nvrtc-dev-13-0
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
```

Run the GPU environment and smoke commands in the same shell so vLLM
inherits `CUDA_HOME` and `PATH`.

```bash
nvidia-smi
python3.12 -m venv .venv-gpu
source .venv-gpu/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch, vllm; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, vllm.__version__, torch.cuda.get_device_name(0))'
```

Populate the Hugging Face cache before switching to offline mode:

```bash
hf download Qwen/Qwen3-4B-Instruct-2507 --revision cdbee75f17c01a7cc42f958dc650907174af0554
hf download openai/gsm8k --repo-type dataset --revision 740312add88f781978c0658806c59bc2815b9866
hf download TIGER-Lab/MMLU-Pro --repo-type dataset --revision b189ec765aa7ed75c8acfea42df31fdae71f97be
export HF_HUB_OFFLINE=1
```

If the cache is on a slow network filesystem, `MAS_MODEL_DIR` can point
to a local copy of the pinned model snapshot. To run D3's setup check on a
fresh L4, use the 3-question configuration with both attention backends.
Use a fresh output directory for each installation check:

```bash
smoke_dir="$(mktemp -d)"
python scripts/run_suite.py configs/final_d3_l4_smoke.yaml --gpu 0 \
    --repeat 1 --no-wandb --out "$smoke_dir"
find "$smoke_dir/final_t3_l4_smoke" -name summary.json
```

Expect one completed Dense MAD run for `fa2_bf16` and one for
`flashinfer_bf16`. Check `config.json`, `summary.json`, `calls.jsonl.gz` and
`jobs.jsonl.gz` for each backend. Record the Git commit, GPU, driver,
CUDA and package versions, command and output path. Check the server log
for the active backend. The L4 configs use the device's native KV budget.
The supplementary `configs/l4_smoke.yaml` checks more topologies and both
datasets on FlashInfer BF16. Start it with `--only gsm8k-sc` for a single
workload or omit that filter to cover all eight workloads.

**Fresh GCP L4 smoke, 2026-12-17 UTC.** The check passed on one NVIDIA L4
(`g2-standard-8`, Ubuntu 24.04) using the project source at
`fdf32e7f013bbd84fae81fec331f1c24f1ab3371`. The environment used NVIDIA
driver `620.73.04`, Python 3.12, PyTorch `2.13.0+cu130`, vLLM `0.32.0`,
and CUDA Toolkit 13.0.

The smoke used Qwen3-4B-Instruct-2507 and Dense MAD with six agents,
three rounds, concurrency 3, and seed 0. The server logs confirmed
FlashAttention 2 and FlashInfer on the respective BF16 runs.

| Attention backend | GSM8K questions completed | GPU seconds per question |
| --- | ---: | ---: |
| FA2 BF16 | 3 / 3 | 11.609 |
| FlashInfer BF16 | 3 / 3 | 11.497 |

The successful run used the smoke command above with `--skip-existing`
and `--out /opt/hpml-l4-smoke/results`. The two run summaries are under
`results/final_t3_l4_smoke/` in that VM's `/opt/hpml-l4-smoke/` directory,
along with per-question and per-call records. The VM's `smoke.log` records
`HPML L4 SMOKE PASSED`. The three-question run checks reproducibility.
D3's 42 benchmark runs remain the source for the cross-platform analysis.

## Experiment suite reference

For experiment reruns, choose output roots for the intended GPU. Keep those
roots separate from each other and from the committed records. In the tables
below, append the command suffix to `python scripts/run_suite.py` from the
repository root. The `Suite ID` is the directory name written by the runner.
`--repeat 3` uses seeds 0, 1 and 2 in these configs. `--skip-existing`
uses the summary files already present in the same output root.

```bash
export A100_RUNS=results/repro_runs/a100
export L4_RUNS=results/repro_runs/l4
export SMOKE_RUNS=results/repro_runs/smoke
```

### A100 and local smoke

| Suite ID | Workload | Command suffix |
| --- | --- | --- |
| `smoke` | End-to-end, 3 questions per workload | `configs/smoke.yaml --gpu 0 --no-wandb --out "$SMOKE_RUNS"` |
| `midterm_latency` | GSM8K, one job, 50 questions | `configs/midterm_latency.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `midterm_throughput` | GSM8K, 32 concurrent jobs, 300 questions | `configs/midterm_throughput.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `midterm_mmlupro` | MMLU-Pro, 32 concurrent jobs, 300 questions | `configs/midterm_mmlupro.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `midterm_scaling` | 32-job agent and round scaling | `configs/midterm_scaling.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `midterm_fp8kv` | FP8 and FlashInfer/BF16, full and 11 GiB KV | `configs/midterm_fp8kv.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `midterm_profile` | Nsight dense-debate captures | `configs/midterm_profile.yaml`, see profiling commands below |
| `final_openloop_smoke` | B open-loop setup check | `configs/final_openloop_smoke.yaml --gpu 0 --no-wandb --out "$SMOKE_RUNS"` |
| `final_openloop` | B full-KV open-loop ladder | `configs/final_openloop.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `final_openloop` | B 11 GiB open-loop ladder | `configs/final_openloop_kv11g.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `final_openloop` | B sequential baseline controls | `configs/final_openloop_baseline.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `final_openloop` | B full-KV higher-rate extension | `configs/final_openloop_ext.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `final_openloop` | B 11 GiB higher-rate extension | `configs/final_openloop_ext_kv11g.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `final_t1_scaling` | E1 single-job T1 scaling | `configs/final_t1_scaling.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `final_e2_quorum` | E2 MoA quorum | `configs/final_e2_quorum.yaml --gpu 0 --repeat 3 --skip-existing --out "$A100_RUNS"` |
| `final_t3_profile` | D1 backend and KV dtype profiles | `configs/final_d1_t3_profile.yaml`, see profiling commands below |

The five B benchmark YAMLs target the same `final_openloop` suite ID.
The recorded 105-run sweep consists of 75 full-KV and 30 capped runs.
The baseline and higher-rate YAMLs are additional experiment definitions.

### L4

| Suite ID | Workload | Command suffix |
| --- | --- | --- |
| `final_t3_l4_smoke` | D3 setup, FA2 and FlashInfer BF16 | `configs/final_d3_l4_smoke.yaml --gpu 0 --repeat 1 --no-wandb --out "$SMOKE_RUNS"` |
| `l4_smoke` | Supplementary multi-topology FlashInfer check | `configs/l4_smoke.yaml --gpu 0 --no-wandb --out "$SMOKE_RUNS"` |
| `final_t3_l4_latency` | D3 FA2 BF16, one job, 20 questions | `configs/final_d3_l4_latency.yaml --gpu 0 --repeat 3 --skip-existing --out "$L4_RUNS"` |
| `final_t3_l4_throughput` | D3 FA2/FlashInfer BF16, 32 jobs, 150 questions | `configs/final_d3_l4_throughput.yaml --gpu 0 --repeat 3 --skip-existing --out "$L4_RUNS"` |
| `final_t3_l4_fp8` | D4 FlashInfer FP8 KV, 32 jobs, 150 questions | `configs/final_d4_l4_fp8.yaml --gpu 0 --repeat 3 --skip-existing --out "$L4_RUNS"` |

### Nsight profiles

Use one engine and one workload per capture. Confirm `nsys --version`
and use unique output prefixes. Keep profile runs separate from non-profile
timing results.

```bash
mkdir -p results/profiles
python scripts/run_suite.py configs/midterm_profile.yaml --gpu 0 \
    --only sequential --nsys-output results/profiles/dense_seq \
    --out "$A100_RUNS"
python scripts/run_suite.py configs/midterm_profile.yaml --gpu 0 \
    --only dag-baseline-C1-q2 --nsys-output results/profiles/dense_dag_c1 \
    --out "$A100_RUNS"
python scripts/run_suite.py configs/midterm_profile.yaml --gpu 0 \
    --only dag-baseline-C32-q32 --nsys-output results/profiles/dense_dag_c32 \
    --out "$A100_RUNS"
for engine in fa2_bf16 flashinfer_bf16 flashinfer_fp8; do
    python scripts/run_suite.py configs/final_d1_t3_profile.yaml --gpu 0 \
        --engines "$engine" --nsys-output "results/profiles/t3_${engine}" \
        --out "$A100_RUNS"
done
```

Use `scripts/nsys_summary.py` with a `.nsys-rep:run_directory` pair to
summarize a new capture. The recorded D1 kernel summary is in
`results/tables/final_t3_profile/nsys_summary.json`.

## Measured GPU time reference

These are measured minutes per run from `summary.json`'s `makespan_s` on
the source commit above. They include the measured workload, with server
startup and warmup accounted for separately. The ranges reflect multiple
topologies, settings and seeds within each row.

| GPU and condition | Runs | Median minutes | Range (minutes) |
| --- | ---: | ---: | ---: |
| A100 GSM8K, one job, 50 questions, default backend, APC on | 30 | 7.31 | 2.13–29.45 |
| A100 GSM8K, 32 jobs, 300 questions, default backend, APC on | 27 | 12.83 | 1.28–26.14 |
| A100 GSM8K, 32 jobs, 300 questions, FlashInfer BF16, full KV | 15 | 7.30 | 1.16–14.21 |
| A100 GSM8K, 32 jobs, 300 questions, FlashInfer BF16, 11 GiB | 15 | 9.53 | 1.15–20.91 |
| A100 B open-loop, FlashInfer BF16, full KV | 75 | 6.43 | 0.90–17.69 |
| A100 B open-loop, FlashInfer BF16, 11 GiB | 30 | 9.58 | 6.77–14.50 |
| L4 D3 FA2 BF16, one job, 20 questions | 12 | 16.27 | 3.99–55.55 |
| L4 D3 FA2 BF16, 32 jobs, 150 questions | 15 | 25.58 | 2.64–52.05 |
| L4 D3 FlashInfer BF16, 32 jobs, 150 questions | 15 | 18.52 | 2.58–46.23 |

For planning, allow extra time for starting and warming the server. Check
the question count and arrival-rate settings for open-loop runs. Compare
A100 and L4 only using the stated workloads and measurement windows.

## Troubleshooting and provenance

- **CUDA unavailable:** check GPU attachment, `nvidia-smi`, and PyTorch
  CUDA availability. Check server logs for any startup or backend failure.
- **Offline model/data errors:** populate the cache at the pinned revisions
  before setting `HF_HUB_OFFLINE=1`.
- **A resumed run is skipped:** check the resolved suite ID, engine tag, seed
  and output root for the existing summary file.
- **Figure seed validation fails:** confirm the source commit and required
  runs. The preview option can show an incomplete snapshot.
- **Saving experiment results:** preserve the suite/engine/workload paths and
  commit provenance. Use the team W&B project for official runs and
  `--no-wandb` for installation checks.
