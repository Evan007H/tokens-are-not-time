#!/usr/bin/env bash
# Launch the midterm suites, one vLLM server per GPU, suites on the same GPU run
# back to back. Each run uses exactly one A100; runs on different GPUs share the
# host (256 CPU cores) but nothing else.
#
#   bash scripts/launch_midterm.sh 2 3 4 5 6        # five free GPU indices
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 WANDB_SILENT=true TOKENIZERS_PARALLELISM=false
export WANDB_MODE=${WANDB_MODE:-offline}
mkdir -p results/logs
G=("$@")
[ ${#G[@]} -ge 5 ] || { echo "need five GPU indices"; exit 1; }
run() { local gpu=$1; shift; python scripts/run_suite.py "$@" --gpu "$gpu" --skip-existing; }

# GPU A: latency baseline, APC off (sequential dispatch only)
( run ${G[0]} configs/midterm_latency.yaml --engines apc_off --only sequential ) > results/logs/gpu${G[0]}.log 2>&1 &
# GPU B: latency baseline, APC on
( run ${G[1]} configs/midterm_latency.yaml --engines apc_on --only sequential ) > results/logs/gpu${G[1]}.log 2>&1 &
# GPU C: latency T1 / round / T1+T2, then MMLU-Pro with APC on
( run ${G[2]} configs/midterm_latency.yaml --engines apc_on --only dag round
  run ${G[2]} configs/midterm_mmlupro.yaml --engines apc_on ) > results/logs/gpu${G[2]}.log 2>&1 &
# GPU D: throughput, APC on, then APC on with an 11 GiB KV cache
( run ${G[3]} configs/midterm_throughput.yaml --engines apc_on
  run ${G[3]} configs/midterm_throughput.yaml --engines apc_on_kv11g ) > results/logs/gpu${G[3]}.log 2>&1 &
# GPU E: throughput, APC off, then MMLU-Pro with APC off
( run ${G[4]} configs/midterm_throughput.yaml --engines apc_off
  run ${G[4]} configs/midterm_mmlupro.yaml --engines apc_off ) > results/logs/gpu${G[4]}.log 2>&1 &
wait
echo ALL_SUITES_DONE
