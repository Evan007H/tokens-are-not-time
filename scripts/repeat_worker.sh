#!/usr/bin/env bash
# One GPU worker for the midpoint repetitions (seeds 1 and 2 of the reported
# configurations; seed 0 already exists). Several workers can run at once on
# different GPUs: per-workload lock files keep them from duplicating runs.
# The queue is ordered by how central each configuration is to the report.
#
#   bash scripts/repeat_worker.sh 3        # GPU index
set -uo pipefail
cd "$(dirname "$0")/.."
GPU=$1
export PATH=/local2/data/yz5296/anaconda3_tea/envs/hpml_mas/bin:$PATH
export MAS_MODEL_DIR=${MAS_MODEL_DIR:-/local2/data/yz5296/models/Qwen3-4B-Instruct-2507}
export HF_HUB_OFFLINE=1 WANDB_SILENT=true TOKENIZERS_PARALLELISM=false WANDB_MODE=${WANDB_MODE:-offline}
run() { python scripts/run_suite.py "$@" --gpu "$GPU" --repeat 3 --skip-existing; }

# 1. Best configuration (FlashInfer, T1 and T1+T2) and the 11 GiB dense-vs-sparse comparison
run configs/midterm_fp8kv.yaml --engines apc_on_flashinfer_bf16
run configs/midterm_fp8kv.yaml --engines apc_on_flashinfer_bf16_kv11g --only dag-shared sparse_mad
# 2. T1 / T1+T2 one job at a time and under load (FlashAttention 2)
run configs/midterm_latency.yaml --engines apc_on --only dag
run configs/midterm_throughput.yaml --engines apc_on --only dag
run configs/midterm_mmlupro.yaml --engines apc_on --only dag
# 3. Sequential baselines (longest runs)
run configs/midterm_latency.yaml --engines apc_on --only sequential
run configs/midterm_throughput.yaml --engines apc_on --only sequential
touch results/logs/repeat_worker_finished
echo WORKER_DONE
