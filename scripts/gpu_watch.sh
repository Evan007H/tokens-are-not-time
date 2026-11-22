#!/usr/bin/env bash
# Start repeat workers on GPUs that become free (under 1 GB used on two
# consecutive checks, 2 minutes apart), up to MAX workers in total. Stops once
# any worker has finished its queue, because by then every run is done or claimed.
#
#   MAX=4 bash scripts/gpu_watch.sh
set -uo pipefail
cd "$(dirname "$0")/.."
MAX=${MAX:-4}
declare -A seen_free
while [ ! -f results/logs/repeat_worker_finished ]; do
  running=$(pgrep -fc "[r]epeat_worker.sh")
  for g in $(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F', ' '$2 < 1000 {print $1}'); do
    if [ "${seen_free[$g]:-0}" = 1 ] && [ "$running" -lt "$MAX" ] && ! pgrep -f "[r]epeat_worker.sh $g\$" >/dev/null; then
      echo "$(date +%T) starting worker on GPU $g"
      nohup bash scripts/repeat_worker.sh "$g" > "results/logs/repeat_gpu$g.log" 2>&1 &
      running=$((running + 1))
      seen_free[$g]=0
    else
      seen_free[$g]=1
    fi
  done
  for g in "${!seen_free[@]}"; do
    nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1 >= 1000 {exit 1}' || seen_free[$g]=0
  done
  sleep 120
done
echo "$(date +%T) a worker finished its queue; watcher exiting"
