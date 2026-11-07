#!/usr/bin/env bash
# Upload offline W&B runs to the team project.
#   wandb login                       # once, with the team member's API key
#   bash scripts/wandb_sync.sh [entity]
# The project is "tokens-are-not-time"; pass the team entity (W&B team name) to
# put the runs in a shared workspace that the teaching staff can be invited to.
set -euo pipefail
cd "$(dirname "$0")/.."
ENTITY=${1:-}
ARGS=(--project tokens-are-not-time --yes)
[ -n "$ENTITY" ] && ARGS+=(--entity "$ENTITY")
shopt -s nullglob
runs=(results/wandb/wandb/offline-run-*)
echo "syncing ${#runs[@]} offline runs"
# Already-synced runs are skipped, so the script can be rerun after new experiments.
wandb sync "${ARGS[@]}" "${runs[@]}"
