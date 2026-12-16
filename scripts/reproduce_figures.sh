#!/usr/bin/env bash
set -euo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/reproduce_figures.sh [OUTPUT_DIR]

Reproduce the complete A3 Tokens vs. GPU Time figure from results/runs.
Writes PDF, PNG, and SVG to OUTPUT_DIR/figures and two CSVs to
OUTPUT_DIR/tables. By default, a fresh temporary directory is used.

Set PYTHON to the Python executable from the project's CPU analysis environment.
HELP
}

if (( $# > 1 )); then
    usage >&2
    exit 2
fi
case "${1:-}" in
    -h|--help)
        usage
        exit 0
        ;;
    -*)
        usage >&2
        exit 2
        ;;
esac

repo_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." >/dev/null && pwd)"
output_dir="${1:-$(mktemp -d "${TMPDIR:-/tmp}/hpml-a3.XXXXXXXX")}"
"${PYTHON:-python}" "$repo_root/scripts/tokens_vs_gpu_time.py" \
    --figure-dir "$output_dir/figures" --table-dir "$output_dir/tables"

printf 'Main figure and source tables: %s\n' "$output_dir"
