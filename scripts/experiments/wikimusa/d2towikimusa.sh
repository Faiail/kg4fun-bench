#!/usr/bin/env bash
# ==============================================================================
# Submit All D2 -> Wikimusa Zero-Shot Evaluation Jobs to HTCondor (72 Jobs)
#
# Usage:
#   ./scripts/experiments/wikimusa/d2towikimusa.sh [OPTIONS]
#
# Options:
#   -f, --family FAMILY   text, gnn/hetero, gnn/homo, multimodal, or all (default: all)
#   -t, --task TASK       node, edge, complete, or all (default: all)
#   -m, --model MODEL     specific model stem filter, or all (default: all)
#   --dry-run             Print condor_submit commands without submitting
#   -h, --help            Show this help message
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

DIRECTION="d2_to_wikimusa"
FAMILY_FILTER="all"
TASK_FILTER="all"
MODEL_FILTER="all"
DRY_RUN=false

show_help() {
  cat << EOF
Usage: $(basename "$0") [OPTIONS]

Submit ${DIRECTION} zero-shot evaluation jobs to HTCondor.

Options:
  -f, --family FAMILY     text, gnn/hetero, gnn/homo, multimodal, or all
  -t, --task TASK         node, edge, complete, or all
  -m, --model MODEL       Model stem filter (default: all)
  --dry-run               Print condor_submit commands without submitting
  -h, --help              Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -f|--family) FAMILY_FILTER="$2"; shift 2 ;;
    -t|--task)   TASK_FILTER="$2"; shift 2 ;;
    -m|--model)  MODEL_FILTER="$2"; shift 2 ;;
    --dry-run)   DRY_RUN=true; shift ;;
    -h|--help)   show_help; exit 0 ;;
    *) echo "Unknown option: $1" >&2; show_help; exit 1 ;;
  esac
done

FAMILIES=("text" "gnn/hetero" "gnn/homo" "multimodal")
TASKS=("node" "edge" "complete")

validate_item() {
  local item="$1"; shift
  [[ "$item" == "all" ]] && return 0
  for v in "$@"; do [[ "$v" == "$item" ]] && return 0; done
  echo "Error: Invalid value '$item'. Expected one of: $* all" >&2
  exit 1
}

validate_item "$FAMILY_FILTER" "${FAMILIES[@]}"
validate_item "$TASK_FILTER" "${TASKS[@]}"

CONDOR_LAUNCH="./condor/launch"
if [[ ! -f "$CONDOR_LAUNCH" ]]; then
  echo "Error: HTCondor launch file '$CONDOR_LAUNCH' not found in $(pwd)." >&2
  exit 1
fi

COUNT=0
TOTAL_JOBS=0

echo "=================================================================="
echo "  D2 -> WIKIMUSA ZERO-SHOT EVALUATION LAUNCHER"
echo "  Mode:    $([ "$DRY_RUN" = true ] && echo "DRY-RUN (no jobs submitted)" || echo "SUBMITTING TO CONDOR")"
echo "  Filters: family=${FAMILY_FILTER}, task=${TASK_FILTER}, model=${MODEL_FILTER}"
echo "=================================================================="

for fam in "${FAMILIES[@]}"; do
  [[ "$FAMILY_FILTER" != "all" && "$FAMILY_FILTER" != "$fam" ]] && continue
  for task in "${TASKS[@]}"; do
    [[ "$TASK_FILTER" != "all" && "$TASK_FILTER" != "$task" ]] && continue

    SLICE_SH="scripts/experiments/wikimusa/${DIRECTION}/${fam}/${task}.sh"
    if [[ ! -f "$SLICE_SH" ]]; then
      echo "Warning: missing ${SLICE_SH}, skipping..." >&2
      continue
    fi

    OUT_DIR="outs/experiments/wikimusa/${DIRECTION}/${fam}/${task}"
    [[ "$DRY_RUN" != true ]] && mkdir -p "$OUT_DIR"

    while IFS= read -r line; do
      [[ "$line" != condor_submit* ]] && continue
      cfg_file=$(echo "$line" | sed -n 's/.*--parameters[= ]\([^ ]*\).*/\1/p')
      model_stem=$(basename "$cfg_file" .yaml)
      [[ "$MODEL_FILTER" != "all" && "$MODEL_FILTER" != "$model_stem" ]] && continue

      TOTAL_JOBS=$((TOTAL_JOBS + 1))
      if [[ "$DRY_RUN" == true ]]; then
        echo "[DRY-RUN] ${line}"
      else
        echo "Submitting: ${cfg_file}"
        eval "$line"
        COUNT=$((COUNT + 1))
      fi
    done < "$SLICE_SH"
  done
done

echo "=================================================================="
if [[ "$DRY_RUN" == true ]]; then
  echo "Dry run complete. Verified ${TOTAL_JOBS} matching evaluation job(s)."
else
  echo "Submission complete. Successfully submitted ${COUNT} / ${TOTAL_JOBS} job(s)."
fi
echo "=================================================================="
