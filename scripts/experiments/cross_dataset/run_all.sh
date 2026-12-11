#!/usr/bin/env bash
# ==============================================================================
# Launch Cross-Dataset Inductive Evaluation (d1 -> d2 and d2 -> d1) on HTCondor
#
# Evaluates all 144 trained inductive checkpoints on the opposite dataset split:
#   Directions: d1_to_d2, d2_to_d1
#   Families:   text, gnn/hetero, gnn/homo, multimodal
#   Tasks:      node, edge, complete
#
# Usage:
#   ./scripts/experiments/cross_dataset/run_all.sh [options]
#   ./scripts/experiments/cross_dataset/run_all.sh [direction] [family] [task] [model]
#
# Examples:
#   ./scripts/experiments/cross_dataset/run_all.sh --dry-run
#   ./scripts/experiments/cross_dataset/run_all.sh -d d1_to_d2 -f multimodal --dry-run
#   ./scripts/experiments/cross_dataset/run_all.sh -f text -t complete -m shared_bge
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

DIR_FILTER="all"
FAMILY_FILTER="all"
TASK_FILTER="all"
MODEL_FILTER="all"
DRY_RUN=false

show_help() {
  cat << EOF
Usage: $(basename "$0") [OPTIONS] [DIRECTION] [FAMILY] [TASK] [MODEL]

Submit Cross-Dataset Inductive evaluation (cli test) jobs to HTCondor.

Positional arguments (optional):
  DIRECTION   d1_to_d2, d2_to_d1, or all (default: all)
  FAMILY      text, gnn/hetero, gnn/homo, multimodal, or all (default: all)
  TASK        node, edge, complete, or all (default: all)
  MODEL       specific model stem (e.g. shared_bge, bienc_gine), or all (default: all)

Options:
  -d, --direction DIR     Direction: d1_to_d2, d2_to_d1, or all
  -f, --family FAMILY     Family: text, gnn/hetero, gnn/homo, multimodal, or all
  -t, --task TASK         Task: node, edge, complete, or all
  -m, --model MODEL       Model stem filter (default: all)
  --dry-run               Print condor_submit commands without submitting
  -h, --help              Show this help message and exit
EOF
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -d|--direction)
      DIR_FILTER="$2"
      shift 2
      ;;
    -f|--family)
      FAMILY_FILTER="$2"
      shift 2
      ;;
    -t|--task)
      TASK_FILTER="$2"
      shift 2
      ;;
    -m|--model)
      MODEL_FILTER="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=true
      shift
      ;;
    -h|--help)
      show_help
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      show_help
      exit 1
      ;;
    *)
      POSITIONAL+=("$1")
      shift
      ;;
  esac
done

[[ ${#POSITIONAL[@]} -ge 1 && "$DIR_FILTER" == "all" ]] && DIR_FILTER="${POSITIONAL[0]}"
[[ ${#POSITIONAL[@]} -ge 2 && "$FAMILY_FILTER" == "all" ]] && FAMILY_FILTER="${POSITIONAL[1]}"
[[ ${#POSITIONAL[@]} -ge 3 && "$TASK_FILTER" == "all" ]] && TASK_FILTER="${POSITIONAL[2]}"
[[ ${#POSITIONAL[@]} -ge 4 && "$MODEL_FILTER" == "all" ]] && MODEL_FILTER="${POSITIONAL[3]}"

DIRECTIONS=("d1_to_d2" "d2_to_d1")
FAMILIES=("text" "gnn/hetero" "gnn/homo" "multimodal")
TASKS=("node" "edge" "complete")

validate_item() {
  local item="$1"
  shift
  local valid_items=("$@")
  [[ "$item" == "all" ]] && return 0
  for v in "${valid_items[@]}"; do
    [[ "$v" == "$item" ]] && return 0
  done
  echo "Error: Invalid value '$item'. Expected one of: ${valid_items[*]} all" >&2
  exit 1
}

validate_item "$DIR_FILTER" "${DIRECTIONS[@]}"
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
echo "  CROSS-DATASET INDUCTIVE EVALUATION (d1 <-> d2) HPC LAUNCHER"
echo "  Mode:    $([ "$DRY_RUN" = true ] && echo "DRY-RUN (no jobs submitted)" || echo "SUBMITTING TO CONDOR")"
echo "  Filters: direction=${DIR_FILTER}, family=${FAMILY_FILTER}, task=${TASK_FILTER}, model=${MODEL_FILTER}"
echo "=================================================================="

for dir in "${DIRECTIONS[@]}"; do
  [[ "$DIR_FILTER" != "all" && "$DIR_FILTER" != "$dir" ]] && continue
  for fam in "${FAMILIES[@]}"; do
    [[ "$FAMILY_FILTER" != "all" && "$FAMILY_FILTER" != "$fam" ]] && continue
    for task in "${TASKS[@]}"; do
      [[ "$TASK_FILTER" != "all" && "$TASK_FILTER" != "$task" ]] && continue

      SLICE_SH="scripts/experiments/cross_dataset/${dir}/${fam}/${task}.sh"
      if [[ ! -f "$SLICE_SH" ]]; then
        echo "Warning: missing ${SLICE_SH}, skipping..." >&2
        continue
      fi

      OUT_DIR="outs/experiments/cross_dataset/${dir}/${fam}/${task}"
      if [[ "$DRY_RUN" != true ]]; then
        mkdir -p "$OUT_DIR"
      fi

      while IFS= read -r line; do
        [[ "$line" != condor_submit* ]] && continue
        cfg_file=$(echo "$line" | sed -n 's/.*--parameters=\([^ ]*\).*/\1/p')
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
done

echo "=================================================================="
if [[ "$DRY_RUN" == true ]]; then
  echo "Dry run complete. Verified ${TOTAL_JOBS} matching evaluation job(s)."
else
  echo "Submission complete. Successfully submitted ${COUNT} / ${TOTAL_JOBS} job(s)."
fi
echo "=================================================================="
