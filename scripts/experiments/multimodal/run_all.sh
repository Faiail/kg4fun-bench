#!/usr/bin/env bash
# ==============================================================================
# Launch Multimodal (Text + Homogeneous KG) Experiments on HTCondor HPC
#
# Covers all 48 multimodal experiments:
#   Tasks:    node, edge, complete
#   Datasets: dataset1, dataset2
#   Splits:   hybrid, inductive
#   Fusions:  bienc, cross
#   GNNs:     gine, transformer
#
# Usage:
#   ./scripts/experiments/multimodal/run_all.sh [options]
#   ./scripts/experiments/multimodal/run_all.sh [task] [dataset] [split] [fusion] [gnn]
#
# Examples:
#   ./scripts/experiments/multimodal/run_all.sh --dry-run
#   ./scripts/experiments/multimodal/run_all.sh complete --dry-run
#   ./scripts/experiments/multimodal/run_all.sh -t complete -f bienc -g gine
#   ./scripts/experiments/multimodal/run_all.sh -d dataset2 -s inductive
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
cd "${PROJECT_ROOT}"

TASK_FILTER="all"
DATASET_FILTER="all"
SPLIT_FILTER="all"
FUSION_FILTER="all"
GNN_FILTER="all"
DRY_RUN=false

show_help() {
  cat << EOF
Usage: $(basename "$0") [OPTIONS] [TASK] [DATASET] [SPLIT] [FUSION] [GNN]

Submit Multimodal (BGE + Homogeneous KG) experiments to HTCondor.

Positional arguments (optional):
  TASK        node, edge, complete, or all (default: all)
  DATASET     dataset1, dataset2, or all (default: all)
  SPLIT       hybrid, inductive, or all (default: all)
  FUSION      bienc, cross, or all (default: all)
  GNN         gine, transformer, or all (default: all)

Options:
  -t, --task TASK         Task: node, edge, complete, or all
  -d, --dataset DATASET   Dataset: dataset1, dataset2, or all
  -s, --split SPLIT       Split: hybrid, inductive, or all
  -f, --fusion FUSION     Text fusion branch: bienc, cross, or all
  -g, --gnn GNN           KG backbone: gine, transformer, or all
  --dry-run               Print condor_submit commands without submitting
  -h, --help              Show this help message and exit
EOF
}

POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -t|--task)
      TASK_FILTER="$2"
      shift 2
      ;;
    -d|--dataset)
      DATASET_FILTER="$2"
      shift 2
      ;;
    -s|--split)
      SPLIT_FILTER="$2"
      shift 2
      ;;
    -f|--fusion)
      FUSION_FILTER="$2"
      shift 2
      ;;
    -g|--gnn)
      GNN_FILTER="$2"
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

[[ ${#POSITIONAL[@]} -ge 1 && "$TASK_FILTER" == "all" ]] && TASK_FILTER="${POSITIONAL[0]}"
[[ ${#POSITIONAL[@]} -ge 2 && "$DATASET_FILTER" == "all" ]] && DATASET_FILTER="${POSITIONAL[1]}"
[[ ${#POSITIONAL[@]} -ge 3 && "$SPLIT_FILTER" == "all" ]] && SPLIT_FILTER="${POSITIONAL[2]}"
[[ ${#POSITIONAL[@]} -ge 4 && "$FUSION_FILTER" == "all" ]] && FUSION_FILTER="${POSITIONAL[3]}"
[[ ${#POSITIONAL[@]} -ge 5 && "$GNN_FILTER" == "all" ]] && GNN_FILTER="${POSITIONAL[4]}"

TASKS=("node" "edge" "complete")
DATASETS=("dataset1" "dataset2")
SPLITS=("hybrid" "inductive")
FUSIONS=("bienc" "cross")
GNNS=("gine" "transformer")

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

validate_item "$TASK_FILTER" "${TASKS[@]}"
validate_item "$DATASET_FILTER" "${DATASETS[@]}"
validate_item "$SPLIT_FILTER" "${SPLITS[@]}"
validate_item "$FUSION_FILTER" "${FUSIONS[@]}"
validate_item "$GNN_FILTER" "${GNNS[@]}"

CONDOR_LAUNCH="./condor/launch"
if [[ ! -f "$CONDOR_LAUNCH" ]]; then
  echo "Error: HTCondor launch file '$CONDOR_LAUNCH' not found in $(pwd)." >&2
  exit 1
fi

COUNT=0
TOTAL_CONFIGS=0

echo "=================================================================="
echo "  MULTIMODAL (TEXT + HOMO KG) HPC SUBMIT LAUNCHER"
echo "  Mode:    $([ "$DRY_RUN" = true ] && echo "DRY-RUN (no jobs submitted)" || echo "SUBMITTING TO CONDOR")"
echo "  Filters: task=${TASK_FILTER}, dataset=${DATASET_FILTER}, split=${SPLIT_FILTER}, fusion=${FUSION_FILTER}, gnn=${GNN_FILTER}"
echo "=================================================================="

for task in "${TASKS[@]}"; do
  [[ "$TASK_FILTER" != "all" && "$TASK_FILTER" != "$task" ]] && continue

  if [[ "$task" == "complete" ]]; then
    RUN_CLS="MultimodalHomoCompleteRun"
  else
    RUN_CLS="MultimodalHomoSingleItemRun"
  fi

  for dataset in "${DATASETS[@]}"; do
    [[ "$DATASET_FILTER" != "all" && "$DATASET_FILTER" != "$dataset" ]] && continue

    for split in "${SPLITS[@]}"; do
      [[ "$SPLIT_FILTER" != "all" && "$SPLIT_FILTER" != "$split" ]] && continue

      OUT_DIR="outs/experiments/multimodal/${task}/${dataset}/${split}"
      if [[ "$DRY_RUN" != true ]]; then
        mkdir -p "$OUT_DIR"
      fi

      for fusion in "${FUSIONS[@]}"; do
        [[ "$FUSION_FILTER" != "all" && "$FUSION_FILTER" != "$fusion" ]] && continue

        for gnn in "${GNNS[@]}"; do
          [[ "$GNN_FILTER" != "all" && "$GNN_FILTER" != "$gnn" ]] && continue

          VARIANT="${fusion}_${gnn}"
          CONFIG="configs/experiment/multimodal/${task}/${dataset}/${split}/${VARIANT}.yaml"
          if [[ ! -f "$CONFIG" ]]; then
            echo "Warning: Config file '$CONFIG' not found! Skipping..." >&2
            continue
          fi

          BATCH_NAME="mm_${task}_${VARIANT}_${dataset}_${split}"
          OUT_FILE="${OUT_DIR}/${VARIANT}.out"
          LOG_FILE="${OUT_DIR}/${VARIANT}.log"

          TOTAL_CONFIGS=$((TOTAL_CONFIGS + 1))

          if [[ "$DRY_RUN" == true ]]; then
            echo "[DRY-RUN] condor_submit JobBatchName=${BATCH_NAME} ${CONDOR_LAUNCH} ARGS=\"experiment --parameters=${CONFIG} --cls ${RUN_CLS}\" OUT=\"${OUT_FILE}\" ERR=\"${OUT_FILE}\" LOG=\"${LOG_FILE}\""
          else
            echo "Submitting: ${BATCH_NAME} (${CONFIG})"
            condor_submit JobBatchName="${BATCH_NAME}" "${CONDOR_LAUNCH}" \
              ARGS="experiment --parameters=${CONFIG} --cls ${RUN_CLS}" \
              OUT="${OUT_FILE}" \
              ERR="${OUT_FILE}" \
              LOG="${LOG_FILE}"
            COUNT=$((COUNT + 1))
          fi
        done
      done
    done
  done
done

echo "=================================================================="
if [[ "$DRY_RUN" == true ]]; then
  echo "Dry run complete. Verified ${TOTAL_CONFIGS} matching experiment job(s)."
else
  echo "Submission complete. Successfully submitted ${COUNT} / ${TOTAL_CONFIGS} job(s)."
fi
echo "=================================================================="
