#!/bin/bash
set -e

# Always run from the project root directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${PROJECT_ROOT}"

# Optional filters:
#   ./scripts/experiments/gnn/hetero/run_all.sh                 -> all 24 scripts (96 jobs)
#   ./scripts/experiments/gnn/hetero/run_all.sh shared          -> only shared (48 jobs)
#   ./scripts/experiments/gnn/hetero/run_all.sh dedicated node  -> only dedicated node (16 jobs)
MODE_FILTER="${1:-all}"
TASK_FILTER="${2:-all}"

if [ "${MODE_FILTER}" = "all" ]; then
    MODES=("dedicated" "shared")
else
    MODES=("${MODE_FILTER}")
fi

if [ "${TASK_FILTER}" = "all" ]; then
    TASKS=("node" "edge" "complete")
else
    TASKS=("${TASK_FILTER}")
fi

DATASETS=("dataset1" "dataset2")
SPLITS=("hybrid" "inductive")

count=0
for mode in "${MODES[@]}"; do
    for task in "${TASKS[@]}"; do
        for ds in "${DATASETS[@]}"; do
            for split in "${SPLITS[@]}"; do
                script="scripts/experiments/gnn/hetero/${task}/${ds}/${mode}_${split}.sh"
                if [ ! -f "${script}" ]; then
                    echo "Warning: missing ${script}, skipping..."
                    continue
                fi
                echo "=========================================================="
                echo "Submitting: ${script}"
                echo "=========================================================="
                bash "${script}"
                count=$((count + 1))
            done
        done
    done
done

echo "Done! Submitted ${count} hetero GNN script(s) ($((count * 4)) Condor jobs)."
