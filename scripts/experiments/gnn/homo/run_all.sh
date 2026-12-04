#!/bin/bash
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${PROJECT_ROOT}"

# Optional filter:
#   ./scripts/experiments/gnn/homo/run_all.sh          -> all 12 scripts (48 jobs)
#   ./scripts/experiments/gnn/homo/run_all.sh node     -> only node (16 jobs)
TASK_FILTER="${1:-all}"

if [ "${TASK_FILTER}" = "all" ]; then
    TASKS=("node" "edge" "complete")
else
    TASKS=("${TASK_FILTER}")
fi

DATASETS=("dataset1" "dataset2")
SPLITS=("hybrid" "inductive")

count=0
for task in "${TASKS[@]}"; do
    for ds in "${DATASETS[@]}"; do
        for split in "${SPLITS[@]}"; do
            script="scripts/experiments/gnn/homo/${task}/${ds}/${split}.sh"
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

echo "Done! Submitted ${count} homo GNN script(s) ($((count * 4)) Condor jobs)."
