#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-.venv/bin/python}"
STEP="all"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --step)
      STEP="$2"
      shift 2
      ;;
    -h|--help)
      echo "Usage: $(basename "$0") [--step all|graph|features|logmap|ontomap]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

run_graph() {
  echo "=== 1/4 Converting Wikimusa Hetero & Homo Graphs ==="
  "${PYTHON_BIN}" main.py preprocess --parameters configs/preprocess/graph/hetero/schema/wikimusa.yaml --cls HeteroSchemaConverter
  "${PYTHON_BIN}" main.py preprocess --parameters configs/preprocess/graph/hetero/input_kg/wikimusa.yaml --cls HeteroInputKGConverter

  "${PYTHON_BIN}" main.py preprocess --parameters configs/preprocess/graph/homo/schema/wikimusa.yaml --cls HomoSchemaConverter
  "${PYTHON_BIN}" main.py preprocess --parameters configs/preprocess/graph/homo/input_kg/wikimusa.yaml --cls HomoInputKGConverter
}

run_features() {
  echo "=== 2/4 Extracting Wikimusa BGE Graph Features ==="
  for target in schema:Class schema:Relation input_kg:Node input_kg:Edge input_kg:MetaEdge; do
    part="${target%%:*}"
    node_t="${target##*:}"
    "${PYTHON_BIN}" main.py preprocess \
      --parameters "configs/preprocess/graph/hetero/features/bge/wikimusa/${part}/${node_t}.yaml" \
      --cls NodeFeatureExtractor
  done

  for target in schema:Node schema:Edge input_kg:Node input_kg:Edge; do
    part="${target%%:*}"
    node_t="${target##*:}"
    "${PYTHON_BIN}" main.py preprocess \
      --parameters "configs/preprocess/graph/homo/features/bge/wikimusa/${part}/${node_t}.yaml" \
      --cls NodeFeatureExtractor
  done
}

run_logmap() {
  echo "=== 3/4 Running Wikimusa LogMap Preprocessing ==="
  "${PYTHON_BIN}" main.py preprocess --parameters configs/preprocess/logmap/wikimusa.yaml --cls LogMapPreprocessor
}

run_ontomap() {
  echo "=== 4/4 Running Wikimusa OntoMap Preprocessing ==="
  "${PYTHON_BIN}" main.py preprocess --parameters configs/preprocess/ontomap/wikimusa/input_kg.yaml --cls OntomapStartingKG4FUNProcessor
  "${PYTHON_BIN}" main.py preprocess --parameters configs/preprocess/ontomap/wikimusa/schema.yaml --cls OntomapSchemaKG4FUNProcessor
  "${PYTHON_BIN}" main.py preprocess --parameters configs/preprocess/ontomap/wikimusa/alignment.yaml --cls OntomapKG4FUNAlignmentProcessor
}

case "${STEP}" in
  all)
    run_graph
    run_features
    run_logmap
    run_ontomap
    ;;
  graph)    run_graph ;;
  features) run_features ;;
  logmap)   run_logmap ;;
  ontomap)  run_ontomap ;;
  *)
    echo "Invalid --step '${STEP}'. Expected: all, graph, features, logmap, ontomap" >&2
    exit 1
    ;;
esac

echo "Wikimusa preprocessing (${STEP}) completed successfully!"
