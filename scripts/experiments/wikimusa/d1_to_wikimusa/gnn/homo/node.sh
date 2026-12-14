#!/usr/bin/env bash
set -euo pipefail

mkdir -p outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node
echo "WIKIMUSA D1_TO_WIKIMUSA GNN/HOMO NODE"

condor_submit JobBatchName=wm_d1_to_wikimusa_gnn_homo_node_gat ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d1_to_wikimusa/gnn/homo/node/gat.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/gat.out" ERR="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/gat.out" LOG="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/gat.log"
condor_submit JobBatchName=wm_d1_to_wikimusa_gnn_homo_node_gine ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d1_to_wikimusa/gnn/homo/node/gine.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/gine.out" ERR="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/gine.out" LOG="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/gine.log"
condor_submit JobBatchName=wm_d1_to_wikimusa_gnn_homo_node_resgated ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d1_to_wikimusa/gnn/homo/node/resgated.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/resgated.out" ERR="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/resgated.out" LOG="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/resgated.log"
condor_submit JobBatchName=wm_d1_to_wikimusa_gnn_homo_node_transformer ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d1_to_wikimusa/gnn/homo/node/transformer.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/transformer.out" ERR="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/transformer.out" LOG="outs/experiments/wikimusa/d1_to_wikimusa/gnn/homo/node/transformer.log"
