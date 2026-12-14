#!/usr/bin/env bash
set -euo pipefail

mkdir -p outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge
echo "WIKIMUSA D2_TO_WIKIMUSA GNN/HOMO EDGE"

condor_submit JobBatchName=wm_d2_to_wikimusa_gnn_homo_edge_gat ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d2_to_wikimusa/gnn/homo/edge/gat.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/gat.out" ERR="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/gat.out" LOG="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/gat.log"
condor_submit JobBatchName=wm_d2_to_wikimusa_gnn_homo_edge_gine ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d2_to_wikimusa/gnn/homo/edge/gine.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/gine.out" ERR="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/gine.out" LOG="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/gine.log"
condor_submit JobBatchName=wm_d2_to_wikimusa_gnn_homo_edge_resgated ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d2_to_wikimusa/gnn/homo/edge/resgated.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/resgated.out" ERR="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/resgated.out" LOG="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/resgated.log"
condor_submit JobBatchName=wm_d2_to_wikimusa_gnn_homo_edge_transformer ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d2_to_wikimusa/gnn/homo/edge/transformer.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/transformer.out" ERR="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/transformer.out" LOG="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/edge/transformer.log"
