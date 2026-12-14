#!/usr/bin/env bash
set -euo pipefail

mkdir -p outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete
echo "WIKIMUSA D2_TO_WIKIMUSA GNN/HOMO COMPLETE"

condor_submit JobBatchName=wm_d2_to_wikimusa_gnn_homo_complete_gat ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d2_to_wikimusa/gnn/homo/complete/gat.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/gat.out" ERR="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/gat.out" LOG="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/gat.log"
condor_submit JobBatchName=wm_d2_to_wikimusa_gnn_homo_complete_gine ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d2_to_wikimusa/gnn/homo/complete/gine.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/gine.out" ERR="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/gine.out" LOG="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/gine.log"
condor_submit JobBatchName=wm_d2_to_wikimusa_gnn_homo_complete_resgated ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d2_to_wikimusa/gnn/homo/complete/resgated.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/resgated.out" ERR="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/resgated.out" LOG="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/resgated.log"
condor_submit JobBatchName=wm_d2_to_wikimusa_gnn_homo_complete_transformer ./condor/launch ARGS="test --parameters=configs/experiment/wikimusa/d2_to_wikimusa/gnn/homo/complete/transformer.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/transformer.out" ERR="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/transformer.out" LOG="outs/experiments/wikimusa/d2_to_wikimusa/gnn/homo/complete/transformer.log"
