#!/bin/bash
set -e

mkdir -p outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete
echo "CROSS-DATASET D2_TO_D1 GNN/HOMO COMPLETE"

condor_submit JobBatchName=cd_d2_to_d1_gnn_homo_complete_gat ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/gnn/homo/complete/gat.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/gat.out" ERR="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/gat.out" LOG="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/gat.log"
condor_submit JobBatchName=cd_d2_to_d1_gnn_homo_complete_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/gnn/homo/complete/gine.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/gine.out" ERR="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/gine.out" LOG="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/gine.log"
condor_submit JobBatchName=cd_d2_to_d1_gnn_homo_complete_resgated ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/gnn/homo/complete/resgated.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/resgated.out" ERR="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/resgated.out" LOG="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/resgated.log"
condor_submit JobBatchName=cd_d2_to_d1_gnn_homo_complete_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/gnn/homo/complete/transformer.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/transformer.out" ERR="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/transformer.out" LOG="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/complete/transformer.log"
