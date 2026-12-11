#!/bin/bash
set -e

mkdir -p outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node
echo "CROSS-DATASET D1_TO_D2 GNN/HOMO NODE"

condor_submit JobBatchName=cd_d1_to_d2_gnn_homo_node_gat ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/gnn/homo/node/gat.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/gat.out" ERR="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/gat.out" LOG="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/gat.log"
condor_submit JobBatchName=cd_d1_to_d2_gnn_homo_node_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/gnn/homo/node/gine.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/gine.out" ERR="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/gine.out" LOG="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/gine.log"
condor_submit JobBatchName=cd_d1_to_d2_gnn_homo_node_resgated ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/gnn/homo/node/resgated.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/resgated.out" ERR="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/resgated.out" LOG="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/resgated.log"
condor_submit JobBatchName=cd_d1_to_d2_gnn_homo_node_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/gnn/homo/node/transformer.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/transformer.out" ERR="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/transformer.out" LOG="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/node/transformer.log"
