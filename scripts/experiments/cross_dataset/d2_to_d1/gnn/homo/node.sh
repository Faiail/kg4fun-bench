#!/bin/bash
set -e

mkdir -p outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node
echo "CROSS-DATASET D2_TO_D1 GNN/HOMO NODE"

condor_submit JobBatchName=cd_d2_to_d1_gnn_homo_node_gat ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/gnn/homo/node/gat.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/gat.out" ERR="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/gat.out" LOG="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/gat.log"
condor_submit JobBatchName=cd_d2_to_d1_gnn_homo_node_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/gnn/homo/node/gine.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/gine.out" ERR="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/gine.out" LOG="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/gine.log"
condor_submit JobBatchName=cd_d2_to_d1_gnn_homo_node_resgated ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/gnn/homo/node/resgated.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/resgated.out" ERR="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/resgated.out" LOG="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/resgated.log"
condor_submit JobBatchName=cd_d2_to_d1_gnn_homo_node_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/gnn/homo/node/transformer.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/transformer.out" ERR="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/transformer.out" LOG="outs/experiments/cross_dataset/d2_to_d1/gnn/homo/node/transformer.log"
