#!/bin/bash
set -e

mkdir -p outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge
echo "CROSS-DATASET D1_TO_D2 GNN/HOMO EDGE"

condor_submit JobBatchName=cd_d1_to_d2_gnn_homo_edge_gat ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/gnn/homo/edge/gat.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/gat.out" ERR="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/gat.out" LOG="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/gat.log"
condor_submit JobBatchName=cd_d1_to_d2_gnn_homo_edge_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/gnn/homo/edge/gine.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/gine.out" ERR="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/gine.out" LOG="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/gine.log"
condor_submit JobBatchName=cd_d1_to_d2_gnn_homo_edge_resgated ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/gnn/homo/edge/resgated.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/resgated.out" ERR="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/resgated.out" LOG="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/resgated.log"
condor_submit JobBatchName=cd_d1_to_d2_gnn_homo_edge_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/gnn/homo/edge/transformer.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/transformer.out" ERR="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/transformer.out" LOG="outs/experiments/cross_dataset/d1_to_d2/gnn/homo/edge/transformer.log"
