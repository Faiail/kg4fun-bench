#!/bin/bash

mkdir -p outs/experiments/gnn/node/dataset1/shared_inductive
echo "OPTIMIZE GNN NODE DATASET1 SHARED INDUCTIVE (GATv2)"

condor_submit JobBatchName=opt_gnn_node_d1_ind_shr_gat ./condor/launch ARGS="optimize --parameters=configs/experiment/gnn/node/dataset1/inductive/optimize_shared_gat.yaml --cls OptunaOptimizer" OUT="outs/experiments/gnn/node/dataset1/shared_inductive/optimize_gat.out" ERR="outs/experiments/gnn/node/dataset1/shared_inductive/optimize_gat.out" LOG="outs/experiments/gnn/node/dataset1/shared_inductive/optimize_gat.log"
