#!/bin/bash

mkdir -p outs/optimize/gnn/homo/node/dataset1/inductive
echo "OPTIMIZE HOMO GNN NODE DATASET1 INDUCTIVE (GATv2)"

condor_submit JobBatchName=opt_mgnn_node_d1_ind_gat ./condor/launch ARGS="optimize --parameters=configs/optimize/gnn/homo/node/dataset1/inductive/optimize_gat.yaml --cls OptunaOptimizer" OUT="outs/optimize/gnn/homo/node/dataset1/inductive/optimize_gat.out" ERR="outs/optimize/gnn/homo/node/dataset1/inductive/optimize_gat.out" LOG="outs/optimize/gnn/homo/node/dataset1/inductive/optimize_gat.log"
