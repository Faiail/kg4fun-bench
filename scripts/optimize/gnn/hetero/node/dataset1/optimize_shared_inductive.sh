#!/bin/bash

mkdir -p outs/optimize/gnn/hetero/node/dataset1/shared_inductive
echo "OPTIMIZE HETERO GNN NODE DATASET1 SHARED INDUCTIVE (GATv2)"

condor_submit JobBatchName=opt_hgnn_node_d1_ind_shr_gat ./condor/launch ARGS="optimize --parameters=configs/optimize/gnn/hetero/node/dataset1/inductive/optimize_shared_gat.yaml --cls OptunaOptimizer" OUT="outs/optimize/gnn/hetero/node/dataset1/shared_inductive/optimize_gat.out" ERR="outs/optimize/gnn/hetero/node/dataset1/shared_inductive/optimize_gat.out" LOG="outs/optimize/gnn/hetero/node/dataset1/shared_inductive/optimize_gat.log"
