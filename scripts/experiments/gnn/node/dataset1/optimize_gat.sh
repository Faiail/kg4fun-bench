#!/bin/bash

mkdir -p outs/experiments/gnn/node/dataset1/hybrid
echo "OPTIMIZE GNN NODE DATASET1 HYBRID (GATv2)"

condor_submit JobBatchName=opt_gnn_node_d1_hyb_gat ./condor/launch ARGS="optimize --parameters=configs/experiment/gnn/node/dataset1/hybrid/optimize_gat.yaml --cls OptunaOptimizer" OUT="outs/experiments/gnn/node/dataset1/hybrid/optimize_gat.out" ERR="outs/experiments/gnn/node/dataset1/hybrid/optimize_gat.out" LOG="outs/experiments/gnn/node/dataset1/hybrid/optimize_gat.log"
