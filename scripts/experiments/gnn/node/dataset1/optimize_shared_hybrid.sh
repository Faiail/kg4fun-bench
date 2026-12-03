#!/bin/bash

mkdir -p outs/experiments/gnn/node/dataset1/shared_hybrid
echo "OPTIMIZE GNN NODE DATASET1 SHARED HYBRID (GATv2)"

condor_submit JobBatchName=opt_gnn_node_d1_hyb_shr_gat ./condor/launch ARGS="optimize --parameters=configs/experiment/gnn/node/dataset1/hybrid/optimize_shared_gat.yaml --cls OptunaOptimizer" OUT="outs/experiments/gnn/node/dataset1/shared_hybrid/optimize_gat.out" ERR="outs/experiments/gnn/node/dataset1/shared_hybrid/optimize_gat.out" LOG="outs/experiments/gnn/node/dataset1/shared_hybrid/optimize_gat.log"
