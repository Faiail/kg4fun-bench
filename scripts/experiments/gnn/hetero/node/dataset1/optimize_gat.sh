#!/bin/bash

mkdir -p outs/experiments/gnn/hetero/node/dataset1/hybrid
echo "OPTIMIZE HETERO GNN NODE DATASET1 HYBRID (GATv2)"

condor_submit JobBatchName=opt_hgnn_node_d1_hyb_gat ./condor/launch ARGS="optimize --parameters=configs/experiment/gnn/hetero/node/dataset1/hybrid/optimize_gat.yaml --cls OptunaOptimizer" OUT="outs/experiments/gnn/hetero/node/dataset1/hybrid/optimize_gat.out" ERR="outs/experiments/gnn/hetero/node/dataset1/hybrid/optimize_gat.out" LOG="outs/experiments/gnn/hetero/node/dataset1/hybrid/optimize_gat.log"
