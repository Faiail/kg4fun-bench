#!/bin/bash

mkdir -p outs/optimize/gnn/hetero/node/dataset1/hybrid
echo "OPTIMIZE HETERO GNN NODE DATASET1 HYBRID (GATv2)"

condor_submit JobBatchName=opt_hgnn_node_d1_hyb_gat ./condor/launch ARGS="optimize --parameters=configs/optimize/gnn/hetero/node/dataset1/hybrid/optimize_gat.yaml --cls OptunaOptimizer" OUT="outs/optimize/gnn/hetero/node/dataset1/hybrid/optimize_gat.out" ERR="outs/optimize/gnn/hetero/node/dataset1/hybrid/optimize_gat.out" LOG="outs/optimize/gnn/hetero/node/dataset1/hybrid/optimize_gat.log"
