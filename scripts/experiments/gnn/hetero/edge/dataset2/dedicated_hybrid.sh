#!/bin/bash

mkdir -p outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid
echo "HETERO GNN EDGE DATASET2 DEDICATED HYBRID"

condor_submit JobBatchName=hgnn_edge_d2_hyb_ded_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/edge/dataset2/hybrid/dedicated_gat.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/gat.out" ERR="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/gat.out" LOG="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/gat.log"

condor_submit JobBatchName=hgnn_edge_d2_hyb_ded_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/edge/dataset2/hybrid/dedicated_gin.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/gin.out" ERR="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/gin.out" LOG="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/gin.log"

condor_submit JobBatchName=hgnn_edge_d2_hyb_ded_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/edge/dataset2/hybrid/dedicated_graphsage.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/graphsage.out" ERR="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/graphsage.out" LOG="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/graphsage.log"

condor_submit JobBatchName=hgnn_edge_d2_hyb_ded_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/edge/dataset2/hybrid/dedicated_transformer.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/transformer.out" ERR="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/transformer.out" LOG="outs/experiments/gnn/hetero/edge/dataset2/dedicated_hybrid/transformer.log"
