#!/bin/bash

mkdir -p outs/experiments/gnn/node/dataset1/dedicated_hybrid
echo "GNN NODE DATASET1 DEDICATED HYBRID"

condor_submit JobBatchName=gnn_node_d1_hyb_ded_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/dedicated_gat.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/dedicated_hybrid/gat.out" ERR="outs/experiments/gnn/node/dataset1/dedicated_hybrid/gat.out" LOG="outs/experiments/gnn/node/dataset1/dedicated_hybrid/gat.log"

condor_submit JobBatchName=gnn_node_d1_hyb_ded_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/dedicated_gin.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/dedicated_hybrid/gin.out" ERR="outs/experiments/gnn/node/dataset1/dedicated_hybrid/gin.out" LOG="outs/experiments/gnn/node/dataset1/dedicated_hybrid/gin.log"

condor_submit JobBatchName=gnn_node_d1_hyb_ded_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/dedicated_graphsage.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/dedicated_hybrid/graphsage.out" ERR="outs/experiments/gnn/node/dataset1/dedicated_hybrid/graphsage.out" LOG="outs/experiments/gnn/node/dataset1/dedicated_hybrid/graphsage.log"

condor_submit JobBatchName=gnn_node_d1_hyb_ded_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/dedicated_transformer.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/dedicated_hybrid/transformer.out" ERR="outs/experiments/gnn/node/dataset1/dedicated_hybrid/transformer.out" LOG="outs/experiments/gnn/node/dataset1/dedicated_hybrid/transformer.log"
