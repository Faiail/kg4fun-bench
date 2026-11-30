#!/bin/bash

mkdir -p outs/experiments/gnn/node/dataset1/hybrid
echo "GNN NODE DATASET1 HYBRID"

condor_submit JobBatchName=gnn_node_d1_hyb_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/shared_gat.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/hybrid/gat.out" ERR="outs/experiments/gnn/node/dataset1/hybrid/gat.out" LOG="outs/experiments/gnn/node/dataset1/hybrid/gat.log"

condor_submit JobBatchName=gnn_node_d1_hyb_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/shared_gin.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/hybrid/gin.out" ERR="outs/experiments/gnn/node/dataset1/hybrid/gin.out" LOG="outs/experiments/gnn/node/dataset1/hybrid/gin.log"

condor_submit JobBatchName=gnn_node_d1_hyb_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/shared_graphsage.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/hybrid/graphsage.out" ERR="outs/experiments/gnn/node/dataset1/hybrid/graphsage.out" LOG="outs/experiments/gnn/node/dataset1/hybrid/graphsage.log"

condor_submit JobBatchName=gnn_node_d1_hyb_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/shared_transformer.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/hybrid/transformer.out" ERR="outs/experiments/gnn/node/dataset1/hybrid/transformer.out" LOG="outs/experiments/gnn/node/dataset1/hybrid/transformer.log"
