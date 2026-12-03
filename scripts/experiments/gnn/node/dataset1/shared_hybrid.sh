#!/bin/bash

mkdir -p outs/experiments/gnn/node/dataset1/shared_hybrid
echo "GNN NODE DATASET1 SHARED HYBRID"

condor_submit JobBatchName=gnn_node_d1_hyb_shr_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/shared_gat.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/shared_hybrid/gat.out" ERR="outs/experiments/gnn/node/dataset1/shared_hybrid/gat.out" LOG="outs/experiments/gnn/node/dataset1/shared_hybrid/gat.log"

condor_submit JobBatchName=gnn_node_d1_hyb_shr_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/shared_gin.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/shared_hybrid/gin.out" ERR="outs/experiments/gnn/node/dataset1/shared_hybrid/gin.out" LOG="outs/experiments/gnn/node/dataset1/shared_hybrid/gin.log"

condor_submit JobBatchName=gnn_node_d1_hyb_shr_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/shared_graphsage.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/shared_hybrid/graphsage.out" ERR="outs/experiments/gnn/node/dataset1/shared_hybrid/graphsage.out" LOG="outs/experiments/gnn/node/dataset1/shared_hybrid/graphsage.log"

condor_submit JobBatchName=gnn_node_d1_hyb_shr_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/node/dataset1/hybrid/shared_transformer.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/node/dataset1/shared_hybrid/transformer.out" ERR="outs/experiments/gnn/node/dataset1/shared_hybrid/transformer.out" LOG="outs/experiments/gnn/node/dataset1/shared_hybrid/transformer.log"
