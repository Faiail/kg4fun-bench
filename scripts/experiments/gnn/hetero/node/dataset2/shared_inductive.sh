#!/bin/bash

mkdir -p outs/experiments/gnn/hetero/node/dataset2/shared_inductive
echo "HETERO GNN NODE DATASET2 SHARED INDUCTIVE"

condor_submit JobBatchName=hgnn_node_d2_ind_shr_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/node/dataset2/inductive/shared_gat.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/gat.out" ERR="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/gat.out" LOG="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/gat.log"

condor_submit JobBatchName=hgnn_node_d2_ind_shr_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/node/dataset2/inductive/shared_gin.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/gin.out" ERR="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/gin.out" LOG="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/gin.log"

condor_submit JobBatchName=hgnn_node_d2_ind_shr_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/node/dataset2/inductive/shared_graphsage.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/graphsage.out" ERR="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/graphsage.out" LOG="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/graphsage.log"

condor_submit JobBatchName=hgnn_node_d2_ind_shr_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/node/dataset2/inductive/shared_transformer.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/transformer.out" ERR="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/transformer.out" LOG="outs/experiments/gnn/hetero/node/dataset2/shared_inductive/transformer.log"
