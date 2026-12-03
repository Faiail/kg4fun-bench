#!/bin/bash

mkdir -p outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive
echo "HETERO GNN NODE DATASET2 DEDICATED INDUCTIVE"

condor_submit JobBatchName=hgnn_node_d2_ind_ded_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/node/dataset2/inductive/dedicated_gat.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/gat.out" ERR="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/gat.out" LOG="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/gat.log"

condor_submit JobBatchName=hgnn_node_d2_ind_ded_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/node/dataset2/inductive/dedicated_gin.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/gin.out" ERR="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/gin.out" LOG="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/gin.log"

condor_submit JobBatchName=hgnn_node_d2_ind_ded_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/node/dataset2/inductive/dedicated_graphsage.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/graphsage.out" ERR="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/graphsage.out" LOG="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/graphsage.log"

condor_submit JobBatchName=hgnn_node_d2_ind_ded_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/node/dataset2/inductive/dedicated_transformer.yaml --cls SharedHeteroGraphSingleItemRun" OUT="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/transformer.out" ERR="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/transformer.out" LOG="outs/experiments/gnn/hetero/node/dataset2/dedicated_inductive/transformer.log"
