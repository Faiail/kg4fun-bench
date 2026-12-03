#!/bin/bash

mkdir -p outs/experiments/gnn/edge/dataset1/dedicated_inductive
echo "GNN EDGE DATASET1 DEDICATED INDUCTIVE"

condor_submit JobBatchName=gnn_edge_d1_ind_ded_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/edge/dataset1/inductive/dedicated_gat.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/edge/dataset1/dedicated_inductive/gat.out" ERR="outs/experiments/gnn/edge/dataset1/dedicated_inductive/gat.out" LOG="outs/experiments/gnn/edge/dataset1/dedicated_inductive/gat.log"

condor_submit JobBatchName=gnn_edge_d1_ind_ded_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/edge/dataset1/inductive/dedicated_gin.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/edge/dataset1/dedicated_inductive/gin.out" ERR="outs/experiments/gnn/edge/dataset1/dedicated_inductive/gin.out" LOG="outs/experiments/gnn/edge/dataset1/dedicated_inductive/gin.log"

condor_submit JobBatchName=gnn_edge_d1_ind_ded_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/edge/dataset1/inductive/dedicated_graphsage.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/edge/dataset1/dedicated_inductive/graphsage.out" ERR="outs/experiments/gnn/edge/dataset1/dedicated_inductive/graphsage.out" LOG="outs/experiments/gnn/edge/dataset1/dedicated_inductive/graphsage.log"

condor_submit JobBatchName=gnn_edge_d1_ind_ded_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/edge/dataset1/inductive/dedicated_transformer.yaml --cls SharedGraphSingleItemRun" OUT="outs/experiments/gnn/edge/dataset1/dedicated_inductive/transformer.out" ERR="outs/experiments/gnn/edge/dataset1/dedicated_inductive/transformer.out" LOG="outs/experiments/gnn/edge/dataset1/dedicated_inductive/transformer.log"
