#!/bin/bash

mkdir -p outs/experiments/gnn/complete/dataset1/inductive
echo "GNN COMPLETE DATASET1 INDUCTIVE"

condor_submit JobBatchName=gnn_comp_d1_ind_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset1/inductive/shared_gat.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset1/inductive/gat.out" ERR="outs/experiments/gnn/complete/dataset1/inductive/gat.out" LOG="outs/experiments/gnn/complete/dataset1/inductive/gat.log"

condor_submit JobBatchName=gnn_comp_d1_ind_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset1/inductive/shared_gin.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset1/inductive/gin.out" ERR="outs/experiments/gnn/complete/dataset1/inductive/gin.out" LOG="outs/experiments/gnn/complete/dataset1/inductive/gin.log"

condor_submit JobBatchName=gnn_comp_d1_ind_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset1/inductive/shared_graphsage.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset1/inductive/graphsage.out" ERR="outs/experiments/gnn/complete/dataset1/inductive/graphsage.out" LOG="outs/experiments/gnn/complete/dataset1/inductive/graphsage.log"

condor_submit JobBatchName=gnn_comp_d1_ind_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset1/inductive/shared_transformer.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset1/inductive/transformer.out" ERR="outs/experiments/gnn/complete/dataset1/inductive/transformer.out" LOG="outs/experiments/gnn/complete/dataset1/inductive/transformer.log"
