#!/bin/bash

mkdir -p outs/experiments/gnn/hetero/complete/dataset1/shared_inductive
echo "HETERO GNN COMPLETE DATASET1 SHARED INDUCTIVE"

condor_submit JobBatchName=hgnn_comp_d1_ind_shr_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/complete/dataset1/inductive/shared_gat.yaml --cls SharedHeteroGraphCompleteRun" OUT="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/gat.out" ERR="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/gat.out" LOG="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/gat.log"

condor_submit JobBatchName=hgnn_comp_d1_ind_shr_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/complete/dataset1/inductive/shared_gin.yaml --cls SharedHeteroGraphCompleteRun" OUT="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/gin.out" ERR="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/gin.out" LOG="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/gin.log"

condor_submit JobBatchName=hgnn_comp_d1_ind_shr_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/complete/dataset1/inductive/shared_graphsage.yaml --cls SharedHeteroGraphCompleteRun" OUT="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/graphsage.out" ERR="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/graphsage.out" LOG="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/graphsage.log"

condor_submit JobBatchName=hgnn_comp_d1_ind_shr_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/complete/dataset1/inductive/shared_transformer.yaml --cls SharedHeteroGraphCompleteRun" OUT="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/transformer.out" ERR="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/transformer.out" LOG="outs/experiments/gnn/hetero/complete/dataset1/shared_inductive/transformer.log"
