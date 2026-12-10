#!/bin/bash

mkdir -p outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive
echo "HETERO GNN COMPLETE DATASET1 DEDICATED INDUCTIVE"

condor_submit JobBatchName=hgnn_comp_d1_ind_ded_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/complete/dataset1/inductive/dedicated_gat.yaml --cls SharedHeteroGraphCompleteRun" OUT="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/gat.out" ERR="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/gat.out" LOG="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/gat.log"

condor_submit JobBatchName=hgnn_comp_d1_ind_ded_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/complete/dataset1/inductive/dedicated_gin.yaml --cls SharedHeteroGraphCompleteRun" OUT="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/gin.out" ERR="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/gin.out" LOG="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/gin.log"

condor_submit JobBatchName=hgnn_comp_d1_ind_ded_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/complete/dataset1/inductive/dedicated_graphsage.yaml --cls SharedHeteroGraphCompleteRun" OUT="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/graphsage.out" ERR="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/graphsage.out" LOG="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/graphsage.log"

condor_submit JobBatchName=hgnn_comp_d1_ind_ded_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/hetero/complete/dataset1/inductive/dedicated_transformer.yaml --cls SharedHeteroGraphCompleteRun" OUT="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/transformer.out" ERR="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/transformer.out" LOG="outs/experiments/gnn/hetero/complete/dataset1/dedicated_inductive/transformer.log"
