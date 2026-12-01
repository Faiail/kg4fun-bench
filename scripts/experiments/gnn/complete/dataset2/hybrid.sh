#!/bin/bash

mkdir -p outs/experiments/gnn/complete/dataset2/hybrid
echo "GNN COMPLETE DATASET2 HYBRID"

condor_submit JobBatchName=gnn_comp_d2_hyb_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset2/hybrid/shared_gat.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset2/hybrid/gat.out" ERR="outs/experiments/gnn/complete/dataset2/hybrid/gat.out" LOG="outs/experiments/gnn/complete/dataset2/hybrid/gat.log"

condor_submit JobBatchName=gnn_comp_d2_hyb_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset2/hybrid/shared_gin.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset2/hybrid/gin.out" ERR="outs/experiments/gnn/complete/dataset2/hybrid/gin.out" LOG="outs/experiments/gnn/complete/dataset2/hybrid/gin.log"

condor_submit JobBatchName=gnn_comp_d2_hyb_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset2/hybrid/shared_graphsage.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset2/hybrid/graphsage.out" ERR="outs/experiments/gnn/complete/dataset2/hybrid/graphsage.out" LOG="outs/experiments/gnn/complete/dataset2/hybrid/graphsage.log"

condor_submit JobBatchName=gnn_comp_d2_hyb_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset2/hybrid/shared_transformer.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset2/hybrid/transformer.out" ERR="outs/experiments/gnn/complete/dataset2/hybrid/transformer.out" LOG="outs/experiments/gnn/complete/dataset2/hybrid/transformer.log"
