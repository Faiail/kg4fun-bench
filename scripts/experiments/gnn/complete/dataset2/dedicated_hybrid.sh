#!/bin/bash

mkdir -p outs/experiments/gnn/complete/dataset2/dedicated_hybrid
echo "GNN COMPLETE DATASET2 DEDICATED HYBRID"

condor_submit JobBatchName=gnn_comp_d2_hyb_ded_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset2/hybrid/dedicated_gat.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/gat.out" ERR="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/gat.out" LOG="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/gat.log"

condor_submit JobBatchName=gnn_comp_d2_hyb_ded_gin ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset2/hybrid/dedicated_gin.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/gin.out" ERR="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/gin.out" LOG="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/gin.log"

condor_submit JobBatchName=gnn_comp_d2_hyb_ded_graphsage ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset2/hybrid/dedicated_graphsage.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/graphsage.out" ERR="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/graphsage.out" LOG="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/graphsage.log"

condor_submit JobBatchName=gnn_comp_d2_hyb_ded_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/complete/dataset2/hybrid/dedicated_transformer.yaml --cls SharedGraphCompleteRun" OUT="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/transformer.out" ERR="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/transformer.out" LOG="outs/experiments/gnn/complete/dataset2/dedicated_hybrid/transformer.log"
