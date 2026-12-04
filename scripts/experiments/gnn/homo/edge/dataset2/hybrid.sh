#!/bin/bash

mkdir -p outs/experiments/gnn/homo/edge/dataset2/hybrid
echo "HOMO GNN EDGE DATASET2 HYBRID"

condor_submit JobBatchName=mgnn_edge_d2_hyb_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/homo/edge/dataset2/hybrid/gat.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/gnn/homo/edge/dataset2/hybrid/gat.out" ERR="outs/experiments/gnn/homo/edge/dataset2/hybrid/gat.out" LOG="outs/experiments/gnn/homo/edge/dataset2/hybrid/gat.log"

condor_submit JobBatchName=mgnn_edge_d2_hyb_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/homo/edge/dataset2/hybrid/gine.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/gnn/homo/edge/dataset2/hybrid/gine.out" ERR="outs/experiments/gnn/homo/edge/dataset2/hybrid/gine.out" LOG="outs/experiments/gnn/homo/edge/dataset2/hybrid/gine.log"

condor_submit JobBatchName=mgnn_edge_d2_hyb_resgated ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/homo/edge/dataset2/hybrid/resgated.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/gnn/homo/edge/dataset2/hybrid/resgated.out" ERR="outs/experiments/gnn/homo/edge/dataset2/hybrid/resgated.out" LOG="outs/experiments/gnn/homo/edge/dataset2/hybrid/resgated.log"

condor_submit JobBatchName=mgnn_edge_d2_hyb_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/homo/edge/dataset2/hybrid/transformer.yaml --cls SharedHomoGraphSingleItemRun" OUT="outs/experiments/gnn/homo/edge/dataset2/hybrid/transformer.out" ERR="outs/experiments/gnn/homo/edge/dataset2/hybrid/transformer.out" LOG="outs/experiments/gnn/homo/edge/dataset2/hybrid/transformer.log"
