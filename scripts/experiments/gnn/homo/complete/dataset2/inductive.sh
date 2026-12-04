#!/bin/bash

mkdir -p outs/experiments/gnn/homo/complete/dataset2/inductive
echo "HOMO GNN COMPLETE DATASET2 INDUCTIVE"

condor_submit JobBatchName=mgnn_comp_d2_ind_gat ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/homo/complete/dataset2/inductive/gat.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/gnn/homo/complete/dataset2/inductive/gat.out" ERR="outs/experiments/gnn/homo/complete/dataset2/inductive/gat.out" LOG="outs/experiments/gnn/homo/complete/dataset2/inductive/gat.log"

condor_submit JobBatchName=mgnn_comp_d2_ind_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/homo/complete/dataset2/inductive/gine.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/gnn/homo/complete/dataset2/inductive/gine.out" ERR="outs/experiments/gnn/homo/complete/dataset2/inductive/gine.out" LOG="outs/experiments/gnn/homo/complete/dataset2/inductive/gine.log"

condor_submit JobBatchName=mgnn_comp_d2_ind_resgated ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/homo/complete/dataset2/inductive/resgated.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/gnn/homo/complete/dataset2/inductive/resgated.out" ERR="outs/experiments/gnn/homo/complete/dataset2/inductive/resgated.out" LOG="outs/experiments/gnn/homo/complete/dataset2/inductive/resgated.log"

condor_submit JobBatchName=mgnn_comp_d2_ind_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/gnn/homo/complete/dataset2/inductive/transformer.yaml --cls SharedHomoGraphCompleteRun" OUT="outs/experiments/gnn/homo/complete/dataset2/inductive/transformer.out" ERR="outs/experiments/gnn/homo/complete/dataset2/inductive/transformer.out" LOG="outs/experiments/gnn/homo/complete/dataset2/inductive/transformer.log"
