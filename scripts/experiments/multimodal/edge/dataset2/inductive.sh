#!/bin/bash
set -e

mkdir -p outs/experiments/multimodal/edge/dataset2/inductive
echo "MULTIMODAL EDGE DATASET2 INDUCTIVE"

condor_submit JobBatchName=mm_edge_d2_ind_bienc_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/edge/dataset2/inductive/bienc_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/edge/dataset2/inductive/bienc_gine.out" ERR="outs/experiments/multimodal/edge/dataset2/inductive/bienc_gine.out" LOG="outs/experiments/multimodal/edge/dataset2/inductive/bienc_gine.log"
condor_submit JobBatchName=mm_edge_d2_ind_bienc_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/edge/dataset2/inductive/bienc_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/edge/dataset2/inductive/bienc_transformer.out" ERR="outs/experiments/multimodal/edge/dataset2/inductive/bienc_transformer.out" LOG="outs/experiments/multimodal/edge/dataset2/inductive/bienc_transformer.log"
condor_submit JobBatchName=mm_edge_d2_ind_cross_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/edge/dataset2/inductive/cross_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/edge/dataset2/inductive/cross_gine.out" ERR="outs/experiments/multimodal/edge/dataset2/inductive/cross_gine.out" LOG="outs/experiments/multimodal/edge/dataset2/inductive/cross_gine.log"
condor_submit JobBatchName=mm_edge_d2_ind_cross_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/edge/dataset2/inductive/cross_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/edge/dataset2/inductive/cross_transformer.out" ERR="outs/experiments/multimodal/edge/dataset2/inductive/cross_transformer.out" LOG="outs/experiments/multimodal/edge/dataset2/inductive/cross_transformer.log"
