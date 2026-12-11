#!/bin/bash
set -e

mkdir -p outs/experiments/multimodal/node/dataset1/inductive
echo "MULTIMODAL NODE DATASET1 INDUCTIVE"

condor_submit JobBatchName=mm_node_d1_ind_bienc_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/node/dataset1/inductive/bienc_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/node/dataset1/inductive/bienc_gine.out" ERR="outs/experiments/multimodal/node/dataset1/inductive/bienc_gine.out" LOG="outs/experiments/multimodal/node/dataset1/inductive/bienc_gine.log"
condor_submit JobBatchName=mm_node_d1_ind_bienc_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/node/dataset1/inductive/bienc_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/node/dataset1/inductive/bienc_transformer.out" ERR="outs/experiments/multimodal/node/dataset1/inductive/bienc_transformer.out" LOG="outs/experiments/multimodal/node/dataset1/inductive/bienc_transformer.log"
condor_submit JobBatchName=mm_node_d1_ind_cross_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/node/dataset1/inductive/cross_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/node/dataset1/inductive/cross_gine.out" ERR="outs/experiments/multimodal/node/dataset1/inductive/cross_gine.out" LOG="outs/experiments/multimodal/node/dataset1/inductive/cross_gine.log"
condor_submit JobBatchName=mm_node_d1_ind_cross_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/node/dataset1/inductive/cross_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/node/dataset1/inductive/cross_transformer.out" ERR="outs/experiments/multimodal/node/dataset1/inductive/cross_transformer.out" LOG="outs/experiments/multimodal/node/dataset1/inductive/cross_transformer.log"
