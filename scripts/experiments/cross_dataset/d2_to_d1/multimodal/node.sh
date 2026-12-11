#!/bin/bash
set -e

mkdir -p outs/experiments/cross_dataset/d2_to_d1/multimodal/node
echo "CROSS-DATASET D2_TO_D1 MULTIMODAL NODE"

condor_submit JobBatchName=cd_d2_to_d1_multimodal_node_bienc_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/multimodal/node/bienc_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/bienc_gine.out" ERR="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/bienc_gine.out" LOG="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/bienc_gine.log"
condor_submit JobBatchName=cd_d2_to_d1_multimodal_node_bienc_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/multimodal/node/bienc_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/bienc_transformer.out" ERR="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/bienc_transformer.out" LOG="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/bienc_transformer.log"
condor_submit JobBatchName=cd_d2_to_d1_multimodal_node_cross_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/multimodal/node/cross_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/cross_gine.out" ERR="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/cross_gine.out" LOG="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/cross_gine.log"
condor_submit JobBatchName=cd_d2_to_d1_multimodal_node_cross_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/multimodal/node/cross_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/cross_transformer.out" ERR="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/cross_transformer.out" LOG="outs/experiments/cross_dataset/d2_to_d1/multimodal/node/cross_transformer.log"
