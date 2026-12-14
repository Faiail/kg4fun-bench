#!/bin/bash
set -e

mkdir -p outs/experiments/cross_dataset/d1_to_d2/multimodal/edge
echo "CROSS-DATASET D1_TO_D2 MULTIMODAL EDGE"

condor_submit JobBatchName=cd_d1_to_d2_multimodal_edge_bienc_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/multimodal/edge/bienc_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/bienc_gine.out" ERR="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/bienc_gine.out" LOG="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/bienc_gine.log"
condor_submit JobBatchName=cd_d1_to_d2_multimodal_edge_bienc_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/multimodal/edge/bienc_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/bienc_transformer.out" ERR="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/bienc_transformer.out" LOG="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/bienc_transformer.log"
condor_submit JobBatchName=cd_d1_to_d2_multimodal_edge_cross_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/multimodal/edge/cross_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/cross_gine.out" ERR="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/cross_gine.out" LOG="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/cross_gine.log"
condor_submit JobBatchName=cd_d1_to_d2_multimodal_edge_cross_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d1_to_d2/multimodal/edge/cross_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/cross_transformer.out" ERR="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/cross_transformer.out" LOG="outs/experiments/cross_dataset/d1_to_d2/multimodal/edge/cross_transformer.log"
