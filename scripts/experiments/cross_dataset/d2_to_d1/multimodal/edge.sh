#!/bin/bash
set -e

mkdir -p outs/experiments/cross_dataset/d2_to_d1/multimodal/edge
echo "CROSS-DATASET D2_TO_D1 MULTIMODAL EDGE"

condor_submit JobBatchName=cd_d2_to_d1_multimodal_edge_bienc_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/multimodal/edge/bienc_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/bienc_gine.out" ERR="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/bienc_gine.out" LOG="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/bienc_gine.log"
condor_submit JobBatchName=cd_d2_to_d1_multimodal_edge_bienc_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/multimodal/edge/bienc_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/bienc_transformer.out" ERR="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/bienc_transformer.out" LOG="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/bienc_transformer.log"
condor_submit JobBatchName=cd_d2_to_d1_multimodal_edge_cross_gine ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/multimodal/edge/cross_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/cross_gine.out" ERR="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/cross_gine.out" LOG="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/cross_gine.log"
condor_submit JobBatchName=cd_d2_to_d1_multimodal_edge_cross_transformer ./condor/launch ARGS="test --parameters=configs/experiment/cross_dataset/d2_to_d1/multimodal/edge/cross_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/cross_transformer.out" ERR="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/cross_transformer.out" LOG="outs/experiments/cross_dataset/d2_to_d1/multimodal/edge/cross_transformer.log"
