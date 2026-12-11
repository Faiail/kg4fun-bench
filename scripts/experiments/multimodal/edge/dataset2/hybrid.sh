#!/bin/bash
set -e

mkdir -p outs/experiments/multimodal/edge/dataset2/hybrid
echo "MULTIMODAL EDGE DATASET2 HYBRID"

condor_submit JobBatchName=mm_edge_d2_hyb_bienc_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/edge/dataset2/hybrid/bienc_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/edge/dataset2/hybrid/bienc_gine.out" ERR="outs/experiments/multimodal/edge/dataset2/hybrid/bienc_gine.out" LOG="outs/experiments/multimodal/edge/dataset2/hybrid/bienc_gine.log"
condor_submit JobBatchName=mm_edge_d2_hyb_bienc_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/edge/dataset2/hybrid/bienc_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/edge/dataset2/hybrid/bienc_transformer.out" ERR="outs/experiments/multimodal/edge/dataset2/hybrid/bienc_transformer.out" LOG="outs/experiments/multimodal/edge/dataset2/hybrid/bienc_transformer.log"
condor_submit JobBatchName=mm_edge_d2_hyb_cross_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/edge/dataset2/hybrid/cross_gine.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/edge/dataset2/hybrid/cross_gine.out" ERR="outs/experiments/multimodal/edge/dataset2/hybrid/cross_gine.out" LOG="outs/experiments/multimodal/edge/dataset2/hybrid/cross_gine.log"
condor_submit JobBatchName=mm_edge_d2_hyb_cross_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/edge/dataset2/hybrid/cross_transformer.yaml --cls MultimodalHomoSingleItemRun" OUT="outs/experiments/multimodal/edge/dataset2/hybrid/cross_transformer.out" ERR="outs/experiments/multimodal/edge/dataset2/hybrid/cross_transformer.out" LOG="outs/experiments/multimodal/edge/dataset2/hybrid/cross_transformer.log"
