#!/bin/bash
set -e

mkdir -p outs/experiments/multimodal/complete/dataset1/hybrid
echo "MULTIMODAL COMPLETE DATASET1 HYBRID"

condor_submit JobBatchName=mm_comp_d1_hyb_bienc_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/complete/dataset1/hybrid/bienc_gine.yaml --cls MultimodalHomoCompleteRun" OUT="outs/experiments/multimodal/complete/dataset1/hybrid/bienc_gine.out" ERR="outs/experiments/multimodal/complete/dataset1/hybrid/bienc_gine.out" LOG="outs/experiments/multimodal/complete/dataset1/hybrid/bienc_gine.log"
condor_submit JobBatchName=mm_comp_d1_hyb_bienc_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/complete/dataset1/hybrid/bienc_transformer.yaml --cls MultimodalHomoCompleteRun" OUT="outs/experiments/multimodal/complete/dataset1/hybrid/bienc_transformer.out" ERR="outs/experiments/multimodal/complete/dataset1/hybrid/bienc_transformer.out" LOG="outs/experiments/multimodal/complete/dataset1/hybrid/bienc_transformer.log"
condor_submit JobBatchName=mm_comp_d1_hyb_cross_gine ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/complete/dataset1/hybrid/cross_gine.yaml --cls MultimodalHomoCompleteRun" OUT="outs/experiments/multimodal/complete/dataset1/hybrid/cross_gine.out" ERR="outs/experiments/multimodal/complete/dataset1/hybrid/cross_gine.out" LOG="outs/experiments/multimodal/complete/dataset1/hybrid/cross_gine.log"
condor_submit JobBatchName=mm_comp_d1_hyb_cross_transformer ./condor/launch ARGS="experiment --parameters=configs/experiment/multimodal/complete/dataset1/hybrid/cross_transformer.yaml --cls MultimodalHomoCompleteRun" OUT="outs/experiments/multimodal/complete/dataset1/hybrid/cross_transformer.out" ERR="outs/experiments/multimodal/complete/dataset1/hybrid/cross_transformer.out" LOG="outs/experiments/multimodal/complete/dataset1/hybrid/cross_transformer.log"
