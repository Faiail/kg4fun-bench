#!/usr/bin/env bash
set -euo pipefail

mkdir -p outs/experiments/wikimusa/ontomap
echo "WIKIMUSA ONTOMAP"

condor_submit JobBatchName=wm_ontomap_fewshot ./condor/launch ARGS="experiment --parameters=configs/experiment/ontomap/wikimusa/fewshot.yaml --cls OntomapRun --seed 42" OUT="outs/experiments/wikimusa/ontomap/fewshot.out" ERR="outs/experiments/wikimusa/ontomap/fewshot.out" LOG="outs/experiments/wikimusa/ontomap/fewshot.log"
condor_submit JobBatchName=wm_ontomap_icv ./condor/launch ARGS="experiment --parameters=configs/experiment/ontomap/wikimusa/icv.yaml --cls OntomapRun --seed 42" OUT="outs/experiments/wikimusa/ontomap/icv.out" ERR="outs/experiments/wikimusa/ontomap/icv.out" LOG="outs/experiments/wikimusa/ontomap/icv.log"
condor_submit JobBatchName=wm_ontomap_lightweight ./condor/launch ARGS="experiment --parameters=configs/experiment/ontomap/wikimusa/lightweight.yaml --cls OntomapRun --seed 42" OUT="outs/experiments/wikimusa/ontomap/lightweight.out" ERR="outs/experiments/wikimusa/ontomap/lightweight.out" LOG="outs/experiments/wikimusa/ontomap/lightweight.log"
condor_submit JobBatchName=wm_ontomap_naiv_conv_oaei ./condor/launch ARGS="experiment --parameters=configs/experiment/ontomap/wikimusa/naiv_conv_oaei.yaml --cls OntomapRun --seed 42" OUT="outs/experiments/wikimusa/ontomap/naiv_conv_oaei.out" ERR="outs/experiments/wikimusa/ontomap/naiv_conv_oaei.out" LOG="outs/experiments/wikimusa/ontomap/naiv_conv_oaei.log"
condor_submit JobBatchName=wm_ontomap_rag ./condor/launch ARGS="experiment --parameters=configs/experiment/ontomap/wikimusa/rag.yaml --cls OntomapRun --seed 42" OUT="outs/experiments/wikimusa/ontomap/rag.out" ERR="outs/experiments/wikimusa/ontomap/rag.out" LOG="outs/experiments/wikimusa/ontomap/rag.log"
condor_submit JobBatchName=wm_ontomap_retrieval ./condor/launch ARGS="experiment --parameters=configs/experiment/ontomap/wikimusa/retrieval.yaml --cls OntomapRun --seed 42" OUT="outs/experiments/wikimusa/ontomap/retrieval.out" ERR="outs/experiments/wikimusa/ontomap/retrieval.out" LOG="outs/experiments/wikimusa/ontomap/retrieval.log"
