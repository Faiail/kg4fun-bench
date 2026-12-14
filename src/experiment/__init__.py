# -*- coding: utf-8 -*-
from .ontomap_run import OntomapRun
from .logmap_run import LogmapRun
from .run import Run
from .utils import ParameterKeys
from .shared_text_single_item_run import SharedTextSingleItemRun
from .dedicated_text_single_item_run import DedicatedTextSingleItemRun
from .shared_text_complete_run import SharedTextCompleteRun
from .dedicated_text_complete_run import DedicatedTextCompleteRun
from .shared_cross_text_single_item_run import SharedCrossTextSingleItemRun
from .shared_cross_text_complete_run import SharedCrossTextCompleteRun
from .shared_hetero_graph_single_item_run import SharedHeteroGraphSingleItemRun
from .shared_hetero_graph_complete_run import SharedHeteroGraphCompleteRun
from .shared_homo_graph_single_item_run import SharedHomoGraphSingleItemRun
from .shared_homo_graph_complete_run import SharedHomoGraphCompleteRun
from .multimodal_homo_single_item_run import MultimodalHomoSingleItemRun
from .multimodal_homo_complete_run import MultimodalHomoCompleteRun


def run_experiment(parameters: dict, cls: str, seed: int) -> None:
    parameters[ParameterKeys.SEED] = seed
    run_cls = globals()[cls]
    run_cls(parameters).launch()


def test_experiment(parameters: dict, cls: str, seed: int) -> None:
    parameters[ParameterKeys.SEED] = seed
    run_cls = globals()[cls]
    run_cls(parameters, eval_only=True).launch_test()


__all__ = [
    "Run",
    "OntomapRun",
    "LogmapRun",
    "ParameterKeys",
    "run_experiment",
    "test_experiment",
]
