import src.models as model_pkg
from src.utils import ParameterKeys
from .shared_hetero_graph_complete_run import SharedHeteroGraphCompleteRun


class SharedHomoGraphCompleteRun(SharedHeteroGraphCompleteRun):
    """Experiment runner for homogeneous complete (Node + Edge) graph models."""

    def _init_model(self):
        model_parameters = self.parameters.get(ParameterKeys.MODEL)
        model_name = model_parameters.get(ParameterKeys.NAME)
        model_config = model_parameters.get(ParameterKeys.CFG, dict())
        self.model = model_pkg.__dict__[model_name](**model_config).to(self.device)
