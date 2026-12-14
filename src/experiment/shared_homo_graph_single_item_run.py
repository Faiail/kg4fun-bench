import torch
import src.models as model_pkg
from src.data.utils import BatchKeys
from src.utils import ParameterKeys
from .shared_hetero_graph_single_item_run import SharedHeteroGraphSingleItemRun


class SharedHomoGraphSingleItemRun(SharedHeteroGraphSingleItemRun):
    """Experiment runner for homogeneous single-item graph models (Node or Edge)."""

    def _init_model(self):
        model_parameters = self.parameters.get(ParameterKeys.MODEL)
        model_name = model_parameters.get(ParameterKeys.NAME)
        model_config = model_parameters.get(ParameterKeys.CFG, dict())
        self.model = model_pkg.__dict__[model_name](**model_config).to(self.device)

    def _get_test_schema_mapping(self):
        ds = self.test_loader.dataset
        if hasattr(ds, "schema_node_mapping"):
            return ds.schema_node_mapping
        return ds.schema_edge_mapping

    @torch.no_grad()
    def test(self):
        if not self.test_loader:
            return {}
        self.model.load_state_dict(
            torch.load(self.early_stop.path, map_location=self.device)
        )
        self.model = self.model.to(self.device)
        bar = self.get_bar(
            loader=self.test_loader,
            desc=f"{ParameterKeys.TEST}",
        )
        self.rebuild_metrics(self.test_loader.dataset.num_classes)
        self.model.eval()
        kgs = self.test_loader.dataset.get_graphs()
        input_kg, schema_kg = kgs.get(BatchKeys.INPUT).to(self.device), kgs.get(
            BatchKeys.SCHEMA
        ).to(self.device)
        schema_embeddings = self.get_schema_embeddings(kg=schema_kg)
        input_embeddings = self.get_input_embeddings(kg=input_kg)
        schema_mapping = self._get_test_schema_mapping()
        predictions = list()
        for ix, batch in bar:
            gt = batch[BatchKeys.GT]
            qids = batch[BatchKeys.QID]
            input_idx = batch[BatchKeys.INPUT]
            scores = self.get_scores(
                input_embeddings=input_embeddings,
                input_idx=input_idx,
                schema_embeddings=schema_embeddings,
                chunk_size=self.test_loader.batch_size,
            )
            batch_predictions = [
                (qid, schema_mapping.loc[x].item())
                for (qid, x) in zip(
                    qids.tolist() if isinstance(qids, torch.Tensor) else qids,
                    scores.argmax(dim=1).tolist(),
                )
            ]
            predictions.extend(batch_predictions)
            self.metrics.update(scores, gt)

        metrics = self.metrics.compute()
        metrics = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in metrics.items()
        }
        return metrics, predictions
