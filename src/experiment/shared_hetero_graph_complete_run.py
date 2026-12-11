from .shared_hetero_graph_single_item_run import SharedHeteroGraphSingleItemRun
from .utils import ParameterKeys
from src.data.utils import BatchKeys
from torchmetrics import MetricCollection
import src.metrics as metrics_pkg
from copy import deepcopy
import torch
from src.models.utils import ReturnKeys


class SharedHeteroGraphCompleteRun(SharedHeteroGraphSingleItemRun):
    def _init_metric_collection(self, collection_parameters: dict) -> MetricCollection:
        return MetricCollection(
            {
                k: metrics_pkg.__dict__[v.get(ParameterKeys.NAME)](
                    **v.get(ParameterKeys.CFG, {})
                )
                for k, v in collection_parameters.items()
            }
        )

    def _init_metrics(self) -> None:
        metric_parameters = self.parameters.get(ParameterKeys.METRICS, dict())
        node_metric_parameters = metric_parameters.get(ParameterKeys.NODES, dict())
        self.node_metrics = self._init_metric_collection(node_metric_parameters)
        edge_metric_parameters = metric_parameters.get(ParameterKeys.EDGES, dict())
        self.edge_metrics = self._init_metric_collection(edge_metric_parameters)

    def rebuild_metrics(self, num_node_classes: int, num_rel_classes: int) -> None:
        metric_parameters = deepcopy(self.parameters.get(ParameterKeys.METRICS, dict()))
        node_metric_parameters = metric_parameters.get(ParameterKeys.NODES, dict())
        for metric in node_metric_parameters:
            if (
                "num_classes"
                in node_metric_parameters[metric].get(ParameterKeys.CFG, dict()).keys()
            ):
                node_metric_parameters[metric][ParameterKeys.CFG][
                    "num_classes"
                ] = num_node_classes
        self.node_metrics = self._init_metric_collection(node_metric_parameters)
        edge_metric_parameters = metric_parameters.get(ParameterKeys.EDGES, dict())
        for metric in edge_metric_parameters:
            if (
                "num_classes"
                in edge_metric_parameters[metric].get(ParameterKeys.CFG, dict()).keys()
            ):
                edge_metric_parameters[metric][ParameterKeys.CFG][
                    "num_classes"
                ] = num_rel_classes
        self.edge_metrics = self._init_metric_collection(edge_metric_parameters)

    def train_epoch(self, epoch: int) -> None:
        bar = self.get_bar(
            loader=self.train_loader,
            desc=f"{ParameterKeys.TRAIN} at epoch {epoch}/{self.num_epochs}",
        )
        kgs = self.train_loader.dataset.get_graphs()
        input_kg, schema_kg = kgs.get(BatchKeys.INPUT).to(self.device), kgs.get(
            BatchKeys.SCHEMA
        ).to(self.device)
        cumulated_loss = 0.0
        self.model.train()
        for ix, batch in bar:
            self.optimizer.zero_grad()
            input_kg_embeddings, schema_kg_embeddings = self.model(
                input_kg=input_kg, schema_kg=schema_kg
            )
            gts = {k: v.to(self.device) for k, v in batch.get(BatchKeys.GT).items()}
            input_embedds = {
                ReturnKeys.HEAD: input_kg_embeddings[ReturnKeys.NODE][
                    batch.get(BatchKeys.INPUT)[ReturnKeys.HEAD]
                ],
                ReturnKeys.REL: input_kg_embeddings[ReturnKeys.REL][
                    batch.get(BatchKeys.INPUT)[ReturnKeys.REL]
                ],
                ReturnKeys.TAIL: input_kg_embeddings[ReturnKeys.NODE][
                    batch.get(BatchKeys.INPUT)[ReturnKeys.TAIL]
                ],
            }

            schema_embedds = {
                ReturnKeys.HEAD: schema_kg_embeddings[ReturnKeys.NODE][
                    batch.get(BatchKeys.SCHEMA)[ReturnKeys.HEAD]
                ],
                ReturnKeys.REL: schema_kg_embeddings[ReturnKeys.REL][
                    batch.get(BatchKeys.SCHEMA)[ReturnKeys.REL]
                ],
                ReturnKeys.TAIL: schema_kg_embeddings[ReturnKeys.NODE][
                    batch.get(BatchKeys.SCHEMA)[ReturnKeys.TAIL]
                ],
            }
            loss = self.criterion(input_embedds, schema_embedds, gts)
            loss.backward()
            self.optimizer.step()
            batch_loss = loss.detach().cpu().item()
            cumulated_loss += batch_loss
            self.update_bar(bar=bar, loss=batch_loss)
            self.schedule(phase=ParameterKeys.TRAIN)
            torch.cuda.empty_cache()
        cumulated_loss /= len(self.train_loader)
        self.print_stats(
            epoch=epoch, cumulated_loss=cumulated_loss, phase=ParameterKeys.TRAIN
        )

    def print_stats(
        self,
        epoch: int,
        cumulated_loss: float,
        phase: str,
        node_metrics: dict = None,
        edge_metrics: dict = None,
    ) -> None:
        if cumulated_loss is not None:
            print(
                f"Epoch {epoch}/{self.num_epochs}: {phase} loss: {cumulated_loss:.4f}"
            )
        if node_metrics:
            for k, v in node_metrics.items():
                print(f"Epoch {epoch}/{self.num_epochs}: {phase} node {k}: {v:.4f}")
        if edge_metrics:
            for k, v in edge_metrics.items():
                print(f"Epoch {epoch}/{self.num_epochs}: {phase} edge {k}: {v:.4f}")

    @torch.no_grad()
    def val_epoch(self, epoch):
        bar = self.get_bar(
            loader=self.val_loader,
            desc=f"{ParameterKeys.VAL} at epoch {epoch}/{self.num_epochs}",
        )
        self.rebuild_metrics(
            num_node_classes=self.val_loader.dataset.node_num_classes,
            num_rel_classes=self.val_loader.dataset.rel_num_classes,
        )
        self.model.eval()
        kgs = self.val_loader.dataset.get_graphs()
        input_kg, schema_kg = kgs.get(BatchKeys.INPUT).to(self.device), kgs.get(
            BatchKeys.SCHEMA
        ).to(self.device)
        schema_embeddings = self.get_schema_embeddings(kg=schema_kg)
        input_embeddings = self.get_input_embeddings(kg=input_kg)

        for ix, batch in bar:
            gts = batch.pop(BatchKeys.GT)
            input_idx = batch.get(BatchKeys.INPUT)
            head_scores = self.get_scores(
                input_embeddings=input_embeddings[ReturnKeys.NODE],
                input_idx=input_idx[BatchKeys.HEAD],
                schema_embeddings=schema_embeddings[ReturnKeys.NODE],
                chunk_size=self.val_loader.batch_size,
            )
            self.node_metrics.update(
                preds=head_scores, target=gts.get(BatchKeys.HEAD)
            )
            tail_scores = self.get_scores(
                input_embeddings=input_embeddings[ReturnKeys.NODE],
                input_idx=input_idx[BatchKeys.TAIL],
                schema_embeddings=schema_embeddings[ReturnKeys.NODE],
                chunk_size=self.val_loader.batch_size,
            )
            self.node_metrics.update(
                preds=tail_scores, target=gts.get(BatchKeys.TAIL)
            )
            rel_scores = self.get_scores(
                input_embeddings=input_embeddings[ReturnKeys.REL],
                input_idx=input_idx[BatchKeys.REL],
                schema_embeddings=schema_embeddings[ReturnKeys.REL],
                chunk_size=self.val_loader.batch_size,
            )
            self.edge_metrics.update(
                preds=rel_scores, target=gts.get(BatchKeys.REL)
            )
        node_metrics = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in self.node_metrics.compute().items()
        }
        edge_metrics = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in self.edge_metrics.compute().items()
        }
        self.print_stats(
            epoch=epoch,
            cumulated_loss=None,
            phase=ParameterKeys.VAL,
            node_metrics=node_metrics,
            edge_metrics=edge_metrics,
        )
        n_val = max(node_metrics[self.metric_to_watch], 1e-6)
        e_val = max(edge_metrics[self.metric_to_watch], 1e-6)
        balanced_score = 2.0 * (n_val * e_val) / (n_val + e_val)
        self.trigger = self.early_stop_callback(
            cumulated_loss=self.metric_mult * balanced_score
        )

    @torch.no_grad()
    def test(self):
        if not self.test_loader:
            return {}, {}
        self.model.load_state_dict(
            torch.load(self.early_stop.path, map_location=self.device)
        )
        self.model = self.model.to(self.device)
        bar = self.get_bar(
            loader=self.test_loader,
            desc=f"{ParameterKeys.TEST}",
        )
        self.rebuild_metrics(
            num_node_classes=self.test_loader.dataset.node_num_classes,
            num_rel_classes=self.test_loader.dataset.rel_num_classes,
        )
        self.model.eval()
        kgs = self.test_loader.dataset.get_graphs()
        input_kg, schema_kg = kgs.get(BatchKeys.INPUT).to(self.device), kgs.get(
            BatchKeys.SCHEMA
        ).to(self.device)
        schema_embeddings = self.get_schema_embeddings(kg=schema_kg)
        input_embeddings = self.get_input_embeddings(kg=input_kg)

        node_predictions = set()
        rel_predictions = set()
        schema_node_map = self.test_loader.dataset.schema_node_mapping
        schema_edge_map = self.test_loader.dataset.schema_edge_mapping

        for ix, batch in bar:
            gts = batch.pop(BatchKeys.GT)
            qids = batch.pop(BatchKeys.QID)
            input_idx = batch.get(BatchKeys.INPUT)

            head_scores = self.get_scores(
                input_embeddings=input_embeddings[ReturnKeys.NODE],
                input_idx=input_idx[BatchKeys.HEAD],
                schema_embeddings=schema_embeddings[ReturnKeys.NODE],
                chunk_size=self.test_loader.batch_size,
            )
            self.node_metrics.update(
                preds=head_scores, target=gts.get(BatchKeys.HEAD)
            )
            tail_scores = self.get_scores(
                input_embeddings=input_embeddings[ReturnKeys.NODE],
                input_idx=input_idx[BatchKeys.TAIL],
                schema_embeddings=schema_embeddings[ReturnKeys.NODE],
                chunk_size=self.test_loader.batch_size,
            )
            self.node_metrics.update(
                preds=tail_scores, target=gts.get(BatchKeys.TAIL)
            )
            rel_scores = self.get_scores(
                input_embeddings=input_embeddings[ReturnKeys.REL],
                input_idx=input_idx[BatchKeys.REL],
                schema_embeddings=schema_embeddings[ReturnKeys.REL],
                chunk_size=self.test_loader.batch_size,
            )
            self.edge_metrics.update(
                preds=rel_scores, target=gts.get(BatchKeys.REL)
            )

            head_qids = qids[BatchKeys.HEAD]
            tail_qids = qids[BatchKeys.TAIL]
            rel_pids = qids[BatchKeys.REL]

            head_preds = {
                (qid, schema_node_map.loc[x].item())
                for qid, x in zip(
                    head_qids.tolist() if isinstance(head_qids, torch.Tensor) else head_qids,
                    head_scores.argmax(dim=1).tolist(),
                )
            }
            tail_preds = {
                (qid, schema_node_map.loc[x].item())
                for qid, x in zip(
                    tail_qids.tolist() if isinstance(tail_qids, torch.Tensor) else tail_qids,
                    tail_scores.argmax(dim=1).tolist(),
                )
            }
            node_predictions |= head_preds | tail_preds

            rel_batch_preds = {
                (pid, schema_edge_map.loc[x].item())
                for pid, x in zip(
                    rel_pids.tolist() if isinstance(rel_pids, torch.Tensor) else rel_pids,
                    rel_scores.argmax(dim=1).tolist(),
                )
            }
            rel_predictions |= rel_batch_preds

        node_metrics = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in self.node_metrics.compute().items()
        }
        edge_metrics = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in self.edge_metrics.compute().items()
        }
        return dict(node=node_metrics, rel=edge_metrics), dict(
            node=list(node_predictions), edge=list(rel_predictions)
        )
