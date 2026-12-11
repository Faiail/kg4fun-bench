import torch

from src.data.utils import BatchKeys
from .multimodal_homo_base_run import _MultimodalHomoMixin
from .shared_homo_graph_single_item_run import SharedHomoGraphSingleItemRun
from .utils import ParameterKeys


class MultimodalHomoSingleItemRun(_MultimodalHomoMixin, SharedHomoGraphSingleItemRun):
    """Experiment runner for single-item (Node or Edge) Text + Homo-KG models."""

    def train_epoch(self, epoch: int) -> None:
        bar = self.get_bar(
            loader=self.train_loader,
            desc=f"{ParameterKeys.TRAIN} at epoch {epoch}/{self.num_epochs}",
        )
        cumulated_loss = 0.0
        self.model.train()
        self.model_warmup(epoch=epoch)

        kgs = self.train_loader.dataset.get_graphs()
        input_kg = kgs[BatchKeys.INPUT].to(self.device)
        schema_kg = kgs[BatchKeys.SCHEMA].to(self.device)
        all_log_deg = self.model.compute_all_log_degrees(input_kg)

        for _, batch in bar:
            self.optimizer.zero_grad()
            text_batch = batch[BatchKeys.TEXT]
            graph_batch = batch[BatchKeys.GRAPH]
            gts = batch[BatchKeys.GT].to(self.device)

            in_tok = self.tokenize(text_batch[BatchKeys.INPUT])
            sch_tok = self.tokenize(text_batch[BatchKeys.SCHEMA])
            in_g_idx = graph_batch[BatchKeys.INPUT]
            sch_g_idx = graph_batch[BatchKeys.SCHEMA]

            if self.decoupled_backward:
                batch_loss = self.model.decoupled_train_step(
                    text_input=in_tok,
                    text_target=sch_tok,
                    input_kg=input_kg,
                    schema_kg=schema_kg,
                    input_graph_idx=in_g_idx,
                    schema_graph_idx=sch_g_idx,
                    gts=gts,
                    criterion=self.criterion,
                    aux_loss_weight=self.aux_loss_weight,
                    input_log_deg=all_log_deg[in_g_idx],
                    use_amp=self._amp_enabled(),
                )
            else:
                with self._autocast():
                    out = self.model(
                        text_input=in_tok,
                        text_target=sch_tok,
                        input_kg=input_kg,
                        schema_kg=schema_kg,
                        input_graph_idx=in_g_idx,
                        schema_graph_idx=sch_g_idx,
                        input_log_deg=all_log_deg[in_g_idx],
                    )
                    loss = self._compute_loss(out, gts)

                loss.backward()
                batch_loss = loss.detach().cpu().item()

            self.optimizer.step()
            cumulated_loss += batch_loss
            self.update_bar(bar=bar, loss=batch_loss)
            self.schedule(phase=ParameterKeys.TRAIN)
            torch.cuda.empty_cache()

        cumulated_loss /= len(self.train_loader)
        self.print_stats(
            epoch=epoch, cumulated_loss=cumulated_loss, phase=ParameterKeys.TRAIN
        )

    @torch.no_grad()
    def _eval_split(self, loader, phase: str, collect_predictions: bool = False):
        bar = self.get_bar(loader=loader, desc=phase)
        self.rebuild_metrics(loader.dataset.num_classes)
        self.model.eval()

        kgs = loader.dataset.get_graphs()
        input_kg = kgs[BatchKeys.INPUT].to(self.device)
        schema_kg = kgs[BatchKeys.SCHEMA].to(self.device)

        with self._autocast():
            graph_in_emb = self.model.encode_graph(input_kg, is_input_kg=True).float()
            graph_sch_emb = self.model.encode_graph(schema_kg, is_schema_kg=True).float()
        all_log_deg = self.model.compute_all_log_degrees(input_kg)

        schema_loader = loader.dataset.get_schema_items(
            batch_size=loader.batch_size,
            num_workers=loader.num_workers,
        )
        schema_text_cache = self._encode_schema_text_cache(
            schema_loader=schema_loader,
            desc="Get schema item text embeddings",
        )

        schema_mapping = (
            loader.dataset.schema_node_mapping
            if hasattr(loader.dataset, "schema_node_mapping")
            else loader.dataset.schema_edge_mapping
        )
        predictions = []

        for _, batch in bar:
            gt = batch[BatchKeys.GT]
            in_g_idx = batch[BatchKeys.GRAPH]
            in_tok = self.tokenize(batch[BatchKeys.TEXT])

            scores = self._score_fused_chunked(
                input_tokens=in_tok,
                text_schema_cache=schema_text_cache,
                graph_input_emb=graph_in_emb[in_g_idx],
                graph_schema_emb=graph_sch_emb,
                input_log_deg=all_log_deg[in_g_idx],
                chunk_size=schema_loader.batch_size,
            )
            self.metrics.update(scores, gt)

            if collect_predictions:
                qids = batch[BatchKeys.QID]
                qid_iter = qids.tolist() if isinstance(qids, torch.Tensor) else qids
                predictions.extend(
                    [
                        (qid, schema_mapping.loc[x].item())
                        for qid, x in zip(qid_iter, scores.argmax(dim=1).tolist())
                    ]
                )

        metrics = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in self.metrics.compute().items()
        }
        return metrics, predictions

    @torch.no_grad()
    def val_epoch(self, epoch: int) -> None:
        metrics, _ = self._eval_split(
            loader=self.val_loader,
            phase=f"{ParameterKeys.VAL} at epoch {epoch}/{self.num_epochs}",
            collect_predictions=False,
        )
        self.print_stats(
            epoch=epoch,
            cumulated_loss=None,
            phase=ParameterKeys.VAL,
            metrics=metrics,
        )
        self._log_gates(ParameterKeys.VAL)
        self.trigger = self.early_stop_callback(
            cumulated_loss=self.metric_mult * metrics[self.metric_to_watch]
        )

    @torch.no_grad()
    def test(self):
        if not self.test_loader:
            return {}, []
        self.model.load_state_dict(
            torch.load(self.early_stop.path, map_location=self.device, weights_only=True)
        )
        self.model = self.model.to(self.device)
        metrics, predictions = self._eval_split(
            loader=self.test_loader,
            phase=f"{ParameterKeys.TEST}",
            collect_predictions=True,
        )
        self._log_gates(ParameterKeys.TEST)
        return metrics, predictions
