import torch

from src.data.utils import BatchKeys
from src.models.utils import ReturnKeys
from .multimodal_homo_base_run import _MultimodalHomoMixin
from .shared_homo_graph_complete_run import SharedHomoGraphCompleteRun
from .utils import ParameterKeys


class MultimodalHomoCompleteRun(_MultimodalHomoMixin, SharedHomoGraphCompleteRun):
    """Experiment runner for joint Complete (Node + Edge) Text + Homo-KG models."""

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
        all_log_degs = self.model.compute_all_log_degrees(input_kg)

        for _, batch in bar:
            self.optimizer.zero_grad()
            text_batch = batch[BatchKeys.TEXT]
            graph_batch = batch[BatchKeys.GRAPH]
            gts = {k: v.to(self.device) for k, v in batch[BatchKeys.GT].items()}

            text_tok = {k: self.tokenize(v) for k, v in text_batch.items()}

            if self.decoupled_backward:
                batch_loss = self.model.decoupled_train_step(
                    text_dict=text_tok,
                    input_kg=input_kg,
                    schema_kg=schema_kg,
                    graph_input_idx=graph_batch[BatchKeys.INPUT],
                    graph_schema_idx=graph_batch[BatchKeys.SCHEMA],
                    gts=gts,
                    criterion=self.criterion,
                    aux_loss_weight=self.aux_loss_weight,
                    input_log_degs=all_log_degs,
                    use_amp=self._amp_enabled(),
                )
            else:
                with self._autocast():
                    out = self.model(
                        text_dict=text_tok,
                        input_kg=input_kg,
                        schema_kg=schema_kg,
                        graph_input_idx=graph_batch[BatchKeys.INPUT],
                        graph_schema_idx=graph_batch[BatchKeys.SCHEMA],
                        input_log_degs=all_log_degs,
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
        self.rebuild_metrics(
            num_node_classes=loader.dataset.node_num_classes,
            num_rel_classes=loader.dataset.rel_num_classes,
        )
        self.model.eval()

        kgs = loader.dataset.get_graphs()
        input_kg = kgs[BatchKeys.INPUT].to(self.device)
        schema_kg = kgs[BatchKeys.SCHEMA].to(self.device)

        with self._autocast():
            g_in_raw = self.model.encode_graph(input_kg, is_input_kg=True)
            g_sch_raw = self.model.encode_graph(schema_kg, is_schema_kg=True)
            graph_in_emb = {k: v.float() for k, v in g_in_raw.items()}
            graph_sch_emb = {k: v.float() for k, v in g_sch_raw.items()}
        all_log_degs = self.model.compute_all_log_degrees(input_kg)

        node_loader, edge_loader = loader.dataset.get_schema_items(
            batch_size=loader.batch_size,
            num_workers=loader.num_workers,
        )
        sch_node_text = self._encode_schema_text_cache(
            schema_loader=node_loader,
            desc="Get node classes text embeddings",
            encode_kwargs={"task": ReturnKeys.NODE},
        )
        sch_edge_text = self._encode_schema_text_cache(
            schema_loader=edge_loader,
            desc="Get edge rels text embeddings",
            encode_kwargs={"task": ReturnKeys.EDGE},
        )

        node_predictions = set()
        rel_predictions = set()
        schema_node_map = loader.dataset.schema_node_mapping
        schema_edge_map = loader.dataset.schema_edge_mapping

        for _, batch in bar:
            gts = batch[BatchKeys.GT]
            g_in_idx = batch[BatchKeys.GRAPH]
            t_in = batch[BatchKeys.TEXT]

            head_idx = g_in_idx[BatchKeys.HEAD]
            tail_idx = g_in_idx[BatchKeys.TAIL]
            rel_idx = g_in_idx[BatchKeys.REL]

            head_scores = self._score_fused_chunked(
                input_tokens=self.tokenize(t_in[BatchKeys.INPUT_HEAD]),
                text_schema_cache=sch_node_text,
                graph_input_emb=graph_in_emb[ReturnKeys.NODE][head_idx],
                graph_schema_emb=graph_sch_emb[ReturnKeys.NODE],
                input_log_deg=all_log_degs[ReturnKeys.NODE][head_idx],
                chunk_size=node_loader.batch_size,
                task_kwargs={"task": ReturnKeys.NODE},
                gate_task=ReturnKeys.NODE,
            )
            self.node_metrics.update(head_scores, gts[BatchKeys.HEAD])

            tail_scores = self._score_fused_chunked(
                input_tokens=self.tokenize(t_in[BatchKeys.INPUT_TAIL]),
                text_schema_cache=sch_node_text,
                graph_input_emb=graph_in_emb[ReturnKeys.NODE][tail_idx],
                graph_schema_emb=graph_sch_emb[ReturnKeys.NODE],
                input_log_deg=all_log_degs[ReturnKeys.NODE][tail_idx],
                chunk_size=node_loader.batch_size,
                task_kwargs={"task": ReturnKeys.NODE},
                gate_task=ReturnKeys.NODE,
            )
            self.node_metrics.update(tail_scores, gts[BatchKeys.TAIL])

            rel_scores = self._score_fused_chunked(
                input_tokens=self.tokenize(t_in[BatchKeys.INPUT_REL]),
                text_schema_cache=sch_edge_text,
                graph_input_emb=graph_in_emb[ReturnKeys.REL][rel_idx],
                graph_schema_emb=graph_sch_emb[ReturnKeys.REL],
                input_log_deg=all_log_degs[ReturnKeys.REL][rel_idx],
                chunk_size=edge_loader.batch_size,
                task_kwargs={"task": ReturnKeys.EDGE},
                gate_task=ReturnKeys.EDGE,
            )
            self.edge_metrics.update(rel_scores, gts[BatchKeys.REL])

            if collect_predictions:
                qids = batch[BatchKeys.QID]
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
        return (
            node_metrics,
            edge_metrics,
            dict(node=list(node_predictions), edge=list(rel_predictions)),
        )

    @torch.no_grad()
    def val_epoch(self, epoch: int) -> None:
        node_metrics, edge_metrics, _ = self._eval_split(
            loader=self.val_loader,
            phase=f"{ParameterKeys.VAL} at epoch {epoch}/{self.num_epochs}",
            collect_predictions=False,
        )
        self.print_stats(
            epoch=epoch,
            cumulated_loss=None,
            phase=ParameterKeys.VAL,
            node_metrics=node_metrics,
            edge_metrics=edge_metrics,
        )
        self._log_gates(ParameterKeys.VAL)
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
            torch.load(self.early_stop.path, map_location=self.device, weights_only=True)
        )
        self.model = self.model.to(self.device)
        node_metrics, edge_metrics, predictions = self._eval_split(
            loader=self.test_loader,
            phase=f"{ParameterKeys.TEST}",
            collect_predictions=True,
        )
        self._log_gates(ParameterKeys.TEST)
        return dict(node=node_metrics, rel=edge_metrics), predictions
