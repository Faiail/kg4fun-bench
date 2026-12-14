from .training_run import TrainingRun
from src.utils import ParameterKeys
from src.data.utils import BatchKeys
from src.models.utils import ReturnKeys
import src.models as model_pkg
from torch_geometric.data import HeteroData
import torch


class SharedHeteroGraphSingleItemRun(TrainingRun):
    def _init_model(self):
        model_parameters = self.parameters.get(ParameterKeys.MODEL)
        model_name = model_parameters.get(ParameterKeys.NAME)
        model_config = dict(model_parameters.get(ParameterKeys.CFG, dict()))
        dataset = (self.train_loader or self.test_loader or self.val_loader).dataset
        graphs = dataset.get_graphs()

        model_config.update(
            dict(
                input_kg_metadata=graphs.get(BatchKeys.INPUT).metadata(),
                schema_kg_metadata=graphs.get(BatchKeys.SCHEMA).metadata(),
            )
        )
        self.model = model_pkg.__dict__[model_name](**model_config).to(self.device)

    def train_epoch(self, epoch):
        bar = self.get_bar(
            loader=self.train_loader,
            desc=f"{ParameterKeys.TRAIN} at epoch {epoch}/{self.num_epochs}",
        )
        cumulated_loss = 0.0
        self.model.train()
        kgs = self.train_loader.dataset.get_graphs()
        input_kg, schema_kg = kgs.get(BatchKeys.INPUT).to(self.device), kgs.get(
            BatchKeys.SCHEMA
        ).to(self.device)
        for ix, batch in bar:
            self.optimizer.zero_grad()
            input_kg_idx = batch.get(BatchKeys.INPUT)
            schema_kg_idx = batch.get(BatchKeys.SCHEMA)
            gts = batch.get(BatchKeys.GT).to(self.device)
            out = self.model(input_kg=input_kg, schema_kg=schema_kg)
            input_embedds, schema_embedds = (
                out[ReturnKeys.INPUT][input_kg_idx],
                out[ReturnKeys.TARGET][schema_kg_idx],
            )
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

    @torch.no_grad()
    def get_schema_embeddings(self, kg: HeteroData) -> torch.Tensor:
        return self.model.encode(kg=kg, is_schema_kg=True)

    @torch.no_grad()
    def get_input_embeddings(self, kg: HeteroData) -> torch.Tensor:
        return self.model.encode(kg=kg, is_input_kg=True)

    @torch.no_grad()
    def get_scores(
        self,
        input_embeddings: torch.Tensor,
        input_idx: torch.Tensor,
        schema_embeddings: torch.Tensor,
        chunk_size: int = 1,
    ) -> torch.Tensor:
        input_embedds = input_embeddings[input_idx]
        len_schema_nodes = schema_embeddings.size(0)
        scores = list()
        for idx in range(0, (len_schema_nodes // chunk_size) + 1):
            start_pos = idx * chunk_size
            end_pos = (idx + 1) * chunk_size

            chunk_schema_embeddings = schema_embeddings[start_pos:end_pos].to(
                self.device
            )
            chunk_scores = input_embedds @ chunk_schema_embeddings.T
            scores.append(chunk_scores.cpu())
        scores = torch.cat(scores, dim=-1)
        return scores

    @torch.no_grad()
    def val_epoch(self, epoch):
        bar = self.get_bar(
            loader=self.val_loader,
            desc=f"{ParameterKeys.VAL} at epoch {epoch}/{self.num_epochs}",
        )
        self.rebuild_metrics(self.val_loader.dataset.num_classes)
        self.model.eval()
        kgs = self.val_loader.dataset.get_graphs()
        input_kg, schema_kg = kgs.get(BatchKeys.INPUT).to(self.device), kgs.get(
            BatchKeys.SCHEMA
        ).to(self.device)
        schema_embeddings = self.get_schema_embeddings(kg=schema_kg)
        input_embeddings = self.get_input_embeddings(kg=input_kg)

        for ix, batch in bar:
            gt = batch.pop(BatchKeys.GT)
            input_node_idx = batch.pop(BatchKeys.INPUT)
            scores = self.get_scores(
                input_embeddings=input_embeddings,
                input_idx=input_node_idx,
                schema_embeddings=schema_embeddings,
                chunk_size=self.val_loader.batch_size,
            )
            self.metrics.update(scores, gt)
        metrics = self.metrics.compute()
        metrics = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in metrics.items()
        }
        self.print_stats(
            epoch=epoch,
            cumulated_loss=None,
            phase=ParameterKeys.VAL,
            metrics=metrics,
        )

        self.trigger = self.early_stop_callback(
            cumulated_loss=self.metric_mult * metrics[self.metric_to_watch]
        )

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
            batch_preditions = [
                (qid, self.test_loader.dataset.schema_node_mapping.loc[x].item())
                for (qid, x) in zip(
                    qids.tolist() if isinstance(qids, torch.Tensor) else qids,
                    scores.argmax(dim=1).tolist(),
                )
            ]
            predictions.extend(batch_preditions)
            self.metrics.update(scores, gt)

        metrics = self.metrics.compute()
        metrics = {
            k: v.item() if isinstance(v, torch.Tensor) else v
            for k, v in metrics.items()
        }
        return metrics, predictions
