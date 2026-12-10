import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from src.data.utils import BatchKeys
from src.models.utils import ReturnKeys
from src.utils import ParameterKeys


class _MultimodalHomoMixin:
    """Shared multimodal training/evaluation utilities for Bi-Encoder & Cross-Encoder + Homo KG."""

    def init(self):
        super().init()
        print("Init Tokenizer...")
        self._init_tokenizer()
        print("Done!")

    def _init_general(self):
        super()._init_general()
        general_params = self.parameters.get(ParameterKeys.GENERAL, dict())
        self.aux_loss_weight = float(general_params.get("aux_loss_weight", 0.25))
        self.use_amp = bool(general_params.get("use_amp", False))
        self.decoupled_backward = bool(general_params.get("decoupled_backward", True))

    def _init_tokenizer(self) -> None:
        tok_params = self.parameters.get(ParameterKeys.TOKENIZER, dict())
        tok_cfg = tok_params.get(ParameterKeys.CFG, dict())
        self.tokenizer = AutoTokenizer.from_pretrained(**tok_cfg)
        self.tokenizer_kwargs = dict(tok_params.get(ParameterKeys.KWARGS, dict()))

    def _init_optimizer(self):
        opt_params = self.parameters.get(ParameterKeys.OPTIMIZER, dict())
        opt_name = opt_params.get(ParameterKeys.NAME)
        opt_cfg = dict(opt_params.get(ParameterKeys.CFG, dict()))

        graph_lr = opt_cfg.pop("graph_lr", None)
        graph_wd = opt_cfg.pop("graph_weight_decay", None)
        text_lr = opt_cfg.pop("text_lr", opt_cfg.pop("lr", 5e-5))
        weight_decay = opt_cfg.pop("weight_decay", 0.0)
        if graph_lr is None:
            graph_lr = text_lr

        param_groups = self.model.get_param_groups(
            text_lr=float(text_lr),
            graph_lr=float(graph_lr),
            weight_decay=float(weight_decay),
            graph_weight_decay=None if graph_wd is None else float(graph_wd),
        )
        crit_params = list(self.criterion.parameters())
        if crit_params:
            param_groups.append(
                {"params": crit_params, "lr": float(graph_lr), "weight_decay": 0.0}
            )
        self.optimizer = torch.optim.__dict__[opt_name](param_groups, **opt_cfg)

    def _amp_enabled(self) -> bool:
        return (
            self.use_amp
            and str(self.device).startswith("cuda")
            and torch.cuda.is_available()
            and torch.cuda.is_bf16_supported()
        )

    def _autocast(self):
        return torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=self._amp_enabled()
        )

    def tokenize(self, text: str | list[str]) -> dict:
        return self.tokenizer(text, **self.tokenizer_kwargs).to(self.device)

    def model_warmup(self, epoch: int) -> None:
        self.model.set_text_backbone_trainable(epoch > self.num_warmup_epochs)

    def _compute_loss(self, model_out: dict, labels) -> torch.Tensor:
        loss = self.criterion(model_out[ReturnKeys.FUSED], labels)
        if self.aux_loss_weight > 0.0:
            loss = loss + self.aux_loss_weight * (
                self.criterion(model_out[ReturnKeys.TEXT], labels)
                + self.criterion(model_out[ReturnKeys.GRAPH], labels)
            )
        return loss

    @torch.no_grad()
    def _encode_schema_text_cache(
        self,
        schema_loader: DataLoader,
        desc: str = "Get schema text embeddings",
        encode_kwargs: dict | None = None,
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        encode_kwargs = encode_kwargs or {}
        chunks = []
        is_cross = None
        bar = self.get_bar(loader=schema_loader, desc=desc)

        for _, batch in bar:
            schema_ref = batch[BatchKeys.SCHEMA]
            schema_tok = self.tokenize(schema_ref)
            with self._autocast():
                encoded = self.model.encode_text(schema_tok, **encode_kwargs)
            if isinstance(encoded, dict):
                is_cross = True
                chunks.append({k: v.cpu() for k, v in encoded.items()})
            else:
                is_cross = False
                chunks.append(encoded.float().cpu())

        if not is_cross:
            return torch.cat(chunks, dim=0)

        max_len = max(c[ReturnKeys.TOKEN].size(1) for c in chunks)
        padded_tokens = []
        padded_masks = []
        for c in chunks:
            t, m = c[ReturnKeys.TOKEN], c[ReturnKeys.MASK]
            pad_len = max_len - t.size(1)
            if pad_len > 0:
                t = F.pad(t, (0, 0, 0, pad_len), value=0.0)
                m = F.pad(m, (0, pad_len), value=0.0)
            padded_tokens.append(t)
            padded_masks.append(m)

        return {
            ReturnKeys.CLS: torch.cat([c[ReturnKeys.CLS] for c in chunks], dim=0),
            ReturnKeys.TOKEN: torch.cat(padded_tokens, dim=0),
            ReturnKeys.MASK: torch.cat(padded_masks, dim=0),
        }

    @staticmethod
    def _slice_text_cache(
        cache: torch.Tensor | dict[str, torch.Tensor],
        start: int,
        end: int,
        device,
    ):
        if isinstance(cache, dict):
            return {k: v[start:end].to(device) for k, v in cache.items()}
        return cache[start:end].to(device)

    @torch.no_grad()
    def _score_fused_chunked(
        self,
        input_tokens: dict,
        text_schema_cache: torch.Tensor | dict[str, torch.Tensor],
        graph_input_emb: torch.Tensor,
        graph_schema_emb: torch.Tensor,
        input_log_deg: torch.Tensor,
        chunk_size: int = 128,
        task_kwargs: dict | None = None,
        gate_task: str | None = None,
    ) -> torch.Tensor:
        task_kwargs = task_kwargs or {}
        len_schema = (
            text_schema_cache[ReturnKeys.CLS].size(0)
            if isinstance(text_schema_cache, dict)
            else text_schema_cache.size(0)
        )
        with self._autocast():
            text_in_emb = self.model.encode_text(input_tokens, **task_kwargs)
            text_chunks = []
            graph_chunks = []
            for start in range(0, len_schema, chunk_size):
                end = min(start + chunk_size, len_schema)
                sch_text_sub = self._slice_text_cache(
                    text_schema_cache, start, end, self.device
                )
                sch_graph_sub = graph_schema_emb[start:end].to(self.device)
                text_chunks.append(
                    self.model.score_text_chunk(
                        text_in_emb, sch_text_sub, **task_kwargs
                    ).float()
                )
                graph_chunks.append((graph_input_emb @ sch_graph_sub.T).float())

            text_full = torch.cat(text_chunks, dim=-1)
            graph_full = torch.cat(graph_chunks, dim=-1)
            fuse_kw = {"log_deg": input_log_deg}
            if gate_task is not None:
                fuse_kw["task"] = gate_task
            fused_scores = self.model.fuse_scores(text_full, graph_full, **fuse_kw)
        return fused_scores.cpu()

    def _log_gates(self, phase: str) -> None:
        gates = (
            {"single": self.model.gate}
            if hasattr(self.model, "gate")
            else dict(getattr(self.model, "gates", {}))
        )
        parts = []
        for name, gate in gates.items():
            w0 = float(gate.bias.detach().cpu().item())
            w1 = float(gate.deg_weight.detach().cpu().item())
            g1 = float(torch.sigmoid(torch.tensor(w0 + w1 * float(torch.log1p(torch.tensor(1.0))))).item())
            g10 = float(torch.sigmoid(torch.tensor(w0 + w1 * float(torch.log1p(torch.tensor(10.0))))).item())
            parts.append(f"{name}[w0={w0:+.3f}, w1={w1:+.3f} -> g(1)={g1:.3f}, g(10)={g10:.3f}]")
        if parts:
            print(f"[{phase} Gates] " + " | ".join(parts))
