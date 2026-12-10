from typing import Optional
import torch
import torch.nn as nn
from torch_geometric.data import Data

from src.models.utils import ReturnKeys
from .fusion import (
    DegreeConditionedGate,
    compute_edge_log_degree,
    compute_node_log_degree,
)


class _BaseMultimodalModel(nn.Module):
    """Shared training/freeze/parameter-group utilities for Text + KG models."""

    text_model: nn.Module
    graph_model: nn.Module

    def set_text_backbone_trainable(self, trainable: bool) -> None:
        """Freeze or unfreeze only the pretrained transformer encoder during warmup."""
        for p in self.text_model.parameters():
            p.requires_grad = True
        if hasattr(self.text_model, "encoder"):
            for p in self.text_model.encoder.parameters():
                p.requires_grad = trainable

    def _non_text_modules(self) -> list[nn.Module]:
        raise NotImplementedError

    def get_param_groups(
        self,
        text_lr: float,
        graph_lr: float,
        weight_decay: float = 0.0,
        graph_weight_decay: Optional[float] = None,
    ) -> list[dict]:
        """Return separate optimizer param groups for the pretrained LM vs. GNN/gate."""
        g_wd = weight_decay if graph_weight_decay is None else graph_weight_decay
        non_text_params = [p for m in self._non_text_modules() for p in m.parameters()]
        return [
            {
                "params": list(self.text_model.parameters()),
                "lr": text_lr,
                "weight_decay": weight_decay,
            },
            {
                "params": non_text_params,
                "lr": graph_lr,
                "weight_decay": g_wd,
            },
        ]


class _BaseMultimodalSingleModel(_BaseMultimodalModel):
    """Base class for single-item (Node or Edge) multimodal Text + Homo-KG models."""

    _text_cls: type[nn.Module]
    _graph_cls: type[nn.Module]
    _is_cross: bool
    _item_type: str  # "node" or "edge"

    def __init__(
        self,
        text_config: dict,
        graph_config: dict,
        fusion_config: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.text_model = self._text_cls(**text_config)
        self.graph_model = self._graph_cls(**graph_config)
        self.gate = DegreeConditionedGate(**(fusion_config or {}))

    def _non_text_modules(self) -> list[nn.Module]:
        return [self.graph_model, self.gate]

    def compute_all_log_degrees(self, kg: Data) -> torch.Tensor:
        if self._item_type == ReturnKeys.NODE:
            return compute_node_log_degree(kg)
        return compute_edge_log_degree(kg)

    def encode_graph(
        self, kg: Data, is_input_kg: bool = False, is_schema_kg: bool = False
    ) -> torch.Tensor:
        return self.graph_model.encode(
            kg=kg, is_input_kg=is_input_kg, is_schema_kg=is_schema_kg
        )

    def encode_text(self, input_dict: dict):
        return self.text_model.encode(input_dict)

    def score_text_chunk(self, text_input_emb, text_schema_emb) -> torch.Tensor:
        if self._is_cross:
            return self.text_model.match(text_input_emb, text_schema_emb)
        return text_input_emb @ text_schema_emb.T

    def fuse_scores(
        self,
        text_scores: torch.Tensor,
        graph_scores: torch.Tensor,
        log_deg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fused, _ = self.gate(text_scores, graph_scores, log_deg=log_deg)
        return fused

    def forward(
        self,
        text_input: dict,
        text_target: dict,
        input_kg: Data,
        schema_kg: Data,
        input_graph_idx,
        schema_graph_idx,
        input_log_deg: Optional[torch.Tensor] = None,
    ) -> dict[str, torch.Tensor]:
        if self._is_cross:
            text_scores = self.text_model(text_input, text_target)
        else:
            text_out = self.text_model(text_input, text_target)
            text_scores = text_out[ReturnKeys.INPUT] @ text_out[ReturnKeys.TARGET].T

        graph_out = self.graph_model(input_kg=input_kg, schema_kg=schema_kg)
        graph_scores = (
            graph_out[ReturnKeys.INPUT][input_graph_idx]
            @ graph_out[ReturnKeys.TARGET][schema_graph_idx].T
        )

        if input_log_deg is None:
            idx_t = torch.as_tensor(
                input_graph_idx, device=input_kg.x.device, dtype=torch.long
            )
            input_log_deg = self.compute_all_log_degrees(input_kg)[idx_t]

        fused_scores, gate_weights = self.gate(
            text_scores, graph_scores, log_deg=input_log_deg
        )
        return {
            ReturnKeys.FUSED: fused_scores,
            ReturnKeys.TEXT: text_scores,
            ReturnKeys.GRAPH: graph_scores,
            ReturnKeys.GATE: gate_weights,
        }

    def decoupled_train_step(
        self,
        text_input: dict,
        text_target: dict,
        input_kg: Data,
        schema_kg: Data,
        input_graph_idx,
        schema_graph_idx,
        gts: torch.Tensor,
        criterion: nn.Module,
        aux_loss_weight: float = 0.25,
        input_log_deg: Optional[torch.Tensor] = None,
        use_amp: bool = False,
    ) -> float:
        """Exact two-phase backward separating Text and GNN activation graphs to halve peak VRAM."""
        device = input_kg.x.device
        amp_on = use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
        rng_cpu = torch.get_rng_state()
        rng_gpu = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            g_out_ng = self.graph_model(input_kg=input_kg, schema_kg=schema_kg)
        g_in_leaf = g_out_ng[ReturnKeys.INPUT].detach().requires_grad_(True)
        g_sch_leaf = g_out_ng[ReturnKeys.TARGET].detach().requires_grad_(True)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            if self._is_cross:
                text_scores = self.text_model(text_input, text_target)
            else:
                text_out = self.text_model(text_input, text_target)
                text_scores = text_out[ReturnKeys.INPUT] @ text_out[ReturnKeys.TARGET].T

            graph_scores = g_in_leaf[input_graph_idx] @ g_sch_leaf[schema_graph_idx].T
            if input_log_deg is None:
                idx_t = torch.as_tensor(input_graph_idx, device=device, dtype=torch.long)
                input_log_deg = self.compute_all_log_degrees(input_kg)[idx_t]

            fused_scores, _ = self.gate(text_scores, graph_scores, log_deg=input_log_deg)
            loss = criterion(fused_scores, gts)
            if aux_loss_weight > 0.0:
                loss = loss + aux_loss_weight * (
                    criterion(text_scores, gts) + criterion(graph_scores, gts)
                )
        loss_val = float(loss.detach().cpu().item())
        loss.backward()

        grad_in = g_in_leaf.grad.clone() if g_in_leaf.grad is not None else None
        grad_sch = g_sch_leaf.grad.clone() if g_sch_leaf.grad is not None else None
        del text_scores, graph_scores, fused_scores, loss, g_out_ng, g_in_leaf, g_sch_leaf

        torch.set_rng_state(rng_cpu)
        if rng_gpu is not None:
            torch.cuda.set_rng_state(rng_gpu, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            g_out = self.graph_model(input_kg=input_kg, schema_kg=schema_kg)
        tensors, grads = [], []
        if grad_in is not None:
            tensors.append(g_out[ReturnKeys.INPUT])
            grads.append(grad_in)
        if grad_sch is not None:
            tensors.append(g_out[ReturnKeys.TARGET])
            grads.append(grad_sch)
        if tensors:
            torch.autograd.backward(tensors, grads)
        return loss_val


class _BaseMultimodalCompleteModel(_BaseMultimodalModel):
    """Base class for joint Complete (Node + Edge) multimodal Text + Homo-KG models."""

    _text_cls: type[nn.Module]
    _graph_cls: type[nn.Module]
    _is_cross: bool

    _ROLE_SPECS = (
        (ReturnKeys.HEAD, ReturnKeys.NODE, ReturnKeys.NODE),
        (ReturnKeys.REL, ReturnKeys.REL, ReturnKeys.EDGE),
        (ReturnKeys.TAIL, ReturnKeys.NODE, ReturnKeys.NODE),
    )

    def __init__(
        self,
        text_config: dict,
        graph_config: dict,
        fusion_config: Optional[dict] = None,
    ) -> None:
        super().__init__()
        self.text_model = self._text_cls(**text_config)
        self.graph_model = self._graph_cls(**graph_config)
        f_cfg = fusion_config or {}
        self.gates = nn.ModuleDict(
            {
                ReturnKeys.NODE: DegreeConditionedGate(**f_cfg),
                ReturnKeys.EDGE: DegreeConditionedGate(**f_cfg),
            }
        )

    def _non_text_modules(self) -> list[nn.Module]:
        return [self.graph_model, self.gates]

    def compute_all_log_degrees(self, kg: Data) -> dict[str, torch.Tensor]:
        node_ld = compute_node_log_degree(kg)
        edge_ld = compute_edge_log_degree(kg, node_ld)
        return {ReturnKeys.NODE: node_ld, ReturnKeys.REL: edge_ld}

    def encode_graph(
        self, kg: Data, is_input_kg: bool = False, is_schema_kg: bool = False
    ) -> dict[str, torch.Tensor]:
        return self.graph_model.encode(
            kg=kg, is_input_kg=is_input_kg, is_schema_kg=is_schema_kg
        )

    def encode_text(self, input_dict: dict, task: str = ReturnKeys.NODE):
        if self._is_cross:
            return self.text_model.encode(input_dict)
        return self.text_model.encode(input_dict, task=task)

    def score_text_chunk(
        self, text_input_emb, text_schema_emb, task: str = ReturnKeys.NODE
    ) -> torch.Tensor:
        if self._is_cross:
            return self.text_model.match(text_input_emb, text_schema_emb, unit=task)
        return text_input_emb @ text_schema_emb.T

    def fuse_scores(
        self,
        text_scores: torch.Tensor,
        graph_scores: torch.Tensor,
        task: str = ReturnKeys.NODE,
        log_deg: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        fused, _ = self.gates[task](text_scores, graph_scores, log_deg=log_deg)
        return fused

    def forward(
        self,
        text_dict: dict[str, dict],
        input_kg: Data,
        schema_kg: Data,
        graph_input_idx: dict,
        graph_schema_idx: dict,
        input_log_degs: Optional[dict[str, torch.Tensor]] = None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        if self._is_cross:
            text_scores = self.text_model(**text_dict)
        else:
            t_in, t_sch = self.text_model(**text_dict)
            text_scores = {
                role: t_in[role] @ t_sch[role].T
                for role, _, _ in self._ROLE_SPECS
            }

        graph_in, graph_sch = self.graph_model(input_kg=input_kg, schema_kg=schema_kg)

        if input_log_degs is None:
            input_log_degs = self.compute_all_log_degrees(input_kg)

        fused_dict: dict[str, torch.Tensor] = {}
        graph_scores_dict: dict[str, torch.Tensor] = {}
        gate_dict: dict[str, torch.Tensor] = {}

        for role_key, graph_key, gate_key in self._ROLE_SPECS:
            g_scores = (
                graph_in[graph_key][graph_input_idx[role_key]]
                @ graph_sch[graph_key][graph_schema_idx[role_key]].T
            )
            idx_t = torch.as_tensor(
                graph_input_idx[role_key],
                device=input_kg.x.device,
                dtype=torch.long,
            )
            ld = input_log_degs[graph_key][idx_t]
            fused_s, gate_w = self.gates[gate_key](
                text_scores[role_key], g_scores, log_deg=ld
            )
            fused_dict[role_key] = fused_s
            graph_scores_dict[role_key] = g_scores
            gate_dict[role_key] = gate_w

        return {
            ReturnKeys.FUSED: fused_dict,
            ReturnKeys.TEXT: text_scores,
            ReturnKeys.GRAPH: graph_scores_dict,
            ReturnKeys.GATE: gate_dict,
        }

    def decoupled_train_step(
        self,
        text_dict: dict[str, dict],
        input_kg: Data,
        schema_kg: Data,
        graph_input_idx: dict,
        graph_schema_idx: dict,
        gts: dict[str, torch.Tensor],
        criterion: nn.Module,
        aux_loss_weight: float = 0.25,
        input_log_degs: Optional[dict[str, torch.Tensor]] = None,
        use_amp: bool = False,
    ) -> float:
        """Exact two-phase backward separating Text and GNN activation graphs to halve peak VRAM."""
        device = input_kg.x.device
        amp_on = use_amp and device.type == "cuda" and torch.cuda.is_bf16_supported()
        rng_cpu = torch.get_rng_state()
        rng_gpu = torch.cuda.get_rng_state(device) if device.type == "cuda" else None

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            g_in_ng, g_sch_ng = self.graph_model(input_kg=input_kg, schema_kg=schema_kg)
        g_in_leaf = {k: v.detach().requires_grad_(True) for k, v in g_in_ng.items()}
        g_sch_leaf = {k: v.detach().requires_grad_(True) for k, v in g_sch_ng.items()}

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            if self._is_cross:
                text_scores = self.text_model(**text_dict)
            else:
                t_in, t_sch = self.text_model(**text_dict)
                text_scores = {
                    role: t_in[role] @ t_sch[role].T
                    for role, _, _ in self._ROLE_SPECS
                }

            if input_log_degs is None:
                input_log_degs = self.compute_all_log_degrees(input_kg)

            fused_dict: dict[str, torch.Tensor] = {}
            graph_scores_dict: dict[str, torch.Tensor] = {}
            for role_key, graph_key, gate_key in self._ROLE_SPECS:
                g_scores = (
                    g_in_leaf[graph_key][graph_input_idx[role_key]]
                    @ g_sch_leaf[graph_key][graph_schema_idx[role_key]].T
                )
                idx_t = torch.as_tensor(
                    graph_input_idx[role_key], device=device, dtype=torch.long
                )
                ld = input_log_degs[graph_key][idx_t]
                fused_s, _ = self.gates[gate_key](
                    text_scores[role_key], g_scores, log_deg=ld
                )
                fused_dict[role_key] = fused_s
                graph_scores_dict[role_key] = g_scores

            loss = criterion(fused_dict, gts)
            if aux_loss_weight > 0.0:
                loss = loss + aux_loss_weight * (
                    criterion(text_scores, gts) + criterion(graph_scores_dict, gts)
                )
        loss_val = float(loss.detach().cpu().item())
        loss.backward()

        grad_in = {k: v.grad.clone() for k, v in g_in_leaf.items() if v.grad is not None}
        grad_sch = {k: v.grad.clone() for k, v in g_sch_leaf.items() if v.grad is not None}
        del text_scores, fused_dict, graph_scores_dict, loss, g_in_ng, g_sch_ng, g_in_leaf, g_sch_leaf

        torch.set_rng_state(rng_cpu)
        if rng_gpu is not None:
            torch.cuda.set_rng_state(rng_gpu, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_on):
            g_in, g_sch = self.graph_model(input_kg=input_kg, schema_kg=schema_kg)
        tensors, grads = [], []
        for k, grad in grad_in.items():
            tensors.append(g_in[k])
            grads.append(grad)
        for k, grad in grad_sch.items():
            tensors.append(g_sch[k])
            grads.append(grad)
        if tensors:
            torch.autograd.backward(tensors, grads)
        return loss_val
