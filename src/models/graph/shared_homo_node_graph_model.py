import torch
import torch.nn.functional as F
from torch_geometric.data import Data

import src.models.graph.gnn_models as gnn_pkg
from src.models.utils import ReturnKeys


class SharedHomoGraphNodeModel(torch.nn.Module):
    """Siamese homogeneous edge-attributed GNN for the Node task.

    Shares all GNN and projection weights across ``input_kg`` and ``schema_kg``,
    fusing an identity-initialized residual projection of raw node features with
    the GNN output via a learnable scalar ``gnn_alpha``.
    """

    def __init__(
        self,
        gnn_name: str,
        gnn_params: dict,
        in_feat_dim: int = 768,
        residual_alpha: float = 0.1,
    ) -> None:
        super().__init__()
        self.model = gnn_pkg.__dict__[gnn_name](**gnn_params)
        self.in_feat_dim = in_feat_dim
        self.out_channels = gnn_params.get("out_channels") or gnn_params["hidden_channels"]
        self.skip_proj = self._build_skip_proj(in_feat_dim, self.out_channels)
        self.gnn_alpha = torch.nn.Parameter(torch.tensor(float(residual_alpha)))

    @staticmethod
    def _build_skip_proj(in_dim: int, out_dim: int) -> torch.nn.Sequential:
        linear = torch.nn.Linear(in_dim, out_dim)
        if in_dim == out_dim:
            torch.nn.init.eye_(linear.weight)
            torch.nn.init.zeros_(linear.bias)
        return torch.nn.Sequential(linear, torch.nn.LayerNorm(out_dim))

    def _fuse(self, raw_x: torch.Tensor, gnn_h: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.skip_proj(raw_x) + self.gnn_alpha * gnn_h, p=2, dim=-1)

    def _encode_nodes(self, kg: Data) -> torch.Tensor:
        gnn_h = self.model(x=kg.x, edge_index=kg.edge_index, edge_attr=kg.edge_attr)
        return self._fuse(kg.x, gnn_h)

    def forward(self, input_kg: Data, schema_kg: Data) -> dict[str, torch.Tensor]:
        return {
            ReturnKeys.INPUT: self._encode_nodes(input_kg),
            ReturnKeys.TARGET: self._encode_nodes(schema_kg),
        }

    def encode(
        self,
        kg: Data,
        is_input_kg: bool = False,
        is_schema_kg: bool = False,
    ) -> torch.Tensor:
        if not (is_input_kg ^ is_schema_kg):
            raise ValueError(
                "Please select either is_input_kg or is_schema_kg (exactly one must be True)"
            )
        return self._encode_nodes(kg)
