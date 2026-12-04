from typing import Optional
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from src.models.utils import ReturnKeys
from .shared_homo_node_graph_model import SharedHomoGraphNodeModel


class SharedHomoGraphEdgeModel(SharedHomoGraphNodeModel):
    """Siamese homogeneous edge-attributed GNN for the Edge task.

    First encodes contextualized node embeddings with the shared edge-aware GNN,
    then builds each directed edge representation by feeding ``[h_head, edge_attr, h_tail]``
    through an MLP and fusing it with an identity-initialized residual projection of
    the raw edge feature via ``rel_gnn_alpha``.
    """

    def __init__(
        self,
        gnn_name: str,
        gnn_params: dict,
        in_feat_dim: int = 768,
        edge_feat_dim: int = 768,
        edge_mlp_hidden_dim: Optional[int] = None,
        edge_mlp_dropout: float = 0.2,
        residual_alpha: float = 0.1,
        rel_residual_alpha: float = 0.5,
    ) -> None:
        super().__init__(
            gnn_name=gnn_name,
            gnn_params=gnn_params,
            in_feat_dim=in_feat_dim,
            residual_alpha=residual_alpha,
        )
        self.edge_feat_dim = edge_feat_dim
        mlp_in_dim = 2 * self.out_channels + self.edge_feat_dim
        mlp_hidden_dim = edge_mlp_hidden_dim or self.out_channels

        self.edge_mlp = torch.nn.Sequential(
            torch.nn.Linear(mlp_in_dim, mlp_hidden_dim),
            torch.nn.LayerNorm(mlp_hidden_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(edge_mlp_dropout),
            torch.nn.Linear(mlp_hidden_dim, self.out_channels),
            torch.nn.LayerNorm(self.out_channels),
        )
        self.rel_skip_proj = self._build_skip_proj(self.edge_feat_dim, self.out_channels)
        self.rel_gnn_alpha = torch.nn.Parameter(torch.tensor(float(rel_residual_alpha)))

    def _fuse_rel(self, raw_edge_x: torch.Tensor, edge_ctx: torch.Tensor) -> torch.Tensor:
        return F.normalize(
            self.rel_skip_proj(raw_edge_x) + self.rel_gnn_alpha * edge_ctx,
            p=2,
            dim=-1,
        )

    def _encode_edges(self, kg: Data, node_embeddings: torch.Tensor) -> torch.Tensor:
        raw_edge_x = kg.raw_edge_x
        num_dir = int(kg.num_directed_edges)
        edge_ctx = torch.zeros(
            (raw_edge_x.size(0), self.out_channels),
            device=raw_edge_x.device,
            dtype=raw_edge_x.dtype,
        )
        if num_dir > 0:
            u = kg.edge_index[0, :num_dir]
            v = kg.edge_index[1, :num_dir]
            edge_ids = kg.edge_ids
            e_feat = raw_edge_x[edge_ids]
            triple_vec = torch.cat([node_embeddings[u], e_feat, node_embeddings[v]], dim=-1)
            ctx_vals = self.edge_mlp(triple_vec)
            edge_ctx = edge_ctx.index_copy(0, edge_ids, ctx_vals)
        return self._fuse_rel(raw_edge_x, edge_ctx)

    def forward(self, input_kg: Data, schema_kg: Data) -> dict[str, torch.Tensor]:
        in_nodes = self._encode_nodes(input_kg)
        sc_nodes = self._encode_nodes(schema_kg)
        return {
            ReturnKeys.INPUT: self._encode_edges(input_kg, in_nodes),
            ReturnKeys.TARGET: self._encode_edges(schema_kg, sc_nodes),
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
        nodes = self._encode_nodes(kg)
        return self._encode_edges(kg, nodes)
