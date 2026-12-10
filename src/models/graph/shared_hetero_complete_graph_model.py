from torch_geometric.typing import Metadata
from torch_geometric.data import HeteroData
from src.models.utils import ReturnKeys
import torch
from .shared_hetero_graph_model import SharedHeteroGraphModel


class SharedHeteroGraphCompleteModel(SharedHeteroGraphModel):
    def __init__(
        self,
        gnn_name: str,
        gnn_params: dict,
        input_kg_metadata: Metadata,
        schema_kg_metadata: Metadata,
        input_kg_node_t: str,
        input_kg_rel_t: str,
        schema_kg_node_t: str,
        schema_kg_rel_t: str,
        aggr: str,
        in_feat_dim: int = 768,
        residual_alpha: float = 0.1,
        rel_residual_alpha: float = 0.5,
    ) -> None:
        super().__init__(
            gnn_name=gnn_name,
            gnn_params=gnn_params,
            input_kg_metadata=input_kg_metadata,
            schema_kg_metadata=schema_kg_metadata,
            input_kg_node_t=input_kg_node_t,
            schema_kg_node_t=schema_kg_node_t,
            aggr=aggr,
            in_feat_dim=in_feat_dim,
            residual_alpha=residual_alpha,
        )
        self.input_kg_rel_t = input_kg_rel_t
        self.schema_kg_rel_t = schema_kg_rel_t
        self.rel_skip_proj = self._build_skip_proj(self.in_feat_dim, self.out_channels)
        self.rel_gnn_alpha = torch.nn.Parameter(torch.tensor(float(rel_residual_alpha)))

    def _fuse_rel(self, raw_x: torch.Tensor, gnn_h: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(
            self.rel_skip_proj(raw_x) + self.rel_gnn_alpha * gnn_h, p=2, dim=-1
        )

    def forward(self, input_kg, schema_kg):
        input_x, input_edges = self._prepare_kg(input_kg)
        schema_x, schema_edges = self._prepare_kg(schema_kg)
        input_kg_node_embeddings = self.model(
            x=input_x,
            edge_index=input_edges,
        )
        schema_kg_node_embeddings = self.model(
            x=schema_x,
            edge_index=schema_edges,
        )
        return (
            {
                ReturnKeys.NODE: self._fuse(
                    input_x[self.input_kg_node_t],
                    input_kg_node_embeddings[self.input_kg_node_t],
                ),
                ReturnKeys.REL: self._fuse_rel(
                    input_x[self.input_kg_rel_t],
                    input_kg_node_embeddings[self.input_kg_rel_t],
                ),
            },
            {
                ReturnKeys.NODE: self._fuse(
                    schema_x[self.schema_kg_node_t],
                    schema_kg_node_embeddings[self.schema_kg_node_t],
                ),
                ReturnKeys.REL: self._fuse_rel(
                    schema_x[self.schema_kg_rel_t],
                    schema_kg_node_embeddings[self.schema_kg_rel_t],
                ),
            },
        )

    def encode(self, kg, is_input_kg=False, is_schema_kg=False):
        if not (is_input_kg ^ is_schema_kg):
            raise ValueError(
                "Please select either is_input_kg or is_schema_kg (exactly one must be True)"
            )
        x, edges = self._prepare_kg(kg)
        kg_embedding = self.model(
            x=x,
            edge_index=edges,
        )
        if is_input_kg:
            return {
                ReturnKeys.NODE: self._fuse(
                    x[self.input_kg_node_t], kg_embedding[self.input_kg_node_t]
                ),
                ReturnKeys.REL: self._fuse_rel(
                    x[self.input_kg_rel_t], kg_embedding[self.input_kg_rel_t]
                ),
            }
        else:
            return {
                ReturnKeys.NODE: self._fuse(
                    x[self.schema_kg_node_t], kg_embedding[self.schema_kg_node_t]
                ),
                ReturnKeys.REL: self._fuse_rel(
                    x[self.schema_kg_rel_t], kg_embedding[self.schema_kg_rel_t]
                ),
            }
