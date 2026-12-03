from torch_geometric.nn import to_hetero
from torch_geometric.typing import Metadata
from torch_geometric.data import HeteroData
import src.models.graph.gnn_models as gnn_pkg
from src.models.utils import ReturnKeys
import torch


class SharedHeteroGraphModel(torch.nn.Module):
    def __init__(
        self,
        gnn_name: str,
        gnn_params: dict,
        input_kg_metadata: Metadata,
        schema_kg_metadata: Metadata,
        input_kg_node_t: str,
        schema_kg_node_t: str,
        aggr: str,
        in_feat_dim: int = 768,
        residual_alpha: float = 0.1,
    ) -> None:
        super().__init__()
        gnn = gnn_pkg.__dict__[gnn_name](**gnn_params)
        node_metadata = list(dict.fromkeys(input_kg_metadata[0] + schema_kg_metadata[0]))
        edge_metadata = list(dict.fromkeys(input_kg_metadata[1] + schema_kg_metadata[1]))
        metadata = (node_metadata, edge_metadata)
        self.metadata = metadata
        self.model = to_hetero(module=gnn, metadata=metadata, aggr=aggr)
        self.input_kg_node_t = input_kg_node_t
        self.schema_kg_node_t = schema_kg_node_t

        out_channels = gnn_params.get("out_channels") or gnn_params["hidden_channels"]
        self.in_feat_dim = in_feat_dim
        self.out_channels = out_channels
        self.skip_proj = self._build_skip_proj(in_feat_dim, out_channels)
        self.gnn_alpha = torch.nn.Parameter(torch.tensor(float(residual_alpha)))

    @staticmethod
    def _build_skip_proj(in_dim: int, out_dim: int) -> torch.nn.Sequential:
        linear = torch.nn.Linear(in_dim, out_dim)
        if in_dim == out_dim:
            torch.nn.init.eye_(linear.weight)
            torch.nn.init.zeros_(linear.bias)
        return torch.nn.Sequential(linear, torch.nn.LayerNorm(out_dim))

    def _fuse(self, raw_x: torch.Tensor, gnn_h: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.normalize(
            self.skip_proj(raw_x) + self.gnn_alpha * gnn_h, p=2, dim=-1
        )

    def _prepare_kg(self, kg: HeteroData) -> tuple[dict, dict]:
        x_dict = dict(kg.x_dict)
        edge_index_dict = dict(kg.edge_index_dict)

        in_dim = next(iter(x_dict.values())).size(-1) if x_dict else 0
        device = next(iter(x_dict.values())).device if x_dict else torch.device("cpu")

        for node_t in self.metadata[0]:
            if node_t not in x_dict:
                x_dict[node_t] = torch.empty((0, in_dim), device=device)

        for edge_t in self.metadata[1]:
            if edge_t not in edge_index_dict:
                edge_index_dict[edge_t] = torch.empty((2, 0), dtype=torch.long, device=device)

        return x_dict, edge_index_dict

    def forward(self, input_kg, schema_kg) -> dict[str, torch.Tensor]:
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
        return {
            ReturnKeys.INPUT: self._fuse(
                input_x[self.input_kg_node_t],
                input_kg_node_embeddings[self.input_kg_node_t],
            ),
            ReturnKeys.TARGET: self._fuse(
                schema_x[self.schema_kg_node_t],
                schema_kg_node_embeddings[self.schema_kg_node_t],
            ),
        }

    def encode(
        self,
        kg: HeteroData,
        is_input_kg: bool = False,
        is_schema_kg: bool = False,
    ) -> torch.Tensor:
        if not (is_input_kg ^ is_schema_kg):
            raise ValueError("Please select either is_input_kg or is_schema_kg (exactly one must be True)")
        x, edges = self._prepare_kg(kg)
        kg_embedding = self.model(
            x=x,
            edge_index=edges,
        )
        if is_input_kg:
            return self._fuse(x[self.input_kg_node_t], kg_embedding[self.input_kg_node_t])
        if is_schema_kg:
            return self._fuse(x[self.schema_kg_node_t], kg_embedding[self.schema_kg_node_t])
