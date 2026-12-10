from torch_geometric.nn import to_hetero
from torch_geometric.nn.models.basic_gnn import BasicGNN
from torch_geometric.typing import Metadata
from torch_geometric.data import HeteroData
import src.models.graph.gnn_models as gnn_pkg
from src.models.utils import ReturnKeys
import torch


class DedicatedHeteroNodeModel(torch.nn.Module):
    def __init__(
        self,
        input_gnn_parameters: dict,
        input_kg_aggr: str,
        schema_gnn_parameters: dict,
        schema_kg_aggr: str,
        input_kg_metadata: Metadata,
        schema_kg_metadata: Metadata,
        input_kg_node_t: str,
        schema_kg_node_t: str,
    ) -> None:
        super().__init__()
        self.input_kg_gnn = self._init_gnn(
            **input_gnn_parameters,
            metadata=input_kg_metadata,
            aggr=input_kg_aggr,
        )
        self.schema_kg_gnn = self._init_gnn(
            **schema_gnn_parameters, metadata=schema_kg_metadata, aggr=schema_kg_aggr
        )
        self.input_kg_node_t = input_kg_node_t
        self.schema_kg_node_t = schema_kg_node_t

    def _init_gnn(
        self,
        gnn_name: str,
        gnn_config: dict,
        metadata: Metadata,
        aggr: str,
    ) -> BasicGNN:
        gnn = gnn_pkg.__dict__[gnn_name](**gnn_config)
        return to_hetero(module=gnn, metadata=metadata, aggr=aggr)

    def forward(
        self, input_kg: HeteroData, schema_kg: HeteroData
    ) -> dict[str, torch.Tensor]:
        input_kg_node_embeddings = self.input_kg_gnn(
            x=input_kg.x_dict,
            edge_index=input_kg.edge_index_dict,
        )
        schema_kg_node_embeddings = self.schema_kg_gnn(
            x=schema_kg.x_dict,
            edge_index=schema_kg.edge_index_dict,
        )
        return {
            ReturnKeys.INPUT: input_kg_node_embeddings[self.input_kg_node_t],
            ReturnKeys.TARGET: schema_kg_node_embeddings[self.schema_kg_node_t],
        }
