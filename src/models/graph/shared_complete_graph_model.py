from torch_geometric.typing import Metadata
from torch_geometric.data import HeteroData
from src.models.utils import ReturnKeys
import torch
from .shared_graph_model import SharedGraphModel


class SharedGraphCompleteMode(SharedGraphModel):
    def __init__(
        self,
        gnn_name: str,
        gnn_params: dict,
        input_kg_metadata: Metadata,
        schema_kg_metada: Metadata,
        input_kg_node_t: str,
        input_kg_rel_t: str,
        schema_kg_node_t: str,
        schema_kg_rel_t: str,
    ) -> None:
        super().__init__(
            gnn_name=gnn_name,
            gnn_params=gnn_params,
            input_kg_metadata=input_kg_metadata,
            schema_kg_metadata=schema_kg_metada,
            input_kg_node_t=input_kg_node_t,
            schema_kg_node_t=schema_kg_node_t,
        )
        self.input_kg_rel_t = input_kg_rel_t
        self.schema_kg_rel_t = schema_kg_rel_t

    def forward(self, input_kg, schema_kg):
        pass

    def encode(self, kg, is_input_kg=False, is_schema_kg=False):
        pass
