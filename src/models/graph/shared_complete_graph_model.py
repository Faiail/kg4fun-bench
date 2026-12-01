from torch_geometric.typing import Metadata
from torch_geometric.data import HeteroData
from src.models.utils import ReturnKeys
import torch
from .shared_graph_model import SharedGraphModel


class SharedGraphCompleteModel(SharedGraphModel):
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
    ) -> None:
        super().__init__(
            gnn_name=gnn_name,
            gnn_params=gnn_params,
            input_kg_metadata=input_kg_metadata,
            schema_kg_metadata=schema_kg_metadata,
            input_kg_node_t=input_kg_node_t,
            schema_kg_node_t=schema_kg_node_t,
            aggr=aggr,
        )
        self.input_kg_rel_t = input_kg_rel_t
        self.schema_kg_rel_t = schema_kg_rel_t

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
                ReturnKeys.NODE: torch.nn.functional.normalize(
                    input_kg_node_embeddings[self.input_kg_node_t], p=2, dim=-1
                ),
                ReturnKeys.REL: torch.nn.functional.normalize(
                    input_kg_node_embeddings[self.input_kg_rel_t], p=2, dim=-1
                ),
            },
            {
                ReturnKeys.NODE: torch.nn.functional.normalize(
                    schema_kg_node_embeddings[self.schema_kg_node_t], p=2, dim=-1
                ),
                ReturnKeys.REL: torch.nn.functional.normalize(
                    schema_kg_node_embeddings[self.schema_kg_rel_t], p=2, dim=-1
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
                ReturnKeys.NODE: torch.nn.functional.normalize(
                    kg_embedding[self.input_kg_node_t], p=2, dim=-1
                ),
                ReturnKeys.REL: torch.nn.functional.normalize(
                    kg_embedding[self.input_kg_rel_t], p=2, dim=-1
                ),
            }
        else:
            return {
                ReturnKeys.NODE: torch.nn.functional.normalize(
                    kg_embedding[self.schema_kg_node_t], p=2, dim=-1
                ),
                ReturnKeys.REL: torch.nn.functional.normalize(
                    kg_embedding[self.schema_kg_rel_t], p=2, dim=-1
                ),
            }
