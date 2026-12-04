import torch
from torch_geometric.data import Data

from src.models.utils import ReturnKeys
from .shared_homo_edge_graph_model import SharedHomoGraphEdgeModel


class SharedHomoGraphCompleteModel(SharedHomoGraphEdgeModel):
    """Siamese homogeneous edge-attributed GNN for the joint Complete (Node + Edge) task."""

    def _encode_complete(self, kg: Data) -> dict[str, torch.Tensor]:
        node_embeddings = self._encode_nodes(kg)
        edge_embeddings = self._encode_edges(kg, node_embeddings)
        return {
            ReturnKeys.NODE: node_embeddings,
            ReturnKeys.REL: edge_embeddings,
        }

    def forward(
        self, input_kg: Data, schema_kg: Data
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        return self._encode_complete(input_kg), self._encode_complete(schema_kg)

    def encode(
        self,
        kg: Data,
        is_input_kg: bool = False,
        is_schema_kg: bool = False,
    ) -> dict[str, torch.Tensor]:
        if not (is_input_kg ^ is_schema_kg):
            raise ValueError(
                "Please select either is_input_kg or is_schema_kg (exactly one must be True)"
            )
        return self._encode_complete(kg)
