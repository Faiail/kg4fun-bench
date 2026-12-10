from typing import Optional
from torch_geometric.data import HeteroData
from safetensors.torch import load_file
import torch
import os
import pandas as pd

from .hetero_kg4fun_graph import HeteroKG4FUNGraph, SubDirs
from src.data.utils import BatchKeys


class UnifiedHeteroKG4FUNGraph(HeteroKG4FUNGraph):
    """HeteroKG4FUNGraph variant that maps schema node types onto input node types
    (Class -> Node, Relation -> Edge) so both KGs share the same heterogeneous
    node/edge types and GNN weights (except input-only MetaEdge).
    """

    DEFAULT_NODE_TYPE_MAP: dict[str, str] = {
        "Class": "Node",
        "Relation": "Edge",
    }

    def __init__(
        self,
        root: str,
        feat_root: str,
        force_reload: bool = False,
        node_type_map: Optional[dict[str, str]] = None,
    ):
        self.node_type_map = (
            dict(node_type_map)
            if node_type_map is not None
            else dict(self.DEFAULT_NODE_TYPE_MAP)
        )
        super().__init__(
            root=root,
            feat_root=feat_root,
            force_reload=force_reload,
        )

    @property
    def processed_file_names(self):
        return f"{self.feat_root}_unified_undirected.pt"

    def _map_node_type(self, node_t: str) -> str:
        return self.node_type_map.get(node_t, node_t)

    def add_nodes(self, g: HeteroData) -> HeteroData:
        for fname in os.listdir(f"{self.root}/{self.feat_root}"):
            features = load_file(f"{self.root}/{self.feat_root}/{fname}")[
                BatchKeys.FEATURES
            ]
            node_t = self._map_node_type(fname.split(".safetensors")[0])
            g[node_t].x = features
        return g

    def add_edges(self, g: HeteroData) -> HeteroData:
        for etype in os.listdir(f"{self.root}/{SubDirs.EDGES}"):
            edge_index = torch.from_numpy(
                pd.read_csv(f"{self.root}/{SubDirs.EDGES}/{etype}").values.T
            )
            etype = etype.split(".csv")[0]
            h, r, t = etype.split("__")
            h = self._map_node_type(h)
            t = self._map_node_type(t)
            g[(h, r, t)].edge_index = edge_index
        return g
