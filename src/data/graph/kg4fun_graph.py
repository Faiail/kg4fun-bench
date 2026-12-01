from torch_geometric.data import InMemoryDataset
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from src.utils.strenum import StrEnum
from safetensors.torch import load_file
import torch
import os
import pandas as pd
from src.data.utils import BatchKeys


class SubDirs(StrEnum):
    NODES = "entities"
    EDGES = "links"


class KG4FUNGraph(InMemoryDataset):
    def __init__(
        self,
        root: str,
        feat_root: str,
    ):
        self.feat_root = feat_root
        super().__init__(
            root,
            transform=None,
            pre_transform=None,
            pre_filter=None,
            log=True,
            force_reload=True,
        )
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    @property
    def raw_file_names(self):
        return []

    @property
    def raw_dir(self):
        return self.root

    @property
    def processed_file_names(self):
        return "none.pt"

    def download(self):
        return

    def add_nodes(self, g: HeteroData) -> HeteroData:
        for fname in os.listdir(f"{self.root}/{self.feat_root}"):
            features = load_file(f"{self.root}/{self.feat_root}/{fname}")[
                BatchKeys.FEATURES
            ]
            node_t = fname.split(".safetensors")[0]
            g[node_t].x = features
        return g

    def add_edges(self, g: HeteroData) -> HeteroData:
        for etype in os.listdir(f"{self.root}/{SubDirs.EDGES}"):
            edge_index = torch.from_numpy(
                pd.read_csv(f"{self.root}/{SubDirs.EDGES}/{etype}").values.T
            )
            etype = etype.split(".csv")[0]
            h, r, t = etype.split("__")
            g[(h, r, t)].edge_index = edge_index
        return g

    def process(self):
        data = HeteroData()
        data = self.add_nodes(data)
        data = self.add_edges(data)
        data = ToUndirected()(data)
        torch.save(self.collate([data]), self.processed_paths[0])
