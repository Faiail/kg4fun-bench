from torch_geometric.data import InMemoryDataset
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
from src.utils.strenum import StrEnum
from safetensors.torch import load_file
import socket
import sys
import torch
import os
import uuid
import pandas as pd
from src.data.utils import BatchKeys


class SubDirs(StrEnum):
    NODES = "entities"
    EDGES = "links"


class HeteroKG4FUNGraph(InMemoryDataset):
    def __init__(
        self,
        root: str,
        feat_root: str,
        force_reload: bool = False,
    ):
        self.feat_root = feat_root
        super().__init__(
            root,
            transform=None,
            pre_transform=None,
            pre_filter=None,
            log=True,
            force_reload=force_reload,
        )
        self.data, self.slices = torch.load(self.processed_paths[0], weights_only=False)

    def _process(self):
        """Concurrency-safe _process: skips pre_transform/pre_filter writes on shared HPC/NFS."""
        os.makedirs(self.processed_dir, exist_ok=True)
        if not self.force_reload and os.path.exists(self.processed_paths[0]):
            return
        if self.log:
            print("Processing...", file=sys.stderr)
        self.process()
        if self.log:
            print("Done!", file=sys.stderr)

    @property
    def raw_file_names(self):
        return []

    @property
    def raw_dir(self):
        return self.root

    @property
    def processed_file_names(self):
        return f"{self.feat_root}_undirected.pt"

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
        target_path = self.processed_paths[0]
        tmp_path = f"{target_path}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            torch.save(self.collate([data]), tmp_path)
            os.replace(tmp_path, target_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
