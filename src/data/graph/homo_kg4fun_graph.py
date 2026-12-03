import os
import socket
import sys
import uuid
import pandas as pd
import torch
from safetensors.torch import load_file
from torch_geometric.data import Data, InMemoryDataset

from src.data.utils import BatchKeys
from .hetero_kg4fun_graph import SubDirs


class HomoKG4FUNGraph(InMemoryDataset):
    """Homogeneous edge-attributed KG4FUN graph loader.

    Builds a PyTorch Geometric ``Data`` object with:
    - ``x``: ``(N, D)`` node features from ``{feat_root}/Node.safetensors``
    - ``edge_index``: ``(2, E)`` or ``(2, 2*E)`` direct ``(h, t)`` edges (+ reverse edges)
    - ``edge_attr``: ``(E, D)`` or ``(2*E, D+2)`` edge features (+ optional ``[1,0]``/``[0,1]`` direction flag)
    - ``edge_ids``: ``(E,)`` original edge index in ``entities/Edge.csv`` for each forward edge
    - ``raw_edge_x``: ``(M, D)`` full raw edge feature matrix from ``{feat_root}/Edge.safetensors``
    - ``num_directed_edges``: ``int`` count ``E`` of forward edges (first ``E`` columns of ``edge_index``)
    """

    def __init__(
        self,
        root: str,
        feat_root: str,
        add_reverse_edges: bool = True,
        add_direction_flag: bool = True,
        force_reload: bool = False,
    ):
        self.feat_root = feat_root
        self.add_reverse_edges = add_reverse_edges
        self.add_direction_flag = add_direction_flag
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
        dir_tag = "undirected" if self.add_reverse_edges else "directed"
        flag_tag = "_dirflag" if (self.add_reverse_edges and self.add_direction_flag) else ""
        return f"{self.feat_root}_homo_{dir_tag}{flag_tag}.pt"

    def download(self):
        return

    def _load_features(self, name: str) -> torch.Tensor:
        path = os.path.join(self.root, self.feat_root, f"{name}.safetensors")
        return load_file(path)[BatchKeys.FEATURES]

    def process(self):
        node_x = self._load_features("Node")
        raw_edge_x = self._load_features("Edge")
        feat_dim = raw_edge_x.size(-1) if raw_edge_x.numel() > 0 else node_x.size(-1)

        edges_path = os.path.join(self.root, SubDirs.EDGES, "edges.csv")
        edges_df = pd.read_csv(edges_path)

        if len(edges_df) == 0:
            edge_ids = torch.empty((0,), dtype=torch.long)
            edge_index = torch.empty((2, 0), dtype=torch.long)
            out_edge_dim = feat_dim + 2 if (self.add_reverse_edges and self.add_direction_flag) else feat_dim
            edge_attr = torch.empty((0, out_edge_dim), dtype=node_x.dtype)
            num_directed = 0
        else:
            edge_ids = torch.as_tensor(edges_df["edge_idx"].values, dtype=torch.long)
            fwd_edge_index = torch.as_tensor(edges_df[["h", "t"]].values.T, dtype=torch.long)
            fwd_attr = raw_edge_x[edge_ids]
            num_directed = int(edge_ids.numel())

            if self.add_reverse_edges:
                rev_edge_index = torch.stack([fwd_edge_index[1], fwd_edge_index[0]], dim=0)
                edge_index = torch.cat([fwd_edge_index, rev_edge_index], dim=1)
                if self.add_direction_flag:
                    fwd_flag = torch.tensor([1.0, 0.0], dtype=fwd_attr.dtype).expand(num_directed, 2)
                    rev_flag = torch.tensor([0.0, 1.0], dtype=fwd_attr.dtype).expand(num_directed, 2)
                    edge_attr = torch.cat(
                        [
                            torch.cat([fwd_attr, fwd_flag], dim=-1),
                            torch.cat([fwd_attr, rev_flag], dim=-1),
                        ],
                        dim=0,
                    )
                else:
                    edge_attr = torch.cat([fwd_attr, fwd_attr], dim=0)
            else:
                edge_index = fwd_edge_index
                edge_attr = fwd_attr

        data = Data(
            x=node_x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            edge_ids=edge_ids,
            raw_edge_x=raw_edge_x,
            num_directed_edges=num_directed,
        )

        target_path = self.processed_paths[0]
        tmp_path = f"{target_path}.{socket.gethostname()}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
        try:
            torch.save(self.collate([data]), tmp_path)
            os.replace(tmp_path, target_path)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise
