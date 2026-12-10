import pandas as pd
from torch.utils.data import Dataset
from src.data.utils import BatchKeys
from .graph_factory import get_graph_cls
from torch_geometric.data import HeteroData
import torch


class HeteroGraphCompleteDataset(Dataset):
    def __init__(
        self,
        node_annotations: str,
        edge_annotations: str,
        head_rel: str,
        tail_rel: str,
        input_kg_params: dict,
        schema_kg_params: dict,
        graph_name: str = "HeteroKG4FUNGraph",
    ) -> None:
        super().__init__()
        graph_cls = get_graph_cls(graph_name)
        self.input_kg = graph_cls(**input_kg_params)[0]
        self.schema_kg = graph_cls(**schema_kg_params)[0]
        self.node_annotations = pd.read_csv(node_annotations, index_col=0)
        self.edge_annotations = pd.read_csv(edge_annotations)
        self.head_rel = pd.read_csv(head_rel, index_col=1)
        self.tail_rel = pd.read_csv(tail_rel, index_col=0)

    def __len__(self):
        return len(self.edge_annotations)

    def __getitem__(self, index):
        input_edge, target_relation = self.edge_annotations.iloc[index].tolist()
        head_node = self.head_rel.loc[input_edge].item()
        tail_node = self.tail_rel.loc[input_edge].item()
        head_cls = self.node_annotations.loc[head_node].item()
        tail_cls = self.node_annotations.loc[tail_node].item()

        return {
            BatchKeys.INPUT: {
                BatchKeys.HEAD: head_node,
                BatchKeys.REL: input_edge,
                BatchKeys.TAIL: tail_node,
            },
            BatchKeys.SCHEMA: {
                BatchKeys.HEAD: head_cls,
                BatchKeys.REL: target_relation,
                BatchKeys.TAIL: tail_cls,
            },
        }

    def collate_fn(self, batch: list) -> dict:
        head_pairs = list(
            dict.fromkeys(
                (x[BatchKeys.INPUT][BatchKeys.HEAD], x[BatchKeys.SCHEMA][BatchKeys.HEAD])
                for x in batch
            )
        )
        tail_pairs = list(
            dict.fromkeys(
                (x[BatchKeys.INPUT][BatchKeys.TAIL], x[BatchKeys.SCHEMA][BatchKeys.TAIL])
                for x in batch
            )
        )

        input_heads = [p[0] for p in head_pairs]
        target_heads = [p[1] for p in head_pairs]

        input_rels = [x[BatchKeys.INPUT][BatchKeys.REL] for x in batch]
        target_rels = [x[BatchKeys.SCHEMA][BatchKeys.REL] for x in batch]

        input_tails = [p[0] for p in tail_pairs]
        target_tails = [p[1] for p in tail_pairs]

        unique_heads = list(set(target_heads))
        unique_rels = list(set(target_rels))
        unique_tails = list(set(target_tails))

        head2batch = {v: k for k, v in enumerate(unique_heads)}
        rel2batch = {v: k for k, v in enumerate(unique_rels)}
        tail2batch = {v: k for k, v in enumerate(unique_tails)}

        return {
            BatchKeys.INPUT: {
                BatchKeys.HEAD: input_heads,
                BatchKeys.REL: input_rels,
                BatchKeys.TAIL: input_tails,
            },
            BatchKeys.SCHEMA: {
                BatchKeys.HEAD: unique_heads,
                BatchKeys.REL: unique_rels,
                BatchKeys.TAIL: unique_tails,
            },
            BatchKeys.GT: {
                BatchKeys.HEAD: torch.as_tensor(
                    [head2batch[x] for x in target_heads], dtype=torch.long
                ),
                BatchKeys.REL: torch.as_tensor(
                    [rel2batch[x] for x in target_rels], dtype=torch.long
                ),
                BatchKeys.TAIL: torch.as_tensor(
                    [tail2batch[x] for x in target_tails], dtype=torch.long
                ),
            },
        }

    def get_graphs(self) -> dict[str, HeteroData]:
        return {BatchKeys.INPUT: self.input_kg, BatchKeys.SCHEMA: self.schema_kg}
