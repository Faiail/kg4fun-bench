import pandas as pd
from torch.utils.data import Dataset
from torch_geometric.data import Data

from src.data.utils import BatchKeys
from .graph_factory import get_graph_cls


class ValHomoGraphCompleteDataset(Dataset):
    def __init__(
        self,
        node_annotations: str,
        edge_annotations: str,
        edges: str,
        input_node_mapping: str,
        input_edge_mapping: str,
        schema_node_mapping: str,
        schema_edge_mapping: str,
        input_kg_params: dict,
        schema_kg_params: dict,
        graph_name: str = "HomoKG4FUNGraph",
    ) -> None:
        super().__init__()
        graph_cls = get_graph_cls(graph_name)
        self.input_kg = graph_cls(**input_kg_params)[0]
        self.schema_kg = graph_cls(**schema_kg_params)[0]
        self.node_annotations = pd.read_csv(node_annotations, index_col=0)
        self.edge_annotations = pd.read_csv(edge_annotations)
        self.edges = pd.read_csv(edges, index_col="edge_idx")
        self.input_node_mapping = pd.read_csv(input_node_mapping, index_col=0)
        self.input_edge_mapping = pd.read_csv(input_edge_mapping, index_col=0)
        self.schema_node_mapping = pd.read_csv(schema_node_mapping, index_col=0)
        self.schema_edge_mapping = pd.read_csv(schema_edge_mapping, index_col=0)
        self.node_num_classes = len(self.schema_node_mapping)
        self.rel_num_classes = len(self.schema_edge_mapping)

    def __len__(self):
        return len(self.edge_annotations)

    def __getitem__(self, index):
        input_idx, schema_idx = self.edge_annotations.iloc[index].tolist()
        edge_row = self.edges.loc[input_idx]
        head_node = int(edge_row["h"])
        tail_node = int(edge_row["t"])
        head_cls = int(self.node_annotations.loc[head_node].item())
        tail_cls = int(self.node_annotations.loc[tail_node].item())

        head_qid = self.input_node_mapping.loc[head_node].item()
        tail_qid = self.input_node_mapping.loc[tail_node].item()
        input_pid = self.input_edge_mapping.loc[input_idx].item()
        gts = {
            BatchKeys.HEAD: head_cls,
            BatchKeys.TAIL: tail_cls,
            BatchKeys.REL: int(schema_idx),
        }
        return {
            BatchKeys.INPUT: {
                BatchKeys.HEAD: head_node,
                BatchKeys.REL: int(input_idx),
                BatchKeys.TAIL: tail_node,
            },
            BatchKeys.QID: {
                BatchKeys.HEAD: head_qid,
                BatchKeys.REL: input_pid,
                BatchKeys.TAIL: tail_qid,
            },
            BatchKeys.GT: gts,
        }

    def get_graphs(self) -> dict[str, Data]:
        return {BatchKeys.INPUT: self.input_kg, BatchKeys.SCHEMA: self.schema_kg}
