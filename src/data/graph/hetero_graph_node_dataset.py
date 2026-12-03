import pandas as pd
from torch.utils.data import Dataset
from src.data.utils import BatchKeys
from .graph_factory import get_graph_cls
from torch_geometric.data import HeteroData
import torch


class HeteroGraphNodeDataset(Dataset):
    def __init__(
        self,
        dataset: str,
        input_kg_params: dict,
        schema_kg_params: dict,
        graph_name: str = "HeteroKG4FUNGraph",
    ):
        super().__init__()
        self.dataset = pd.read_csv(dataset)
        graph_cls = get_graph_cls(graph_name)
        self.input_kg = graph_cls(**input_kg_params)[0]
        self.schema_kg = graph_cls(**schema_kg_params)[0]

    def __getitem__(self, index):
        input_node, target_node = self.dataset.iloc[index].tolist()
        return {
            BatchKeys.INPUT: input_node,
            BatchKeys.SCHEMA: target_node,
        }

    def __len__(self):
        return len(self.dataset)

    def collate_fn(self, batch: list) -> dict:
        input_idxs = [x[BatchKeys.INPUT] for x in batch]
        target_idxs = [x[BatchKeys.SCHEMA] for x in batch]
        unique_classes = list(set(target_idxs))
        class2batch = {v: k for k, v in enumerate(unique_classes)}
        gts = torch.as_tensor([class2batch[x] for x in target_idxs])
        return {
            BatchKeys.INPUT: input_idxs,
            BatchKeys.SCHEMA: unique_classes,
            BatchKeys.GT: gts,
        }

    def get_graphs(self) -> dict[str, HeteroData]:
        return {BatchKeys.INPUT: self.input_kg, BatchKeys.SCHEMA: self.schema_kg}
