from torch.utils.data import Dataset
from .kg4fun_graph import KG4FUNGraph
from src.data.utils import BatchKeys
from torch_geometric.data import HeteroData
import pandas as pd


class ValGraphNodeDataset(Dataset):
    def __init__(
        self,
        annotations: str,
        input_node_mapping: str,
        schema_node_mapping: str,
        input_kg_params: dict,
        schema_kg_params: dict,
    ) -> None:
        super().__init__()
        self.annotations = pd.read_csv(annotations)
        self.input_node_mapping = pd.read_csv(input_node_mapping, index_col=0)
        self.schema_node_mapping = pd.read_csv(schema_node_mapping, index_col=0)
        self.input_kg = KG4FUNGraph(**input_kg_params)[0]
        self.schema_kg = KG4FUNGraph(**schema_kg_params)[0]
        self.num_classes = self.annotations[self.annotations.columns[1]].values.max().item() + 1

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        input_idx, schema_idx = self.annotations.iloc[index].tolist()
        input_qid = self.input_node_mapping.loc[input_idx].item()
        return {
            BatchKeys.INPUT: input_idx,
            BatchKeys.GT: schema_idx,
            BatchKeys.QID: input_qid,
        }

    def get_graphs(self) -> dict[str, HeteroData]:
        return {BatchKeys.INPUT: self.input_kg, BatchKeys.SCHEMA: self.schema_kg}
