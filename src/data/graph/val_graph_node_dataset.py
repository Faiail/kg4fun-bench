from torch.utils.data import Dataset
from .kg4fun_graph import KG4FUNGraph
from src.data.utils import BatchKeys
from torch_geometric.data import HeteroData
import pandas as pd


class ValGraphNodeDataset(Dataset):
    def __init__(
        self, annotations: str, input_kg_params: dict, schema_kg_params: dict
    ) -> None:
        super().__init__()
        self.annotations = pd.read_csv(annotations, index_col=0)
        self.input_kg = KG4FUNGraph(**input_kg_params)
        self.schema_kg = KG4FUNGraph(**schema_kg_params)

    def __len__(self):
        return len(self.annotations)

    def __getitem__(self, index):
        return self.annotations.loc[index].values.item()

    def get_graphs(self) -> dict[str, HeteroData]:
        return {BatchKeys.INPUT: self.input_kg, BatchKeys.SCHEMA: self.schema_kg}
