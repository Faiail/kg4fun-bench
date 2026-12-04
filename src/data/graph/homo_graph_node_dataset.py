from torch_geometric.data import Data
from .hetero_graph_node_dataset import HeteroGraphNodeDataset


class HomoGraphNodeDataset(HeteroGraphNodeDataset):
    def __init__(
        self,
        dataset: str,
        input_kg_params: dict,
        schema_kg_params: dict,
        graph_name: str = "HomoKG4FUNGraph",
    ):
        super().__init__(
            dataset=dataset,
            input_kg_params=input_kg_params,
            schema_kg_params=schema_kg_params,
            graph_name=graph_name,
        )

    def get_graphs(self) -> dict[str, Data]:
        return super().get_graphs()
