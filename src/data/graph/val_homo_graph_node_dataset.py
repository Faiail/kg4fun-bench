from torch_geometric.data import Data
from .val_hetero_graph_node_dataset import ValHeteroGraphNodeDataset


class ValHomoGraphNodeDataset(ValHeteroGraphNodeDataset):
    def __init__(
        self,
        annotations: str,
        input_node_mapping: str,
        schema_node_mapping: str,
        input_kg_params: dict,
        schema_kg_params: dict,
        graph_name: str = "HomoKG4FUNGraph",
    ) -> None:
        super().__init__(
            annotations=annotations,
            input_node_mapping=input_node_mapping,
            schema_node_mapping=schema_node_mapping,
            input_kg_params=input_kg_params,
            schema_kg_params=schema_kg_params,
            graph_name=graph_name,
        )

    def get_graphs(self) -> dict[str, Data]:
        return super().get_graphs()
