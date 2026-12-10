from torch_geometric.data import Data
from .val_hetero_graph_edge_dataset import ValHeteroGraphEdgeDataset


class ValHomoGraphEdgeDataset(ValHeteroGraphEdgeDataset):
    def __init__(
        self,
        annotations: str,
        input_edge_mapping: str,
        schema_edge_mapping: str,
        input_kg_params: dict,
        schema_kg_params: dict,
        graph_name: str = "HomoKG4FUNGraph",
    ):
        super().__init__(
            annotations=annotations,
            input_edge_mapping=input_edge_mapping,
            schema_edge_mapping=schema_edge_mapping,
            input_kg_params=input_kg_params,
            schema_kg_params=schema_kg_params,
            graph_name=graph_name,
        )
        self.num_classes = len(self.schema_edge_mapping)

    def get_graphs(self) -> dict[str, Data]:
        return super().get_graphs()
