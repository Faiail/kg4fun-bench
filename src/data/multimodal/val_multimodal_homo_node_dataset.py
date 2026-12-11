from torch.utils.data import DataLoader
from src.data.graph.val_homo_graph_node_dataset import ValHomoGraphNodeDataset
from .text_lookup import (
    HomoTextLookup,
    format_val_single_item,
    make_schema_text_loader,
)


class ValMultimodalHomoNodeDataset(ValHomoGraphNodeDataset):
    """Validation/test dataset returning aligned graph node indices and node texts."""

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
        self.text_lookup = HomoTextLookup(
            input_kg_root=input_kg_params["root"],
            schema_kg_root=schema_kg_params["root"],
            load_nodes=True,
            load_edges=False,
        )

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        return format_val_single_item(item, self.text_lookup.input_node_texts)

    def get_schema_items(
        self, batch_size: int = 1, num_workers: int = 0
    ) -> DataLoader:
        return make_schema_text_loader(
            texts=self.text_lookup.schema_node_texts,
            batch_size=batch_size,
            num_workers=num_workers,
        )
