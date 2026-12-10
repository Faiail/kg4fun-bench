from src.data.graph.homo_graph_edge_dataset import HomoGraphEdgeDataset
from .text_lookup import HomoTextLookup, build_single_item_multimodal_batch


class MultimodalHomoEdgeDataset(HomoGraphEdgeDataset):
    """Training dataset returning aligned homogeneous graph indices and edge texts."""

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
        self.text_lookup = HomoTextLookup(
            input_kg_root=input_kg_params["root"],
            schema_kg_root=schema_kg_params["root"],
            load_nodes=False,
            load_edges=True,
        )

    def collate_fn(self, batch: list) -> dict:
        graph_batch = super().collate_fn(batch)
        return build_single_item_multimodal_batch(
            graph_batch=graph_batch,
            in_texts=self.text_lookup.input_edge_texts,
            sch_texts=self.text_lookup.schema_edge_texts,
        )
