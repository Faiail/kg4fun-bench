from typing import Tuple
from torch.utils.data import DataLoader
from src.data.graph.val_homo_graph_complete_dataset import ValHomoGraphCompleteDataset
from src.data.utils import BatchKeys
from .text_lookup import HomoTextLookup, make_schema_text_loader


class ValMultimodalHomoCompleteDataset(ValHomoGraphCompleteDataset):
    """Validation/test dataset returning aligned graph triple indices and triple texts."""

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
        super().__init__(
            node_annotations=node_annotations,
            edge_annotations=edge_annotations,
            edges=edges,
            input_node_mapping=input_node_mapping,
            input_edge_mapping=input_edge_mapping,
            schema_node_mapping=schema_node_mapping,
            schema_edge_mapping=schema_edge_mapping,
            input_kg_params=input_kg_params,
            schema_kg_params=schema_kg_params,
            graph_name=graph_name,
        )
        self.text_lookup = HomoTextLookup(
            input_kg_root=input_kg_params["root"],
            schema_kg_root=schema_kg_params["root"],
            load_nodes=True,
            load_edges=True,
        )

    def __getitem__(self, index: int) -> dict:
        item = super().__getitem__(index)
        g_in = item[BatchKeys.INPUT]
        tl = self.text_lookup
        return {
            BatchKeys.GRAPH: g_in,
            BatchKeys.TEXT: {
                BatchKeys.INPUT_HEAD: tl.input_node_texts[g_in[BatchKeys.HEAD]],
                BatchKeys.INPUT_REL: tl.input_edge_texts[g_in[BatchKeys.REL]],
                BatchKeys.INPUT_TAIL: tl.input_node_texts[g_in[BatchKeys.TAIL]],
            },
            BatchKeys.QID: item[BatchKeys.QID],
            BatchKeys.GT: item[BatchKeys.GT],
        }

    def get_schema_items(
        self, batch_size: int = 1, num_workers: int = 0
    ) -> Tuple[DataLoader, DataLoader]:
        node_loader = make_schema_text_loader(
            texts=self.text_lookup.schema_node_texts,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        edge_loader = make_schema_text_loader(
            texts=self.text_lookup.schema_edge_texts,
            batch_size=batch_size,
            num_workers=num_workers,
        )
        return node_loader, edge_loader
