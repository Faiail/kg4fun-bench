from src.data.graph.homo_graph_complete_dataset import HomoGraphCompleteDataset
from src.data.utils import BatchKeys
from .text_lookup import HomoTextLookup


class MultimodalHomoCompleteDataset(HomoGraphCompleteDataset):
    """Training dataset returning aligned homogeneous graph indices and triple texts."""

    def __init__(
        self,
        node_annotations: str,
        edge_annotations: str,
        edges: str,
        input_kg_params: dict,
        schema_kg_params: dict,
        graph_name: str = "HomoKG4FUNGraph",
    ) -> None:
        super().__init__(
            node_annotations=node_annotations,
            edge_annotations=edge_annotations,
            edges=edges,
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

    def collate_fn(self, batch: list) -> dict:
        graph_batch = super().collate_fn(batch)
        g_in = graph_batch[BatchKeys.INPUT]
        g_sch = graph_batch[BatchKeys.SCHEMA]
        tl = self.text_lookup
        return {
            BatchKeys.GRAPH: {BatchKeys.INPUT: g_in, BatchKeys.SCHEMA: g_sch},
            BatchKeys.TEXT: {
                BatchKeys.INPUT_HEAD: [tl.input_node_texts[i] for i in g_in[BatchKeys.HEAD]],
                BatchKeys.INPUT_REL: [tl.input_edge_texts[i] for i in g_in[BatchKeys.REL]],
                BatchKeys.INPUT_TAIL: [tl.input_node_texts[i] for i in g_in[BatchKeys.TAIL]],
                BatchKeys.TARGET_HEAD: [tl.schema_node_texts[i] for i in g_sch[BatchKeys.HEAD]],
                BatchKeys.TARGET_REL: [tl.schema_edge_texts[i] for i in g_sch[BatchKeys.REL]],
                BatchKeys.TARGET_TAIL: [tl.schema_node_texts[i] for i in g_sch[BatchKeys.TAIL]],
            },
            BatchKeys.GT: graph_batch[BatchKeys.GT],
        }
