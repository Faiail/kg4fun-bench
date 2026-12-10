import os
import pandas as pd
from torch.utils.data import DataLoader, Dataset

from src.data.text.template_keys import TemplateKeys
from src.data.utils import BatchKeys
from src.utils import load_json


def _format_label_desc(props: dict) -> str:
    label = props.get(BatchKeys.LABEL, "Unknown Label")
    desc = props.get(BatchKeys.DESCRIPTION, "Unknown Description")
    return f"{TemplateKeys.LABEL} {label} | {TemplateKeys.DESC} {desc}"


class HomoTextLookup:
    """Index-aligned text tables for a homogeneous KG4FUN split.

    Reads ``entities/{Node,Edge}.csv`` and ``entity_properties.json`` under
    ``input_kg_root`` and ``schema_kg_root`` so every graph node/edge index
    maps 1-to-1 to its prompt-formatted string.
    """

    def __init__(
        self,
        input_kg_root: str,
        schema_kg_root: str,
        load_nodes: bool = True,
        load_edges: bool = True,
    ) -> None:
        in_props = load_json(os.path.join(input_kg_root, "entity_properties.json"))
        sch_props = load_json(os.path.join(schema_kg_root, "entity_properties.json"))

        self.input_node_texts: list[str] = []
        self.schema_node_texts: list[str] = []
        self.input_edge_texts: list[str] = []
        self.schema_edge_texts: list[str] = []

        if load_nodes:
            in_nodes = pd.read_csv(
                os.path.join(input_kg_root, "entities", "Node.csv"), index_col=0
            )
            self.input_node_texts = [
                _format_label_desc(in_props[str(qid)]) for qid in in_nodes.iloc[:, 0]
            ]

            sch_nodes = pd.read_csv(
                os.path.join(schema_kg_root, "entities", "Node.csv"), index_col=0
            )
            self.schema_node_texts = [
                (
                    f"{TemplateKeys.LABEL} Prune Node | {TemplateKeys.DESC} A node which is out of domain and must be pruned."
                    if int(cid) == -1
                    else _format_label_desc(sch_props[f"class_{i}"])
                )
                for i, cid in enumerate(sch_nodes.iloc[:, 0])
            ]

        if load_edges:
            in_edges = pd.read_csv(
                os.path.join(input_kg_root, "entities", "Edge.csv"), index_col=0
            )
            edge_texts = []
            for eid in in_edges.iloc[:, 0]:
                ep = in_props[str(eid)]
                head_str = _format_label_desc(in_props[ep[BatchKeys.HEAD_QID]])
                tail_str = _format_label_desc(in_props[ep[BatchKeys.TAIL_QID]])
                rel_str = _format_label_desc(ep)
                edge_texts.append(
                    f"{TemplateKeys.HEAD} {head_str} | {TemplateKeys.TAIL} {tail_str} | {TemplateKeys.PID} {rel_str}"
                )
            self.input_edge_texts = edge_texts

            sch_edges = pd.read_csv(
                os.path.join(schema_kg_root, "entities", "Edge.csv"), index_col=0
            )
            self.schema_edge_texts = [
                (
                    f"{TemplateKeys.LABEL} Prune Edge | {TemplateKeys.DESC} An edge which is out of domain and must be pruned."
                    if int(rid) == -1
                    else _format_label_desc(sch_props[f"rel_{i}"])
                )
                for i, rid in enumerate(sch_edges.iloc[:, 0])
            ]


class SchemaTextDataset(Dataset):
    """Sequential dataset over ``0..C-1`` schema texts aligned with ``schema_kg``."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> dict[str, str]:
        return {BatchKeys.SCHEMA: self.texts[index]}


def make_schema_text_loader(
    texts: list[str], batch_size: int = 1, num_workers: int = 0
) -> DataLoader:
    return DataLoader(
        dataset=SchemaTextDataset(texts),
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        drop_last=False,
    )


def build_single_item_multimodal_batch(
    graph_batch: dict, in_texts: list[str], sch_texts: list[str]
) -> dict:
    """Attach aligned input/schema texts to a collated single-item graph batch."""
    input_idxs = graph_batch[BatchKeys.INPUT]
    schema_idxs = graph_batch[BatchKeys.SCHEMA]
    return {
        BatchKeys.GRAPH: {
            BatchKeys.INPUT: input_idxs,
            BatchKeys.SCHEMA: schema_idxs,
        },
        BatchKeys.TEXT: {
            BatchKeys.INPUT: [in_texts[i] for i in input_idxs],
            BatchKeys.SCHEMA: [sch_texts[c] for c in schema_idxs],
        },
        BatchKeys.GT: graph_batch[BatchKeys.GT],
    }


def format_val_single_item(item: dict, in_texts: list[str]) -> dict:
    """Attach aligned input text to a single-item validation/test sample."""
    input_idx = item[BatchKeys.INPUT]
    return {
        BatchKeys.GRAPH: input_idx,
        BatchKeys.TEXT: in_texts[input_idx],
        BatchKeys.GT: item[BatchKeys.GT],
        BatchKeys.QID: item[BatchKeys.QID],
    }
