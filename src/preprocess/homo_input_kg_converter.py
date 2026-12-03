import os
import pandas as pd
from src.utils import ParameterKeys, save_json
from .hetero_input_kg_converter import HeteroInputKGConverter


class HomoInputKGConverter(HeteroInputKGConverter):
    """
    Converts a KG4Fun input KG into a homogeneous edge-attributed graph representation:
    - entities/Node.csv             (idx, qid)
    - entities/Edge.csv             (idx, edge)
    - links/edges.csv               (edge_idx, h, t) -- direct Node -> Node edges
    - entity_properties.json
    - annotations/node_annotations.{csv,json}
    - annotations/edge_annotations.{csv,json}
    """

    def process_entities_and_direct_edges(
        self,
    ) -> tuple[
        pd.DataFrame,
        pd.DataFrame,
        pd.DataFrame,
        dict[str, dict],
        dict[str, int],
        dict[tuple[str, str, str], int],
    ]:
        # 1. Collect all unique node QIDs
        unique_qids = set()
        for n in self.nodes_data:
            qid = n.get(ParameterKeys.QID)
            if qid:
                unique_qids.add(qid)

        for e in self.raw_edges:
            hq = e.get(ParameterKeys.HEAD_QID)
            tq = e.get(ParameterKeys.TAIL_QID)
            if hq:
                unique_qids.add(hq)
            if tq:
                unique_qids.add(tq)

        sorted_qids = sorted(unique_qids)
        node2idx = {qid: i for i, qid in enumerate(sorted_qids)}
        node_df = pd.DataFrame([{"idx": i, "qid": qid} for i, qid in enumerate(sorted_qids)])

        # 2. Deduplicate unique physical triples: (head_qid, pid, tail_qid)
        unique_triples = set()
        for e in self.raw_edges:
            hq = e.get(ParameterKeys.HEAD_QID)
            tq = e.get(ParameterKeys.TAIL_QID)
            et = e.get(ParameterKeys.EDGE_TYPE, {})
            pid = (
                et.get(ParameterKeys.PID)
                if isinstance(et, dict)
                else (et[1] if isinstance(et, list) and len(et) > 1 else None)
            )
            if hq and tq and pid:
                unique_triples.add((hq, pid, tq))

        sorted_triples = sorted(unique_triples)
        triple2edge_idx = {triple: i for i, triple in enumerate(sorted_triples)}
        edge_df = pd.DataFrame([{"idx": i, "edge": f"edge_{i}"} for i in range(len(sorted_triples))])

        # 3. Direct Node -> Node edges table (1-to-1 with Edge.csv)
        direct_edges = []
        for triple, e_idx in triple2edge_idx.items():
            hq, pid, tq = triple
            if hq in node2idx and tq in node2idx:
                direct_edges.append(
                    {"edge_idx": int(e_idx), "h": int(node2idx[hq]), "t": int(node2idx[tq])}
                )

        edges_df = (
            pd.DataFrame(direct_edges)
            if direct_edges
            else pd.DataFrame(columns=["edge_idx", "h", "t"])
        )

        # 4. Build entity_properties (nodes + edge instances carrying their PID semantics)
        properties = {}
        for qid in sorted_qids:
            info = self.node_info.get(qid, {})
            properties[qid] = {
                "label": info.get("itemLabel", "Unknown Label"),
                "description": info.get("itemDescription", "-"),
            }

        for triple, e_idx in triple2edge_idx.items():
            hq, pid, tq = triple
            info = self.edge_info.get(pid, {})
            properties[f"edge_{e_idx}"] = {
                "label": info.get("itemLabel", f"Relation {pid}"),
                "description": info.get("itemDescription", "-"),
                "pid": pid,
                "head_qid": hq,
                "tail_qid": tq,
            }

        return node_df, edge_df, edges_df, properties, node2idx, triple2edge_idx

    def __call__(self) -> None:
        print("1. Processing Homogeneous Input KG Entities and Direct Edges...")
        (
            node_df,
            edge_df,
            edges_df,
            properties,
            node2idx,
            triple2edge_idx,
        ) = self.process_entities_and_direct_edges()

        node_csv_path = os.path.join(self.entities_dir, "Node.csv")
        edge_csv_path = os.path.join(self.entities_dir, "Edge.csv")
        node_df.to_csv(node_csv_path, index=False)
        edge_df.to_csv(edge_csv_path, index=False)
        print(f"Saved {len(node_df)} nodes and {len(edge_df)} edges.")

        edges_csv_path = os.path.join(self.links_dir, "edges.csv")
        edges_df.to_csv(edges_csv_path, index=False)
        print(f"Saved {len(edges_df)} direct edges to {edges_csv_path}.")

        props_path = os.path.join(self.out_dir, "entity_properties.json")
        save_json(properties, props_path)
        print(f"Saved {len(properties)} entity properties to {props_path}")

        print("2. Generating Ground-Truth Annotations using Schema Indices...")
        node_annot_df, edge_annot_df = self.process_annotations(node2idx, triple2edge_idx)

        node_annot_csv_path = os.path.join(self.annotations_dir, "node_annotations.csv")
        edge_annot_csv_path = os.path.join(self.annotations_dir, "edge_annotations.csv")
        node_annot_df.to_csv(node_annot_csv_path, index=False)
        edge_annot_df.to_csv(edge_annot_csv_path, index=False)

        node_annot_json_path = os.path.join(self.annotations_dir, "node_annotations.json")
        edge_annot_json_path = os.path.join(self.annotations_dir, "edge_annotations.json")
        save_json(node_annot_df.to_dict(orient="records"), node_annot_json_path)
        save_json(edge_annot_df.to_dict(orient="records"), edge_annot_json_path)

        print(f"Saved {len(node_annot_df)} node annotation rows to {node_annot_csv_path}")
        print(f"Saved {len(edge_annot_df)} edge annotation rows to {edge_annot_csv_path}")

        print("Homogeneous Input KG conversion completed successfully!")
