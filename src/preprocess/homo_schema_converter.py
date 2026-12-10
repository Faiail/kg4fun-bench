import os
import pandas as pd
from tqdm import tqdm
from src.utils import ParameterKeys, save_json
from .hetero_schema_converter import HeteroSchemaConverter


class HomoSchemaConverter(HeteroSchemaConverter):
    """
    Converts a KG4Fun target schema into a homogeneous edge-attributed graph representation:
    - entities/Node.csv       (idx, class)
    - entities/Edge.csv       (idx, relation)
    - links/edges.csv         (edge_idx, h, t)  -- direct Class -> Class edges
    - entity_properties.json
    - schema_mapping.json
    """

    def process_direct_edges(
        self,
        cls2idx: dict[any, int],
        rel2idx: dict[any, int],
    ) -> tuple[pd.DataFrame, dict[str, int], dict[any, list[int]]]:
        edge_rows = []
        tuple2comp = {}
        comp2tuple = {}

        components = self._normalize_items(self.connected_components)
        pbar = tqdm(components, desc="Processing homo schema edges") if self.pbar else components

        for comp in pbar:
            comp_id = comp.get(ParameterKeys.COMPONENT_ID)
            if comp_id is None:
                continue

            edge_types = comp.get(ParameterKeys.EDGE_TYPES, [])
            if not edge_types:
                continue

            sample_et = edge_types[0]
            head_cls = sample_et[0]
            tail_cls = sample_et[2]

            comp2tuple[comp_id] = [head_cls, tail_cls]
            comp2tuple[str(comp_id)] = [head_cls, tail_cls]

            for et in edge_types:
                key = f"{et[0]}_{et[1]}_{et[2]}"
                tuple2comp[key] = comp_id

            r_idx = rel2idx.get(comp_id, rel2idx.get(str(comp_id)))
            h_idx = cls2idx.get(head_cls, cls2idx.get(str(head_cls)))
            t_idx = cls2idx.get(tail_cls, cls2idx.get(str(tail_cls)))

            if r_idx is not None and h_idx is not None and t_idx is not None:
                edge_rows.append({"edge_idx": int(r_idx), "h": int(h_idx), "t": int(t_idx)})

        if self.edge_component_mapping:
            ecm_items = self._normalize_items(self.edge_component_mapping)
            for item in ecm_items:
                et = item.get(ParameterKeys.EDGE_TYPE)
                comp_id = item.get(ParameterKeys.COMPONENT_ID)
                if et and comp_id is not None:
                    key = f"{et[0]}_{et[1]}_{et[2]}"
                    if key not in tuple2comp:
                        tuple2comp[key] = comp_id

        # Add prune self-loop: Prune Node -> Prune Node with Prune Edge
        prune_h = cls2idx.get(-1, cls2idx.get("-1"))
        prune_r = rel2idx.get(-1, rel2idx.get("-1"))
        if prune_h is not None and prune_r is not None:
            edge_rows.append({"edge_idx": int(prune_r), "h": int(prune_h), "t": int(prune_h)})
            comp2tuple[-1] = [-1, -1]
            comp2tuple["-1"] = [-1, -1]

        if edge_rows:
            edges_df = (
                pd.DataFrame(edge_rows)
                .drop_duplicates()
                .sort_values(["edge_idx", "h", "t"])
                .reset_index(drop=True)
            )
        else:
            edges_df = pd.DataFrame(columns=["edge_idx", "h", "t"])

        return edges_df, tuple2comp, comp2tuple

    def __call__(self) -> None:
        print("1. Processing Homogeneous Schema Nodes (Classes)...")
        class_df, cls2idx, class_properties = self.process_classes()
        node_csv_path = os.path.join(self.entities_dir, "Node.csv")
        class_df.to_csv(node_csv_path, index=False)
        print(f"Saved {len(class_df)} schema nodes to {node_csv_path}")

        print("2. Processing Homogeneous Schema Edges (Relations)...")
        rel_df, rel2idx, rel_properties = self.process_relations()
        edge_csv_path = os.path.join(self.entities_dir, "Edge.csv")
        rel_df.to_csv(edge_csv_path, index=False)
        print(f"Saved {len(rel_df)} schema edges to {edge_csv_path}")

        print("3. Processing Direct Schema Links (edge_idx, h, t)...")
        edges_df, tuple2comp, comp2tuple = self.process_direct_edges(cls2idx, rel2idx)
        edges_csv_path = os.path.join(self.links_dir, "edges.csv")
        edges_df.to_csv(edges_csv_path, index=False)
        print(f"Saved {len(edges_df)} direct schema edges to {edges_csv_path}")

        print("4. Saving entity properties...")
        all_properties = {**class_properties, **rel_properties}
        properties_path = os.path.join(self.out_dir, "entity_properties.json")
        save_json(all_properties, properties_path)
        print(f"Saved {len(all_properties)} entity properties to {properties_path}")

        print("5. Saving schema mappings for Input KG Converter...")
        mapping_data = {
            "cls2idx": {str(k): v for k, v in cls2idx.items()},
            "idx2cls": {str(v): k for k, v in cls2idx.items()},
            "rel2idx": {str(k): v for k, v in rel2idx.items()},
            "idx2rel": {str(v): k for k, v in rel2idx.items()},
            "tuple2comp": tuple2comp,
            "comp2tuple": {str(k): v for k, v in comp2tuple.items()},
        }
        mapping_path = os.path.join(self.out_dir, "schema_mapping.json")
        save_json(mapping_data, mapping_path)
        print(f"Saved schema mapping metadata to {mapping_path}")

        print("Homogeneous schema conversion completed successfully!")
