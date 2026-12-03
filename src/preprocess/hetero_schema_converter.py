import os
import pandas as pd
from tqdm import tqdm
from src.utils import ParameterKeys, load_json, save_json


class HeteroSchemaConverter:
    """
    Converts a KG4Fun target schema into the heterogeneous graph representation:
    - entities/Class.csv
    - entities/Relation.csv
    - links/Class__head__Relation.csv
    - links/Relation__tail__Class.csv
    - entity_properties.json
    - schema_mapping.json
    """

    def __init__(self, parameters: dict) -> None:
        self.parameters = parameters
        self.init()

    def init(self) -> None:
        print("Init general parameters")
        self._init_general()
        print("Init data parameters")
        self._init_data()

    def _init_general(self) -> None:
        general_parameters = self.parameters.get(ParameterKeys.GENERAL, dict())
        self.out_dir = general_parameters.get(ParameterKeys.OUT_DIR, "./schema")
        self.entities_dir = os.path.join(self.out_dir, "entities")
        self.links_dir = os.path.join(self.out_dir, "links")
        os.makedirs(self.entities_dir, exist_ok=True)
        os.makedirs(self.links_dir, exist_ok=True)
        self.pbar = general_parameters.get(ParameterKeys.PBAR, True)

    def _init_data(self) -> None:
        dataset_parameters = self.parameters.get(ParameterKeys.DATA, dict())
        self.data_dir = dataset_parameters.get(ParameterKeys.DATA_DIR, "./")

        # 1. Load node_type_info (classes)
        node_type_info_path = self._get_node_type_info_path()
        print(f"Loading schema classes from {node_type_info_path}...")
        self.node_type_info = load_json(node_type_info_path)
        node_types_path = os.path.join(self.data_dir, f"{ParameterKeys.NODE_TYPES}.json")
        self.node_types = load_json(node_types_path) if os.path.exists(node_types_path) else {}

        # 2. Load edge_type_info (relations)
        edge_type_info_path = self._get_edge_type_info_path()
        print(f"Loading schema relations from {edge_type_info_path}...")
        self.edge_type_info = load_json(edge_type_info_path)

        # 3. Load connected components (schema relation topology)
        connected_components_path = self._get_connected_components_path()
        print(f"Loading schema relation components from {connected_components_path}...")
        self.connected_components = load_json(connected_components_path)

        # 4. Optional edge_component_mapping
        ecm_path = self._get_edge_component_mapping_path()
        self.edge_component_mapping = load_json(ecm_path) if ecm_path and os.path.exists(ecm_path) else None

    def _get_node_type_info_path(self) -> str:
        candidates = [
            os.path.join(self.data_dir, ParameterKeys.NODE_TYPES, "summarization", "qwen3-8b", f"{ParameterKeys.NODE_TYPE_INFO}.json"),
            os.path.join(self.data_dir, f"{ParameterKeys.NODE_TYPE_INFO}.json"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"node_type_info.json not found in {self.data_dir}")

    def _get_edge_type_info_path(self) -> str:
        candidates = [
            os.path.join(self.data_dir, ParameterKeys.EDGE_TYPES, "summarization", "qwen-8b", f"{ParameterKeys.EDGE_TYPE_INFO}.json"),
            os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.EDGE_TYPE_INFO}.json"),
            os.path.join(self.data_dir, f"{ParameterKeys.EDGE_TYPE_INFO}.json"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"edge_type_info.json not found in {self.data_dir}")

    def _get_connected_components_path(self) -> str:
        candidates = [
            os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.CONNECTED_COMPONENTS}.json"),
            os.path.join(self.data_dir, f"{ParameterKeys.CONNECTED_COMPONENTS}.json"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        raise FileNotFoundError(f"connected_components.json not found in {self.data_dir}")

    def _get_edge_component_mapping_path(self) -> str | None:
        candidates = [
            os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.EDGE_COMPONENT_MAPPING}.json"),
            os.path.join(self.data_dir, f"{ParameterKeys.EDGE_COMPONENT_MAPPING}.json"),
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    def _normalize_items(self, raw_data) -> list[dict]:
        if isinstance(raw_data, list):
            items = []
            for elem in raw_data:
                if isinstance(elem, dict):
                    # Check if it's {"cls_7": {"name": 7, ...}}
                    if len(elem) == 1 and not any(k in elem for k in ("idx", "name", ParameterKeys.COMPONENT_ID, "itemLabel", "label")):
                        k, v = next(iter(elem.items()))
                        if isinstance(v, dict):
                            idx_val = v.get("idx", v.get("name", k))
                            items.append({"idx": int(idx_val) if str(idx_val).lstrip('-').isdigit() else idx_val, **v})
                        else:
                            items.append({"idx": int(k) if str(k).lstrip('-').isdigit() else k, "value": v})
                    else:
                        idx_val = elem.get("idx", elem.get("name", elem.get(ParameterKeys.COMPONENT_ID)))
                        items.append({"idx": int(idx_val) if str(idx_val).lstrip('-').isdigit() else idx_val, **elem})
                else:
                    items.append({"idx": int(elem) if str(elem).lstrip('-').isdigit() else elem})
            return items
        if isinstance(raw_data, dict):
            items = []
            for k, v in raw_data.items():
                if isinstance(v, dict):
                    idx_val = v.get("idx", v.get("name", k))
                    items.append({"idx": int(idx_val) if str(idx_val).lstrip('-').isdigit() else idx_val, **v})
                else:
                    items.append({"idx": int(k) if str(k).lstrip('-').isdigit() else k, "value": v})
            return items
        raise ValueError(f"Unsupported data format: {type(raw_data)}")

    def process_classes(self) -> tuple[pd.DataFrame, dict[any, int], dict[str, dict]]:
        if isinstance(self.node_type_info, dict):
            items = []
            for k, v in self.node_type_info.items():
                if isinstance(v, dict):
                    if "idx" in v:
                        cls_idx = v["idx"]
                    elif k in self.node_types:
                        cls_idx = self.node_types[k].get(ParameterKeys.CLS_IDX, k)
                    else:
                        cls_idx = int(k) if str(k).lstrip('-').isdigit() else k
                    items.append({"idx": int(cls_idx) if str(cls_idx).lstrip('-').isdigit() else cls_idx, **v})
                else:
                    items.append({"idx": int(k) if str(k).lstrip('-').isdigit() else k, "value": v})
        else:
            items = self._normalize_items(self.node_type_info)

        # Exclude any pre-existing prune node (-1) from initial items to place it at index K
        valid_items = [item for item in items if str(item.get("idx")) != "-1" and item.get("idx") != -1]
        seen_idxs = set()
        unique_items = []
        for item in valid_items:
            idx = item["idx"]
            if idx not in seen_idxs:
                seen_idxs.add(idx)
                unique_items.append(item)

        items_sorted = sorted(
            unique_items,
            key=lambda x: int(x["idx"]) if str(x["idx"]).lstrip('-').isdigit() else str(x["idx"]),
        )

        class_rows = []
        cls2idx = {}
        class_properties = {}

        for i, item in enumerate(items_sorted):
            cls_idx = item["idx"]
            cls_id = f"class_{cls_idx}"
            cls2idx[cls_idx] = i
            cls2idx[str(cls_idx)] = i
            if str(cls_idx).isdigit():
                cls2idx[int(cls_idx)] = i
            class_rows.append({"idx": i, "class": cls_idx})
            prop_data = {
                "label": item.get("itemLabel", item.get("label", f"Class {cls_idx}")),
                "description": item.get("itemDescription", item.get("comment", item.get("description", "-"))),
                "cls_idx": cls_idx,
                "idx": i,
            }
            class_properties[cls_id] = prop_data
            if str(cls_idx) != str(i):
                class_properties[f"class_{i}"] = prop_data

        # Explicit Prune Node class placed at index K = len(items_sorted)
        prune_row_idx = len(items_sorted)
        cls2idx[-1] = prune_row_idx
        cls2idx["-1"] = prune_row_idx
        class_rows.append({"idx": prune_row_idx, "class": -1})
        prune_prop = {
            "label": "Prune Node",
            "description": "A node which is out of domain and must be pruned.",
            "cls_idx": -1,
            "idx": prune_row_idx,
        }
        class_properties["class_-1"] = prune_prop
        class_properties[f"class_{prune_row_idx}"] = prune_prop

        class_df = pd.DataFrame(class_rows)
        return class_df, cls2idx, class_properties

    def process_relations(self) -> tuple[pd.DataFrame, dict[any, int], dict[str, dict]]:
        items = self._normalize_items(self.edge_type_info)
        valid_items = [item for item in items if str(item.get("idx")) != "-1" and item.get("idx") != -1]
        seen_idxs = set()
        unique_items = []
        for item in valid_items:
            idx = item["idx"]
            if idx not in seen_idxs:
                seen_idxs.add(idx)
                unique_items.append(item)

        items_sorted = sorted(
            unique_items,
            key=lambda x: int(x["idx"]) if str(x["idx"]).lstrip('-').isdigit() else str(x["idx"]),
        )

        rel_rows = []
        rel2idx = {}
        rel_properties = {}

        for i, item in enumerate(items_sorted):
            comp_id = item["idx"]
            rel_id = f"rel_{comp_id}"
            rel2idx[comp_id] = i
            rel2idx[str(comp_id)] = i
            if str(comp_id).isdigit():
                rel2idx[int(comp_id)] = i
            rel_rows.append({"idx": i, "relation": comp_id})
            prop_data = {
                "label": item.get("itemLabel", item.get("label", f"Relation {comp_id}")),
                "description": item.get("itemDescription", item.get("comment", item.get("description", "-"))),
                "component_id": comp_id,
                "idx": i,
            }
            rel_properties[rel_id] = prop_data
            if str(comp_id) != str(i):
                rel_properties[f"rel_{i}"] = prop_data

        # Explicit Prune Edge relation placed at index M = len(items_sorted)
        prune_row_idx = len(items_sorted)
        rel2idx[-1] = prune_row_idx
        rel2idx["-1"] = prune_row_idx
        rel_rows.append({"idx": prune_row_idx, "relation": -1})
        prune_rel_prop = {
            "label": "Prune Edge",
            "description": "An edge which is out of domain and must be pruned.",
            "component_id": -1,
            "idx": prune_row_idx,
        }
        rel_properties["rel_-1"] = prune_rel_prop
        rel_properties[f"rel_{prune_row_idx}"] = prune_rel_prop

        rel_df = pd.DataFrame(rel_rows)
        return rel_df, rel2idx, rel_properties

    def process_links(
        self,
        cls2idx: dict[any, int],
        rel2idx: dict[any, int],
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int], dict[any, list[int]]]:
        head_links = []
        tail_links = []
        tuple2comp = {}
        comp2tuple = {}

        components = self._normalize_items(self.connected_components)
        pbar = tqdm(components, desc="Processing schema links") if self.pbar else components

        for comp in pbar:
            comp_id = comp.get(ParameterKeys.COMPONENT_ID)
            if comp_id is None:
                continue

            edge_types = comp.get(ParameterKeys.EDGE_TYPES, [])
            if not edge_types:
                continue

            # First edge type defines the head_cls and tail_cls for this component
            sample_et = edge_types[0]
            head_cls = sample_et[0]
            tail_cls = sample_et[2]

            comp2tuple[comp_id] = [head_cls, tail_cls]
            comp2tuple[str(comp_id)] = [head_cls, tail_cls]

            # Register all (head, pid, tail) mappings to this component
            for et in edge_types:
                key = f"{et[0]}_{et[1]}_{et[2]}"
                tuple2comp[key] = comp_id

            # Add links if endpoints exist in the converted Class and Relation entities
            r_idx = rel2idx.get(comp_id, rel2idx.get(str(comp_id)))
            h_idx = cls2idx.get(head_cls, cls2idx.get(str(head_cls)))
            t_idx = cls2idx.get(tail_cls, cls2idx.get(str(tail_cls)))

            if r_idx is not None:
                if h_idx is not None:
                    head_links.append({"h": h_idx, "t": r_idx})
                if t_idx is not None:
                    tail_links.append({"h": r_idx, "t": t_idx})

        # If edge_component_mapping exists, ensure complete triple-to-comp mapping
        if self.edge_component_mapping:
            ecm_items = self._normalize_items(self.edge_component_mapping)
            for item in ecm_items:
                et = item.get(ParameterKeys.EDGE_TYPE)
                comp_id = item.get(ParameterKeys.COMPONENT_ID)
                if et and comp_id is not None:
                    key = f"{et[0]}_{et[1]}_{et[2]}"
                    if key not in tuple2comp:
                        tuple2comp[key] = comp_id

        # Add prune relation link: Prune Node -> Prune Rel -> Prune Node
        prune_h = cls2idx.get(-1, cls2idx.get("-1"))
        prune_r = rel2idx.get(-1, rel2idx.get("-1"))
        if prune_h is not None and prune_r is not None:
            head_links.append({"h": prune_h, "t": prune_r})
            tail_links.append({"h": prune_r, "t": prune_h})
            comp2tuple[-1] = [-1, -1]
            comp2tuple["-1"] = [-1, -1]

        head_df = pd.DataFrame(head_links).drop_duplicates() if head_links else pd.DataFrame(columns=["h", "t"])
        tail_df = pd.DataFrame(tail_links).drop_duplicates() if tail_links else pd.DataFrame(columns=["h", "t"])

        return head_df, tail_df, tuple2comp, comp2tuple

    def __call__(self) -> None:
        print("1. Processing Schema Classes...")
        class_df, cls2idx, class_properties = self.process_classes()
        class_csv_path = os.path.join(self.entities_dir, "Class.csv")
        class_df.to_csv(class_csv_path, index=False)
        print(f"Saved {len(class_df)} classes to {class_csv_path}")

        print("2. Processing Schema Relations...")
        rel_df, rel2idx, rel_properties = self.process_relations()
        rel_csv_path = os.path.join(self.entities_dir, "Relation.csv")
        rel_df.to_csv(rel_csv_path, index=False)
        print(f"Saved {len(rel_df)} relations to {rel_csv_path}")

        print("3. Processing Schema Links (head and tail)...")
        head_df, tail_df, tuple2comp, comp2tuple = self.process_links(cls2idx, rel2idx)
        head_csv_path = os.path.join(self.links_dir, "Class__head__Relation.csv")
        tail_csv_path = os.path.join(self.links_dir, "Relation__tail__Class.csv")
        head_df.to_csv(head_csv_path, index=False)
        tail_df.to_csv(tail_csv_path, index=False)
        print(f"Saved {len(head_df)} head links to {head_csv_path}")
        print(f"Saved {len(tail_df)} tail links to {tail_csv_path}")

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

        print("Schema conversion completed successfully!")
