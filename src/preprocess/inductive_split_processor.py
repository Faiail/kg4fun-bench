import os
import json
import glob
import random
import shutil
import networkx as nx
from tqdm import tqdm
from src.utils import load_json, save_json
from src.utils import ParameterKeys
from src.preprocess.ontomap.kg4fun_fields import ClassFields, RelFields
from torch_geometric.seed import seed_everything


class InductiveSplitProcessor:
    def __init__(self, parameters: dict):
        self.parameters = parameters
        self.init()

    def init(self):
        print("Init general parameters")
        self._init_general()
        print("Init data parameters")
        self._init_data()

    def _init_general(self):
        general_parameters = self.parameters.get(ParameterKeys.GENERAL, dict())
        self.out_dir = general_parameters.get(
            ParameterKeys.OUT_DIR, f"data/processed/kg4fun/inductive_splits"
        )
        os.makedirs(self.out_dir, exist_ok=True)
        self.pbar = general_parameters.get(ParameterKeys.PBAR, True)
        # 70% train, 10% val, 20% test by default
        self.train_ratio = general_parameters.get(ParameterKeys.TRAIN_RATIO, 0.7)
        self.val_ratio = general_parameters.get(ParameterKeys.VAL_RATIO, 0.1)
        self.seed = general_parameters.get(ParameterKeys.SEED, 42)
        seed_everything(self.seed)

    def _init_data(self):
        dataset_parameters = self.parameters.get(ParameterKeys.DATA, dict())
        self.data_dir = dataset_parameters.get(ParameterKeys.DATA_DIR, f"data/raw/kg4fun/dataset1")

        # Load global schema
        self.global_node_types = load_json(os.path.join(self.data_dir, f"{ParameterKeys.NODE_TYPES}.json"))
        self.global_edge_types = load_json(os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.EDGE_TYPES}.json"))
        
        # Load nodes
        print("Loading nodes...")
        self.nodes = load_json(os.path.join(self.data_dir, f"{ParameterKeys.NODES}.json"))
        
        # Load edges
        print("Loading edges from partitions...")
        edge_files = glob.glob(
            os.path.join(self.data_dir, ParameterKeys.EDGES, ParameterKeys.PARTITION, "part_*.json")
        )
        self.all_edges = []
        
        iter_files = tqdm(edge_files, desc="Loading edge partitions") if self.pbar else edge_files
        for ef in iter_files:
            self.all_edges.extend(load_json(ef))
            
        print(f"Total edges loaded: {len(self.all_edges)}")

    def _grow_island(self, G, target_size, unassigned):
        import collections
        island = set()
        while len(island) < target_size and unassigned:
            start_node = next(iter(unassigned))
            queue = collections.deque([start_node])
            unassigned.remove(start_node)
            island.add(start_node)
            
            while queue and len(island) < target_size:
                node = queue.popleft()
                neighbors = [n for n in G.neighbors(node) if n in unassigned]
                random.shuffle(neighbors)
                
                for neighbor in neighbors:
                    if len(island) >= target_size:
                        break
                    unassigned.remove(neighbor)
                    island.add(neighbor)
                    queue.append(neighbor)
        return island

    def filter_schema(self, target_node_types):
        # Only keep edge types where both head and tail are in the target node types
        filtered_edge_types = [
            et for et in self.global_edge_types 
            if et[ParameterKeys.HEAD_CLS] in target_node_types and et[ParameterKeys.TAIL_CLS] in target_node_types
        ]
        
        filtered_node_types = {
            qid: info for qid, info in self.global_node_types.items() 
            if info[ParameterKeys.CLS_IDX] in target_node_types
        }
        
        return {
            ParameterKeys.EDGE_TYPES: filtered_edge_types,
            ParameterKeys.NODE_TYPES: filtered_node_types
        }

    def _export_split(self, split_name, target_schema_nodes, target_minus_one_qids):
        split_dir = os.path.join(self.out_dir, split_name)
        edges_dir = os.path.join(split_dir, ParameterKeys.EDGES)
        partition_dir = os.path.join(edges_dir, ParameterKeys.PARTITION)
        os.makedirs(partition_dir, exist_ok=True)
        
        # 1. Filter Schema
        schema = self.filter_schema(target_schema_nodes.union({-1}))
        valid_pids = {et[ParameterKeys.PID] for et in schema[ParameterKeys.EDGE_TYPES]}
        
        # 2. Filter input graph
        # Nodes
        nodes_subset = [n for n in self.nodes if n[ParameterKeys.CLS_IDX] in target_schema_nodes]
        nodes_subset.extend([n for n in self.nodes if n[ParameterKeys.CLS_IDX] == -1 and n[ParameterKeys.QID] in target_minus_one_qids])
        valid_qids = {n[ParameterKeys.QID] for n in nodes_subset}
        
        # Edges (allow -1 prune classes as endpoints so out-of-domain edges are included)
        allowed_edge_classes = target_schema_nodes.union({-1})
        edges_subset = [
            e for e in self.all_edges 
            if e[ParameterKeys.HEAD_QID] in valid_qids and e[ParameterKeys.TAIL_QID] in valid_qids
               and e[ParameterKeys.EDGE_TYPE][ParameterKeys.HEAD_CLS] in allowed_edge_classes
               and e[ParameterKeys.EDGE_TYPE][ParameterKeys.TAIL_CLS] in allowed_edge_classes
        ]
        
        # Save filtered schemas
        save_json(schema[ParameterKeys.NODE_TYPES], os.path.join(split_dir, f"{ParameterKeys.NODE_TYPES}.json"))
        save_json(schema[ParameterKeys.EDGE_TYPES], os.path.join(edges_dir, f"{ParameterKeys.EDGE_TYPES}.json"))
        
        # Save nodes and edges
        save_json(nodes_subset, os.path.join(split_dir, f"{ParameterKeys.NODES}.json"))
        save_json(edges_subset, os.path.join(partition_dir, f"{ParameterKeys.PART_0}.json"))
        
        # 3. Filter other information files
        src_nti = os.path.join(self.data_dir, f"{ParameterKeys.NODE_TYPE_INFO}.json")
        if os.path.exists(src_nti):
            nti = load_json(src_nti)
            filtered_nti = {k: v for k, v in nti.items() if k in schema[ParameterKeys.NODE_TYPES]}
            save_json(filtered_nti, os.path.join(split_dir, f"{ParameterKeys.NODE_TYPE_INFO}.json"))

        src_ni = os.path.join(self.data_dir, f"{ParameterKeys.NODE_INFO}.json")
        if os.path.exists(src_ni):
            ni = load_json(src_ni)
            filtered_ni = {k: v for k, v in ni.items() if k in valid_qids}
            save_json(filtered_ni, os.path.join(split_dir, f"{ParameterKeys.NODE_INFO}.json"))
        
        src_edge_info = os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.EDGE_INFO}.json")
        if os.path.exists(src_edge_info):
            ei = load_json(src_edge_info)
            filtered_ei = {k: v for k, v in ei.items() if k in valid_pids}
            save_json(filtered_ei, os.path.join(edges_dir, f"{ParameterKeys.EDGE_INFO}.json"))

        # Filter node_types summarizations
        src_nt_dir = os.path.join(self.data_dir, ParameterKeys.NODE_TYPES)
        if os.path.isdir(src_nt_dir):
            shutil.copytree(src_nt_dir, os.path.join(split_dir, ParameterKeys.NODE_TYPES), dirs_exist_ok=True)
            for root, _, files in os.walk(os.path.join(split_dir, ParameterKeys.NODE_TYPES)):
                for file in files:
                    if file.endswith(".json"):
                        path = os.path.join(root, file)
                        try:
                            data = load_json(path)
                            if isinstance(data, list) and len(data) > 0 and ClassFields.IDX in data[0]:
                                filtered_data = [d for d in data if d[ClassFields.IDX] in target_schema_nodes]
                                save_json(filtered_data, path)
                        except Exception:
                            pass

        # Connected components and mappings (strictly restricted to this split's schema classes)
        valid_comp_ids = set()
        src_cc = os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.CONNECTED_COMPONENTS}.json")
        if os.path.exists(src_cc):
            cc = load_json(src_cc)
            filtered_cc = []
            for comp in cc:
                valid_ets = [
                    et for et in comp.get(ParameterKeys.EDGE_TYPES, [])
                    if et[0] in target_schema_nodes and et[2] in target_schema_nodes and et[1] in valid_pids
                ]
                if valid_ets:
                    comp_copy = comp.copy()
                    comp_copy[ParameterKeys.EDGE_TYPES] = valid_ets
                    filtered_cc.append(comp_copy)
                    if ParameterKeys.COMPONENT_ID in comp_copy:
                        valid_comp_ids.add(comp_copy[ParameterKeys.COMPONENT_ID])
            save_json(filtered_cc, os.path.join(edges_dir, f"{ParameterKeys.CONNECTED_COMPONENTS}.json"))

        # Filter edge_types summarizations (filter by valid component_id / idx or pid)
        src_et_dir = os.path.join(self.data_dir, ParameterKeys.EDGE_TYPES)
        if os.path.isdir(src_et_dir):
            shutil.copytree(src_et_dir, os.path.join(split_dir, ParameterKeys.EDGE_TYPES), dirs_exist_ok=True)
            for root, _, files in os.walk(os.path.join(split_dir, ParameterKeys.EDGE_TYPES)):
                for file in files:
                    if file.endswith(".json"):
                        path = os.path.join(root, file)
                        try:
                            data = load_json(path)
                            if isinstance(data, list) and len(data) > 0:
                                if ClassFields.IDX in data[0] and valid_comp_ids:
                                    filtered_data = [d for d in data if d[ClassFields.IDX] in valid_comp_ids]
                                    save_json(filtered_data, path)
                                elif RelFields.PID in data[0]:
                                    filtered_data = [d for d in data if d[RelFields.PID] in valid_pids]
                                    save_json(filtered_data, path)
                        except Exception:
                            pass

        src_mapping = os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.EDGE_COMPONENT_MAPPING}.json")
        if os.path.exists(src_mapping):
            mapping = load_json(src_mapping)
            filtered_mapping = [
                m for m in mapping
                if m[ParameterKeys.EDGE_TYPE][0] in target_schema_nodes
                and m[ParameterKeys.EDGE_TYPE][2] in target_schema_nodes
                and m[ParameterKeys.EDGE_TYPE][1] in valid_pids
            ]
            save_json(filtered_mapping, os.path.join(edges_dir, f"{ParameterKeys.EDGE_COMPONENT_MAPPING}.json"))

    def __call__(self):
        from collections import Counter, defaultdict

        test_ratio = max(0.0, 1.0 - self.train_ratio - self.val_ratio)
        ratios = {
            "train": self.train_ratio,
            "val": self.val_ratio,
            "test": test_ratio,
        }

        qid2cls = {n[ParameterKeys.QID]: n[ParameterKeys.CLS_IDX] for n in self.nodes}
        cls_inst_cnt = Counter(c for c in qid2cls.values() if c != -1)
        all_schema_classes = {
            info[ParameterKeys.CLS_IDX]
            for info in self.global_node_types.values()
            if info[ParameterKeys.CLS_IDX] != -1
        }
        active_classes = sorted(all_schema_classes & set(cls_inst_cnt.keys()))
        ghost_classes = sorted(all_schema_classes - set(active_classes))

        print(
            f"Building instance-edge-weighted SCHEMA graph "
            f"(active classes={len(active_classes)}, empty/ghost={len(ghost_classes)})..."
        )
        schema_graph = nx.Graph()
        for c in active_classes:
            schema_graph.add_node(c)

        # Weight schema edges by actual instance edge count so dense semantic sub-domains stay intact
        sc_edge_weights = Counter()
        for e in self.all_edges:
            hc = e[ParameterKeys.EDGE_TYPE][ParameterKeys.HEAD_CLS]
            tc = e[ParameterKeys.EDGE_TYPE][ParameterKeys.TAIL_CLS]
            if hc != -1 and tc != -1 and hc != tc and hc in schema_graph and tc in schema_graph:
                u, v = (hc, tc) if hc < tc else (tc, hc)
                sc_edge_weights[(u, v)] += 1
        for (u, v), w in sc_edge_weights.items():
            schema_graph.add_edge(u, v, weight=w)

        print("Partitioning SCHEMA graph via weighted Louvain (resolution=1.5)...")
        sc_comms = list(
            nx.community.louvain_communities(
                schema_graph, weight="weight", resolution=1.5, seed=self.seed
            )
        )
        sc_comms.sort(key=lambda cm: sum(cls_inst_cnt[c] for c in cm), reverse=True)
        print(f"Found {len(sc_comms)} schema communities.")

        tot_pos_inst = max(sum(cls_inst_cnt.values()), 1)
        tot_active_cls = max(len(active_classes), 1)
        ind_cls = {"train": set(), "val": set(), "test": set()}
        ind_inst = {"train": 0, "val": 0, "test": 0}

        for cm in sc_comms:
            cm_inst = sum(cls_inst_cnt[c] for c in cm)
            best_s = max(
                ratios.keys(),
                key=lambda s: 0.5
                * (ratios[s] * tot_active_cls - len(ind_cls[s]))
                / max(ratios[s] * tot_active_cls, 1.0)
                + 0.5
                * (ratios[s] * tot_pos_inst - ind_inst[s])
                / max(ratios[s] * tot_pos_inst, 1.0),
            )
            ind_cls[best_s].update(cm)
            ind_inst[best_s] += cm_inst

        # Distribute any empty/ghost classes proportionally without skewing active splits
        random.shuffle(ghost_classes)
        n_g = len(ghost_classes)
        g_tr = int(self.train_ratio * n_g)
        g_va = int(self.val_ratio * n_g)
        ind_cls["train"].update(ghost_classes[:g_tr])
        ind_cls["val"].update(ghost_classes[g_tr : g_tr + g_va])
        ind_cls["test"].update(ghost_classes[g_tr + g_va :])

        train_schema_nodes = ind_cls["train"]
        val_schema_nodes = ind_cls["val"]
        test_schema_nodes = ind_cls["test"]

        print(
            f"Schema Nodes assigned - Train: {len(train_schema_nodes)} ({ind_inst['train']} inst), "
            f"Val: {len(val_schema_nodes)} ({ind_inst['val']} inst), "
            f"Test: {len(test_schema_nodes)} ({ind_inst['test']} inst)"
        )

        # Boundary-aware stratification of -1 (Prune) nodes
        print("Stratifying -1 nodes (boundary-aware)...")
        minus_one_qids = [q for q, c in qid2cls.items() if c == -1]
        random.shuffle(minus_one_qids)
        total_m1 = len(minus_one_qids)
        m1_cap = {
            "train": int(self.train_ratio * total_m1),
            "val": int(self.val_ratio * total_m1),
            "test": total_m1 - int(self.train_ratio * total_m1) - int(self.val_ratio * total_m1),
        }

        cls2split = {c: s for s, cs in ind_cls.items() for c in cs}
        m1_split_votes = defaultdict(Counter)
        for e in self.all_edges:
            hq, tq = e[ParameterKeys.HEAD_QID], e[ParameterKeys.TAIL_QID]
            hc, tc = qid2cls.get(hq, -1), qid2cls.get(tq, -1)
            if hc == -1 and tc in cls2split:
                m1_split_votes[hq][cls2split[tc]] += 1
            elif tc == -1 and hc in cls2split:
                m1_split_votes[tq][cls2split[hc]] += 1

        ind_m1 = {"train": set(), "val": set(), "test": set()}
        unassigned_m1 = []
        for q in minus_one_qids:
            if q in m1_split_votes:
                pref = m1_split_votes[q].most_common(1)[0][0]
                if len(ind_m1[pref]) < m1_cap[pref]:
                    ind_m1[pref].add(q)
                    continue
            unassigned_m1.append(q)

        for q in unassigned_m1:
            for s in ("val", "test", "train"):
                if len(ind_m1[s]) < m1_cap[s]:
                    ind_m1[s].add(q)
                    break

        print("Exporting train split...")
        self._export_split("train", train_schema_nodes, ind_m1["train"])

        print("Exporting val split...")
        self._export_split("val", val_schema_nodes, ind_m1["val"])

        print("Exporting test split...")
        self._export_split("test", test_schema_nodes, ind_m1["test"])

        print("Done! Inductive splits generated from weighted schema graph.")
