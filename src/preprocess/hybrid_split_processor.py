import os
import random
import shutil
import networkx as nx
from tqdm import tqdm
from src.utils import load_json, save_json
from src.utils import ParameterKeys
from src.preprocess.ontomap.kg4fun_fields import ClassFields, RelFields
from torch_geometric.seed import seed_everything


class HybridSplitProcessor:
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
            ParameterKeys.OUT_DIR, f"data/processed/kg4fun/hybrid_splits"
        )
        os.makedirs(self.out_dir, exist_ok=True)
        self.pbar = general_parameters.get(ParameterKeys.PBAR, True)
        self.train_ratio = general_parameters.get(ParameterKeys.TRAIN_RATIO, 0.7)
        self.val_ratio = general_parameters.get(ParameterKeys.VAL_RATIO, 0.1)
        self.seed = general_parameters.get(ParameterKeys.SEED, 42)
        seed_everything(self.seed)


    def _init_data(self):
        dataset_parameters = self.parameters.get(ParameterKeys.DATA, dict())
        self.data_dir = dataset_parameters.get(ParameterKeys.DATA_DIR, "./")

        self.global_node_types = load_json(os.path.join(self.data_dir, f"{ParameterKeys.NODE_TYPES}.json"))
        self.global_edge_types = load_json(os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.EDGE_TYPES}.json"))
        
        print("Loading nodes...")
        self.nodes = load_json(os.path.join(self.data_dir, f"{ParameterKeys.NODES}.json"))
        
        print("Loading edges from partitions...")
        import glob
        edge_files = glob.glob(
            os.path.join(self.data_dir, ParameterKeys.EDGES, ParameterKeys.PARTITION, "part_*.json")
        )
        self.all_edges = []
        iter_files = tqdm(edge_files, desc="Loading edge partitions") if self.pbar else edge_files
        for ef in iter_files:
            self.all_edges.extend(load_json(ef))
            
        print(f"Total edges loaded: {len(self.all_edges)}")

    def _grow_island(self, G, target_size, unassigned, valid_subset=None):
        import collections
        island = set()
        candidates = set(unassigned) if valid_subset is None else unassigned.intersection(valid_subset)
        if not candidates:
            return island
            
        while len(island) < target_size and candidates:
            # Pop an arbitrary element efficiently from the set
            start_node = next(iter(candidates))
            queue = collections.deque([start_node])
            unassigned.remove(start_node)
            candidates.remove(start_node)
            island.add(start_node)
            
            while queue and len(island) < target_size:
                node = queue.popleft()
                neighbors = [n for n in G.neighbors(node) if n in candidates]
                random.shuffle(neighbors)
                
                for neighbor in neighbors:
                    if len(island) >= target_size:
                        break
                    unassigned.remove(neighbor)
                    candidates.remove(neighbor)
                    island.add(neighbor)
                    queue.append(neighbor)
        return island

    def filter_schema(self, target_node_types):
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

    def _export_split(self, split_name, target_schema_nodes, target_instance_qids):
        split_dir = os.path.join(self.out_dir, split_name)
        edges_dir = os.path.join(split_dir, ParameterKeys.EDGES)
        partition_dir = os.path.join(edges_dir, ParameterKeys.PARTITION)
        os.makedirs(partition_dir, exist_ok=True)
        
        # 1. Schema
        # If target_schema_nodes is None, it means we use the global schema (for val/test)
        if target_schema_nodes is None:
            schema = {
                ParameterKeys.EDGE_TYPES: self.global_edge_types,
                ParameterKeys.NODE_TYPES: self.global_node_types
            }
            target_schema_nodes = set(info[ParameterKeys.CLS_IDX] for info in self.global_node_types.values())
        else:
            schema = self.filter_schema(target_schema_nodes.union({-1}))
            
        target_schema_nodes.add(-1)
            
        valid_pids = {et[ParameterKeys.PID] for et in schema[ParameterKeys.EDGE_TYPES]}
        
        # 2. Filter input graph
        nodes_subset = [n for n in self.nodes if n[ParameterKeys.QID] in target_instance_qids]
        
        edges_subset = [
            e for e in self.all_edges 
            if e[ParameterKeys.HEAD_QID] in target_instance_qids and e[ParameterKeys.TAIL_QID] in target_instance_qids
               and e[ParameterKeys.EDGE_TYPE][ParameterKeys.HEAD_CLS] in target_schema_nodes
               and e[ParameterKeys.EDGE_TYPE][ParameterKeys.TAIL_CLS] in target_schema_nodes
        ]
        
        # Save schemas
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
            filtered_ni = {k: v for k, v in ni.items() if k in target_instance_qids}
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

        # Filter edge_types summarizations
        src_et_dir = os.path.join(self.data_dir, ParameterKeys.EDGE_TYPES)
        if os.path.isdir(src_et_dir):
            shutil.copytree(src_et_dir, os.path.join(split_dir, ParameterKeys.EDGE_TYPES), dirs_exist_ok=True)
            for root, _, files in os.walk(os.path.join(split_dir, ParameterKeys.EDGE_TYPES)):
                for file in files:
                    if file.endswith(".json"):
                        path = os.path.join(root, file)
                        try:
                            data = load_json(path)
                            if isinstance(data, list) and len(data) > 0 and RelFields.PID in data[0]:
                                filtered_data = [d for d in data if d[RelFields.PID] in valid_pids]
                                save_json(filtered_data, path)
                        except Exception:
                            pass
        
        # Connected components and mappings
        src_cc = os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.CONNECTED_COMPONENTS}.json")
        if os.path.exists(src_cc):
            cc = load_json(src_cc)
            filtered_cc = []
            for comp in cc:
                valid_ets = [et for et in comp.get(ParameterKeys.EDGE_TYPES, []) if et[1] in valid_pids]
                if valid_ets:
                    comp_copy = comp.copy()
                    comp_copy[ParameterKeys.EDGE_TYPES] = valid_ets
                    filtered_cc.append(comp_copy)
            save_json(filtered_cc, os.path.join(edges_dir, f"{ParameterKeys.CONNECTED_COMPONENTS}.json"))
            
        src_mapping = os.path.join(self.data_dir, ParameterKeys.EDGES, f"{ParameterKeys.EDGE_COMPONENT_MAPPING}.json")
        if os.path.exists(src_mapping):
            mapping = load_json(src_mapping)
            filtered_mapping = [m for m in mapping if m[ParameterKeys.EDGE_TYPE][1] in valid_pids]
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
        all_qids = list(qid2cls.keys())

        print("Building undirected INSTANCE graph (including connected -1 nodes)...")
        instance_graph = nx.Graph()
        iter_edges = tqdm(self.all_edges, desc="Adding edges to instance graph") if self.pbar else self.all_edges
        for e in iter_edges:
            hq, tq = e[ParameterKeys.HEAD_QID], e[ParameterKeys.TAIL_QID]
            if hq in qid2cls and tq in qid2cls:
                instance_graph.add_edge(hq, tq)

        conn_qids = set(instance_graph.nodes())
        iso_qids = [q for q in all_qids if q not in conn_qids]
        print(f"Total nodes: {len(all_qids)} | Connected (deg>0): {len(conn_qids)} | Isolated (deg=0): {len(iso_qids)}")

        print("Detecting dense communities via Louvain (resolution=2.0)...")
        comms = list(nx.community.louvain_communities(instance_graph, resolution=2.0, seed=self.seed))
        comms.sort(key=len, reverse=True)
        print(f"Found {len(comms)} communities on connected subgraph.")

        # 1. Pack whole communities greedily into Train / Val / Test to balance size & class ratios
        conn_cls_tot = Counter(qid2cls[q] for q in conn_qids)
        conn_target = {s: {c: ratios[s] * cnt for c, cnt in conn_cls_tot.items()} for s in ratios}
        conn_curr = {s: Counter() for s in ratios}
        split_qids = {s: set() for s in ratios}
        tot_target = {s: ratios[s] * len(conn_qids) for s in ratios}
        tot_curr = {s: 0 for s in ratios}

        for comm in comms:
            c_cnt = Counter(qid2cls[q] for q in comm)
            best_s = max(
                ratios.keys(),
                key=lambda s: (tot_target[s] - tot_curr[s]) / max(tot_target[s], 1.0)
                + 0.5
                * sum((conn_target[s][c] - conn_curr[s][c]) / max(conn_cls_tot[c], 1.0) for c in c_cnt)
                / max(len(c_cnt), 1),
            )
            split_qids[best_s].update(comm)
            conn_curr[best_s].update(c_cnt)
            tot_curr[best_s] += len(comm)

        # 2. Stratify isolated (deg=0) nodes per class to hit exact 70/10/20 class quotas
        print("Stratifying isolated (deg=0) nodes per class...")
        all_cls_tot = Counter(qid2cls.values())
        iso_by_cls = defaultdict(list)
        for q in iso_qids:
            iso_by_cls[qid2cls[q]].append(q)

        for c, qlist in iso_by_cls.items():
            random.shuffle(qlist)
            t_tot = all_cls_tot[c]
            tr_goal = round(self.train_ratio * t_tot)
            va_goal = round(self.val_ratio * t_tot)
            te_goal = t_tot - tr_goal - va_goal
            rem = {
                "train": max(0, tr_goal - conn_curr["train"][c]),
                "val": max(0, va_goal - conn_curr["val"][c]),
                "test": max(0, te_goal - conn_curr["test"][c]),
            }
            idx = 0
            for s in ("val", "test", "train"):
                take = min(rem[s], len(qlist) - idx)
                split_qids[s].update(qlist[idx : idx + take])
                idx += take
            if idx < len(qlist):
                split_qids["train"].update(qlist[idx:])

        # 3. Guarantee every positive class with >= 2 instances has at least 1 instance in Train
        train_cls_counts = Counter(qid2cls[q] for q in split_qids["train"])
        for c, tot in all_cls_tot.items():
            if c == -1 or tot < 2 or train_cls_counts[c] > 0:
                continue
            for donor in ("test", "val"):
                donor_c = [q for q in split_qids[donor] if qid2cls[q] == c]
                if donor_c:
                    # Prefer moving lowest-degree node to preserve donor connectivity
                    donor_c.sort(key=lambda q: instance_graph.degree(q) if q in instance_graph else 0)
                    move_q = donor_c[0]
                    split_qids[donor].remove(move_q)
                    split_qids["train"].add(move_q)
                    train_cls_counts[c] += 1
                    break

        train_instance_qids = split_qids["train"]
        val_instance_qids = split_qids["val"]
        test_instance_qids = split_qids["test"]

        print(
            f"Instance Nodes assigned - Train: {len(train_instance_qids)}, "
            f"Val: {len(val_instance_qids)}, Test: {len(test_instance_qids)}"
        )

        print("Exporting train split (global schema)...")
        self._export_split("train", None, train_instance_qids)

        print("Exporting val split (global schema)...")
        self._export_split("val", None, val_instance_qids)

        print("Exporting test split (global schema)...")
        self._export_split("test", None, test_instance_qids)

        print("Done! Hybrid splits generated.")
