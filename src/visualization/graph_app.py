import glob
import html
import json
import math
import os
import sys
from collections import Counter, deque
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
import streamlit.components.v1 as components

# Ensure repo root is on path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DATA_BASE = REPO_ROOT / "data" / "raw" / "kg4fun"
MODELS_GNN_BASE = REPO_ROOT / "models" / "gnn"

st.set_page_config(
    page_title="KG4FUN GNN Graph Diagnostic Explorer",
    page_icon="🕸️",
    layout="wide",
    initial_sidebar_state="expanded",
)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.dpi": 110,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
})


# ==============================================================================
# DATA LOADING (CACHED)
# ==============================================================================
def discover_available_splits():
    datasets = sorted([p.name for p in DATA_BASE.iterdir() if p.is_dir() and (p / "splits").exists()])
    return datasets


def discover_prediction_files(dataset: str, setting: str):
    """Find available GNN test inferece.json / inference.json files for dataset & setting."""
    results = {}
    if not MODELS_GNN_BASE.exists():
        return results
    for task in ("node", "edge", "complete"):
        pattern = str(MODELS_GNN_BASE / task / "*" / dataset / setting / "infere*ce.json")
        for p in sorted(glob.glob(pattern)):
            rel = Path(p).relative_to(MODELS_GNN_BASE)
            label = f"{task.upper()} | {rel.parts[1]}"
            results[label] = p
    # Also check optimize trials if present
    opt_pattern = str(MODELS_GNN_BASE / "optimize" / "node" / dataset / setting / "*" / "trial_*" / "infere*ce.json")
    for p in sorted(glob.glob(opt_pattern)):
        rel = Path(p).relative_to(MODELS_GNN_BASE / "optimize")
        label = f"OPT ({rel.parts[3]}) | {rel.parts[4]}"
        results[label] = p
    return results


@st.cache_data(show_spinner="Loading Input KG & Schema KG...")
def load_split_graphs(dataset: str, setting: str, split: str):
    g_root = DATA_BASE / dataset / "splits" / setting / split / "graph"
    in_root = g_root / "input_kg"
    sc_root = g_root / "schema"

    if not in_root.exists() or not sc_root.exists():
        return None

    # --- Input KG ---
    nodes_df = pd.read_csv(in_root / "entities" / "Node.csv")          # idx, qid
    edges_df = pd.read_csv(in_root / "entities" / "Edge.csv")          # idx, edge
    meta_df = pd.read_csv(in_root / "entities" / "MetaEdge.csv")       # idx, pid

    head_links = pd.read_csv(in_root / "links" / "Node__head__Edge.csv")       # h=node_idx, t=edge_idx
    tail_links = pd.read_csv(in_root / "links" / "Edge__tail__Node.csv")       # h=edge_idx, t=node_idx
    is_a_links = pd.read_csv(in_root / "links" / "Edge__is_a__MetaEdge.csv")   # h=edge_idx, t=meta_idx

    node_ann = pd.read_csv(in_root / "annotations" / "node_annotations.csv")   # input_kg_node_idx, schema_class_idx
    edge_ann = pd.read_csv(in_root / "annotations" / "edge_annotations.csv")   # input_kg_edge_idx, schema_relation_idx

    with open(in_root / "entity_properties.json", "r", encoding="utf-8") as f:
        in_props = json.load(f)

    # --- Schema KG ---
    cls_df = pd.read_csv(sc_root / "entities" / "Class.csv")           # idx, class
    rel_df = pd.read_csv(sc_root / "entities" / "Relation.csv")        # idx, relation

    sc_head_links = pd.read_csv(sc_root / "links" / "Class__head__Relation.csv")  # h=cls_idx, t=rel_idx
    sc_tail_links = pd.read_csv(sc_root / "links" / "Relation__tail__Class.csv")  # h=rel_idx, t=cls_idx

    with open(sc_root / "entity_properties.json", "r", encoding="utf-8") as f:
        sc_props = json.load(f)

    # --- Fast Lookup Dictionaries ---
    idx_to_qid = dict(zip(nodes_df.iloc[:, 0], nodes_df.iloc[:, 1]))
    qid_to_idx = dict(zip(nodes_df.iloc[:, 1], nodes_df.iloc[:, 0]))
    idx_to_edge_name = dict(zip(edges_df.iloc[:, 0], edges_df.iloc[:, 1]))
    idx_to_pid = dict(zip(meta_df.iloc[:, 0], meta_df.iloc[:, 1]))

    idx_to_cls_raw = dict(zip(cls_df.iloc[:, 0], cls_df.iloc[:, 1]))   # schema graph idx -> raw cls_idx (incl -1)
    cls_raw_to_idx = dict(zip(cls_df.iloc[:, 1], cls_df.iloc[:, 0]))
    idx_to_rel_raw = dict(zip(rel_df.iloc[:, 0], rel_df.iloc[:, 1]))   # schema graph idx -> raw rel_idx (incl -1)

    node_to_schema_cls_idx = dict(zip(node_ann.iloc[:, 0], node_ann.iloc[:, 1]))
    edge_to_schema_rel_idx = dict(zip(edge_ann.iloc[:, 0], edge_ann.iloc[:, 1]))

    # Edge endpoints
    edge_to_head = dict(zip(head_links["t"], head_links["h"]))
    edge_to_tail = dict(zip(tail_links["h"], tail_links["t"]))
    edge_to_meta = dict(zip(is_a_links["h"], is_a_links["t"]))

    # Schema relation endpoints
    rel_to_head = dict(zip(sc_head_links["t"], sc_head_links["h"]))
    rel_to_tail = dict(zip(sc_tail_links["h"], sc_tail_links["t"]))

    # Adjacency lists for fast ego-net extraction
    in_out_edges = {i: [] for i in range(len(nodes_df))}
    in_in_edges = {i: [] for i in range(len(nodes_df))}
    for e_idx, h_idx in edge_to_head.items():
        if h_idx in in_out_edges:
            in_out_edges[h_idx].append(e_idx)
    for e_idx, t_idx in edge_to_tail.items():
        if t_idx in in_in_edges:
            in_in_edges[t_idx].append(e_idx)

    sc_out_rels = {i: [] for i in range(len(cls_df))}
    sc_in_rels = {i: [] for i in range(len(cls_df))}
    for r_idx, h_idx in rel_to_head.items():
        if h_idx in sc_out_rels:
            sc_out_rels[h_idx].append(r_idx)
    for r_idx, t_idx in rel_to_tail.items():
        if t_idx in sc_in_rels:
            sc_in_rels[t_idx].append(r_idx)

    # Schema label / description helpers (indexed by schema graph idx)
    sc_cls_meta = {}
    for s_idx, raw_c in idx_to_cls_raw.items():
        key = f"class_{raw_c}"
        info = sc_props.get(key, {})
        lbl = info.get("label") or ("Prune Node (-1)" if raw_c == -1 else f"Class {raw_c}")
        desc = info.get("description") or ("Out-of-domain node to prune." if raw_c == -1 else "")
        sc_cls_meta[s_idx] = {"raw_id": raw_c, "label": lbl, "description": desc}

    sc_rel_meta = {}
    for r_idx, raw_r in idx_to_rel_raw.items():
        key = f"rel_{raw_r}"
        info = sc_props.get(key, {})
        lbl = info.get("label") or ("Prune Edge (-1)" if raw_r == -1 else f"Relation {raw_r}")
        desc = info.get("description") or ("Out-of-domain edge to prune." if raw_r == -1 else "")
        sc_rel_meta[r_idx] = {"raw_id": raw_r, "label": lbl, "description": desc}

    # Build lightweight undirected NetworkX graphs for structural stats
    G_in = nx.Graph()
    G_in.add_nodes_from(range(len(nodes_df)))
    for e_idx in range(len(edges_df)):
        h = edge_to_head.get(e_idx)
        t = edge_to_tail.get(e_idx)
        if h is not None and t is not None:
            G_in.add_edge(h, t)

    G_sc = nx.Graph()
    G_sc.add_nodes_from(range(len(cls_df)))
    for r_idx in range(len(rel_df)):
        h = rel_to_head.get(r_idx)
        t = rel_to_tail.get(r_idx)
        if h is not None and t is not None:
            G_sc.add_edge(h, t)

    # Precompute node summary dataframe for fast filtering & analytics
    in_deg_arr = np.array([len(in_in_edges[i]) for i in range(len(nodes_df))], dtype=np.int32)
    out_deg_arr = np.array([len(in_out_edges[i]) for i in range(len(nodes_df))], dtype=np.int32)
    tot_deg_arr = in_deg_arr + out_deg_arr

    gt_schema_idx = np.array([node_to_schema_cls_idx.get(i, -1) for i in range(len(nodes_df))], dtype=np.int32)
    gt_raw_cls = np.array([idx_to_cls_raw.get(int(s), -1) for s in gt_schema_idx], dtype=np.int32)
    is_prune = gt_raw_cls == -1

    # Check if node has a prune (-1) neighbor
    has_prune_nbr = np.zeros(len(nodes_df), dtype=bool)
    for e_idx in range(len(edges_df)):
        h = edge_to_head.get(e_idx)
        t = edge_to_tail.get(e_idx)
        if h is not None and t is not None:
            if is_prune[t]:
                has_prune_nbr[h] = True
            if is_prune[h]:
                has_prune_nbr[t] = True

    node_labels = [in_props.get(idx_to_qid[i], {}).get("label", idx_to_qid[i]) for i in range(len(nodes_df))]
    node_descs = [in_props.get(idx_to_qid[i], {}).get("description", "") for i in range(len(nodes_df))]
    gt_cls_labels = [sc_cls_meta.get(int(s), {}).get("label", str(s)) for s in gt_schema_idx]

    node_summary_df = pd.DataFrame({
        "idx": np.arange(len(nodes_df)),
        "qid": [idx_to_qid[i] for i in range(len(nodes_df))],
        "label": node_labels,
        "description": node_descs,
        "in_deg": in_deg_arr,
        "out_deg": out_deg_arr,
        "total_deg": tot_deg_arr,
        "gt_schema_idx": gt_schema_idx,
        "gt_raw_cls": gt_raw_cls,
        "gt_class_label": gt_cls_labels,
        "is_prune": is_prune,
        "has_prune_nbr": has_prune_nbr,
    })

    # Schema class summary
    cls_inst_counts = Counter(gt_schema_idx.tolist())
    cls_conn_counts = Counter(gt_schema_idx[tot_deg_arr > 0].tolist())
    sc_summary_rows = []
    for s_idx in range(len(cls_df)):
        meta = sc_cls_meta[s_idx]
        sc_summary_rows.append({
            "schema_idx": s_idx,
            "raw_cls_idx": meta["raw_id"],
            "label": meta["label"],
            "description": meta["description"],
            "in_rels": len(sc_in_rels[s_idx]),
            "out_rels": len(sc_out_rels[s_idx]),
            "total_rels": len(sc_in_rels[s_idx]) + len(sc_out_rels[s_idx]),
            "instances": cls_inst_counts.get(s_idx, 0),
            "connected_instances": cls_conn_counts.get(s_idx, 0),
        })
    schema_summary_df = pd.DataFrame(sc_summary_rows)

    # Edge homophily & prune edge stats
    same_cls_edges = 0
    prune_edges = 0
    for e_idx in range(len(edges_df)):
        h = edge_to_head.get(e_idx)
        t = edge_to_tail.get(e_idx)
        if h is not None and t is not None:
            if is_prune[h] or is_prune[t]:
                prune_edges += 1
            elif gt_raw_cls[h] == gt_raw_cls[t]:
                same_cls_edges += 1

    return {
        "n_nodes": len(nodes_df),
        "n_edges": len(edges_df),
        "n_meta": len(meta_df),
        "n_classes": len(cls_df),
        "n_relations": len(rel_df),
        "idx_to_qid": idx_to_qid,
        "qid_to_idx": qid_to_idx,
        "idx_to_edge_name": idx_to_edge_name,
        "idx_to_pid": idx_to_pid,
        "idx_to_cls_raw": idx_to_cls_raw,
        "cls_raw_to_idx": cls_raw_to_idx,
        "idx_to_rel_raw": idx_to_rel_raw,
        "node_to_schema_cls_idx": node_to_schema_cls_idx,
        "edge_to_schema_rel_idx": edge_to_schema_rel_idx,
        "edge_to_head": edge_to_head,
        "edge_to_tail": edge_to_tail,
        "edge_to_meta": edge_to_meta,
        "rel_to_head": rel_to_head,
        "rel_to_tail": rel_to_tail,
        "in_out_edges": in_out_edges,
        "in_in_edges": in_in_edges,
        "sc_out_rels": sc_out_rels,
        "sc_in_rels": sc_in_rels,
        "in_props": in_props,
        "sc_cls_meta": sc_cls_meta,
        "sc_rel_meta": sc_rel_meta,
        "G_in": G_in,
        "G_sc": G_sc,
        "node_summary": node_summary_df,
        "schema_summary": schema_summary_df,
        "same_cls_edges": same_cls_edges,
        "prune_edges": prune_edges,
    }


@st.cache_data(show_spinner="Loading predictions...")
def load_predictions(pred_path: str):
    with open(pred_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    node_preds = {}
    edge_preds = {}
    if isinstance(data, dict):
        for qid, pred_cls in data.get("node", []):
            node_preds[str(qid)] = int(pred_cls)
        for eid, pred_rel in data.get("edge", []):
            edge_preds[str(eid)] = int(pred_rel)
    elif isinstance(data, list) and data:
        first_k = str(data[0][0])
        if first_k.startswith("edge_"):
            for eid, pred_rel in data:
                edge_preds[str(eid)] = int(pred_rel)
        else:
            for qid, pred_cls in data:
                node_preds[str(qid)] = int(pred_cls)
    return node_preds, edge_preds


# ==============================================================================
# SUBGRAPH EXTRACTION FOR INTERACTIVE VISUALIZATION
# ==============================================================================
def build_input_egonet(data: dict, center_idx: int, hops: int, max_nodes: int, reified: bool,
                       include_meta: bool, show_reverse: bool, node_preds: dict = None):
    """Extract k-hop ego network around an input Node (entity hops)."""
    visited_nodes = {center_idx: 0}
    queue = deque([(center_idx, 0)])
    collected_edges = set()

    while queue and len(visited_nodes) < max_nodes:
        curr, dist = queue.popleft()
        if dist >= hops:
            continue
        incident = data["in_out_edges"][curr] + data["in_in_edges"][curr]
        for e_idx in incident:
            h = data["edge_to_head"].get(e_idx)
            t = data["edge_to_tail"].get(e_idx)
            if h is None or t is None:
                continue
            nbr = t if h == curr else h
            if nbr not in visited_nodes:
                if len(visited_nodes) >= max_nodes:
                    continue
                visited_nodes[nbr] = dist + 1
                queue.append((nbr, dist + 1))
            if h in visited_nodes and t in visited_nodes:
                collected_edges.add(e_idx)

    # Also add edges between already-visited nodes
    for u in list(visited_nodes.keys()):
        for e_idx in data["in_out_edges"][u]:
            t = data["edge_to_tail"].get(e_idx)
            if t in visited_nodes:
                collected_edges.add(e_idx)

    vis_nodes = []
    vis_edges = []
    node_preds = node_preds or {}

    # Add Entity Nodes
    for n_idx, hop in visited_nodes.items():
        qid = data["idx_to_qid"][n_idx]
        props = data["in_props"].get(qid, {})
        lbl = props.get("label", qid)
        desc = props.get("description", "")
        s_idx = data["node_to_schema_cls_idx"].get(n_idx, -1)
        raw_cls = data["idx_to_cls_raw"].get(s_idx, -1)
        cls_lbl = data["sc_cls_meta"].get(s_idx, {}).get("label", str(raw_cls))

        pred_raw = node_preds.get(qid, None)
        pred_status = "none"
        pred_lbl = None
        if pred_raw is not None:
            pred_s_idx = data["cls_raw_to_idx"].get(pred_raw)
            pred_lbl = data["sc_cls_meta"].get(pred_s_idx, {}).get("label", str(pred_raw))
            pred_status = "correct" if pred_raw == raw_cls else "wrong"

        if n_idx == center_idx:
            group = "center"
        elif raw_cls == -1:
            group = "prune"
        elif pred_status == "wrong":
            group = "wrong"
        elif pred_status == "correct":
            group = "correct"
        else:
            group = "node"

        vis_nodes.append({
            "id": f"N_{n_idx}",
            "label": lbl[:28] + ("…" if len(lbl) > 28 else ""),
            "full_label": lbl,
            "kind": "Node",
            "group": group,
            "hop": hop,
            "qid": qid,
            "gt_class": f"cls_{raw_cls}: {cls_lbl}",
            "pred_class": f"cls_{pred_raw}: {pred_lbl}" if pred_raw is not None else "N/A",
            "pred_status": pred_status,
            "in_deg": len(data["in_in_edges"][n_idx]),
            "out_deg": len(data["in_out_edges"][n_idx]),
            "description": desc,
        })

    added_meta = set()
    for e_idx in collected_edges:
        h = data["edge_to_head"][e_idx]
        t = data["edge_to_tail"][e_idx]
        m_idx = data["edge_to_meta"].get(e_idx)
        pid = data["idx_to_pid"].get(m_idx, "?") if m_idx is not None else "?"
        p_info = data["in_props"].get(pid, {})
        p_lbl = p_info.get("label", pid)
        p_desc = p_info.get("description", "")
        rel_s_idx = data["edge_to_schema_rel_idx"].get(e_idx, -1)
        rel_raw = data["idx_to_rel_raw"].get(rel_s_idx, -1)
        rel_lbl = data["sc_rel_meta"].get(rel_s_idx, {}).get("label", str(rel_raw))

        if reified:
            e_node_id = f"E_{e_idx}"
            vis_nodes.append({
                "id": e_node_id,
                "label": f"{pid}: {p_lbl[:18]}",
                "full_label": f"edge_{e_idx} ({pid}: {p_lbl})",
                "kind": "Edge",
                "group": "prune" if rel_raw == -1 else "edge_node",
                "hop": min(visited_nodes[h], visited_nodes[t]) + 0.5,
                "qid": f"edge_{e_idx}",
                "gt_class": f"rel_{rel_raw}: {rel_lbl}",
                "pred_class": "N/A",
                "pred_status": "none",
                "in_deg": 1,
                "out_deg": 2 if include_meta else 1,
                "description": p_desc,
            })
            vis_edges.append({"source": f"N_{h}", "target": e_node_id, "label": "head", "reverse": False})
            vis_edges.append({"source": e_node_id, "target": f"N_{t}", "label": "tail", "reverse": False})
            if show_reverse:
                vis_edges.append({"source": e_node_id, "target": f"N_{h}", "label": "rev_head", "reverse": True})
                vis_edges.append({"source": f"N_{t}", "target": e_node_id, "label": "rev_tail", "reverse": True})
            if include_meta and m_idx is not None:
                m_node_id = f"M_{m_idx}"
                if m_node_id not in added_meta:
                    added_meta.add(m_node_id)
                    vis_nodes.append({
                        "id": m_node_id,
                        "label": f"{pid}\n{p_lbl[:18]}",
                        "full_label": f"MetaEdge {pid}: {p_lbl}",
                        "kind": "MetaEdge",
                        "group": "meta",
                        "hop": 2,
                        "qid": pid,
                        "gt_class": "MetaEdge (Wikidata Property)",
                        "pred_class": "N/A",
                        "pred_status": "none",
                        "in_deg": 1,
                        "out_deg": 0,
                        "description": p_desc,
                    })
                vis_edges.append({"source": e_node_id, "target": m_node_id, "label": "is_a", "reverse": False})
                if show_reverse:
                    vis_edges.append({"source": m_node_id, "target": e_node_id, "label": "rev_is_a", "reverse": True})
        else:
            vis_edges.append({
                "source": f"N_{h}",
                "target": f"N_{t}",
                "label": f"{pid}: {p_lbl[:20]}",
                "reverse": False,
                "is_prune": rel_raw == -1,
            })

    return vis_nodes, vis_edges, visited_nodes, collected_edges


def build_schema_egonet(data: dict, center_s_idx: int, hops: int, max_classes: int,
                        max_rels_per_class: int, reified: bool, show_reverse: bool):
    """Extract k-hop ego network around a Schema Class."""
    visited_cls = {center_s_idx: 0}
    queue = deque([(center_s_idx, 0)])
    collected_rels = set()

    while queue and len(visited_cls) < max_classes:
        curr, dist = queue.popleft()
        if dist >= hops:
            continue
        incident = data["sc_out_rels"][curr] + data["sc_in_rels"][curr]
        for r_idx in incident[:max_rels_per_class]:
            h = data["rel_to_head"].get(r_idx)
            t = data["rel_to_tail"].get(r_idx)
            if h is None or t is None:
                continue
            nbr = t if h == curr else h
            if nbr not in visited_cls:
                if len(visited_cls) >= max_classes:
                    continue
                visited_cls[nbr] = dist + 1
                queue.append((nbr, dist + 1))
            if h in visited_cls and t in visited_cls:
                collected_rels.add(r_idx)

    vis_nodes = []
    vis_edges = []
    sc_sum = data["schema_summary"].set_index("schema_idx")

    for s_idx, hop in visited_cls.items():
        meta = data["sc_cls_meta"][s_idx]
        raw_c = meta["raw_id"]
        inst_cnt = int(sc_sum.loc[s_idx, "instances"]) if s_idx in sc_sum.index else 0
        conn_cnt = int(sc_sum.loc[s_idx, "connected_instances"]) if s_idx in sc_sum.index else 0
        group = "center" if s_idx == center_s_idx else ("prune" if raw_c == -1 else "schema_class")
        vis_nodes.append({
            "id": f"C_{s_idx}",
            "label": f"[{raw_c}] {meta['label'][:24]}",
            "full_label": f"cls_{raw_c}: {meta['label']}",
            "kind": "Class",
            "group": group,
            "hop": hop,
            "qid": f"class_{raw_c}",
            "gt_class": f"Instances: {inst_cnt} ({conn_cnt} connected)",
            "pred_class": f"Total Schema Rels: {len(data['sc_in_rels'][s_idx]) + len(data['sc_out_rels'][s_idx])}",
            "pred_status": "none",
            "in_deg": len(data["sc_in_rels"][s_idx]),
            "out_deg": len(data["sc_out_rels"][s_idx]),
            "description": meta["description"],
        })

    for r_idx in collected_rels:
        h = data["rel_to_head"][r_idx]
        t = data["rel_to_tail"][r_idx]
        rmeta = data["sc_rel_meta"][r_idx]
        raw_r = rmeta["raw_id"]
        if reified:
            r_node_id = f"R_{r_idx}"
            vis_nodes.append({
                "id": r_node_id,
                "label": rmeta["label"][:22],
                "full_label": f"rel_{raw_r}: {rmeta['label']}",
                "kind": "Relation",
                "group": "prune" if raw_r == -1 else "schema_rel",
                "hop": min(visited_cls[h], visited_cls[t]) + 0.5,
                "qid": f"rel_{raw_r}",
                "gt_class": f"Schema Relation #{raw_r}",
                "pred_class": "N/A",
                "pred_status": "none",
                "in_deg": 1,
                "out_deg": 1,
                "description": rmeta["description"],
            })
            vis_edges.append({"source": f"C_{h}", "target": r_node_id, "label": "head", "reverse": False})
            vis_edges.append({"source": r_node_id, "target": f"C_{t}", "label": "tail", "reverse": False})
            if show_reverse:
                vis_edges.append({"source": r_node_id, "target": f"C_{h}", "label": "rev_head", "reverse": True})
                vis_edges.append({"source": f"C_{t}", "target": r_node_id, "label": "rev_tail", "reverse": True})
        else:
            vis_edges.append({
                "source": f"C_{h}",
                "target": f"C_{t}",
                "label": rmeta["label"][:24],
                "reverse": False,
                "is_prune": raw_r == -1,
            })

    return vis_nodes, vis_edges, visited_cls, collected_rels


# ==============================================================================
# SELF-CONTAINED INTERACTIVE HTML5 CANVAS GRAPH RENDERER (ZERO EXTERNAL CDN)
# ==============================================================================
def render_interactive_graph(vis_nodes: list, vis_edges: list, height: int = 580, title: str = ""):
    """Renders a smooth 60fps interactive force-directed graph (zoom, pan, drag, hover, click inspect)."""
    nodes_json = json.dumps(vis_nodes)
    edges_json = json.dumps(vis_edges)
    safe_title = html.escape(title)

    component_html = f"""
<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ margin: 0; padding: 0; background: #0f172a; color: #e2e8f0; overflow: hidden; }}
  #wrap {{ position: relative; width: 100%; height: {height}px; background: radial-gradient(circle at 50% 45%, #1e293b 0%, #0f172a 100%); border-radius: 10px; border: 1px solid #334155; overflow: hidden; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  #header {{
    position: absolute; top: 10px; left: 12px; right: 12px;
    display: flex; justify-content: space-between; align-items: center; pointer-events: none;
  }}
  .badge-bar {{
    background: rgba(15, 23, 42, 0.85); backdrop-filter: blur(6px);
    padding: 6px 12px; border-radius: 8px; border: 1px solid #334155;
    font-size: 12px; display: flex; gap: 10px; align-items: center; pointer-events: auto;
  }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  .btn {{
    background: #1e293b; color: #e2e8f0; border: 1px solid #475569; border-radius: 6px;
    padding: 4px 10px; font-size: 11px; cursor: pointer;
  }}
  .btn:hover {{ background: #334155; }}
  #tooltip {{
    position: absolute; display: none; max-width: 340px; pointer-events: none;
    background: rgba(15, 23, 42, 0.96); color: #f8fafc;
    border: 1px solid #475569; border-radius: 8px; padding: 10px 12px;
    font-size: 12px; line-height: 1.45; box-shadow: 0 10px 25px rgba(0,0,0,0.45); z-index: 20;
  }}
  #inspector {{
    position: absolute; bottom: 10px; left: 12px; right: 12px;
    background: rgba(15, 23, 42, 0.90); backdrop-filter: blur(6px);
    border: 1px solid #334155; border-radius: 8px; padding: 8px 12px;
    font-size: 12px; max-height: 92px; overflow-y: auto;
  }}
  .muted {{ color: #94a3b8; }}
</style>
</head>
<body>
<div id="wrap">
  <canvas id="c"></canvas>
  <div id="header">
    <div class="badge-bar">
      <strong>{safe_title}</strong>
      <span class="muted">Nodes: {len(vis_nodes)} | Edges: {len(vis_edges)}</span>
      <span><span class="dot" style="background:#f59e0b"></span>Focus</span>
      <span><span class="dot" style="background:#3b82f6"></span>Node/Class</span>
      <span><span class="dot" style="background:#a855f7"></span>Edge/Rel</span>
      <span><span class="dot" style="background:#06b6d4"></span>MetaEdge</span>
      <span><span class="dot" style="background:#10b981"></span>Correct</span>
      <span><span class="dot" style="background:#ef4444"></span>Wrong/Prune</span>
    </div>
    <div class="badge-bar">
      <button class="btn" id="btnFit">Reset View</button>
      <button class="btn" id="btnLabels">Toggle Labels</button>
      <button class="btn" id="btnFreeze">Pause Physics</button>
    </div>
  </div>
  <div id="tooltip"></div>
  <div id="inspector"><span class="muted">Scroll to zoom · Drag canvas to pan · Drag nodes to reposition · Click any node to inspect its full metadata & description.</span></div>
</div>
<script>
const rawNodes = {nodes_json};
const rawEdges = {edges_json};

const COLORS = {{
  center: "#f59e0b",
  node: "#3b82f6",
  schema_class: "#3b82f6",
  edge_node: "#a855f7",
  schema_rel: "#a855f7",
  meta: "#06b6d4",
  correct: "#10b981",
  wrong: "#ef4444",
  prune: "#f43f5e",
}};

const RADII = {{
  center: 18,
  node: 13,
  schema_class: 14,
  edge_node: 9,
  schema_rel: 10,
  meta: 10,
  correct: 13,
  wrong: 14,
  prune: 11,
}};

const canvas = document.getElementById("c");
const ctx = canvas.getContext("2d");
const tooltip = document.getElementById("tooltip");
const inspector = document.getElementById("inspector");

let W = canvas.parentElement.clientWidth || 900;
let H = {height};
const dpr = window.devicePixelRatio || 1;
canvas.width = W * dpr;
canvas.height = H * dpr;
ctx.scale(dpr, dpr);

// Initialize node positions radially by hop
const nodes = rawNodes.map((n, i) => {{
  const angle = (i / Math.max(rawNodes.length, 1)) * Math.PI * 2;
  const r = n.group === "center" ? 0 : (70 + (n.hop || 1) * 95 + (i % 5) * 18);
  return {{
    ...n,
    x: W / 2 + Math.cos(angle) * r,
    y: H / 2 + Math.sin(angle) * r,
    vx: 0, vy: 0,
    radius: RADII[n.group] || 12,
    color: COLORS[n.group] || "#3b82f6",
    pinned: n.group === "center",
  }};
}});
const nodeMap = new Map(nodes.map(n => [n.id, n]));
const edges = rawEdges
  .filter(e => nodeMap.has(e.source) && nodeMap.has(e.target))
  .map(e => ({{ ...e, src: nodeMap.get(e.source), dst: nodeMap.get(e.target) }}));

let scale = 1.0, ox = 0, oy = 0;
let showLabels = true, frozen = false;
let draggingNode = null, panning = false, lastX = 0, lastY = 0;
let hoveredNode = null, selectedNode = null;
let alpha = 1.0;

function screenToWorld(sx, sy) {{
  return {{ x: (sx - ox) / scale, y: (sy - oy) / scale }};
}}

function stepPhysics() {{
  if (frozen || alpha < 0.015) return;
  const N = nodes.length;
  const repulse = N > 80 ? 2200 : 3800;
  // Repulsion
  for (let i = 0; i < N; i++) {{
    const a = nodes[i];
    for (let j = i + 1; j < N; j++) {{
      const b = nodes[j];
      let dx = b.x - a.x, dy = b.y - a.y;
      let d2 = dx * dx + dy * dy + 0.01;
      if (d2 > 260000) continue;
      let f = (repulse / d2) * alpha;
      let d = Math.sqrt(d2);
      let fx = (dx / d) * f, fy = (dy / d) * f;
      if (!a.pinned) {{ a.vx -= fx; a.vy -= fy; }}
      if (!b.pinned) {{ b.vx += fx; b.vy += fy; }}
    }}
  }}
  // Springs along edges
  const restLen = N > 60 ? 95 : 120;
  for (const e of edges) {{
    if (e.reverse) continue;
    const a = e.src, b = e.dst;
    let dx = b.x - a.x, dy = b.y - a.y;
    let d = Math.sqrt(dx * dx + dy * dy) + 0.01;
    let f = (d - restLen) * 0.035 * alpha;
    let fx = (dx / d) * f, fy = (dy / d) * f;
    if (!a.pinned) {{ a.vx += fx; a.vy += fy; }}
    if (!b.pinned) {{ b.vx -= fx; b.vy -= fy; }}
  }}
  // Gentle center gravity
  for (const n of nodes) {{
    if (n.pinned) {{ n.vx = 0; n.vy = 0; continue; }}
    n.vx += (W / 2 - n.x) * 0.002 * alpha;
    n.vy += (H / 2 - n.y) * 0.002 * alpha;
    n.vx *= 0.82; n.vy *= 0.82;
    n.x += Math.max(-18, Math.min(18, n.vx));
    n.y += Math.max(-18, Math.min(18, n.vy));
  }}
  alpha *= 0.992;
}}

function drawArrow(x1, y1, x2, y2, r2, color, dashed, label) {{
  const dx = x2 - x1, dy = y2 - y1;
  const dist = Math.sqrt(dx * dx + dy * dy) || 1;
  const ux = dx / dist, uy = dy / dist;
  const curve = dashed ? 16 : 0;
  const nx = -uy * curve, ny = ux * curve;
  const mx = (x1 + x2) / 2 + nx, my = (y1 + y2) / 2 + ny;
  const ex = x2 - ux * (r2 + 4), ey = y2 - uy * (r2 + 4);

  ctx.save();
  ctx.beginPath();
  if (dashed) ctx.setLineDash([4, 4]);
  ctx.strokeStyle = color;
  ctx.lineWidth = dashed ? 1.0 : 1.5;
  ctx.moveTo(x1, y1);
  if (curve) ctx.quadraticCurveTo(mx, my, ex, ey);
  else ctx.lineTo(ex, ey);
  ctx.stroke();

  // Arrowhead
  const ang = Math.atan2(ey - my, ex - mx);
  const hl = 6.5;
  ctx.setLineDash([]);
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(ex, ey);
  ctx.lineTo(ex - hl * Math.cos(ang - 0.4), ey - hl * Math.sin(ang - 0.4));
  ctx.lineTo(ex - hl * Math.cos(ang + 0.4), ey - hl * Math.sin(ang + 0.4));
  ctx.closePath();
  ctx.fill();

  if (showLabels && label && !dashed && scale > 0.72) {{
    ctx.font = "9px sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "center";
    ctx.fillText(label, mx, my - 3);
  }}
  ctx.restore();
}}

function render() {{
  stepPhysics();
  ctx.clearRect(0, 0, W, H);
  ctx.save();
  ctx.translate(ox, oy);
  ctx.scale(scale, scale);

  for (const e of edges) {{
    const col = e.reverse ? "rgba(148,163,184,0.35)" : (e.is_prune ? "rgba(244,63,94,0.6)" : "rgba(148,163,184,0.65)");
    drawArrow(e.src.x, e.src.y, e.dst.x, e.dst.y, e.dst.radius, col, !!e.reverse, e.label);
  }}

  for (const n of nodes) {{
    const isSel = selectedNode === n || hoveredNode === n;
    ctx.save();
    if (isSel) {{
      ctx.shadowColor = n.color;
      ctx.shadowBlur = 16;
    }}
    ctx.beginPath();
    if (n.kind === "Edge" || n.kind === "Relation") {{
      // Diamond for reified edge/relation nodes
      const r = n.radius;
      ctx.moveTo(n.x, n.y - r);
      ctx.lineTo(n.x + r, n.y);
      ctx.lineTo(n.x, n.y + r);
      ctx.lineTo(n.x - r, n.y);
      ctx.closePath();
    }} else if (n.kind === "MetaEdge") {{
      const r = n.radius;
      ctx.rect(n.x - r, n.y - r, r * 2, r * 2);
    }} else {{
      ctx.arc(n.x, n.y, n.radius, 0, Math.PI * 2);
    }}
    ctx.fillStyle = n.color;
    ctx.fill();
    ctx.lineWidth = isSel ? 2.8 : 1.5;
    ctx.strokeStyle = isSel ? "#ffffff" : "#0f172a";
    ctx.stroke();
    ctx.restore();

    if (showLabels && (scale > 0.55 || n.group === "center" || isSel)) {{
      ctx.font = n.group === "center" ? "bold 11px sans-serif" : "10px sans-serif";
      ctx.fillStyle = "#f1f5f9";
      ctx.textAlign = "center";
      ctx.fillText(n.label.replace("\\n", " "), n.x, n.y + n.radius + 12);
    }}
  }}
  ctx.restore();
  requestAnimationFrame(render);
}}

function findNode(mx, my) {{
  const p = screenToWorld(mx, my);
  for (let i = nodes.length - 1; i >= 0; i--) {{
    const n = nodes[i];
    const dx = p.x - n.x, dy = p.y - n.y;
    if (dx * dx + dy * dy <= (n.radius + 5) * (n.radius + 5)) return n;
  }}
  return null;
}}

function showInspector(n) {{
  if (!n) return;
  inspector.innerHTML =
    `<strong>[${{n.kind}}] ${{n.full_label}}</strong> <span class="muted">(${{n.qid}})</span> · ` +
    `<span>GT: <b>${{n.gt_class}}</b></span>` +
    (n.pred_class !== "N/A" ? ` · <span>Pred: <b>${{n.pred_class}}</b> (${{n.pred_status}})</span>` : "") +
    ` · <span class="muted">in-deg=${{n.in_deg}}, out-deg=${{n.out_deg}}</span>` +
    (n.description ? `<br/><span class="muted">${{n.description}}</span>` : "");
}}

canvas.addEventListener("mousedown", e => {{
  const r = canvas.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const hit = findNode(mx, my);
  if (hit) {{
    draggingNode = hit;
    selectedNode = hit;
    hit.pinned = true;
    alpha = Math.max(alpha, 0.35);
    showInspector(hit);
  }} else {{
    panning = true;
  }}
  lastX = mx; lastY = my;
}});

canvas.addEventListener("mousemove", e => {{
  const r = canvas.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  if (draggingNode) {{
    const p = screenToWorld(mx, my);
    draggingNode.x = p.x; draggingNode.y = p.y;
    return;
  }}
  if (panning) {{
    ox += mx - lastX; oy += my - lastY;
    lastX = mx; lastY = my;
    return;
  }}
  const hit = findNode(mx, my);
  hoveredNode = hit;
  if (hit) {{
    tooltip.style.display = "block";
    tooltip.style.left = Math.min(mx + 14, W - 350) + "px";
    tooltip.style.top = Math.min(my + 14, H - 150) + "px";
    tooltip.innerHTML =
      `<div><b>[${{hit.kind}}] ${{hit.full_label}}</b></div>` +
      `<div class="muted">${{hit.qid}} | in=${{hit.in_deg}}, out=${{hit.out_deg}}</div>` +
      `<div>GT: <b>${{hit.gt_class}}</b></div>` +
      (hit.pred_class !== "N/A" ? `<div>Pred: <b>${{hit.pred_class}}</b></div>` : "") +
      (hit.description ? `<div class="muted" style="margin-top:4px">${{hit.description.slice(0, 200)}}</div>` : "");
  }} else {{
    tooltip.style.display = "none";
  }}
}});

window.addEventListener("mouseup", () => {{
  if (draggingNode && draggingNode.group !== "center") draggingNode.pinned = false;
  draggingNode = null; panning = false;
}});

canvas.addEventListener("wheel", e => {{
  e.preventDefault();
  const r = canvas.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  const factor = e.deltaY < 0 ? 1.12 : 0.89;
  ox = mx - (mx - ox) * factor;
  oy = my - (my - oy) * factor;
  scale = Math.max(0.2, Math.min(4.0, scale * factor));
}}, {{ passive: false }});

document.getElementById("btnFit").onclick = () => {{ scale = 1.0; ox = 0; oy = 0; alpha = 0.6; }};
document.getElementById("btnLabels").onclick = () => {{ showLabels = !showLabels; }};
document.getElementById("btnFreeze").onclick = (ev) => {{
  frozen = !frozen;
  ev.target.textContent = frozen ? "Resume Physics" : "Pause Physics";
}};

// Pre-warm layout slightly & show center node in inspector
for (let i = 0; i < 60; i++) stepPhysics();
if (nodes.length > 0) showInspector(nodes[0]);
render();
</script>
</body>
</html>
"""
    components.html(component_html, height=height + 8, scrolling=False)


# ==============================================================================
# SIDEBAR CONTROLS
# ==============================================================================
st.sidebar.title("🕸️ KG4FUN Graph Explorer")

datasets = discover_available_splits()
dataset = st.sidebar.selectbox("Dataset", datasets, index=0)
setting = st.sidebar.selectbox("Setting", ["hybrid", "inductive"], index=0)
split = st.sidebar.selectbox("Split", ["test", "val", "train"], index=0)

data = load_split_graphs(dataset, setting, split)
if data is None:
    st.error(f"Graph directory not found for `{dataset}/{setting}/{split}`.")
    st.stop()

st.sidebar.markdown("---")
st.sidebar.subheader("Graph Visualization Mode")
reified_mode = st.sidebar.radio(
    "Representation",
    ["Reified GNN Graph (Node ↔ Edge ↔ Node)", "Compact Entity Graph (Node → Node)"],
    index=0,
    help="Reified mode shows the exact heterogeneous graph PyG message-passing runs on.",
)
is_reified = reified_mode.startswith("Reified")
show_reverse = st.sidebar.checkbox("Show ToUndirected() reverse edges", value=False)
include_meta = st.sidebar.checkbox("Include MetaEdge nodes (Input KG)", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Optional GNN Prediction Overlay")
node_preds, edge_preds = {}, {}
if split == "test":
    avail_preds = discover_prediction_files(dataset, setting)
    pred_choice = st.sidebar.selectbox("Overlay test predictions", ["None"] + list(avail_preds.keys()))
    if pred_choice != "None":
        node_preds, edge_preds = load_predictions(avail_preds[pred_choice])
        st.sidebar.success(f"Loaded {len(node_preds):,} node preds, {len(edge_preds):,} edge preds")
else:
    st.sidebar.caption("Switch split to `test` to overlay GNN predictions.")

# Attach predictions to node_summary if available
ns = data["node_summary"].copy()
if node_preds:
    ns["pred_raw_cls"] = ns["qid"].map(node_preds)
    ns["has_pred"] = ns["pred_raw_cls"].notna()
    ns["is_correct"] = ns["has_pred"] & (ns["pred_raw_cls"] == ns["gt_raw_cls"])
else:
    ns["pred_raw_cls"] = np.nan
    ns["has_pred"] = False
    ns["is_correct"] = False


# ==============================================================================
# MAIN PAGE HEADER & TABS
# ==============================================================================
st.title(f"KG4FUN GNN Graph Diagnostic Explorer — `{dataset}` / `{setting}` / `{split}`")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 1. GNN Health & Diagnostics",
    "🔍 2. Input KG Explorer",
    "🏛️ 3. Schema KG Explorer",
    "⚖️ 4. Alignment & Error Comparator",
    "🔀 5. Cross-Split Shift Audit",
])


# ==============================================================================
# TAB 1: GNN HEALTH & DIAGNOSTICS
# ==============================================================================
with tab1:
    n_nodes = data["n_nodes"]
    n_edges = data["n_edges"]
    iso_cnt = int((ns["total_deg"] == 0).sum())
    conn_cnt = n_nodes - iso_cnt
    head_only = int(((ns["out_deg"] > 0) & (ns["in_deg"] == 0)).sum())
    prune_cnt = int(ns["is_prune"].sum())
    prune_nbr_real = int(((~ns["is_prune"]) & (ns["total_deg"] > 0) & ns["has_prune_nbr"]).sum())
    real_conn = int(((~ns["is_prune"]) & (ns["total_deg"] > 0)).sum())

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Input Nodes", f"{n_nodes:,}", f"{prune_cnt/max(n_nodes,1):.1%} Prune (-1)")
    c2.metric("Isolated Nodes (deg=0)", f"{iso_cnt:,}", f"{iso_cnt/max(n_nodes,1):.1%}", delta_color="inverse")
    c3.metric("Connected Nodes", f"{conn_cnt:,}", f"{conn_cnt/max(n_nodes,1):.1%}")
    c4.metric("Input Edges", f"{n_edges:,}", f"{data['prune_edges']/max(n_edges,1):.1%} Prune")
    c5.metric("Schema Classes", f"{data['n_classes']:,}")
    c6.metric("Schema Relations", f"{data['n_relations']:,}")

    # Automated GNN Risk Diagnostics
    st.subheader("Automated GNN Bottleneck Diagnostics")
    alerts = []
    iso_pct = iso_cnt / max(n_nodes, 1)
    if iso_pct > 0.5:
        alerts.append((
            "error",
            f"**Severe Sparsity ({iso_pct:.1%} isolated nodes):** {iso_cnt:,}/{n_nodes:,} nodes have degree 0 and receive zero neighborhood context. "
            "Models MUST preserve raw text features via `residual=True` / `jk='cat'` or `GraphSAGE` root weights."
        ))
    if conn_cnt > 0 and (head_only / conn_cnt) > 0.25:
        alerts.append((
            "warning",
            f"**High Directional Asymmetry ({head_only:,} / {conn_cnt:,} = {head_only/conn_cnt:.1%} of connected nodes are head-only):** "
            "Without `ToUndirected()`, these nodes receive 0 incoming messages and `Edge` nodes never see their tail `Node` or `MetaEdge`."
        ))
    if real_conn > 0 and (prune_nbr_real / real_conn) > 0.15:
        alerts.append((
            "warning",
            f"**Prune-Neighbor Contamination ({prune_nbr_real:,} / {real_conn:,} = {prune_nbr_real/real_conn:.1%} of connected real nodes border a Prune `-1` node):** "
            "Aggregating noisy out-of-domain neighbors can pull real nodes toward the `-1` class unless attention/gating downweights them."
        ))
    real_edges = max(n_edges - data["prune_edges"], 1)
    homophily = data["same_cls_edges"] / real_edges
    alerts.append((
        "info",
        f"**Edge Class Homophily:** {homophily:.1%} of positive edges connect two nodes of the *same* class, while {1-homophily:.1%} are **heterophilic** "
        "(connect different classes). High heterophily favors `jk='cat'`, `GraphSAGE`, and `GATv2` (`share_weights=False`) over smoothing layers."
    ))

    sc_max_deg = int(data["schema_summary"]["total_rels"].max())
    sc_med_deg = float(data["schema_summary"]["total_rels"].median())
    if sc_max_deg > 100:
        alerts.append((
            "warning",
            f"**Schema Hub Oversmoothing Risk:** Max schema class degree is **{sc_max_deg:,} relations** (median {sc_med_deg:.0f}). "
            "More than 2–3 GNN layers will cause rapid oversmoothing across the schema graph."
        ))

    for level, msg in alerts:
        getattr(st, level)(msg)

    # Prediction Breakdown: Isolated vs Connected
    if node_preds:
        st.subheader("GNN Prediction Accuracy: Isolated vs. Connected Nodes")
        eval_df = ns[ns["has_pred"]].copy()
        eval_df["connectivity"] = np.where(eval_df["total_deg"] == 0, "Isolated (deg=0)", "Connected (deg>0)")
        eval_df["domain"] = np.where(eval_df["is_prune"], "Prune (-1)", "Positive Class")
        grp = eval_df.groupby(["connectivity", "domain"])["is_correct"].agg(["count", "mean"]).reset_index()
        grp.columns = ["Connectivity", "Domain", "Nodes", "Accuracy"]
        grp["Accuracy"] = grp["Accuracy"].map(lambda v: f"{v:.2%}")
        st.dataframe(grp, width="stretch", hide_index=True)

    # Diagnostic Plots
    col_a, col_b = st.columns(2)
    with col_a:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        pos_degs = ns.loc[ns["total_deg"] > 0, "total_deg"]
        if len(pos_degs) > 0:
            ax.hist(pos_degs, bins=min(40, max(5, int(pos_degs.nunique()))), color="#2563EB", edgecolor="white", log=True)
            ax.set_title(f"Input KG Connected Node Degree Distribution (n={len(pos_degs):,})")
            ax.set_xlabel("Total Degree (in + out)")
            ax.set_ylabel("Node Count (log scale)")
        else:
            ax.text(0.5, 0.5, "No edges in this split", ha="center", va="center")
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        sc_degs = data["schema_summary"]["total_rels"]
        ax.hist(sc_degs, bins=30, color="#7C3AED", edgecolor="white", log=True)
        ax.set_title(f"Schema KG Class Degree Distribution (n={len(sc_degs):,})")
        ax.set_xlabel("Incident Schema Relations")
        ax.set_ylabel("Class Count (log scale)")
        st.pyplot(fig)
        plt.close(fig)

    # Connected Component Sizes + Top Classes Coverage
    col_c, col_d = st.columns(2)
    with col_c:
        in_comps = sorted([len(c) for c in nx.connected_components(data["G_in"]) if len(c) > 1], reverse=True)
        sc_comps = sorted([len(c) for c in nx.connected_components(data["G_sc"])], reverse=True)
        st.markdown("**Connected Components Summary**")
        st.write(f"- **Input KG:** `{len(in_comps):,}` non-trivial components (size ≥ 2) | Largest: `{in_comps[0] if in_comps else 0:,}` | Top-10 sizes: `{in_comps[:10]}`")
        st.write(f"- **Schema KG:** `{len(sc_comps):,}` components | Largest: `{sc_comps[0] if sc_comps else 0:,}` | Top-10 sizes: `{sc_comps[:10]}`")

    with col_d:
        top_sc = data["schema_summary"].sort_values("instances", ascending=False).head(12).copy()
        top_sc["connected_%"] = (top_sc["connected_instances"] / top_sc["instances"].clip(lower=1) * 100).round(1)
        st.markdown("**Top-12 Most Frequent Classes (Instances vs. Connectivity)**")
        st.dataframe(
            top_sc[["raw_cls_idx", "label", "instances", "connected_instances", "connected_%", "total_rels"]],
            width="stretch",
            hide_index=True,
            height=240,
        )


# ==============================================================================
# TAB 2: INTERACTIVE INPUT KG EXPLORER
# ==============================================================================
with tab2:
    st.subheader("Interactive Input KG Ego-Network Explorer")
    f1, f2, f3, f4 = st.columns([2, 2, 1, 1])

    filter_options = [
        "Connected Nodes (deg > 0)",
        "High-Degree Hubs (top 50)",
        "Connected to Prune (-1) Neighbor",
        "Head-Only Nodes (in=0, out>0)",
        "Isolated Nodes (deg = 0)",
        "Prune (-1) Nodes",
    ]
    if node_preds:
        filter_options = [
            "Misclassified Connected Nodes",
            "Misclassified Isolated Nodes",
            "Correctly Classified Connected Nodes",
        ] + filter_options

    with f1:
        preset = st.selectbox("Node Filter Preset", filter_options, key="in_preset")
    with f2:
        search_q = st.text_input("Search QID or Label (optional)", "", key="in_search")
    with f3:
        in_hops = st.slider("k-hop radius", 1, 3, 1, key="in_hops")
    with f4:
        in_max_nodes = st.slider("Max entity nodes", 10, 80, 35, key="in_max")

    cand = ns.copy()
    if preset == "Connected Nodes (deg > 0)":
        cand = cand[cand["total_deg"] > 0].sort_values("total_deg", ascending=False)
    elif preset == "High-Degree Hubs (top 50)":
        cand = cand[cand["total_deg"] > 0].sort_values("total_deg", ascending=False).head(50)
    elif preset == "Connected to Prune (-1) Neighbor":
        cand = cand[(~cand["is_prune"]) & (cand["has_prune_nbr"])].sort_values("total_deg", ascending=False)
    elif preset == "Head-Only Nodes (in=0, out>0)":
        cand = cand[(cand["in_deg"] == 0) & (cand["out_deg"] > 0)].sort_values("out_deg", ascending=False)
    elif preset == "Isolated Nodes (deg = 0)":
        cand = cand[cand["total_deg"] == 0]
    elif preset == "Prune (-1) Nodes":
        cand = cand[cand["is_prune"]].sort_values("total_deg", ascending=False)
    elif preset == "Misclassified Connected Nodes":
        cand = cand[cand["has_pred"] & (~cand["is_correct"]) & (cand["total_deg"] > 0)].sort_values("total_deg", ascending=False)
    elif preset == "Misclassified Isolated Nodes":
        cand = cand[cand["has_pred"] & (~cand["is_correct"]) & (cand["total_deg"] == 0)]
    elif preset == "Correctly Classified Connected Nodes":
        cand = cand[cand["has_pred"] & (cand["is_correct"]) & (cand["total_deg"] > 0)].sort_values("total_deg", ascending=False)

    if search_q.strip():
        q_low = search_q.strip().lower()
        cand = cand[
            cand["qid"].str.lower().str.contains(q_low, na=False)
            | cand["label"].str.lower().str.contains(q_low, na=False)
        ]

    if cand.empty:
        st.warning("No nodes match the current filter/search.")
    else:
        cand_head = cand.head(300)
        opts = [
            f"{row.qid} — {row.label[:45]} (deg={row.total_deg}, GT=cls_{row.gt_raw_cls})"
            for row in cand_head.itertuples()
        ]
        sel_idx_pos = st.selectbox(f"Select Focus Node ({len(cand):,} matches, showing top {len(cand_head)})", range(len(opts)), format_func=lambda i: opts[i])
        center_node_idx = int(cand_head.iloc[sel_idx_pos]["idx"])

        vis_n, vis_e, v_nodes, c_edges = build_input_egonet(
            data, center_node_idx, hops=in_hops, max_nodes=in_max_nodes,
            reified=is_reified, include_meta=include_meta, show_reverse=show_reverse,
            node_preds=node_preds,
        )
        render_interactive_graph(vis_n, vis_e, height=580, title=f"Input KG {in_hops}-hop Ego-Net")

        # Neighborhood inspection table
        with st.expander(f"Inspect Extracted Subgraph Nodes ({len(v_nodes)}) & Edges ({len(c_edges)})", expanded=False):
            sub_ns = ns[ns["idx"].isin(v_nodes.keys())].copy()
            sub_ns["hop"] = sub_ns["idx"].map(v_nodes)
            cols_show = ["hop", "qid", "label", "in_deg", "out_deg", "gt_raw_cls", "gt_class_label", "is_prune"]
            if node_preds:
                cols_show += ["pred_raw_cls", "is_correct"]
            st.dataframe(sub_ns.sort_values(["hop", "total_deg"], ascending=[True, False])[cols_show], width="stretch", hide_index=True)


# ==============================================================================
# TAB 3: INTERACTIVE SCHEMA KG EXPLORER
# ==============================================================================
with tab3:
    st.subheader("Interactive Schema KG Explorer")
    sc_sum = data["schema_summary"].copy()
    s1, s2, s3, s4 = st.columns([2, 1, 1, 1])
    with s1:
        sc_search = st.text_input("Search Schema Class (ID or Label)", "", key="sc_search")
    with s2:
        sc_hops = st.slider("k-hop radius", 1, 2, 1, key="sc_hops")
    with s3:
        sc_max_cls = st.slider("Max Classes", 5, 50, 20, key="sc_max_cls")
    with s4:
        sc_max_rels = st.slider("Max Rels / Class", 5, 60, 20, key="sc_max_rels")

    sc_cand = sc_sum.sort_values("total_rels", ascending=False)
    if sc_search.strip():
        sq = sc_search.strip().lower()
        sc_cand = sc_cand[
            sc_cand["label"].str.lower().str.contains(sq, na=False)
            | sc_cand["raw_cls_idx"].astype(str).str.contains(sq, na=False)
        ]

    if sc_cand.empty:
        st.warning("No schema classes match your search.")
    else:
        sc_opts = [
            f"cls_{r.raw_cls_idx} — {r.label[:45]} (rels={r.total_rels}, inst={r.instances})"
            for r in sc_cand.itertuples()
        ]
        sc_sel_pos = st.selectbox("Select Focus Schema Class", range(len(sc_opts)), format_func=lambda i: sc_opts[i])
        center_sc_idx = int(sc_cand.iloc[sc_sel_pos]["schema_idx"])

        sv_n, sv_e, sv_cls, sv_rels = build_schema_egonet(
            data, center_sc_idx, hops=sc_hops, max_classes=sc_max_cls,
            max_rels_per_class=sc_max_rels, reified=is_reified, show_reverse=show_reverse,
        )
        render_interactive_graph(sv_n, sv_e, height=580, title=f"Schema KG {sc_hops}-hop Ego-Net")

        with st.expander(f"Inspect Schema Relations Shown ({len(sv_rels)})", expanded=False):
            rel_rows = []
            for r_idx in sv_rels:
                h = data["rel_to_head"][r_idx]
                t = data["rel_to_tail"][r_idx]
                rm = data["sc_rel_meta"][r_idx]
                rel_rows.append({
                    "rel_id": rm["raw_id"],
                    "head_class": f"cls_{data['sc_cls_meta'][h]['raw_id']}: {data['sc_cls_meta'][h]['label']}",
                    "relation": rm["label"],
                    "tail_class": f"cls_{data['sc_cls_meta'][t]['raw_id']}: {data['sc_cls_meta'][t]['label']}",
                    "description": rm["description"][:160],
                })
            st.dataframe(pd.DataFrame(rel_rows), width="stretch", hide_index=True)


# ==============================================================================
# TAB 4: SIDE-BY-SIDE ALIGNMENT & ERROR COMPARATOR
# ==============================================================================
with tab4:
    st.subheader("Side-by-Side Alignment Debugger: Input Node Receptive Field vs. Schema Class")
    st.caption(
        "Compare the exact neighborhood the GNN sees around an Input Node (left) with its Ground-Truth Schema Class "
        "(right) — and its Predicted Schema Class when an error overlay is loaded."
    )

    comp_pool = ns[ns["total_deg"] > 0].copy()
    if node_preds:
        only_errors = st.checkbox("Show only misclassified connected nodes", value=True)
        if only_errors:
            comp_pool = comp_pool[comp_pool["has_pred"] & (~comp_pool["is_correct"])]
    comp_pool = comp_pool.sort_values("total_deg", ascending=False).head(300)

    if comp_pool.empty:
        st.info("No matching connected nodes available in this split/filter.")
    else:
        comp_opts = [
            f"{r.qid} — {r.label[:38]} | deg={r.total_deg} | GT=cls_{r.gt_raw_cls} ({r.gt_class_label[:24]})"
            + (f" | PRED=cls_{int(r.pred_raw_cls)}" if pd.notna(r.pred_raw_cls) else "")
            for r in comp_pool.itertuples()
        ]
        sel_c = st.selectbox("Select Input Node to Debug", range(len(comp_opts)), format_func=lambda i: comp_opts[i], key="cmp_sel")
        row = comp_pool.iloc[sel_c]
        n_idx = int(row["idx"])
        gt_s_idx = int(row["gt_schema_idx"])

        # Metadata comparison banner
        m1, m2, m3 = st.columns(3)
        with m1:
            st.markdown(f"**Input Node:** `{row['qid']}` — **{row['label']}**")
            st.caption(row["description"] or "No description")
            st.write(f"Degree: `in={row['in_deg']}`, `out={row['out_deg']}` | Prune neighbor: `{row['has_prune_nbr']}`")
        with m2:
            gt_meta = data["sc_cls_meta"].get(gt_s_idx, {})
            st.markdown(f"**Ground-Truth Class:** `cls_{row['gt_raw_cls']}` — **{gt_meta.get('label', '')}**")
            st.caption(gt_meta.get("description", "")[:260])
        with m3:
            if pd.notna(row["pred_raw_cls"]):
                p_raw = int(row["pred_raw_cls"])
                p_s_idx = data["cls_raw_to_idx"].get(p_raw)
                p_meta = data["sc_cls_meta"].get(p_s_idx, {})
                badge = "✅ CORRECT" if row["is_correct"] else "❌ WRONG"
                st.markdown(f"**Predicted Class ({badge}):** `cls_{p_raw}` — **{p_meta.get('label', '')}**")
                st.caption(p_meta.get("description", "")[:260])
            else:
                st.info("Select a test prediction overlay in the sidebar to compare with GNN predictions.")

        left_col, right_col = st.columns(2)
        with left_col:
            vn_in, ve_in, _, _ = build_input_egonet(
                data, n_idx, hops=1, max_nodes=25, reified=is_reified,
                include_meta=include_meta, show_reverse=show_reverse, node_preds=node_preds,
            )
            render_interactive_graph(vn_in, ve_in, height=480, title=f"Input KG: {row['qid']} (1-hop)")

        with right_col:
            target_view = "Ground-Truth Schema Class"
            if pd.notna(row["pred_raw_cls"]) and not row["is_correct"]:
                target_view = st.radio(
                    "Right-hand Schema View",
                    ["Ground-Truth Schema Class", "Predicted Schema Class"],
                    horizontal=True,
                )
            show_sc_idx = gt_s_idx
            if target_view == "Predicted Schema Class" and pd.notna(row["pred_raw_cls"]):
                show_sc_idx = data["cls_raw_to_idx"].get(int(row["pred_raw_cls"]), gt_s_idx)

            vn_sc, ve_sc, _, _ = build_schema_egonet(
                data, show_sc_idx, hops=1, max_classes=18, max_rels_per_class=18,
                reified=is_reified, show_reverse=show_reverse,
            )
            render_interactive_graph(vn_sc, ve_sc, height=480, title=f"Schema KG: {target_view}")


# ==============================================================================
# TAB 5: CROSS-SPLIT STRUCTURAL SHIFT AUDIT
# ==============================================================================
with tab5:
    st.subheader(f"Train vs. Val vs. Test Structural Shift (`{dataset}` / `{setting}`)")
    st.caption("Highlights distribution shifts in connectivity, prune ratios, and schema density between train, val, and test splits.")

    shift_rows = []
    for sp in ("train", "val", "test"):
        d_sp = load_split_graphs(dataset, setting, sp)
        if d_sp is None:
            continue
        ns_sp = d_sp["node_summary"]
        n_n = d_sp["n_nodes"]
        n_e = d_sp["n_edges"]
        conn = int((ns_sp["total_deg"] > 0).sum())
        in_gt0 = int((ns_sp["in_deg"] > 0).sum())
        prune_n = int(ns_sp["is_prune"].sum())
        shift_rows.append({
            "Split": sp.upper(),
            "Nodes": n_n,
            "Edges": n_e,
            "Edges / Node": round(n_e / max(n_n, 1), 3),
            "Connected Nodes %": round(conn / max(n_n, 1) * 100, 1),
            "In-Degree > 0 %": round(in_gt0 / max(n_n, 1) * 100, 1),
            "Isolated (deg=0) %": round((n_n - conn) / max(n_n, 1) * 100, 1),
            "Prune Nodes %": round(prune_n / max(n_n, 1) * 100, 1),
            "Prune Edges %": round(d_sp["prune_edges"] / max(n_e, 1) * 100, 1),
            "Schema Classes": d_sp["n_classes"],
            "Schema Relations": d_sp["n_relations"],
        })

    shift_df = pd.DataFrame(shift_rows)
    st.dataframe(shift_df, width="stretch", hide_index=True)

    if len(shift_df) == 3:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4))
        x = np.arange(len(shift_df))
        axes[0].bar(x - 0.18, shift_df["Connected Nodes %"], width=0.35, label="Any Edge (Undirected)", color="#2563EB")
        axes[0].bar(x + 0.18, shift_df["In-Degree > 0 %"], width=0.35, label="In-Edge Only (Directed)", color="#94A3B8")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(shift_df["Split"])
        axes[0].set_ylabel("% of Nodes")
        axes[0].set_title("Node Connectivity Shift Across Splits")
        axes[0].legend()

        axes[1].bar(x - 0.18, shift_df["Prune Nodes %"], width=0.35, label="Prune Nodes (-1)", color="#F43F5E")
        axes[1].bar(x + 0.18, shift_df["Prune Edges %"], width=0.35, label="Prune Edges (-1)", color="#FB923C")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(shift_df["Split"])
        axes[1].set_ylabel("% of Split")
        axes[1].set_title("Prune (-1) Class Distribution Across Splits")
        axes[1].legend()

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
