"""Dataset downloading, preprocessing, and dynamic snapshot generation for SNAP graphs."""

from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

SNAP_URLS: Dict[str, str] = {
    "ego-Facebook": "https://snap.stanford.edu/data/facebook_combined.txt.gz",
    "Wiki-Vote": "https://snap.stanford.edu/data/wiki-Vote.txt.gz",
    "CollegeMsg": "https://snap.stanford.edu/data/CollegeMsg.txt.gz",
    "email-Eu-core-temporal": "https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz",
}


def download_snap_dataset(name: str, data_dir: Path = DATA_DIR) -> Path:
    """Download and cache a gzipped SNAP edge list file if not already present."""
    if name not in SNAP_URLS:
        raise ValueError(f"Unknown dataset '{name}'. Available: {list(SNAP_URLS.keys())}")
    data_dir.mkdir(parents=True, exist_ok=True)
    gz_path = data_dir / f"{name}.txt.gz"
    txt_path = data_dir / f"{name}.txt"

    if txt_path.exists() and txt_path.stat().st_size > 0:
        return txt_path

    if not gz_path.exists() or gz_path.stat().st_size == 0:
        url = SNAP_URLS[name]
        print(f"[data] Downloading {name} from {url} ...")
        urllib.request.urlretrieve(url, gz_path)

    print(f"[data] Extracting {gz_path.name} ...")
    with gzip.open(gz_path, "rb") as f_in, open(txt_path, "wb") as f_out:
        f_out.write(f_in.read())
    return txt_path


def assign_weighted_cascade_probs(G: nx.DiGraph, min_p: float = 0.01, max_p: float = 0.5) -> nx.DiGraph:
    """Assign standard Weighted Cascade (WC) probabilities p(u, v) = 1 / in_degree(v)."""
    in_deg = dict(G.in_degree())
    for u, v in G.edges():
        deg_v = max(1, in_deg.get(v, 1))
        p = float(np.clip(1.0 / deg_v, min_p, max_p))
        G[u][v]["weight"] = p
    return G


def relabel_contiguous(G: nx.DiGraph) -> nx.DiGraph:
    """Relabel graph nodes to contiguous integers 0..N-1 for fast tensor indexing."""
    mapping = {old_id: idx for idx, old_id in enumerate(sorted(G.nodes()))}
    return nx.relabel_nodes(G, mapping, copy=True)


def load_static_graph(
    name: str,
    directed: bool | None = None,
    max_nodes: int | None = None,
    seed: int = 42,
) -> nx.DiGraph:
    """Load a static SNAP dataset as a contiguous directed graph with WC probabilities."""
    txt_path = download_snap_dataset(name)
    is_directed = directed if directed is not None else (name != "ego-Facebook")
    G = nx.DiGraph()

    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or line.startswith("%"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            u, v = int(parts[0]), int(parts[1])
            if u == v:
                continue
            G.add_edge(u, v)
            if not is_directed:
                G.add_edge(v, u)

    if max_nodes is not None and G.number_of_nodes() > max_nodes:
        rng = np.random.default_rng(seed)
        # Keep highest-degree core + BFS expansion for realistic connected subgraph
        sorted_nodes = sorted(G.nodes(), key=lambda n: G.degree(n), reverse=True)
        start = sorted_nodes[0]
        visited = [start]
        seen = {start}
        queue_idx = 0
        while len(visited) < max_nodes and queue_idx < len(visited):
            curr = visited[queue_idx]
            queue_idx += 1
            nbrs = list(G.successors(curr)) + list(G.predecessors(curr))
            rng.shuffle(nbrs)
            for nb in nbrs:
                if nb not in seen:
                    seen.add(nb)
                    visited.append(nb)
                    if len(visited) >= max_nodes:
                        break
        G = G.subgraph(visited).copy()

    G = relabel_contiguous(G)
    return assign_weighted_cascade_probs(G)


def load_dynamic_snapshots(
    name: str,
    num_snapshots: int = 5,
    cumulative: bool = False,
    min_nodes_per_snap: int = 50,
) -> List[Tuple[str, nx.DiGraph]]:
    """
    Load a temporal SNAP dataset (CollegeMsg or email-Eu-core-temporal) and split
    into chronological time-based snapshots over the shared node universe.
    """
    txt_path = download_snap_dataset(name)
    edges_with_ts: List[Tuple[int, int, int]] = []
    all_nodes = set()

    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 3:
                continue
            u, v, ts = int(parts[0]), int(parts[1]), int(parts[2])
            if u == v:
                continue
            edges_with_ts.append((u, v, ts))
            all_nodes.add(u)
            all_nodes.add(v)

    edges_with_ts.sort(key=lambda x: x[2])
    node_map = {old_id: idx for idx, old_id in enumerate(sorted(all_nodes))}
    n_total = len(node_map)

    timestamps = np.array([e[2] for e in edges_with_ts], dtype=np.int64)
    # Equal-count edge windows ensure balanced snapshots even with bursty traffic
    bins = np.array_split(np.arange(len(edges_with_ts)), num_snapshots)

    snapshots: List[Tuple[str, nx.DiGraph]] = []
    accum_edges: List[Tuple[int, int]] = []

    for idx, idxs in enumerate(bins):
        if len(idxs) == 0:
            continue
        window_edges = [(node_map[edges_with_ts[i][0]], node_map[edges_with_ts[i][1]]) for i in idxs]
        if cumulative:
            accum_edges.extend(window_edges)
            cur_edges = accum_edges
        else:
            cur_edges = window_edges

        G = nx.DiGraph()
        G.add_nodes_from(range(n_total))
        G.add_edges_from(cur_edges)
        # Remove isolated nodes only if evaluating per-snapshot active subnetwork
        active_nodes = [n for n in G.nodes() if G.degree(n) > 0]
        if len(active_nodes) >= min_nodes_per_snap:
            # Keep original node IDs in node attribute 'orig_id' for cross-snapshot tracking
            G_sub = G.subgraph(active_nodes).copy()
            for n in G_sub.nodes():
                G_sub.nodes[n]["global_id"] = n
            G_sub = relabel_contiguous(G_sub)
            assign_weighted_cascade_probs(G_sub)
            t_start = int(timestamps[idxs[0]])
            t_end = int(timestamps[idxs[-1]])
            label = f"T{idx + 1} ({G_sub.number_of_nodes()}N/{G_sub.number_of_edges()}E)"
            G_sub.graph["t_start"] = t_start
            G_sub.graph["t_end"] = t_end
            snapshots.append((label, G_sub))

    return snapshots


def generate_synthetic_training_graphs(
    num_graphs: int = 36,
    min_nodes: int = 60,
    max_nodes: int = 200,
    seed: int = 42,
) -> List[nx.DiGraph]:
    """
    Generate diverse small directed graphs (Barabasi-Albert, Powerlaw Cluster, Erdos-Renyi)
    for inductive training of GLIE and GLIE-GT, following Panagopoulos et al. (2023).
    """
    rng = np.random.default_rng(seed)
    graphs: List[nx.DiGraph] = []

    for i in range(num_graphs):
        n = int(rng.integers(min_nodes, max_nodes + 1))
        family = i % 3
        if family == 0:
            m = int(rng.integers(2, 5))
            undir = nx.barabasi_albert_graph(n, m, seed=int(seed + i))
        elif family == 1:
            m = int(rng.integers(2, 5))
            p_tri = float(rng.uniform(0.15, 0.5))
            undir = nx.powerlaw_cluster_graph(n, m, p_tri, seed=int(seed + i))
        else:
            p_edge = float(rng.uniform(0.03, 0.08))
            undir = nx.erdos_renyi_graph(n, p_edge, seed=int(seed + i))

        G = nx.DiGraph()
        G.add_nodes_from(undir.nodes())
        for u, v in undir.edges():
            # Orient randomly or bidirectionally to create realistic cascade paths
            r = rng.random()
            if r < 0.45:
                G.add_edge(u, v)
            elif r < 0.90:
                G.add_edge(v, u)
            else:
                G.add_edge(u, v)
                G.add_edge(v, u)

        G = relabel_contiguous(G)
        assign_weighted_cascade_probs(G)
        graphs.append(G)

    return graphs
