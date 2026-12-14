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
    "CA-HepTh": "https://snap.stanford.edu/data/ca-HepTh.txt.gz",
    "CA-GrQc": "https://snap.stanford.edu/data/ca-GrQc.txt.gz",
    "CollegeMsg": "https://snap.stanford.edu/data/CollegeMsg.txt.gz",
    "email-Eu-core-temporal": "https://snap.stanford.edu/data/email-Eu-core-temporal.txt.gz",
    "sx-mathoverflow": "https://snap.stanford.edu/data/sx-mathoverflow.txt.gz",
    "Email-Enron": "https://snap.stanford.edu/data/email-Enron.txt.gz",
    "soc-Epinions1": "https://snap.stanford.edu/data/soc-Epinions1.txt.gz",
    "email-Eu-core-department-labels": "https://snap.stanford.edu/data/email-Eu-core-department-labels.txt.gz",
    "p2p-Gnutella08": "https://snap.stanford.edu/data/p2p-Gnutella08.txt.gz",
    "p2p-Gnutella09": "https://snap.stanford.edu/data/p2p-Gnutella09.txt.gz",
    "soc-sign-bitcoinotc": "https://snap.stanford.edu/data/soc-sign-bitcoinotc.csv.gz",
    "soc-sign-bitcoinalpha": "https://snap.stanford.edu/data/soc-sign-bitcoinalpha.csv.gz",
    "wiki-talk-temporal": "https://snap.stanford.edu/data/wiki-talk-temporal.txt.gz",
}

UNDIRECTED_STATIC_DATASETS = {"ego-Facebook", "CA-HepTh", "CA-GrQc", "Email-Enron"}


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


def assign_weighted_cascade_probs(
    G: nx.DiGraph, min_p: float = 0.01, max_p: float = 0.5, unclipped: bool = False
) -> nx.DiGraph:
    """Assign reciprocal target in-degree probabilities (clipped to [min_p, max_p] or standard unclipped 1/d_in)."""
    in_deg = dict(G.in_degree())
    for u, v in G.edges():
        deg_v = max(1, in_deg.get(v, 1))
        raw_p = 1.0 / deg_v
        p = float(raw_p if unclipped else np.clip(raw_p, min_p, max_p))
        G[u][v]["weight"] = p
    return G


def assign_constant_cascade_probs(G: nx.DiGraph, p: float = 0.10) -> nx.DiGraph:
    """Assign uniform Constant-Probability Independent Cascade edge weights p(u, v) = p."""
    for u, v in G.edges():
        G[u][v]["weight"] = float(p)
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
    is_directed = directed if directed is not None else (name not in UNDIRECTED_STATIC_DATASETS)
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


def _compute_window_bins(timestamps: np.ndarray, num_snapshots: int, window_mode: str) -> List[np.ndarray]:
    n_events = len(timestamps)
    if n_events == 0:
        return []
    if window_mode == "equal_events":
        if num_snapshots <= 1:
            return [np.arange(n_events)]
        # Never split identical timestamps across adjacent windows: snap cuts to ts change boundaries.
        targets = [int(round(n_events * i / num_snapshots)) for i in range(1, num_snapshots)]
        cuts = [0]
        for tgt in targets:
            prev_c = cuts[-1]
            if tgt <= prev_c:
                tgt = min(n_events, prev_c + 1)
            if tgt >= n_events:
                continue
            # Find closest boundary where timestamps[idx - 1] != timestamps[idx]
            lo, hi = tgt, tgt
            while lo > prev_c and timestamps[lo] == timestamps[lo - 1]:
                lo -= 1
            while hi < n_events and timestamps[hi] == timestamps[hi - 1]:
                hi += 1
            if hi < n_events and (lo <= prev_c or (hi - tgt) < (tgt - lo)):
                chosen = hi
            elif lo > prev_c:
                chosen = lo
            else:
                chosen = hi if hi < n_events else n_events
            if chosen > prev_c and chosen < n_events:
                cuts.append(chosen)
        cuts.append(n_events)
        return [np.arange(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1) if cuts[i + 1] > cuts[i]]
    if window_mode == "equal_duration":
        t_min, t_max = float(timestamps[0]), float(timestamps[-1])
        if t_max <= t_min:
            return [np.arange(n_events)]
        edges = np.linspace(t_min, t_max, num_snapshots + 1)
        bins: List[np.ndarray] = []
        for idx in range(num_snapshots):
            lo = edges[idx]
            hi = edges[idx + 1]
            if idx < num_snapshots - 1:
                mask = (timestamps >= lo) & (timestamps < hi)
            else:
                mask = (timestamps >= lo) & (timestamps <= hi)
            arr = np.nonzero(mask)[0]
            bins.append(arr)
        return bins
    raise ValueError(f"Unknown window_mode '{window_mode}'. Use 'equal_events' or 'equal_duration'.")


def load_dynamic_snapshots(
    name: str,
    num_snapshots: int = 5,
    cumulative: bool = False,
    min_nodes_per_snap: int = 10,
    frequency_weighted: bool = False,
    window_mode: str = "equal_events",
) -> List[Tuple[str, nx.DiGraph]]:
    """
    Load a temporal SNAP dataset and split into chronological windows over the
    shared global node universe (`equal_events` or `equal_duration`), recording
    active users, new arrivals, and returning users in G.graph metadata.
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
    bins = _compute_window_bins(timestamps, num_snapshots, window_mode)

    snapshots: List[Tuple[str, nx.DiGraph]] = []
    accum_edges: List[Tuple[int, int]] = []
    seen_ever: set[int] = set()

    for idx, idxs in enumerate(bins):
        if len(idxs) == 0:
            continue
        window_edges = [(node_map[edges_with_ts[i][0]], node_map[edges_with_ts[i][1]]) for i in idxs]
        if cumulative:
            accum_edges.extend(window_edges)
            cur_edges = list(accum_edges)
        else:
            cur_edges = window_edges

        G = nx.DiGraph()
        G.add_nodes_from(range(n_total))
        G.add_edges_from(cur_edges)
        edge_counts: Dict[Tuple[int, int], int] = {}
        if frequency_weighted:
            for e in cur_edges:
                edge_counts[e] = edge_counts.get(e, 0) + 1
        active_nodes = [n for n in G.nodes() if G.degree(n) > 0]
        if len(active_nodes) >= min_nodes_per_snap:
            active_set = set(active_nodes)
            new_arrivals = len(active_set - seen_ever)
            returning_users = len(active_set & seen_ever)
            seen_ever.update(active_set)

            G_sub = G.subgraph(active_nodes).copy()
            for n in G_sub.nodes():
                G_sub.nodes[n]["global_id"] = n
            mapping = {old_id: idx for idx, old_id in enumerate(sorted(G_sub.nodes()))}
            G_sub = nx.relabel_nodes(G_sub, mapping, copy=True)
            assign_weighted_cascade_probs(G_sub)
            if frequency_weighted:
                inv_map = {new_id: old_id for old_id, new_id in mapping.items()}
                for u_new, v_new in G_sub.edges():
                    c_uv = edge_counts.get((inv_map[u_new], inv_map[v_new]), 1)
                    if c_uv > 1:
                        p_base = float(G_sub[u_new][v_new]["weight"])
                        G_sub[u_new][v_new]["weight"] = float(np.clip(1.0 - (1.0 - p_base) ** c_uv, 0.01, 0.5))
            t_start = int(timestamps[idxs[0]])
            t_end = int(timestamps[idxs[-1]])
            label = f"T{idx + 1} ({G_sub.number_of_nodes()}N/{G_sub.number_of_edges()}E)"
            G_sub.graph["t_start"] = t_start
            G_sub.graph["t_end"] = t_end
            G_sub.graph["window_mode"] = window_mode
            G_sub.graph["window_index"] = idx
            G_sub.graph["active_users"] = len(active_set)
            G_sub.graph["new_arrivals"] = new_arrivals
            G_sub.graph["returning_users"] = returning_users
            G_sub.graph["num_events"] = int(len(idxs))
            snapshots.append((label, G_sub))

    return snapshots


def load_temporal_edge_stream(
    name: str,
    num_snapshots: int = 5,
    window_mode: str = "equal_events",
) -> Tuple[int, List[Tuple[int, int, int]], List[Tuple[int, int]]]:
    """Return (num_global_nodes, sorted_events[(u, v, ts)], snapshot_time_bounds[(t_start, t_end)])."""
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
    events = [(node_map[u], node_map[v], ts) for u, v, ts in edges_with_ts]
    timestamps = np.array([e[2] for e in events], dtype=np.int64)
    bins = _compute_window_bins(timestamps, num_snapshots, window_mode)
    bounds = [(int(events[idxs[0]][2]), int(events[idxs[-1]][2])) for idxs in bins if len(idxs) > 0]
    return len(node_map), events, bounds


def load_bitcoin_otc_stream(num_snapshots: int = 5, dataset_name: str = "soc-sign-bitcoinotc") -> Tuple[int, List[Tuple[int, int, int, float]], List[Tuple[int, int]]]:
    """
    Signed-trust diffusion loader (`soc-sign-bitcoinotc` / `soc-sign-bitcoinalpha`):
      - Negative ratings (r <= 0) signify distrust/blocked propagation and are excluded.
      - Positive ratings (r in [1, 10]) map chronologically to edges with trust factor r / 10.0.
      - Returns (num_global_nodes, sorted_positive_events[(u, v, ts_int, rating_frac)], window_bounds).
    """
    txt_path = download_snap_dataset(dataset_name)
    raw_events: List[Tuple[int, int, int, float]] = []
    all_nodes = set()
    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 4:
                continue
            u, v = int(parts[0]), int(parts[1])
            rating = float(parts[2])
            ts = int(float(parts[3]))
            if u == v or rating <= 0.0:
                continue
            all_nodes.add(u)
            all_nodes.add(v)
            raw_events.append((u, v, ts, min(1.0, rating / 10.0)))

    raw_events.sort(key=lambda x: x[2])
    node_map = {old_id: idx for idx, old_id in enumerate(sorted(all_nodes))}
    events = [(node_map[u], node_map[v], ts, rf) for u, v, ts, rf in raw_events]
    timestamps = np.array([e[2] for e in events], dtype=np.int64)
    bins = _compute_window_bins(timestamps, num_snapshots, "equal_events")
    bounds = [(int(events[idxs[0]][2]), int(events[idxs[-1]][2])) for idxs in bins if len(idxs) > 0]
    return len(node_map), events, bounds


def load_wiki_talk_tail_stream(num_snapshots: int = 5, max_events: int = 250_000) -> Tuple[int, List[Tuple[int, int, int]], List[Tuple[int, int]]]:
    """
    Scan the complete `wiki-talk-temporal` event stream, globally select the
    `max_events` chronologically latest interactions (immune to out-of-order file
    lines), and partition without splitting equal timestamps across windows.
    """
    txt_path = download_snap_dataset("wiki-talk-temporal")
    chunks_u: List[np.ndarray] = []
    chunks_v: List[np.ndarray] = []
    chunks_ts: List[np.ndarray] = []
    buf_u: List[int] = []
    buf_v: List[int] = []
    buf_ts: List[int] = []
    chunk = 500_000

    with open(txt_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s[0] == "#":
                continue
            parts = s.split()
            if len(parts) < 3:
                continue
            u, v, ts = int(parts[0]), int(parts[1]), int(parts[2])
            if u == v:
                continue
            buf_u.append(u)
            buf_v.append(v)
            buf_ts.append(ts)
            if len(buf_u) >= chunk:
                chunks_u.append(np.asarray(buf_u, dtype=np.int32))
                chunks_v.append(np.asarray(buf_v, dtype=np.int32))
                chunks_ts.append(np.asarray(buf_ts, dtype=np.int64))
                buf_u.clear()
                buf_v.clear()
                buf_ts.clear()
    if buf_u:
        chunks_u.append(np.asarray(buf_u, dtype=np.int32))
        chunks_v.append(np.asarray(buf_v, dtype=np.int32))
        chunks_ts.append(np.asarray(buf_ts, dtype=np.int64))

    arr_u = np.concatenate(chunks_u)
    arr_v = np.concatenate(chunks_v)
    arr_ts = np.concatenate(chunks_ts)
    if len(arr_ts) > max_events:
        top_k = np.argpartition(arr_ts, len(arr_ts) - max_events)[-max_events:]
        arr_u, arr_v, arr_ts = arr_u[top_k], arr_v[top_k], arr_ts[top_k]
    order = np.lexsort((arr_v, arr_u, arr_ts))
    arr_u, arr_v, arr_ts = arr_u[order], arr_v[order], arr_ts[order]

    uniq = np.unique(np.concatenate([arr_u, arr_v]))
    node_map = {int(old_id): idx for idx, old_id in enumerate(uniq.tolist())}
    events = [(node_map[int(u)], node_map[int(v)], int(ts)) for u, v, ts in zip(arr_u.tolist(), arr_v.tolist(), arr_ts.tolist())]
    timestamps = arr_ts
    bins = _compute_window_bins(timestamps, num_snapshots, "equal_events")
    bounds = [(int(events[int(idxs[0])][2]), int(events[int(idxs[-1])][2])) for idxs in bins if len(idxs) > 0]
    return len(node_map), events, bounds


def load_email_eu_department_labels() -> Dict[int, int]:
    """
    Map contiguous `email-Eu-core-temporal` global_id -> ground-truth SNAP department ID.
    """
    stream_txt = download_snap_dataset("email-Eu-core-temporal")
    dept_txt = download_snap_dataset("email-Eu-core-department-labels")
    all_nodes = set()
    with open(stream_txt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3 and not line.startswith("#"):
                u, v = int(parts[0]), int(parts[1])
                if u != v:
                    all_nodes.add(u)
                    all_nodes.add(v)
    node_map = {old_id: idx for idx, old_id in enumerate(sorted(all_nodes))}
    gid_to_dept: Dict[int, int] = {}
    with open(dept_txt, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2 and not line.startswith("#"):
                raw_u, dept = int(parts[0]), int(parts[1])
                if raw_u in node_map:
                    gid_to_dept[node_map[raw_u]] = dept
    return gid_to_dept


def generate_synthetic_training_graphs(
    num_graphs: int = 36,
    min_nodes: int = 60,
    max_nodes: int = 200,
    seed: int = 42,
    extended_families: bool = False,
) -> List[nx.DiGraph]:
    """
    Generate diverse small directed graphs (BA, Powerlaw Cluster, Directed-Hub,
    Community-Bridge SBM, and when extended_families=True: Sparse/Dense/Bridge-Overlap
    hub topologies) for inductive training of GLIE, GLIE-GT, and GLIE-GT-RR.
    """
    rng = np.random.default_rng(seed)
    graphs: List[nx.DiGraph] = []

    num_fam = 7 if extended_families else 4
    for i in range(num_graphs):
        n = int(rng.integers(min_nodes, max_nodes + 1))
        family = i % num_fam
        if family == 0:
            m = int(rng.integers(2, 5))
            undir = nx.barabasi_albert_graph(n, m, seed=int(seed + i))
        elif family == 1:
            m = int(rng.integers(2, 5))
            p_tri = float(rng.uniform(0.20, 0.55))
            undir = nx.powerlaw_cluster_graph(n, m, p_tri, seed=int(seed + i))
        elif family == 2:
            # Asymmetric directed hubs (mirrors Wiki-Vote / messaging out-hubs)
            G = nx.DiGraph()
            G.add_nodes_from(range(n))
            num_hubs = max(3, n // 15)
            hubs = rng.choice(n, size=num_hubs, replace=False)
            for h in hubs:
                deg = int(rng.integers(max(6, n // 10), max(10, n // 3)))
                targets = rng.choice(n, size=min(deg, n - 1), replace=False)
                for t in targets:
                    if t != h:
                        G.add_edge(int(h), int(t))
            for u in range(n):
                if u in hubs:
                    continue
                deg = int(rng.integers(1, 5))
                targets = rng.choice(n, size=min(deg, n - 1), replace=False)
                for t in targets:
                    if t != u:
                        G.add_edge(int(u), int(t))
            G = relabel_contiguous(G)
            assign_weighted_cascade_probs(G)
            graphs.append(G)
            continue
        elif family == 3:
            # Multi-community graph with sparse inter-community bridges
            c_sizes = [n // 3, n // 3, n - 2 * (n // 3)]
            p_in = float(rng.uniform(0.08, 0.16))
            p_out = float(rng.uniform(0.005, 0.02))
            probs = [[p_in if r == c else p_out for c in range(3)] for r in range(3)]
            undir = nx.stochastic_block_model(c_sizes, probs, seed=int(seed + i))
        elif family == 4:
            # Sparse random connectivity (mirrors Wiki-Talk / P2P tails)
            p_sp = float(min(0.12, max(0.025, 3.2 / max(2, n))))
            undir = nx.erdos_renyi_graph(n, p_sp, seed=int(seed + i))
        elif family == 5:
            # Dense community structure (overlapping high-degree stars)
            c_sizes = [n // 2, n - (n // 2)]
            probs = [[0.22, 0.02], [0.02, 0.22]]
            undir = nx.stochastic_block_model(c_sizes, probs, seed=int(seed + i))
        else:
            # Hard overlapping-hub + explicit single-bridge cluster graph
            c_half = n // 2
            g1 = nx.barabasi_albert_graph(c_half, 3, seed=int(seed + i))
            g2 = nx.barabasi_albert_graph(n - c_half, 3, seed=int(seed + i + 1000))
            undir = nx.disjoint_union(g1, g2)
            undir.add_edge(0, c_half)
            undir.add_edge(min(1, c_half - 1), min(c_half + 1, n - 1))

        G = nx.DiGraph()
        G.add_nodes_from(undir.nodes())
        for u, v in undir.edges():
            r = rng.random()
            if r < 0.40:
                G.add_edge(u, v)
            elif r < 0.80:
                G.add_edge(v, u)
            else:
                G.add_edge(u, v)
                G.add_edge(v, u)

        G = relabel_contiguous(G)
        assign_weighted_cascade_probs(G)
        graphs.append(G)

    return graphs


def generate_overlap_trap_graphs(
    num_graphs: int = 16,
    min_nodes: int = 200,
    max_nodes: int = 420,
    seed: int = 909,
    num_communities: int = 4,
) -> List[nx.DiGraph]:
    """
    Generate multi-community overlap-trap graphs (scaling seamlessly from 200 to 5,000+ nodes)
    where one dense hub cluster traps greedy structural heuristics into overlapping audiences,
    while moderate-degree cross-community bridge vertices unlock separate clusters.
    """
    rng = np.random.default_rng(seed)
    graphs: List[nx.DiGraph] = []
    C = max(3, int(num_communities))
    for i in range(num_graphs):
        n = int(rng.integers(min_nodes, max_nodes + 1))
        c_big = max(30, int(0.42 * n))
        rem = max(C - 1, n - c_big)
        c_each = max(12, rem // (C - 1))
        sizes = [c_big] + [c_each] * (C - 2) + [max(12, rem - c_each * (C - 2))]
        p_in_big = float(min(0.16, max(0.025, 16.0 / max(1, c_big))))
        p_in_sm = float(min(0.14, max(0.03, 9.0 / max(1, c_each))))
        p_out = float(min(0.008, max(0.0005, 0.8 / max(1, n))))
        probs = []
        for r in range(C):
            row = []
            for c in range(C):
                if r == c:
                    row.append(p_in_big if r == 0 else p_in_sm)
                else:
                    row.append(p_out)
            probs.append(row)
        undir = nx.stochastic_block_model(sizes, probs, seed=int(seed + i * 17))
        offs = []
        cur = 0
        for sz in sizes:
            offs.append(cur)
            cur += sz
        G = nx.DiGraph()
        G.add_nodes_from(range(sum(sizes)))
        for u, v in undir.edges():
            r = rng.random()
            if r < 0.45:
                G.add_edge(int(u), int(v))
            elif r < 0.90:
                G.add_edge(int(v), int(u))
            else:
                G.add_edge(int(u), int(v))
                G.add_edge(int(v), int(u))
        for b_idx in range(1, C):
            b_u = offs[b_idx] + int(rng.integers(0, sizes[b_idx]))
            for tgt_c in range(C):
                if tgt_c == b_idx:
                    continue
                t_v = offs[tgt_c] + int(rng.integers(0, sizes[tgt_c]))
                G.add_edge(b_u, t_v)
        G = relabel_contiguous(G)
        assign_weighted_cascade_probs(G)
        graphs.append(G)
    return graphs


def generate_synthetic_temporal_sequences(
    num_sequences: int = 16,
    num_steps: int = 4,
    num_nodes: int = 120,
    seed: int = 123,
) -> List[List[nx.DiGraph]]:
    """
    Generate evolving synthetic directed graph sequences G_1..G_T with persistent
    `global_id` node attributes, rewiring/churning ~20% of edges per step.
    """
    rng = np.random.default_rng(seed)
    sequences: List[List[nx.DiGraph]] = []

    for s_idx in range(num_sequences):
        n = int(rng.integers(max(60, num_nodes - 30), num_nodes + 40))
        if s_idx % 2 == 1:
            # Multi-community SBM (explicit clusters A, B, C) evolving over steps
            c_sizes = [n // 3, n // 3, n - 2 * (n // 3)]
            p_in = float(rng.uniform(0.10, 0.18))
            p_out = float(rng.uniform(0.005, 0.02))
            probs = [[p_in if r == c else p_out for c in range(3)] for r in range(3)]
            base_undir = nx.stochastic_block_model(c_sizes, probs, seed=int(seed + s_idx))
            comm_labels = {}
            offset = 0
            for cid, sz in enumerate(c_sizes):
                for u in range(offset, offset + sz):
                    comm_labels[u] = cid
                offset += sz
        else:
            m = int(rng.integers(2, 5))
            base_undir = nx.powerlaw_cluster_graph(n, m, 0.3, seed=int(seed + s_idx))
            comm_labels = {u: int(u % 3) for u in range(n)}
        cur_edges = set()
        for u, v in base_undir.edges():
            if rng.random() < 0.5:
                cur_edges.add((int(u), int(v)))
            else:
                cur_edges.add((int(v), int(u)))

        seq: List[nx.DiGraph] = []
        for t in range(num_steps):
            if t > 0 and cur_edges:
                edge_list = list(cur_edges)
                n_drop = max(1, int(0.18 * len(edge_list)))
                drop_idxs = set(rng.choice(len(edge_list), size=min(n_drop, len(edge_list)), replace=False).tolist())
                cur_edges = {e for idx, e in enumerate(edge_list) if idx not in drop_idxs}
                # Add new edges biased toward shifting hubs
                hubs = rng.choice(n, size=max(3, n // 12), replace=False)
                for _ in range(n_drop):
                    u = int(rng.choice(hubs)) if rng.random() < 0.45 else int(rng.integers(0, n))
                    v = int(rng.integers(0, n))
                    if u != v:
                        cur_edges.add((u, v))

            G = nx.DiGraph()
            G.add_nodes_from(range(n))
            G.add_edges_from(cur_edges)
            for node_id in range(n):
                G.nodes[node_id]["global_id"] = node_id
                G.nodes[node_id]["community"] = comm_labels[node_id]
            assign_weighted_cascade_probs(G)
            seq.append(G)
        sequences.append(seq)

    return sequences
