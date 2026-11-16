"""Dataset loading, SNAP edge-list parsing, caching and statistics.

Handles the two Stanford SNAP datasets used in this project:

* ``wiki-vote``  - directed voting network among Wikipedia users.
* ``ca-hepth``   - undirected co-authorship network (high-energy physics).

Design notes
------------
* Raw ``.txt.gz`` downloads are cached under ``data/raw`` so a dataset is
  only ever downloaded once.
* Parsed edge lists are cached under ``data/processed`` as plain text so
  repeated loads skip both download *and* re-parsing.
* Self-loops are dropped (counted and reported); duplicate edges collapse
  naturally through NetworkX's edge sets.
* Directedness is preserved: ``wiki-vote`` stays a ``DiGraph``. Undirected
  datasets are built as an undirected ``Graph`` for statistics, then stored
  as a ``DiGraph`` with arcs in BOTH directions so the Independent Cascade
  simulator has a single, direction-aware code path.
* All working graphs are relabeled to compact integer labels ``0..n-1``
  (sorted by original label) for fast array-based simulation. The mapping
  back to original SNAP node ids is stored in ``g.graph["node_map"]``.
"""
from __future__ import annotations

import gzip
import io
import logging
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import pandas as pd

from config import DATA_PROCESSED_DIR, DATA_RAW_DIR, DATASETS

logger = logging.getLogger(__name__)

CHUNK_SIZE = 128 * 1024  # 128 KiB


class DownloadError(RuntimeError):
    """Raised when a dataset cannot be fetched from SNAP."""


# ---------------------------------------------------------------------------
# Downloading
# ---------------------------------------------------------------------------
def download_dataset(dataset: str, raw_dir: Path = DATA_RAW_DIR) -> Path:
    """Download the ``.txt.gz`` file for ``dataset`` (cached on disk).

    The file is only fetched if it is not already present in ``raw_dir``.
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {sorted(DATASETS)}.")
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    gz_path = raw_dir / DATASETS[dataset]["gz_filename"]
    if gz_path.exists() and gz_path.stat().st_size > 0:
        logger.info("Using cached download: %s", gz_path)
        return gz_path

    url = DATASETS[dataset]["url"]
    logger.info("Downloading %s ...", url)
    last_error = None
    for attempt in (1, 2):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp:
                with open(gz_path, "wb") as out:
                    while True:
                        chunk = resp.read(CHUNK_SIZE)
                        if not chunk:
                            break
                        out.write(chunk)
            if gz_path.stat().st_size == 0:
                raise DownloadError("Downloaded file is empty.")
            logger.info("Downloaded %d bytes -> %s", gz_path.stat().st_size, gz_path)
            return gz_path
        except Exception as exc:  # network errors, timeouts
            last_error = exc
            logger.warning("Attempt %d failed: %s", attempt, exc)
            time.sleep(2)
    raise DownloadError(
        f"Could not download '{url}' after 2 attempts ({last_error}).\n"
        f"Please download the file manually to {gz_path} and re-run."
    )


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def parse_snap_edgelist(path: Path) -> Tuple[List[Tuple[int, int]], int]:
    """Parse a SNAP edge-list file (plain or gzipped).

    Lines starting with ``#`` are treated as comments/headers and skipped.
    Each data line must contain at least two integers ``FromNodeId ToNodeId``.

    Returns ``(edges, skipped)`` where ``skipped`` is the number of lines
    ignored (malformed lines + self-loops) and self-loops are dropped.

    Raises ``ValueError`` if no valid edges at all are found.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else io.open
    edges: List[Tuple[int, int]] = []
    skipped = 0
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            parts = stripped.split()
            if len(parts) < 2:
                skipped += 1
                continue
            try:
                u, v = int(parts[0]), int(parts[1])
            except ValueError:
                skipped += 1
                continue
            if u == v:
                skipped += 1
                continue
            edges.append((u, v))
    if not edges:
        raise ValueError(f"No valid edges found in {path}.")
    return edges, skipped


def build_graph(edges: List[Tuple[int, int]], directed: bool) -> nx.Graph:
    """Build a graph from parsed edges, honoring directedness.

    Undirected graphs are exposed as ``DiGraph`` objects with arcs in both
    directions (so the IC simulator has one code path), while the semantic
    directedness is stored in ``g.graph["directed"]``.
    """
    if directed:
        g = nx.DiGraph()
        g.add_edges_from(edges)
    else:
        base = nx.Graph()
        base.add_edges_from(edges)  # (u,v) and (v,u) lines collapse to one edge
        g = nx.DiGraph(base)        # both arcs present
    g.graph["directed"] = directed
    g.graph["dataset_edges"] = g.number_of_edges()
    return g


def _write_processed_cache(g: nx.Graph, dataset: str) -> Path:
    """Persist the parsed edge list to ``data/processed`` (plain text)."""
    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = DATA_PROCESSED_DIR / f"{dataset}.edges"
    with open(cache_path, "w", encoding="utf-8") as fh:
        if g.graph["directed"]:
            for u, v in g.edges():
                fh.write(f"{u}\t{v}\n")
        else:
            for u, v in sorted(g.edges()):
                fh.write(f"{min(u, v)}\t{max(u, v)}\n")
    return cache_path


def _read_processed_cache(cache_path: Path, directed: bool) -> nx.Graph:
    rows: List[Tuple[int, int]] = []
    with open(cache_path, "r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            u, v = map(int, stripped.split())
            rows.append((u, v))
    return build_graph(rows, directed)


# ---------------------------------------------------------------------------
# Relabeling
# ---------------------------------------------------------------------------
def relabel_compact(g: nx.Graph) -> nx.Graph:
    """Relabel nodes to ``0..n-1`` (sorted by original label).

    Stores ``g.graph["node_map"]`` = {new_id: original_label} so results can
    be reported using the original SNAP node ids.
    """
    g = g.copy()
    labels = sorted(g.nodes())
    node_map = {new_id: label for new_id, label in enumerate(labels)}
    nx.relabel_nodes(g, {label: new_id for new_id, label in enumerate(labels)}, copy=False)
    g.graph["node_map"] = node_map
    return g


# ---------------------------------------------------------------------------
# Main loading entry point
# ---------------------------------------------------------------------------
def load_graph(dataset: str, raw_dir: Path = DATA_RAW_DIR) -> nx.Graph:
    """Load a dataset as a relabeled working graph.

    Order: processed cache -> raw download + parse -> build graph.
    Raises ``DownloadError`` on network failure (with manual instructions).
    """
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from {sorted(DATASETS)}.")
    directed = DATASETS[dataset]["directed"]

    cache_path = DATA_PROCESSED_DIR / f"{dataset}.edges"
    if cache_path.exists():
        logger.info("Loading cached processed edge list: %s", cache_path)
        g = _read_processed_cache(cache_path, directed)
    else:
        gz_path = download_dataset(dataset, raw_dir)
        edges, skipped = parse_snap_edgelist(gz_path)
        if skipped:
            logger.info("Skipped %d lines (comments/malformed/self-loops) in %s", skipped, dataset)
        g = build_graph(edges, directed)
        _write_processed_cache(g, dataset)

    g = relabel_compact(g)
    g.graph["name"] = dataset
    g.graph["orig_n"] = g.number_of_nodes()
    return g


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def graph_stats(g: nx.Graph) -> Dict:
    """Compute dataset statistics on the *semantic* graph (before any
    sampling). Statistics are computed from the true graph structure.

    For undirected datasets the graph is stored as a DiGraph with both arcs,
    so statistics use the undirected interpretation when
    ``g.graph["directed"]`` is False.
    """
    stats: Dict = {}
    stats["n_nodes"] = g.number_of_nodes()
    if g.graph.get("directed", True):
        stats["n_edges"] = g.number_of_edges()
        stats["density"] = round(nx.density(g), 6)
        components = list(nx.weakly_connected_components(g))
        stats["n_components"] = len(components)
        stats["largest_component_size"] = max(len(c) for c in components)
        avg_degree = 2.0 * g.number_of_edges() / g.number_of_nodes()
    else:
        # undirected semantic: unique unordered pairs
        undirected_edges = len({frozenset(e) for e in g.edges()})
        stats["n_edges"] = undirected_edges
        stats["density"] = round(
            2.0 * undirected_edges / (g.number_of_nodes() * (g.number_of_nodes() - 1)),
            6,
        )
        components = list(nx.connected_components(nx.Graph(g)))
        stats["n_components"] = len(components)
        stats["largest_component_size"] = max(len(c) for c in components)
        avg_degree = 2.0 * undirected_edges / g.number_of_nodes()
    stats["avg_degree"] = round(avg_degree, 4)
    return stats


def stats_table(stats: Dict) -> pd.DataFrame:
    """Render statistics as a one-row pandas DataFrame (dashboard/README)."""
    return pd.DataFrame([stats])
