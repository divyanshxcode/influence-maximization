"""Graph preprocessing utilities.

The SNAP datasets (7000-10000 nodes) are too large for the classical greedy
hill-climbing algorithm, which needs Monte Carlo evaluations for every
candidate node at every iteration. This module therefore supports extracting
a smaller, *connected* subgraph via seeded random walks.

Key guarantees
--------------
* The original graph is never silently replaced: sampling returns a NEW
  graph, and every sampled graph carries ``g.graph["sampled"] = True`` plus
  the parent size so results are never presented as full-dataset results.
* Sampling is deterministic for a given ``random_seed``.
* Directionality is preserved (walks follow edge direction; induced
  subgraphs keep the parent's arc structure).
"""
from __future__ import annotations

import logging

import networkx as nx
import numpy as np

from .data_loader import relabel_compact

logger = logging.getLogger(__name__)

TELEPORT_PROB = 0.15  # restart probability of the random walk (like PageRank)


def largest_component(g: nx.Graph) -> nx.Graph:
    """Return the largest connected component.

    Uses weak connectivity for directed graphs (the standard choice for
    information spreading) and plain connectivity for undirected ones.
    """
    if g.is_directed():
        comps = nx.weakly_connected_components(g)
    else:
        comps = nx.connected_components(g)
    largest = max(comps, key=len)
    if len(largest) != g.number_of_nodes():
        logger.info("Using largest component: %d / %d nodes", len(largest), g.number_of_nodes())
    return g.subgraph(largest).copy()


def sample_random_walk(g: nx.Graph, size: int, rng: np.random.Generator):
    """Sample ``size`` distinct nodes from ``g`` via a random walk.

    The walk follows outgoing arcs (both directions if the semantic graph is
    undirected) and teleports to a uniformly random node with probability
    ``TELEPORT_PROB``, which keeps the sample inside the same component and
    prevents dead-end stalls. If the walk cannot collect enough nodes, the
    remainder is filled uniformly at random.
    """
    nodes = list(g.nodes())
    if size >= len(nodes):
        return nodes
    visited = set()
    current = nodes[int(rng.integers(0, len(nodes)))]
    visited.add(current)
    max_steps = 5 * size + 200
    while len(visited) < size and max_steps > 0:
        max_steps -= 1
        if rng.random() < TELEPORT_PROB:
            current = nodes[int(rng.integers(0, len(nodes)))]
        else:
            successors = list(g.successors(current))
            if not successors:
                current = nodes[int(rng.integers(0, len(nodes)))]
            else:
                current = successors[int(rng.integers(0, len(successors)))]
        visited.add(current)
    if len(visited) < size:
        remaining = [v for v in nodes if v not in visited]
        rng.shuffle(remaining)
        visited.update(remaining[: size - len(visited)])
    return list(visited)


def extract_subgraph(g: nx.Graph, size: int, random_seed: int = 42) -> nx.Graph:
    """Extract a deterministic, connected ``size``-node subgraph.

    The sample is drawn from the largest connected component so the induced
    subgraph retains meaningful connectivity. The returned graph is
    relabeled to ``0..size-1``; ``g.graph["node_map"]`` maps new ids back to
    the parent graph's node ids.
    """
    if size <= 0:
        raise ValueError("Subgraph size must be positive.")
    comp = largest_component(g)
    rng = np.random.default_rng(random_seed)
    sampled_nodes = sample_random_walk(comp, int(size), rng)
    sub = comp.subgraph(sampled_nodes).copy()
    sub.graph["directed"] = g.graph.get("directed", True)
    sub.graph["name"] = g.graph.get("name", "unknown")
    sub.graph["sampled"] = True
    sub.graph["parent_size"] = g.number_of_nodes()
    sub = relabel_compact(sub)
    logger.info("Extracted subgraph: %d nodes / %d arcs from parent (%d nodes).",
                sub.number_of_nodes(), sub.number_of_edges(), g.number_of_nodes())
    return sub


def working_graph(g: nx.Graph, size: int | None, use_subgraph: bool, random_seed: int) -> nx.Graph:
    """Return the graph experiments should run on.

    * ``use_subgraph=True``  -> sampled subgraph (greedy-friendly), tagged.
    * ``use_subgraph=False`` -> the full graph, untagged.
    """
    if use_subgraph:
        g = extract_subgraph(g, size if size is not None else 400, random_seed)
    else:
        g = g.copy()
        g.graph.setdefault("sampled", False)
    return g
