"""Tests for dataset loading, SNAP parsing, caching and statistics."""
from __future__ import annotations

import gzip

import networkx as nx
import pytest

import src.data_loader as dl


FAKE_EDGES = """# Directed network: Wiki-Vote fake
# Nodes: 6 Edges: 6
# FromNodeId\tToNodeId
1\t2
2\t3
1 3
3 2
weird line
2 2
3 1
"""


def _write_gz(path, text):
    with gzip.open(path, "wt", encoding="utf-8") as fh:
        fh.write(text)


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------
def test_parse_snap_edgelist_skips_comments_and_junk(tmp_path):
    p = tmp_path / "fake.txt.gz"
    _write_gz(p, FAKE_EDGES)
    edges, skipped = dl.parse_snap_edgelist(p)
    assert (1, 2) in edges and (2, 3) in edges and (1, 3) in edges
    assert (3, 2) in edges and (3, 1) in edges
    assert (2, 2) not in edges          # self-loop dropped
    assert skipped == 2                 # malformed line + self-loop
    assert len(edges) == 5


def test_parse_empty_file_raises(tmp_path):
    p = tmp_path / "empty.txt.gz"
    _write_gz(p, "# only comments\n")
    with pytest.raises(ValueError):
        dl.parse_snap_edgelist(p)


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------
def test_build_graph_preserves_directedness():
    dg = dl.build_graph([(1, 2), (2, 3)], directed=True)
    assert isinstance(dg, nx.DiGraph) and dg.graph["directed"] is True
    assert dg.has_edge(1, 2) and not dg.has_edge(2, 1)

    ug = dl.build_graph([(1, 2), (2, 3)], directed=False)
    assert isinstance(ug, nx.DiGraph)              # stored with both arcs
    assert ug.graph["directed"] is False
    assert ug.has_edge(1, 2) and ug.has_edge(2, 1)
    assert ug.number_of_edges() == 4               # two arcs per edge


def test_build_graph_dedupes_duplicate_edges():
    dg = dl.build_graph([(1, 2), (1, 2), (2, 3)], directed=True)
    assert dg.number_of_edges() == 2


# ---------------------------------------------------------------------------
# load_graph end-to-end with monkeypatched cache dirs
# ---------------------------------------------------------------------------
@pytest.fixture
def isolated_dirs(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    proc = tmp_path / "processed"
    raw.mkdir(parents=True, exist_ok=True)
    _write_gz(raw / "wiki-Vote.txt.gz", FAKE_EDGES)
    monkeypatch.setattr(dl, "DATA_RAW_DIR", raw)
    monkeypatch.setattr(dl, "DATA_PROCESSED_DIR", proc)
    return raw, proc


def test_load_graph_parses_caches_and_reuses(isolated_dirs, monkeypatch):
    raw, proc = isolated_dirs
    calls = {"download": 0}

    def fake_download(dataset, raw_dir=None):
        calls["download"] += 1
        return raw / "wiki-Vote.txt.gz"

    monkeypatch.setattr(dl, "download_dataset", fake_download)

    g = dl.load_graph("wiki-vote")
    assert g.is_directed()
    assert g.number_of_nodes() == 3                # labels 1, 2, 3
    assert set(g.nodes()) == set(range(3))
    assert (proc / "wiki-vote.edges").exists()     # processed cache written

    # second load must come from the processed cache, no re-download
    g2 = dl.load_graph("wiki-vote")
    assert calls["download"] == 1
    assert g2.number_of_nodes() == g.number_of_nodes()
    assert g2.graph["node_map"] == g.graph["node_map"]


def test_load_graph_unknown_dataset_raises():
    with pytest.raises(ValueError):
        dl.load_graph("does-not-exist")


def test_download_failure_raises_download_error(tmp_path, monkeypatch):
    import urllib.request
    monkeypatch.setattr(dl, "DATA_RAW_DIR", tmp_path / "raw")

    def boom(*args, **kwargs):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", boom)
    with pytest.raises(dl.DownloadError):
        dl.download_dataset("wiki-vote")


# ---------------------------------------------------------------------------
# Relabeling
# ---------------------------------------------------------------------------
def test_relabel_compact_mapping():
    g = nx.DiGraph()
    g.add_edges_from([(5, 9), (9, 2)])
    g = dl.relabel_compact(g)
    assert set(g.nodes()) == {0, 1, 2}
    assert g.graph["node_map"] == {0: 2, 1: 5, 2: 9}
    assert g.has_edge(1, 2) and g.has_edge(2, 0)


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def test_graph_stats_directed():
    g = dl.build_graph([(1, 2), (2, 3), (3, 1), (4, 5)], directed=True)
    g = dl.relabel_compact(g)
    stats = dl.graph_stats(g)
    assert stats["n_nodes"] == 5
    assert stats["n_edges"] == 4
    assert stats["n_components"] == 2
    assert stats["largest_component_size"] == 3
    assert stats["density"] > 0


def test_graph_stats_undirected_counts_unique_pairs():
    g = dl.build_graph([(1, 2), (2, 1), (2, 3)], directed=False)
    g = dl.relabel_compact(g)
    stats = dl.graph_stats(g)
    assert stats["n_edges"] == 2                  # (1,2) and (2,3), not 3 arcs
    assert stats["avg_degree"] == pytest.approx(4 / 3, abs=1e-3)  # rounded


def test_largest_component_extraction():
    g = dl.build_graph([(1, 2), (2, 3), (9, 10)], directed=True)
    g = dl.relabel_compact(g)
    comp = __import__("src.preprocessing", fromlist=["largest_component"]).largest_component(g)
    assert comp.number_of_nodes() == 3
