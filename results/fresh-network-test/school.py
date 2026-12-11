"""Prospective testing on the SocioPatterns 2013 high-school proximity network.

Run with the project's Python environment and set PYTHONPATH to the project root.
Inputs: official proximity .csv.gz, checked-in glie_gt.pt. Output: one JSON.
"""
import argparse
from collections import defaultdict
from datetime import datetime
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zoneinfo import ZoneInfo

import networkx as nx
import numpy as np
import torch

from src.baselines import celf_seeds
from src.data_loader import assign_weighted_cascade_probs
from src.models import (
    GLIEGraphTransformer, align_prev_node_states, graph_to_tensor_data,
    neural_adaptive_select,
)
from score import score


def load_contacts(filename):
    days = defaultdict(list)
    paris = ZoneInfo("Europe/Paris")
    with gzip.open(filename, "rt") as stream:
        for line in stream:
            timestamp, a, b, *_ = line.split()
            t, u, v = int(timestamp), int(a), int(b)
            if u == v:
                raise ValueError("Unexpected self-contact")
            day = datetime.fromtimestamp(t, paris).date().isoformat()
            days[day].append((min(u, v), max(u, v), t))
    windows = []
    for day, records in sorted(days.items()):
        if len(records) != len(set(records)):
            raise ValueError("Duplicate undirected contact intervals")
        windows.append((day, np.asarray(sorted(records, key=lambda x: (x[2], x[0], x[1])))))
    return windows


def history_graph(events):
    ids = sorted(map(int, np.unique(events[:, :2])))
    local = {gid: i for i, gid in enumerate(ids)}
    graph = nx.DiGraph()
    graph.add_nodes_from((i, {"global_id": gid}) for i, gid in enumerate(ids))
    for u, v in np.unique(events[:, :2], axis=0):
        a, b = local[u], local[v]
        graph.add_edge(a, b)
        graph.add_edge(b, a)
    return assign_weighted_cascade_probs(graph), ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("contacts", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = GLIEGraphTransformer(6, 64, 3, 4, 0.1)
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    model.eval()
    previous_graph = previous_state = None
    previous_degrees = {}
    previous_seeds = set()
    windows = load_contacts(args.contacts)
    result = {
        "dataset": "SocioPatterns High School 2013 proximity contacts",
        "source": "https://sociopatterns.org/datasets/high-school-contact-and-friendship-networks/",
        "file": "https://sociopatterns.org/assets/data/HighSchool2013_proximity_net.csv.gz",
        "data_sha256": hashlib.sha256(args.contacts.read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "protocol": {"timezone": "Europe/Paris", "budget": 5, "p_per_contact": 0.1,
                     "trials": 256, "celf_worlds": 150, "celf_pool": 250,
                     "top_m": 8, "block_size": 1, "torch_threads": 1,
                     "eligibility": "present in immediately preceding school day",
                     "degree": "number of distinct contacts on the preceding school day",
                     "timing": "elapsed seconds per decision; GLIE-GT includes state maintenance; common graph preparation excluded"},
        "dataset_events": sum(len(events) for _, events in windows),
        "dataset_people": len(set.union(*(set(np.unique(e[:, :2])) for _, e in windows))),
        "windows": []
    }
    for i, ((date, history), (next_date, future)) in enumerate(zip(windows, windows[1:])):
        assert history[-1, 2] < future[0, 2]
        graph, ids = history_graph(history)
        started = perf_counter()
        degree = sorted(graph, key=lambda u: (-graph.out_degree(u), ids[u]))[:5]
        degree_time = perf_counter() - started
        started = perf_counter()
        celf, _, _ = celf_seeds(graph, 5, mc_sims=150, seed=42+i, candidate_limit=250)
        celf_time = perf_counter() - started
        started = perf_counter()
        prior_mask = prior_degrees = aligned = None
        if previous_graph is not None:
            prior_mask = np.asarray([gid in previous_seeds for gid in ids], dtype=np.float32)
            prior_degrees = np.asarray([previous_degrees.get(gid, 0) for gid in ids], dtype=np.float32)
            aligned = align_prev_node_states(previous_graph, previous_state, graph)
        neural, _, _ = neural_adaptive_select(
            model, graph, 5, prior_mask, prior_degrees, aligned, top_m_verify=8, block_size=1
        )
        data = graph_to_tensor_data(graph, prior_mask, prior_degrees, aligned)
        mask = torch.zeros((1, len(ids)))
        mask[0, neural] = 1.0
        previous_state = model.extract_node_states(data, mask)
        previous_graph = graph
        previous_degrees = {gid: graph.out_degree(u) for u, gid in enumerate(ids)}
        previous_seeds = {ids[u] for u in neural}
        neural_time = perf_counter() - started
        seeds = {method: [ids[u] for u in chosen] for method, chosen in
                 (("GLIE-GT", neural), ("Degree", degree), ("CELF", celf))}
        assert all(len(set(chosen)) == 5 for chosen in seeds.values())
        counts = score(future, seeds, True, p=0.1, trials=256, seed=4100+i)
        active = set(map(int, np.unique(future[:, :2])))
        row = {
            "history": date, "future": next_date, "history_nodes": len(ids),
            "future_nodes": len(active), "history_events": len(history),
            "future_events": len(future), "celf_selection_seed": 42+i,
            "verification_seed": 4100+i, "seeds": seeds,
            "active_seeds": {m: len(set(s) & active) for m, s in seeds.items()},
            "times": {"GLIE-GT": neural_time, "Degree": degree_time, "CELF": celf_time},
            "counts": {m: np.asarray(values, dtype=int).tolist() for m, values in counts.items()},
            "means": {m: float(np.mean(values)) for m, values in counts.items()},
        }
        result["windows"].append(row)
        print(date, "->", next_date, row["means"], flush=True)
    args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
