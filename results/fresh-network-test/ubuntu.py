"""Evaluate a frozen project checkpoint on successive Ask Ubuntu calendar months.

Run with the project Python environment:
    python ubuntu.py --project /path/to/BTP_Phase1_Package --data /path/to/sx-askubuntu.txt.gz
"""
import argparse
import calendar
import gzip
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import networkx as nx
import numpy as np
import torch


def history_graph(events):
    from src.data_loader import assign_weighted_cascade_probs

    ids = sorted(set(events[:, 0]) | set(events[:, 1]))
    local = {int(user): i for i, user in enumerate(ids)}
    graph = nx.DiGraph()
    graph.add_nodes_from((i, {"global_id": int(u)}) for i, u in enumerate(ids))
    graph.add_edges_from((local[int(u)], local[int(v)]) for u, v, _ in events)
    assign_weighted_cascade_probs(graph)
    return graph, ids


def select(graph, ids, model, previous, month):
    from src.baselines import celf_seeds
    from src.models import align_prev_node_states, graph_to_tensor_data, neural_adaptive_select

    start = perf_counter()
    ranked = sorted(graph, key=lambda i: (-graph.out_degree(i), int(ids[i])))
    degree = [int(ids[i]) for i in ranked[:5]]
    degree_time = perf_counter() - start

    celf, celf_time, _ = celf_seeds(graph, 5, mc_sims=150, seed=42 + month, candidate_limit=250)

    start = perf_counter()
    prior_mask = prior_degree = aligned = None
    if previous is not None:
        old_graph, old_state, old_seeds, old_degree = previous
        prior_mask = np.array([u in old_seeds for u in ids], dtype=np.float32)
        prior_degree = np.array([old_degree.get(u, 0) for u in ids], dtype=np.float32)
        aligned = align_prev_node_states(old_graph, old_state, graph)
    chosen, _, _ = neural_adaptive_select(
        model, graph, 5, prev_seed_mask=prior_mask, prev_out_deg=prior_degree,
        prev_node_state=aligned, top_m_verify=8, block_size=1, device="cpu",
    )
    data = graph_to_tensor_data(graph, prior_mask, prior_degree, aligned)
    mask = torch.zeros((1, len(ids)))
    mask[0, chosen] = 1
    state = model.extract_node_states(data, mask)
    chosen_ids = [int(ids[i]) for i in chosen]
    following = graph, state, set(chosen_ids), {u: graph.out_degree(i) for i, u in enumerate(ids)}
    model_time = perf_counter() - start
    seeds = {"GLIE-GT": chosen_ids, "Degree": degree, "CELF": [int(ids[i]) for i in celf]}
    times = {"GLIE-GT": model_time, "Degree": degree_time, "CELF": celf_time}
    assert all(len(set(group)) == 5 and set(group).issubset(ids) for group in seeds.values())
    return seeds, times, following


def timestamp(year, month):
    return calendar.timegm((year, month, 1, 0, 0, 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("ubuntu.json"))
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from src.models import GLIEGraphTransformer
    torch.set_num_threads(1)
    ckpt = args.project / "checkpoints/glie_gt.pt"
    model = GLIEGraphTransformer(6, 64, 3, 4, 0.1)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    model.eval()
    with gzip.open(args.data, "rt") as stream:
        events = np.loadtxt(stream, dtype=np.int64)
    boundaries = [timestamp(2015, m) for m in range(1, 13)] + [timestamp(2016, 1)]
    assert events[:, 2].min() < boundaries[0] and events[:, 2].max() >= boundaries[-1]
    events = events[(events[:, 2] >= boundaries[0]) & (events[:, 2] < boundaries[-1]) &
                    (events[:, 0] != events[:, 1])]
    events = events[np.argsort(events[:, 2], kind="stable")]
    windows = [events[(events[:, 2] >= lo) & (events[:, 2] < hi)]
               for lo, hi in zip(boundaries, boundaries[1:])]
    previous = None
    records = []
    for m, (history, future) in enumerate(zip(windows, windows[1:]), 1):
        assert history[-1, 2] < future[0, 2]
        graph, ids = history_graph(history)
        seeds, times, previous = select(graph, ids, model, previous, m)
        records.append(dict(history=f"2015-{m:02}", future=f"2015-{m+1:02}",
                            history_nodes=len(ids), history_directed_edges=graph.number_of_edges(),
                            history_events=len(history), future_events=len(future), seed_sets=seeds,
                            selection_seconds=times))
        print(f"Selected for 2015-{m+1:02}", flush=True)

    from score import score
    for m, (record, future) in enumerate(zip(records, windows[1:]), 1):
        counts = score(future, record["seed_sets"], undirected=False, p=0.1, trials=256, seed=12000+m)
        record["trial_counts"] = {key: np.asarray(arr, dtype=int).tolist() for key, arr in counts.items()}
        record["spread_mean"] = {key: float(np.mean(arr)) for key, arr in counts.items()}
        print(record["future"], record["spread_mean"], flush=True)
    result = dict(source="https://snap.stanford.edu/data/sx-askubuntu.html", year_utc=2015,
                  raw_data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                  protocol="Five new campaign seeds per window. Eligibility: prior calendar month's users. Edges directed from answerer/commenter to post owner. Self-interactions excluded. Degree ranks distinct outgoing neighbors. Selection graph uses clipped weighted cascade. GLIE-GT uses frozen weights and past-only memory. CELF selects using 150 fixed worlds and top-250 candidates. Future, event-level simulated reach includes seeds; p=0.10, 256 paired trials. Selection times include model memory maintenance and exclude shared history graph assembly and scoring. One CPU thread.",
                  windows=records)
    args.out.write_text(json.dumps(result, indent=2))
    for key in records[0]["spread_mean"]:
        print(key, "mean reach", np.mean([r["spread_mean"][key] for r in records]),
              "mean selection seconds", np.mean([r["selection_seconds"][key] for r in records]))


if __name__ == "__main__":
    main()
