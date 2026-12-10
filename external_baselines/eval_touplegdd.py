"""Evaluate pretrained external PyG baselines (ToupleGDD / S2V-DQN) on our SNAP WC benchmarks."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch_geometric.data import Batch, Data

ROOT_DIR = Path(__file__).resolve().parent.parent
TOUPLEGDD_DIR = Path(__file__).resolve().parent / "ToupleGDD"

# Put ToupleGDD first on sys.path so `models` and `torch_scatter` shim resolve cleanly,
# while keeping ROOT_DIR for `src.data_loader` and `src.ic_simulator`.
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(TOUPLEGDD_DIR))

import models as tgdd_models  # noqa: E402
from src.data_loader import load_static_graph  # noqa: E402
from src.ic_simulator import FastICGraph  # noqa: E402


DATASETS = ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]
BUDGET = 20
EVAL_MC = 400


def _build_s2v_input(edge_index: torch.Tensor, edge_weight: torch.Tensor, num_nodes: int, state: torch.Tensor) -> Batch:
    x = torch.ones((num_nodes, 2), dtype=torch.float32)
    x[:, 1] = 1.0 - state
    edge_attr = torch.ones((edge_index.size(1), 4), dtype=torch.float32)
    edge_attr[:, 1] = edge_weight
    edge_attr[:, 0] = state[edge_index[0]]
    edge_attr[:, 2] = torch.abs(state[edge_index[0]] - state[edge_index[1]])
    return Batch.from_data_list([Data(x=x, edge_index=edge_index, edge_attr=edge_attr)])


def _run_s2v_dqn(model: tgdd_models.S2V_DQN, edge_index: torch.Tensor, edge_weight: torch.Tensor, num_nodes: int, budget: int) -> tuple[List[int], float]:
    t0 = time.perf_counter()
    state = torch.zeros(num_nodes, dtype=torch.float32)
    seeds: List[int] = []
    with torch.no_grad():
        for _ in range(budget):
            batch = _build_s2v_input(edge_index, edge_weight, num_nodes, state)
            q_vals = model(batch).squeeze(dim=1)
            q_vals[state > 0.5] = -1e9
            action = int(torch.argmax(q_vals).item())
            seeds.append(action)
            state[action] = 1.0
    elapsed = time.perf_counter() - t0
    return seeds, elapsed


def _run_tripling(model: tgdd_models.Tripling, edge_index: torch.Tensor, edge_weight: torch.Tensor, num_nodes: int, budget: int) -> tuple[List[int], float]:
    # Following ToupleGDD runner.py line 61: initial node embedding at test time uses num_epochs=0
    torch.manual_seed(123)
    emb = tgdd_models.DeepWalkNeg.__new__(tgdd_models.DeepWalkNeg)
    # Minimal init matching DeepWalkNeg(embedding_dim=50).reset_parameters() without building DataLoader
    init_embed = torch.empty((num_nodes, 100), dtype=torch.float32)
    torch.nn.init.normal_(init_embed)

    t0 = time.perf_counter()
    state = torch.zeros(num_nodes, dtype=torch.float32)
    seeds: List[int] = []
    with torch.no_grad():
        for _ in range(budget):
            x = torch.cat((init_embed, state.unsqueeze(dim=1)), dim=-1)
            batch = Batch.from_data_list([Data(x=x, edge_index=edge_index, edge_weight=edge_weight)])
            q_vals = model(batch).squeeze(dim=1)
            q_vals[state > 0.5] = -1e9
            action = int(torch.argmax(q_vals).item())
            seeds.append(action)
            state[action] = 1.0
    elapsed = time.perf_counter() - t0
    return seeds, elapsed


def main() -> None:
    device = torch.device("cpu")

    s2v = tgdd_models.S2V_DQN(reg_hidden=32, embed_dim=64, node_dim=2, edge_dim=4, T=3, w_scale=0.01, avg=False).to(device)
    s2v.load_state_dict(torch.load(TOUPLEGDD_DIR / "s2vdqn.ckpt", map_location=device, weights_only=True))
    s2v.eval()

    tripling = tgdd_models.Tripling(
        embed_dim=50, sgate_l1_dim=128, tgate_l1_dim=128, T=3, hidden_dims=[50, 50, 50], w_scale=0.01
    ).to(device)
    tripling.load_state_dict(torch.load(TOUPLEGDD_DIR / "tripling.ckpt", map_location=device, weights_only=True))
    tripling.eval()

    out: Dict[str, dict] = {}
    for ds in DATASETS:
        G = load_static_graph(ds)
        ic = FastICGraph(G)
        edges = list(G.edges(data="weight"))
        edge_index = torch.tensor([(u, v) for u, v, _ in edges], dtype=torch.long).t().contiguous()
        edge_weight = torch.tensor([float(w) for _, _, w in edges], dtype=torch.float32)
        n = G.number_of_nodes()

        s2v_seeds, s2v_time = _run_s2v_dqn(s2v, edge_index, edge_weight, n, BUDGET)
        s2v_vals = [ic.estimate_spread(s2v_seeds, mc_sims=EVAL_MC, seed=100 + r) for r in range(5)]

        tri_seeds, tri_time = _run_tripling(tripling, edge_index, edge_weight, n, BUDGET)
        tri_vals = [ic.estimate_spread(tri_seeds, mc_sims=EVAL_MC, seed=100 + r) for r in range(5)]

        out[ds] = {
            "S2V-DQN": {
                "seeds": s2v_seeds,
                "runtime_sec": round(s2v_time, 4),
                "mean_5seed": round(float(np.mean(s2v_vals)), 2),
                "std_5seed": round(float(np.std(s2v_vals)), 2),
            },
            "ToupleGDD": {
                "seeds": tri_seeds,
                "runtime_sec": round(tri_time, 4),
                "mean_5seed": round(float(np.mean(tri_vals)), 2),
                "std_5seed": round(float(np.std(tri_vals)), 2),
            },
        }
        print(
            f"[{ds:12s}] S2V-DQN: {out[ds]['S2V-DQN']['mean_5seed']:.2f} ± {out[ds]['S2V-DQN']['std_5seed']:.2f} ({s2v_time:.2f}s) | "
            f"ToupleGDD: {out[ds]['ToupleGDD']['mean_5seed']:.2f} ± {out[ds]['ToupleGDD']['std_5seed']:.2f} ({tri_time:.2f}s)"
        )

    out_path = ROOT_DIR / "results" / "touplegdd_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
