"""
Train GLIE (Base Paper GNN) and GLIE-GT (Proposed Graph Transformer)
inductively on small synthetic graphs with Monte Carlo IC ground-truth labels.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn

from src.data_loader import generate_synthetic_training_graphs
from src.ic_simulator import FastICGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    GraphTensorData,
    graph_to_tensor_data,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"


def build_synthetic_dataset(
    graphs: List[nx.DiGraph],
    samples_per_graph: int = 16,
    mc_sims: int = 200,
    seed: int = 42,
) -> List[Tuple[GraphTensorData, torch.Tensor, torch.Tensor]]:
    """
    For each graph, generate (seed_masks [S, N], true_spreads [S]) using FastICGraph.
    Includes occasional synthetic temporal context so temporal input weights train cleanly.
    """
    rng = np.random.default_rng(seed)
    dataset: List[Tuple[GraphTensorData, torch.Tensor, torch.Tensor]] = []

    for g_idx, G in enumerate(graphs):
        ic = FastICGraph(G)
        n = G.number_of_nodes()
        out_deg = np.array([float(G.out_degree(u)) for u in range(n)], dtype=np.float32)

        # Mix static (0 temporal) and simulated temporal-context graphs
        if g_idx % 3 == 0:
            prev_seed = np.zeros(n, dtype=np.float32)
            prev_seed[rng.choice(n, size=min(8, n), replace=False)] = 1.0
            prev_deg = np.maximum(0.0, out_deg + rng.normal(0.0, 1.5, size=n)).astype(np.float32)
            g_tensor = graph_to_tensor_data(G, prev_seed_mask=prev_seed, prev_out_deg=prev_deg)
        else:
            g_tensor = graph_to_tensor_data(G)

        # Weighted out-degree probabilities for biased sampling of informative seed sets
        w_out = np.array(
            [sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u)) for u in range(n)],
            dtype=np.float64,
        )
        prob_bias = (w_out + 1e-3) / np.sum(w_out + 1e-3)

        masks = np.zeros((samples_per_graph, n), dtype=np.float32)
        targets = np.zeros(samples_per_graph, dtype=np.float32)

        for s_idx in range(samples_per_graph):
            k = int(rng.integers(1, min(16, max(2, n // 5)) + 1))
            if s_idx % 2 == 0:
                chosen = rng.choice(n, size=k, replace=False, p=prob_bias)
            else:
                chosen = rng.choice(n, size=k, replace=False)
            masks[s_idx, chosen] = 1.0
            targets[s_idx] = ic.estimate_spread(chosen, mc_sims=mc_sims, seed=seed + g_idx * 100 + s_idx)

        dataset.append((g_tensor, torch.from_numpy(masks), torch.from_numpy(targets)))

    return dataset


def evaluate_dataset(
    model: nn.Module,
    dataset: List[Tuple[GraphTensorData, torch.Tensor, torch.Tensor]],
    loss_fn: nn.Module,
) -> Tuple[float, float, float]:
    """Return (avg_loss, mae, relative_error_pct) on a dataset split."""
    model.eval()
    total_loss = 0.0
    abs_err = 0.0
    rel_err = 0.0
    total_samples = 0

    with torch.no_grad():
        for g_data, masks, targets in dataset:
            preds = model(g_data, masks)
            loss = loss_fn(preds, targets)
            n_s = targets.shape[0]
            total_loss += float(loss.item()) * n_s
            abs_err += float(torch.abs(preds - targets).sum().item())
            rel_err += float((torch.abs(preds - targets) / torch.clamp(targets, min=1.0)).sum().item())
            total_samples += n_s

    return (
        total_loss / max(1, total_samples),
        abs_err / max(1, total_samples),
        100.0 * rel_err / max(1, total_samples),
    )


def train_single_model(
    name: str,
    model: nn.Module,
    train_data: List[Tuple[GraphTensorData, torch.Tensor, torch.Tensor]],
    val_data: List[Tuple[GraphTensorData, torch.Tensor, torch.Tensor]],
    epochs: int = 45,
    lr: float = 2e-3,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """Train an influence estimation model and track train/val metrics."""
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=2.0)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_mae": [],
        "val_mape": [],
    }

    best_val_mae = float("inf")
    best_state = None
    t0 = time.perf_counter()

    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_data))
        running_loss = 0.0
        count = 0

        for idx in order:
            g_data, masks, targets = train_data[int(idx)]
            optimizer.zero_grad()
            preds = model(g_data, masks)
            loss = loss_fn(preds, targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * targets.shape[0]
            count += targets.shape[0]

        scheduler.step()
        train_loss = running_loss / max(1, count)
        val_loss, val_mae, val_mape = evaluate_dataset(model, val_data, loss_fn)

        history["train_loss"].append(round(train_loss, 4))
        history["val_loss"].append(round(val_loss, 4))
        history["val_mae"].append(round(val_mae, 4))
        history["val_mape"].append(round(val_mape, 2))

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(
                f"[{name}] Epoch {epoch:02d}/{epochs} | "
                f"train_loss={train_loss:.3f} | val_mae={val_mae:.3f} | val_mape={val_mape:.1f}%"
            )

    if best_state is not None:
        model.load_state_dict(best_state)
    history["train_time_sec"] = [round(time.perf_counter() - t0, 2)]
    history["best_val_mae"] = [round(best_val_mae, 4)]
    return history


def main() -> None:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[train] Generating synthetic graphs (BA, Powerlaw-Cluster, ER)...")
    graphs = generate_synthetic_training_graphs(num_graphs=40, min_nodes=60, max_nodes=180, seed=42)
    train_graphs = graphs[:32]
    val_graphs = graphs[32:]

    print("[train] Simulating ground-truth Independent Cascade labels (mc_sims=200)...")
    t_data0 = time.perf_counter()
    train_data = build_synthetic_dataset(train_graphs, samples_per_graph=16, mc_sims=200, seed=101)
    val_data = build_synthetic_dataset(val_graphs, samples_per_graph=16, mc_sims=200, seed=202)
    print(f"[train] Dataset built in {time.perf_counter() - t_data0:.2f}s "
          f"({len(train_data)*16} train, {len(val_data)*16} val samples)")

    torch.manual_seed(42)
    glie = GLIEEstimator(in_dim=6, hidden_dim=64, num_layers=3)
    glie_gt = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1)

    print("\n[train] Training Base Model: GLIE ...")
    hist_glie = train_single_model("GLIE", glie, train_data, val_data, epochs=45, lr=2e-3, seed=42)
    torch.save(glie.state_dict(), CKPT_DIR / "glie.pt")

    print("\n[train] Training Proposed Model: GLIE-GT (Graph Transformer) ...")
    hist_gt = train_single_model("GLIE-GT", glie_gt, train_data, val_data, epochs=45, lr=2e-3, seed=42)
    torch.save(glie_gt.state_dict(), CKPT_DIR / "glie_gt.pt")

    summary = {
        "train_graphs": len(train_graphs),
        "val_graphs": len(val_graphs),
        "samples_per_graph": 16,
        "mc_sims": 200,
        "glie_params": sum(p.numel() for p in glie.parameters()),
        "glie_gt_params": sum(p.numel() for p in glie_gt.parameters()),
        "GLIE": hist_glie,
        "GLIE-GT": hist_gt,
    }
    with open(RESULTS_DIR / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[train] Checkpoints saved to {CKPT_DIR}")
    print(f"[train] GLIE best val MAE: {hist_glie['best_val_mae'][0]:.4f} | "
          f"GLIE-GT best val MAE: {hist_gt['best_val_mae'][0]:.4f}")


if __name__ == "__main__":
    main()
