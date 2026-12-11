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

from src.data_loader import (
    generate_synthetic_temporal_sequences,
    generate_synthetic_training_graphs,
)
from src.ic_simulator import FastICGraph
from src.models import (
    GLIEEstimator,
    GLIEGraphTransformer,
    GNNRanker,
    GraphTensorData,
    align_prev_node_states,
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
    device: torch.device | str = "cpu",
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
            g_tensor = graph_to_tensor_data(G, prev_seed_mask=prev_seed, prev_out_deg=prev_deg, device=device)
        else:
            g_tensor = graph_to_tensor_data(G, device=device)

        # Weighted out-degree probabilities for biased sampling of informative seed sets
        w_out = np.array(
            [sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u)) for u in range(n)],
            dtype=np.float64,
        )
        prob_bias = (w_out + 1e-3) / np.sum(w_out + 1e-3)

        masks = np.zeros((samples_per_graph, n), dtype=np.float32)
        targets = np.zeros(samples_per_graph, dtype=np.float32)

        for s_idx in range(samples_per_graph):
            if s_idx < 4:
                # Single-seed samples improve initial CELF heap ordering
                k = 1
            else:
                k = int(rng.integers(2, min(21, max(3, n // 4)) + 1))
            if s_idx % 2 == 0:
                chosen = rng.choice(n, size=k, replace=False, p=prob_bias)
            else:
                chosen = rng.choice(n, size=k, replace=False)
            masks[s_idx, chosen] = 1.0
            targets[s_idx] = ic.estimate_spread(chosen, mc_sims=mc_sims, seed=seed + g_idx * 100 + s_idx)

        dataset.append((g_tensor, torch.from_numpy(masks).to(device), torch.from_numpy(targets).to(device)))

    return dataset


def build_temporal_sequence_dataset(
    sequences: List[List[nx.DiGraph]],
    samples_per_step: int = 12,
    mc_sims: int = 200,
    seed: int = 303,
    device: torch.device | str = "cpu",
) -> List[List[Tuple[nx.DiGraph, GraphTensorData, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """
    Build supervised temporal sequence batches:
    Each step yields (G_t, GraphTensorData, masks [S, N], targets [S], ref_seed_mask [1, N]).
    """
    rng = np.random.default_rng(seed)
    seq_dataset = []
    for seq_idx, seq in enumerate(sequences):
        step_items = []
        prev_ref_seeds = None
        prev_out_deg = None
        for t, G in enumerate(seq):
            ic = FastICGraph(G)
            n = G.number_of_nodes()
            cur_out_deg = np.array([float(G.out_degree(u)) for u in range(n)], dtype=np.float32)

            prev_mask_np = None
            if prev_ref_seeds is not None:
                prev_mask_np = np.zeros(n, dtype=np.float32)
                prev_mask_np[prev_ref_seeds] = 1.0

            g_tensor = graph_to_tensor_data(G, prev_seed_mask=prev_mask_np, prev_out_deg=prev_out_deg, device=device)

            w_out = np.array(
                [sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u)) for u in range(n)],
                dtype=np.float64,
            )
            prob_bias = (w_out + 1e-3) / np.sum(w_out + 1e-3)

            masks = np.zeros((samples_per_step, n), dtype=np.float32)
            targets = np.zeros(samples_per_step, dtype=np.float32)
            for s_idx in range(samples_per_step):
                k = 1 if s_idx < 3 else int(rng.integers(2, min(18, max(3, n // 5)) + 1))
                chosen = rng.choice(n, size=k, replace=False, p=prob_bias if s_idx % 2 == 0 else None)
                masks[s_idx, chosen] = 1.0
                targets[s_idx] = ic.estimate_spread(
                    chosen, mc_sims=mc_sims, seed=seed + seq_idx * 500 + t * 50 + s_idx
                )

            ref_seeds = np.argsort(-w_out)[: min(10, n)].tolist()
            ref_mask = torch.zeros((1, n), dtype=torch.float32, device=device)
            ref_mask[0, ref_seeds] = 1.0

            step_items.append((G, g_tensor, torch.from_numpy(masks).to(device), torch.from_numpy(targets).to(device), ref_mask))
            prev_ref_seeds = ref_seeds
            prev_out_deg = cur_out_deg
        seq_dataset.append(step_items)
    return seq_dataset


def _composite_influence_loss(preds: torch.Tensor, targets: torch.Tensor, base_loss_fn: nn.Module) -> torch.Tensor:
    """Combine absolute spread regression loss with within-graph pairwise ranking loss."""
    abs_loss = base_loss_fn(preds, targets)
    if preds.shape[0] < 2:
        return abs_loss
    pred_diff = preds.unsqueeze(1) - preds.unsqueeze(0)
    tgt_diff = targets.unsqueeze(1) - targets.unsqueeze(0)
    rank_loss = torch.nn.functional.smooth_l1_loss(pred_diff, tgt_diff, beta=1.5)
    return abs_loss + 0.5 * rank_loss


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
    temporal_seqs: List[List[Tuple[nx.DiGraph, GraphTensorData, torch.Tensor, torch.Tensor, torch.Tensor]]] | None = None,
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
            loss = _composite_influence_loss(preds, targets, loss_fn)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()

            running_loss += float(loss.item()) * targets.shape[0]
            count += targets.shape[0]

        if temporal_seqs:
            seq_order = rng.permutation(len(temporal_seqs))
            for s_idx in seq_order:
                prev_G = None
                prev_h = None
                for G_t, g_data_t, masks_t, targets_t, ref_mask_t in temporal_seqs[int(s_idx)]:
                    if hasattr(model, "extract_node_states") and prev_h is not None and prev_G is not None:
                        g_data_t.prev_node_state = align_prev_node_states(
                            prev_G, prev_h, G_t, device=g_data_t.src.device
                        )
                    else:
                        g_data_t.prev_node_state = None
                    optimizer.zero_grad()
                    preds = model(g_data_t, masks_t)
                    loss = _composite_influence_loss(preds, targets_t, loss_fn)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                    optimizer.step()

                    running_loss += float(loss.item()) * targets_t.shape[0]
                    count += targets_t.shape[0]
                    if hasattr(model, "extract_node_states"):
                        prev_h = model.extract_node_states(g_data_t, ref_mask_t)
                    prev_G = G_t
                    g_data_t.prev_node_state = None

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


def train_gnn_ranker(
    graphs: List[nx.DiGraph],
    val_graphs: List[nx.DiGraph],
    mc_sims: int = 100,
    epochs: int = 45,
    seed: int = 42,
) -> GNNRanker:
    """Train the single-pass GNNRanker baseline on per-node 1-seed IC spread labels."""
    rng = np.random.default_rng(seed)

    def _build_node_targets(g_list: List[nx.DiGraph], s_off: int) -> List[Tuple[GraphTensorData, torch.Tensor, torch.Tensor]]:
        out = []
        for idx, G in enumerate(g_list):
            ic = FastICGraph(G)
            g_data = graph_to_tensor_data(G)
            n = G.number_of_nodes()
            # Sample up to 24 representative nodes per graph for fast 1-seed supervision
            cands = g_data.candidate_pool[: min(12, n)]
            rand_nodes = rng.choice(n, size=min(12, n), replace=False).tolist()
            eval_nodes = list(dict.fromkeys(cands + rand_nodes))
            tgts = torch.tensor(
                [ic.estimate_spread([u], mc_sims=mc_sims, seed=s_off + idx * 100 + u) for u in eval_nodes],
                dtype=torch.float32,
            )
            out.append((g_data, torch.tensor(eval_nodes, dtype=torch.long), tgts))
        return out

    tr_items = _build_node_targets(graphs, 500)
    va_items = _build_node_targets(val_graphs, 900)

    torch.manual_seed(seed)
    model = GNNRanker(in_dim=5, hidden_dim=64, num_layers=3)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=1.5)

    best_mae = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for g_data, idxs, tgts in tr_items:
            opt.zero_grad()
            preds = model(g_data)[idxs]
            loss = _composite_influence_loss(preds, tgts, loss_fn)
            loss.backward()
            opt.step()

        model.eval()
        abs_err, cnt = 0.0, 0
        with torch.no_grad():
            for g_data, idxs, tgts in va_items:
                preds = model(g_data)[idxs]
                abs_err += float(torch.abs(preds - tgts).sum().item())
                cnt += tgts.shape[0]
        val_mae = abs_err / max(1, cnt)
        if val_mae < best_mae:
            best_mae = val_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"[GNN-Rank] Best 1-seed val MAE: {best_mae:.4f}")
    return model


def main() -> None:
    import sys
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[train] Generating synthetic graphs (BA, Powerlaw-Cluster, Directed-Hub, Community-SBM)...")
    graphs = generate_synthetic_training_graphs(num_graphs=88, min_nodes=60, max_nodes=240, seed=42)
    train_graphs = graphs[:72]
    val_graphs = graphs[72:]

    if "--ranker-only" in sys.argv:
        gnn_rank = train_gnn_ranker(train_graphs, val_graphs, mc_sims=100, epochs=45, seed=42)
        torch.save(gnn_rank.state_dict(), CKPT_DIR / "gnn_rank.pt")
        print(f"[train] Saved {CKPT_DIR / 'gnn_rank.pt'}")
        return

    print("[train] Simulating ground-truth Independent Cascade labels (mc_sims=200)...")
    t_data0 = time.perf_counter()
    train_data = build_synthetic_dataset(train_graphs, samples_per_graph=20, mc_sims=200, seed=101)
    val_data = build_synthetic_dataset(val_graphs, samples_per_graph=20, mc_sims=200, seed=202)
    temp_seqs = generate_synthetic_temporal_sequences(num_sequences=12, num_steps=4, num_nodes=120, seed=303)
    temp_train_data = build_temporal_sequence_dataset(temp_seqs, samples_per_step=10, mc_sims=200, seed=404)
    print(f"[train] Dataset built in {time.perf_counter() - t_data0:.2f}s "
          f"({len(train_data)*20} static + {len(temp_train_data)*40} temporal train, {len(val_data)*20} val samples)")

    torch.manual_seed(42)
    glie = GLIEEstimator(in_dim=6, hidden_dim=64, num_layers=3)
    glie_gt = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1)

    print("\n[train] Training Base Model: GLIE ...")
    hist_glie = train_single_model("GLIE", glie, train_data, val_data, epochs=45, lr=2e-3, seed=42)
    torch.save(glie.state_dict(), CKPT_DIR / "glie.pt")

    print("\n[train] Training Proposed Model: GLIE-GT (Graph Transformer + Temporal H_{t-1}->H_t) ...")
    hist_gt = train_single_model(
        "GLIE-GT", glie_gt, train_data, val_data, temporal_seqs=temp_train_data, epochs=45, lr=2e-3, seed=42
    )
    torch.save(glie_gt.state_dict(), CKPT_DIR / "glie_gt.pt")

    print("\n[train] Training Single-Pass Baseline: GNN-Rank ...")
    gnn_rank = train_gnn_ranker(train_graphs, val_graphs, mc_sims=100, epochs=45, seed=42)
    torch.save(gnn_rank.state_dict(), CKPT_DIR / "gnn_rank.pt")

    summary = {
        "train_graphs": len(train_graphs),
        "val_graphs": len(val_graphs),
        "samples_per_graph": 20,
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
