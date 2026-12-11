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
    assign_weighted_cascade_probs,
    generate_synthetic_temporal_sequences,
    generate_synthetic_training_graphs,
    relabel_contiguous,
)
from src.ic_simulator import FastICGraph
from src.live_edges import paired_spreads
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


def build_prospective_tomorrow_dataset(
    sequences: List[List[nx.DiGraph]],
    samples_per_step: int = 12,
    mc_sims: int = 200,
    seed: int = 404,
    device: torch.device | str = "cpu",
) -> List[List[Tuple[nx.DiGraph, GraphTensorData, torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """
    Prospective tomorrow-target supervision (Change 2):
    At each transition (G_t -> G_{t+1}), the model receives ONLY yesterday/today's graph G_t
    (plus prior seed/degree/state from G_{t-1}), while ground-truth spread targets are
    simulated strictly on tomorrow's graph G_{t+1} (seen only during offline training).
    """
    rng = np.random.default_rng(seed)
    seq_dataset = []
    for seq_idx, seq in enumerate(sequences):
        if len(seq) < 2:
            continue
        step_items = []
        prev_ref_seeds = None
        prev_out_deg = None
        for t in range(len(seq) - 1):
            G_today = seq[t]
            G_tomorrow = seq[t + 1]
            ic_tomorrow = FastICGraph(G_tomorrow)
            n = G_today.number_of_nodes()
            cur_out_deg = np.array([float(G_today.out_degree(u)) for u in range(n)], dtype=np.float32)

            prev_mask_np = None
            if prev_ref_seeds is not None:
                prev_mask_np = np.zeros(n, dtype=np.float32)
                prev_mask_np[prev_ref_seeds] = 1.0

            # Input features NEVER see G_tomorrow
            g_tensor = graph_to_tensor_data(
                G_today, prev_seed_mask=prev_mask_np, prev_out_deg=prev_out_deg, device=device
            )

            w_out = np.array(
                [sum(float(G_today[u][v].get("weight", 0.1)) for v in G_today.successors(u)) for u in range(n)],
                dtype=np.float64,
            )
            prob_bias = (w_out + 1e-3) / np.sum(w_out + 1e-3)

            gid_today_to_tom = {}
            tom_gid_to_idx = {G_tomorrow.nodes[v].get("global_id", v): v for v in G_tomorrow.nodes()}
            for lu in range(n):
                gid = G_today.nodes[lu].get("global_id", lu)
                if gid in tom_gid_to_idx:
                    gid_today_to_tom[lu] = tom_gid_to_idx[gid]

            masks = np.zeros((samples_per_step, n), dtype=np.float32)
            targets = np.zeros(samples_per_step, dtype=np.float32)
            for s_idx in range(samples_per_step):
                k = 1 if s_idx < 3 else int(rng.integers(2, min(18, max(3, n // 5)) + 1))
                chosen = rng.choice(n, size=k, replace=False, p=prob_bias if s_idx % 2 == 0 else None)
                masks[s_idx, chosen] = 1.0
                tom_seeds = [gid_today_to_tom[int(u)] for u in chosen if int(u) in gid_today_to_tom]
                if tom_seeds:
                    targets[s_idx] = ic_tomorrow.estimate_spread(
                        tom_seeds, mc_sims=mc_sims, seed=seed + seq_idx * 500 + t * 50 + s_idx
                    )
                else:
                    targets[s_idx] = float(len(chosen))

            ref_seeds = np.argsort(-w_out)[: min(10, n)].tolist()
            ref_mask = torch.zeros((1, n), dtype=torch.float32, device=device)
            ref_mask[0, ref_seeds] = 1.0

            step_items.append((G_today, g_tensor, torch.from_numpy(masks).to(device), torch.from_numpy(targets).to(device), ref_mask))
            prev_ref_seeds = ref_seeds
            prev_out_deg = cur_out_deg
        seq_dataset.append(step_items)
    return seq_dataset


def build_marginal_contrastive_dataset(
    num_graphs: int = 36,
    min_nodes: int = 75,
    max_nodes: int = 165,
    pairs_per_graph: int = 10,
    mc_sims: int = 200,
    seed: int = 606,
    device: torch.device | str = "cpu",
    evolving_pairs: List[Tuple[nx.DiGraph, nx.DiGraph]] | None = None,
) -> List[Tuple[GraphTensorData, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """
    Generate offline Class-A vs Class-B contrastive marginal-gain examples (Change 3):
    For an initial seed set S_base already covering Class A, compare a redundant candidate a_2
    in Class A against an orthogonal candidate b_1 in Class B using shared live-edge worlds.
    Returns tuples: (g_data, base_masks, masks_a, masks_b, delta_a, delta_b, full_targets).
    """
    rng = np.random.default_rng(seed)
    items = []

    graph_pairs: List[Tuple[nx.DiGraph, nx.DiGraph, Dict[int, int]]] = []
    if evolving_pairs is not None:
        for G_in, G_eval in evolving_pairs:
            comms = {u: int(G_in.nodes[u].get("community", u % 3)) for u in range(G_in.number_of_nodes())}
            graph_pairs.append((G_in, G_eval, comms))
    else:
        for i in range(num_graphs):
            n = int(rng.integers(min_nodes, max_nodes + 1))
            c_sizes = [n // 3, n // 3, n - 2 * (n // 3)]
            p_in = float(rng.uniform(0.11, 0.22))
            p_out = float(rng.uniform(0.004, 0.015))
            probs = [[p_in if r == c else p_out for c in range(3)] for r in range(3)]
            undir = nx.stochastic_block_model(c_sizes, probs, seed=int(seed + i))
            G = nx.DiGraph()
            G.add_nodes_from(range(n))
            for u, v in undir.edges():
                r = rng.random()
                if r < 0.42:
                    G.add_edge(int(u), int(v))
                elif r < 0.84:
                    G.add_edge(int(v), int(u))
                else:
                    G.add_edge(int(u), int(v))
                    G.add_edge(int(v), int(u))
            G = relabel_contiguous(G)
            assign_weighted_cascade_probs(G)
            comms = {}
            offset = 0
            for cid, sz in enumerate(c_sizes):
                for u in range(offset, offset + sz):
                    comms[u] = cid
                offset += sz
            graph_pairs.append((G, G, comms))

    for g_idx, (G_in, G_eval, comms) in enumerate(graph_pairs):
        n = G_in.number_of_nodes()
        g_tensor = graph_to_tensor_data(G_in, device=device)
        ic_eval = FastICGraph(G_eval)

        # Group nodes by community ordered by weighted out-degree in observable graph
        w_out = np.array([sum(float(G_in[u][v].get("weight", 0.1)) for v in G_in.successors(u)) for u in range(n)])
        by_comm: Dict[int, List[int]] = {}
        for u in range(n):
            by_comm.setdefault(comms.get(u, 0), []).append(u)
        for cid in by_comm:
            by_comm[cid].sort(key=lambda u: float(w_out[u]), reverse=True)
        cids = [c for c, mems in by_comm.items() if len(mems) >= 4]
        if len(cids) < 2:
            continue

        gid_in_to_eval = {}
        eval_gid_to_idx = {G_eval.nodes[v].get("global_id", v): v for v in G_eval.nodes()}
        for lu in range(n):
            gid = G_in.nodes[lu].get("global_id", lu)
            if gid in eval_gid_to_idx:
                gid_in_to_eval[lu] = eval_gid_to_idx[gid]

        base_list, a_list, b_list, da_list, db_list, base_tgts, full_tgts = [], [], [], [], [], [], []
        for p_idx in range(pairs_per_graph):
            c_a, c_b = rng.choice(cids, size=2, replace=False)
            pool_a = by_comm[int(c_a)][: min(10, len(by_comm[int(c_a)]))]
            pool_b = by_comm[int(c_b)][: min(10, len(by_comm[int(c_b)]))]
            # Base already contains top 1..3 hubs from Class A
            k_base = 1 if p_idx < pairs_per_graph // 2 else int(rng.integers(2, min(4, len(pool_a) - 1) + 1))
            s_base = [int(pool_a[0])]
            rem_a = pool_a[1:]
            if k_base > 1 and len(rem_a) > 1:
                extra_a = rng.choice(rem_a[:-1], size=min(k_base - 1, len(rem_a) - 1), replace=False).tolist()
                s_base.extend([int(x) for x in extra_a])
            avail_a = [u for u in pool_a if u not in s_base]
            if not avail_a:
                continue
            a_2 = int(avail_a[int(rng.integers(0, min(3, len(avail_a))))])
            b_1 = int(pool_b[int(rng.integers(0, min(4, len(pool_b))))])

            sb_eval = [gid_in_to_eval[u] for u in s_base if u in gid_in_to_eval]
            sa_eval = [gid_in_to_eval[u] for u in (s_base + [a_2]) if u in gid_in_to_eval]
            sbb_eval = [gid_in_to_eval[u] for u in (s_base + [b_1]) if u in gid_in_to_eval]
            sp_base, sp_a, sp_b = paired_spreads(
                ic_eval, [sb_eval, sa_eval, sbb_eval], trials=mc_sims, seed=seed + g_idx * 97 + p_idx
            )
            mb = np.zeros(n, dtype=np.float32)
            ma = np.zeros(n, dtype=np.float32)
            mbb = np.zeros(n, dtype=np.float32)
            mb[s_base] = 1.0
            ma[s_base + [a_2]] = 1.0
            mbb[s_base + [b_1]] = 1.0
            base_list.append(mb)
            a_list.append(ma)
            b_list.append(mbb)
            da_list.append(float(sp_a - sp_base))
            db_list.append(float(sp_b - sp_base))
            base_tgts.append(float(sp_base))
            full_tgts.append([float(sp_base), float(sp_a), float(sp_b)])

        if base_list:
            items.append((
                g_tensor,
                torch.from_numpy(np.stack(base_list)).to(device),
                torch.from_numpy(np.stack(a_list)).to(device),
                torch.from_numpy(np.stack(b_list)).to(device),
                torch.tensor(da_list, dtype=torch.float32, device=device),
                torch.tensor(db_list, dtype=torch.float32, device=device),
                torch.tensor(full_tgts, dtype=torch.float32, device=device),
            ))
    return items


def _marginal_contrastive_loss(
    model: nn.Module,
    contrast_item: Tuple[GraphTensorData, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    loss_fn: nn.Module,
) -> torch.Tensor:
    g_data, m_base, m_a, m_b, delta_a, delta_b, full_tgts = contrast_item
    p_base = model(g_data, m_base)
    p_a = model(g_data, m_a)
    p_b = model(g_data, m_b)
    pred_da = p_a - p_base
    pred_db = p_b - p_base
    # Marginal gain regression + explicit Class-B vs Class-A contrast
    l_marg = loss_fn(pred_da, delta_a) + loss_fn(pred_db, delta_b)
    l_diff = torch.nn.functional.smooth_l1_loss(pred_db - pred_da, delta_b - delta_a, beta=1.0)
    l_abs = loss_fn(torch.stack([p_base, p_a, p_b], dim=1), full_tgts)
    return l_marg + l_diff + 0.5 * l_abs


def evaluate_marginal_contrast_accuracy(model: nn.Module, contrast_items: List[Tuple]) -> Dict[str, float]:
    """Fraction of held-out Class-A vs Class-B pairs where the model assigns strictly higher marginal gain to Class B."""
    model.eval()
    correct = 0
    total = 0
    mae_marg = 0.0
    with torch.no_grad():
        for g_data, m_base, m_a, m_b, delta_a, delta_b, _ in contrast_items:
            p_base = model(g_data, m_base)
            pred_da = model(g_data, m_a) - p_base
            pred_db = model(g_data, m_b) - p_base
            true_pref_b = delta_b > delta_a
            pred_pref_b = pred_db > pred_da
            # Only test non-trivial pairs where Class B adds strictly more than redundant Class A
            mask = (delta_b - delta_a) > 0.5
            if int(mask.sum().item()) > 0:
                correct += int((pred_pref_b[mask] == true_pref_b[mask]).sum().item())
                total += int(mask.sum().item())
            mae_marg += float((torch.abs(pred_da - delta_a) + torch.abs(pred_db - delta_b)).sum().item())
    n_pairs = sum(int(x[4].shape[0]) for x in contrast_items)
    return {
        "contrast_accuracy_pct": round(100.0 * correct / max(1, total), 2),
        "marginal_gain_mae": round(mae_marg / max(1, 2 * n_pairs), 4),
        "num_contrast_pairs": total,
    }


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
    marginal_contrast_data: List[Tuple] | None = None,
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

        if marginal_contrast_data:
            c_order = rng.permutation(len(marginal_contrast_data))
            for c_idx in c_order:
                c_item = marginal_contrast_data[int(c_idx)]
                optimizer.zero_grad()
                loss = _marginal_contrastive_loss(model, c_item, loss_fn)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                n_c = int(c_item[4].shape[0])
                running_loss += float(loss.item()) * n_c
                count += n_c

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
