"""
Train GLIE (Base Paper GNN) and GLIE-GT (Proposed Graph Transformer)
inductively on small synthetic graphs with Monte Carlo IC ground-truth labels.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn

from src.data_loader import (
    assign_weighted_cascade_probs,
    generate_overlap_trap_graphs,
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
    build_glie_gt_lite,
    glie_gt_rr_select,
    graph_to_tensor_data,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
CKPT_DIR = ROOT_DIR / "checkpoints"
RESULTS_DIR = ROOT_DIR / "results"


def _meta_path_for(ckpt_path: Path) -> Path:
    return ckpt_path.with_name(f"{ckpt_path.stem}_meta.json")


def _write_ckpt_meta(ckpt_path: Path, meta: Dict[str, Any]) -> None:
    _meta_path_for(ckpt_path).write_text(json.dumps(meta, indent=2), encoding="utf-8")


def _read_ckpt_meta(ckpt_path: Path) -> Dict[str, Any]:
    mp = _meta_path_for(ckpt_path)
    if mp.exists():
        return json.loads(mp.read_text(encoding="utf-8"))
    return {}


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
        prev_cum_out_deg = None
        prev_recent_act = None
        dormancy_steps = None
        for t, G in enumerate(seq):
            ic = FastICGraph(G)
            n = G.number_of_nodes()
            cur_out_deg = np.array([float(G.out_degree(u)) for u in range(n)], dtype=np.float32)
            # Align training temporal signals symmetrically with inference: compare current window
            # new edges (`recent_act`) against prior window new edges (`prev_recent_act`), plus normalized dormancy.
            if prev_cum_out_deg is None:
                recent_act = cur_out_deg.copy()
                dormancy_steps = np.zeros(n, dtype=np.float32)
            else:
                # Positive net-degree-change proxy: simultaneous additions/removals leave 30.0% (421/1,403) of new-edge node-steps at 0.
                delta_deg = np.maximum(0.0, cur_out_deg - prev_cum_out_deg)
                recent_act = delta_deg.astype(np.float32)
                dormancy_steps = np.where(delta_deg > 0.0, 0.0, dormancy_steps + 1.0).astype(np.float32)

            prev_mask_np = None
            if prev_ref_seeds is not None:
                prev_mask_np = np.zeros(n, dtype=np.float32)
                prev_mask_np[prev_ref_seeds] = 1.0

            g_tensor = graph_to_tensor_data(
                G,
                prev_seed_mask=prev_mask_np,
                prev_out_deg=prev_recent_act,
                device=device,
                recent_out_deg=recent_act,
                dormancy_age=(dormancy_steps / 4.0).astype(np.float32),
            )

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
            prev_cum_out_deg = cur_out_deg
            prev_recent_act = recent_act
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


def _composite_influence_loss(
    preds: torch.Tensor,
    targets: torch.Tensor,
    base_loss_fn: nn.Module,
    spread_weight: float = 1.0,
    rank_weight: float = 0.5,
) -> torch.Tensor:
    """Combine absolute spread regression loss with within-graph pairwise ranking loss."""
    abs_loss = base_loss_fn(preds, targets)
    if preds.shape[0] < 2:
        return spread_weight * abs_loss
    pred_diff = preds.unsqueeze(1) - preds.unsqueeze(0)
    tgt_diff = targets.unsqueeze(1) - targets.unsqueeze(0)
    rank_loss = torch.nn.functional.smooth_l1_loss(pred_diff, tgt_diff, beta=1.5)
    return spread_weight * abs_loss + rank_weight * rank_loss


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
    loss_weights: Tuple[float, float, float] = (1.0, 0.5, 1.0),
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
            loss = _composite_influence_loss(
                preds, targets, loss_fn, spread_weight=loss_weights[0], rank_weight=loss_weights[1]
            )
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
                    loss = _composite_influence_loss(
                        preds, targets_t, loss_fn, spread_weight=loss_weights[0], rank_weight=loss_weights[1]
                    )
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
                loss = loss_weights[2] * _marginal_contrastive_loss(model, c_item, loss_fn)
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


def build_teacher_distillation_dataset(
    graphs: List[nx.DiGraph],
    k_steps: int = 8,
    cand_top_m: int = 12,
    mc_sims: int = 160,
    seed: int = 555,
    device: torch.device | str = "cpu",
) -> Tuple[List[Tuple[GraphTensorData, torch.Tensor, torch.Tensor]], List[Tuple]]:
    """
    Priorities 5 & 6 — Diverse Teacher Marginal-Gain Distillation:
      Builds step-by-step greedy teacher trajectories drawing candidates NOT solely from
      top-degree hubs, but from five complementary structural pools:
        1) Top weighted out-degree hubs
        2) Bridge endpoints (undirected nx.bridges / cross-cluster links)
        3) Low-degree but high 2-hop strategic nodes
        4) Randomly sampled nodes across varying graph sizes
      Returns BOTH:
        - dense (S_{r-1} + {c}, teacher_spread(S_{r-1} + {c})) items
        - explicit marginal contrast pairs (S_{r-1}, a_weak, b_best, delta_a, delta_b)
          teaching Delta(v | S) = sigma(S U {v}) - sigma(S) directly.
    """
    rng = np.random.default_rng(seed)
    distill_items: List[Tuple[GraphTensorData, torch.Tensor, torch.Tensor]] = []
    marginal_pairs: List[Tuple] = []

    for g_idx, G in enumerate(graphs):
        ic = FastICGraph(G)
        n = G.number_of_nodes()
        g_tensor = graph_to_tensor_data(G, device=device)
        out_d = np.array([float(G.out_degree(u)) for u in range(n)], dtype=np.float64)
        w_out = np.array(
            [sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u)) for u in range(n)],
            dtype=np.float64,
        )
        two_hop = g_tensor.static_feats[:, 3].detach().cpu().numpy()

        # Pool 1: Hubs
        hubs = [int(x) for x in np.argsort(-w_out)[: min(12, n)]]
        # Pool 2: Bridge endpoints (true topological cut-edges)
        bridges_set = set()
        for bu, bv in nx.bridges(G.to_undirected()):
            bridges_set.add(int(bu))
            bridges_set.add(int(bv))
        bridge_list = sorted(bridges_set, key=lambda u: float(w_out[u]), reverse=True)[: min(10, len(bridges_set))]
        # Pool 3: Low-degree strategic (out_deg <= median but high 2-hop weighted reachability)
        med_d = float(np.median(out_d))
        low_deg = [u for u in range(n) if out_d[u] <= max(2.0, med_d)]
        low_strat = sorted(low_deg, key=lambda u: float(two_hop[u]), reverse=True)[: min(10, len(low_deg))]
        # Pool 4: Random exploratory nodes
        rand_pool = [int(x) for x in rng.choice(n, size=min(10, n), replace=False)]

        diversified = list(dict.fromkeys(hubs + bridge_list + low_strat + rand_pool))

        selected: List[int] = []
        selected_set = set()
        masks_list, tgts_list = [], []
        b_list, ma_list, mb_list, da_list, db_list, full_list = [], [], [], [], [], []
        cur_teacher_spread = 0.0

        for step in range(min(k_steps, n)):
            avail = [u for u in diversified if u not in selected_set]
            if not avail:
                break
            # Sample mix of top hubs/bridges + low-deg/random to teach marginal overlap distinction
            cands = avail[: min(cand_top_m, len(avail))]
            seed_sets = [selected + [u] for u in cands]
            spreads = paired_spreads(ic, seed_sets, trials=mc_sims, seed=seed + g_idx * 40 + step)
            for u, sp in zip(cands, spreads):
                m = np.zeros(n, dtype=np.float32)
                m[selected + [u]] = 1.0
                masks_list.append(m)
                tgts_list.append(float(sp))

            order = np.argsort(-np.array(spreads, dtype=np.float64))
            best_idx = int(order[0])
            best_u = cands[best_idx]
            best_sp = float(spreads[best_idx])
            if len(order) >= 2 and selected:
                weak_idx = int(order[len(order) // 2])
                weak_u = cands[weak_idx]
                weak_sp = float(spreads[weak_idx])
                if best_sp - weak_sp > 0.25:
                    mb = np.zeros(n, dtype=np.float32)
                    ma = np.zeros(n, dtype=np.float32)
                    mbb = np.zeros(n, dtype=np.float32)
                    mb[selected] = 1.0
                    ma[selected + [weak_u]] = 1.0
                    mbb[selected + [best_u]] = 1.0
                    b_list.append(mb)
                    ma_list.append(ma)
                    mb_list.append(mbb)
                    da_list.append(weak_sp - cur_teacher_spread)
                    db_list.append(best_sp - cur_teacher_spread)
                    full_list.append([cur_teacher_spread, weak_sp, best_sp])

            selected.append(best_u)
            selected_set.add(best_u)
            cur_teacher_spread = best_sp

        if masks_list:
            distill_items.append((
                g_tensor,
                torch.from_numpy(np.stack(masks_list)).to(device),
                torch.tensor(tgts_list, dtype=torch.float32, device=device),
            ))
        if b_list:
            marginal_pairs.append((
                g_tensor,
                torch.from_numpy(np.stack(b_list)).to(device),
                torch.from_numpy(np.stack(ma_list)).to(device),
                torch.from_numpy(np.stack(mb_list)).to(device),
                torch.tensor(da_list, dtype=torch.float32, device=device),
                torch.tensor(db_list, dtype=torch.float32, device=device),
                torch.tensor(full_list, dtype=torch.float32, device=device),
            ))
    return distill_items, marginal_pairs


def train_glie_gt_lite_and_distilled(
    force_retrain: bool = False,
    epochs: int = 35,
    seed: int = 42,
    extra_seeds: Tuple[int, ...] = (42, 123, 456, 789, 999),
) -> Dict[str, Dict]:
    """
    Train GLIE-GT Lite (spread-supervised), Diverse Marginal-Gain Distilled Lite,
    plus 5-seed robustness checkpoints (`glie_gt_lite_s*.pt` and `glie_gt_mem_f_s*.pt`).
    """
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    p_lite = CKPT_DIR / "glie_gt_lite.pt"
    p_dist = CKPT_DIR / "glie_gt_lite_distilled.pt"
    need_main = force_retrain or (not p_lite.exists()) or (not p_dist.exists())
    need_extra = force_retrain or any(not (CKPT_DIR / f"glie_gt_lite_s{s}.pt").exists() for s in extra_seeds)

    if not need_main and not need_extra:
        m_l = build_glie_gt_lite()
        m_l.load_state_dict(torch.load(p_lite, map_location="cpu", weights_only=True))
        saved_meta = _read_ckpt_meta(p_lite)
        dist_meta = _read_ckpt_meta(p_dist)
        return {
            "params": sum(p.numel() for p in m_l.parameters()),
            "lite_ckpt": str(p_lite),
            "distilled_ckpt": str(p_dist),
            "lite_train_sec": saved_meta.get("train_sec"),
            "lite_val_mae": saved_meta.get("best_val_mae"),
            "distilled_train_sec": dist_meta.get("train_sec"),
            "distilled_val_mae": dist_meta.get("best_val_mae"),
            "retrained": False,
        }

    graphs = generate_synthetic_training_graphs(num_graphs=64, min_nodes=55, max_nodes=220, seed=42)
    train_graphs, val_graphs = graphs[:52], graphs[52:]
    train_data = build_synthetic_dataset(train_graphs, samples_per_graph=16, mc_sims=180, seed=101)
    val_data = build_synthetic_dataset(val_graphs, samples_per_graph=16, mc_sims=180, seed=202)
    temp_seqs = generate_synthetic_temporal_sequences(num_sequences=10, num_steps=4, num_nodes=110, seed=303)
    tom_train = build_prospective_tomorrow_dataset(temp_seqs, samples_per_step=10, mc_sims=160, seed=404)
    distill_data, distill_marg = build_teacher_distillation_dataset(train_graphs[:36], k_steps=8, cand_top_m=12, mc_sims=150, seed=555)

    out_meta: Dict[str, Any] = {"retrained": True}
    if need_main:
        torch.manual_seed(seed)
        m_lite = build_glie_gt_lite()
        h_lite = train_single_model("GLIE-GT-Lite", m_lite, train_data, val_data, temporal_seqs=tom_train, epochs=epochs, lr=2e-3, seed=seed)
        torch.save(m_lite.state_dict(), p_lite)
        _write_ckpt_meta(p_lite, {
            "model": "glie_gt_lite",
            "params": sum(p.numel() for p in m_lite.parameters()),
            "train_sec": h_lite["train_time_sec"][0],
            "best_val_mae": h_lite["best_val_mae"][0],
            "epochs": epochs,
            "seed": seed,
        })

        torch.manual_seed(seed)
        m_dist = build_glie_gt_lite()
        h_dist = train_single_model(
            "GLIE-GT-Lite-Distilled", m_dist, distill_data, val_data, marginal_contrast_data=distill_marg, epochs=epochs, lr=2e-3, seed=seed
        )
        torch.save(m_dist.state_dict(), p_dist)
        _write_ckpt_meta(p_dist, {
            "model": "glie_gt_lite_distilled",
            "params": sum(p.numel() for p in m_dist.parameters()),
            "train_sec": h_dist["train_time_sec"][0],
            "best_val_mae": h_dist["best_val_mae"][0],
            "epochs": epochs,
            "seed": seed,
        })
        out_meta.update({
            "params": sum(p.numel() for p in m_lite.parameters()),
            "lite_train_sec": h_lite["train_time_sec"][0],
            "lite_val_mae": h_lite["best_val_mae"][0],
            "distilled_train_sec": h_dist["train_time_sec"][0],
            "distilled_val_mae": h_dist["best_val_mae"][0],
        })

    # 5-seed checkpoints for Lite and Config F robustness verification
    seed_stats = {}
    for s in extra_seeds:
        p_ls = CKPT_DIR / f"glie_gt_lite_s{s}.pt"
        p_fs = CKPT_DIR / f"glie_gt_mem_f_s{s}.pt"
        if force_retrain or not p_ls.exists():
            torch.manual_seed(s)
            ms = build_glie_gt_lite()
            hs = train_single_model(f"Lite-s{s}", ms, distill_data, val_data, marginal_contrast_data=distill_marg, epochs=epochs, lr=2e-3, seed=s)
            torch.save(ms.state_dict(), p_ls)
            seed_stats[f"lite_s{s}"] = hs["best_val_mae"][0]
        if force_retrain or not p_fs.exists():
            torch.manual_seed(s)
            mf = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1, use_learned_decay=True)
            hf = train_single_model(f"MemF-s{s}", mf, train_data, val_data, temporal_seqs=tom_train, epochs=epochs, lr=2e-3, seed=s)
            torch.save(mf.state_dict(), p_fs)
            seed_stats[f"mem_f_s{s}"] = hf["best_val_mae"][0]
    out_meta["multi_seed_val_mae"] = seed_stats
    return out_meta


def train_learned_decay_memory_model(
    force_retrain: bool = False,
    epochs: int = 35,
    seed: int = 42,
) -> Dict:
    """
    Train Config F: GLIE-GT with learned activity-decay gate (`use_learned_decay=True`)
    on evolving high-turnover temporal sequences so stale inactive node memory decays.
    """
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    p_mem = CKPT_DIR / "glie_gt_mem_f.pt"
    if (not force_retrain) and p_mem.exists():
        m_f = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1, use_learned_decay=True)
        saved_meta = _read_ckpt_meta(p_mem)
        return {
            "params": sum(p.numel() for p in m_f.parameters()),
            "train_sec": saved_meta.get("train_sec"),
            "best_val_mae": saved_meta.get("best_val_mae"),
            "ckpt": str(p_mem),
            "retrained": False,
        }

    graphs = generate_synthetic_training_graphs(num_graphs=64, min_nodes=60, max_nodes=200, seed=42)
    train_data = build_synthetic_dataset(graphs[:52], samples_per_graph=16, mc_sims=180, seed=101)
    val_data = build_synthetic_dataset(graphs[52:], samples_per_graph=16, mc_sims=180, seed=202)
    temp_seqs = generate_synthetic_temporal_sequences(num_sequences=14, num_steps=4, num_nodes=110, seed=707)
    tom_train = build_prospective_tomorrow_dataset(temp_seqs, samples_per_step=10, mc_sims=160, seed=808)

    torch.manual_seed(seed)
    m_f = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1, use_learned_decay=True)
    hist = train_single_model("GLIE-GT-MemF", m_f, train_data, val_data, temporal_seqs=tom_train, epochs=epochs, lr=2e-3, seed=seed)
    torch.save(m_f.state_dict(), p_mem)
    mem_res = {
        "model": "glie_gt_mem_f",
        "params": sum(p.numel() for p in m_f.parameters()),
        "train_sec": hist["train_time_sec"][0],
        "best_val_mae": hist["best_val_mae"][0],
        "epochs": epochs,
        "seed": seed,
        "ckpt": str(p_mem),
        "retrained": True,
    }
    _write_ckpt_meta(p_mem, mem_res)
    return mem_res


def run_controlled_5seed_objective_study(
    seeds: Tuple[int, ...] = (42, 123, 456, 789, 999),
    epochs: int = 35,
) -> Dict:
    """
    Controlled 5-seed training objective comparison (Improvement 5):
    Uses IDENTICAL training graphs, examples, epochs, validation split, optimizer, and LR schedule.
    Compares 3 training objectives across 5 seeds:
      1) Same-Graph Only
      2) Next-Period Supervision
      3) Next-Period + Cross-Community Marginal-Gain Supervision
    """
    graphs = generate_synthetic_training_graphs(num_graphs=64, min_nodes=60, max_nodes=180, seed=42)
    tr_static = build_synthetic_dataset(graphs[:50], samples_per_graph=16, mc_sims=160, seed=111)
    va_static = build_synthetic_dataset(graphs[50:], samples_per_graph=16, mc_sims=160, seed=222)

    tseqs_tr = generate_synthetic_temporal_sequences(num_sequences=10, num_steps=4, num_nodes=100, seed=333)
    tseqs_va = generate_synthetic_temporal_sequences(num_sequences=4, num_steps=4, num_nodes=100, seed=444)
    tom_tr = build_prospective_tomorrow_dataset(tseqs_tr, samples_per_step=10, mc_sims=160, seed=555)
    tom_va_seqs = build_prospective_tomorrow_dataset(tseqs_va, samples_per_step=10, mc_sims=160, seed=666)
    tom_va_flat = [(g, m, t) for seq in tom_va_seqs for (_, g, m, t, _) in seq]

    ev_pairs_tr = [(seq[t], seq[t + 1]) for seq in tseqs_tr for t in range(len(seq) - 1)]
    contrast_tr = build_marginal_contrastive_dataset(pairs_per_graph=6, mc_sims=160, seed=777, evolving_pairs=ev_pairs_tr[:18])
    contrast_va = build_marginal_contrastive_dataset(num_graphs=12, pairs_per_graph=6, mc_sims=160, seed=888)

    loss_fn = nn.SmoothL1Loss(beta=2.0)
    arms = ("Same-Graph", "Next-Period", "Next-Period+Marginal")
    results: Dict[str, Dict] = {}

    for arm in arms:
        per_seed = []
        for s in seeds:
            torch.manual_seed(s)
            model = GLIEGraphTransformer(in_dim=6, hidden_dim=64, num_layers=3, num_heads=4, dropout=0.1)
            hist = train_single_model(
                f"5Seed-{arm}-s{s}",
                model,
                tr_static,
                va_static,
                temporal_seqs=None if arm == "Same-Graph" else tom_tr,
                marginal_contrast_data=contrast_tr if arm == "Next-Period+Marginal" else None,
                epochs=epochs,
                lr=2e-3,
                seed=s,
            )
            _, static_mae, _ = evaluate_dataset(model, va_static, loss_fn)
            _, fut_mae, fut_mape = evaluate_dataset(model, tom_va_flat, loss_fn)
            mc_eval = evaluate_marginal_contrast_accuracy(model, contrast_va)
            per_seed.append({
                "seed": s,
                "static_val_mae": round(float(static_mae), 4),
                "future_val_mae": round(float(fut_mae), 4),
                "future_val_mape": round(float(fut_mape), 2),
                "contrast_acc_pct": mc_eval["contrast_accuracy_pct"],
                "marginal_mae": mc_eval["marginal_gain_mae"],
                "train_sec": hist["train_time_sec"][0],
            })
        f_maes = [r["future_val_mae"] for r in per_seed]
        s_maes = [r["static_val_mae"] for r in per_seed]
        c_accs = [r["contrast_acc_pct"] for r in per_seed]
        results[arm] = {
            "per_seed": per_seed,
            "static_mae_mean": round(float(np.mean(s_maes)), 4),
            "static_mae_std": round(float(np.std(s_maes)), 4),
            "future_mae_mean": round(float(np.mean(f_maes)), 4),
            "future_mae_std": round(float(np.std(f_maes)), 4),
            "contrast_acc_mean": round(float(np.mean(c_accs)), 2),
            "contrast_acc_std": round(float(np.std(c_accs)), 2),
        }
    return {
        "protocol": "Controlled identical static/temporal/contrast data, epochs=35, AdamW lr=2e-3",
        "seeds": list(seeds),
        "arms": results,
    }


def _eval_selection_gain_on_traps(
    model: nn.Module,
    val_traps: List[nx.DiGraph],
    k: int = 10,
    eval_trials: int = 200,
    seed: int = 999,
) -> Dict[str, float]:
    """Evaluate downstream RR+Swap selection reach vs Structural-RR+Swap on overlap-trap graphs."""
    from src.rr_native import build_fwd_rev_csr, paired_spread_csr_eval

    model.eval()
    gains: List[float] = []
    sp_neural: List[float] = []
    sp_struct: List[float] = []
    n_unique_in_final = 0
    for gi, G in enumerate(val_traps):
        fwd, rev = build_fwd_rev_csr(G)
        s_nn, _, info_nn = glie_gt_rr_select(
            model, fwd_csr=fwd, rev_csr=rev, k=k,
            neural_k=min(32, max(10, G.number_of_nodes() // 10)),
            two_hop_k=min(24, max(8, G.number_of_nodes() // 15)),
            deg_k=min(10, max(4, G.number_of_nodes() // 30)),
            pr_k=min(10, max(4, G.number_of_nodes() // 30)),
            use_neural=True, fixed_rr=2500, num_threads=4, seed=seed + gi,
            overlap_swap=True, swap_rounds=2, swap_trials=60,
        )
        s_st, _, _ = glie_gt_rr_select(
            None, fwd_csr=fwd, rev_csr=rev, k=k,
            two_hop_k=min(48, max(16, G.number_of_nodes() // 8)),
            deg_k=min(14, max(6, G.number_of_nodes() // 20)),
            pr_k=min(14, max(6, G.number_of_nodes() // 20)),
            use_neural=False, fixed_rr=2500, num_threads=4, seed=seed + gi,
            overlap_swap=True, swap_rounds=2, swap_trials=60,
        )
        mat = paired_spread_csr_eval(fwd, [s_nn, s_st], trials=eval_trials, seed=seed + gi * 31, num_threads=4)
        m_nn = float(mat[0].mean())
        m_st = float(mat[1].mean())
        sp_neural.append(m_nn)
        sp_struct.append(m_st)
        gains.append(m_nn - m_st)
        n_unique_in_final += int(info_nn.get("neural_selected_count", 0))
    return {
        "neural_rr_swap_mean": round(float(np.mean(sp_neural)), 4),
        "structural_rr_swap_mean": round(float(np.mean(sp_struct)), 4),
        "mean_gain_over_structural_swap": round(float(np.mean(gains)), 4),
        "neural_only_selected_total": int(n_unique_in_final),
    }


def _train_one_rr_lite_seed(
    seed: int,
    epochs: int,
    train_data,
    val_data,
    tom_train,
    marg_all,
    trap_val: List[nx.DiGraph],
    save_path: Path,
) -> Dict[str, Any]:
    t0_s = time.perf_counter()
    torch.manual_seed(seed)
    model = build_glie_gt_lite()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.SmoothL1Loss(beta=2.0)

    best_score = -float("inf")
    best_val_mae = float("inf")
    best_sel_meta: Dict[str, float] = {}
    best_state = None
    rng = np.random.default_rng(seed)

    for epoch in range(1, epochs + 1):
        model.train()
        for idx in rng.permutation(len(train_data)):
            g_data, masks, targets = train_data[int(idx)]
            optimizer.zero_grad()
            preds = model(g_data, masks)
            loss = _composite_influence_loss(preds, targets, loss_fn, spread_weight=0.4, rank_weight=0.4)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        for s_idx in rng.permutation(len(tom_train)):
            prev_G = None
            prev_h = None
            for G_t, g_data_t, masks_t, targets_t, ref_mask_t in tom_train[int(s_idx)]:
                g_data_t.prev_node_state = (
                    align_prev_node_states(prev_G, prev_h, G_t, device=g_data_t.src.device)
                    if (prev_h is not None and prev_G is not None)
                    else None
                )
                optimizer.zero_grad()
                preds = model(g_data_t, masks_t)
                loss = _composite_influence_loss(preds, targets_t, loss_fn, spread_weight=0.4, rank_weight=0.4)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
                optimizer.step()
                prev_h = model.extract_node_states(g_data_t, ref_mask_t)
                prev_G = G_t
                g_data_t.prev_node_state = None
        for c_idx in rng.permutation(len(marg_all)):
            optimizer.zero_grad()
            loss = 0.2 * _marginal_contrastive_loss(model, marg_all[int(c_idx)], loss_fn)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
        scheduler.step()

        _, val_mae, _ = evaluate_dataset(model, val_data, loss_fn)
        if val_mae < best_val_mae:
            best_val_mae = val_mae
        if epoch == 7 or epoch % 7 == 0 or epoch == epochs:
            sel_eval = _eval_selection_gain_on_traps(model, trap_val, k=10, eval_trials=200, seed=1400 + seed)
            ckpt_score = sel_eval["neural_rr_swap_mean"] - 0.15 * val_mae
            print(
                f"[GLIE-GT-Lite-RR s={seed}] Ep {epoch:02d}/{epochs} | val_mae={val_mae:.3f} | "
                f"swap_nn={sel_eval['neural_rr_swap_mean']:.2f} vs swap_st={sel_eval['structural_rr_swap_mean']:.2f} "
                f"(gain={sel_eval['mean_gain_over_structural_swap']:+.2f})",
                flush=True,
            )
            if ckpt_score > best_score:
                best_score = ckpt_score
                best_sel_meta = sel_eval
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(model.state_dict(), save_path)
    meta = {
        "model": save_path.stem,
        "params": sum(p.numel() for p in model.parameters()),
        "train_sec": round(time.perf_counter() - t0_s, 2),
        "best_val_mae": round(float(best_val_mae), 4),
        "val_selection_gain_swap": best_sel_meta.get("mean_gain_over_structural_swap"),
        "val_trap_neural_swap": best_sel_meta.get("neural_rr_swap_mean"),
        "val_trap_structural_swap": best_sel_meta.get("structural_rr_swap_mean"),
        "loss_weights": [0.4, 0.4, 0.2],
        "epochs": epochs,
        "seed": seed,
        "ckpt": str(save_path),
        "retrained": True,
    }
    _write_ckpt_meta(save_path, meta)
    return meta


def train_glie_gt_rr_lite(
    force_retrain: bool = False,
    epochs: int = 28,
    seed: int = 42,
    extra_seeds: Tuple[int, ...] = (42, 123, 456, 789, 999),
) -> Dict[str, Any]:
    """
    Train `glie_gt_lite_rr.pt` (`d=32, 2L, 2H`, 24,665 params) AND 5 independent seed
    checkpoints (`glie_gt_lite_rr_s{seed}.pt`) across multi-scale synthetic topologies
    (100-500 nodes, 500-2,000 node community/overlap traps, and 2,000-4,000 node
    large-community validation/training graphs) under L = 0.4*L_spread + 0.4*L_rank + 0.2*L_marginal.
    """
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    p_rr = CKPT_DIR / "glie_gt_lite_rr.pt"
    need_seeds = [s for s in extra_seeds if force_retrain or not (CKPT_DIR / f"glie_gt_lite_rr_s{s}.pt").exists()]
    if (not force_retrain) and p_rr.exists() and not need_seeds:
        m = build_glie_gt_lite()
        saved = _read_ckpt_meta(p_rr)
        return {
            "params": sum(p.numel() for p in m.parameters()),
            "train_sec": saved.get("train_sec"),
            "best_val_mae": saved.get("best_val_mae"),
            "val_selection_gain_swap": saved.get("val_selection_gain_swap"),
            "per_seed_meta": saved.get("per_seed_meta", {}),
            "ckpt": str(p_rr),
            "retrained": False,
        }

    # Multi-scale synthetic training & disjoint validation (100..500, 500..2,000, 2,000..4,000)
    g_small = generate_synthetic_training_graphs(num_graphs=48, min_nodes=100, max_nodes=480, seed=77, extended_families=True)
    g_med = generate_overlap_trap_graphs(num_graphs=12, min_nodes=500, max_nodes=1800, seed=911, num_communities=6)
    g_large = generate_overlap_trap_graphs(num_graphs=4, min_nodes=2000, max_nodes=3800, seed=921, num_communities=8)
    trap_val = generate_overlap_trap_graphs(num_graphs=6, min_nodes=500, max_nodes=1600, seed=955, num_communities=6)

    train_graphs = g_small[:38] + g_med + g_large[:3]
    val_graphs = g_small[38:] + g_large[3:]

    train_data = build_synthetic_dataset(train_graphs, samples_per_graph=12, mc_sims=140, seed=107)
    val_data = build_synthetic_dataset(val_graphs, samples_per_graph=12, mc_sims=140, seed=207)
    temp_seqs = generate_synthetic_temporal_sequences(num_sequences=10, num_steps=4, num_nodes=140, seed=307)
    tom_train = build_prospective_tomorrow_dataset(temp_seqs, samples_per_step=8, mc_sims=140, seed=407)
    _, distill_marg = build_teacher_distillation_dataset(g_small[:24] + g_med[:4], k_steps=10, cand_top_m=12, mc_sims=120, seed=557)
    contrast_extra = build_marginal_contrastive_dataset(num_graphs=24, pairs_per_graph=6, mc_sims=140, seed=657)
    marg_all = distill_marg + contrast_extra

    per_seed_meta: Dict[str, Dict[str, Any]] = {}
    for s in extra_seeds:
        p_s = CKPT_DIR / f"glie_gt_lite_rr_s{s}.pt"
        if force_retrain or not p_s.exists():
            sm = _train_one_rr_lite_seed(s, epochs, train_data, val_data, tom_train, marg_all, trap_val, p_s)
            per_seed_meta[str(s)] = sm
        else:
            per_seed_meta[str(s)] = _read_ckpt_meta(p_s)

    # Primary checkpoint uses seed=42 weights & records aggregate multi-scale metadata
    p_primary = CKPT_DIR / f"glie_gt_lite_rr_s{seed}.pt"
    if p_primary.exists():
        import shutil
        shutil.copy2(p_primary, p_rr)
    primary_meta = per_seed_meta.get(str(seed), {})
    meta = {
        **primary_meta,
        "model": "glie_gt_lite_rr",
        "ckpt": str(p_rr),
        "train_graph_count": len(train_graphs),
        "val_graph_count": len(val_graphs),
        "val_trap_count": len(trap_val),
        "scale_bands": ["100-480", "500-1800", "2000-3800"],
        "per_seed_meta": {
            k: {
                "train_sec": v.get("train_sec"),
                "best_val_mae": v.get("best_val_mae"),
                "val_selection_gain_swap": v.get("val_selection_gain_swap"),
            }
            for k, v in per_seed_meta.items()
        },
        "retrained": True,
    }
    _write_ckpt_meta(p_rr, meta)
    return meta


if __name__ == "__main__":
    main()
