"""
PyTorch implementations of:
1. GLIE (Base Paper: Panagopoulos et al., ASONAM 2023) - GNN upper-bound influence estimator
2. GLIE-GT (Proposed Extension) - Sparse Multi-Head Graph Transformer Attention + Temporal Context
3. Fast batched neural CELF / greedy seed selection using trained estimators.
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GraphTensorData:
    """Compact tensor representation of a directed weighted graph for neural models."""

    num_nodes: int
    src: torch.Tensor          # [E] source nodes u
    dst: torch.Tensor          # [E] destination nodes v (u -> v)
    edge_prob: torch.Tensor    # [E] IC edge probability p(u, v)
    static_feats: torch.Tensor # [N, 5] structural + optional temporal node features
    candidate_pool: List[int]  # Ranked candidate node indices for fast inference


def compute_node_structural_features(
    G: nx.DiGraph,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Compute 5 node-level structural + temporal features (excluding seed bit):
      0: normalized weighted out-degree
      1: normalized out-degree
      2: normalized in-degree
      3: 2-hop weighted reachability (normalized)
      4: temporal context (previous snapshot seed indicator / degree delta, 0 for static)
    """
    n = G.number_of_nodes()
    out_w = np.zeros(n, dtype=np.float32)
    out_d = np.zeros(n, dtype=np.float32)
    in_d = np.zeros(n, dtype=np.float32)

    for u in range(n):
        if G.has_node(u):
            out_d[u] = float(G.out_degree(u))
            in_d[u] = float(G.in_degree(u))
            out_w[u] = sum(float(G[u][v].get("weight", 0.1)) for v in G.successors(u))

    two_hop = np.zeros(n, dtype=np.float32)
    for u in range(n):
        if G.has_node(u):
            two_hop[u] = out_w[u] + sum(
                float(G[u][v].get("weight", 0.1)) * out_w[v] for v in G.successors(u)
            )

    def _norm(arr: np.ndarray) -> np.ndarray:
        mx = float(np.max(arr))
        return arr / mx if mx > 1e-8 else arr

    temporal_feat = np.zeros(n, dtype=np.float32)
    if prev_seed_mask is not None and len(prev_seed_mask) == n:
        temporal_feat += 0.5 * prev_seed_mask.astype(np.float32)
    if prev_out_deg is not None and len(prev_out_deg) == n:
        delta = np.tanh((out_d - prev_out_deg) / (np.maximum(1.0, prev_out_deg)))
        temporal_feat += 0.5 * delta.astype(np.float32)

    feats = np.stack(
        [
            _norm(out_w),
            _norm(out_d),
            _norm(in_d),
            _norm(two_hop),
            temporal_feat,
        ],
        axis=1,
    )
    return feats.astype(np.float32)


def graph_to_tensor_data(
    G: nx.DiGraph,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
    device: torch.device | str = "cpu",
) -> GraphTensorData:
    """Convert a contiguous NetworkX DiGraph into GraphTensorData."""
    n = G.number_of_nodes()
    src_list: List[int] = []
    dst_list: List[int] = []
    prob_list: List[float] = []

    for u, v, data in G.edges(data=True):
        src_list.append(int(u))
        dst_list.append(int(v))
        prob_list.append(float(data.get("weight", 0.1)))

    if not src_list:
        src_list = [0]
        dst_list = [0]
        prob_list = [0.0]

    static_np = compute_node_structural_features(G, prev_seed_mask, prev_out_deg)
    # Candidate pool ordered by 2-hop weighted reachability (index 3) + weighted out-deg (index 0)
    score = 0.65 * static_np[:, 3] + 0.35 * static_np[:, 0]
    candidate_pool = np.argsort(-score).tolist()

    return GraphTensorData(
        num_nodes=n,
        src=torch.tensor(src_list, dtype=torch.long, device=device),
        dst=torch.tensor(dst_list, dtype=torch.long, device=device),
        edge_prob=torch.tensor(prob_list, dtype=torch.float32, device=device),
        static_feats=torch.tensor(static_np, dtype=torch.float32, device=device),
        candidate_pool=[int(x) for x in candidate_pool],
    )


def _scatter_add(src_vals: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Batched or unbatched scatter_add along node dimension (-2)."""
    # src_vals: [B, E, D], index: [E]
    B, E, D = src_vals.shape
    out = torch.zeros(B, dim_size, D, dtype=src_vals.dtype, device=src_vals.device)
    expanded_idx = index.view(1, E, 1).expand(B, E, D)
    out.scatter_add_(1, expanded_idx, src_vals)
    return out


def _edge_softmax(logits: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Numerically stable grouped softmax over incoming edges per destination node.
    logits: [B, E, H]
    dst: [E]
    """
    B, E, H = logits.shape
    # Max per destination for stability
    max_vals = torch.full((B, num_nodes, H), -1e9, dtype=logits.dtype, device=logits.device)
    idx_exp = dst.view(1, E, 1).expand(B, E, H)
    max_vals.scatter_reduce_(1, idx_exp, logits, reduce="amax", include_self=True)
    gathered_max = max_vals[:, dst, :]
    exp_logits = torch.exp((logits - gathered_max).clamp(min=-20.0, max=20.0))

    denom = torch.zeros((B, num_nodes, H), dtype=logits.dtype, device=logits.device)
    denom.scatter_add_(1, idx_exp, exp_logits)
    gathered_denom = denom[:, dst, :].clamp(min=1e-9)
    return exp_logits / gathered_denom


class GLIEEstimator(nn.Module):
    """
    GLIE (Panagopoulos et al., ASONAM 2023):
    Message-passing GNN parameterizing a tight upper bound of Independent Cascade spread.

    Each layer updates node activation representations:
        H^(l+1) = ReLU( [H^(l), A_in * H^(l)] W^(l) )
    where A_in propagates along directed edges (u -> v) weighted by p(u, v).
    """

    def __init__(self, in_dim: int = 6, hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        self.num_layers = num_layers
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(num_layers)]
        )
        self.node_readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        data: GraphTensorData,
        seed_masks: torch.Tensor,  # [B, N] float {0, 1}
    ) -> torch.Tensor:
        """Predict total expected influence spread [B] for a batch of seed masks."""
        B, N = seed_masks.shape
        static_exp = data.static_feats.unsqueeze(0).expand(B, N, -1)
        x = torch.cat([seed_masks.unsqueeze(-1), static_exp], dim=-1)  # [B, N, 6]

        h0 = F.relu(self.input_proj(x))
        h = h0
        prob = data.edge_prob.view(1, -1, 1)  # [1, E, 1]

        for layer in self.layers:
            msg = h[:, data.src, :] * prob
            agg = _scatter_add(msg, data.dst, N)
            h = F.relu(layer(torch.cat([h, agg], dim=-1)))

        # Skip connection + non-negative activation probability contribution per non-seed node
        node_contrib = torch.sigmoid(self.node_readout(torch.cat([h0, h], dim=-1))).squeeze(-1)
        non_seed_contrib = node_contrib * (1.0 - seed_masks)
        seed_count = seed_masks.sum(dim=1)
        return seed_count + non_seed_contrib.sum(dim=1)


class SparseGraphTransformerLayer(nn.Module):
    """
    Sparse Multi-Head Graph Transformer layer operating over directed edges + self-loops.
    Computes attention conditioned on edge cascade probability p(u, v) so the model
    can down-weight redundant/overlapping cascade paths and prioritize key bridges.
    """

    def __init__(self, hidden_dim: int = 64, num_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.edge_proj = nn.Linear(2, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h: torch.Tensor,        # [B, N, D]
        src: torch.Tensor,      # [E_aug] (includes self-loops)
        dst: torch.Tensor,      # [E_aug]
        edge_feat: torch.Tensor # [E_aug, 2]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h.shape
        H, d_k = self.num_heads, self.head_dim
        E = src.shape[0]

        q = self.q_proj(h).view(B, N, H, d_k)
        k = self.k_proj(h).view(B, N, H, d_k)
        v = self.v_proj(h).view(B, N, H, d_k)
        e_emb = self.edge_proj(edge_feat).view(1, E, H, d_k)

        q_dst = q[:, dst, :, :]               # [B, E, H, d_k]
        k_src = k[:, src, :, :] + e_emb       # [B, E, H, d_k]
        v_src = v[:, src, :, :] + 0.5 * e_emb # [B, E, H, d_k]

        logits = (q_dst * k_src).sum(dim=-1) / math.sqrt(d_k)  # [B, E, H]
        attn = _edge_softmax(logits, dst, N)                   # [B, E, H]
        attn_drop = self.drop(attn)

        weighted_v = (v_src * attn_drop.unsqueeze(-1)).reshape(B, E, D)
        agg = _scatter_add(weighted_v, dst, N)                 # [B, N, D]

        h1 = self.norm1(h + self.out_proj(agg))
        h2 = self.norm2(h1 + self.ffn(h1))
        return h2, attn.mean(dim=-1)  # return head-averaged attention [B, E]


class GLIEGraphTransformer(nn.Module):
    """
    Proposed GLIE-GT model:
    Combines GLIE's upper-bound weighted diffusion path with Sparse Multi-Head
    Graph Transformer Attention layers and temporal node context.
    """

    def __init__(
        self,
        in_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.gt_layers = nn.ModuleList(
            [SparseGraphTransformerLayer(hidden_dim, num_heads, dropout) for _ in range(num_layers)]
        )
        # Parallel weighted diffusion skip stream (GLIE upper-bound inductive bias)
        self.diff_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.node_readout = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def _augment_self_loops(
        self, data: GraphTensorData
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        N = data.num_nodes
        self_idx = torch.arange(N, dtype=torch.long, device=data.src.device)
        src_aug = torch.cat([data.src, self_idx], dim=0)
        dst_aug = torch.cat([data.dst, self_idx], dim=0)
        prob_aug = torch.cat(
            [data.edge_prob, torch.ones(N, dtype=torch.float32, device=data.src.device)], dim=0
        )
        edge_feat = torch.stack([prob_aug, torch.log1p(prob_aug)], dim=-1)  # [E+N, 2]
        return src_aug, dst_aug, edge_feat

    def forward_with_attention(
        self,
        data: GraphTensorData,
        seed_masks: torch.Tensor,  # [B, N]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N = seed_masks.shape
        static_exp = data.static_feats.unsqueeze(0).expand(B, N, -1)
        x = torch.cat([seed_masks.unsqueeze(-1), static_exp], dim=-1)

        h0 = F.gelu(self.input_proj(x))
        h = h0
        src_aug, dst_aug, edge_feat = self._augment_self_loops(data)
        prob_raw = data.edge_prob.view(1, -1, 1)

        last_attn = None
        for gt_layer in self.gt_layers:
            h_gt, last_attn = gt_layer(h, src_aug, dst_aug, edge_feat)
            # Fuse with probability-weighted diffusion aggregation
            msg = h[:, data.src, :] * prob_raw
            agg_prob = _scatter_add(msg, data.dst, N)
            gate = torch.sigmoid(self.diff_gate(torch.cat([h_gt, agg_prob], dim=-1)))
            h = gate * h_gt + (1.0 - gate) * agg_prob

        node_contrib = torch.sigmoid(self.node_readout(torch.cat([h0, h], dim=-1))).squeeze(-1)
        non_seed_contrib = node_contrib * (1.0 - seed_masks)
        spread = seed_masks.sum(dim=1) + non_seed_contrib.sum(dim=1)
        # Return edge attention only on original graph edges (excluding self-loops)
        orig_attn = last_attn[:, : data.src.shape[0]] if last_attn is not None else torch.empty(0)
        return spread, orig_attn

    def forward(self, data: GraphTensorData, seed_masks: torch.Tensor) -> torch.Tensor:
        spread, _ = self.forward_with_attention(data, seed_masks)
        return spread


@torch.no_grad()
def neural_celf_select(
    model: nn.Module,
    G: nx.DiGraph,
    k: int,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
    candidate_limit: int = 120,
    batch_size: int = 8,
    device: Optional[str | torch.device] = None,
) -> Tuple[List[int], float, Dict[str, float]]:
    """
    Fast CELF seed selection using a trained GLIE or GLIE-GT neural model
    as the influence spread oracle instead of Monte Carlo simulations.
    """
    t0 = time.perf_counter()
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    data = graph_to_tensor_data(G, prev_seed_mask, prev_out_deg, device=device)
    candidates = data.candidate_pool[: min(candidate_limit, data.num_nodes)]

    # Batch-evaluate 1-seed spread for all candidates
    initial_spreads: List[float] = []
    for i in range(0, len(candidates), batch_size):
        chunk = candidates[i : i + batch_size]
        masks = torch.zeros((len(chunk), data.num_nodes), dtype=torch.float32, device=device)
        for row, node_id in enumerate(chunk):
            masks[row, node_id] = 1.0
        preds = model(data, masks).detach().cpu().numpy().tolist()
        initial_spreads.extend(preds)

    heap: List[Tuple[float, int, int]] = []
    for node_id, sp in zip(candidates, initial_spreads):
        heapq.heappush(heap, (-float(sp), int(node_id), 0))

    seeds: List[int] = []
    current_spread = 0.0
    neural_evals = len(candidates)

    base_mask = torch.zeros((1, data.num_nodes), dtype=torch.float32, device=device)
    while len(seeds) < min(k, len(candidates)) and heap:
        neg_mg, u, last_step = heapq.heappop(heap)
        if last_step == len(seeds):
            seeds.append(u)
            base_mask[0, u] = 1.0
            current_spread += -neg_mg
        else:
            test_mask = base_mask.clone()
            test_mask[0, u] = 1.0
            new_spread = float(model(data, test_mask).item())
            neural_evals += 1
            mg = max(0.0, new_spread - current_spread)
            heapq.heappush(heap, (-mg, u, len(seeds)))

    elapsed = time.perf_counter() - t0
    info = {
        "neural_evaluations": float(neural_evals),
        "predicted_spread": float(current_spread),
        "candidates": float(len(candidates)),
    }
    return seeds, elapsed, info


def neural_adaptive_select(
    model: nn.Module,
    G: nx.DiGraph,
    k: int,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
    top_m_verify: int = 4,
    device: str = "cpu",
) -> Tuple[List[int], float, Dict[str, float]]:
    """
    Gradient-Guided Adaptive Neural Seed Selection (Full-Graph O(k) Selection):
    At each greedy step t = 1..k:
      1. Computes exact gradient d(sigma_hat)/d(seed_mask) in 1 forward+backward pass
         across ALL N nodes (no heuristic pre-filtering required).
      2. Verifies top-M highest-gradient candidate nodes in a single mini-batch
         and commits the node with largest predicted marginal gain.
    """
    t0 = time.perf_counter()
    model.eval()
    data = graph_to_tensor_data(G, prev_seed_mask, prev_out_deg, device=device)
    n = data.num_nodes
    k_eff = min(k, n)

    seeds: List[int] = []
    chosen_set: set[int] = set()
    base_mask = torch.zeros((1, n), dtype=torch.float32, device=device)
    neural_evals = 0
    current_spread = 0.0

    for _ in range(k_eff):
        seed_in = base_mask.clone().detach().requires_grad_(True)
        pred = model(data, seed_in).sum()
        pred.backward()
        neural_evals += 1

        grad = seed_in.grad.detach().squeeze(0).cpu().numpy()
        # Mask already selected nodes
        for s in chosen_set:
            grad[s] = -1e9

        # Pick top_m_verify candidates by gradient sensitivity
        m_eff = min(top_m_verify, n - len(chosen_set))
        top_cands = np.argpartition(-grad, kth=m_eff - 1)[:m_eff].tolist()

        if m_eff == 1:
            best_u = int(top_cands[0])
            with torch.no_grad():
                test_mask = base_mask.clone()
                test_mask[0, best_u] = 1.0
                current_spread = float(model(data, test_mask).item())
                neural_evals += 1
        else:
            with torch.no_grad():
                batch_masks = base_mask.repeat(m_eff, 1)
                for row, u in enumerate(top_cands):
                    batch_masks[row, int(u)] = 1.0
                preds = model(data, batch_masks).detach().cpu().numpy()
                neural_evals += m_eff
                best_idx = int(np.argmax(preds))
                best_u = int(top_cands[best_idx])
                current_spread = float(preds[best_idx])

        seeds.append(best_u)
        chosen_set.add(best_u)
        base_mask[0, best_u] = 1.0

    elapsed = time.perf_counter() - t0
    info = {
        "neural_evaluations": float(neural_evals),
        "predicted_spread": float(current_spread),
        "candidates": float(n),
    }
    return seeds, elapsed, info

