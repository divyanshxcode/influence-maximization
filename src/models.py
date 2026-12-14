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
    prev_node_state: Optional[torch.Tensor] = None  # [N, D] aligned H_{t-1} from prior snapshot
    src_aug: Optional[torch.Tensor] = None
    dst_aug: Optional[torch.Tensor] = None
    edge_feat: Optional[torch.Tensor] = None
    sparse_adj: Optional[torch.Tensor] = None
    out_neighbors: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
    out_2hop_sets: Optional[List[set[int]]] = None

    def get_augmented_edges(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lazily build and cache self-loop augmented edge tensors once per graph."""
        if self.src_aug is None or self.dst_aug is None or self.edge_feat is None:
            N = self.num_nodes
            self_idx = torch.arange(N, dtype=torch.long, device=self.src.device)
            self.src_aug = torch.cat([self.src, self_idx], dim=0)
            self.dst_aug = torch.cat([self.dst, self_idx], dim=0)
            prob_aug = torch.cat(
                [self.edge_prob, torch.ones(N, dtype=torch.float32, device=self.src.device)], dim=0
            )
            self.edge_feat = torch.stack([prob_aug, torch.log1p(prob_aug)], dim=-1)
        return self.src_aug, self.dst_aug, self.edge_feat

    def get_sparse_adj(self) -> Optional[torch.Tensor]:
        """Lazily build coalesced CSR weighted incoming adjacency [N, N] for fast sparse.mm on CPU."""
        if self.src.device.type != "cpu":
            return None
        if self.sparse_adj is None:
            import warnings
            idx = torch.stack([self.dst, self.src], dim=0)
            coo = torch.sparse_coo_tensor(idx, self.edge_prob, size=(self.num_nodes, self.num_nodes)).coalesce()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                self.sparse_adj = coo.to_sparse_csr()
        return self.sparse_adj

    def get_out_neighbor_weights(self) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Lazily build per-node (out_neighbors, edge_probs) arrays once per graph for overlap estimation."""
        if self.out_neighbors is None:
            s_np = self.src.detach().cpu().numpy()
            d_np = self.dst.detach().cpu().numpy()
            p_np = self.edge_prob.detach().cpu().numpy()
            nbrs: List[List[int]] = [[] for _ in range(self.num_nodes)]
            probs: List[List[float]] = [[] for _ in range(self.num_nodes)]
            for u, v, w in zip(s_np.tolist(), d_np.tolist(), p_np.tolist()):
                nbrs[u].append(v)
                probs[u].append(w)
            self.out_neighbors = [
                (np.asarray(nbrs[i], dtype=np.int64), np.asarray(probs[i], dtype=np.float32))
                for i in range(self.num_nodes)
            ]
        return self.out_neighbors

    def get_two_hop_audiences(self) -> List[set[int]]:
        """Lazily build 2-hop out-neighborhood sets per node for 2-hop overlap penalties."""
        if self.out_2hop_sets is None:
            one = self.get_out_neighbor_weights()
            one_sets = [set(nbrs.tolist()) for nbrs, _ in one]
            res: List[set[int]] = []
            for u in range(self.num_nodes):
                s2 = set(one_sets[u])
                for v in one_sets[u]:
                    if len(s2) >= 256:
                        break
                    s2.update(one_sets[v])
                res.append(s2)
            self.out_2hop_sets = res
        return self.out_2hop_sets


def compute_node_structural_features(
    G: nx.DiGraph,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
    memory_mode: str = "all",
) -> np.ndarray:
    """
    Compute 5 scale-invariant structural + temporal features (excluding seed bit):
      0: log-scaled weighted out-degree
      1: log-scaled out-degree
      2: log-scaled in-degree
      3: log-scaled 2-hop weighted reachability
      4: temporal context (`all`, `prev_seeds_only`, `prev_deg_only`, `none`)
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

    temporal_feat = np.zeros(n, dtype=np.float32)
    if memory_mode in ("all", "prev_seeds_only") and prev_seed_mask is not None and len(prev_seed_mask) == n:
        temporal_feat += 0.5 * prev_seed_mask.astype(np.float32)
    if memory_mode in ("all", "prev_deg_only") and prev_out_deg is not None and len(prev_out_deg) == n:
        delta = np.tanh((out_d - prev_out_deg) / (np.maximum(1.0, prev_out_deg)))
        temporal_feat += 0.5 * delta.astype(np.float32)

    feats = np.stack(
        [
            np.log1p(out_w) / 5.0,
            np.log1p(out_d) / 8.0,
            np.log1p(in_d) / 8.0,
            np.log1p(two_hop) / 6.0,
            temporal_feat,
        ],
        axis=1,
    )
    return feats.astype(np.float32)


def graph_to_tensor_data(
    G: nx.DiGraph,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
    prev_node_state: Optional[torch.Tensor] = None,
    device: torch.device | str = "cpu",
    memory_mode: str = "all",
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

    static_np = compute_node_structural_features(G, prev_seed_mask, prev_out_deg, memory_mode=memory_mode)
    # Candidate pool ordered by log-scaled 2-hop weighted reachability + weighted out-deg
    score = 0.65 * static_np[:, 3] + 0.35 * static_np[:, 0]
    candidate_pool = np.argsort(-score).tolist()

    prev_state_t = prev_node_state.to(device) if prev_node_state is not None else None

    return GraphTensorData(
        num_nodes=n,
        src=torch.tensor(src_list, dtype=torch.long, device=device),
        dst=torch.tensor(dst_list, dtype=torch.long, device=device),
        edge_prob=torch.tensor(prob_list, dtype=torch.float32, device=device),
        static_feats=torch.tensor(static_np, dtype=torch.float32, device=device),
        candidate_pool=[int(x) for x in candidate_pool],
        prev_node_state=prev_state_t,
    )


def _scatter_add(src_vals: torch.Tensor, index: torch.Tensor, dim_size: int) -> torch.Tensor:
    """Batched scatter_add along node dimension (dim=1)."""
    B, E, D = src_vals.shape
    out = torch.zeros(B, dim_size, D, dtype=src_vals.dtype, device=src_vals.device)
    expanded_idx = index.view(1, E, 1).expand(B, E, D)
    out.scatter_add_(1, expanded_idx, src_vals)
    return out


def _sparse_weighted_agg(
    h: torch.Tensor,  # [B, N, D]
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_prob: torch.Tensor,
    sparse_adj: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute weighted neighbor aggregation A_in @ H using fast CSR sparse.mm on CPU when cached."""
    B, N, D = h.shape
    if sparse_adj is not None and h.device.type == "cpu":
        # Transpose [B, N, D] -> [N, B*D] -> sparse.mm -> [B, N, D] (~5x faster than materializing [B, E, D])
        h_2d = h.permute(1, 0, 2).reshape(N, B * D)
        agg_2d = torch.sparse.mm(sparse_adj, h_2d)
        return agg_2d.reshape(N, B, D).permute(1, 0, 2)
    msg = h[:, src, :] * edge_prob.view(1, -1, 1)
    return _scatter_add(msg, dst, N)


def _compute_union_upper_bound(
    src: torch.Tensor,
    dst: torch.Tensor,
    edge_prob: torch.Tensor,
    seed_masks: torch.Tensor,
    hops: int = 4,
) -> torch.Tensor:
    """
    L-hop soft reachability gate u^(L) in [0, 1].
    Guarantees exact zero activation on nodes unreachable within `hops` steps
    from `seed_masks`, preventing size-dependent bias blow-up on large graphs.
    """
    B, N = seed_masks.shape
    # Preserve exact identity gradient at boundary 0.0/1.0 across PyTorch versions
    u = seed_masks + (seed_masks.clamp(0.0, 1.0) - seed_masks).detach()
    prob = edge_prob.view(1, -1)
    idx_exp = dst.view(1, -1).expand(B, -1)

    for _ in range(hops):
        log_not = torch.log1p(-(u[:, src] * prob).clamp(max=0.999))
        agg_log = torch.zeros((B, N), dtype=u.dtype, device=u.device)
        agg_log.scatter_add_(1, idx_exp, log_not)
        new_act = 1.0 - torch.exp(agg_log)
        u = 1.0 - (1.0 - u) * (1.0 - new_act)
    return u


def _edge_softmax(logits: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    Numerically stable grouped softmax over incoming edges per destination node.
    logits: [B, E, H]
    dst: [E]
    """
    B, E, H = logits.shape
    max_vals = torch.full((B, num_nodes, H), -1e9, dtype=logits.dtype, device=logits.device)
    idx_exp = dst.view(1, E, 1).expand(B, E, H)
    max_vals.scatter_reduce_(1, idx_exp, logits, reduce="amax", include_self=True)
    gathered_max = max_vals[:, dst, :]
    exp_logits = torch.exp((logits - gathered_max).clamp(min=-20.0, max=20.0))

    denom = torch.zeros((B, num_nodes, H), dtype=logits.dtype, device=logits.device)
    denom.scatter_add_(1, idx_exp, exp_logits)
    gathered_denom = denom[:, dst, :].clamp(min=1e-9)
    return exp_logits / gathered_denom


class GNNRanker(nn.Module):
    """
    Single-Pass Structural GNN Baseline (inspired by Kumar et al., Information Sciences 2022):
    Scores every node's marginal influence potential in a single O(1) forward pass
    using stacked weighted message-passing layers and top-k ranking (non-adaptive).
    """

    def __init__(self, in_dim: int = 5, hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(num_layers)]
        )
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, data: GraphTensorData) -> torch.Tensor:
        """Predict per-node influence score [N] in one forward pass."""
        N = data.num_nodes
        h0 = F.relu(self.input_proj(data.static_feats.unsqueeze(0)))  # [1, N, D]
        h = h0
        prob = data.edge_prob.view(1, -1, 1)
        for layer in self.layers:
            msg = h[:, data.src, :] * prob
            agg = _scatter_add(msg, data.dst, N)
            h = F.relu(layer(torch.cat([h, agg], dim=-1)))
        scores = self.scorer(torch.cat([h0, h], dim=-1)).squeeze(0).squeeze(-1)
        return scores


@torch.no_grad()
def gnn_rank_select(
    model: GNNRanker,
    G: nx.DiGraph,
    k: int,
    device: Optional[str | torch.device] = None,
) -> Tuple[List[int], float]:
    """Select top-k seeds via a single forward pass of GNNRanker."""
    t0 = time.perf_counter()
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    data = graph_to_tensor_data(G, device=device)
    scores = model(data).detach().cpu().numpy()
    k_eff = min(k, data.num_nodes)
    top_idx = np.argsort(-scores)[:k_eff].tolist()
    return [int(x) for x in top_idx], time.perf_counter() - t0


class GLIEOriginalBaseline(nn.Module):
    """
    Closer reproduction of original Panagopoulos et al. (ASONAM 2023) GLIE style:
    uses only [seed_bit, log(1 + out_degree)] without our 6D structural features,
    temporal channel, or 4-hop union reachability mask, trained end-to-end as a
    regression estimator and decoded via batched CELF.
    """

    def __init__(self, in_dim: int = 2, hidden_dim: int = 64, num_layers: int = 3):
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.layers = nn.ModuleList(
            [nn.Linear(hidden_dim * 2, hidden_dim) for _ in range(num_layers)]
        )
        self.readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data: GraphTensorData, seed_masks: torch.Tensor) -> torch.Tensor:
        B, N = seed_masks.shape
        deg_feat = data.static_feats[:, 1:2].unsqueeze(0).expand(B, N, 1)  # log1p(out_d)/8
        x = torch.cat([seed_masks.unsqueeze(-1), deg_feat], dim=-1)
        h = F.relu(self.input_proj(x))
        prob = data.edge_prob.view(1, -1, 1)
        for layer in self.layers:
            msg = h[:, data.src, :] * prob
            agg = _scatter_add(msg, data.dst, N)
            h = F.relu(layer(torch.cat([h, agg], dim=-1)))
        node_vals = F.relu(self.readout(h)).squeeze(-1)
        non_seed = (node_vals * (1.0 - seed_masks)).sum(dim=1)
        return seed_masks.sum(dim=1) + non_seed


class GLIEEstimator(nn.Module):
    """
    GLIE (Panagopoulos et al., ASONAM 2023):
    Message-passing GNN estimating Independent Cascade spread.

    Each layer updates node activation representations:
        H^(l+1) = ReLU( [H^(l), A_in H^(l)] W^(l) )
    masked by the four-hop soft reachability gate for size invariance.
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
        static_proj = F.linear(data.static_feats, self.input_proj.weight[:, 1:], self.input_proj.bias)
        seed_proj = seed_masks.unsqueeze(-1) * self.input_proj.weight[:, 0].view(1, 1, -1)
        h0 = F.relu(static_proj.unsqueeze(0) + seed_proj)
        h = h0
        sparse_adj = data.get_sparse_adj()

        for layer in self.layers:
            agg = _sparse_weighted_agg(h, data.src, data.dst, data.edge_prob, sparse_adj=sparse_adj)
            h = F.relu(layer(torch.cat([h, agg], dim=-1)))

        u_bound = _compute_union_upper_bound(data.src, data.dst, data.edge_prob, seed_masks, hops=4)
        node_discount = 1.05 * torch.sigmoid(self.node_readout(torch.cat([h0, h], dim=-1))).squeeze(-1)
        non_seed_contrib = u_bound * node_discount * (1.0 - seed_masks)
        seed_count = seed_masks.sum(dim=1)
        return seed_count + non_seed_contrib.sum(dim=1)


class SparseGraphTransformerLayer(nn.Module):
    """
    Fast Sparse Multi-Head Graph Transformer layer over directed edges + self-loops.
    Uses edge-probability attention bias and value gating to attenuate redundant
    overlapping cascade cycles while prioritizing bridge links.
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
        self.edge_attn_proj = nn.Linear(2, num_heads)
        self.edge_val_proj = nn.Linear(2, num_heads)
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

    def precompute_edge_terms(self, edge_feat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        edge_bias = self.edge_attn_proj(edge_feat)                 # [E_aug, H]
        edge_gate = torch.sigmoid(self.edge_val_proj(edge_feat))   # [E_aug, H]
        return edge_bias, edge_gate

    def forward(
        self,
        h: torch.Tensor,              # [B, N, D]
        src: torch.Tensor,            # [E_aug]
        dst: torch.Tensor,            # [E_aug]
        edge_feat: torch.Tensor,      # [E_aug, 2]
        cached_edge_terms: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, N, D = h.shape
        H, d_k = self.num_heads, self.head_dim
        E = src.shape[0]

        if cached_edge_terms is None:
            edge_bias, edge_gate = self.precompute_edge_terms(edge_feat)
        else:
            edge_bias, edge_gate = cached_edge_terms

        q = self.q_proj(h).view(B, N, H, d_k)
        k = self.k_proj(h).view(B, N, H, d_k)
        v = self.v_proj(h).view(B, N, H, d_k)

        q_dst = q[:, dst, :, :]  # [B, E, H, d_k]
        k_src = k[:, src, :, :]  # [B, E, H, d_k]
        v_src = v[:, src, :, :]  # [B, E, H, d_k]

        logits = (q_dst * k_src).sum(dim=-1) / math.sqrt(d_k) + edge_bias.unsqueeze(0)  # [B, E, H]
        attn = _edge_softmax(logits, dst, N)                                            # [B, E, H]
        attn_drop = self.drop(attn)

        weighted_v = (v_src * (attn_drop * edge_gate.unsqueeze(0)).unsqueeze(-1)).reshape(B, E, D)
        agg = _scatter_add(weighted_v, dst, N)  # [B, N, D]

        h1 = self.norm1(h + self.out_proj(agg))
        h2 = self.norm2(h1 + self.ffn(h1))
        return h2, attn.mean(dim=-1)


class GLIEGraphTransformer(nn.Module):
    """
    Proposed GLIE-GT model:
    Combines GLIE's finite-hop analytical propagation surrogate with Sparse Multi-Head
    Graph Transformer Attention layers, cross-snapshot temporal memory H_{t-1}->H_t,
    and ablation switches for diffusion-gate / finite-hop gate / edge-conditioning / attention.
    """

    def __init__(
        self,
        in_dim: int = 6,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        dropout: float = 0.1,
        use_gate: bool = True,
        use_edge_feats: bool = True,
        gate_hops: int = 4,
        use_learned_decay: bool = False,
        use_finite_hop_gate: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_gate = use_gate
        self.use_edge_feats = use_edge_feats
        self.gate_hops = int(gate_hops)
        self.use_learned_decay = bool(use_learned_decay)
        self.use_finite_hop_gate = bool(use_finite_hop_gate)

        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.temporal_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.temporal_proj = nn.Linear(hidden_dim, hidden_dim)
        if self.use_learned_decay:
            self.decay_gate = nn.Linear(hidden_dim + 2, 1)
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

    def _encode_layers(
        self,
        data: GraphTensorData,
        seed_masks: torch.Tensor,
        cached_layer_edges: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        B, N = seed_masks.shape
        # Optimization: compute seed-independent static projection once (split weight columns) instead of expanding [B, N, 5]
        static_proj = F.linear(data.static_feats, self.input_proj.weight[:, 1:], self.input_proj.bias)  # [N, D]
        seed_proj = seed_masks.unsqueeze(-1) * self.input_proj.weight[:, 0].view(1, 1, -1)             # [B, N, D]
        h0 = F.gelu(static_proj.unsqueeze(0) + seed_proj)
        if data.prev_node_state is not None:
            h_prev = data.prev_node_state.unsqueeze(0).expand(B, N, self.hidden_dim)
            t_gate = torch.sigmoid(self.temporal_gate(torch.cat([h0, h_prev], dim=-1)))
            if hasattr(self, "decay_gate"):
                # Config F: input-dependent activity attenuation on stale prior node embeddings
                cur_deg_sig = data.static_feats[:, 1:2].unsqueeze(0).expand(B, N, 1)
                temp_sig = data.static_feats[:, 4:5].unsqueeze(0).expand(B, N, 1)
                decay_w = torch.sigmoid(self.decay_gate(torch.cat([h_prev, cur_deg_sig, temp_sig], dim=-1)))
                t_gate = t_gate * decay_w
            h0 = h0 + t_gate * torch.tanh(self.temporal_proj(h_prev))

        h = h0
        src_aug, dst_aug, edge_feat = data.get_augmented_edges()
        sparse_adj = data.get_sparse_adj() if self.use_gate else None

        last_attn = None
        for idx, gt_layer in enumerate(self.gt_layers):
            if not self.use_edge_feats:
                zeros_bias = torch.zeros((src_aug.shape[0], gt_layer.num_heads), dtype=edge_feat.dtype, device=edge_feat.device)
                ones_gate = torch.ones((src_aug.shape[0], gt_layer.num_heads), dtype=edge_feat.dtype, device=edge_feat.device)
                edge_terms = (zeros_bias, ones_gate)
            else:
                edge_terms = cached_layer_edges[idx] if cached_layer_edges is not None else None
            h_gt, last_attn = gt_layer(h, src_aug, dst_aug, edge_feat, cached_edge_terms=edge_terms)
            if self.use_gate:
                agg_prob = _sparse_weighted_agg(h, data.src, data.dst, data.edge_prob, sparse_adj=sparse_adj)
                gate = torch.sigmoid(self.diff_gate(torch.cat([h_gt, agg_prob], dim=-1)))
                h = gate * h_gt + (1.0 - gate) * agg_prob
            else:
                h = h_gt
        return h0, h, last_attn

    def forward_with_attention(
        self,
        data: GraphTensorData,
        seed_masks: torch.Tensor,  # [B, N]
        cached_layer_edges: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h0, h, last_attn = self._encode_layers(data, seed_masks, cached_layer_edges=cached_layer_edges)
        if getattr(self, "use_finite_hop_gate", True):
            u_bound = _compute_union_upper_bound(data.src, data.dst, data.edge_prob, seed_masks, hops=self.gate_hops)
        else:
            u_bound = 1.0 - seed_masks
        node_discount = 1.05 * torch.sigmoid(self.node_readout(torch.cat([h0, h], dim=-1))).squeeze(-1)
        non_seed_contrib = u_bound * node_discount * (1.0 - seed_masks)
        spread = seed_masks.sum(dim=1) + non_seed_contrib.sum(dim=1)
        orig_attn = last_attn[:, : data.src.shape[0]] if last_attn is not None else torch.empty(0)
        return spread, orig_attn

    @torch.no_grad()
    def extract_node_states(
        self,
        data: GraphTensorData,
        seed_mask: torch.Tensor,  # [1, N]
    ) -> torch.Tensor:
        """Return detached [N, hidden_dim] node embeddings to carry to snapshot t+1."""
        _, h, _ = self._encode_layers(data, seed_mask)
        return h.squeeze(0).detach()

    def precompute_graph_cache(self, data: GraphTensorData) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        src_aug, _, edge_feat = data.get_augmented_edges()
        if not self.use_edge_feats:
            return [
                (
                    torch.zeros((src_aug.shape[0], layer.num_heads), dtype=edge_feat.dtype, device=edge_feat.device),
                    torch.ones((src_aug.shape[0], layer.num_heads), dtype=edge_feat.dtype, device=edge_feat.device),
                )
                for layer in self.gt_layers
            ]
        return [layer.precompute_edge_terms(edge_feat) for layer in self.gt_layers]

    def forward(
        self,
        data: GraphTensorData,
        seed_masks: torch.Tensor,
        cached_layer_edges: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ) -> torch.Tensor:
        spread, _ = self.forward_with_attention(data, seed_masks, cached_layer_edges=cached_layer_edges)
        return spread


def align_prev_node_states(
    prev_G: nx.DiGraph,
    prev_states: Optional[torch.Tensor],
    cur_G: nx.DiGraph,
    device: Optional[torch.device | str] = None,
) -> Optional[torch.Tensor]:
    """Align H_{t-1} from prev_G onto cur_G node indices using persistent global_id."""
    if prev_states is None:
        return None
    target_device = prev_states.device if device is None else device
    n_cur = cur_G.number_of_nodes()
    d = prev_states.shape[-1]
    aligned = torch.zeros((n_cur, d), dtype=prev_states.dtype, device=target_device)

    gid_to_prev_idx = {
        int(prev_G.nodes[u].get("global_id", u)): int(u) for u in range(prev_G.number_of_nodes())
    }
    src_idxs: List[int] = []
    dst_idxs: List[int] = []
    for cur_u in range(n_cur):
        gid = int(cur_G.nodes[cur_u].get("global_id", cur_u))
        prev_u = gid_to_prev_idx.get(gid)
        if prev_u is not None:
            src_idxs.append(prev_u)
            dst_idxs.append(cur_u)
    if src_idxs:
        aligned[dst_idxs] = prev_states[src_idxs].to(target_device)
    return aligned


@torch.no_grad()
def neural_celf_select(
    model: nn.Module,
    G: nx.DiGraph,
    k: int,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
    prev_node_state: Optional[torch.Tensor] = None,
    candidate_limit: int = 120,
    batch_size: int = 8,
    device: Optional[str | torch.device] = None,
    eligible_nodes: Optional[List[int]] = None,
) -> Tuple[List[int], float, Dict[str, float]]:
    """
    Fast batched CELF seed selection using a trained GLIE or GLIE-GT neural model
    as the influence spread oracle instead of Monte Carlo simulations.
    """
    t0 = time.perf_counter()
    model.eval()
    if device is None:
        device = next(model.parameters()).device
    data = graph_to_tensor_data(G, prev_seed_mask, prev_out_deg, prev_node_state=prev_node_state, device=device)
    if eligible_nodes is not None:
        allowed = {int(u) for u in eligible_nodes if 0 <= int(u) < data.num_nodes}
        pool = [u for u in data.candidate_pool if u in allowed]
    else:
        pool = data.candidate_pool
    candidates = pool[: min(candidate_limit, len(pool))]

    cached_edges = model.precompute_graph_cache(data) if hasattr(model, "precompute_graph_cache") else None

    def _run_model(masks: torch.Tensor) -> torch.Tensor:
        if cached_edges is not None:
            return model(data, masks, cached_layer_edges=cached_edges)
        return model(data, masks)

    # Batch-evaluate 1-seed spread for all candidates
    initial_spreads: List[float] = []
    for i in range(0, len(candidates), batch_size):
        chunk = candidates[i : i + batch_size]
        masks = torch.zeros((len(chunk), data.num_nodes), dtype=torch.float32, device=device)
        for row, node_id in enumerate(chunk):
            masks[row, node_id] = 1.0
        preds = _run_model(masks).detach().cpu().numpy().tolist()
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
            # Batch-evaluate top stale candidates together for fast vectorized inference
            stale_nodes = [u]
            while heap and len(stale_nodes) < batch_size and heap[0][2] < len(seeds):
                _, u2, _ = heapq.heappop(heap)
                stale_nodes.append(u2)

            test_masks = base_mask.repeat(len(stale_nodes), 1)
            for row, cand_u in enumerate(stale_nodes):
                test_masks[row, cand_u] = 1.0
            new_spreads = _run_model(test_masks).detach().cpu().numpy().tolist()
            neural_evals += len(stale_nodes)
            for cand_u, new_sp in zip(stale_nodes, new_spreads):
                mg = max(0.0, float(new_sp) - current_spread)
                heapq.heappush(heap, (-mg, cand_u, len(seeds)))

    elapsed = time.perf_counter() - t0
    info = {
        "neural_evaluations": float(neural_evals),
        "predicted_spread": float(current_spread),
        "candidates": float(len(candidates)),
    }
    return seeds, elapsed, info


def build_glie_gt_lite(gate_hops: int = 4, use_learned_decay: bool = False) -> GLIEGraphTransformer:
    """Lightweight GLIE-GT configuration (d=32, L=2 layers, H=2 heads) for lower CPU latency & memory."""
    return GLIEGraphTransformer(
        in_dim=6,
        hidden_dim=32,
        num_layers=2,
        num_heads=2,
        dropout=0.1,
        gate_hops=gate_hops,
        use_learned_decay=use_learned_decay,
    )


def _candidate_audience_overlap(
    nbr_weights: List[Tuple[np.ndarray, np.ndarray]],
    u: int,
    block_audience: set[int],
    nbr_2hop: Optional[List[set[int]]] = None,
    overlap_hops: int = 1,
) -> Tuple[float, float]:
    """
    Return (overlap_ratio, expected_overlap_mass) between candidate `u` and active audience set.
    Supports 1-hop weighted probability overlap and 2-hop neighborhood Jaccard/containment overlap.
    """
    nbrs, probs = nbr_weights[u]
    if overlap_hops >= 2 and nbr_2hop is not None:
        s2 = nbr_2hop[u]
        if not s2:
            return 0.0, 0.0
        inter = len(s2 & block_audience)
        return float(inter) / float(len(s2)), float(inter)
    if len(nbrs) == 0:
        return 0.0, 0.0
    total_w = float(probs.sum())
    if total_w <= 1e-8:
        return 0.0, 0.0
    ov_w = float(sum(float(w) for v, w in zip(nbrs.tolist(), probs.tolist()) if v in block_audience))
    return ov_w / total_w, ov_w


def precompute_selector_cache(
    model: nn.Module,
    G: nx.DiGraph,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
    prev_node_state: Optional[torch.Tensor] = None,
    device: str = "cpu",
    memory_mode: str = "all",
    build_2hop: bool = False,
) -> Dict[str, object]:
    """
    Priority 7: Precompute and cache invariant graph tensors, CSR adjacency, edge attention
    terms, and neighbor lists so repeated selections on the same graph skip redundant work.
    """
    model.eval()
    data = graph_to_tensor_data(
        G, prev_seed_mask, prev_out_deg, prev_node_state=prev_node_state, device=device, memory_mode=memory_mode
    )
    with torch.no_grad():
        cached_edges = model.precompute_graph_cache(data) if hasattr(model, "precompute_graph_cache") else None
    nbr_weights = data.get_out_neighbor_weights()
    nbr_2hop = data.get_two_hop_audiences() if build_2hop else None
    return {
        "data": data,
        "cached_edges": cached_edges,
        "nbr_weights": nbr_weights,
        "nbr_2hop": nbr_2hop,
    }


def _shortlist_candidates_diverse(
    scores: np.ndarray,
    allowed_sorted: List[int],
    nbr_weights: List[Tuple[np.ndarray, np.ndarray]],
    filter_k: int,
    prune_overlap_threshold: Optional[float] = None,
) -> List[int]:
    """Select top-`filter_k` candidates while optionally suppressing high-overlap clones."""
    if prune_overlap_threshold is None or prune_overlap_threshold >= 0.999:
        return allowed_sorted[: min(filter_k, len(allowed_sorted))]
    kept: List[int] = []
    deferred: List[int] = []
    seen_aud: set[int] = set()
    for u in allowed_sorted:
        if len(kept) >= filter_k:
            break
        ov_r, _ = _candidate_audience_overlap(nbr_weights, u, seen_aud)
        if not kept or ov_r <= prune_overlap_threshold:
            kept.append(u)
            un, _ = nbr_weights[u]
            seen_aud.add(u)
            seen_aud.update(un.tolist())
        else:
            deferred.append(u)
    if len(kept) < filter_k and deferred:
        kept.extend(deferred[: filter_k - len(kept)])
    return kept


def glie_gt_hybrid_select(
    model: nn.Module,
    G: nx.DiGraph,
    k: int,
    filter_k: int = 100,
    mc_sims: int = 150,
    seed: int = 42,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
    prev_node_state: Optional[torch.Tensor] = None,
    device: str = "cpu",
    eligible_nodes: Optional[List[int]] = None,
    memory_mode: str = "all",
    simulator=None,
    staged_refresh: bool = True,
    prune_overlap_threshold: Optional[float] = 0.65,
    local_swap_refinement: bool = False,
    max_swaps: int = 2,
    graph_cache: Optional[Dict[str, object]] = None,
) -> Tuple[List[int], float, Dict]:
    """
    Improved GLIE-GT Hybrid (Priorities 3, 4, 7, 9 + Constant-IC Fix):
      1. Stage 1 gradient pass ranks all N vertices at S=empty (+ optional overlap pruning).
      2. Optional Stage 2 residual gradient pass conditioned on top anchor picks prevents cluster collapse
         under uniform Constant-IC probabilities.
      3. Runs Fixed-World CELF restricted strictly to the diverse <=`filter_k` neural shortlist.
      4. Optional 1-swap refinement checks if replacing the weakest seed raises fixed-world spread.
    """
    from src.baselines import celf_seeds
    from src.ic_simulator import FastICGraph
    from src.live_edges import paired_spreads

    t0 = time.perf_counter()
    model.eval()
    if graph_cache is not None:
        data = graph_cache["data"]  # type: ignore[assignment]
        cached_edges = graph_cache["cached_edges"]
        nbr_weights = graph_cache["nbr_weights"]
    else:
        data = graph_to_tensor_data(
            G, prev_seed_mask, prev_out_deg, prev_node_state=prev_node_state, device=device, memory_mode=memory_mode
        )
        with torch.no_grad():
            cached_edges = model.precompute_graph_cache(data) if hasattr(model, "precompute_graph_cache") else None
        nbr_weights = data.get_out_neighbor_weights()
    n = data.num_nodes
    allowed_set = set(range(n)) if eligible_nodes is None else {int(u) for u in eligible_nodes if 0 <= int(u) < n}
    allowed_list = sorted(allowed_set)
    if n == 0 or k <= 0 or not allowed_list:
        return [], round(time.perf_counter() - t0, 4), {
            "status": "no_eligible_candidates",
            "eligible_count": len(allowed_list),
            "neural_filter_sec": 0.0,
            "celf_verify_sec": 0.0,
        }

    def _grad_pass(mask_tensor: torch.Tensor) -> np.ndarray:
        s_in = mask_tensor.clone().detach().requires_grad_(True)
        with torch.enable_grad():
            pred = (
                model(data, s_in, cached_layer_edges=cached_edges).sum()
                if cached_edges is not None
                else model(data, s_in).sum()
            )
            (g_t,) = torch.autograd.grad(pred, s_in)
        return g_t.detach().squeeze(0).cpu().numpy()

    seed_in = torch.zeros((1, n), dtype=torch.float32, device=device)
    scores1 = _grad_pass(seed_in)
    sorted1 = sorted(allowed_list, key=lambda u: float(scores1[u]), reverse=True)

    if staged_refresh and len(allowed_list) > 20 and k >= 4:
        half_k = max(25, filter_k // 2)
        pool1 = _shortlist_candidates_diverse(scores1, sorted1, nbr_weights, half_k, prune_overlap_threshold)
        anchors = pool1[: max(1, min(len(pool1), k // 4))]
        res_mask = torch.zeros((1, n), dtype=torch.float32, device=device)
        res_mask[0, anchors] = 1.0
        scores2 = _grad_pass(res_mask)
        pool1_set = set(pool1)
        rem_allowed = [u for u in allowed_list if u not in pool1_set]
        sorted2 = sorted(rem_allowed, key=lambda u: float(scores2[u]), reverse=True)
        pool2 = _shortlist_candidates_diverse(scores2, sorted2, nbr_weights, filter_k - len(pool1), prune_overlap_threshold)
        filtered = (pool1 + pool2)[: min(filter_k, len(allowed_list))]
    else:
        filtered = _shortlist_candidates_diverse(scores1, sorted1, nbr_weights, filter_k, prune_overlap_threshold)
    neural_filter_sec = time.perf_counter() - t0

    t_celf0 = time.perf_counter()
    seeds, _, celf_stats = celf_seeds(
        G,
        k,
        mc_sims=mc_sims,
        seed=seed,
        candidate_limit=len(filtered),
        eligible_nodes=filtered,
        simulator=simulator,
    )
    swaps_applied = 0
    if local_swap_refinement and len(seeds) >= 2 and len(filtered) > len(seeds):
        sim_obj = simulator if simulator is not None else FastICGraph(G)
        unused = [u for u in filtered if u not in set(seeds)][:8]
        for _ in range(max_swaps):
            if not unused:
                break
            cur_sp = paired_spreads(sim_obj, [seeds], trials=mc_sims, seed=seed + 77)[0]
            leave_one = [[s for i, s in enumerate(seeds) if i != idx] for idx in range(len(seeds))]
            lo_sp = paired_spreads(sim_obj, leave_one, trials=mc_sims, seed=seed + 77)
            weak_pos = int(np.argmax(lo_sp))  # removing this seed leaves highest residual spread -> weakest contributor
            base_wo = leave_one[weak_pos]
            cand_sets = [base_wo + [c] for c in unused]
            cand_sp = paired_spreads(sim_obj, cand_sets, trials=mc_sims, seed=seed + 77)
            best_c_idx = int(np.argmax(cand_sp))
            if float(cand_sp[best_c_idx]) > float(cur_sp) + 1e-4:
                old_u = seeds[weak_pos]
                new_u = unused[best_c_idx]
                seeds[weak_pos] = new_u
                unused[best_c_idx] = old_u
                swaps_applied += 1
            else:
                break

    celf_verify_sec = time.perf_counter() - t_celf0
    total_sec = time.perf_counter() - t0
    return seeds, total_sec, {
        "neural_filter_sec": round(neural_filter_sec, 4),
        "celf_verify_sec": round(celf_verify_sec, 4),
        "filter_k": len(filtered),
        "swaps_applied": swaps_applied,
        **celf_stats,
    }


def glie_gt_lite_adaptive_hybrid_select(
    lite_model: nn.Module,
    G: nx.DiGraph,
    k: int,
    filter_k: int = 100,
    mc_sims: int = 150,
    seed: int = 42,
    device: str = "cpu",
    eligible_nodes: Optional[List[int]] = None,
    simulator=None,
    graph_cache: Optional[Dict[str, object]] = None,
) -> Tuple[List[int], float, Dict]:
    """
    Recommended GLIE-GT Lite Adaptive Hybrid Pipeline (Section 4):
      Distilled Lite Neural Ranker -> Multi-Stage Diverse Shortlist (overlap pruned) ->
      Restricted Fixed-World CELF -> 2-step Local Seed Swap Refinement.
    """
    return glie_gt_hybrid_select(
        lite_model,
        G,
        k,
        filter_k=filter_k,
        mc_sims=mc_sims,
        seed=seed,
        device=device,
        eligible_nodes=eligible_nodes,
        simulator=simulator,
        staged_refresh=True,
        prune_overlap_threshold=0.65,
        local_swap_refinement=True,
        max_swaps=2,
        graph_cache=graph_cache,
    )


def neural_adaptive_select(
    model: nn.Module,
    G: nx.DiGraph,
    k: int,
    prev_seed_mask: Optional[np.ndarray] = None,
    prev_out_deg: Optional[np.ndarray] = None,
    prev_node_state: Optional[torch.Tensor] = None,
    top_m_verify: int = 4,
    block_size: int = 1,
    device: str = "cpu",
    eligible_nodes: Optional[List[int]] = None,
    rescore_block: bool = False,
    cached_edges_override: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    adaptive_block: bool = False,
    overlap_threshold: float = 0.25,
    confidence_ratio: float = 0.85,
    max_block_size: int = 8,
    memory_mode: str = "all",
    overlap_lambda: float = 0.0,
    overlap_hops: int = 1,
    graph_cache: Optional[Dict[str, object]] = None,
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    Gradient-Guided Adaptive Neural Seed Selection (Full-Graph O(ceil(k/b)) Selection):
    At each greedy step until budget k:
      1. Computes exact gradient d(sigma_hat)/d(seed_mask) in 1 forward+backward pass.
      2. Verifies top-M highest-gradient candidate nodes in a single mini-batch, optionally subtracting
         audience overlap penalty `Score(v) = PredictedGain(v) - lambda * Overlap(v)`.
      3. Either commits fixed `block_size` nodes, runs 2-stage `rescore_block`, OR dynamically selects
         an overlap-aware step block size in {1..8} capped by 1/2-hop audience overlap and confidence margin.
    """
    t0 = time.perf_counter()
    model.eval()
    if graph_cache is not None:
        data = graph_cache["data"]  # type: ignore[assignment]
        cached_edges = cached_edges_override if cached_edges_override is not None else graph_cache["cached_edges"]
        nbr_weights = graph_cache.get("nbr_weights")
        nbr_2hop = graph_cache.get("nbr_2hop")
    else:
        data = graph_to_tensor_data(
            G, prev_seed_mask, prev_out_deg, prev_node_state=prev_node_state, device=device, memory_mode=memory_mode
        )
        if cached_edges_override is not None:
            cached_edges = cached_edges_override
        elif hasattr(model, "precompute_graph_cache"):
            with torch.no_grad():
                cached_edges = model.precompute_graph_cache(data)
        else:
            cached_edges = None
        nbr_weights = data.get_out_neighbor_weights() if (adaptive_block or overlap_lambda > 0.0) else None
        nbr_2hop = data.get_two_hop_audiences() if (overlap_hops >= 2 and (adaptive_block or overlap_lambda > 0.0)) else None
    n = data.num_nodes
    allowed_set = set(range(n)) if eligible_nodes is None else {int(u) for u in eligible_nodes if 0 <= int(u) < n}
    k_eff = min(max(0, int(k)), len(allowed_set))
    b_step = max(1, int(block_size))
    graph_prep_sec = time.perf_counter() - t0
    if n == 0 or k_eff == 0:
        return [], round(graph_prep_sec, 4), {
            "status": "no_eligible_candidates",
            "candidates": float(len(allowed_set)),
            "neural_evaluations": 0.0,
            "rounds": 0.0,
            "mean_block_size": 0.0,
            "block_sizes_history": [],
            "predicted_spread": 0.0,
            "graph_prep_sec": float(graph_prep_sec),
            "selection_sec": 0.0,
        }

    def _run_model(masks: torch.Tensor) -> torch.Tensor:
        if cached_edges is not None:
            return model(data, masks, cached_layer_edges=cached_edges)
        return model(data, masks)

    t_sel0 = time.perf_counter()
    seeds: List[int] = []
    chosen_set: set[int] = set()
    global_selected_aud: set[int] = set()
    disallowed = set(range(n)) - allowed_set
    base_mask = torch.zeros((1, n), dtype=torch.float32, device=device)
    neural_evals = 0
    rounds = 0
    current_spread = 0.0
    block_sizes_history: List[int] = []

    while len(seeds) < k_eff:
        rounds += 1
        seed_in = base_mask.clone().detach().requires_grad_(True)
        pred = _run_model(seed_in).sum()
        current_spread = float(pred.detach().item())
        (gradient,) = torch.autograd.grad(pred, seed_in)
        neural_evals += 1

        grad = gradient.detach().squeeze(0).cpu().numpy()
        for s in chosen_set | disallowed:
            grad[s] = -np.inf

        rem_budget = k_eff - len(seeds)
        rem_nodes = len(allowed_set) - len(chosen_set)
        pick_b = min(max_block_size if adaptive_block else b_step, rem_budget, rem_nodes)
        m_eff = min(max(top_m_verify, pick_b), rem_nodes)
        top_cands = np.argpartition(-grad, kth=m_eff - 1)[:m_eff].tolist()

        if m_eff == 1:
            picked = [int(top_cands[0])]
            with torch.no_grad():
                test_mask = base_mask.clone()
                test_mask[0, picked[0]] = 1.0
                current_spread = float(_run_model(test_mask).item())
                neural_evals += 1
        else:
            with torch.no_grad():
                batch_masks = base_mask.repeat(m_eff, 1)
                for row, u in enumerate(top_cands):
                    batch_masks[row, int(u)] = 1.0
                preds = _run_model(batch_masks).detach().cpu().numpy()
                neural_evals += m_eff

                # Priority 4: Score(v) = PredictedGain(v) - lambda * Overlap(v) against chosen audience
                if overlap_lambda > 0.0 and nbr_weights is not None and global_selected_aud:
                    pen_scores = np.array(
                        [
                            float(preds[idx] - current_spread)
                            - overlap_lambda
                            * _candidate_audience_overlap(
                                nbr_weights, int(u), global_selected_aud, nbr_2hop=nbr_2hop, overlap_hops=overlap_hops
                            )[1]
                            for idx, u in enumerate(top_cands)
                        ],
                        dtype=np.float64,
                    )
                else:
                    pen_scores = preds - current_spread

                if adaptive_block and nbr_weights is not None:
                    order = np.argsort(-pen_scores)
                    first_idx = int(order[0])
                    first_u = int(top_cands[first_idx])
                    first_gain = max(1e-6, float(pen_scores[first_idx]))
                    picked = [first_u]
                    first_aud = (
                        nbr_2hop[first_u]
                        if (overlap_hops >= 2 and nbr_2hop is not None)
                        else set(nbr_weights[first_u][0].tolist())
                    )
                    block_audience = set(global_selected_aud) | {first_u} | first_aud
                    for oidx in order[1:]:
                        if len(picked) >= pick_b:
                            break
                        cand_u = int(top_cands[int(oidx)])
                        cand_gain = max(0.0, float(pen_scores[int(oidx)]))
                        ov_ratio, _ = _candidate_audience_overlap(
                            nbr_weights, cand_u, block_audience, nbr_2hop=nbr_2hop, overlap_hops=overlap_hops
                        )
                        if (cand_gain / first_gain) >= confidence_ratio and ov_ratio <= overlap_threshold:
                            picked.append(cand_u)
                            cand_aud = (
                                nbr_2hop[cand_u]
                                if (overlap_hops >= 2 and nbr_2hop is not None)
                                else set(nbr_weights[cand_u][0].tolist())
                            )
                            block_audience.add(cand_u)
                            block_audience.update(cand_aud)
                        else:
                            break
                elif rescore_block and pick_b > 1:
                    first_idx = int(np.argmax(pen_scores))
                    first_u = int(top_cands[first_idx])
                    picked = [first_u]
                    work_mask = base_mask.clone()
                    work_mask[0, first_u] = 1.0
                    rem_cands = [int(u) for idx, u in enumerate(top_cands) if idx != first_idx]
                    rem_need = min(pick_b - 1, len(rem_cands))
                    if rem_need > 0:
                        rescore_masks = work_mask.repeat(len(rem_cands), 1)
                        for row, u in enumerate(rem_cands):
                            rescore_masks[row, u] = 1.0
                        rescore_preds = _run_model(rescore_masks).detach().cpu().numpy()
                        neural_evals += len(rem_cands)
                        sub_order = np.argsort(-rescore_preds)[:rem_need]
                        for sidx in sub_order:
                            picked.append(int(rem_cands[int(sidx)]))
                else:
                    order = np.argsort(-pen_scores)[:pick_b]
                    picked = [int(top_cands[int(idx)]) for idx in order]

        block_sizes_history.append(len(picked))
        for u in picked:
            seeds.append(u)
            chosen_set.add(u)
            base_mask[0, u] = 1.0
            if nbr_weights is not None:
                global_selected_aud.add(u)
                global_selected_aud.update(
                    nbr_2hop[u] if (overlap_hops >= 2 and nbr_2hop is not None) else nbr_weights[u][0].tolist()
                )

    if seeds:
        with torch.no_grad():
            current_spread = float(_run_model(base_mask).item())
        neural_evals += 1

    selection_sec = time.perf_counter() - t_sel0
    elapsed = time.perf_counter() - t0
    info: Dict[str, object] = {
        "neural_evaluations": float(neural_evals),
        "rounds": float(rounds),
        "mean_block_size": round(float(np.mean(block_sizes_history)), 2) if block_sizes_history else 1.0,
        "block_sizes_history": block_sizes_history,
        "predicted_spread": float(current_spread),
        "candidates": float(len(allowed_set)),
        "graph_prep_sec": float(graph_prep_sec),
        "selection_sec": float(selection_sec),
    }
    return seeds, elapsed, info


def _propagate_lhop_gate_marginal(
    fwd_csr,
    readout_r: np.ndarray,
    seeds: Optional[Sequence[int]] = None,
    hops: int = 4,
) -> np.ndarray:
    """
    Propagate exact analytical L-hop union-bound gate gradients holding `readout_r` fixed.
    At empty `seeds`, reduces to `1 + ((I + P)^L readout_r)`.
    """
    n = int(fwd_csr.shape[0])
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if not seeds:
        scores = readout_r.astype(np.float64, copy=True)
        for _ in range(hops):
            scores += fwd_csr @ scores
        return scores + 1.0

    s_vec = np.zeros(n, dtype=np.float64)
    for u in seeds:
        uid = int(u)
        if 0 <= uid < n:
            s_vec[uid] = 1.0
    if not s_vec.any():
        scores = readout_r.astype(np.float64, copy=True)
        for _ in range(hops):
            scores += fwd_csr @ scores
        return scores + 1.0

    u = s_vec.copy()
    u_layers = [u]
    p_stays: List[np.ndarray] = []

    for _ in range(hops):
        active = np.flatnonzero(u > 1e-12)
        if len(active) == 0:
            p_stay = np.ones(n, dtype=np.float64)
        else:
            sub = fwd_csr[active]
            row_u = np.repeat(u[active], np.diff(sub.indptr))
            q_edge = np.clip(sub.data.astype(np.float64) * row_u, 0.0, 0.999)
            agg_log = np.bincount(sub.indices, weights=np.log1p(-q_edge), minlength=n)
            p_stay = np.exp(agg_log)
        p_stays.append(p_stay)
        u = 1.0 - (1.0 - u) * p_stay
        u_layers.append(u)

    g = readout_r * (1.0 - s_vec)
    for l_idx in range(hops - 1, -1, -1):
        u_prev = u_layers[l_idx]
        u_curr = u_layers[l_idx + 1]
        alpha = g * (1.0 - u_curr)
        edge_grad = fwd_csr @ alpha
        active = np.flatnonzero(u_prev > 1e-12)
        if len(active) > 0:
            sub = fwd_csr[active]
            s_ptr = sub.indptr
            s_cols = sub.indices
            s_p = sub.data.astype(np.float64)
            row_u = np.repeat(u_prev[active], np.diff(s_ptr))
            pu = s_p * row_u
            scale = np.where(pu < 0.999, 1.0 / np.maximum(1e-9, 1.0 - pu), 0.0)
            diff_contrib = s_p * (scale - 1.0) * alpha[s_cols]
            row_sums = np.array(
                [diff_contrib[s_ptr[r] : s_ptr[r + 1]].sum() for r in range(len(active))],
                dtype=np.float64,
            )
            edge_grad[active] += row_sums
        g = g * p_stays[l_idx] + edge_grad

    return 1.0 - (u_layers[-1] * readout_r) + g


def four_hop_marginal_rank(
    fwd_csr,
    seeds: Optional[Sequence[int]] = None,
    hops: int = 4,
) -> np.ndarray:
    """
    Training-free analytical L-hop union-bound marginal influence score (constant readout = 1.0).
    Requires zero neural weights or forward passes, scaling purely in O(|V| + |E|) SciPy CSR ops.
    """
    n = int(fwd_csr.shape[0])
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    return _propagate_lhop_gate_marginal(fwd_csr, np.ones(n, dtype=np.float64), seeds=seeds, hops=hops)


@torch.no_grad()
def glie_gt_fast_marginal_rank(
    model: GLIEGraphTransformer,
    fwd_csr,
    rev_csr=None,
    seeds: Optional[Sequence[int]] = None,
    block_edges: int = 90000,
    unclamped_beta: Optional[float] = None,
) -> np.ndarray:
    """
    Approximate Seed-Conditioned Marginal Gate Gradient (@torch.no_grad()):
    Evaluates the seed-conditioned Transformer node discount `r(S)` once at `S` (treating `dr/ds`
    as zero) and propagates exact L-hop soft union-bound gate derivatives via `_propagate_lhop_gate_marginal`.
    Empirically achieves >0.9999 correlation against full PyTorch autograd on held-out graphs.
    """
    model.eval()
    n = int(fwd_csr.shape[0])
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    if rev_csr is None:
        rev_csr = fwd_csr.T.tocsr().astype(np.float32)
        rev_csr.sort_indices()

    s_vec = np.zeros(n, dtype=np.float32)
    if seeds:
        for u in seeds:
            uid = int(u)
            if 0 <= uid < n:
                s_vec[uid] = 1.0

    w = np.asarray(fwd_csr.sum(axis=1)).ravel().astype(np.float32)
    out_d = np.diff(fwd_csr.indptr).astype(np.float32)
    in_d = np.diff(rev_csr.indptr).astype(np.float32)
    w2 = (w + fwd_csr @ w).astype(np.float32)
    feats = np.stack(
        [
            s_vec,
            np.log1p(w) / 5.0,
            np.log1p(out_d) / 8.0,
            np.log1p(in_d) / 8.0,
            np.log1p(w2) / 6.0,
            np.zeros_like(w),
        ],
        axis=1,
    ).astype(np.float32)

    in_w = model.input_proj.weight.detach().cpu()
    in_b = model.input_proj.bias.detach().cpu()
    h0 = F.gelu(F.linear(torch.from_numpy(feats), in_w, in_b))
    h = h0
    ptr = rev_csr.indptr
    rev_idx = rev_csr.indices
    rev_prob = rev_csr.data

    for layer in model.gt_layers:
        out = torch.empty_like(h)
        num_h = layer.num_heads
        head_d = layer.head_dim
        start = 0
        while start < n:
            stop = int(
                min(
                    n,
                    start + 20000,
                    max(start + 1, int(np.searchsorted(ptr, ptr[start] + block_edges, side="right")) - 1),
                )
            )
            b = stop - start
            sl = slice(int(ptr[start]), int(ptr[stop]))
            s_idx = torch.from_numpy(rev_idx[sl].astype(np.int64))
            deg_b = np.diff(ptr[start : stop + 1])
            t_idx = torch.from_numpy(np.repeat(np.arange(b, dtype=np.int64), deg_b))
            p_vals = torch.from_numpy(rev_prob[sl].astype(np.float32))

            old = h[start:stop]
            inp = h[s_idx]
            u_cat = torch.cat((inp, old), dim=0)
            target = torch.cat((t_idx, torch.arange(b, dtype=torch.long)), dim=0)
            pp = torch.cat((p_vals, torch.ones(b, dtype=torch.float32)), dim=0)
            edge_feat = torch.stack((pp, torch.log1p(pp)), dim=1)
            bias, gates = layer.precompute_edge_terms(edge_feat)

            q = layer.q_proj(old).view(b, num_h, head_d)[target]
            k_vec = layer.k_proj(u_cat).view(-1, num_h, head_d)
            v_vec = layer.v_proj(u_cat).view(-1, num_h, head_d)
            logits = (q * k_vec).sum(dim=-1) / math.sqrt(head_d) + bias
            att = _edge_softmax(logits.unsqueeze(0), target, b).squeeze(0)
            msg = v_vec * (att * gates).unsqueeze(-1)
            agg = torch.zeros_like(old).index_add_(0, target, msg.reshape(-1, num_h * head_d))
            x = layer.norm1(old + layer.out_proj(agg))
            y = layer.norm2(x + layer.ffn(x))
            skip = torch.zeros_like(old).index_add_(0, t_idx, inp * p_vals.unsqueeze(-1))
            g_mix = torch.sigmoid(model.diff_gate(torch.cat((y, skip), dim=-1)))
            out[start:stop] = g_mix * y + (1.0 - g_mix) * skip
            start = stop
        h = out

    logits = np.empty(n, dtype=np.float64)
    for j in range(0, n, 20000):
        sl = slice(j, min(n, j + 20000))
        logits[sl] = model.node_readout(torch.cat((h0[sl], h[sl]), dim=-1)).flatten().numpy()
    if unclamped_beta is None:
        readout_r = 1.05 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))
    else:
        centered = logits - float(np.mean(logits))
        readout_r = np.exp(np.clip(float(unclamped_beta) * centered, -2.5, 2.5))

    return _propagate_lhop_gate_marginal(fwd_csr, readout_r, seeds=seeds, hops=model.gate_hops)


@torch.no_grad()
def glie_gt_fast_empty_mask_rank(
    model: GLIEGraphTransformer,
    fwd_csr,
    rev_csr=None,
    block_edges: int = 90000,
) -> np.ndarray:
    """Zero-mask marginal gradient ranking delegating to exact `glie_gt_fast_marginal_rank(..., seeds=None)`."""
    return glie_gt_fast_marginal_rank(model, fwd_csr, rev_csr=rev_csr, seeds=None, block_edges=block_edges)


RR_DEFAULT_CONFIG: Dict[str, object] = {
    "checkpoint": "glie_gt_lite_rr.pt",
    "neural_k": 100,
    "two_hop_k": 150,
    "deg_k": 25,
    "pr_k": 25,
    "eps": 0.25,
    "max_rr": 40000,
    "fixed_rr": 0,
    "num_threads": 8,
}

_RR_SCORE_CACHE: Dict[str, Dict[str, object]] = {}


def _rr_cache_key(fwd_csr, model: Optional[nn.Module], eligible_mask: Optional[np.ndarray]) -> str:
    import hashlib

    h = hashlib.blake2b(digest_size=16)
    h.update(f"{fwd_csr.shape[0]}:{fwd_csr.nnz}".encode("utf-8"))
    h.update(fwd_csr.indptr.tobytes())
    if fwd_csr.nnz > 0:
        h.update(fwd_csr.indices.tobytes())
        h.update(fwd_csr.data.tobytes())
    if model is not None:
        for p in model.parameters():
            h.update(p.detach().cpu().numpy().tobytes())
    if eligible_mask is not None:
        h.update(np.packbits(eligible_mask.astype(np.uint8)).tobytes())
        h.update(str(int(eligible_mask.sum())).encode("utf-8"))
    return h.hexdigest()


def clear_rr_score_cache() -> None:
    _RR_SCORE_CACHE.clear()


def _resolve_fwd_rev_csr(G: Optional[nx.DiGraph], fwd_csr=None, rev_csr=None):
    """Return `(fwd_csr, rev_csr)` from prebuilt CSR matrices or a NetworkX DiGraph."""
    if fwd_csr is not None and rev_csr is not None:
        return fwd_csr, rev_csr
    from src.rr_native import build_fwd_rev_csr

    if fwd_csr is not None:
        rev = fwd_csr.T.tocsr().astype(np.float32)
        rev.sort_indices()
        return fwd_csr, rev
    if G is None:
        raise ValueError("Provide either `G` or `(fwd_csr, rev_csr)`.")
    return build_fwd_rev_csr(G)


def glie_gt_rr_select(
    model: Optional[nn.Module],
    G: Optional[nx.DiGraph] = None,
    fwd_csr=None,
    rev_csr=None,
    k: int = 20,
    neural_k: int = int(RR_DEFAULT_CONFIG["neural_k"]),
    deg_k: int = int(RR_DEFAULT_CONFIG["deg_k"]),
    pr_k: int = int(RR_DEFAULT_CONFIG["pr_k"]),
    two_hop_k: int = int(RR_DEFAULT_CONFIG["two_hop_k"]),
    four_hop_k: int = 0,
    gate_hops: int = 4,
    use_neural: bool = True,
    use_structural: bool = True,
    eps: float = float(RR_DEFAULT_CONFIG["eps"]),
    max_rr: int = int(RR_DEFAULT_CONFIG["max_rr"]),
    num_threads: int = 1,
    seed: int = 42,
    fixed_rr: int = int(RR_DEFAULT_CONFIG["fixed_rr"]),
    eligible_nodes: Optional[List[int]] = None,
    cached_neural_scores: Optional[np.ndarray] = None,
    cached_struct: Optional[Dict[str, np.ndarray]] = None,
    use_cache: bool = False,
    overlap_swap: bool = False,
    swap_candidates: int = 32,
    swap_trials: int = 100,
    swap_rounds: int = 1,
    two_stage_neural: bool = False,
    swap_mode: str = "auto",
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    GLIE-GT-RR: Hybrid Multi-Source Candidate Pool + Parallel C++ CSR RR Coverage.
    Combines top `neural_k` (GLIE-GT-Lite), `deg_k` (weighted out-degree),
    `pr_k` (reverse PageRank), and `two_hop_k` (2-hop influence) into a deduplicated
    <=300 candidate pool and selects k seeds via restricted C++ RR max-coverage.
    Setting `use_neural=False` yields the exact Structural-RR ablation baseline.
    """
    from src.rr_native import (
        build_fwd_rev_csr,
        candidate_rr_seeds,
        csr_reverse_pagerank,
        csr_two_hop_scores,
        csr_weighted_degree_scores,
        paired_spread_csr_eval,
    )

    t0 = time.perf_counter()
    fwd_csr, rev_csr = _resolve_fwd_rev_csr(G, fwd_csr=fwd_csr, rev_csr=rev_csr)
    n = int(fwd_csr.shape[0])
    prep_sec = time.perf_counter() - t0

    if n <= 0 or k <= 0:
        return [], round(time.perf_counter() - t0, 4), {
            "status": "empty_graph_or_budget",
            "prep_sec": round(prep_sec, 4),
            "neural_sec": 0.0,
            "struct_sec": 0.0,
            "rr_sec": 0.0,
            "shortlist_size": 0,
            "eligible_count": 0,
            "neural_unique": 0,
            "neural_selected_in_final": [],
            "neural_selected_count": 0,
            "rr_sets": 0,
            "num_threads": num_threads,
            "cache_hit": False,
        }

    allowed_mask = None
    if eligible_nodes is not None:
        allowed_mask = np.zeros(n, dtype=bool)
        for u in eligible_nodes:
            uid = int(u)
            if 0 <= uid < n:
                allowed_mask[uid] = True
    eligible_count = n if allowed_mask is None else int(allowed_mask.sum())
    if eligible_count == 0:
        return [], round(time.perf_counter() - t0, 4), {
            "status": "no_eligible_candidates",
            "prep_sec": round(prep_sec, 4),
            "neural_sec": 0.0,
            "struct_sec": 0.0,
            "rr_sec": 0.0,
            "shortlist_size": 0,
            "eligible_count": 0,
            "neural_unique": 0,
            "neural_selected_in_final": [],
            "neural_selected_count": 0,
            "rr_sets": 0,
            "num_threads": num_threads,
            "cache_hit": False,
        }

    neural_active = bool(use_neural and model is not None and neural_k > 0)
    struct_active = bool(use_structural and (deg_k > 0 or pr_k > 0 or two_hop_k > 0 or four_hop_k > 0))
    if not neural_active and not struct_active:
        return [], round(time.perf_counter() - t0, 4), {
            "status": "no_scoring_sources_enabled",
            "prep_sec": round(prep_sec, 4),
            "neural_sec": 0.0,
            "struct_sec": 0.0,
            "rr_sec": 0.0,
            "shortlist_size": 0,
            "eligible_count": eligible_count,
            "neural_unique": 0,
            "neural_selected_in_final": [],
            "neural_selected_count": 0,
            "rr_sets": 0,
            "num_threads": num_threads,
            "cache_hit": False,
        }

    def _top_idx(arr: Optional[np.ndarray], take: int) -> List[int]:
        if arr is None or take <= 0:
            return []
        take_eff = min(int(take), eligible_count)
        vals = arr if allowed_mask is None else np.where(allowed_mask, arr, -np.inf)
        top = np.argpartition(-vals, kth=take_eff - 1)[:take_eff]
        top = top[np.argsort(-vals[top], kind="stable")]
        return [int(x) for x in top if vals[int(x)] > -np.inf]

    cache_hit = False
    cache_entry = None
    cache_k = None
    if use_cache:
        cache_k = _rr_cache_key(fwd_csr, model if neural_active else None, allowed_mask)
        cache_entry = _RR_SCORE_CACHE.get(cache_k)

    neural_sec = 0.0
    neural_scores = None
    if neural_active:
        tn0 = time.perf_counter()
        if cached_neural_scores is not None:
            neural_scores = cached_neural_scores
        elif cache_entry is not None and "neural" in cache_entry:
            neural_scores = cache_entry["neural"]  # type: ignore[assignment]
            cache_hit = True
        else:
            neural_scores = glie_gt_fast_empty_mask_rank(model, fwd_csr, rev_csr)
            if use_cache and cache_k is not None:
                _RR_SCORE_CACHE.setdefault(cache_k, {})["neural"] = neural_scores
        neural_sec = time.perf_counter() - tn0

    struct_sec = 0.0
    w_deg = pr = two_h = four_h = None
    if struct_active:
        ts0 = time.perf_counter()
        if cached_struct is not None:
            w_deg = cached_struct.get("deg")
            pr = cached_struct.get("pr")
            two_h = cached_struct.get("two_hop")
            four_h = cached_struct.get("four_hop")
        elif cache_entry is not None and "struct" in cache_entry:
            sc = cache_entry["struct"]  # type: ignore[assignment]
            if deg_k > 0 and sc.get("deg") is not None:
                w_deg = sc["deg"]
                cache_hit = True
            if two_hop_k > 0 and sc.get("two_hop") is not None:
                two_h = sc["two_hop"]
                cache_hit = True
            if pr_k > 0 and sc.get("pr") is not None:
                pr = sc["pr"]
                cache_hit = True
            if four_hop_k > 0 and sc.get("four_hop") is not None:
                four_h = sc["four_hop"]
                cache_hit = True

        # Always compute any missing required structural arrays (fixes partial-cache starvation bug)
        if deg_k > 0 and w_deg is None:
            w_deg = csr_weighted_degree_scores(fwd_csr)
        if two_hop_k > 0 and two_h is None:
            two_h = csr_two_hop_scores(fwd_csr)
        if pr_k > 0 and pr is None:
            pr = csr_reverse_pagerank(rev_csr)
        if four_hop_k > 0 and four_h is None:
            four_h = four_hop_marginal_rank(fwd_csr, seeds=None, hops=gate_hops)

        if use_cache and cache_k is not None:
            sc_store = _RR_SCORE_CACHE.setdefault(cache_k, {}).setdefault("struct", {})
            if w_deg is not None:
                sc_store["deg"] = w_deg
            if two_h is not None:
                sc_store["two_hop"] = two_h
            if pr is not None:
                sc_store["pr"] = pr
            if four_h is not None:
                sc_store["four_hop"] = four_h
        struct_sec = time.perf_counter() - ts0

    # Unique-quota pool construction: each source contributes up to its quota of DISTINCT nodes
    # so hubs duplicated across sources never starve deeper 2-hop or cross-community candidates.
    seen_pool: set[int] = set()
    shortlist: List[int] = []
    neural_top: List[int] = []

    def _add_unique(arr: Optional[np.ndarray], quota: int) -> List[int]:
        if arr is None or quota <= 0 or len(seen_pool) >= eligible_count:
            return []
        vals = arr if allowed_mask is None else np.where(allowed_mask, arr, -np.inf)
        scan = min(eligible_count, max(quota * 4, len(seen_pool) + quota + 32))
        top = np.argpartition(-vals, kth=scan - 1)[:scan]
        top = top[np.argsort(-vals[top], kind="stable")]
        added: List[int] = []
        for idx_u in top:
            u = int(idx_u)
            if vals[u] <= -np.inf:
                continue
            if allowed_mask is not None and not allowed_mask[u]:
                continue
            if u not in seen_pool:
                seen_pool.add(u)
                shortlist.append(u)
                added.append(u)
                if len(added) >= quota:
                    break
        return added

    if neural_scores is not None:
        neural_top = _add_unique(neural_scores, neural_k)
    if four_h is not None:
        _add_unique(four_h, four_hop_k)
    if two_h is not None:
        _add_unique(two_h, two_hop_k)
    if w_deg is not None:
        _add_unique(w_deg, deg_k)
    if pr is not None:
        _add_unique(pr, pr_k)

    struct_union = (
        set(_top_idx(four_h, four_hop_k))
        | set(_top_idx(two_h, two_hop_k))
        | set(_top_idx(w_deg, deg_k))
        | set(_top_idx(pr, pr_k))
    )
    neural_only_pool = set(neural_top) - struct_union
    neural_only_cnt = len(neural_only_pool)

    k_eff = min(int(k), len(shortlist))
    if two_stage_neural and neural_active and k_eff >= 4:
        k1 = k_eff // 2
        anchors, rr_sec1, rr_info1 = candidate_rr_seeds(
            rev_csr,
            shortlist,
            k=k1,
            eps=eps,
            seed=seed,
            max_rr=max_rr,
            num_threads=num_threads,
            fixed_rr=fixed_rr,
        )
        tn_cond0 = time.perf_counter()
        cond_scores = glie_gt_fast_marginal_rank(model, fwd_csr, rev_csr, seeds=anchors)
        neural_sec += time.perf_counter() - tn_cond0
        anchor_set = set(anchors)
        cond_ranked = [u for u in _top_idx(cond_scores, max(neural_k * 2, 120)) if u not in anchor_set]
        resid_pool = list(dict.fromkeys(anchors + cond_ranked + [u for u in shortlist if u not in anchor_set]))
        rem_needed = k_eff - len(anchors)
        # Re-solve conditional pool of full budget k_eff enriched by seed-conditioned residual picks
        seeds, rr_sec2, rr_info = candidate_rr_seeds(
            rev_csr,
            resid_pool,
            k=k_eff,
            eps=eps,
            seed=seed + 13,
            max_rr=max_rr,
            num_threads=num_threads,
            fixed_rr=fixed_rr,
        )
        rr_sec = rr_sec1 + rr_sec2
        rr_info["rr_sets"] = int(rr_info.get("rr_sets", 0)) + int(rr_info1.get("rr_sets", 0))
    else:
        seeds, rr_sec, rr_info = candidate_rr_seeds(
            rev_csr,
            shortlist,
            k=k_eff,
            eps=eps,
            seed=seed,
            max_rr=max_rr,
            num_threads=num_threads,
            fixed_rr=fixed_rr,
        )

    swap_sec = 0.0
    swap_delta = 0.0
    swap_accepted = False
    swap_mode_eff = "none"
    if overlap_swap and len(seeds) >= 2:
        tsw0 = time.perf_counter()
        if swap_mode == "auto":
            if neural_active and model is not None:
                swap_mode_eff = "neural_marginal"
            elif four_hop_k > 0:
                swap_mode_eff = "four_hop"
            else:
                swap_mode_eff = "structural"
        else:
            swap_mode_eff = swap_mode
        tried_weak: set[int] = set()
        for r_idx in range(max(1, int(swap_rounds))):
            # Leave-one-out marginal identification on weakest remaining RR seed
            loo_sets = [seeds[:i] + seeds[i + 1 :] for i in range(len(seeds))] + [seeds]
            loo_mat = paired_spread_csr_eval(
                fwd_csr, loo_sets, trials=max(40, swap_trials), seed=seed + 701 + r_idx * 17, num_threads=max(1, num_threads)
            )
            base_sp = float(loo_mat[-1].mean())
            marg = [
                (base_sp - float(loo_mat[i].mean())) if seeds[i] not in tried_weak else float("inf")
                for i in range(len(seeds))
            ]
            weak_idx = int(np.argmin(marg))
            if not np.isfinite(marg[weak_idx]):
                break
            weak_u = seeds[weak_idx]
            tried_weak.add(weak_u)
            rem_seeds = [s for i, s in enumerate(seeds) if i != weak_idx]

            # Coverage set of remaining seeds S \ {w}
            rem_aud = set(rem_seeds)
            for rs in rem_seeds:
                rem_aud.update(fwd_csr.indices[fwd_csr.indptr[rs] : fwd_csr.indptr[rs + 1]].tolist())

            if swap_mode_eff == "neural_marginal":
                tn_sw0 = time.perf_counter()
                marg_scores = glie_gt_fast_marginal_rank(model, fwd_csr, rev_csr, seeds=rem_seeds)
                neural_sec += time.perf_counter() - tn_sw0
                base_cands = _top_idx(marg_scores, max(swap_candidates * 2, 64))
                score_arr = marg_scores
            elif swap_mode_eff == "four_hop":
                # Training-free analytical 4-hop marginal calculation conditioned on S \ {w}
                marg_scores = four_hop_marginal_rank(fwd_csr, seeds=rem_seeds, hops=gate_hops)
                base_cands = _top_idx(marg_scores, max(swap_candidates * 2, 64))
                score_arr = marg_scores
            else:
                if two_h is None:
                    two_h = csr_two_hop_scores(fwd_csr)
                base_cands = [u for u in shortlist if u not in seeds] + _top_idx(two_h, max(swap_candidates * 2, 64))
                score_arr = two_h

            cand_pool_all = [u for u in dict.fromkeys(base_cands) if u not in seeds]
            scored_swaps = []
            for cu in cand_pool_all[: max(24, swap_candidates * 2)]:
                c_nbrs = fwd_csr.indices[fwd_csr.indptr[cu] : fwd_csr.indptr[cu + 1]]
                ov = float(sum(1 for nb in c_nbrs if int(nb) in rem_aud)) / max(1.0, float(len(c_nbrs)))
                scored_swaps.append((float(score_arr[cu]) * (1.0 - 0.35 * ov), cu))
            scored_swaps.sort(key=lambda x: x[0], reverse=True)
            alt_cands = [cu for _, cu in scored_swaps[: min(8, len(scored_swaps))]]
            if not alt_cands:
                break
            test_sets = [seeds] + [rem_seeds + [cu] for cu in alt_cands]
            sw_mat = paired_spread_csr_eval(
                fwd_csr, test_sets, trials=max(60, swap_trials), seed=seed + 907 + r_idx * 29, num_threads=max(1, num_threads)
            )
            best_i = int(np.argmax(sw_mat[1:].mean(axis=1))) + 1
            best_sp = float(sw_mat[best_i].mean())
            orig_sp = float(sw_mat[0].mean())
            if best_sp > orig_sp + 1e-6:
                seeds = test_sets[best_i]
                swap_delta += best_sp - orig_sp
                swap_accepted = True
        swap_sec = time.perf_counter() - tsw0

    neural_only_in_final = sorted(set(seeds) & neural_only_pool)
    total_sec = time.perf_counter() - t0
    return seeds, total_sec, {
        "status": "ok",
        "prep_sec": round(prep_sec, 4),
        "neural_sec": round(neural_sec, 4),
        "struct_sec": round(struct_sec, 4),
        "rr_sec": round(rr_sec, 4),
        "swap_sec": round(swap_sec, 4),
        "swap_mode": swap_mode_eff,
        "swap_accepted": swap_accepted,
        "swap_delta": round(float(swap_delta), 4),
        "shortlist_size": len(shortlist),
        "eligible_count": eligible_count,
        "neural_unique": neural_only_cnt,
        "neural_selected_in_final": neural_only_in_final,
        "neural_selected_count": len(neural_only_in_final),
        "rr_sets": rr_info["rr_sets"],
        "num_threads": num_threads,
        "fixed_rr": fixed_rr,
        "cache_hit": cache_hit,
    }


def structural_four_hop_rr_select(
    G: Optional[nx.DiGraph] = None,
    fwd_csr=None,
    rev_csr=None,
    k: int = 20,
    four_hop_k: int = 100,
    two_hop_k: int = 150,
    deg_k: int = 25,
    pr_k: int = 25,
    eps: float = float(RR_DEFAULT_CONFIG["eps"]),
    max_rr: int = int(RR_DEFAULT_CONFIG["max_rr"]),
    num_threads: int = 1,
    seed: int = 42,
    fixed_rr: int = 0,
    eligible_nodes: Optional[List[int]] = None,
    use_cache: bool = False,
    overlap_swap: bool = False,
    swap_candidates: int = 32,
    swap_trials: int = 60,
    swap_rounds: int = 2,
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    Training-Free Structural-RR + Analytical 4-Hop Refinement Algorithm:
    Zero neural training or PyTorch inference. Pools up to 300 candidates from
    analytical 4-hop influence (`four_hop_k`), 2-hop influence, weighted degree,
    and reverse PageRank, runs parallel C++ CSR RR coverage, and optionally applies
    seed-conditioned analytical 4-hop weak-seed swap refinement.
    """
    return glie_gt_rr_select(
        None,
        G=G,
        fwd_csr=fwd_csr,
        rev_csr=rev_csr,
        k=k,
        neural_k=0,
        four_hop_k=four_hop_k,
        two_hop_k=two_hop_k,
        deg_k=deg_k,
        pr_k=pr_k,
        use_neural=False,
        use_structural=True,
        eps=eps,
        max_rr=max_rr,
        num_threads=num_threads,
        seed=seed,
        fixed_rr=fixed_rr,
        eligible_nodes=eligible_nodes,
        use_cache=use_cache,
        overlap_swap=overlap_swap,
        swap_candidates=swap_candidates,
        swap_trials=swap_trials,
        swap_rounds=swap_rounds,
        swap_mode="four_hop",
    )


def adaptive_structural_rr_v1_select(
    G: Optional[nx.DiGraph] = None,
    fwd_csr=None,
    rev_csr=None,
    k: int = 20,
    eps: float = float(RR_DEFAULT_CONFIG["eps"]),
    seed: int = 42,
    max_rr: int = int(RR_DEFAULT_CONFIG["max_rr"]),
    num_threads: int = 8,
    fixed_rr: int = 0,
    eligible_nodes: Optional[List[int]] = None,
    rounds: int = 2,
    min_gain: int = 2,
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    Adaptive Structural-RR V1: fixed 150/75/75 structural candidate shortlist + parallel
    C++ CSR RR coverage + zero-MC in-memory `refine.hpp` swap refinement.
    """
    from src.rr_native import adaptive_structural_rr_v1_seeds

    t0 = time.perf_counter()
    fwd_csr, rev_csr = _resolve_fwd_rev_csr(G, fwd_csr=fwd_csr, rev_csr=rev_csr)
    if k <= 0 or fwd_csr.shape[0] <= 0:
        return [], round(time.perf_counter() - t0, 4), {"rr_sets": 0, "swaps": 0, "gain": 0}
    seeds, sel_sec, info = adaptive_structural_rr_v1_seeds(
        fwd_csr,
        rev_csr=rev_csr,
        k=k,
        eligible=eligible_nodes,
        eps=eps,
        seed=seed,
        max_rr=max_rr,
        num_threads=num_threads,
        fixed_rr=fixed_rr,
        rounds=rounds,
        min_gain=min_gain,
    )
    info["selection_sec"] = float(sel_sec)
    info["total_sec"] = round(time.perf_counter() - t0, 4)
    return seeds, float(sel_sec), info


def structural_decoder_select(
    G: nx.DiGraph,
    k: int,
    scorer: str = "four_hop",
    top_m_verify: int = 8,
    block_size: int = 1,
    adaptive_block: bool = False,
    overlap_threshold: float = 0.25,
    confidence_ratio: float = 0.85,
    max_block_size: int = 8,
    eligible_nodes: Optional[List[int]] = None,
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    Training-free analytical L-hop surrogate (`degree`: L=1, `two_hop`: L=2, `four_hop`: L=4)
    run through the EXACT same top-M marginal verification + overlap-aware adaptive
    block decoder as `neural_adaptive_select(..., adaptive_block=True)` for controlled
    5x3 Learning-vs-Structure attribution.
    """
    from src.rr_native import build_fwd_rev_csr

    hops_map = {"degree": 1, "two_hop": 2, "four_hop": 4}
    if scorer not in hops_map:
        raise ValueError(f"Unknown scorer '{scorer}'; use one of {tuple(hops_map)}")
    hops = hops_map[scorer]
    t0 = time.perf_counter()
    data = graph_to_tensor_data(G, device="cpu")
    nbr_weights = data.get_out_neighbor_weights()
    fwd_csr, _ = build_fwd_rev_csr(G)
    n = data.num_nodes
    allowed_set = set(range(n)) if eligible_nodes is None else {int(u) for u in eligible_nodes if 0 <= int(u) < n}
    k_eff = min(max(0, int(k)), len(allowed_set))
    if n == 0 or k_eff == 0:
        return [], 0.0, {"block_sizes_history": [], "mean_block_size": 0.0}

    def _eval_batch(masks: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            u_b = _compute_union_upper_bound(data.src, data.dst, data.edge_prob, masks, hops=hops)
            val = masks.sum(dim=1) + (u_b * (1.0 - masks)).sum(dim=1)
        return val.numpy()

    t_sel0 = time.perf_counter()
    seeds: List[int] = []
    chosen_set: set[int] = set()
    global_aud: set[int] = set()
    disallowed = set(range(n)) - allowed_set
    base_mask = torch.zeros((1, n), dtype=torch.float32)
    block_sizes_history: List[int] = []

    while len(seeds) < k_eff:
        current_val = float(_eval_batch(base_mask)[0])
        grad = four_hop_marginal_rank(fwd_csr, seeds=seeds, hops=hops)
        for s in chosen_set | disallowed:
            grad[s] = -np.inf

        rem_budget = k_eff - len(seeds)
        rem_nodes = len(allowed_set) - len(chosen_set)
        pick_b = min(max_block_size if adaptive_block else max(1, block_size), rem_budget, rem_nodes)
        m_eff = min(max(top_m_verify, pick_b), rem_nodes)
        top_cands = np.argpartition(-grad, kth=m_eff - 1)[:m_eff].tolist()

        if m_eff == 1:
            picked = [int(top_cands[0])]
        else:
            batch_masks = base_mask.repeat(m_eff, 1)
            for row, u in enumerate(top_cands):
                batch_masks[row, int(u)] = 1.0
            preds = _eval_batch(batch_masks)
            pen_scores = preds - current_val
            if adaptive_block:
                order = np.argsort(-pen_scores)
                first_idx = int(order[0])
                first_u = int(top_cands[first_idx])
                first_gain = max(1e-6, float(pen_scores[first_idx]))
                picked = [first_u]
                block_aud = set(global_aud) | {first_u} | set(nbr_weights[first_u][0].tolist())
                for oidx in order[1:]:
                    if len(picked) >= pick_b:
                        break
                    cand_u = int(top_cands[int(oidx)])
                    cand_gain = max(0.0, float(pen_scores[int(oidx)]))
                    ov_ratio, _ = _candidate_audience_overlap(nbr_weights, cand_u, block_aud, overlap_hops=1)
                    if (cand_gain / first_gain) >= confidence_ratio and ov_ratio <= overlap_threshold:
                        picked.append(cand_u)
                        block_aud.add(cand_u)
                        block_aud.update(nbr_weights[cand_u][0].tolist())
                    else:
                        break
            else:
                order = np.argsort(-pen_scores)[:pick_b]
                picked = [int(top_cands[int(idx)]) for idx in order]

        block_sizes_history.append(len(picked))
        for u in picked:
            seeds.append(u)
            chosen_set.add(u)
            base_mask[0, u] = 1.0
            global_aud.add(u)
            global_aud.update(nbr_weights[u][0].tolist())

    sel_sec = time.perf_counter() - t_sel0
    return seeds, time.perf_counter() - t0, {
        "block_sizes_history": block_sizes_history,
        "mean_block_size": round(float(np.mean(block_sizes_history)), 2) if block_sizes_history else 1.0,
        "selection_sec": float(sel_sec),
    }



def adaptive_structural_rr_v2_select(
    G: Optional[nx.DiGraph] = None,
    fwd_csr=None,
    rev_csr=None,
    k: int = 20,
    seed: int = 42,
    num_threads: int = 8,
    eligible_nodes: Optional[List[int]] = None,
    initial: int = 6000,
    step: int = 4000,
    cap: int = 22000,
    trials: int = 96,
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    Adaptive Structural-RR V2: score-decay adaptive candidate pool {100, 300, 600},
    batch early stopping up to `cap`, in-store swap proposal, and 96-trial paired normal check.
    """
    from src.rr_native import adaptive_structural_rr_v2_seeds

    t0 = time.perf_counter()
    fwd_csr, rev_csr = _resolve_fwd_rev_csr(G, fwd_csr=fwd_csr, rev_csr=rev_csr)
    if k <= 0 or fwd_csr.shape[0] <= 0:
        return [], round(time.perf_counter() - t0, 4), {"pool": 0, "rr_sets": 0, "accepted": False}
    seeds, sel_sec, info = adaptive_structural_rr_v2_seeds(
        fwd_csr,
        rev_csr=rev_csr,
        k=k,
        eligible=eligible_nodes,
        seed=seed,
        num_threads=num_threads,
        initial=initial,
        step=step,
        cap=cap,
        trials=trials,
    )
    info["selection_sec"] = float(sel_sec)
    info["total_sec"] = round(time.perf_counter() - t0, 4)
    return seeds, float(sel_sec), info


def structural_decoder_select(
    G: nx.DiGraph,
    k: int,
    scorer: str = "four_hop",
    top_m_verify: int = 8,
    block_size: int = 1,
    adaptive_block: bool = False,
    overlap_threshold: float = 0.25,
    confidence_ratio: float = 0.85,
    max_block_size: int = 8,
    eligible_nodes: Optional[List[int]] = None,
) -> Tuple[List[int], float, Dict[str, object]]:
    """
    Training-free analytical L-hop surrogate (`degree`: L=1, `two_hop`: L=2, `four_hop`: L=4)
    run through the EXACT same top-M marginal verification + overlap-aware adaptive
    block decoder as `neural_adaptive_select(..., adaptive_block=True)` for controlled
    5x3 Learning-vs-Structure attribution.
    """
    from src.rr_native import build_fwd_rev_csr

    hops_map = {"degree": 1, "two_hop": 2, "four_hop": 4}
    if scorer not in hops_map:
        raise ValueError(f"Unknown scorer '{scorer}'; use one of {tuple(hops_map)}")
    hops = hops_map[scorer]
    t0 = time.perf_counter()
    data = graph_to_tensor_data(G, device="cpu")
    nbr_weights = data.get_out_neighbor_weights()
    fwd_csr, _ = build_fwd_rev_csr(G)
    n = data.num_nodes
    allowed_set = set(range(n)) if eligible_nodes is None else {int(u) for u in eligible_nodes if 0 <= int(u) < n}
    k_eff = min(max(0, int(k)), len(allowed_set))
    if n == 0 or k_eff == 0:
        return [], 0.0, {"block_sizes_history": [], "mean_block_size": 0.0}

    def _eval_batch(masks: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            u_b = _compute_union_upper_bound(data.src, data.dst, data.edge_prob, masks, hops=hops)
            val = masks.sum(dim=1) + (u_b * (1.0 - masks)).sum(dim=1)
        return val.numpy()

    t_sel0 = time.perf_counter()
    seeds: List[int] = []
    chosen_set: set[int] = set()
    global_aud: set[int] = set()
    disallowed = set(range(n)) - allowed_set
    base_mask = torch.zeros((1, n), dtype=torch.float32)
    block_sizes_history: List[int] = []

    while len(seeds) < k_eff:
        current_val = float(_eval_batch(base_mask)[0])
        grad = four_hop_marginal_rank(fwd_csr, seeds=seeds, hops=hops)
        for s in chosen_set | disallowed:
            grad[s] = -np.inf

        rem_budget = k_eff - len(seeds)
        rem_nodes = len(allowed_set) - len(chosen_set)
        pick_b = min(max_block_size if adaptive_block else max(1, block_size), rem_budget, rem_nodes)
        m_eff = min(max(top_m_verify, pick_b), rem_nodes)
        top_cands = np.argpartition(-grad, kth=m_eff - 1)[:m_eff].tolist()

        if m_eff == 1:
            picked = [int(top_cands[0])]
        else:
            batch_masks = base_mask.repeat(m_eff, 1)
            for row, u in enumerate(top_cands):
                batch_masks[row, int(u)] = 1.0
            preds = _eval_batch(batch_masks)
            pen_scores = preds - current_val
            if adaptive_block:
                order = np.argsort(-pen_scores)
                first_idx = int(order[0])
                first_u = int(top_cands[first_idx])
                first_gain = max(1e-6, float(pen_scores[first_idx]))
                picked = [first_u]
                block_aud = set(global_aud) | {first_u} | set(nbr_weights[first_u][0].tolist())
                for oidx in order[1:]:
                    if len(picked) >= pick_b:
                        break
                    cand_u = int(top_cands[int(oidx)])
                    cand_gain = max(0.0, float(pen_scores[int(oidx)]))
                    ov_ratio, _ = _candidate_audience_overlap(nbr_weights, cand_u, block_aud, overlap_hops=1)
                    if (cand_gain / first_gain) >= confidence_ratio and ov_ratio <= overlap_threshold:
                        picked.append(cand_u)
                        block_aud.add(cand_u)
                        block_aud.update(nbr_weights[cand_u][0].tolist())
                    else:
                        break
            else:
                order = np.argsort(-pen_scores)[:pick_b]
                picked = [int(top_cands[int(idx)]) for idx in order]

        block_sizes_history.append(len(picked))
        for u in picked:
            seeds.append(u)
            chosen_set.add(u)
            base_mask[0, u] = 1.0
            global_aud.add(u)
            global_aud.update(nbr_weights[u][0].tolist())

    sel_sec = time.perf_counter() - t_sel0
    return seeds, time.perf_counter() - t0, {
        "block_sizes_history": block_sizes_history,
        "mean_block_size": round(float(np.mean(block_sizes_history)), 2) if block_sizes_history else 1.0,
        "selection_sec": float(sel_sec),
    }


