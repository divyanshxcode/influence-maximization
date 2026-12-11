"""Fine-tune pretrained ToupleGDD (Tripling) on Weighted Cascade graphs and evaluate on SNAP benchmarks."""

from __future__ import annotations

import json
import random
import sys
import time
from collections import deque
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data

ROOT_DIR = Path(__file__).resolve().parent.parent
TOUPLEGDD_DIR = Path(__file__).resolve().parent / "ToupleGDD"

sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(TOUPLEGDD_DIR))

import models as tgdd_models  # noqa: E402
from torch_scatter import scatter_max  # noqa: E402
from src.data_loader import generate_synthetic_training_graphs, load_static_graph  # noqa: E402
from src.ic_simulator import FastICGraph  # noqa: E402

DATASETS = ["ego-Facebook", "Wiki-Vote", "CA-HepTh", "CA-GrQc"]
BUDGET = 20
EVAL_MC = 400


def _make_tripling_batch(graphs, states, init_embeds, actions=None, device=torch.device("cpu")):
    data_list = []
    for i, (ei, ew, n) in enumerate(graphs):
        x = torch.cat((init_embeds[i], states[i].unsqueeze(dim=1)), dim=-1)
        y = actions[i].clone() if actions is not None else None
        data_list.append(Data(x=x, edge_index=ei, edge_weight=ew, y=y))
    batch = Batch.from_data_list(data_list).to(device)
    if actions is not None:
        # Adjust action indices across batched graphs
        offset = 0
        for i in range(1, len(graphs)):
            offset += graphs[i - 1][2]
            batch.y[i] += offset
    return batch


def main() -> None:
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[ToupleGDD-FT] Running on {device}")

    model = tgdd_models.Tripling(
        embed_dim=50, sgate_l1_dim=128, tgate_l1_dim=128, T=3, hidden_dims=[50, 50, 50], w_scale=0.01
    ).to(device)
    model.load_state_dict(torch.load(TOUPLEGDD_DIR / "tripling.ckpt", map_location=device, weights_only=True))

    target_net = tgdd_models.Tripling(
        embed_dim=50, sgate_l1_dim=128, tgate_l1_dim=128, T=3, hidden_dims=[50, 50, 50], w_scale=0.01
    ).to(device)
    target_net.load_state_dict(model.state_dict())
    target_net.eval()

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)

    # Synthetic WC graphs for RL fine-tuning
    train_nx = generate_synthetic_training_graphs(num_graphs=24, min_nodes=60, max_nodes=140, seed=555)
    train_graphs = []
    train_ics = []
    train_embeds = []
    for G in train_nx:
        n = G.number_of_nodes()
        edges = list(G.edges(data="weight"))
        ei = torch.tensor([(u, v) for u, v, _ in edges], dtype=torch.long).t().contiguous()
        ew = torch.tensor([float(w) for _, _, w in edges], dtype=torch.float32)
        emb = torch.empty((n, 100), dtype=torch.float32)
        torch.nn.init.normal_(emb)
        train_graphs.append((ei, ew, n))
        train_ics.append(FastICGraph(G))
        train_embeds.append(emb)

    replay = deque(maxlen=3000)
    gamma = 0.99
    rl_budget = 12
    t_ft0 = time.perf_counter()

    model.train()
    for ep in range(1, 251):
        g_idx = ep % len(train_graphs)
        ei, ew, n = train_graphs[g_idx]
        ic = train_ics[g_idx]
        emb = train_embeds[g_idx]
        state = torch.zeros(n, dtype=torch.float32)
        seeds: List[int] = []
        prev_sp = 0.0
        eps = max(0.05, 0.50 * (1.0 - ep / 250.0))

        for _ in range(rl_budget):
            avail = (state == 0).nonzero(as_tuple=False).view(-1)
            if random.random() < eps:
                action = int(avail[random.randrange(len(avail))].item())
            else:
                with torch.no_grad():
                    b = _make_tripling_batch([(ei, ew, n)], [state], [emb], device=device)
                    q = model(b).squeeze(dim=1).cpu()
                    q[state > 0.5] = -1e9
                    action = int(torch.argmax(q).item())
            next_state = state.clone()
            next_state[action] = 1.0
            seeds.append(action)
            cur_sp = ic.estimate_spread(seeds, mc_sims=100, seed=100 + ep)
            reward = (cur_sp - prev_sp) / float(n)
            prev_sp = cur_sp
            done = len(seeds) == rl_budget
            replay.append((g_idx, state.clone(), action, None if done else next_state.clone(), reward))
            state = next_state

        if len(replay) >= 16:
            for _ in range(2):
                batch_tr = random.sample(replay, 16)
                g_ids, st_b, act_b, nst_b, rew_b = zip(*batch_tr)
                b_curr = _make_tripling_batch(
                    [train_graphs[i] for i in g_ids],
                    list(st_b),
                    [train_embeds[i] for i in g_ids],
                    actions=[torch.tensor([a], dtype=torch.long) for a in act_b],
                    device=device,
                )
                q_sa = model(b_curr).squeeze(dim=1)

                non_final_idx = [i for i, ns in enumerate(nst_b) if ns is not None]
                next_q = torch.zeros(len(batch_tr), device=device)
                if non_final_idx:
                    with torch.no_grad():
                        nf_graphs = [train_graphs[g_ids[i]] for i in non_final_idx]
                        nf_states = [nst_b[i] for i in non_final_idx]
                        nf_embeds = [train_embeds[g_ids[i]] for i in non_final_idx]
                        b_next = _make_tripling_batch(nf_graphs, nf_states, nf_embeds, device=device)
                        mask_cat = torch.cat(nf_states).to(device)
                        q_all_next = target_net(b_next).squeeze(dim=1) + mask_cat * (-1e5)
                        max_next = scatter_max(q_all_next, b_next.batch)[0].clamp_(min=0.0)
                        next_q[non_final_idx] = max_next

                target = torch.tensor(rew_b, dtype=torch.float32, device=device) + gamma * next_q
                loss = F.smooth_l1_loss(q_sa, target)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

        if ep % 20 == 0:
            target_net.load_state_dict(model.state_dict())

    ft_sec = round(time.perf_counter() - t_ft0, 2)
    print(f"[ToupleGDD-FT] Completed 250 WC RL episodes in {ft_sec}s")

    model.eval()
    out = {"finetune_time_sec": ft_sec, "eval": {}}
    for ds in DATASETS:
        G = load_static_graph(ds)
        ic = FastICGraph(G)
        edges = list(G.edges(data="weight"))
        ei = torch.tensor([(u, v) for u, v, _ in edges], dtype=torch.long).t().contiguous()
        ew = torch.tensor([float(w) for _, _, w in edges], dtype=torch.float32)
        n = G.number_of_nodes()
        torch.manual_seed(123)
        emb = torch.empty((n, 100), dtype=torch.float32)
        torch.nn.init.normal_(emb)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        state = torch.zeros(n, dtype=torch.float32)
        seeds = []
        with torch.no_grad():
            for _ in range(BUDGET):
                b = _make_tripling_batch([(ei, ew, n)], [state], [emb], device=device)
                q = model(b).squeeze(dim=1)
                q[state > 0.5] = -1e9
                act = int(torch.argmax(q).item())
                seeds.append(act)
                state[act] = 1.0
        if device.type == "cuda":
            torch.cuda.synchronize()
        rt = round(time.perf_counter() - t0, 4)

        cpu_model = model.to(torch.device("cpu")).eval()
        t_cpu0 = time.perf_counter()
        state_cpu = torch.zeros(n, dtype=torch.float32)
        with torch.no_grad():
            for _ in range(BUDGET):
                b_cpu = _make_tripling_batch([(ei, ew, n)], [state_cpu], [emb], device=torch.device("cpu"))
                q_cpu = cpu_model(b_cpu).squeeze(dim=1)
                q_cpu[state_cpu > 0.5] = -1e9
                act_cpu = int(torch.argmax(q_cpu).item())
                state_cpu[act_cpu] = 1.0
        cpu_rt = round(time.perf_counter() - t_cpu0, 4)
        if device.type == "cuda":
            model.to(device).eval()

        vals = [ic.estimate_spread(seeds, mc_sims=EVAL_MC, seed=100 + r) for r in range(5)]
        out["eval"][ds] = {
            "mean_5seed": round(float(np.mean(vals)), 2),
            "std_5seed": round(float(np.std(vals)), 2),
            "runtime_sec": rt,
            "cpu_runtime_sec": cpu_rt,
        }
        print(f"  [ToupleGDD-FT | {ds:12s}] {out['eval'][ds]['mean_5seed']:.2f} ± {out['eval'][ds]['std_5seed']:.2f} ({device.type}={rt:.2f}s | CPU={cpu_rt:.2f}s)")

    out_path = ROOT_DIR / "results" / "touplegdd_finetuned_results.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
