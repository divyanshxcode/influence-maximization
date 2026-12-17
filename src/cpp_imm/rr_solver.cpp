#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <queue>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace {

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline float fast_u01(std::mt19937_64& rng) {
    return static_cast<float>((rng() >> 40) * (1.0 / 16777216.0));
}

struct FlatRRSets {
    std::vector<int64_t> off;   // size R + 1
    std::vector<int32_t> nodes; // concatenated vertices

    FlatRRSets() { off.push_back(0); }
    int32_t count() const { return static_cast<int32_t>(off.size()) - 1; }
    void reserve_extra(int32_t r, int32_t est_per_rr = 8) {
        off.reserve(off.size() + static_cast<size_t>(r));
        nodes.reserve(nodes.size() + static_cast<size_t>(r) * static_cast<size_t>(est_per_rr));
    }
};

// Full-graph RR generator using per-sample deterministic seeding (thread-count invariant!)
static void generate_rr_worker_full(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    int32_t start_sample_id,
    int32_t batch_count,
    uint64_t base_seed,
    std::vector<int32_t>& out_sizes,
    std::vector<int32_t>& out_nodes
) {
    std::vector<uint32_t> vis_stamp(static_cast<size_t>(n), 0);
    std::vector<int32_t> queue;
    queue.reserve(256);
    out_sizes.resize(static_cast<size_t>(batch_count));
    out_nodes.reserve(static_cast<size_t>(batch_count) * 8);

    uint32_t cur_stamp = 0;
    for (int32_t r = 0; r < batch_count; ++r) {
        ++cur_stamp;
        if (cur_stamp == 0) {
            std::fill(vis_stamp.begin(), vis_stamp.end(), 0);
            cur_stamp = 1;
        }
        uint64_t s_id = static_cast<uint64_t>(start_sample_id + r);
        std::mt19937_64 rng(splitmix64(base_seed ^ (s_id * 0x9e3779b97f4a7c15ULL + 1ULL)));
        int32_t root = static_cast<int32_t>(rng() % static_cast<uint64_t>(n));
        vis_stamp[root] = cur_stamp;
        queue.clear();
        queue.push_back(root);
        size_t q_idx = 0;
        while (q_idx < queue.size()) {
            int32_t curr = queue[q_idx++];
            int64_t e_begin = rev_off[curr];
            int64_t e_end = rev_off[curr + 1];
            for (int64_t e = e_begin; e < e_end; ++e) {
                int32_t u = rev_idx[e];
                if (vis_stamp[u] != cur_stamp && fast_u01(rng) < rev_prob[e]) {
                    vis_stamp[u] = cur_stamp;
                    queue.push_back(u);
                }
            }
        }
        out_sizes[static_cast<size_t>(r)] = static_cast<int32_t>(queue.size());
        out_nodes.insert(out_nodes.end(), queue.begin(), queue.end());
    }
}

static void append_parallel_rr_full(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    int32_t add_count,
    uint64_t base_seed,
    int32_t num_threads,
    FlatRRSets& rr_sets
) {
    if (add_count <= 0) return;
    int32_t existing = rr_sets.count();
    int32_t nt = std::max<int32_t>(1, std::min<int32_t>(num_threads, add_count / 64 > 0 ? num_threads : 1));
    if (nt == 1 || add_count < 128) {
        std::vector<int32_t> sizes, nodes;
        generate_rr_worker_full(n, rev_off, rev_idx, rev_prob, existing, add_count, base_seed, sizes, nodes);
        rr_sets.reserve_extra(add_count, 8);
        for (int32_t sz : sizes) rr_sets.off.push_back(rr_sets.off.back() + sz);
        rr_sets.nodes.insert(rr_sets.nodes.end(), nodes.begin(), nodes.end());
        return;
    }

    std::vector<std::vector<int32_t>> t_sizes(static_cast<size_t>(nt));
    std::vector<std::vector<int32_t>> t_nodes(static_cast<size_t>(nt));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt));
    int32_t base_b = add_count / nt;
    int32_t rem = add_count % nt;
    int32_t cur_off = existing;

    for (int32_t tid = 0; tid < nt; ++tid) {
        int32_t cnt = base_b + (tid < rem ? 1 : 0);
        int32_t s_id = cur_off;
        cur_off += cnt;
        workers.emplace_back([&, tid, s_id, cnt]() {
            generate_rr_worker_full(n, rev_off, rev_idx, rev_prob, s_id, cnt, base_seed, t_sizes[tid], t_nodes[tid]);
        });
    }
    for (auto& w : workers) w.join();

    size_t tot_new = 0;
    for (int32_t tid = 0; tid < nt; ++tid) tot_new += t_nodes[tid].size();
    rr_sets.off.reserve(rr_sets.off.size() + static_cast<size_t>(add_count));
    rr_sets.nodes.reserve(rr_sets.nodes.size() + tot_new);
    for (int32_t tid = 0; tid < nt; ++tid) {
        for (int32_t sz : t_sizes[tid]) rr_sets.off.push_back(rr_sets.off.back() + sz);
        rr_sets.nodes.insert(rr_sets.nodes.end(), t_nodes[tid].begin(), t_nodes[tid].end());
    }
}

// Fast CSR-indexed maximum coverage over full vertex set 0..n-1
static double max_cover_full_csr(
    const FlatRRSets& rr_sets,
    int32_t n,
    int32_t k,
    std::vector<int32_t>& out_seeds
) {
    int32_t R = rr_sets.count();
    std::vector<int32_t> deg(static_cast<size_t>(n), 0);
    for (int32_t u : rr_sets.nodes) ++deg[u];

    std::vector<int64_t> n2r_off(static_cast<size_t>(n + 1), 0);
    for (int32_t u = 0; u < n; ++u) n2r_off[u + 1] = n2r_off[u] + deg[u];
    std::vector<int32_t> n2r_idx(static_cast<size_t>(n2r_off[n]));
    std::vector<int64_t> cursor = n2r_off;
    for (int32_t r = 0; r < R; ++r) {
        for (int64_t p = rr_sets.off[r]; p < rr_sets.off[r + 1]; ++p) {
            n2r_idx[cursor[rr_sets.nodes[p]]++] = r;
        }
    }

    std::priority_queue<std::pair<int32_t, int32_t>> pq;
    for (int32_t u = 0; u < n; ++u) {
        if (deg[u] > 0) pq.push({deg[u], -u});
    }

    std::vector<uint8_t> covered(static_cast<size_t>(R), 0);
    std::vector<uint8_t> is_seed(static_cast<size_t>(n), 0);
    out_seeds.clear();
    out_seeds.reserve(static_cast<size_t>(k));
    int64_t total_covered = 0;
    int32_t k_eff = std::min(k, n);

    while (static_cast<int32_t>(out_seeds.size()) < k_eff && !pq.empty()) {
        auto top = pq.top();
        pq.pop();
        int32_t d_val = top.first;
        int32_t u = -top.second;
        if (is_seed[u] || deg[u] != d_val) {
            if (!is_seed[u] && deg[u] > 0) pq.push({deg[u], -u});
            continue;
        }
        if (deg[u] <= 0) break;
        out_seeds.push_back(u);
        is_seed[u] = 1;
        total_covered += deg[u];
        for (int64_t idx = n2r_off[u]; idx < n2r_off[u + 1]; ++idx) {
            int32_t r = n2r_idx[idx];
            if (!covered[r]) {
                covered[r] = 1;
                for (int64_t p = rr_sets.off[r]; p < rr_sets.off[r + 1]; ++p) {
                    int32_t w = rr_sets.nodes[p];
                    if (w != u) --deg[w];
                }
            }
        }
        deg[u] = 0;
    }

    for (int32_t u = 0; u < n && static_cast<int32_t>(out_seeds.size()) < k_eff; ++u) {
        if (!is_seed[u]) {
            out_seeds.push_back(u);
            is_seed[u] = 1;
        }
    }
    return R > 0 ? static_cast<double>(total_covered) / static_cast<double>(R) : 0.0;
}

// Streaming candidate-only RR storage: traverses complete reverse graph,
// stores ONLY candidate hits per sample directly into rr_cand_hits & cand_to_rr!
struct CandidateRRStore {
    int32_t R = 0;
    int32_t num_cands = 0;
    std::vector<int64_t> rr_off;                  // size R + 1 (only candidate indices in each RR)
    std::vector<int32_t> rr_cands;                // concatenated candidate slot IDs (0..num_cands-1)
    std::vector<std::vector<int32_t>> cand_to_rr; // cand slot -> list of hit RR sample IDs

    explicit CandidateRRStore(int32_t nc) : num_cands(nc), cand_to_rr(static_cast<size_t>(nc)) {
        rr_off.push_back(0);
    }
};

static void generate_cand_rr_worker(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    const int32_t* cand_pos, // size n, -1 if non-candidate else slot 0..C-1
    int32_t start_sample_id,
    int32_t batch_count,
    uint64_t base_seed,
    std::vector<int32_t>& out_hit_counts,
    std::vector<int32_t>& out_hit_slots
) {
    std::vector<uint32_t> vis_stamp(static_cast<size_t>(n), 0);
    std::vector<int32_t> queue;
    queue.reserve(256);
    out_hit_counts.resize(static_cast<size_t>(batch_count));
    out_hit_slots.reserve(static_cast<size_t>(batch_count) * 4);

    uint32_t cur_stamp = 0;
    for (int32_t r = 0; r < batch_count; ++r) {
        ++cur_stamp;
        if (cur_stamp == 0) {
            std::fill(vis_stamp.begin(), vis_stamp.end(), 0);
            cur_stamp = 1;
        }
        uint64_t s_id = static_cast<uint64_t>(start_sample_id + r);
        std::mt19937_64 rng(splitmix64(base_seed ^ (s_id * 0x9e3779b97f4a7c15ULL + 1ULL)));
        int32_t root = static_cast<int32_t>(rng() % static_cast<uint64_t>(n));
        vis_stamp[root] = cur_stamp;
        queue.clear();
        queue.push_back(root);
        int32_t hits = 0;
        if (cand_pos[root] >= 0) {
            out_hit_slots.push_back(cand_pos[root]);
            ++hits;
        }
        size_t q_idx = 0;
        while (q_idx < queue.size()) {
            int32_t curr = queue[q_idx++];
            int64_t e_begin = rev_off[curr];
            int64_t e_end = rev_off[curr + 1];
            for (int64_t e = e_begin; e < e_end; ++e) {
                int32_t u = rev_idx[e];
                if (vis_stamp[u] != cur_stamp && fast_u01(rng) < rev_prob[e]) {
                    vis_stamp[u] = cur_stamp;
                    queue.push_back(u);
                    int32_t cp = cand_pos[u];
                    if (cp >= 0) {
                        out_hit_slots.push_back(cp);
                        ++hits;
                    }
                }
            }
        }
        out_hit_counts[static_cast<size_t>(r)] = hits;
    }
}

static void append_parallel_cand_rr(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    const int32_t* cand_pos,
    int32_t add_count,
    uint64_t base_seed,
    int32_t num_threads,
    CandidateRRStore& store
) {
    if (add_count <= 0) return;
    int32_t nt = std::max<int32_t>(1, std::min<int32_t>(num_threads, add_count / 64 > 0 ? num_threads : 1));
    int32_t existing = store.R;

    auto consume_batch = [&](const std::vector<int32_t>& counts, const std::vector<int32_t>& slots) {
        size_t cursor = 0;
        store.rr_off.reserve(store.rr_off.size() + counts.size());
        store.rr_cands.reserve(store.rr_cands.size() + slots.size());
        for (int32_t c : counts) {
            int32_t r_id = store.R++;
            store.rr_off.push_back(store.rr_off.back() + c);
            for (int32_t j = 0; j < c; ++j) {
                int32_t slot = slots[cursor++];
                store.rr_cands.push_back(slot);
                store.cand_to_rr[slot].push_back(r_id);
            }
        }
    };

    if (nt == 1 || add_count < 128) {
        std::vector<int32_t> counts, slots;
        generate_cand_rr_worker(n, rev_off, rev_idx, rev_prob, cand_pos, existing, add_count, base_seed, counts, slots);
        consume_batch(counts, slots);
        return;
    }

    std::vector<std::vector<int32_t>> t_counts(static_cast<size_t>(nt));
    std::vector<std::vector<int32_t>> t_slots(static_cast<size_t>(nt));
    std::vector<std::thread> workers;
    workers.reserve(static_cast<size_t>(nt));
    int32_t base_b = add_count / nt;
    int32_t rem = add_count % nt;
    int32_t cur_off = existing;

    for (int32_t tid = 0; tid < nt; ++tid) {
        int32_t cnt = base_b + (tid < rem ? 1 : 0);
        int32_t s_id = cur_off;
        cur_off += cnt;
        workers.emplace_back([&, tid, s_id, cnt]() {
            generate_cand_rr_worker(n, rev_off, rev_idx, rev_prob, cand_pos, s_id, cnt, base_seed, t_counts[tid], t_slots[tid]);
        });
    }
    for (auto& w : workers) w.join();

    for (int32_t tid = 0; tid < nt; ++tid) {
        consume_batch(t_counts[tid], t_slots[tid]);
    }
}

static double max_cover_cand_store(
    const CandidateRRStore& store,
    const int32_t* cands,
    int32_t k,
    std::vector<int32_t>& out_seeds
) {
    int32_t R = store.R;
    int32_t nc = store.num_cands;
    std::vector<int32_t> deg(static_cast<size_t>(nc), 0);
    for (int32_t ci = 0; ci < nc; ++ci) deg[ci] = static_cast<int32_t>(store.cand_to_rr[ci].size());

    std::vector<uint8_t> covered(static_cast<size_t>(R), 0);
    std::vector<uint8_t> picked(static_cast<size_t>(nc), 0);
    out_seeds.clear();
    out_seeds.reserve(static_cast<size_t>(k));
    int64_t total_covered = 0;
    int32_t k_eff = std::min(k, nc);

    for (int32_t round = 0; round < k_eff; ++round) {
        int32_t best_ci = -1;
        int32_t best_deg = -1;
        for (int32_t ci = 0; ci < nc; ++ci) {
            if (!picked[ci] && deg[ci] > best_deg) {
                best_deg = deg[ci];
                best_ci = ci;
            }
        }
        if (best_ci < 0 || best_deg <= 0) break;
        picked[best_ci] = 1;
        out_seeds.push_back(cands[best_ci]);
        total_covered += best_deg;
        for (int32_t r_id : store.cand_to_rr[best_ci]) {
            if (!covered[r_id]) {
                covered[r_id] = 1;
                for (int64_t p = store.rr_off[r_id]; p < store.rr_off[r_id + 1]; ++p) {
                    int32_t cp = store.rr_cands[p];
                    if (cp != best_ci && !picked[cp]) --deg[cp];
                }
            }
        }
        deg[best_ci] = 0;
    }

    for (int32_t ci = 0; ci < nc && static_cast<int32_t>(out_seeds.size()) < k_eff; ++ci) {
        if (!picked[ci]) {
            picked[ci] = 1;
            out_seeds.push_back(cands[ci]);
        }
    }
    return R > 0 ? static_cast<double>(total_covered) / static_cast<double>(R) : 0.0;
}

static int64_t topk_sum_unpicked(const std::vector<int32_t>& deg, const std::vector<uint8_t>& picked, int32_t k_eff) {
    std::vector<int32_t> rem;
    rem.reserve(deg.size());
    for (size_t i = 0; i < deg.size(); ++i) {
        if (!picked[i] && deg[i] > 0) rem.push_back(deg[i]);
    }
    if (rem.empty() || k_eff <= 0) return 0;
    size_t take = std::min<size_t>(rem.size(), static_cast<size_t>(k_eff));
    std::nth_element(rem.begin(), rem.begin() + take - 1, rem.end(), std::greater<int32_t>());
    int64_t s = 0;
    for (size_t i = 0; i < take; ++i) s += rem[i];
    return s;
}

static double max_cover_full_csr_opim(
    const FlatRRSets& rr_sets,
    int32_t n,
    int32_t k,
    std::vector<int32_t>& out_seeds,
    double& out_ub_cov
) {
    int32_t R = rr_sets.count();
    std::vector<int32_t> deg(static_cast<size_t>(n), 0);
    for (int32_t u : rr_sets.nodes) ++deg[u];
    std::vector<uint8_t> is_seed(static_cast<size_t>(n), 0);
    int32_t k_eff = std::min(k, n);
    int64_t best_ub = topk_sum_unpicked(deg, is_seed, k_eff);

    std::vector<int64_t> n2r_off(static_cast<size_t>(n + 1), 0);
    for (int32_t u = 0; u < n; ++u) n2r_off[u + 1] = n2r_off[u] + deg[u];
    std::vector<int32_t> n2r_idx(static_cast<size_t>(n2r_off[n]));
    std::vector<int64_t> cursor = n2r_off;
    for (int32_t r = 0; r < R; ++r) {
        for (int64_t p = rr_sets.off[r]; p < rr_sets.off[r + 1]; ++p) {
            n2r_idx[cursor[rr_sets.nodes[p]]++] = r;
        }
    }

    std::priority_queue<std::pair<int32_t, int32_t>> pq;
    for (int32_t u = 0; u < n; ++u) {
        if (deg[u] > 0) pq.push({deg[u], -u});
    }

    std::vector<uint8_t> covered(static_cast<size_t>(R), 0);
    out_seeds.clear();
    out_seeds.reserve(static_cast<size_t>(k_eff));
    int64_t total_covered = 0;

    while (static_cast<int32_t>(out_seeds.size()) < k_eff && !pq.empty()) {
        auto top = pq.top();
        pq.pop();
        int32_t d_val = top.first;
        int32_t u = -top.second;
        if (is_seed[u] || deg[u] != d_val) {
            if (!is_seed[u] && deg[u] > 0) pq.push({deg[u], -u});
            continue;
        }
        if (deg[u] <= 0) break;
        // Tang et al. (SIGMOD 2018, Eq. 6): tighten intermediate OPIM-C upper bound during greedy selection
        size_t s_cnt = out_seeds.size();
        if (n <= 50000 || s_cnt <= 4 || (s_cnt & (s_cnt - 1)) == 0) {
            best_ub = std::min(best_ub, total_covered + topk_sum_unpicked(deg, is_seed, k_eff));
        }
        out_seeds.push_back(u);
        is_seed[u] = 1;
        total_covered += deg[u];
        for (int64_t idx = n2r_off[u]; idx < n2r_off[u + 1]; ++idx) {
            int32_t r = n2r_idx[idx];
            if (!covered[r]) {
                covered[r] = 1;
                for (int64_t p = rr_sets.off[r]; p < rr_sets.off[r + 1]; ++p) {
                    int32_t w = rr_sets.nodes[p];
                    if (w != u) --deg[w];
                }
            }
        }
        deg[u] = 0;
    }

    best_ub = std::min(best_ub, total_covered + topk_sum_unpicked(deg, is_seed, k_eff));
    for (int32_t u = 0; u < n && static_cast<int32_t>(out_seeds.size()) < k_eff; ++u) {
        if (!is_seed[u]) {
            out_seeds.push_back(u);
            is_seed[u] = 1;
        }
    }
    out_ub_cov = static_cast<double>(best_ub);
    return R > 0 ? static_cast<double>(total_covered) / static_cast<double>(R) : 0.0;
}

static int32_t count_full_rr_hits(const FlatRRSets& rr_sets, int32_t n, const std::vector<int32_t>& seeds) {
    std::vector<uint8_t> mark(static_cast<size_t>(n), 0);
    for (int32_t u : seeds) {
        if (u >= 0 && u < n) mark[u] = 1;
    }
    int32_t R = rr_sets.count();
    int32_t hits = 0;
    for (int32_t r = 0; r < R; ++r) {
        for (int64_t p = rr_sets.off[r]; p < rr_sets.off[r + 1]; ++p) {
            if (mark[rr_sets.nodes[p]]) {
                ++hits;
                break;
            }
        }
    }
    return hits;
}

static double max_cover_cand_store_opim(
    const CandidateRRStore& store,
    const int32_t* cands,
    int32_t k,
    std::vector<int32_t>& out_seeds,
    double& out_ub_cov
) {
    int32_t R = store.R;
    int32_t nc = store.num_cands;
    std::vector<int32_t> deg(static_cast<size_t>(nc), 0);
    for (int32_t ci = 0; ci < nc; ++ci) deg[ci] = static_cast<int32_t>(store.cand_to_rr[ci].size());
    std::vector<uint8_t> picked(static_cast<size_t>(nc), 0);
    int32_t k_eff = std::min(k, nc);
    int64_t best_ub = topk_sum_unpicked(deg, picked, k_eff);

    std::vector<uint8_t> covered(static_cast<size_t>(R), 0);
    out_seeds.clear();
    out_seeds.reserve(static_cast<size_t>(k_eff));
    int64_t total_covered = 0;

    for (int32_t round = 0; round < k_eff; ++round) {
        int32_t best_ci = -1;
        int32_t best_deg = -1;
        for (int32_t ci = 0; ci < nc; ++ci) {
            if (!picked[ci] && deg[ci] > best_deg) {
                best_deg = deg[ci];
                best_ci = ci;
            }
        }
        if (best_ci < 0 || best_deg <= 0) break;
        picked[best_ci] = 1;
        out_seeds.push_back(cands[best_ci]);
        total_covered += best_deg;
        for (int32_t r_id : store.cand_to_rr[best_ci]) {
            if (!covered[r_id]) {
                covered[r_id] = 1;
                for (int64_t p = store.rr_off[r_id]; p < store.rr_off[r_id + 1]; ++p) {
                    int32_t cp = store.rr_cands[p];
                    if (cp != best_ci && !picked[cp]) --deg[cp];
                }
            }
        }
        deg[best_ci] = 0;
    }

    best_ub = std::min(best_ub, total_covered + topk_sum_unpicked(deg, picked, k_eff));
    for (int32_t ci = 0; ci < nc && static_cast<int32_t>(out_seeds.size()) < k_eff; ++ci) {
        if (!picked[ci]) {
            picked[ci] = 1;
            out_seeds.push_back(cands[ci]);
        }
    }
    out_ub_cov = static_cast<double>(best_ub);
    return R > 0 ? static_cast<double>(total_covered) / static_cast<double>(R) : 0.0;
}

static int32_t count_cand_store_hits(
    const CandidateRRStore& bank,
    const std::vector<int32_t>& pos,
    const std::vector<int32_t>& selected
) {
    std::vector<unsigned char> seen(static_cast<size_t>(bank.R), 0);
    int32_t count = 0;
    for (int32_t u : selected) {
        if (u < 0 || static_cast<size_t>(u) >= pos.size() || pos[u] < 0) continue;
        for (int32_t id : bank.cand_to_rr[pos[u]]) {
            if (!seen[id]) {
                ++count;
                seen[id] = 1;
            }
        }
    }
    return count;
}

#include "refine.hpp"

} // namespace

extern "C" {

int32_t imm_csr_solve(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    int32_t k,
    double eps,
    uint64_t seed,
    int32_t max_rr,
    int32_t num_threads,
    int32_t fixed_rr,
    int32_t* out_seeds
) {
    int32_t k_eff = std::min(k, n);
    if (k_eff <= 0 || n <= 0) return 0;

    FlatRRSets rr_sets;
    std::vector<int32_t> tmp_seeds;
    if (fixed_rr > 0) {
        append_parallel_rr_full(n, rev_off, rev_idx, rev_prob, fixed_rr, seed, num_threads, rr_sets);
        max_cover_full_csr(rr_sets, n, k_eff, tmp_seeds);
        for (int32_t i = 0; i < k_eff; ++i) out_seeds[i] = tmp_seeds[i];
        return rr_sets.count();
    }

    const double ell = 1.0;
    double log_comb = std::lgamma(n + 1.0) - std::lgamma(k_eff + 1.0) - std::lgamma(n - k_eff + 1.0);
    double log_n = std::log(std::max(2, n));
    double ell_eff = ell * (1.0 + std::log(2.0) / std::max(1e-9, log_n));
    double eps_p = std::sqrt(2.0) * eps;
    double lambda_p = ((2.0 + 2.0 / 3.0 * eps_p) *
                       (log_comb + ell_eff * log_n + std::log(std::max(2.0, std::log2(std::max(2, n))))) *
                       n) / (eps_p * eps_p);

    double lb = 1.0;
    int32_t max_i = std::max(1, static_cast<int32_t>(std::log2(std::max(2, n))));
    for (int32_t i = 1; i < max_i; ++i) {
        double x = static_cast<double>(n) / std::pow(2.0, i);
        int32_t theta_i = static_cast<int32_t>(std::min<double>(max_rr, std::ceil(lambda_p / std::max(1.0, x))));
        if (theta_i > rr_sets.count()) {
            append_parallel_rr_full(n, rev_off, rev_idx, rev_prob, theta_i - rr_sets.count(), seed, num_threads, rr_sets);
        }
        double frac = max_cover_full_csr(rr_sets, n, k_eff, tmp_seeds);
        if (n * frac >= (1.0 + eps_p) * x || theta_i >= max_rr) {
            lb = std::max(1.0, (n * frac) / (1.0 + eps_p));
            break;
        }
    }

    double e_const = std::exp(1.0);
    double alpha = std::sqrt(ell_eff * log_n + std::log(2.0));
    double beta = std::sqrt((1.0 - 1.0 / e_const) * (log_comb + ell_eff * log_n + std::log(2.0)));
    double lambda_star = 2.0 * n * std::pow((1.0 - 1.0 / e_const) * alpha + beta, 2) / (eps * eps);
    int32_t theta = static_cast<int32_t>(std::min<double>(max_rr, std::ceil(lambda_star / std::max(1.0, lb))));
    if (theta > rr_sets.count()) {
        append_parallel_rr_full(n, rev_off, rev_idx, rev_prob, theta - rr_sets.count(), seed, num_threads, rr_sets);
    }
    max_cover_full_csr(rr_sets, n, k_eff, tmp_seeds);
    for (int32_t i = 0; i < k_eff; ++i) out_seeds[i] = tmp_seeds[i];
    return rr_sets.count();
}

int32_t adaptive_rr_solve(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    const int32_t* cands,
    int32_t num_cands,
    int32_t k,
    double eps,
    uint64_t seed,
    int32_t max_rr,
    int32_t num_threads,
    int32_t fixed_rr,
    int32_t* out_seeds,
    int32_t rounds,
    int32_t threshold,
    int32_t* stats,
    double* refine_sec
) {
    int32_t k_eff = std::min(k, num_cands);
    if (k_eff <= 0 || n <= 0 || num_cands <= 0) return 0;

    std::vector<int32_t> cand_pos(static_cast<size_t>(n), -1);
    for (int32_t ci = 0; ci < num_cands; ++ci) {
        int32_t u = cands[ci];
        if (u >= 0 && u < n && cand_pos[u] < 0) cand_pos[u] = ci;
    }

    CandidateRRStore store(num_cands);
    std::vector<int32_t> tmp_seeds;
    auto finish = [&]() {
        max_cover_cand_store(store, cands, k_eff, tmp_seeds);
        for (int32_t i = 0; i < k_eff; ++i) out_seeds[i] = tmp_seeds[i];
        if (rounds > 0 && stats != nullptr && refine_sec != nullptr) {
            const auto t_start = std::chrono::steady_clock::now();
            refine(store, cands, cand_pos, tmp_seeds, rounds, threshold, stats);
            *refine_sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            for (int32_t i = 0; i < k_eff; ++i) out_seeds[k_eff + i] = tmp_seeds[i];
        }
        return store.R;
    };

    if (fixed_rr > 0) {
        append_parallel_cand_rr(n, rev_off, rev_idx, rev_prob, cand_pos.data(), fixed_rr, seed, num_threads, store);
        return finish();
    }

    const double ell = 1.0;
    double log_comb_c = std::lgamma(num_cands + 1.0) - std::lgamma(k_eff + 1.0) - std::lgamma(num_cands - k_eff + 1.0);
    double log_n = std::log(std::max(2, n));
    double ell_eff = ell * (1.0 + std::log(2.0) / std::max(1e-9, log_n));
    double eps_p = std::sqrt(2.0) * eps;
    double lambda_p = ((2.0 + 2.0 / 3.0 * eps_p) *
                       (log_comb_c + ell_eff * log_n + std::log(std::max(2.0, std::log2(std::max(2, n))))) *
                       n) / (eps_p * eps_p);

    double lb = 1.0;
    int32_t max_i = std::max(1, static_cast<int32_t>(std::log2(std::max(2, n))));
    for (int32_t i = 1; i < max_i; ++i) {
        double x = static_cast<double>(n) / std::pow(2.0, i);
        int32_t theta_i = static_cast<int32_t>(std::min<double>(max_rr, std::ceil(lambda_p / std::max(1.0, x))));
        if (theta_i > store.R) {
            append_parallel_cand_rr(n, rev_off, rev_idx, rev_prob, cand_pos.data(), theta_i - store.R, seed, num_threads, store);
        }
        double frac = max_cover_cand_store(store, cands, k_eff, tmp_seeds);
        if (n * frac >= (1.0 + eps_p) * x || theta_i >= max_rr) {
            lb = std::max(1.0, (n * frac) / (1.0 + eps_p));
            break;
        }
    }

    double e_const = std::exp(1.0);
    double alpha = std::sqrt(ell_eff * log_n + std::log(2.0));
    double beta = std::sqrt((1.0 - 1.0 / e_const) * (log_comb_c + ell_eff * log_n + std::log(2.0)));
    double lambda_star = 2.0 * n * std::pow((1.0 - 1.0 / e_const) * alpha + beta, 2) / (eps * eps);
    int32_t theta = static_cast<int32_t>(std::min<double>(max_rr, std::ceil(lambda_star / std::max(1.0, lb))));
    if (theta > store.R) {
        append_parallel_cand_rr(n, rev_off, rev_idx, rev_prob, cand_pos.data(), theta - store.R, seed, num_threads, store);
    }
    return finish();
}

int32_t candidate_rr_solve(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    const int32_t* cands,
    int32_t num_cands,
    int32_t k,
    double eps,
    uint64_t seed,
    int32_t max_rr,
    int32_t num_threads,
    int32_t fixed_rr,
    int32_t* out_seeds
) {
    return adaptive_rr_solve(
        n, rev_off, rev_idx, rev_prob, cands, num_cands, k, eps, seed, max_rr,
        num_threads, fixed_rr, out_seeds, 0, 1, nullptr, nullptr
    );
}

int32_t stable_rr_solve(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    const int32_t* pool,
    int32_t c,
    int32_t k,
    uint64_t seed,
    int32_t threads,
    int32_t initial,
    int32_t step,
    int32_t cap,
    int32_t* before,
    int32_t* after,
    int32_t* stats,
    int32_t* trace
) {
    if (n <= 0 || c < k || k <= 0 || initial < 1 || step < 1 || cap < initial) return -1;
    std::vector<int32_t> pos(static_cast<size_t>(n), -1);
    for (int32_t i = 0; i < c; ++i) {
        if (pool[i] < 0 || pool[i] >= n || pos[pool[i]] != -1) return -2;
        pos[pool[i]] = i;
    }
    CandidateRRStore bank(c);
    std::vector<int32_t> previous, current;
    int32_t stable = 0, batches = 0;
    while (bank.R < cap) {
        int32_t extra = bank.R == 0 ? initial : std::min(step, cap - bank.R);
        append_parallel_cand_rr(n, rev_off, rev_idx, rev_prob, pos.data(), extra, seed, threads, bank);
        max_cover_cand_store(bank, pool, k, current);
        int32_t covered = count_cand_store_hits(bank, pos, current);
        int32_t overlap = 0, old = -1;
        if (!previous.empty()) {
            old = count_cand_store_hits(bank, pos, previous);
            for (int32_t u : previous) {
                overlap += std::find(current.begin(), current.end(), u) != current.end() ? 1 : 0;
            }
            bool close = covered > 0 && 100 * overlap >= 65 * k &&
                         1000LL * std::abs(covered - old) <= 3LL * covered;
            stable = close ? stable + 1 : 0;
        }
        for (int32_t value : {bank.R, covered, old, overlap, stable}) *trace++ = value;
        ++batches;
        if (stable >= 2) break;
        previous = current;
    }
    std::copy(current.begin(), current.end(), before);
    refine(bank, pool, pos, current, 2, 2, stats);
    std::copy(current.begin(), current.end(), after);
    return batches;
}

void paired_spread_csr_eval(
    int32_t n,
    const int64_t* fwd_off,
    const int32_t* fwd_idx,
    const float* fwd_prob,
    int32_t num_methods,
    const int32_t* method_seeds,
    int32_t k,
    int32_t trials,
    uint64_t seed,
    int32_t num_threads,
    int32_t* out_counts
) {
    int32_t nt = std::max<int32_t>(1, std::min<int32_t>(num_threads, trials));
    auto worker = [&](int32_t tid) {
        std::vector<uint32_t> vis_bfs(static_cast<size_t>(n), 0);
        std::vector<int32_t> q(static_cast<size_t>(n));
        uint32_t bfs_stamp = 0;
        for (int32_t t = tid; t < trials; t += nt) {
            for (int32_t m_idx = 0; m_idx < num_methods; ++m_idx) {
                ++bfs_stamp;
                if (bfs_stamp == 0) {
                    std::fill(vis_bfs.begin(), vis_bfs.end(), 0);
                    bfs_stamp = 1;
                }
                int32_t len = 0;
                const int32_t* mptr = method_seeds + m_idx * k;
                for (int32_t j = 0; j < k; ++j) {
                    int32_t s = mptr[j];
                    if (s >= 0 && s < n && vis_bfs[s] != bfs_stamp) {
                        vis_bfs[s] = bfs_stamp;
                        q[len++] = s;
                    }
                }
                for (int32_t head = 0; head < len; ++head) {
                    int32_t u = q[head];
                    for (int64_t e = fwd_off[u]; e < fwd_off[u + 1]; ++e) {
                        int32_t v = fwd_idx[e];
                        if (vis_bfs[v] != bfs_stamp) {
                            uint64_t h = splitmix64(
                                (static_cast<uint64_t>(t) + 1ULL) * 0x9e3779b97f4a7c15ULL ^
                                (static_cast<uint64_t>(e) + 1ULL) * 0xbf58476d1ce4e5b9ULL ^
                                seed
                            );
                            float u01 = static_cast<float>((h >> 40) * (1.0 / 16777216.0));
                            if (u01 < fwd_prob[e]) {
                                vis_bfs[v] = bfs_stamp;
                                q[len++] = v;
                            }
                        }
                    }
                }
                out_counts[m_idx * trials + t] = len;
            }
        }
    };
    if (nt == 1) {
        worker(0);
    } else {
        std::vector<std::thread> threads;
        for (int32_t tid = 0; tid < nt; ++tid) threads.emplace_back(worker, tid);
        for (auto& th : threads) th.join();
    }
}

int32_t celf_csr_solve(
    int32_t n,
    const int64_t* fwd_off,
    const int32_t* fwd_idx,
    const float* fwd_prob,
    const int32_t* cands,
    int32_t num_cands,
    int32_t k,
    int32_t mc_sims,
    uint64_t seed,
    int32_t* out_seeds
) {
    int32_t k_eff = std::min(k, num_cands);
    if (k_eff <= 0 || num_cands <= 0 || n <= 0) return 0;

    struct FixedWorld {
        std::vector<int32_t> ptr;
        std::vector<int32_t> dst;
        std::vector<uint8_t> active;
    };
    std::vector<FixedWorld> worlds(static_cast<size_t>(mc_sims));
    for (int32_t t = 0; t < mc_sims; ++t) {
        std::mt19937_64 rng(splitmix64(seed + static_cast<uint64_t>(t) * 7919ULL));
        FixedWorld& w = worlds[static_cast<size_t>(t)];
        w.ptr.resize(static_cast<size_t>(n + 1));
        w.active.assign(static_cast<size_t>(n), 0);
        w.dst.reserve(static_cast<size_t>(n) * 2);
        for (int32_t u = 0; u < n; ++u) {
            for (int64_t e = fwd_off[u]; e < fwd_off[u + 1]; ++e) {
                if (fast_u01(rng) < fwd_prob[e]) {
                    w.dst.push_back(fwd_idx[e]);
                }
            }
            w.ptr[u + 1] = static_cast<int32_t>(w.dst.size());
        }
    }

    std::vector<int32_t> vis_bfs(static_cast<size_t>(n), 0);
    std::vector<int32_t> q(static_cast<size_t>(n));
    int32_t step = 0;
    auto eval_marg = [&](int32_t u, bool mark) -> int64_t {
        int64_t gain = 0;
        for (int32_t t = 0; t < mc_sims; ++t) {
            FixedWorld& w = worlds[static_cast<size_t>(t)];
            if (w.active[u]) continue;
            ++step;
            if (step == 0) { std::fill(vis_bfs.begin(), vis_bfs.end(), 0); step = 1; }
            int32_t len = 0;
            vis_bfs[u] = step;
            q[len++] = u;
            for (int32_t h = 0; h < len; ++h) {
                int32_t curr = q[h];
                for (int32_t p = w.ptr[curr]; p < w.ptr[curr + 1]; ++p) {
                    int32_t v = w.dst[p];
                    if (vis_bfs[v] != step && !w.active[v]) {
                        vis_bfs[v] = step;
                        q[len++] = v;
                    }
                }
            }
            if (mark) {
                for (int32_t h = 0; h < len; ++h) w.active[q[h]] = 1;
            }
            gain += len;
        }
        return gain;
    };

    struct HeapItem {
        int64_t gain;
        int32_t cand_id;
        int32_t round;
        bool operator<(const HeapItem& o) const {
            if (gain != o.gain) return gain < o.gain;
            return cand_id > o.cand_id;
        }
    };
    std::priority_queue<HeapItem> pq;
    int32_t evals = 0;
    for (int32_t ci = 0; ci < num_cands; ++ci) {
        int32_t u = cands[ci];
        int64_t g = eval_marg(u, false);
        ++evals;
        pq.push({g, u, 0});
    }

    int32_t round = 0;
    while (round < k_eff && !pq.empty()) {
        HeapItem top = pq.top();
        pq.pop();
        if (top.round == round) {
            out_seeds[round++] = top.cand_id;
            eval_marg(top.cand_id, true);
        } else {
            int64_t g = eval_marg(top.cand_id, false);
            ++evals;
            pq.push({g, top.cand_id, round});
        }
    }
    return evals;
}

int32_t opim_c_csr_solve(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    int32_t k,
    double eps,
    uint64_t seed,
    int32_t max_rr_per_bank,
    int32_t num_threads,
    int32_t* out_seeds,
    double* out_bounds
) {
    int32_t k_eff = std::min(k, n);
    if (k_eff <= 0 || n <= 0 || max_rr_per_bank <= 0) return 0;

    FlatRRSets rr1, rr2;
    std::vector<int32_t> tmp_seeds;
    int32_t cur_r = std::min<int32_t>(max_rr_per_bank, std::max<int32_t>(1000, k_eff * 50));
    int32_t max_steps = std::max<int32_t>(1, static_cast<int32_t>(std::ceil(std::log2(static_cast<double>(max_rr_per_bank) / std::max(1, cur_r)))) + 2);
    double delta = 1.0 / static_cast<double>(std::max(2, n));
    double a1 = std::log(3.0 * static_cast<double>(max_steps) / delta);
    double a2 = a1;
    double target = (1.0 - std::exp(-1.0)) - eps;
    uint64_t seed2 = seed ^ 0xA5A5A5A59E3779B9ULL;

    double last_sl = 0.0, last_su = 0.0;
    while (true) {
        if (cur_r > rr1.count()) {
            int32_t extra = cur_r - rr1.count();
            append_parallel_rr_full(n, rev_off, rev_idx, rev_prob, extra, seed, num_threads, rr1);
            append_parallel_rr_full(n, rev_off, rev_idx, rev_prob, extra, seed2, num_threads, rr2);
        }
        double ub_cov = 0.0;
        max_cover_full_csr_opim(rr1, n, k_eff, tmp_seeds, ub_cov);
        int32_t c2 = count_full_rr_hits(rr2, n, tmp_seeds);

        double f_l = std::sqrt(static_cast<double>(c2) + 2.0 * a1 / 9.0) - std::sqrt(a1 / 2.0);
        double sigma_l = (static_cast<double>(n) / static_cast<double>(rr2.count())) * std::max(0.0, f_l * f_l - a1 / 18.0);
        double f_u = std::sqrt(ub_cov + a2 / 2.0) + std::sqrt(a2 / 2.0);
        double sigma_u = (static_cast<double>(n) / static_cast<double>(rr1.count())) * (f_u * f_u);
        last_sl = sigma_l;
        last_su = sigma_u;
        double ratio = sigma_u > 0.0 ? (sigma_l / sigma_u) : 0.0;
        if (ratio >= target || cur_r >= max_rr_per_bank) {
            break;
        }
        cur_r = std::min<int32_t>(max_rr_per_bank, cur_r * 2);
    }

    for (int32_t i = 0; i < k_eff; ++i) out_seeds[i] = tmp_seeds[i];
    if (out_bounds != nullptr) {
        out_bounds[0] = static_cast<double>(rr1.count());
        out_bounds[1] = static_cast<double>(rr2.count());
        out_bounds[2] = last_sl;
        out_bounds[3] = last_su;
    }
    return rr1.count() + rr2.count();
}

static void paired_bank2_discordant(
    const CandidateRRStore& bank,
    const std::vector<int32_t>& pos,
    const std::vector<int32_t>& init_seeds,
    const std::vector<int32_t>& ref_seeds,
    int32_t& out_c2_before,
    int32_t& out_c2_after,
    int32_t& out_n10,
    int32_t& out_n01
) {
    int32_t c = static_cast<int32_t>(bank.cand_to_rr.size());
    std::vector<uint8_t> in_init(static_cast<size_t>(c), 0), in_ref(static_cast<size_t>(c), 0);
    for (int32_t u : init_seeds) if (pos[u] >= 0) in_init[pos[u]] = 1;
    for (int32_t u : ref_seeds) if (pos[u] >= 0) in_ref[pos[u]] = 1;

    std::vector<uint8_t> hit_init(static_cast<size_t>(bank.R), 0), hit_ref(static_cast<size_t>(bank.R), 0);
    for (int32_t idx = 0; idx < c; ++idx) {
        if (!in_init[idx] && !in_ref[idx]) continue;
        for (int32_t rr : bank.cand_to_rr[idx]) {
            if (in_init[idx]) hit_init[rr] = 1;
            if (in_ref[idx]) hit_ref[rr] = 1;
        }
    }
    int32_t cb = 0, ca = 0, n10 = 0, n01 = 0;
    for (int32_t rr = 0; rr < bank.R; ++rr) {
        cb += hit_init[rr];
        ca += hit_ref[rr];
        if (hit_init[rr] && !hit_ref[rr]) ++n10;
        if (!hit_init[rr] && hit_ref[rr]) ++n01;
    }
    out_c2_before = cb;
    out_c2_after = ca;
    out_n10 = n10;
    out_n01 = n01;
}

int32_t confidence_rr_solve(
    int32_t n,
    const int64_t* rev_off,
    const int32_t* rev_idx,
    const float* rev_prob,
    const int32_t* pool,
    int32_t c,
    int32_t k,
    double eps,
    uint64_t seed,
    int32_t cap_per_bank,
    int32_t num_threads,
    int32_t* out_seeds,
    int32_t* out_stats,
    double* out_bounds
) {
    int32_t k_eff = std::min(k, c);
    if (n <= 0 || k_eff <= 0 || c <= 0 || cap_per_bank <= 0) return -1;
    std::vector<int32_t> pos(static_cast<size_t>(n), -1);
    for (int32_t i = 0; i < c; ++i) {
        if (pool[i] < 0 || pool[i] >= n || pos[pool[i]] != -1) return -2;
        pos[pool[i]] = i;
    }

    CandidateRRStore bank1(c), bank2(c), bank_val(c);
    std::vector<int32_t> cur_init, cur_ref;
    int32_t cur_r = std::min<int32_t>(cap_per_bank, std::max<int32_t>(1500, k_eff * 60));
    int32_t max_steps = std::max<int32_t>(1, static_cast<int32_t>(std::ceil(std::log2(static_cast<double>(cap_per_bank) / std::max(1, cur_r)))) + 2);
    double delta = 1.0 / static_cast<double>(std::max(2, n));
    double a1 = std::log(3.0 * static_cast<double>(max_steps) / delta);
    double target = (1.0 - std::exp(-1.0)) - eps;
    uint64_t seed2 = seed ^ 0xA5A5A5A59E3779B9ULL;
    uint64_t seed3 = seed ^ 0x517CC1B727220A95ULL;

    auto exact_binom_le_005 = [](int32_t n_trials, int32_t k_succ) -> bool {
        if (n_trials <= 0 || k_succ <= 0) return false;
        double log_half_n = -static_cast<double>(n_trials) * std::log(2.0);
        double log_fact = 0.0;
        std::vector<double> lf(static_cast<size_t>(n_trials) + 1, 0.0);
        for (int32_t i = 1; i <= n_trials; ++i) lf[i] = lf[i - 1] + std::log(static_cast<double>(i));
        double pval = 0.0;
        for (int32_t j = k_succ; j <= n_trials; ++j) {
            pval += std::exp(lf[n_trials] - lf[j] - lf[n_trials - j] + log_half_n);
        }
        return pval <= 0.05;
    };

    int32_t swaps_accepted = 0, c2_before = 0, c2_after = 0, last_n10 = 0, last_n01 = 0;
    double last_sl = 0.0, last_su = 0.0, last_swap_z = 0.0;
    bool certified = false;
    std::vector<int32_t> final_seeds;

    while (true) {
        if (cur_r > bank1.R) {
            int32_t extra = cur_r - bank1.R;
            append_parallel_cand_rr(n, rev_off, rev_idx, rev_prob, pos.data(), extra, seed, num_threads, bank1);
            append_parallel_cand_rr(n, rev_off, rev_idx, rev_prob, pos.data(), extra, seed2, num_threads, bank2);
            append_parallel_cand_rr(n, rev_off, rev_idx, rev_prob, pos.data(), extra, seed3, num_threads, bank_val);
        }
        double ub_cov = 0.0;
        max_cover_cand_store_opim(bank1, pool, k_eff, cur_init, ub_cov);
        cur_ref = cur_init;
        int32_t rstats[3] = {0, 0, 0};
        refine(bank1, pool, pos, cur_ref, 2, 2, rstats);

        // Decoupled swap validation on independent bank_val (exact binomial for disc < 25, normal z otherwise)
        int32_t cb_val = 0, ca_val = 0, n10 = 0, n01 = 0;
        paired_bank2_discordant(bank_val, pos, cur_init, cur_ref, cb_val, ca_val, n10, n01);
        int32_t disc = n10 + n01;
        double swap_z = (disc > 0) ? (static_cast<double>(n01 - n10) / std::sqrt(static_cast<double>(disc))) : 0.0;
        bool sig_val = (disc < 25) ? exact_binom_le_005(disc, n01) : (swap_z > 1.645);
        bool keep_swap = (rstats[2] > 0) && (ca_val > cb_val) && sig_val;
        final_seeds = keep_swap ? cur_ref : cur_init;
        swaps_accepted = keep_swap ? rstats[2] : 0;
        last_swap_z = swap_z;
        last_n10 = n10;
        last_n01 = n01;

        // Uncontaminated Chernoff lower-bound evaluation on independent bank2
        int32_t b2_n10 = 0, b2_n01 = 0;
        paired_bank2_discordant(bank2, pos, cur_init, cur_ref, c2_before, c2_after, b2_n10, b2_n01);
        int32_t c2_chosen = keep_swap ? c2_after : c2_before;

        double f_l = std::sqrt(static_cast<double>(c2_chosen) + 2.0 * a1 / 9.0) - std::sqrt(a1 / 2.0);
        double sigma_l = (static_cast<double>(n) / static_cast<double>(bank2.R)) * std::max(0.0, f_l * f_l - a1 / 18.0);
        double f_u = std::sqrt(ub_cov + a1 / 2.0) + std::sqrt(a1 / 2.0);
        double sigma_u = (static_cast<double>(n) / static_cast<double>(bank1.R)) * (f_u * f_u);
        last_sl = sigma_l;
        last_su = sigma_u;
        double ratio = sigma_u > 0.0 ? (sigma_l / sigma_u) : 0.0;
        if (ratio >= target) {
            certified = true;
            break;
        }
        if (cur_r >= cap_per_bank) {
            certified = false;
            break;
        }
        cur_r = std::min<int32_t>(cap_per_bank, cur_r * 2);
    }

    for (int32_t i = 0; i < k_eff; ++i) out_seeds[i] = final_seeds[i];
    if (out_stats != nullptr) {
        out_stats[0] = bank1.R;
        out_stats[1] = bank2.R;
        out_stats[2] = c2_before;
        out_stats[3] = c2_after;
        out_stats[4] = swaps_accepted;
        out_stats[5] = last_n10;
        out_stats[6] = last_n01;
        out_stats[7] = bank_val.R;
    }
    if (out_bounds != nullptr) {
        out_bounds[0] = last_sl;
        out_bounds[1] = last_su;
        out_bounds[2] = last_su > 0.0 ? (last_sl / last_su) : 0.0;
        out_bounds[3] = certified ? 1.0 : 0.0;
        out_bounds[4] = last_swap_z;
    }
    return bank1.R + bank2.R + bank_val.R;
}

} // extern "C"
