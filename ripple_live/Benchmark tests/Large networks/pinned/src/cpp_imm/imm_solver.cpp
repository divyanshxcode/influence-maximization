#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <queue>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

struct RevEdge {
    int32_t u;
    float p;
};

static std::vector<std::vector<int32_t>> sample_rr_sets(
    const std::vector<std::vector<RevEdge>>& rev_adj,
    int32_t n,
    int32_t count,
    std::mt19937_64& rng
) {
    std::vector<std::vector<int32_t>> rr_sets;
    rr_sets.reserve(count);
    std::uniform_int_distribution<int32_t> node_dist(0, n - 1);
    std::uniform_real_distribution<float> prob_dist(0.0f, 1.0f);

    std::vector<uint32_t> vis_stamp(n, 0);
    uint32_t cur_stamp = 0;

    for (int32_t r = 0; r < count; ++r) {
        ++cur_stamp;
        if (cur_stamp == 0) {
            std::fill(vis_stamp.begin(), vis_stamp.end(), 0);
            cur_stamp = 1;
        }
        int32_t root = node_dist(rng);
        vis_stamp[root] = cur_stamp;
        std::vector<int32_t> rr;
        rr.push_back(root);
        size_t q_idx = 0;
        while (q_idx < rr.size()) {
            int32_t curr = rr[q_idx++];
            for (const auto& e : rev_adj[curr]) {
                if (vis_stamp[e.u] != cur_stamp && prob_dist(rng) < e.p) {
                    vis_stamp[e.u] = cur_stamp;
                    rr.push_back(e.u);
                }
            }
        }
        rr_sets.push_back(std::move(rr));
    }
    return rr_sets;
}

static std::pair<std::vector<int32_t>, double> max_cover_rr(
    const std::vector<std::vector<int32_t>>& rr_sets,
    int32_t n,
    int32_t k
) {
    std::vector<std::vector<int32_t>> node_to_rr(n);
    for (int32_t idx = 0; idx < static_cast<int32_t>(rr_sets.size()); ++idx) {
        for (int32_t u : rr_sets[idx]) {
            node_to_rr[u].push_back(idx);
        }
    }

    std::vector<int32_t> deg(n, 0);
    std::priority_queue<std::pair<int32_t, int32_t>> pq;
    for (int32_t u = 0; u < n; ++u) {
        deg[u] = static_cast<int32_t>(node_to_rr[u].size());
        if (deg[u] > 0) {
            pq.push({deg[u], -u});
        }
    }

    std::vector<uint8_t> covered(rr_sets.size(), 0);
    std::vector<uint8_t> is_seed(n, 0);
    std::vector<int32_t> seeds;
    seeds.reserve(k);
    int64_t total_covered = 0;
    int32_t k_eff = std::min(k, n);

    while (static_cast<int32_t>(seeds.size()) < k_eff && !pq.empty()) {
        auto top = pq.top();
        pq.pop();
        int32_t d_val = top.first;
        int32_t u = -top.second;
        if (is_seed[u] || deg[u] != d_val) {
            if (!is_seed[u] && deg[u] > 0) {
                pq.push({deg[u], -u});
            }
            continue;
        }
        if (deg[u] <= 0) break;
        seeds.push_back(u);
        is_seed[u] = 1;
        total_covered += deg[u];
        for (int32_t rr_idx : node_to_rr[u]) {
            if (!covered[rr_idx]) {
                covered[rr_idx] = 1;
                for (int32_t w : rr_sets[rr_idx]) {
                    if (w != u) {
                        --deg[w];
                    }
                }
            }
        }
        deg[u] = 0;
    }

    for (int32_t u = 0; u < n && static_cast<int32_t>(seeds.size()) < k_eff; ++u) {
        if (!is_seed[u]) {
            seeds.push_back(u);
            is_seed[u] = 1;
        }
    }

    double frac = rr_sets.empty() ? 0.0 : static_cast<double>(total_covered) / static_cast<double>(rr_sets.size());
    return {seeds, frac};
}

int main(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: imm_solver <edge_file> <k> <eps> <seed> <max_rr>\n";
        return 1;
    }
    const std::string edge_file = argv[1];
    const int32_t k = std::stoi(argv[2]);
    const double eps = std::stod(argv[3]);
    const uint64_t seed = std::stoull(argv[4]);
    const int32_t max_rr = std::stoi(argv[5]);

    std::ifstream in(edge_file);
    if (!in) {
        std::cerr << "Cannot open edge file\n";
        return 2;
    }

    int32_t n = 0;
    int32_t m = 0;
    in >> n >> m;
    std::vector<std::vector<RevEdge>> rev_adj(n);
    for (int32_t i = 0; i < m; ++i) {
        int32_t u = 0, v = 0;
        float p = 0.0f;
        in >> u >> v >> p;
        if (u >= 0 && u < n && v >= 0 && v < n) {
            rev_adj[v].push_back({u, p});
        }
    }

    int32_t k_eff = std::min(k, n);
    std::mt19937_64 rng(seed);
    const double ell = 1.0;
    double log_comb = std::lgamma(n + 1.0) - std::lgamma(k_eff + 1.0) - std::lgamma(n - k_eff + 1.0);
    double log_n = std::log(std::max(2, n));
    double ell_eff = ell * (1.0 + std::log(2.0) / std::max(1e-9, log_n));
    double eps_p = std::sqrt(2.0) * eps;
    double lambda_p = ((2.0 + 2.0 / 3.0 * eps_p) *
                       (log_comb + ell_eff * log_n + std::log(std::max(2.0, std::log2(std::max(2, n))))) *
                       n) / (eps_p * eps_p);

    std::vector<std::vector<int32_t>> rr_sets;
    double lb = 1.0;
    int32_t max_i = std::max(1, static_cast<int32_t>(std::log2(std::max(2, n))));
    for (int32_t i = 1; i < max_i; ++i) {
        double x = static_cast<double>(n) / std::pow(2.0, i);
        int32_t theta_i = static_cast<int32_t>(std::min<double>(max_rr, std::ceil(lambda_p / std::max(1.0, x))));
        if (theta_i > static_cast<int32_t>(rr_sets.size())) {
            auto extra = sample_rr_sets(rev_adj, n, theta_i - static_cast<int32_t>(rr_sets.size()), rng);
            rr_sets.insert(rr_sets.end(), std::make_move_iterator(extra.begin()), std::make_move_iterator(extra.end()));
        }
        auto res = max_cover_rr(rr_sets, n, k_eff);
        if (n * res.second >= (1.0 + eps_p) * x || theta_i >= max_rr) {
            lb = std::max(1.0, (n * res.second) / (1.0 + eps_p));
            break;
        }
    }

    double e_const = std::exp(1.0);
    double alpha = std::sqrt(ell_eff * log_n + std::log(2.0));
    double beta = std::sqrt((1.0 - 1.0 / e_const) * (log_comb + ell_eff * log_n + std::log(2.0)));
    double lambda_star = 2.0 * n * std::pow((1.0 - 1.0 / e_const) * alpha + beta, 2) / (eps * eps);
    int32_t theta = static_cast<int32_t>(std::min<double>(max_rr, std::ceil(lambda_star / std::max(1.0, lb))));
    if (theta > static_cast<int32_t>(rr_sets.size())) {
        auto extra = sample_rr_sets(rev_adj, n, theta - static_cast<int32_t>(rr_sets.size()), rng);
        rr_sets.insert(rr_sets.end(), std::make_move_iterator(extra.begin()), std::make_move_iterator(extra.end()));
    }

    auto final_res = max_cover_rr(rr_sets, n, k_eff);
    std::cout << rr_sets.size();
    for (int32_t s : final_res.first) {
        std::cout << " " << s;
    }
    std::cout << "\n";
    return 0;
}
