// Exact single-swap improvement on the candidate hits of the existing RR samples.
// owner[r] is -1 for uncovered, -2 for multiple covers or the sole covering slot.
static void refine(const CandidateRRStore& store, const int32_t* candidates,
                   const std::vector<int32_t>& pos, std::vector<int32_t>& seeds,
                   int rounds, int threshold, int32_t* stats) {
    const int k = static_cast<int>(seeds.size()), c = store.num_cands;
    std::vector<int> owner(store.R), chosen(c), losses(k), saved(k);
    std::fill(stats, stats + 3, 0);
    for (int step = 0; step < rounds; ++step) {
        std::fill(owner.begin(), owner.end(), -1);
        std::fill(chosen.begin(), chosen.end(), 0);
        std::fill(losses.begin(), losses.end(), 0);
        for (int i = 0; i < k; ++i) {
            int slot = pos[seeds[i]];
            chosen[slot] = 1;
            for (int r : store.cand_to_rr[slot])
                owner[r] = (owner[r] == -1 ? i : -2);
        }
        for (int i : owner) if (i >= 0) ++losses[i];
        if (!step) stats[0] = store.R - static_cast<int>(std::count(owner.begin(), owner.end(), -1));
        int best = 0, drop = -1, add = -1;
        for (int j = 0; j < c; ++j) if (!chosen[j]) {
            int fresh = 0;
            std::fill(saved.begin(), saved.end(), 0);
            for (int r : store.cand_to_rr[j]) {
                int i = owner[r];
                if (i == -1) ++fresh;
                else if (i >= 0) ++saved[i];
            }
            if (fresh < threshold || fresh <= best) continue;
            for (int i = 0; i < k; ++i) {
                int delta = fresh - losses[i] + saved[i];
                if (delta > best) {
                    best = delta;
                    drop = i;
                    add = j;
                }
            }
        }
        if (best < threshold || drop < 0) break;
        seeds[drop] = candidates[add];
        stats[1] += best;
        ++stats[2];
    }
}
