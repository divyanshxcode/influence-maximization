// Compare the optimized single-exchange search with exhaustive coverage counts.
#include "cpp_imm/rr_solver.cpp"
#include <cassert>
#include <iostream>

static int coverage(const CandidateRRStore& store, const std::vector<int32_t>& seeds) {
    std::vector<bool> hit(store.R);
    for (int c: seeds)
        for (int r: store.cand_to_rr[c]) hit[r]=true;
    return std::count(hit.begin(),hit.end(),true);
}

int main() {
    std::mt19937 gen(87);
    int accepted=0;
    for (int t=0;t<500;++t) {
        const int c=3+gen()%15, k=1+gen()%c;
        CandidateRRStore store(c);
        store.R=10+gen()%100;
        std::vector<int32_t> ids, seeds;
        for (int j=0;j<c;++j) {
            ids.push_back(j);
            if (j<k) seeds.push_back(j);
            for (int r=0;r<store.R;++r)
                if (gen()%5==0) store.cand_to_rr[j].push_back(r);
        }
        int before=coverage(store,seeds), best=before;
        for (int i=0;i<k;++i) for (int j=k;j<c;++j) {
            auto tmp=seeds;
            tmp[i]=j;
            best=std::max(best,coverage(store,tmp));
        }
        const int min_gain=1+t%5;
        int32_t stats[3];
        refine(store,ids.data(),ids,seeds,1,min_gain,stats);
        int target=(best-before>=min_gain ? best : before);
        assert(coverage(store,seeds)==target);
        assert(stats[0]==before && stats[1]==target-before && stats[2]==(target>before));
        accepted+=stats[2];
    }
    std::cout<<"500 exhaustive checks passed, "<<accepted<<" swaps accepted\n";
}
