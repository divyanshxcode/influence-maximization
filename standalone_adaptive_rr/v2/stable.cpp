// Reuse the project's deterministic sample generator and V1 coverage search.
#include "../cpp_imm/rr_solver.cpp"

// Re-score the previous seed set on the expanded sample bank, not the old bank.
static int hits(const CandidateRRStore& bank, const std::vector<int>& pos,
                const std::vector<int>& selected) {
    std::vector<unsigned char> seen(bank.R);
    int count=0;
    for(int u:selected) for(int id:bank.cand_to_rr[pos[u]]) {
        if(!seen[id]) {++count;seen[id]=1;}
    }
    return count;
}

extern "C" int stable_select(int n,const int64_t* off,const int* idx,const float* prob,
    const int* pool,int c,int k,uint64_t seed,int threads,int initial,int step,int cap,
    int* before,int* after,int* stats,int* trace) {
    if(n<=0 || c<k || k<=0 || initial<1 || step<1 || cap<initial) return -1;
    std::vector<int> pos(n,-1);
    for(int i=0;i<c;++i) {
        if(pool[i]<0 || pool[i]>=n || pos[pool[i]]!=-1) return -2;
        pos[pool[i]]=i;
    }
    CandidateRRStore bank(c);
    std::vector<int> previous, current;
    int stable=0, batches=0;
    while(bank.R<cap) {
        int extra=bank.R==0 ? initial:std::min(step,cap-bank.R);
        append_parallel_cand_rr(n,off,idx,prob,pos.data(),extra,seed,threads,bank);
        max_cover_cand_store(bank,pool,k,current);
        int covered=hits(bank,pos,current), overlap=0, old=-1;
        if(!previous.empty()) {
            old=hits(bank,pos,previous);
            for(int u:previous) overlap+=std::find(current.begin(),current.end(),u)!=current.end();
            // Heuristic consistency check, not an IMM approximation guarantee.
            bool close=covered>0 && 100*overlap>=65*k &&
                       1000LL*std::abs(covered-old)<=3LL*covered;
            stable=close ? stable+1:0;
        }
        for(int value:{bank.R,covered,old,overlap,stable}) *trace++=value;
        ++batches;
        if(stable>=2) break;
        previous=current;
    }
    std::copy(current.begin(),current.end(),before);
    refine(bank,pool,pos,current,2,2,stats);
    std::copy(current.begin(),current.end(),after);
    return batches;
}
