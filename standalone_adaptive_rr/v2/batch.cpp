// Independent cascade, using the same live-edge hash as the original evaluator.
// Propagate up to 64 seed sets at once. Only newly arriving bits require work.
#include <algorithm>
#include <cstdint>
#include <thread>
#include <vector>
static uint64_t mix(uint64_t x) {
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
extern "C" void evaluate(int n,const int64_t* ptr,const int* idx,const float* prob,
    int methods,const int* starts,int k,int trials,uint64_t seed,int threads,int* out) {
    auto worker=[&](int id) {
        std::vector<uint64_t> seen(n),todo(n);
        std::vector<int> queue, touched;
        queue.reserve(n); touched.reserve(n);
        auto add=[&](int v,uint64_t word) {
            uint64_t fresh=word&~seen[v];
            if(!fresh) return;
            if(!seen[v]) touched.push_back(v);
            if(!todo[v]) queue.push_back(v);
            seen[v]|=fresh; todo[v]|=fresh;
        };
        for(int t=id;t<trials;t+=threads) {
            uint64_t key=seed^((uint64_t(t)+1)*0x9e3779b97f4a7c15ULL);
            for(int j=0;j<methods;j+=64) {
                int m=std::min(methods-j,64);
                queue.clear();touched.clear();
                for(int i=0;i<m;++i) for(int a=0;a<k;++a)
                    add(starts[(j+i)*k+a],uint64_t(1)<<i);
                for(size_t h=0;h<queue.size();++h) {
                    int u=queue[h]; uint64_t bits=todo[u]; todo[u]=0;
                    for(int64_t e=ptr[u];e<ptr[u+1];++e) {
                        uint64_t hash=mix(key^((uint64_t(e)+1)*0xbf58476d1ce4e5b9ULL));
                        if(float((hash>>40)*(1.0/16777216.0))<prob[e]) add(idx[e],bits);
                    }
                }
                // Count each bit column with binary carries, even for dense masks.
                uint64_t bins[32]={};
                for(int v:touched) {
                    uint64_t carry=seen[v]; seen[v]=0;
                    for(int b=0;carry;++b) {
                        uint64_t next=bins[b]&carry;
                        bins[b]^=carry; carry=next;
                    }
                }
                for(int i=0;i<m;++i) {
                    int count=0;
                    for(int b=0;b<31;++b) count|=int((bins[b]>>i)&1)<<b;
                    out[(j+i)*trials+t]=count;
                }
            }
        }
    };
    std::vector<std::thread> workers;
    for(int i=0;i<threads;++i) workers.emplace_back(worker,i);
    for(auto& w:workers) w.join();
}
