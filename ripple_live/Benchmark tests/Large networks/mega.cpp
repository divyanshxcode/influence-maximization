#include <vector>
#include <queue>
#include <random>
#include <iostream>
#include <algorithm>
#include <cstdint>
using namespace std;
struct World {
 vector<int> ptr,idx;
 vector<uint8_t> active;
 World(int n,int m,const int* off,const int* dst,const double* p,mt19937_64 &rng,bool train):ptr(n+1),active(train?n:0,0){
 idx.reserve(n);
 for(int u=0;u<n;u++){
  for(int j=off[u];j<off[u+1];j++){
   if((rng()>>11)*0x1.0p-53<p[dst[j]]) idx.push_back(dst[j]);
  }
  ptr[u+1]=idx.size();
 }
 }
};
struct Search{
 vector<int> seen,q;int step=0;
 Search(int n):seen(n),q(n){}
 int go(World& w,const int* seeds,int k,bool mark=false){
  ++step;int len=0;
  for(int i=0;i<k;i++){int u=seeds[i]; if(seen[u]!=step&&(w.active.empty()||!w.active[u])){q[len++]=u;seen[u]=step;}}
  for(int b=0;b<len;b++){
   int u=q[b];
   for(int a=w.ptr[u];a<w.ptr[u+1];a++){
    int v=w.idx[a];
    if(seen[v]!=step&&(w.active.empty()||!w.active[v])){seen[v]=step;q[len++]=v;}
   }
  }
  if(mark) for(int j=0;j<len;j++)w.active[q[j]]=1;
  return len;
 }
};
extern "C" void solve(int n,int m,int* off,int* dst,double* p,int count,int* cand,int k,int* result,int trials,int seed,int train){
 mt19937_64 rng(seed);Search s(n);
 if(!train){
  for(int t=0;t<trials;t++){
   World w(n,m,off,dst,p,rng,false);
   for(int a=0;a<count;a++)result[t*count+a]=s.go(w,cand+a*k,k);
  }
  return;
 }
 vector<World> worlds;worlds.reserve(trials);
 for(int t=0;t<trials;t++)worlds.emplace_back(n,m,off,dst,p,rng,true);
 using Entry=pair<int,pair<int,int>>;
 priority_queue<Entry> heap;
 auto score=[&](int u,int t){
  int gain=0;for(auto& w:worlds)gain+=s.go(w,&u,1);
  heap.push({gain,{-u,t}});
 };
 for(int j=0;j<count;j++)score(cand[j],0);
 for(int t=0;t<k;){
  auto entry=heap.top();heap.pop();int u=-entry.second.first;
  if(entry.second.second==t){result[t++]=u;for(auto& w:worlds)s.go(w,&u,1,true);}
  else score(u,t);
 }
}
