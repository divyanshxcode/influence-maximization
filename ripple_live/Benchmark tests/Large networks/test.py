from pathlib import Path
import sys,os,time,json,resource,hashlib
root=Path(sys.argv[1]).resolve()
sys.path.insert(0,str(root))
sys.path.insert(0,str(Path(__file__).resolve().parent/"pinned"))
import networkx as nx,numpy as np,torch
from src.models import GLIEGraphTransformer,build_glie_gt_lite,neural_adaptive_select,glie_gt_hybrid_select
from src.baselines import degree_seeds,random_seeds,pagerank_seeds,celf_seeds,imm_seeds,imm_cpp_seeds
from src.ic_simulator import FastICGraph
from src.live_edges import live_worlds
from scipy.sparse.csgraph import breadth_first_order
torch.set_num_threads(1)
k=20
def load(model,name):
 p=root/'checkpoints'/name
 model.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
 print(name,hashlib.sha256(p.read_bytes()).hexdigest(),flush=True)
 return model.eval()
lite=load(build_glie_gt_lite(),'glie_gt_lite_distilled.pt')
full=load(GLIEGraphTransformer(),'glie_gt.pt')
i=int(sys.argv[2])
z=np.load(str(i)+'.npz')
ids=z['ids'];n=len(ids);pairs=z['pairs']
g=nx.DiGraph();g.add_nodes_from(range(n))
weights=np.clip(1/np.maximum(1,np.bincount(pairs[:,1],minlength=n)),.01,.5)
g.add_weighted_edges_from((u,v,float(weights[v])) for u,v in pairs.tolist())
name=['MathOverflow','AskUbuntu','WikiTalk-tail1M','Email-EuAll'][i]
print(name,n,g.size(),flush=True)
# Keep the same eight verification candidates while limiting peak memory.
if i>0:
 original=full.forward
 def chunked(data,masks,**kw):
  if len(masks)<=2:return original(data,masks,**kw)
  return torch.cat([original(data,part,**kw) for part in masks.split(2)])
 full.forward=chunked
fns={'IMMcpp':lambda:imm_cpp_seeds(g,k,max_rr=10000),'Degree':lambda:degree_seeds(g,k),'Random':lambda:random_seeds(g,k),'PageRank':lambda:pagerank_seeds(g,k),'IMM':lambda:imm_seeds(g,k,max_rr=10000),'Hybrid50':lambda:glie_gt_hybrid_select(lite,g,k,filter_k=50,mc_sims=100),'Hybrid100':lambda:glie_gt_hybrid_select(lite,g,k,filter_k=100,mc_sims=100),'CELF':lambda:celf_seeds(g,k,mc_sims=100,candidate_limit=300),'Lite4':lambda:neural_adaptive_select(lite,g,k,block_size=4,top_m_verify=4),'GLIE-GT':lambda:neural_adaptive_select(full,g,k,block_size=1,top_m_verify=8)}
for m in sys.argv[3:]:
 path=Path(name+'-'+m+'.json')
 if m=='eval':
  import csv
  results=[json.loads(Path(name+'-'+a+'.json').read_text()) for a in fns if Path(name+'-'+a+'.json').exists()]
  sets=[r['idx'] for r in results]
  ref=[r['method'] for r in results].index('CELF')
  sim=FastICGraph(g)
  trials=1000
  vals=np.empty((trials,len(sets)),dtype=int)
  for j,w in enumerate(live_worlds(sim,trials,23319,sets)):
   vals[j]=[len(breadth_first_order(w,n+a,return_predecessors=False))-1 for a in range(len(sets))]
  np.savetxt(name+'-paired.csv',vals,fmt='%d',delimiter=',',header=','.join(r['method'] for r in results),comments='')
  with open(name+'.csv','w') as out:
   writer=csv.writer(out)
   writer.writerow('network events nodes directed_edges k method seconds mean_reach coverage_pct difference_vs_CELF lower95 upper95 speedup_vs_CELF seed_ids'.split())
   for a,r in enumerate(results):
    diff=vals[:,a]-vals[:,ref];ci=1.96*diff.std(ddof=1)/np.sqrt(trials)
    writer.writerow([name,int(z['events']),n,g.size(),k,r['method'],round(r['seconds'],5),vals[:,a].mean(),round(100*vals[:,a].mean()/n,4),diff.mean(),round(diff.mean()-ci,3),round(diff.mean()+ci,3),round(results[ref]['seconds']/r['seconds'],3),' '.join(map(str,ids[r['idx']]))])
    print(name,r['method'],vals[:,a].mean(),flush=True)
  continue
 if path.exists():continue
 print('start',m,flush=True)
 t=time.perf_counter()
 result=fns[m]()
 elapsed=time.perf_counter()-t
 ix=list(map(int,result[0]))
 assert len(set(ix))==len(ix)==k and min(ix)>=0 and max(ix)<n
 path.write_text(json.dumps(dict(method=m,idx=ix,seconds=elapsed)))
 print(name,m,round(elapsed,3),'peak process MB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1000000,flush=True)
