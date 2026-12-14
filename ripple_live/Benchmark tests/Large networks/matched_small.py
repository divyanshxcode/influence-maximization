import json,csv,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'pinned'))
import numpy as np,networkx as nx
from src.baselines import celf_seeds
from src.ic_simulator import FastICGraph
from src.live_edges import live_worlds
from scipy.sparse.csgraph import breadth_first_order
def benchmark(i,name):
 z=np.load(str(i)+'.npz');ids=z['ids'];n=len(ids);pairs=z['pairs']
 g=nx.DiGraph();g.add_nodes_from(range(n))
 weights=np.clip(1/np.maximum(1,np.bincount(pairs[:,1],minlength=n)),.01,.5)
 g.add_weighted_edges_from((u,v,float(weights[v])) for u,v in pairs.tolist())
 t=time.perf_counter()
 s=celf_seeds(g,20,mc_sims=100,candidate_limit=100)[0]
 sec=time.perf_counter()-t
 ref=json.loads(Path(name+'-Hybrid100.json').read_text())
 vals=np.array([[len(breadth_first_order(w,n+j,return_predecessors=False))-1 for j in range(2)] for w in live_worlds(FastICGraph(g),1000,23319,[s,ref['idx']])])
 np.savetxt(name+'-matched-paired.csv',vals,fmt='%d',delimiter=',',header='TwoHop100,Hybrid100',comments='')
 diff=vals[:,1]-vals[:,0]
 ci=1.96*diff.std(ddof=1)/np.sqrt(len(diff))
 print(name,sec,vals.mean(0),diff.mean(),ci,flush=True)
 return [name,20,100,sec,vals[:,0].mean(),ref['seconds'],vals[:,1].mean(),diff.mean(),diff.mean()-ci,diff.mean()+ci,' '.join(map(str,ids[s]))]
with open('matched-other.csv','w') as out:
 for i,name in enumerate(['MathOverflow','AskUbuntu','WikiTalk-tail1M','Email-EuAll']):
  csv.writer(out).writerow(benchmark(i,name));out.flush()
