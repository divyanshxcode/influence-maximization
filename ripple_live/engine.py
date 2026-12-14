import os,sys,gzip,json,time,functools
from pathlib import Path
ROOT=Path(os.environ.get('RIPPLE_PACKAGE',Path(__file__).resolve().parents[1]/'BTP_Phase1_Package')).resolve()
sys.path.insert(0,str(ROOT))
import networkx as nx,numpy as np,torch
from src.models import GLIEGraphTransformer, neural_adaptive_select, adaptive_structural_rr_v1_select, adaptive_structural_rr_v2_select, confidence_adaptive_rr_select
from src.baselines import degree_seeds,random_seeds,pagerank_seeds,celf_seeds,imm_seeds
from src.data_loader import assign_weighted_cascade_probs,assign_constant_cascade_probs
from src.ic_simulator import FastICGraph
from src.live_edges import live_worlds
from scipy.sparse.csgraph import breadth_first_order
from time import perf_counter as clock
torch.set_num_threads(1)
model=GLIEGraphTransformer()
model.load_state_dict(torch.load(ROOT/'checkpoints/glie_gt.pt',map_location='cpu',weights_only=True))
model.eval()
names=['ego-Facebook','CA-GrQc','CA-HepTh','Wiki-Vote','p2p-Gnutella08','CollegeMsg','email-Eu-core-temporal','HighSchool2013_proximity_net','soc-sign-bitcoinotc','sx-askubuntu','sx-mathoverflow','wiki-talk-temporal']
labels=['Facebook','CA–GrQc','CA–HepTh','Wiki-Vote','Gnutella08','CollegeMsg','Email EU','High School','Bitcoin OTC','Ask Ubuntu','MathOverflow','Wiki Talk']
@functools.lru_cache(2)
def load(i):
    p=ROOT/'data'/names[i]
    if i in (7,9):
        with gzip.open(str(p)+('.csv.gz' if i==7 else '.txt.gz'),'rt') as f:
            a=np.loadtxt(f,usecols=(1,2,0) if i==7 else (0,1,2),dtype=np.int64)
    elif i==8:
        a=np.loadtxt(str(p)+'.txt',delimiter=',')
        a=a[a[:,2]>0][:,[0,1,3]].astype(np.int64)
    elif i==11:
        from src.data_loader import load_wiki_talk_tail_stream
        _, ev_tail, _ = load_wiki_talk_tail_stream(num_snapshots=5, max_events=250_000)
        a = np.asarray(ev_tail, dtype=np.int64)
        a = a[a[:,0]!=a[:,1]]
        return a[np.argsort(a[:,2], kind='stable')]
    else:
        a=np.loadtxt(str(p)+'.txt',dtype=np.int64)
    a=a[a[:,0]!=a[:,1]]
    return a[np.argsort(a[:,2],kind='stable')] if i>=5 else a

def graph(i,size,window,prob):
    a=load(i)
    if i>=5 and window:a=np.array_split(a,5)[window-1]
    pairs=np.unique(a[:,:2],axis=0)
    ids,counts=np.unique(pairs,return_counts=True)
    total=len(ids)
    if size and size<total:
        ids=np.sort(ids[np.argsort(-counts,kind='stable')[:size]])
        pairs=pairs[np.isin(pairs,ids).all(axis=1)]
    g=nx.DiGraph()
    g.add_nodes_from(range(len(ids)))
    g.add_edges_from(np.searchsorted(ids,pairs).tolist())
    if i in [0,1,2,7]:g.add_edges_from(list(g.reverse().edges()))
    if prob:assign_constant_cascade_probs(g,prob/100)
    else:assign_weighted_cascade_probs(g)
    return g,ids,total

def run(cfg,send=lambda **kw:None):
    i,size,k,b,trials,prob,window,seed=[int(cfg[x]) for x in ['i','size','k','b','trials','prob','window','seed']]
    if not (0<=i<len(names) and size in [400,1500,0] and (size or i in [0,1,2,3,4,5,6,7,8]) and k in [1,5,10,15,25,50] and b in [1,2,4,8] and trials in [50,100,500,1000] and prob in [0,1,5,10] and 0<=window<=5 and 0<=seed<=999999):raise ValueError('Invalid experiment settings')
    started=clock()
    send(stage='Preparing '+labels[i])
    g,ids,total=graph(i,size,window,prob)
    n=len(g)
    if n<k or not g.size():raise ValueError('Try a larger network or a smaller seed budget')
    prep=clock()-started
    methods={
    'GLIE-GT':lambda:neural_adaptive_select(model,g,k,block_size=b,top_m_verify=8),
    'Adaptive-V1':lambda:adaptive_structural_rr_v1_select(G=g,k=k,seed=42,num_threads=4),
    'Adaptive-V2':lambda:adaptive_structural_rr_v2_select(G=g,k=k,seed=42,num_threads=4),
    'Confidence-RR':lambda:confidence_adaptive_rr_select(G=g,k=k,seed=42,num_threads=4),
    'CELF':lambda:celf_seeds(g,k,mc_sims=100,seed=42,candidate_limit=300),
    'IMM':lambda:imm_seeds(g,k,max_rr=10000),
    'Degree':lambda:degree_seeds(g,k),
    'PageRank':lambda:pagerank_seeds(g,k),
    'Random':lambda:random_seeds(g,k)}
    rows=[]
    for name,fn in methods.items():
        send(stage='Selecting seeds · '+name,rows=rows)
        t=clock()
        selected=fn()[0]
        ms=(clock()-t)*1000
        seeds=[int(u) for u in selected]
        if len(set(seeds))!=k:raise RuntimeError(name+' returned a different seed budget')
        rows.append(dict(name=name,ms=ms,seeds=seeds,ids=ids[seeds].tolist()))
    send(stage='Measuring spread',rows=rows)
    t=clock()
    sim=FastICGraph(g)
    values=np.empty((trials,len(rows)))
    groups=[r['seeds'] for r in rows]
    for j,w in enumerate(live_worlds(sim,trials,seed,groups)):
        for m,r in enumerate(rows):
            reached,parent=breadth_first_order(w,n+m)
            values[j,m]=len(reached)-1
            if j==0:
                depth={n+m:-1}
                for u in reached[1:]:depth[int(u)]=depth[int(parent[u])]+1
                del depth[n+m]
                r['depth']=depth
        if j%50==49:send(stage=f'Evaluating · {j+1} / {trials}')
    evaluation=clock()-t
    for m,r in enumerate(rows):
        v=values[:,m]
        r.update(mean=v.mean(),ci=1.96*v.std(ddof=1)/np.sqrt(trials),wave=np.bincount(list(r['depth'].values())).tolist())
    send(stage='Drawing the network')
    view=set(u for r in rows for u in r['seeds'])
    for u in sorted(g,key=g.degree,reverse=True):
        if len(view)>=400:break
        view.add(u)
    h=g.subgraph(sorted(view)).to_undirected()
    pos=nx.spring_layout(h,seed=19,iterations=45,weight=None)
    nodes=list(h)
    idx={u:x for x,u in enumerate(nodes)}
    coords=np.array([pos[u] for u in nodes])
    coords=(coords-coords.min(0))/np.maximum(np.ptp(coords,axis=0),1e-6)
    edges=list(h.edges())
    if len(edges)>3600:edges=[edges[j] for j in np.random.default_rng(19).choice(len(edges),3600,replace=False)]
    for r in rows:
        d=r.pop('depth')
        r['levels']=[d.get(u,-1) for u in nodes]
        del r['seeds']
    return dict(config=cfg,labels=labels,source=names[i],n=n,total=total,edges=g.size(),rows=rows,prep=prep,evaluation=evaluation,seconds=clock()-started,xy=coords.round(5).tolist(),links=[[idx[u],idx[v]] for u,v in edges],stamp=time.strftime('%Y-%m-%d %H:%M:%S'))
if __name__=='__main__':
    for i in range(len(names)):
        out=Path(f'samples/{i}.json')
        if out.exists():continue
        result=run(dict(i=i,size=400,k=5,b=1,trials=100,prob=0,window=0,seed=2026))
        print(labels[i],result['seconds'],flush=True)
        out.write_text(json.dumps(result,separators=(',',':')))
