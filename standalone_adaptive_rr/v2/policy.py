"""Adaptive Structural-RR v2. Selection, verification and reporting use separate coins."""
import ctypes as ct
from pathlib import Path
from functools import lru_cache
import subprocess
import time
import numpy as np
from src import rr_native as rr

ROOT=Path(__file__).resolve().parent

@lru_cache(None)
def prepare():
    cpp=ROOT/'stable.cpp'
    lib=ROOT/'stable.so'
    sources=[cpp,ROOT.parent/'cpp_imm/rr_solver.cpp',ROOT.parent/'cpp_imm/refine.hpp']
    if not lib.exists() or any(x.stat().st_mtime>lib.stat().st_mtime for x in sources):
        subprocess.run(['g++','-O3','-std=c++17','-pthread','-shared','-fPIC',str(cpp),'-o',str(lib)],check=True)
    I=ct.c_int32
    ip=ct.POINTER(I)
    fn=ct.CDLL(str(lib)).stable_select
    fn.argtypes=[I,ct.POINTER(ct.c_int64),ip,ct.POINTER(ct.c_float),ip,I,I,ct.c_uint64,I,I,I,I,ip,ip,ip,ip]
    fn.restype=I
    rr._ensure_lib()
    return fn

def pool_size(ratio,k):
    """Expand when the two-hop score decays slowly beyond the requested budget."""
    target=100 if ratio<.25 else 300 if ratio<.70 else 600
    return max(target,k)

def make_pool(f,r,k,eligible=None):
    n=f.shape[0]
    allowed=np.ones(n,bool)
    if eligible is not None:
        allowed[:]=False
        for u in eligible:
            if 0<=u<n: allowed[u]=True
    count=int(allowed.sum())
    if not count or k==0:return [],0.
    two=rr.csr_two_hop_scores(f)
    rank=min(count,max(100,5*k))
    values=np.partition(-two[allowed],[min(k,count)-1,rank-1])
    peak=-values[min(k,count)-1]
    ratio=float(-values[rank-1]/peak) if peak>0 else 0.
    size=min(count,pool_size(ratio,k))
    output={}
    for scores,goal in [(two,size//2),(rr.csr_weighted_degree_scores(f),size*3//4),
                        (rr.csr_reverse_pagerank(r),size)]:
        if len(output)>=goal:continue
        vals=np.where(allowed,scores,-np.inf)
        scan=min(count,goal+32)
        top=np.argpartition(-vals,scan-1)[:scan]
        for u in top[np.argsort(-vals[top],kind='stable')]:
            output[int(u)]=None
            if len(output)==goal:break
    return list(output),ratio

def verify(delta):
    """Require a positive one-sided normal lower bound on a fresh paired sample."""
    delta=np.asarray(delta,dtype=float)
    mean=float(delta.mean())
    lower=mean-1.645*float(delta.std(ddof=1))/np.sqrt(len(delta))
    return mean,float(lower),bool(lower>0)

def choose(f,r=None,k=20,seed=42,threads=8,eligible=None,initial=6000,step=4000,cap=22000,trials=96):
    t=time.perf_counter()
    if not (0<initial<=cap<=1000000 and 1<=step and 1<=threads<=256 and k>=0 and trials>=2):
        raise ValueError('Invalid sampling parameters')
    if r is None:r=f.T.tocsr()
    if f.shape!=r.shape or f.shape[0]!=f.shape[1] or f.format!='csr' or r.format!='csr':
        raise ValueError('Expected a square CSR graph and its CSR transpose')
    pool,ratio=make_pool(f,r,k,eligible)
    k=min(k,len(pool))
    if not k:return [],time.perf_counter()-t,dict(pool=0,rr=0,accepted=False)
    c=np.array(pool,dtype=np.int32)
    a=np.empty(k,np.int32)
    b=np.empty_like(a)
    stats=np.empty(3,np.int32)
    history=np.empty((1+(cap-initial+step-1)//step,5),np.int32)
    ptr,idx,p=rr._csr_ptrs(r)
    ip=ct.POINTER(ct.c_int32)
    batches=prepare()(r.shape[0],ptr.ctypes.data_as(ct.POINTER(ct.c_int64)),idx.ctypes.data_as(ip),
       p.ctypes.data_as(ct.POINTER(ct.c_float)),c.ctypes.data_as(ip),len(c),k,seed,threads,
       initial,step,cap,a.ctypes.data_as(ip),b.ctypes.data_as(ip),stats.ctypes.data_as(ip),history.ctypes.data_as(ip))
    if batches<=0:raise RuntimeError('Invalid pool or sample parameters')
    trace=history[:batches].tolist()
    mean=lower=None
    accepted=False
    check=time.perf_counter()
    if stats[2]:
        obs=rr.paired_spread_csr_eval(f,[a,b],trials=trials,seed=seed+9000007,num_threads=threads)
        mean,lower,accepted=verify(obs[1]-obs[0])
    info=dict(pool=len(c),ratio=ratio,rr=trace[-1][0],stable=trace[-1][-1]>=2,history=trace,
              initial=a.tolist(),proposal=b.tolist(),swaps=int(stats[2]),gain=int(stats[1]),
              verification_mean=mean,lower=lower,accepted=accepted,verification_sec=time.perf_counter()-check)
    return (b if accepted else a).tolist(),time.perf_counter()-t,info
