"""Adaptive Structural-RR for square, probability-weighted SciPy CSR graphs."""
import ctypes as ct
import time
import numpy as np
import rr_native as rr


def shortlist(fwd, rev, eligible=None):
    """Use the project's exact 150/75/75 distinct candidate quotas."""
    n=fwd.shape[0]
    allowed=np.ones(n,dtype=bool)
    if eligible is not None:
        allowed[:]=False
        for u in eligible:
            if 0<=u<n:
                allowed[u]=True
    count=int(allowed.sum())
    result={}
    if not count:
        return []
    for score,quota in [(rr.csr_two_hop_scores(fwd),150),
                        (rr.csr_weighted_degree_scores(fwd),75),
                        (rr.csr_reverse_pagerank(rev),75)]:
        if len(result)==count:
            break
        vals=np.where(allowed,score,-np.inf)
        scan=min(count,max(quota*4,len(result)+quota+32))
        top=np.argpartition(-vals,scan-1)[:scan]
        goal=len(result)+quota
        for u in top[np.argsort(-vals[top],kind='stable')]:
            result[int(u)]=None
            if len(result)==goal:
                break
    return list(result)


def select(rev,candidates,k=20,seed=42,threads=8,min_gain=2,rounds=2,fixed_rr=0):
    """Return node IDs, pre-swap node IDs, and RR diagnostics. min_gain counts RR sets."""
    if k<0 or min_gain<1 or rounds<1 or threads<1 or fixed_rr<0:
        raise ValueError('Invalid budget, gain, rounds, threads or sample count')
    n=rev.shape[0]
    if rev.shape!=(n,n) or rev.format!='csr':
        raise ValueError('Expected square reverse CSR matrix')
    pool=np.array(list(dict.fromkeys(int(u) for u in candidates if 0<=int(u)<n)),dtype=np.int32)
    k=min(k,len(pool))
    if not k:
        return [],[],dict(rr=0,covered=0,gain=0,swaps=0,seconds=0.)
    lib=rr._ensure_lib()
    fn=lib.adaptive_rr_solve
    ip=ct.POINTER(ct.c_int32)
    fn.argtypes=lib.candidate_rr_solve.argtypes+[ct.c_int32,ct.c_int32,ip,ct.POINTER(ct.c_double)]
    fn.restype=ct.c_int32
    start=time.perf_counter()
    ptr,idx,p=rr._csr_ptrs(rev)
    out=np.empty(2*k,np.int32)
    stats=np.zeros(3,np.int32)
    overhead=ct.c_double()
    total=fn(n,ptr.ctypes.data_as(ct.POINTER(ct.c_int64)),idx.ctypes.data_as(ip),
             p.ctypes.data_as(ct.POINTER(ct.c_float)),pool.ctypes.data_as(ip),len(pool),
             k,0.25,seed,40000,threads,fixed_rr,out.ctypes.data_as(ip),rounds,min_gain,
             stats.ctypes.data_as(ip),ct.byref(overhead))
    return out[k:].tolist(),out[:k].tolist(),dict(rr=total,covered=int(stats[0]),
        refine_sec=overhead.value,gain=int(stats[1]),swaps=int(stats[2]),seconds=time.perf_counter()-start)


def adaptive_structural_rr(fwd,k=20,eligible=None,**params):
    """Convenience entry point including graph reversal and candidate preparation."""
    start=time.perf_counter()
    rev=fwd.T.tocsr()
    chosen,initial,info=select(rev,shortlist(fwd,rev,eligible),k=k,**params)
    info.update(initial=initial,total_seconds=time.perf_counter()-start)
    return chosen,info
