"""Score completed selections in common IC worlds that are never used to select."""
import ctypes as ct
import subprocess, time
from pathlib import Path
import numpy as np
from scipy.sparse import csr_matrix
from src import rr_native as rr
ROOT=Path(__file__).resolve().parent
def batch(f,sets,trials=1000,seed=735123,threads=8):
    so=ROOT/'batch.so'
    if not so.exists() or so.stat().st_mtime<(ROOT/'batch.cpp').stat().st_mtime:
        subprocess.run(['g++','-std=c++17','-O3','-pthread','-fPIC','-shared',str(ROOT/'batch.cpp'),'-o',str(so)],check=True)
    s=np.ascontiguousarray(sets,dtype=np.int32)
    if s.ndim!=2 or s.min()<0 or s.max()>=f.shape[0] or threads<1:raise ValueError('Invalid input')
    out=np.empty((len(sets),trials),dtype=np.int32)
    ptr,idx,p=rr._csr_ptrs(f)
    fun=ct.CDLL(str(so)).evaluate
    I=ct.c_int32
    P=ct.c_void_p
    fun.argtypes=[I,P,P,P,I,P,I,I,ct.c_uint64,I,P]
    fun.restype=None
    fun(f.shape[0],ptr.ctypes.data,idx.ctypes.data,p.ctypes.data,len(s),s.ctypes.data,
        s.shape[1],trials,seed,threads,out.ctypes.data)
    return out

def check():
    rng=np.random.default_rng(601)
    g=rng.uniform(size=(220,220))
    g[g>.045]=0
    f=csr_matrix((g*10).astype(np.float32))
    s=rng.integers(0,220,(143,20)).tolist()
    np.testing.assert_array_equal(batch(f,s,trials=75,threads=4),rr.paired_spread_csr_eval(f,s,75,735123,2))
    print('10725 exact reference counts matched',flush=True)
if __name__=='__main__': check()
