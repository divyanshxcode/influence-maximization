from pathlib import Path
import sys,ctypes as ct,numpy as np,time,json,subprocess
from scipy.sparse import csr_matrix
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here/'pinned'))
z=np.load('tube.npz')
ids=z['ids'];n=len(ids);off=z['indptr'];dst=z['indices'];deg=np.diff(off);m=len(dst)
prob=np.clip(1/deg,.01,.5)
A=csr_matrix((prob[dst],dst,off),shape=(n,n))
solve=ct.CDLL('./mega.dylib').solve
solve.restype=None
def celf(cand,train=True):
 c=np.ascontiguousarray(cand,dtype=np.int32)
 assert c.min()>=0 and c.max()<n and (len(c)>=20 if train else c.shape[1]==20)
 out=np.zeros(20 if train else (1000,len(c)),np.int32)
 ptr=lambda x:ct.c_void_p(x.ctypes.data)
 assert all(x.dtype==np.int32 and x.flags.c_contiguous for x in [off,dst,c,out]) and prob.dtype==np.float64
 solve(n,m,ptr(off),ptr(dst),ptr(prob),len(c),ptr(c),20,ptr(out),100 if train else 1000,42 if train else 23319,int(train))
 return out
def save(method,s,t):
 assert len(set(s))==20 and min(s)>=0 and max(s)<n
 Path('YouTube-'+method+'.json').write_text(json.dumps(dict(method=method,idx=list(map(int,s)),seconds=t)))
 print(method,t,flush=True)
clock=time.perf_counter
if __name__=='__main__':
 for method in sys.argv[1:]:
  if Path('YouTube-'+method+'.json').exists():continue
  print('start',method,flush=True)
  t=clock()
  if method=='Degree':s=np.lexsort((-deg,-np.asarray(A.sum(axis=1)).ravel()))[:20]
  if method=='CELF':
   w=A@np.ones(n);s=celf(np.argsort(-(w+A@w),kind='stable')[:300])
  if method=='Random':s=np.random.default_rng(42).choice(n,20,replace=False)
  if method=='PageRank':
   # Reversed graph, normalized by outgoing probability sum
   B=A.T.tocsr();norm=B@np.ones(n);x=np.full(n,1/n)
   for _ in range(100):
    y=.85*(B.T@(x/norm))+.15/n
    if abs(y-x).sum()<1e-7:break
    x=y
   s=np.argsort(-y,kind='stable')[:20]
  if method=='IMMcpp':
   with open('tube-imm.txt','w') as f:
    f.write(f'{n} {m}\n')
    for start in range(0,n,30000):
     j=slice(start,start+30000)
     u=np.repeat(np.arange(start,min(start+30000,n)),deg[j])
     v=dst[off[start]:off[min(start+30000,n)]]
     f.writelines(f'{a} {b} {p:.6f}\n' for a,b,p in zip(u,v,prob[v]))
   data=subprocess.check_output(['./solver','tube-imm.txt','20','0.25','42','10000'],text=True)
   s=list(map(int,data.split()[1:21]))
   Path('tube-imm.txt').unlink()
  save(method,s,clock()-t)
