# Verify the compiled spread kernel and CELF decisions against direct Python greedy search.
import numpy as np, ctypes as ct, subprocess
from pathlib import Path
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order
import networkx as nx
a=csr_matrix(nx.to_scipy_sparse_array(nx.gnp_random_graph(70,.07,seed=15,directed=True),format='csr'))
off=a.indptr.astype(np.int32);dst=a.indices.astype(np.int32);p=np.linspace(.02,.48,70)
solve=ct.CDLL('./mega.dylib').solve;solve.restype=None
ptr=lambda x:ct.c_void_p(x.ctypes.data)
code='#include <random>\n#include <cstdio>\nint main(){std::mt19937_64 gen(42);for(int i=0;i<'+str(100*len(dst))+';i++){auto v=gen();fwrite(&v,8,1,stdout);}}'
subprocess.run(['clang++','-std=c++17','-x','c++','-','-o','test-rng'],input=code.encode(),check=True)
rng=np.frombuffer(subprocess.check_output(['./test-rng']),dtype=np.uint64).reshape(100,-1)
draw=(rng>>11)*2.**-53
worlds=[]
for trial in draw:
 g=csr_matrix(((trial<p[dst]).astype(int),dst.copy(),off.copy()),shape=(70,70))
 g.eliminate_zeros()
 worlds.append([set(breadth_first_order(g,j,return_predecessors=False)) for j in range(70)])
covers=[set() for _ in worlds];selected=[]
for _ in range(20):
 u=max((x for x in range(70) if x not in selected),key=lambda x:sum(len(w[x]-s) for w,s in zip(worlds,covers)))
 selected.append(u)
 for w,s in zip(worlds,covers):s.update(w[u])
cand=np.arange(70,dtype=np.int32);out=np.zeros(20,np.int32)
solve(70,len(dst),ptr(off),ptr(dst),ptr(p),70,ptr(cand),20,ptr(out),100,42,1)
assert list(out)==selected
sets=np.array([selected,list(range(20)),list(range(25,45))],np.int32)
vals=np.empty((100,3),np.int32)
solve(70,len(dst),ptr(off),ptr(dst),ptr(p),3,ptr(sets),20,ptr(vals),100,42,0)
expected=np.array([[len(set().union(*(w[u] for u in seeds))) for seeds in sets] for w in worlds])
assert np.array_equal(vals,expected)
print('PASS: all 20 CELF choices and 300 reach counts match independent Python computation')
