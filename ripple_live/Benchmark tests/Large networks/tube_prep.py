import numpy as np
from scipy.sparse import csr_matrix
a=np.loadtxt('com-youtube.ungraph.txt.gz',dtype=np.int32)
ids,ix=np.unique(a.ravel(),return_inverse=True)
x,y=ix.reshape(-1,2).T
n=len(ids)
adj=csr_matrix((np.ones(len(a),np.int8),(x,y)),shape=(n,n))
adj=adj.maximum(adj.T);adj.sort_indices()
assert adj.nnz==len(a)*2 and not adj.diagonal().any() and n==1134890
np.savez('tube.npz',ids=ids,indptr=adj.indptr,indices=adj.indices)
print(n,adj.nnz)
