from pathlib import Path
import numpy as np,sys,gzip
from collections import deque
base=Path(sys.argv[1])/'data'
for i,name in enumerate(['sx-mathoverflow','sx-askubuntu','wiki-talk-temporal']):
 if i==2:
  with open(base/(name+'.txt')) as f:a=np.loadtxt(list(deque(f,maxlen=1000000)),dtype=np.int64)
 else:a=np.loadtxt(base/(name+('.txt.gz' if i else '.txt')),dtype=np.int64)
 pairs=np.unique(a[a[:,0]!=a[:,1],:2],axis=0)
 ids,ij=np.unique(pairs.ravel(),return_inverse=True)
 print(name,len(a),len(ids),len(pairs),a[:,2].min(),a[:,2].max(),flush=True)
 np.savez(str(i)+'.npz',ids=ids,pairs=ij.reshape(-1,2).astype('int32'),events=len(a))
