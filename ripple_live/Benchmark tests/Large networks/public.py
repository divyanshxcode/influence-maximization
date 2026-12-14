import numpy as np
a=np.loadtxt('email-EuAll.txt.gz',dtype=np.int64)
ids=np.unique(a);pairs=np.unique(a[a[:,0]!=a[:,1]],axis=0)
np.savez('3.npz',ids=ids,pairs=np.searchsorted(ids,pairs).astype('int32'),events=len(a))
print('Email-EuAll',len(ids),len(pairs),flush=True)
