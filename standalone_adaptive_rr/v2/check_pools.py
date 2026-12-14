"""A sensitivity check only. It does not change the selection benchmark."""
import csv
from report import GRAPHS,OUT,load
from policy import make_pool
with (OUT/'pool_sensitivity.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['graph','seed_budget','ratio','pool_size'])
    for n in GRAPHS:
        fwd,rev,_=load(n)
        for k in (5,10,20,50,100):
            c,r=make_pool(fwd,rev,k)
            assert len(set(c))==len(c) and len(c) in [100,300,600]
            w.writerow([n,k,round(r,5),len(c)])
