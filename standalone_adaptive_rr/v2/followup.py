"""Exploratory fresh-seed Email-EuAll cap check after the main experiment."""
from compare import load,ROOT,write,v1
from report import ci
from policy import choose,prepare
from evaluate import batch
import numpy as np
import time,csv
f,r,_=load('Email-EuAll')
prepare()
v1.rr._ensure_lib()
rows=[]
names=['V1','V2_22000','V2_40000']
for seed in range(301,321):
    for method in np.roll(names,seed%3).tolist():
        t=time.perf_counter()
        if method=='V1':
            s,_,info=v1.select(r,v1.shortlist(f,r),seed=seed)
        else:
            s,_,info=choose(f,r,seed=seed,cap=int(method.split('_')[1]))
        rows.append(dict(seed=seed,method=method,seconds=time.perf_counter()-t,rr=info['rr'],selection=s))
scores=batch(f,[x['selection'] for x in rows],seed=935187)
for row,mean in zip(rows,scores.mean(axis=1)):row['reach']=float(mean)
out=ROOT/'results'
write(out/'email_followup.json',rows)
with (out/'email_followup.csv').open('w',newline='') as h:
    w=csv.DictWriter(h,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
for method in names:
    sel=[x for x in rows if x['method']==method]
    avg=np.array([x['reach'] for x in sel])
    baseline=np.array([x['reach'] for x in rows if x['method']=='V2_22000'])
    print(method,round(avg.mean(),3),round(np.median([x['seconds'] for x in sel]),5),
          np.median([x['rr'] for x in sel]),ci(avg-baseline))
