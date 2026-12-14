"""Validate the entire experiment and export paired differences and runtimes."""
import csv, json, sys
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import t
from compare import ROOT, ARMS, load, write, native
from evaluate import batch
GRAPHS=['YouTube','MathOverflow','AskUbuntu','WikiTalk-tail1M','Email-EuAll']
OUT=ROOT/'results'
def ci(d):
    half=float(t.ppf(.975,len(d)-1)*np.std(d,ddof=1)/np.sqrt(len(d)))
    return [round(float(v),4) for v in [np.mean(d),np.mean(d)-half,np.mean(d)+half]]
def analyze(name):
    r=OUT/name
    seeds=list(range(101,121 if name=='YouTube' else 111))
    data=[json.loads((r/f'run-{i}.json').read_text()) for i in seeds]
    index={}
    def index_of(s):
        s=tuple(sorted(s))
        if s not in index:index[s]=len(index)
        return index[s]
    keys=[]
    for seed,record in zip(seeds,data):
        assert set(record)==set(ARMS)
        assert set(record['V1']['info']['initial'])==set(record['Structural']['selection'])
        positions={}
        for key in ARMS:
            assert record[key]['seed']==seed and len(set(record[key]['selection']))==20
            positions[key]=index_of(record[key]['selection'])
        info=record['V2']['info']
        for key in ['initial','proposal']:
            positions[key]=index_of(info[key])
        assert positions['V2']==positions['proposal' if info['accepted'] else 'initial']
        keys.append(positions)
    sets=[list(x) for x in index]
    matrix=r/'worlds.npy'
    if matrix.exists() and json.loads((r/'order.json').read_text())==sets:
        scores=np.load(matrix)
    else:
        print('Evaluating',name,len(sets),'unique seed sets',flush=True)
        f,_,ids=load(name)
        for row in data:
            for rec in row.values():
                assert ids[rec['selection']].tolist()==rec['original']
        scores=batch(f,sets)
        np.testing.assert_array_equal(scores[:2,:32],native.paired_spread_csr_eval(f,sets[:2],32,735123,8))
        write(r/'order.json',sets)
        np.save(matrix,scores)
    assert scores.shape==(len(sets),1000)
    means=scores.mean(axis=1)
    sp={k:np.array([means[v[k]] for v in keys]) for k in keys[0]}
    details=[]
    summary=[]
    for key in ARMS:
        secs=[x[key]['seconds'] for x in data]
        d=ci(sp['V2']-sp[key])
        summary.append([name,key,len(data),round(sp[key].mean(),4),round(np.median(secs),6),
                        round(np.quantile(secs,.25),6),round(np.quantile(secs,.75),6),*d])
        for j,sd in enumerate(seeds):
            row=data[j][key]
            info=row['info']
            details.append([name,sd,key,sp[key][j],round(secs[j],6),info.get('pool',info.get('shortlist_size','')),
                info.get('rr',info.get('rr_sets','')),info.get('stable',''),info.get('swaps',''),info.get('accepted',''),
                sp['initial'][j] if key=='V2' else '',sp['proposal'][j] if key=='V2' else ''])
    diag=[x['V2']['info'] for x in data]
    print(name,summary[-1],flush=True)
    stats=dict(pool_counts=dict(Counter(x['pool'] for x in diag)),stable=sum(x['stable'] for x in diag),
               median_rr=float(np.median([x['rr'] for x in diag])),proposed=sum(x['swaps']>0 for x in diag),
               accepted=sum(x['accepted'] for x in diag),initial=float(sp['initial'].mean()),
               unverified=float(sp['proposal'].mean()),verified=float(sp['V2'].mean()),
               verified_minus_v1=ci(sp['V2']-sp['V1']))
    return summary,details,stats

def report(names):
    summary=[];details=[];stats={}
    for name in names:
        a,b,c=analyze(name)
        summary.extend(a);details.extend(b);stats[name]=c
    for path,header,rows in [('comparison','network,method,runs,mean_reach,median_seconds,q1_seconds,q3_seconds,V2_minus_method,ci95_lower,ci95_upper',summary),('runs','network,selection_seed,method,mean_reach,seconds,pool,RR_sets,stable,proposed_swaps,accepted,pre_swap_reach,unverified_reach',details)]:
        with (OUT/(path+'.csv')).open('w',newline='') as h:
            w=csv.writer(h);w.writerow(header.split(','));w.writerows(rows)
    write(OUT/'diagnostics.json',stats)
if __name__=='__main__':report(sys.argv[1:] or GRAPHS)
