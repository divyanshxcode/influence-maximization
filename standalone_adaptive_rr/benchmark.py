"""Run beside the project's BTP_Phase1_Package. No network or training needed."""
from pathlib import Path
import json,time,sys
import numpy as np
from scipy.sparse import csr_matrix
from adaptive import shortlist,select,rr

ROOT=Path(__file__).resolve().parent
PROJECT=ROOT.parent/'BTP_Phase1_Package'
RUN='20261213_154500Z_master_conference_revision'
REF=PROJECT/'results/runs'/RUN/'large_network_rr_benchmark.json'
RESULT=ROOT/'results'
NAMES=['YouTube','MathOverflow','WikiTalk-tail1M','AskUbuntu','Email-EuAll']

def load(name):
    with np.load(PROJECT/'data/cache_csr'/f'{name}.npz') as z:
        n=int(z['n'][0])
        f=csr_matrix((z['data'],z['indices'],z['indptr']),shape=(n,n),dtype=np.float32)
        return f,f.T.tocsr(),z['orig_ids']

def run(name,b):
    f,r,ids=load(name)
    ref=b['multi_seed_8t']
    t=time.perf_counter()
    pool=shortlist(f,r)
    prep=time.perf_counter()-t
    rows=[]
    for i,seed in enumerate(ref['selection_seeds']):
        s,old,d=select(r,pool,seed=seed)
        assert set(old)==set(ref['Structural-RR-8T']['seeds_dense'][i]),(name,seed,old)
        assert len(set(s))==20 and d['covered']+d['gain']<=d['rr']
        d.update(seed=seed,initial=old,selected=s,original_ids=ids[s].tolist())
        print(name,seed,d['swaps'],d['gain'],round(d['seconds'],4),flush=True)
        rows.append(d)
    # Independent IC worlds exactly matching the paper's repeated-selection evaluation.
    # Evaluate both arms again, checking the reference reach to two decimal places.
    sets=[d[key] for d in rows for key in ('initial','selected')]
    mat=rr.paired_spread_csr_eval(f,sets,trials=1000,seed=31000,num_threads=8)
    for i,d in enumerate(rows):
        d.update(base=float(mat[2*i].mean()),spread=float(mat[2*i+1].mean()))
        assert abs(d['base']-ref['Structural-RR-8T']['spreads'][i])<.0051
    np.save(RESULT/f'{name}.npy',mat)
    summary=dict(name=name,prep_sec=prep,rows=rows,reference=RUN,k=20,threads=8,
                 trials=1000,eval_seed=31000,min_gain=2,max_swaps=2,candidates=pool)
    (RESULT/f'{name}.json').write_text(json.dumps(summary,indent=2))
    print(name,'mean',mat[1::2].mean(),'baseline',mat[::2].mean(),flush=True)

if __name__=='__main__':
    RESULT.mkdir(exist_ok=True)
    b=json.loads(REF.read_text())
    rr._ensure_lib()
    for name in sys.argv[1:] or NAMES:
        run(name,b['networks'][name])
