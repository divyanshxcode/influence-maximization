"""One timed selector at a time, eight threads, deterministic rotating order."""
import time,json,sys,hashlib
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix
from src import models as m, rr_native as native
ROOT=Path(__file__).resolve().parent
P=ROOT.parent.parent/'BTP_Phase1_Package'
sys.path.append(str(ROOT.parent))
import adaptive as v1
ARMS=['IMM','Structural','GT+Swap','Random','Structural+Swap','4Hop','GT','Random+Swap','V1','4Hop+Swap','V2']
def load(name):
    with np.load(P/'data/cache_csr'/f'{name}.npz') as z:
        n=int(z['n'][0])
        f=csr_matrix((z['data'],z['indices'],z['indptr']),shape=(n,n),dtype=np.float32)
        return f,f.T.tocsr(),z['orig_ids']
def write(p,obj):
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=1))
    tmp.replace(p)
def run(name,seeds):
    torch.set_num_threads(1)
    f,r,ids=load(name)
    root=ROOT/'results'/name
    root.mkdir(exist_ok=True,parents=True)
    nn=m.build_glie_gt_lite().eval()
    ck=P/'checkpoints/glie_gt_lite_rr.pt'
    nn.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True))
    torch.manual_seed(777)
    rand=m.build_glie_gt_lite().eval()
    native._ensure_lib()
    v1.rr._ensure_lib()
    def select(a,seed,warm=False):
        if a=='IMM':return native.imm_csr_seeds(r,20,eps=.25,seed=seed,max_rr=60000,num_threads=8)
        if a=='V1':
            s,old,info=v1.select(r,v1.shortlist(f,r),seed=seed)
            info['initial']=old
            return s,0,info
        if a=='V2':
            from policy import choose
            return choose(f,r,seed=seed)
        kind=a.split('+')[0]
        model={'GT':nn,'Random':rand}.get(kind)
        kw=dict(fwd_csr=f,rev_csr=r,k=20,num_threads=8,seed=seed,use_cache=False,
                overlap_swap=a.endswith('+Swap'),swap_rounds=2,swap_trials=60)
        if warm:kw['fixed_rr']=32
        if kind=='4Hop':return m.structural_four_hop_rr_select(**kw)
        return m.glie_gt_rr_select(model,use_neural=model is not None,
           two_hop_k=150,deg_k=75 if model is None else 25,pr_k=75 if model is None else 25,**kw)
    print(name,'loaded',time.ctime(),flush=True)
    select('GT',777,True)
    for j,sd in enumerate(seeds):
        offset=(j*3)%len(ARMS)
        order=ARMS[offset:]+ARMS[:offset]
        path=root/f'run-{sd}.json'
        record=json.loads(path.read_text()) if path.exists() else {}
        for a in order:
            if a in record:continue
            if a=='V2':
                import policy
                policy.prepare()
            t=time.perf_counter()
            s,_,info=select(a,sd)
            elapsed=time.perf_counter()-t
            assert len(s)==len(set(s))==20 and all(0<=u<len(ids) for u in s)
            record[a]=dict(seed=sd,seconds=elapsed,selection=s,original=ids[s].tolist(),info=info)
            write(path,record)
            print(name,sd,a,round(elapsed,4),time.ctime(),flush=True)
        assert set(record['V1']['info']['initial'])==set(record['Structural']['selection'])
if __name__=='__main__':
    for name in sys.argv[1:] or ['YouTube']:
        run(name,range(101,121) if name=='YouTube' else range(101,111))
