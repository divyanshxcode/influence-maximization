"""Check determinism and isolate the time spent in refinement on a second run."""
from benchmark import *

def measure(name):
    data=json.loads((RESULT/f'{name}.json').read_text())
    f,r,_=load(name)
    records=[]
    for row in data['rows']:
        s,old,d=select(r,data['candidates'],seed=row['seed'])
        assert s==row['selected'] and old==row['initial']
        records.append(dict(seed=row['seed'],total=d['seconds'],refine=d['refine_sec']))
    (RESULT/f'{name}-timing.json').write_text(json.dumps(records,indent=2))
    print(name, np.median([x['total'] for x in records]),np.median([x['refine'] for x in records]),flush=True)

if __name__=='__main__':
    for name in sys.argv[1:] or NAMES:
        measure(name)
