"""Export all matched selections, historic comparisons, and a paired interval."""
import csv
from scipy.stats import t
from benchmark import *

def export():
    ref=json.loads(REF.read_text())['networks']
    with (RESULT/'comparison.csv').open('w',newline='') as out,(RESULT/'runs.csv').open('w',newline='') as details:
        w=csv.writer(out)
        v=csv.writer(details)
        w.writerow(['network','method','runs','mean_spread','median_selection_s','timing_source','adaptive_minus_method','paired_95_low','paired_95_high','median_refinement_ms','once_shortlist_s'])
        v.writerow(['network','seed','baseline','adaptive','difference','rr_count','extra_samples_covered','swaps','timed_pass_s','refinement_ms'])
        for n in NAMES:
            b=json.loads((RESULT/f'{n}.json').read_text())
            times=json.loads((RESULT/f'{n}-timing.json').read_text())
            sr=ref[n]['multi_seed_8t']
            a=np.array([x['spread'] for x in b['rows']])
            med=np.median([x['total'] for x in times])
            cost=np.median([x['refine'] for x in times])*1000
            print(n,'reach',round(a.mean(),3),'seconds',round(med,4),'refine ms',round(cost,3),'prep',round(b['prep_sec'],4))
            w.writerow([n,'Adaptive Structural-RR',len(a),round(a.mean(),4),round(med,6),'new, prepared shortlist',0,'','',round(cost,4),round(b['prep_sec'],6)])
            for row,m in zip(b['rows'],times):
                assert row['seed']==m['seed']
                v.writerow([n,row['seed'],row['base'],row['spread'],round(row['spread']-row['base'],3),row['rr'],row['gain'],row['swaps'],round(m['total'],6),round(1000*m['refine'],5)])
            for name,d in sr.items():
                if not isinstance(d,dict):continue
                diff=a-np.array(d['spreads'])
                if name=='Structural-RR-8T':
                    diff=a-np.array([x['base'] for x in b['rows']])
                margin=t.ppf(.975,len(a)-1)*diff.std(ddof=1)/np.sqrt(len(a))
                w.writerow([n,name,len(a),d['spread_mean'],d['time_median_sec'],'paper run',round(diff.mean(),3),round(diff.mean()-margin,3),round(diff.mean()+margin,3),'',''])
if __name__=='__main__':
    export()
