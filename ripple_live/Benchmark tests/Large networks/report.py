from pathlib import Path
import csv,json,sys,hashlib
import numpy as np
names=['MathOverflow','AskUbuntu','WikiTalk-tail1M','Email-EuAll','YouTube']
series={}
comparison=Path('matched.csv').read_text()+Path('matched-other.csv').read_text()
Path('equal-shortlists.csv').write_text(comparison)
matches={r['network']:r for r in csv.DictReader(comparison.splitlines())}
assert len(matches)==5

for i,name in enumerate(names):
 p=Path(name+'.csv')
 assert p.exists(),name
 rows=list(csv.DictReader(p.open()))
 a=np.genfromtxt(name+'-paired.csv',delimiter=',',skip_header=1)
 assert p.with_name(name+'-paired.csv').open().readline().strip().split(',')==[r['method'] for r in rows]
 assert a.shape==(1000,10)
 assert len(rows)==10
 ids=np.load('tube.npz' if name=='YouTube' else str(i)+'.npz')['ids']
 for j,r in enumerate(rows):
  assert len(set(r['seed_ids'].split()))==20
  assert float(r['mean_reach'])==a[:,j].mean() and a[:,j].min()>=20 and a[:,j].max()<=len(ids)
  assert list(map(int,r['seed_ids'].split()))==ids[json.loads(Path(name+'-'+r['method']+'.json').read_text())['idx']].tolist()
  diff=a[:,j]-a[:,[x['method'] for x in rows].index('CELF')]
  assert abs(diff.mean()-float(r['difference_vs_CELF']))<.0001
  assert abs(float(r['lower95'])-(diff.mean()-1.96*diff.std(ddof=1)/np.sqrt(len(diff))))<.00051
  assert abs(float(r['upper95'])-(diff.mean()+1.96*diff.std(ddof=1)/np.sqrt(len(diff))))<.00051
  print(name,r['method'],r['seconds'],r['mean_reach'],r['speedup_vs_CELF'])
 extra=matches[name]
 pair=np.genfromtxt(('' if name=='YouTube' else name+'-')+'matched-paired.csv',delimiter=',',skip_header=1)
 assert pair.shape==(1000,2)
 assert np.array_equal(pair[:,1],a[:,[x['method'] for x in rows].index('Hybrid100')])
 assert pair[:,0].mean()==float(extra['two_hop_reach'])
 ref=[x['method'] for x in rows].index('CELF')
 diff=pair[:,0]-a[:,ref]
 ci=1.96*diff.std(ddof=1)/np.sqrt(len(diff))
 assert len(set(extra['two_hop_seed_ids'].split()))==20
 row=rows[ref].copy()
 row.update(method='TwoHop100',seconds=round(float(extra['two_hop_seconds']),5),mean_reach=pair[:,0].mean(),coverage_pct=round(100*pair[:,0].mean()/len(ids),4),difference_vs_CELF=diff.mean(),lower95=round(diff.mean()-ci,3),upper95=round(diff.mean()+ci,3),speedup_vs_CELF=round(float(rows[ref]['seconds'])/float(extra['two_hop_seconds']),3),seed_ids=extra['two_hop_seed_ids'])
 rows.append(row)
 series[name]=rows
with open('comparison.csv','w') as f:
 writer=csv.DictWriter(f,fieldnames=list(rows[0]))
 writer.writeheader()
 for rows in series.values():writer.writerows(rows)
html=Path('report.template').read_text().replace('__DATA__',json.dumps(series))
Path('Large-Networks.html').write_text(html)
