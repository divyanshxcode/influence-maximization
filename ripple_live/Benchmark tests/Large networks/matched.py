from tube import *
import csv
w=A@np.ones(n)
t=clock()
w=A@np.ones(n)
short=np.argsort(-(w+A@w),kind='stable')[:100]
s=celf(short)
sec=clock()-t
save('TwoHop100',s,sec)
ref=json.loads(Path('YouTube-Hybrid100.json').read_text())
vals=celf([s,ref['idx']],False)
np.savetxt('matched-paired.csv',vals,fmt='%d',delimiter=',',header='TwoHop100,Hybrid100',comments='')
a=np.genfromtxt('YouTube-paired.csv',delimiter=',',skip_header=1)
assert np.array_equal(a[:,7],vals[:,1])
diff=vals[:,1]-vals[:,0]
ci=1.96*diff.std(ddof=1)/np.sqrt(len(diff))
with open('matched.csv','w') as f:
 wr=csv.writer(f)
 wr.writerow(['network','k','candidates','two_hop_seconds','two_hop_reach','hybrid_seconds','hybrid_reach','hybrid_minus_two_hop','lower95','upper95','two_hop_seed_ids'])
 wr.writerow(['YouTube',20,100,sec,vals[:,0].mean(),ref['seconds'],vals[:,1].mean(),diff.mean(),diff.mean()-ci,diff.mean()+ci,' '.join(map(str,ids[s]))])
print('matched',vals.mean(0),diff.mean(),ci,flush=True)
