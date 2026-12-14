from tube import *
import csv
names=['IMMcpp','Degree','Random','PageRank','LiteRank','FullRank','Hybrid50','Hybrid100','FullHybrid100','CELF']
results=[json.loads(Path('YouTube-'+x+'.json').read_text()) for x in names]
sets=[r['idx'] for r in results]
ref=names.index('CELF')
vals=celf(sets,False)
np.savetxt('YouTube-paired.csv',vals,fmt='%d',delimiter=',',header=','.join(names),comments='')
with open('YouTube.csv','w') as out:
 writer=csv.writer(out)
 writer.writerow('network events nodes directed_edges k method seconds mean_reach coverage_pct difference_vs_CELF lower95 upper95 speedup_vs_CELF seed_ids'.split())
 for a,r in enumerate(results):
  diff=vals[:,a]-vals[:,ref];ci=1.96*diff.std(ddof=1)/np.sqrt(len(diff))
  writer.writerow(['YouTube',m//2,n,m,20,r['method'],round(r['seconds'],5),vals[:,a].mean(),round(100*vals[:,a].mean()/n,4),diff.mean(),round(diff.mean()-ci,3),round(diff.mean()+ci,3),round(results[ref]['seconds']/r['seconds'],3),' '.join(map(str,ids[r['idx']]))])
  print('YouTube',r['method'],vals[:,a].mean(),flush=True)
