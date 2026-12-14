from engine import *
from src.models import build_glie_gt_lite,glie_gt_hybrid_select
import csv,random
lite=build_glie_gt_lite()
lite.load_state_dict(torch.load(ROOT/'checkpoints/glie_gt_lite_distilled.pt',map_location='cpu',weights_only=True))
lite.eval()
k=5
out=open('outputs/selection-test.csv','w',newline='')
writer=csv.writer(out)
writer.writerow('network nodes method median_ms reach delta_vs_CELF lower95 upper95 seeds'.split())
for i in [7,0,1,2,3,4,5,6,8,9,10,11]:
 g,ids,_=graph(i,400,0,0)
 fns={'CELF':lambda:celf_seeds(g,k,mc_sims=100,candidate_limit=300),'Default':lambda:neural_adaptive_select(model,g,k,top_m_verify=8),'Block4':lambda:neural_adaptive_select(model,g,k,block_size=4,top_m_verify=8),'Lite4':lambda:neural_adaptive_select(lite,g,k,block_size=4,top_m_verify=4),'Hybrid':lambda:glie_gt_hybrid_select(lite,g,k,filter_k=50,mc_sims=100),'Degree':lambda:degree_seeds(g,k)}
 times={m:[] for m in fns};groups={}
 for j in range(3):
  order=list(fns);random.Random(100*i+j).shuffle(order)
  for m in order:
   t=clock();seeds=fns[m]()[0];times[m].append(1000*(clock()-t));groups[m]=seeds
 sim=FastICGraph(g);n=len(g);sets=[groups[m] for m in fns]
 vals=np.array([[len(breadth_first_order(w,n+a,return_predecessors=False))-1 for a in range(len(sets))] for w in live_worlds(sim,1000,23319,sets)])
 for a,m in enumerate(fns):
  diff=vals[:,a]-vals[:,0];ci=1.96*diff.std(ddof=1)/np.sqrt(len(diff))
  writer.writerow([labels[i],n,m,round(np.median(times[m]),3),vals[:,a].mean(),diff.mean(),round(diff.mean()-ci,3),round(diff.mean()+ci,3),' '.join(map(str,ids[groups[m]]))])
 out.flush();print(labels[i],flush=True)
