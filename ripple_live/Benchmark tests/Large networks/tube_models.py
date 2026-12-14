from tube import *
for typ in sys.argv[1:]:
 a=np.load(typ+'ranking.npz');ranked=a['order'];sec=float(a['sec'])
 save(typ+'Rank',ranked[:20],sec)
 for b in ([100,50] if typ=='Lite' else [100]):
  label=('Hybrid' if typ=='Lite' else 'FullHybrid')+str(b)
  if Path('YouTube-'+label+'.json').exists():continue
  t=clock();selected=celf(ranked[:b]);save(label,selected,sec+clock()-t)
