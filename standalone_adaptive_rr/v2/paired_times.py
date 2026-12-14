from pathlib import Path
import csv,json
from statistics import median
from report import GRAPHS,ARMS,OUT

with (OUT/'paired_times.csv').open('w',newline='') as f:
    w=csv.writer(f)
    w.writerow(['network','baseline','n','median_baseline_divided_by_V2','V2_faster_count','median_baseline_minus_V2_seconds','first_half_median_ratio','second_half_median_ratio'])
    for name in GRAPHS:
        rows=[json.loads(p.read_text()) for p in sorted((OUT/name).glob('run-*.json'))]
        for a in ARMS[:-1]:
            ratio=[d[a]['seconds']/d['V2']['seconds'] for d in rows]
            gap=[d[a]['seconds']-d['V2']['seconds'] for d in rows]
            n=len(ratio)
            w.writerow([name,a,n,round(median(ratio),4),sum(x>1 for x in ratio),round(median(gap),5),round(median(ratio[:n//2]),4),round(median(ratio[n//2:]),4)])
