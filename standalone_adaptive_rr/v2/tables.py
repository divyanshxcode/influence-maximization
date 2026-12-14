from pathlib import Path
import csv,json
root=Path(__file__).resolve().parent
r=root/'results'
rows=list(csv.DictReader((r/'comparison.csv').open()))
diags=json.loads((r/'diagnostics.json').read_text())
assert len(rows)==55
names={'V2':'Adaptive Structural-RR v2','V1':'Adaptive Structural-RR v1','GT':'GLIE-GT-RR','GT+Swap':'GLIE-GT-RR + Swap','Random':'Untrained GT','Random+Swap':'Untrained GT + Swap','4Hop':'Structural four-hop','4Hop+Swap':'Structural four-hop + Swap','Structural':'Structural-RR','Structural+Swap':'Structural-RR + Swap'}
out=['# Adaptive Structural-RR v2 | Matched benchmark','','All 11 methods selected 20 starting users using eight sampling threads. Selection time includes preparing scores and candidates. The 1,000 shared independent-cascade simulations used to measure reach are excluded. Positive differences favor V2. Intervals are exploratory paired 95% t intervals across selection seeds. See README.md for details.']
for n,info in diags.items():
    group=[x for x in rows if x['network']==n]
    out+=['',f"## {n} ({group[0]['runs']} rounds)",'','| Method | Mean reach | Median seconds | V2 minus method | 95% interval |','|---|---:|---:|---:|---:|']
    for x in sorted(group,key=lambda x:-float(x['mean_reach'])):
        a=x['method']
        delta=f"{float(x['V2_minus_method']):+.2f}" if a!='V2' else '—'
        interval=f"{float(x['ci95_lower']):+.2f} to {float(x['ci95_upper']):+.2f}" if a!='V2' else '—'
        out.append(f"| {names.get(a,a)} | {float(x['mean_reach']):,.2f} | {float(x['median_seconds']):.4f} | {delta} | {interval} |")
    out+=['',f"Median RR count was {info['median_rr']:,.0f}. The check accepted {info['accepted']} of {info['proposed']} proposed changes. Mean reach was {info['initial']:,.2f} before refinement, {info['unverified']:,.2f} if every proposal had been kept and {info['verified']:,.2f} after verification."]
(root/'TABLES.md').write_text('\n'.join(out)+'\n')
