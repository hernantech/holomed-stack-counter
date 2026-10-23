# One-shot CSV analysis: pooled QSet x3 + QSet2-last x3 per-frame readouts on real_v2, occluded vs unoccluded, raw vs temporal median.
import csv, json, numpy as np
R='real_eval/real_v2'
lab={d['frame']:d for d in map(json.loads, open(f'{R}/labels.jsonl')) if d.get('truth') is not None}
runs=[f'QSet_nonc2k_s{i}' for i in range(3)]+[f'_QSet2_last_s{i}' for i in range(3)]
T=[{r['frame']:r for r in csv.DictReader(open(f'{R}/score/{x}/table.csv'))} for x in runs]
frames=sorted(set.intersection(*[set(t) for t in T]) & set(lab), key=int)
import sys; sys.path.insert(0,'scripts')
from real_v2 import expect
def mean(col,f):
    if col=='cls_exact': return np.mean([expect(t[f]['top3_exact']) for t in T])
    v=[float(t[f][col]) for t in T if t[f].get(col,'') not in ('',None)]
    return np.mean(v) if v else np.nan
print('frames',len(frames),'occluded',sum(lab[f]['occluded'] for f in frames))
for col in ['cls_exact','dsum_exact','set_exact','cls_poly','dsum_poly','set_poly']:
    p={f:mean(col,f) for f in frames}
    out=[]
    for W in [0,15,45]:
        res={}
        for s in (5,8,13):
            fs=[f for f in frames if lab[f]['stack']==s]
            idx={f:i for i,f in enumerate(fs)}
            for occ in (False,True):
                e=[]
                for f in fs:
                    if lab[f]['occluded']!=occ: continue
                    i=idx[f]; win=[p[g] for g in fs[max(0,i-W):i+W+1] if not np.isnan(p[g]) and (W==0 or not lab[g]['occluded'])] or [p[f]]
                    e.append(round(np.median(win))-lab[f]['truth'])
                res[(s,occ)]=(np.mean(e) if e else np.nan, np.mean(np.abs(e)) if e else np.nan, len(e))
        mu=np.nanmean([res[(s,False)][1] for s in (5,8,13)]); mo=np.nanmean([res[(s,True)][1] for s in (5,8,13)])
        out.append(f"W{W}: unocc {mu:.2f} occ {mo:.2f} [occ bias "+' / '.join(f"{res[(s,True)][0]:+.2f}(n{res[(s,True)][2]})" for s in (5,8,13))+"]")
    print(f'{col:10s} | '+' | '.join(out))
