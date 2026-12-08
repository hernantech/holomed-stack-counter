#!/usr/bin/env python
"""parity_compare.py - CSV-only scoring of live_count.py eval outputs (rows.csv) against the Mayo real_v2 tables.

  python parity_compare.py parity DEV_ROWS.csv            device pool vs Mayo pool (6 tables, real_v2.expect(top3_exact))
  python parity_compare.py fp16 FP32_ROWS.csv FP16_ROWS.csv
  python parity_compare.py masks EXACT_ROWS.csv MASK_ROWS.csv [MASKS.csv]
  python parity_compare.py live LIVE.jsonl LABELS.jsonl     live_feed.py replay of the 204 frames (dir: source) vs truth
Readout per frame = pool2 (mean of the 6 expectations of the 2-decimal top-3, as the table strings); rounded with np.round
(real_v2.metrics). Temporal = temporal_occ.py rule: median over the unoccluded frames within +-W subset frames of the same
stack (centred, offline), and the causal live variant: median of the last N unoccluded updates (current frame included).
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from real_v2 import expect  # noqa: E402

WORK = os.path.expanduser(os.environ.get('HOLOMED_WORK', '~/holomed'))
ROOT = os.environ.get('CF_ROOT', os.path.join(WORK, 'colsr_fusion'))
RUNS = [f'QSet_nonc2k_s{i}' for i in range(3)] + [f'_QSet2_last_s{i}' for i in range(3)]
DEVH = [f'quinn_s{i}' for i in range(3)] + [f'quentin_last_s{i}' for i in range(3)]
STACKS = (5, 8, 13)


def occ(v):
    return v in (True, 'True')


def mayo():
    T = [{r['frame']: r for r in csv.DictReader(open(f'{ROOT}/real_eval/real_v2/score/{x}/table.csv'))} for x in RUNS]
    fr = sorted(set.intersection(*[set(t) for t in T]))
    return {f: dict(pool=float(np.mean([expect(t[f]['top3_exact']) for t in T])),
                    heads=[expect(t[f]['top3_exact']) for t in T], stack=int(T[0][f]['stack']), occluded=occ(T[0][f]['occluded']))
            for f in fr}


def dev(p):
    out = {}
    for r in csv.DictReader(open(p)):
        out[r['frame']] = dict(pool=float(r['pool2']), pool_raw=float(r['pool']), stack=int(r['stack']), occluded=occ(r['occluded']),
                               heads=[expect(r[f'top3_{h}']) for h in DEVH])
    return out


def score(P, key='pool'):
    """{per_stack: {s: {all, unocc}: {n, mae, bias}}, macro: {all, unocc}, temporal: {...}} with rounded readouts."""
    res = dict(per_stack={}, macro={})
    for sel in ('all', 'unocc'):
        ms = []
        for s in STACKS:
            e = np.array([np.round(v[key]) - s for v in P.values() if v['stack'] == s and (sel == 'all' or not v['occluded'])])
            m = dict(n=len(e), mae=round(float(np.abs(e).mean()), 3), bias=round(float(e.mean()), 3),
                     raw_bias=round(float(np.mean([v[key] - s for v in P.values() if v['stack'] == s and (sel == 'all' or not v['occluded'])])), 3))
            res['per_stack'].setdefault(str(s), {})[sel] = m; ms.append(m)
        res['macro'][sel] = {k: round(float(np.mean([m[k] for m in ms])), 3) for k in ('mae', 'bias')}
    res['temporal'] = {}
    for kind, W in (('centred', 15), ('causal', 5), ('causal', 9), ('causal', 15)):
        errs = {}
        for s in STACKS:
            fs = sorted(f for f, v in P.items() if v['stack'] == s)
            for i, f in enumerate(fs):
                lo, hi = (i - W, i + W + 1) if kind == 'centred' else (0, i + 1)
                win = [P[g][key] for g in fs[max(0, lo):hi] if not P[g]['occluded']]
                if kind == 'causal':
                    win = win[-W:]
                win = win or [P[f][key]]
                errs.setdefault(s, []).append(np.round(np.median(win)) - s)
        res['temporal'][f'{kind}_{W}'] = dict(errors_all=int(sum((np.array(e) != 0).sum() for e in errs.values())),
                                              macro_mae=round(float(np.mean([np.abs(e).mean() for e in errs.values()])), 3),
                                              bias={str(s): round(float(np.mean(errs[s])), 3) for s in STACKS})
    return res


def cmd_parity(devp):
    M, D = mayo(), dev(devp)
    fr = sorted(set(M) & set(D))
    d = np.array([abs(D[f]['pool'] - M[f]['pool']) for f in fr])
    dr = np.array([abs(D[f]['pool_raw'] - M[f]['pool']) for f in fr])
    hd = np.array([[abs(a - b) for a, b in zip(D[f]['heads'], M[f]['heads'])] for f in fr])
    same = np.array([np.round(D[f]['pool']) == np.round(M[f]['pool']) for f in fr])
    sm, sd = score({f: M[f] for f in fr}), score({f: D[f] for f in fr})
    out = dict(n=len(fr), pool_absdiff=dict(max=round(float(d.max()), 4), median=round(float(np.median(d)), 5),
                                             frac_le_0p05=round(float((d <= 0.05).mean()), 4)),
               pool_absdiff_unrounded_top3=dict(max=round(float(dr.max()), 4)),
               head_absdiff_max=[round(float(x), 4) for x in hd.max(0)],
               rounded_identical=round(float(same.mean()), 4), n_rounded_diff=int((~same).sum()),
               frames_rounded_diff=[f for f, s in zip(fr, same) if not s],
               mayo=dict(macro=sm['macro'], temporal=sm['temporal']), device=dict(macro=sd['macro'], temporal=sd['temporal'],
                                                                                   per_stack=sd['per_stack']))
    out['pass'] = dict(absdiff=out['pool_absdiff']['frac_le_0p05'] >= 0.99, rounded=out['rounded_identical'] >= 0.98,
                       mae=abs(sd['macro']['unocc']['mae'] - sm['macro']['unocc']['mae']) <= 0.05)
    print(json.dumps(out, indent=1))


def cmd_fp16(p32, p16):
    A, B = dev(p32), dev(p16)
    fr = sorted(set(A) & set(B))
    d = np.array([abs(A[f]['pool'] - B[f]['pool']) for f in fr])
    same = np.array([np.round(A[f]['pool']) == np.round(B[f]['pool']) for f in fr])
    sa, sb = score({f: A[f] for f in fr}), score({f: B[f] for f in fr})
    out = dict(n=len(fr), rounded_identical=round(float(same.mean()), 4), n_rounded_diff=int((~same).sum()),
               frames_rounded_diff=[(f, A[f]['stack'], round(A[f]['pool'], 3), round(B[f]['pool'], 3)) for f, s in zip(fr, same) if not s],
               pool_absdiff=dict(max=round(float(d.max()), 4), median=round(float(np.median(d)), 4), p95=round(float(np.percentile(d, 95)), 4)),
               fp32=dict(macro=sa['macro'], per_stack=sa['per_stack']), fp16=dict(macro=sb['macro'], per_stack=sb['per_stack'],
                                                                                  temporal=sb['temporal']))
    out['adopt_fp16'] = bool(out['rounded_identical'] >= 0.99 and sb['macro']['unocc']['mae'] <= sa['macro']['unocc']['mae'])
    print(json.dumps(out, indent=1))


def cmd_masks(pex, pm, pcsv=None):
    A, B = dev(pex), dev(pm)
    fr = sorted(set(A) & set(B))
    sa, sb = score({f: A[f] for f in fr}), score({f: B[f] for f in fr})
    out = dict(n=len(fr), exact=dict(macro=sa['macro'], per_stack=sa['per_stack'], temporal=sa['temporal']),
               mask=dict(macro=sb['macro'], per_stack=sb['per_stack'], temporal=sb['temporal']),
               pool_shift_vs_exact=dict(mean=round(float(np.mean([B[f]['pool'] - A[f]['pool'] for f in fr])), 3),
                                        per_stack={str(s): round(float(np.mean([B[f]['pool'] - A[f]['pool'] for f in fr if A[f]['stack'] == s])), 3)
                                                   for s in STACKS}))
    if pcsv:
        R = {r['frame']: r for r in csv.DictReader(open(pcsv))}
        out['iou_cols'] = {c: {str(s): round(float(np.mean([float(R[f][c]) for f in fr if A[f]['stack'] == s and not A[f]['occluded']])), 3)
                               for s in STACKS} for c in R[fr[0]] if c.startswith('iou_')}
        out['fallback_cols'] = {c: sum(int(R[f][c]) for f in fr) for c in R[fr[0]] if c.startswith('fallback_')}
    print(json.dumps(out, indent=1))


def cmd_live(pl, plab):
    """Per frame the counted stack = the non-skipped stack record with the most ring dets (one hemostat stack per frame here)."""
    L = {r['frame']: r for r in map(json.loads, open(plab))}
    rows, miss, gate, t, hz = [], [], [], [], []
    for d in map(json.loads, open(pl)):
        f = d['frame'].split('_')[-1].split('.')[0]
        if f not in L:
            continue
        st = [s for s in d['stacks'] if not s.get('skipped') and s.get('pool') == s.get('pool')]
        t.append(d['t_ms']['total']); hz.append(d['rate_hz'])
        if not st:
            miss.append(f); continue
        s = max(st, key=lambda s: (s.get('rings') or 0, s['area']))
        lab = L[f]
        rows.append(dict(frame=f, stack=lab['stack'], occluded=lab['occluded'], pool=s['pool'], shown=s['shown'],
                         occ_raw=s.get('occ_raw', s['occluded']), rebase=bool(s.get('rebaseline')), track=s['track'], n_stacks=len(st)))
    res = dict(n=len(rows), missing=miss, raw=score({r['frame']: dict(pool=r['pool'], stack=r['stack'], occluded=r['occluded']) for r in rows}),
               t_total_ms_median=round(float(np.median(t[3:] or t)), 1), rate_hz_median=round(float(np.median(hz[3:] or hz)), 3))
    res['raw'].pop('temporal')
    sh = {}
    for s in STACKS:
        rs = [r for r in rows if r['stack'] == s]
        e = np.array([(r['shown'] - s) if r['shown'] is not None else np.nan for r in rs], float)
        settled = e[9:]  # after the first 9 updates of the window (filter lag across the 5 -> 8 -> 13 changes)
        sh[str(s)] = dict(n=len(e), errors=int(np.nansum(e != 0)), none=int(np.isnan(e).sum()), bias=round(float(np.nanmean(e)), 3),
                          errors_after9=int(np.nansum(settled != 0)), n_after9=len(settled))
    res['shown'] = sh
    res['shown_errors_all'] = sum(v['errors'] for v in sh.values())
    res['shown_errors_after9'] = sum(v['errors_after9'] for v in sh.values())
    lab_occ = np.array([bool(r['occluded']) for r in rows]); g = np.array([bool(r['occ_raw']) for r in rows])
    res['gate_vs_labels'] = dict(tp=int((g & lab_occ).sum()), fp=int((g & ~lab_occ).sum()), fn=int((~g & lab_occ).sum()),
                                 tn=int((~g & ~lab_occ).sum()), rebaselines=int(sum(r['rebase'] for r in rows)),
                                 tracks=sorted({r['track'] for r in rows}), multi_stack_frames=int(sum(r['n_stacks'] > 1 for r in rows)))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    c = sys.argv[1]
    {'parity': lambda: cmd_parity(sys.argv[2]), 'fp16': lambda: cmd_fp16(sys.argv[2], sys.argv[3]),
     'masks': lambda: cmd_masks(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None),
     'live': lambda: cmd_live(sys.argv[2], sys.argv[3])}[c]()
