#!/usr/bin/env python
"""real_v2: the standard real eval on the AccurateCountRaw clip, scored per physical stack (5 / 8 / 13).

Labels (scripts/real_v2_labels.py -> real_eval/real_v2/labels.jsonl): timeline truth for every frame of the three static
windows (5 = 0492-0527, 8 = 0565-0587, 13 = 0620-1199) + a per-frame occlusion flag (hand / sleeve / tool over the stack).
Frames: subset 'v2' (default) = every 4th frame of the 13-window + all of the 5- and 8-windows (204 frames, a few minutes per
run on a P100 once the shared caches exist); '--full' = all 639 frames.
Scoring runs scripts/infer_real.py's main() unchanged with patched globals (frame list, truths, phase polygons 0496 / 0579 /
0868, output dir), so every head kind infer_real supports (FusionHead, LoRA, QSet, STRIP) works, then joins stack / occlusion
onto table.csv and writes summary.json:
  per stack s: MAE / bias / exact of each readout (rounded before the error, as infer_real) on all frames and on
  unoccluded frames; macro = mean over the 3 stacks (stacks are the unit: there are only 3).
Readouts: dsum_poly (trusted), cls_poly, set_poly (QSet), strip_poly (STRIP), cls / dsum (CC-rule mask), colsr_poly
(CoLSR-only: dets > the tag's val thr in the dilated polygon).
Outputs real_eval/real_v2/score/<run>/{table.csv, results.json, summary.json, contact_sheet.jpg} (subset; the layout RUNS.md and
scripts/ensemble_v2.py read) or real_eval/real_v2_full/<run>/ (full); caches in real_eval/real_v2/_work/s1920 (score/_work
links there); ensembles real_eval/real_v2/score/_ens_<name>.json.

  taskset -c 0-18 env OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=1 \\
      ~/miniconda3/envs/surgcount/bin/python scripts/real_v2.py score --run P1b_nonc2k_released_s0 [--full]
  ... score --run <name> --geom s2430        (scale-matched, + exact SAM-mask variant -> real_eval/real_v2/score_s2430/<run>/)
  ... score --run <name> --exact             (s1920 + exact variant -> real_eval/real_v2/score_exact1920/<run>/)
  python scripts/real_v2.py summary RUN [RUN ...] [--full] [--geom s2430] [--exact]
  python scripts/real_v2.py ensemble RUN [RUN ...] [--full] [--name P1b6]   (also: scripts/ensemble_real.py --v2 RUN ...)
"""
import argparse, csv, json, os, sys

WORK = os.path.expanduser(os.environ.get('HOLOMED_WORK', '~/holomed'))
ROOT = os.environ.get('CF_ROOT', os.path.join(WORK, 'colsr_fusion'))
V2 = f'{ROOT}/real_eval/real_v2'
STACKS = (5, 8, 13)
KEYS = ['dsum_poly', 'cls_poly', 'set_poly', 'strip_poly', 'cls', 'dsum', 'colsr_poly', 'dsum_pm_poly',
        'dsum_fg', 'cls_fg', 'set_fg', 'strip_fg', 'dsum_pm_fg', 'colsr_fg',
        'dsum_exact', 'cls_exact', 'set_exact', 'strip_exact', 'dsum_pm_exact', 'colsr_exact']
# geometries: s1920 = the 4K frame INTER_AREA'd to 1920x1080 (training render size; real instruments ~0.79x training scale);
# s2430 = scale-matched: 4K -> 2430x1367 (x 0.6328, real ring boxes ~ training size) then the 1920x1080 window [287:1367, 0:1920]
# holding all three stacks, so CoLSR's own resize (short 800 / long <= 1333) sees the same pixel scale as on training renders
# (a whole 2430 frame would be resized back to 1333x750 and only the field stream would change).
S2430, Y2430 = 2430 / 3840, 287
EXACT = f'{V2}/exact'   # SAM 3.1 instrument-union masks of the three stacks (exact/masks.json), 'gt' mask variant in infer_real
sys.path.insert(0, f'{ROOT}/scripts')


def out_dir(full, geom='s1920', exact=False, tag=''):
    if tag:
        return f'{V2}/score_{tag}'
    if full:
        return f'{ROOT}/real_eval/real_v2_full'
    if geom == 's2430':
        return f'{V2}/score_s2430'      # always carries the exact variant
    return f'{V2}/score_exact1920' if exact else f'{V2}/score'


def labels():
    return {r['frame']: r for r in map(json.loads, open(f'{V2}/labels.jsonl'))}


def metrics(rows, key, pred=None):
    """{stack: {all, unocc}: {n, mae, bias, exact}} + macro {all, unocc}: {mae, bias, exact} for one readout."""
    import numpy as np
    out = {'per_stack': {}, 'macro': {}}
    for sel in ('all', 'unocc'):
        ms = []
        for s in STACKS:
            rs = [r for r in rows if int(r['stack']) == s and (sel == 'all' or r['occluded'] in (False, 'False'))]
            if not rs or (pred is None and key not in rs[0]) or (pred is None and rs[0][key] in ('', None)):
                continue
            p = [pred(r) if pred else float(r[key]) for r in rs]
            e = np.round(np.array(p, float)) - s
            m = dict(n=len(e), mae=round(float(np.abs(e).mean()), 3), bias=round(float(e.mean()), 3), exact=round(float((e == 0).mean()), 3))
            out['per_stack'].setdefault(str(s), {})[sel] = m
            ms.append(m)
        if len(ms) == len(STACKS):
            out['macro'][sel] = {k: round(float(np.mean([m[k] for m in ms])), 3) for k in ('mae', 'bias', 'exact')}
    return out


def summarise(rows, run, full, extra=None):
    S = dict(run=run, subset='full' if full else 'v2', n=len(rows),
             n_per_stack={str(s): sum(int(r['stack']) == s for r in rows) for s in STACKS},
             n_unocc_per_stack={str(s): sum(int(r['stack']) == s and r['occluded'] in (False, 'False') for r in rows) for s in STACKS},
             readouts={})
    for k in KEYS:
        if rows and k in rows[0]:
            S['readouts'][k] = metrics(rows, k)
    S.update(extra or {})
    return S


def prep_s2430(od, fr):
    """Scale-matched frames: 4K -> 2430x1367 INTER_AREA, window [287:1367, 0:1920] (1920x1080) -> od/_frames."""
    import cv2
    from multiprocessing import Pool
    os.makedirs(f'{od}/_frames', exist_ok=True)
    todo = [f for f in fr if not os.path.exists(f'{od}/_frames/AccurateCountRaw_{f}.png')]
    with Pool(12) as p:
        p.map(_prep_one, [(f, od) for f in todo])


def _prep_one(arg):
    import cv2
    f, od = arg
    cv2.setNumThreads(1)
    im = cv2.imread(f'{WORK}/cvat_share/AccurateCountRaw_frames/AccurateCountRaw_{f}.png')
    im = cv2.resize(im, (2430, 1367), interpolation=cv2.INTER_AREA)[Y2430:Y2430 + 1080, 0:1920]
    cv2.imwrite(f'{od}/_frames/AccurateCountRaw_{f}.png', im)


def exact_readouts(IR, a, od, fr, extras=()):
    """Readouts of the 'gt' (= exact SAM mask) variant, computed like infer_real.main()'s infer() for the other variants;
    + every extra mask variant (real_v2.py --masks) as columns <readout>_<tag>, and the polygon again as tag 'pol' (so the
    polygon gets a top3 for the cls expectation whatever the CC rule picked)."""
    import numpy as np
    out = _exact_gt(IR, a, od, fr)
    if extras:
        for f, d in _variant_readouts(IR, a, od, fr, ['poly'] + list(extras)).items():
            out.setdefault(f, {}).update(d)
    return out


def _variant_readouts(IR, a, od, fr, mvs):
    import numpy as np
    R = IR.load_run(a.run, a.device, a.run_dir)
    if R['kind'] not in ('head', 'qset', 'strip'):
        return {}
    thr = IR.COLSR_THR[R['base']]
    wd = f'{od}/_work/s{IR.SIZE[0]}'
    out = {}
    for f in fr:
        rec = json.load(open(f'{wd}/crops/{f}.json'))
        fz = np.load(f'{wd}/crops/{f}.npz'); cz = np.load(f"{IR.colsr_dir(wd, R['base'])}/{f}.npz")
        tz = np.load(f'{IR.tokens_dir(wd)}/{f}.npz') if R['kind'] in ('qset', 'strip') else None
        W, H = rec['W'], rec['H']
        d = {}
        for mv in mvs:
            if mv not in rec['variants']:
                continue
            tag = 'pol' if mv == 'poly' else mv
            j = list(cz['variants']).index(mv); roi = rec['variants'][mv]['roi']; field = fz[f'field_{mv}']
            if R['kind'] == 'qset':
                o = IR.run_qset(R, IR.qset_inputs(W, H, roi, tz, list(tz['variants']).index(mv), cz, j, field, R['args']), a.device)
            elif R['kind'] == 'strip':
                o = IR.run_strip(R, IR.strip_inputs(W, H, roi, tz, list(tz['variants']).index(mv), cz, j, field, R['args']), a.device)
            else:
                k = 'pca' if R['tag'].endswith('_pca') else 'raw'
                o = IR.run_head(R, IR.head_inputs(R['tag'], W, H, roi, cz[f'{k}_s4'][j], cz[f'{k}_s8'][j], cz[f'{k}_s16'][j], cz['dets'], field), a.device)
            co, _ = IR.colsr_only(cz['dets'], W, H, roi, field[5], thr)
            d.update({f'cls_{tag}': o['cls'], f'dsum_{tag}': round(o['dsum'], 2), f'top3_{tag}': ' '.join(f'{c}:{q:.2f}' for c, q in o['top3']),
                      f'colsr_{tag}': co, f'area_{tag}': rec['variants'][mv]['area'], f'side_{tag}': rec['variants'][mv]['side'],
                      **({f'set_{tag}': round(o['set'], 2)} if 'set' in o else {}), **({f'strip_{tag}': o['strip']} if 'strip' in o else {})})
        out[f] = d
    return out


def _exact_gt(IR, a, od, fr):
    import numpy as np
    R = IR.load_run(a.run, a.device, a.run_dir)
    if R['kind'] not in ('head', 'qset', 'strip'):
        print(f"exact variant: kind {R['kind']} not supported", flush=True)
        return {}
    thr = IR.COLSR_THR[R['base']]
    wd = f'{od}/_work/s{IR.SIZE[0]}'
    out = {}
    for f in fr:
        rec = json.load(open(f'{wd}/crops/{f}.json'))
        if 'gt' not in rec['variants']:
            continue
        fz = np.load(f'{wd}/crops/{f}.npz'); cz = np.load(f"{IR.colsr_dir(wd, R['base'])}/{f}.npz")
        j = list(cz['variants']).index('gt'); roi = rec['variants']['gt']['roi']; field = fz['field_gt']; W, H = rec['W'], rec['H']
        if R['kind'] in ('qset', 'strip'):
            tz = np.load(f'{IR.tokens_dir(wd)}/{f}.npz'); jt = list(tz['variants']).index('gt')
            if R['kind'] == 'qset':
                o = IR.run_qset(R, IR.qset_inputs(W, H, roi, tz, jt, cz, j, field, R['args']), a.device)
            else:
                o = IR.run_strip(R, IR.strip_inputs(W, H, roi, tz, jt, cz, j, field, R['args']), a.device)
        else:
            k = 'pca' if R['tag'].endswith('_pca') else 'raw'
            o = IR.run_head(R, IR.head_inputs(R['tag'], W, H, roi, cz[f'{k}_s4'][j], cz[f'{k}_s8'][j], cz[f'{k}_s16'][j], cz['dets'], field), a.device)
        co, _ = IR.colsr_only(cz['dets'], W, H, roi, field[5], thr)
        pm = IR.dsum_pm(o.get('dens'), field[5]) if R['kind'] in ('head', 'qset') else None  # STRIP 'dens' is a 1-D profile
        split = {}
        if R['kind'] == 'qset':  # where the set sum comes from: CoLSR-query slots (first Q) vs recovery slots (_dev/qset2/slot_diag.py)
            import torch
            for mv, tag in (('poly', 'poly'), ('gt', 'exact')):
                jv = list(cz['variants']).index(mv)
                bq = IR.qset_inputs(W, H, rec['variants'][mv]['roi'], tz, list(tz['variants']).index(mv), cz, jv, fz[f'field_{mv}'], R['args'])
                with torch.no_grad():
                    pq = R['head']({k: v[None].to(a.device) for k, v in bq.items()})['p'][0].cpu().numpy()
                Q = bq['q_mask'].shape[0]
                split.update({f'setq_{tag}': round(float(pq[:Q].sum()), 2), f'setr_{tag}': round(float(pq[Q:].sum()), 2)})
        out[f] = dict(cls_exact=o['cls'], dsum_exact=round(o['dsum'], 2), top3_exact=' '.join(f'{c}:{q:.2f}' for c, q in o['top3']),
                      colsr_exact=co, exact_area=rec['variants']['gt']['area'],
                      **({'set_exact': round(o['set'], 2)} if 'set' in o else {}),
                      **({'strip_exact': o['strip']} if 'strip' in o else {}),
                      **({'dsum_pm_exact': round(pm, 2)} if pm is not None else {}), **split)
    return out


def prep_masks(od, fr, L, extras, dep_dir, geom):
    """Mask files for the extra variants at the frame geometry (1920x1080): d<r> = exact dilated by r px (ellipse), hull = convex
    hull of exact; any other tag = per-frame model mask <dep_dir>/<tag>/<frame>.npz ('ids' > 0), falling back to the phase
    polygon when missing / under 50 px (counted in _masks/prep.json). Per-frame IoU of every variant vs exact -> prep.json."""
    import cv2, numpy as np
    assert geom == 's1920', 'extra masks only at s1920'
    md = f'{od}/_masks'; os.makedirs(md, exist_ok=True)
    polys = json.load(open(f'{ROOT}/real_eval/polygons.json'))['frames']
    ex = {k: np.load(f'{EXACT}/ids_s1920_{k}.npz')['ids'] > 0 for k in ('0496', '0579', '0868')}
    paths, info = {}, dict(fallback={}, iou={})
    for tag in extras:
        os.makedirs(f'{md}/{tag}', exist_ok=True)
    for f in fr:
        key = L[f]['poly_key']; E = ex[key]; paths[f] = {}
        for tag in extras:
            if tag.startswith('d') and tag[1:].isdigit():
                p = f'{md}/{tag}/{key}.npz'
                if not os.path.exists(p):
                    r = int(tag[1:]); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
                    np.savez_compressed(p, ids=cv2.dilate(E.astype(np.uint8), k))
            elif tag == 'hull':
                p = f'{md}/{tag}/{key}.npz'
                if not os.path.exists(p):
                    ys, xs = np.nonzero(E); m = np.zeros(E.shape, np.uint8)
                    cv2.fillConvexPoly(m, cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32)), 1)
                    np.savez_compressed(p, ids=m)
            else:
                src = f'{dep_dir}/{tag}/{f}.npz'; p = f'{md}/{tag}/{f}.npz'
                m = (np.load(src)['ids'] > 0) if os.path.exists(src) else None
                if m is None or m.sum() < 50:  # no detection: deployment would fall back to the stack box; use the phase polygon
                    info['fallback'].setdefault(tag, []).append(f)
                    m = np.zeros(E.shape, np.uint8)
                    cv2.fillPoly(m, [np.round((np.array(polys[key]['poly'], np.float64) * 0.5 - 0.5) * 4).astype(np.int32)], 1, shift=2)
                np.savez_compressed(p, ids=m.astype(np.uint8))
            M = np.load(p)['ids'] > 0
            info['iou'].setdefault(tag, {})[f] = round(float((M & E).sum() / max(1, (M | E).sum())), 4)
            paths[f][tag] = p
    json.dump(info, open(f'{md}/prep.json', 'w'))
    return paths, info


def cmd_score(a):
    import infer_real as IR
    L = labels()
    fr = sorted(f for f, r in L.items() if a.full or r['subset_v2'])
    extras = [t for t in a.masks.split(',') if t] if a.masks else []
    exact = a.exact or a.geom == 's2430' or bool(extras)
    od = out_dir(a.full, a.geom, exact, a.tag)
    os.makedirs(od, exist_ok=True)
    polys = json.load(open(f'{ROOT}/real_eval/polygons.json'))['frames']
    if a.geom == 's2430':  # polygons into the scale-matched window; frames prepared once
        tf = lambda poly: [[x * S2430, y * S2430 - Y2430] for x, y in poly]  # noqa: E731
        prep_s2430(od, fr)
        IR.REAL = f'{od}/_frames/AccurateCountRaw_{{}}.png'
        IR.SRC_SIZE = (1920, 1080)
    else:
        tf = lambda poly: poly  # noqa: E731
    json.dump(dict(_doc=f'per-frame phase polygons for scripts/real_v2.py ({a.geom} frame coordinates; from real_eval/polygons.json 0496 / 0579 / 0868)',
                   frames={f: dict(poly=tf(polys[L[f]['poly_key']]['poly']), phase_polygon=L[f]['poly_key']) for f in fr}),
              open(f'{od}/polygons.json', 'w'))
    mpaths, minfo = prep_masks(od, fr, L, extras, a.dep_dir, a.geom) if extras else ({}, {})
    if exact:  # add the exact SAM mask as infer_real's 'gt' variant (field stage reads ids from npz, members [1]) + extra variants
        rfs = IR.run_field_stage

        def run_field_stage(items, wd):
            for it in items:
                it['gt'] = dict(masks=f"{EXACT}/ids_{a.geom}_{L[it['name']]['poly_key']}.npz", members=[1])
                if extras:
                    it['extra'] = mpaths[it['name']]
                p = f"{wd}/crops/{it['name']}.json"
                if os.path.exists(p) and not {'gt', *extras} <= set(json.load(open(p))['variants']):
                    os.remove(p)
            return rfs(items, wd)
        IR.run_field_stage = run_field_stage
    IR.OUT = od
    IR.TRUTH.update({f: L[f]['truth'] for f in fr})
    IR.GROUP.update({f: f"stack{L[f]['stack']}" for f in fr})
    IR.SCORED[:] = fr
    every = max(1, len(fr) // 24)
    tile, cnt = IR.tile_row, {'i': 0}

    def tile_some(*args, **kw):  # contact sheet: every k-th frame only
        t = tile(*args, **kw); cnt['i'] += 1
        return t if (cnt['i'] - 1) % every == 0 else t[:0]
    IR.tile_row = tile_some
    print(f"real_v2 {a.run}: {len(fr)} frames ({'full' if a.full else 'subset v2'}) -> {od}/{a.run}", flush=True)
    sys.argv = ['infer_real.py', '--run', a.run, '--frames', ','.join(fr), '--device', a.device] + (['--run-dir', a.run_dir] if a.run_dir else [])
    IR.main()
    ex = exact_readouts(IR, a, od, fr, extras) if exact else {}
    for f in ex:
        ex[f].update({f'iou_{t}': minfo['iou'][t][f] for t in extras})
        ex[f].update({f'fallback_{t}': int(f in minfo['fallback'].get(t, [])) for t in extras if t in minfo['fallback']})
    for t in ['pol'] + extras:  # summary keys for the extra variants
        for rd in ('dsum', 'cls', 'set', 'colsr'):
            if f'{rd}_{t}' not in KEYS:
                KEYS.append(f'{rd}_{t}')
    # join stack / occlusion (+ exact readouts), write summary.json
    tp = f'{od}/{a.run}/table.csv'
    rows = list(csv.DictReader(open(tp)))
    for r in rows:
        l = L[r['frame']]
        r.update(stack=l['stack'], occluded=l['occluded'], chroma=l['chroma'], skin_px=l['skin_px'], geom=a.geom, **ex.get(r['frame'], {}))
    with open(tp, 'w', newline='') as f:
        w = csv.DictWriter(f, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    S = summarise(rows, a.run, a.full, dict(kind=json.load(open(f'{od}/{a.run}/results.json')).get('kind'), geom=a.geom,
                                             exact_note='exact = SAM 3.1 union mask of one clean reference frame per stack; valid on unoccluded frames' if exact else None))
    json.dump(S, open(f'{od}/{a.run}/summary.json', 'w'), indent=1)
    res = json.load(open(f'{od}/{a.run}/results.json'))  # results.json carries the real_v2 summary too
    res['real_v2'] = S
    json.dump(res, open(f'{od}/{a.run}/results.json', 'w'), indent=1)
    print_table([S])


def fmt(m):
    return f"{m['mae']:.2f} ({m['bias']:+.2f})" if m else '-'


def print_table(Ss, keys=('dsum_poly', 'cls_poly', 'set_poly', 'strip_poly', 'colsr_poly')):
    print('| run | readout | macro all | macro unocc | 5 all | 5 unocc | 8 all | 8 unocc | 13 all | 13 unocc |')
    print('|---|---|---|---|---|---|---|---|---|---|')
    for S in Ss:
        for k in keys:
            m = S['readouts'].get(k)
            if not m or not m['macro']:
                continue
            ps = m['per_stack']
            cells = [fmt(m['macro'].get('all')), fmt(m['macro'].get('unocc'))] + [fmt(ps.get(str(s), {}).get(sel)) for s in STACKS for sel in ('all', 'unocc')]
            print(f"| {S['run']} | {k} | " + ' | '.join(cells) + ' |')


def cmd_summary(a):
    Ss = []
    for n in a.runs:
        p = f'{out_dir(a.full, a.geom, a.exact)}/{n}/summary.json'
        if os.path.exists(p):
            Ss.append(json.load(open(p)))
        else:
            print(f'(no {p})')
    print_table(Ss)


def expect(top3):
    kv = [t.split(':') for t in top3.split()]
    return sum(int(k) * float(p) for k, p in kv) / sum(float(p) for _, p in kv)


def ensemble(runs, full=False, name=None, quiet=False, geom='s1920', exact=False, tag=''):
    """Per frame: mean dsum_poly, mean cls expectation (top3 renormalised when the default mask is the polygon, else the
    polygon argmax; = ensemble_real.py), mean set_poly / strip_poly where every run has them; CoLSR-only from the first run."""
    import numpy as np
    od = out_dir(full, geom, exact, tag)
    tabs = [{r['frame']: r for r in csv.DictReader(open(f'{od}/{n}/table.csv'))} for n in runs]
    fr = [f for f in tabs[0] if all(f in t for t in tabs)]
    rows = []
    for f in fr:
        r0 = tabs[0][f]
        r = dict(frame=f, stack=r0['stack'], occluded=r0['occluded'],
                 dsum_poly=float(np.mean([float(t[f]['dsum_poly']) for t in tabs])),
                 cls_poly=float(np.mean([expect(t[f]['top3']) if t[f]['mask'] == 'poly' else float(t[f]['cls_poly']) for t in tabs])),
                 colsr_poly=float(r0['colsr_poly']))
        for k in ('set_poly', 'strip_poly', 'dsum_pm_poly', 'dsum_fg', 'set_fg', 'dsum_pm_fg', 'colsr_fg',
                  'dsum_exact', 'set_exact', 'dsum_pm_exact', 'colsr_exact'):
            if all(t[f].get(k) not in (None, '') for t in tabs):
                r[k] = float(np.mean([float(t[f][k]) for t in tabs]))
        if all(t[f].get('cls_fg') not in (None, '') for t in tabs):  # fg: expectation when the default mask is fg
            r['cls_fg'] = float(np.mean([expect(t[f]['top3']) if t[f]['mask'] == 'fg' else float(t[f]['cls_fg']) for t in tabs]))
        for tg in [c[5:] for c in r0 if c.startswith('top3_')]:  # every mask variant with a top3 column (exact, pol, d*, hull, model tags)
            if all(t[f].get(f'top3_{tg}') not in (None, '') for t in tabs):
                r[f'cls_{tg}'] = float(np.mean([expect(t[f][f'top3_{tg}']) for t in tabs]))
                for rd in ('dsum', 'set'):
                    if all(t[f].get(f'{rd}_{tg}') not in (None, '') for t in tabs):
                        r[f'{rd}_{tg}'] = float(np.mean([float(t[f][f'{rd}_{tg}']) for t in tabs]))
                if f'iou_{tg}' in r0:
                    r[f'iou_{tg}'] = float(r0[f'iou_{tg}'])
        rows.append(r)
    name = name or f'ens{len(runs)}_' + runs[0]
    S = summarise(rows, f'ensemble {name} ({len(runs)} runs)', full, dict(members=runs))
    json.dump(S, open(f'{od}/_ens_{name}.json', 'w'), indent=1)
    if not quiet:
        print_table([S])
    return S


def cmd_ensemble(a):
    ensemble(a.runs, a.full, a.name, geom=a.geom, exact=a.exact)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['score', 'summary', 'ensemble'])
    ap.add_argument('runs', nargs='*')
    ap.add_argument('--run', default='')
    ap.add_argument('--run-dir', default='')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--full', action='store_true')
    ap.add_argument('--name', default=None)
    ap.add_argument('--geom', default='s1920', choices=['s1920', 's2430'], help='s2430 = scale-matched frames (always with exact)')
    ap.add_argument('--exact', action='store_true', help='add the exact SAM-mask variant (s1920 -> real_eval/real_v2/score_exact1920)')
    ap.add_argument('--masks', default='', help='extra mask variants: d<r> (exact dilated r px), hull, or a per-frame model tag read from --dep-dir/<tag>/<frame>.npz')
    ap.add_argument('--dep-dir', default='', help='dir with per-frame model masks <tag>/<frame>.npz (ids, 1920x1080)')
    ap.add_argument('--tag', default='', help='output to real_eval/real_v2/score_<tag>/ instead')
    a = ap.parse_args()
    {'score': cmd_score, 'summary': cmd_summary, 'ensemble': cmd_ensemble}[a.cmd](a)


if __name__ == '__main__':
    main()
