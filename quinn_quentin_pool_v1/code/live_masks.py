#!/usr/bin/env python
"""live_masks.py - stack masks from RF-DETR seg-medium instance masks (the deployable mask for live_count.py).

RF-DETR: ~/models/rfdetr/seg-medium_1k_30ep_op16.onnx on onnxruntime-gpu 1.16.1 (CUDA EP; copied out of the holomed-ndi
image into ~/colsr_count/pydeps, PYTHONPATH), rfdetr_post.py pre/post (device copy of ~/holomed_app/rfdetr_post.py,
cv2 resize path; classes forcep, forcep_stack, fork, retractor, scalpel, suction, tweezer), conf 0.5, masks bilinear
to 1080p > 0.

Stack-mask rules (pre-registered before the Orin deployment):
  any     union of instances (any class) with >= 50 % of their area inside the stack region, not clipped  (primary)
  forcep  same, classes forcep / forcep_stack only
  clip    'any' clipped to the region
  auto    no region: connected components of the union of forcep / forcep_stack instances (5 px dilation joins touching
          instruments), components >= MIN_AREA px; the eval takes the component overlapping the region most (live: every
          component is a stack)
  autoall the same over every class (added 11:31 after the first pass showed RF-DETR labels the AccurateCount hemostat
          stack 'tweezer', so 'auto' falls back to the polygon on most frames; = the live_feed.py grouping)
  Empty -> the region itself (real_v2 prep_masks fallback), flagged.

  PYTHONPATH=~/colsr_count/pydeps ~/colsr/venv/bin/python live_masks.py --out ~/colsr_count/out/masks_rfdetr
      the 204 real_v2 frames -> <out>/<rule>/<frame>.npz ('ids' uint8 1080p), <out>/masks.csv (IoU vs exact per rule)
"""
import argparse, csv, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault('HOLOMED_NO_VPI', '1')
ONNX = os.path.expanduser('~/models/rfdetr/seg-medium_1k_30ep_op16.onnx')
SIZE = (1920, 1080)
FORCEP = ('forcep', 'forcep_stack')
IN_FRAC, MIN_AREA, JOIN_PX = 0.5, 4000, 5
RULES = ('any', 'forcep', 'clip', 'auto', 'autoall')
ALL = ('forcep', 'forcep_stack', 'fork', 'retractor', 'scalpel', 'suction', 'tweezer')


class RfdetrMasker:
    def __init__(self, onnx=ONNX, threads=4, conf=0.5):
        import onnxruntime as ort
        import rfdetr_post as RP
        self.RP, self.conf = RP, conf
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        prov = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(onnx, sess_options=so, providers=prov)
        self.iname = self.sess.get_inputs()[0].name
        self.onames = [o.name for o in self.sess.get_outputs()]
        self.providers = self.sess.get_providers()

    def __call__(self, bgr):
        """bgr (any size) -> (instances with 'mask' at bgr's size, {pre, infer, post} s)."""
        t0 = time.perf_counter()
        x = self.RP.preprocess(bgr)
        t1 = time.perf_counter()
        o = dict(zip(self.onames, self.sess.run(None, {self.iname: x})))
        t2 = time.perf_counter()
        inst = self.RP.postprocess(o['dets'], o['labels'], o['masks'], bgr.shape[:2], conf=self.conf)
        t3 = time.perf_counter()
        return inst, dict(rf_pre=t1 - t0, rf_infer=t2 - t1, rf_post=t3 - t2)


def region_mask(poly4k):
    """real_v2 prep_masks: the 4K phase polygon at 1080p (pixel centres, fillPoly shift 2)."""
    import numpy as np, cv2
    m = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    cv2.fillPoly(m, [np.round((np.array(poly4k, np.float64) * 0.5 - 0.5) * 4).astype(np.int32)], 1, shift=2)
    return m


def stack_components(inst, classes=FORCEP, min_area=MIN_AREA, join_px=JOIN_PX):
    """Live grouping: connected components of the union of the given classes' masks (joined by a join_px dilation for
    the labelling only; each component = its member pixels), >= min_area px. -> list of uint8 masks, largest first."""
    import numpy as np, cv2
    u = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    for d in inst:
        if d['name'] in classes and d['mask'] is not None:
            u |= d['mask'].astype(np.uint8)
    if not u.any():
        return []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * join_px + 1, 2 * join_px + 1))
    n, lab = cv2.connectedComponents(cv2.dilate(u, k), connectivity=8)
    comps = [((lab == i) & (u > 0)).astype(np.uint8) for i in range(1, n)]
    comps = [c for c in comps if c.sum() >= min_area]
    return sorted(comps, key=lambda c: -int(c.sum()))


def rule_masks(inst, region):
    import numpy as np
    out, n = {}, {}
    for rule in ('any', 'forcep'):
        u = np.zeros(region.shape, np.uint8); k = 0
        for d in inst:
            m = d['mask']
            if m is None or (rule == 'forcep' and d['name'] not in FORCEP):
                continue
            a = int(m.sum())
            if a and (m & (region > 0)).sum() >= IN_FRAC * a:
                u |= m.astype(np.uint8); k += 1
        out[rule], n[rule] = u, k
    out['clip'], n['clip'] = out['any'] & region, n['any']
    comps = stack_components(inst)
    best = max(comps, key=lambda c: int((c & region).sum()), default=None)
    out['auto'] = best if best is not None and (best & region).sum() > 0 else np.zeros(region.shape, np.uint8)
    n['auto'] = len(comps)
    comps = stack_components(inst, ALL)
    best = max(comps, key=lambda c: int((c & region).sum()), default=None)
    out['autoall'] = best if best is not None and (best & region).sum() > 0 else np.zeros(region.shape, np.uint8)
    n['autoall'] = len(comps)
    return out, n


def refine_fg(m, bgr, cc_min=0.7):
    """Exploratory (added 11:37, after the 'any' counts): RF-DETR mask AND orient_field.chroma_foreground (achromatic,
    bright = steel), i.e. infer_real's 'fg' variant on the RF-DETR mask instead of the polygon, with its CC rule (keep the
    unrefined mask if the largest 8-connected component holds < 70 % of the refined pixels)."""
    import numpy as np, cv2
    import orient_field as OF
    r = (m > 0) & (OF.chroma_foreground(bgr) > 0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(r.astype(np.uint8), connectivity=8)
    a = st[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
    ok = a.sum() > 0 and a.max() / a.sum() >= cc_min
    return (r if ok else m > 0).astype(np.uint8), bool(ok)


def cmd_refine(a):
    """--refine-from <masks dir>: <dir>/any -> <dir>/anyfg (+ anyfg.csv: IoU vs exact, CC rule used)."""
    import numpy as np, cv2
    L = [json.loads(l) for l in open(f'{a.data}/labels.jsonl')]
    lab = {r['frame']: r for r in L}
    fr = sorted(r['frame'] for r in L if r['subset_v2'])
    ex = {k: (np.load(f'{a.data}/exact/ids_s1920_{k}.npz')['ids'] == 1) for k in ('0496', '0579', '0868')}
    os.makedirs(f'{a.refine_from}/anyfg', exist_ok=True)
    rows = []
    for f in fr:
        bgr = cv2.imread(f'{a.data}/frames1080/AccurateCountRaw_{f}.png', cv2.IMREAD_COLOR)
        m = np.load(f'{a.refine_from}/any/{f}.npz')['ids']
        r, ok = refine_fg(m, bgr)
        np.savez_compressed(f'{a.refine_from}/anyfg/{f}.npz', ids=r)
        E = ex[lab[f]['poly_key']]; M = r > 0
        rows.append(dict(frame=f, stack=lab[f]['stack'], occluded=lab[f]['occluded'], fg_used=int(ok),
                         iou_anyfg=round(float((M & E).sum() / max(1, (M | E).sum())), 4), area_anyfg=int(M.sum())))
    with open(f'{a.refine_from}/anyfg.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    print(json.dumps({str(s): dict(iou_unocc=round(float(np.mean([r['iou_anyfg'] for r in rows if r['stack'] == s and not r['occluded']])), 3),
                                   fg_used=sum(r['fg_used'] for r in rows if r['stack'] == s)) for s in (5, 8, 13)}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.expanduser('~/colsr_count/data'))
    ap.add_argument('--out', default=os.path.expanduser('~/colsr_count/out/masks_rfdetr'))
    ap.add_argument('--onnx', default=ONNX)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--refine-from', default='', help='exploratory: write <dir>/anyfg from <dir>/any (CPU only)')
    a = ap.parse_args()
    if a.refine_from:
        return cmd_refine(a)
    import numpy as np, cv2
    L = [json.loads(l) for l in open(f'{a.data}/labels.jsonl')]
    lab = {r['frame']: r for r in L}
    fr = sorted(r['frame'] for r in L if r['subset_v2'])[:a.limit or None]
    polys = json.load(open(f'{a.data}/polygons.json'))['frames']
    reg = {k: region_mask(polys[k]['poly']) for k in ('0496', '0579', '0868')}
    ex = {k: (np.load(f'{a.data}/exact/ids_s1920_{k}.npz')['ids'] == 1) for k in reg}
    for r in RULES:
        os.makedirs(f'{a.out}/{r}', exist_ok=True)
    rf = RfdetrMasker(a.onnx)
    print('providers', rf.providers, flush=True)
    rows, ts = [], []
    for i, f in enumerate(fr):
        key = lab[f]['poly_key']
        bgr = cv2.imread(f'{a.data}/frames1080/AccurateCountRaw_{f}.png', cv2.IMREAD_COLOR)
        inst, t = rf(bgr)
        ts.append(t)
        ms, n = rule_masks(inst, reg[key])
        row = dict(frame=f, stack=lab[f]['stack'], occluded=lab[f]['occluded'], n_inst=len(inst),
                   classes=' '.join(sorted(d['name'] for d in inst if d['mask'] is not None and (d['mask'] & (reg[key] > 0)).any())))
        E = ex[key]
        for r, m in ms.items():
            fb = int(m.sum() < 50)
            if fb:
                m = reg[key].copy()
            np.savez_compressed(f'{a.out}/{r}/{f}.npz', ids=m.astype(np.uint8))
            M = m > 0
            row.update({f'iou_{r}': round(float((M & E).sum() / max(1, (M | E).sum())), 4), f'area_{r}': int(M.sum()),
                        f'n_{r}': n[r], f'fallback_{r}': fb})
        rows.append(row)
        if i < 3 or i % 25 == 0:
            print(i, f, json.dumps({k: v for k, v in row.items() if k.startswith(('iou', 'n_', 'fallback', 'classes'))}),
                  ' '.join(f'{k} {v * 1000:.0f}' for k, v in t.items()), flush=True)
    with open(f'{a.out}/masks.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    S = dict(onnx=a.onnx, providers=rf.providers, n=len(rows),
             timing_ms={k: round(float(np.median([t[k] for t in ts[3:] or ts])) * 1000, 1) for k in ts[0]},
             iou={r: {str(s): dict(all=round(float(np.mean([x[f'iou_{r}'] for x in rows if x['stack'] == s])), 3),
                                   unocc=round(float(np.mean([x[f'iou_{r}'] for x in rows if x['stack'] == s and not x['occluded']])), 3))
                      for s in (5, 8, 13)} for r in RULES},
             fallbacks={r: sum(x[f'fallback_{r}'] for x in rows) for r in RULES})
    json.dump(S, open(f'{a.out}/summary.json', 'w'), indent=1)
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
