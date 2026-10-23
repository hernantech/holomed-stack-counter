"""Serving-path stack IoU on more real_v2 frames (every --step-th of the 204 subset_v2 frames), old 432 model vs the new ONNX exports,
same machine, same grouping as live_masks 'autoall' (stack_components over every emitted class, component overlapping the stack
region most; < 50 px -> region fallback, as live_masks.main). Sanity check, not an eval.

  OMP_NUM_THREADS=4 python wide_smoke.py --step 4 OLD t1s_all k1_r1296_L1 ...   -> smoke/wide_<tag>.csv + .json
"""
import argparse, csv, json, os, sys, time
import numpy as np, cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_lib as S

ap = argparse.ArgumentParser()
ap.add_argument('ids', nargs='+')
ap.add_argument('--step', type=int, default=4)
ap.add_argument('--taus', default='0.385,0.3')
ap.add_argument('--tag', default='step4')
a = ap.parse_args()
import onnxruntime as ort
LM, RP = S.live()
L = [json.loads(l) for l in open(f'{S.DATA}/labels.jsonl')]
fr = sorted((r for r in L if r['subset_v2']), key=lambda r: r['frame'])[::a.step]
reg, ex, _ = S.truth()
old_csv = {r['frame']: r for r in csv.DictReader(open(f'{S.DEP}/quinn_quentin_pool_v1/jetson/masks_rfdetr2/masks.csv'))}
OLD = dict(id='OLD', onnx=os.path.expanduser('~/work/holomed/rfdetr/export/seg-medium_1k_30ep_op16/inference_model.onnx'), res=432,
           classes=['forcep', 'forcep_stack', 'fork', 'retractor', 'scalpel', 'suction', 'tweezer'], taus=[0.5])
taus = [float(t) for t in a.taus.split(',')]
rows = []
for i in a.ids:
    m = dict(OLD) if i == 'OLD' else dict(S.models([i])[0], classes=['instrument'], taus=taus)
    so = ort.SessionOptions(); so.intra_op_num_threads = 4
    sess = ort.InferenceSession(m['onnx'], sess_options=so, providers=['CPUExecutionProvider'])
    iname = sess.get_inputs()[0].name; onames = [o.name for o in sess.get_outputs()]
    S.set_post(RP, m['res'], m['classes'])
    t0 = time.time()
    for r in fr:
        f, key = r['frame'], r['poly_key']
        bgr = cv2.imread(f'{S.DATA}/frames1080/AccurateCountRaw_{f}.png', cv2.IMREAD_COLOR)
        o = dict(zip(onames, sess.run(None, {iname: RP.preprocess(bgr)})))
        inst = RP.postprocess(o['dets'], o['labels'], o['masks'], bgr.shape[:2], conf=min(m['taus']))
        for tau in m['taus']:
            sc, C, _ = S.score_frame(inst, reg[key], ex[key], tau=tau)
            fb = int(C.sum() < 50)
            R_, E_ = reg[key] > 0, ex[key]
            iou = sc['iou'] if not fb else round(float((R_ & E_).sum() / max(1, (R_ | E_).sum())), 4)
            rows.append(dict(model=m['id'], tau=tau, frame=f, stack=r['stack'], occluded=r['occluded'], iou=iou, fallback=fb,
                             members=sc['n_members'], comps=sc['n_comps'], prec=sc['prec'], rec=sc['rec'],
                             old_jetson_autoall=float(old_csv[f]['iou_autoall']) if f in old_csv else None))
    print(i, f'{len(fr)} frames in {time.time() - t0:.0f} s, load {os.getloadavg()[0]:.0f}', flush=True)
with open(f'{S.SERVE}/smoke/wide_{a.tag}.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
summ = {}
for (mid, tau) in sorted({(r['model'], r['tau']) for r in rows}, key=lambda x: (a.ids.index(x[0]), -x[1])):
    R = [r for r in rows if r['model'] == mid and r['tau'] == tau]
    d = {}
    for s in (5, 8, 13):
        Rs = [r for r in R if r['stack'] == s]
        d[str(s)] = dict(n=len(Rs), iou=round(float(np.mean([r['iou'] for r in Rs])), 3),
                         iou_unocc=round(float(np.mean([r['iou'] for r in Rs if not r['occluded']] or [np.nan])), 3),
                         frac_iou_lt_0p6=round(float(np.mean([r['iou'] < 0.6 for r in Rs])), 3), fallbacks=sum(r['fallback'] for r in Rs),
                         members_median=float(np.median([r['members'] for r in Rs])))
    d['all'] = dict(n=len(R), iou=round(float(np.mean([r['iou'] for r in R])), 3))
    summ[f'{mid}@{tau}'] = d
    print(f'{mid}@{tau}', json.dumps(d), flush=True)
if 'OLD' in a.ids:
    R = [r for r in rows if r['model'] == 'OLD' and r['old_jetson_autoall'] is not None]
    summ['OLD_mac_vs_jetson_mean_absdiff'] = round(float(np.mean([abs(r['iou'] - r['old_jetson_autoall']) for r in R])), 4)
json.dump(dict(frames=[r['frame'] for r in fr], step=a.step, summary=summ), open(f'{S.SERVE}/smoke/wide_{a.tag}.json', 'w'), indent=1)
