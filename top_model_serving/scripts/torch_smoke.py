"""Torch smoke test of one top_model checkpoint with rfdetr 1.7.1 (env segcls-serve), on the 3 real_v2 frames.

  OMP_NUM_THREADS=4 python torch_smoke.py --id t1s_all [--overlay]

Reference path = rfdetr's own predict() (as segcls t1s / arch_lib eval: PIL RGB in, threshold 0.05, masks at frame size).
Per frame: stack IoU vs the exact SAM mask with the live grouping (live_masks.stack_components over the 1-class union at tau
0.385, component overlapping the stack region most), precision / recall of that component, how many instances sit in it, and the
raw logit columns (which column is 'instrument', does the no-object column ever pass tau). Z1 specialists are also run on a
Z1-geometry crop around the stack (z1_eval.square_box rules, cut from the 1080p frame) and pasted back.
-> smoke/<id>.json (+ smoke/<id>_overlay.jpg)
"""
import argparse, io, json, logging, os, sys, time, contextlib
import numpy as np
import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_lib as S

ap = argparse.ArgumentParser()
ap.add_argument('--id', required=True)
ap.add_argument('--overlay', action='store_true')
ap.add_argument('--reps', type=int, default=2, help='timed repeats of the bare forward per frame')
a = ap.parse_args()
M = S.models([a.id])[0]
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
import torchvision.transforms.functional as TF
import rfdetr, importlib.metadata as MD
from rfdetr import RFDETRSegMedium

out = dict(id=M['id'], pth=M['pth'], res=M['res'], rfdetr=MD.version('rfdetr'), torch=torch.__version__,
           threads=torch.get_num_threads(), loadavg_start=os.getloadavg())
# capture rfdetr's log + stdout during load: a class-head mismatch / re-init warning would mean the weights did not load
buf = io.StringIO(); h = logging.StreamHandler(buf); logging.getLogger().addHandler(h); logging.getLogger('rfdetr').addHandler(h)
t0 = time.time()
with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
    m = RFDETRSegMedium(num_classes=1, resolution=M['res'], pretrain_weights=M['pth'], device='cpu')
out['load_s'] = round(time.time() - t0, 1)
log = buf.getvalue()
out['load_log_flags'] = [l for l in log.splitlines() if any(w in l.lower() for w in ('mismatch', 'reinit', 're-init', 'missing', 'unexpected', 'size', 'warn', 'error'))][:20]
out['class_names'] = list(m.class_names)
net = m.model.model.eval()
out['device'] = str(next(net.parameters()).device)

# weights really came from the checkpoint: compare a few tensors with the file
ck = torch.load(M['pth'], map_location='cpu', weights_only=False)
sd = ck['model'] if 'model' in ck else ck.get('state_dict', ck)
msd = net.state_dict(); diffs, nk = [], 0
for k in ('class_embed.weight', 'class_embed.bias', 'query_feat.weight', 'segmentation_head.query_features_proj.weight'):
    if k in sd and k in msd:
        nk += 1; diffs.append(float((sd[k].float() - msd[k].float()).abs().max()))
out['ckpt_tensor_check'] = dict(n=nk, max_abs_diff=max(diffs) if diffs else None, n_ckpt=len(sd), n_model=len(msd),
                                n_shared=len(set(sd) & set(msd)))
out['class_embed_shape'] = list(msd['class_embed.weight'].shape)
del ck, sd

reg, ex, bgr = S.truth()


def to_inst(d, keep=0.2):
    o = np.argsort(-np.asarray(d.confidence))
    inst = []
    for j in o:
        s = float(d.confidence[j])
        if s < keep:
            break
        cid = int(d.class_id[j])
        inst.append(dict(score=s, class_id=cid, name='instrument' if cid == 0 else f'col{cid}', mask=np.asarray(d.mask[j], bool)))
    return inst


def raw_forward(rgb):
    x = TF.to_tensor(Image.fromarray(rgb)); x = TF.resize(x, [M['res'], M['res']]); x = TF.normalize(x, m.means, m.stds)
    with torch.no_grad():
        o = net(x[None])
    return o


def z1_crop(E, W=1920, H=1080):
    """z1_eval route()/square_box geometry on the exact stack mask at 1080p: box -> +15 % -> square -> side in [0.27, 0.40] W -> in frame."""
    ys, xs = np.nonzero(E); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2; s = max(x1 - x0, y1 - y0) * 1.15
    s = int(round(min(max(s, 0.27 * W), 0.40 * W, H)))
    x = int(round(min(max(cx - s / 2, 0), W - s))); y = int(round(min(max(cy - s / 2, 0), H - s)))
    return x, y, s


frames = {}
for k in S.FRAMES:
    rgb = cv2.cvtColor(bgr[k], cv2.COLOR_BGR2RGB)
    t = time.perf_counter(); d = m.predict(Image.fromarray(rgb), threshold=0.05); tp = time.perf_counter() - t
    inst_all = to_inst(d)
    o = raw_forward(rgb)
    tf = []
    for _ in range(a.reps):
        t = time.perf_counter(); raw_forward(rgb); tf.append(time.perf_counter() - t)
    p = o['pred_logits'][0].sigmoid().numpy()   # [200, 2]
    cols = dict(max_sig=[round(float(v), 4) for v in p.max(0)], n_over_tau=[int(v) for v in (p >= S.TAU).sum(0)],
                n_over_0p05=[int(v) for v in (p >= 0.05).sum(0)])
    inst = [i for i in inst_all if i['class_id'] == 0]
    sc, C, mem = S.score_frame(inst, reg[k], ex[k])
    rec = dict(stack=S.STACK[k], old432_iou=S.OLD_IOU[k], **sc, logit_cols=cols,
               n_pred_col1_over_tau=sum(1 for i in inst_all if i['class_id'] != 0 and i['score'] >= S.TAU),
               top_scores=[round(float(v), 3) for v in sorted(d.confidence, reverse=True)[:15]],
               predict_s=round(tp, 2), forward_s=round(float(np.median(tf)), 2))
    if M['role'] == 'z1_specialist':
        x, y, s = z1_crop(ex[k])
        dc = m.predict(np.ascontiguousarray(rgb[y:y + s, x:x + s]), threshold=0.05, include_source_image=False)
        ci = []
        for i in to_inst(dc):
            if i['class_id'] != 0:
                continue
            full = np.zeros(ex[k].shape, bool); full[y:y + s, x:x + s] = i['mask']; i['mask'] = full; ci.append(i)
        scc, _, _ = S.score_frame(ci, reg[k], ex[k])
        rec['z1_crop'] = dict(box_xys=[x, y, s], **{kk: scc[kk] for kk in ('iou', 'prec', 'rec', 'n_members', 'n_inst', 'iou_any')})
    frames[k] = rec
    frames[k]['_C'] = C; frames[k]['_mem'] = mem
    print(k, json.dumps({kk: v for kk, v in rec.items() if not kk.startswith('_') and kk not in ('top_scores',)}), flush=True)

if a.overlay:
    tiles = []
    for k in S.FRAMES:
        img = bgr[k].copy(); C = frames[k]['_C']
        rng = np.random.default_rng(0)
        for i in frames[k]['_mem']:
            col = rng.integers(60, 255, 3)
            img[i['mask']] = (0.45 * img[i['mask']] + 0.55 * col).astype(np.uint8)
        cs, _ = cv2.findContours(C.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, (0, 255, 255), 3)
        es, _ = cv2.findContours(ex[k].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, es, -1, (255, 0, 255), 2)
        ys, xs = np.nonzero(ex[k] | C)
        x0, y0 = max(0, xs.min() - 80), max(0, ys.min() - 80); x1, y1 = min(1920, xs.max() + 80), min(1080, ys.max() + 80)
        crop = img[y0:y1, x0:x1]; sc_ = 480 / crop.shape[0]
        crop = cv2.resize(crop, (int(crop.shape[1] * sc_), 480))
        r = frames[k]
        cv2.putText(crop, f"{k} {r['stack']}-stack IoU {r['iou']:.2f} inst {r['n_members']}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        tiles.append(crop)
    cv2.imwrite(f"{S.SERVE}/smoke/{M['id']}_overlay.jpg", np.hstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 85])

for k in frames:
    frames[k].pop('_C'); frames[k].pop('_mem')
out['frames'] = frames
out['mean_iou'] = round(float(np.mean([frames[k]['iou'] for k in S.FRAMES])), 4)
out['loadavg_end'] = os.getloadavg()
json.dump(out, open(f"{S.SERVE}/smoke/{M['id']}.json", 'w'), indent=1)
print('SUMMARY', M['id'], 'iou', [frames[k]['iou'] for k in S.FRAMES], 'members', [frames[k]['n_members'] for k in S.FRAMES],
      'col1>tau', [frames[k]['n_pred_col1_over_tau'] for k in S.FRAMES], 'load', out['load_s'], 's', flush=True)
