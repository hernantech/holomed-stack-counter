"""Export one top_model checkpoint to ONNX (opset 16, static 1x3xRESxRES) and check it against torch (env segcls-serve).

  OMP_NUM_THREADS=4 python export_check.py --id t1s_all [--skip-export] [--reps 3]

Steps:
  1. rfdetr 1.7.1 RFDETRSegMedium(num_classes=1, resolution=RES, device=cpu).export(opset_version=16) -> onnx/<folder>/<name>.onnx
     (rfdetr_notes metadata = id / res / classes / tau). onnx.checker + opset + op census (no LayerNormalization at opset 16).
  2. Raw parity on the 3 real_v2 frames, SAME input tensor (rfdetr_post.preprocess = the serving path's cv2 resize):
     torch net(x) vs onnxruntime (CPU EP, 4 threads): max |diff| of boxes, sigmoid scores, mask logits.
  3. Decode both with rfdetr_post.postprocess (1 class: logit col 0 = instrument, col 1 = no-object, dropped) at tau 0.385
     -> instance count / score diffs / per-instance mask IoU, and the live-grouped stack IoU vs the exact SAM mask.
  4. Timing: ORT CPU (4 threads) pre / infer / post per frame (RfdetrMasker equivalent), torch bare forward, loadavg.
  5. Reference for the ORT 1.16.3 check (ort1163_check.py): smoke/ref_<id>.npz = the input tensors' raw torch outputs (boxes, logits,
     top-30 mask logits) + decoded results.
-> smoke/export_<id>.json
"""
import argparse, glob, hashlib, json, os, shutil, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_lib as S

ap = argparse.ArgumentParser()
ap.add_argument('--id', required=True)
ap.add_argument('--skip-export', action='store_true')
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--threads', type=int, default=4)
a = ap.parse_args()
M = S.models([a.id])[0]
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
import onnx, onnxruntime as ort, importlib.metadata as MD
from rfdetr import RFDETRSegMedium

LM, RP = S.live()
S.set_post(RP, M['res'])
out = dict(id=M['id'], res=M['res'], onnx=M['onnx'], rfdetr=MD.version('rfdetr'), torch=torch.__version__, onnx_ver=onnx.__version__,
           ort=ort.__version__, loadavg_start=os.getloadavg())
t0 = time.time()
m = RFDETRSegMedium(num_classes=1, resolution=M['res'], pretrain_weights=M['pth'], device='cpu')
out['load_s'] = round(time.time() - t0, 1)
net = m.model.model.eval()

os.makedirs(os.path.dirname(M['onnx']), exist_ok=True)
if not a.skip_export:
    tmp = M['onnx'] + '.tmpdir'
    shutil.rmtree(tmp, ignore_errors=True)
    t0 = time.time()
    notes = dict(id=M['id'], label=M['label'], res=M['res'], classes=['instrument'], logit_cols='0=instrument,1=no-object',
                 tau=S.TAU, source_pth=f"top_model/{M['folder']}/{M['file']}", rfdetr='1.7.1', opset=16)
    p = m.export(output_dir=tmp, opset_version=16, verbose=False, notes=notes)
    shutil.move(str(p), M['onnx']); shutil.rmtree(tmp, ignore_errors=True)
    out['export_s'] = round(time.time() - t0, 1)
net = m.model.model.eval()   # export() restores the live model; re-take it

om = onnx.load(M['onnx'])
onnx.checker.check_model(M['onnx'])
ops = {}
for n in om.graph.node:
    ops[n.op_type] = ops.get(n.op_type, 0) + 1
out['onnx_check'] = dict(opset=[(o.domain or 'ai.onnx', o.version) for o in om.opset_import], ir_version=om.ir_version,
                         inputs=[(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in om.graph.input],
                         outputs=[(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in om.graph.output],
                         n_nodes=len(om.graph.node), LayerNormalization=ops.get('LayerNormalization', 0), GridSample=ops.get('GridSample', 0),
                         size_mb=round(os.path.getsize(M['onnx']) / 1e6, 1), metadata={p.key: p.value for p in om.metadata_props})
del om
h = hashlib.sha256()
with open(M['onnx'], 'rb') as f:
    for b in iter(lambda: f.read(1 << 20), b''):
        h.update(b)
out['onnx_sha256'] = h.hexdigest()

so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
sess = ort.InferenceSession(M['onnx'], sess_options=so, providers=['CPUExecutionProvider'])
iname = sess.get_inputs()[0].name; onames = [o.name for o in sess.get_outputs()]
reg, ex, bgr = S.truth()


def miou(A, B):
    return float((A & B).sum() / max(1, (A | B).sum()))


frames, ref = {}, {}
for k in S.FRAMES:
    x = RP.preprocess(bgr[k])                                  # serving-path input (cv2 resize, ImageNet norm)
    with torch.no_grad():
        to = net(torch.from_numpy(x))
    T = dict(dets=to['pred_boxes'].numpy(), labels=to['pred_logits'].numpy(), masks=to['pred_masks'].numpy())
    O = dict(zip(onames, sess.run(None, {iname: x})))
    sig = lambda z: 1 / (1 + np.exp(-z))
    raw = dict(dets_maxabs=float(np.abs(T['dets'] - O['dets']).max()),
               score_maxabs=float(np.abs(sig(T['labels']) - sig(O['labels'])).max()),
               masklogit_maxabs=float(np.abs(T['masks'] - O['masks']).max()),
               masklogit_sign_flip_frac=float(((T['masks'] > 0) != (O['masks'] > 0)).mean()),
               shapes={kk: list(v.shape) for kk, v in O.items()})
    it = RP.postprocess(T['dets'], T['labels'], T['masks'], bgr[k].shape[:2], conf=S.TAU)
    io_ = RP.postprocess(O['dets'], O['labels'], O['masks'], bgr[k].shape[:2], conf=S.TAU)
    st, _, _ = S.score_frame(it, reg[k], ex[k]); so_, _, _ = S.score_frame(io_, reg[k], ex[k])
    # pair instances by query rank (same order when scores agree)
    pair = [miou(p['mask'], q['mask']) for p, q in zip(it, io_)]
    dec = dict(n_torch=len(it), n_ort=len(io_), names=sorted({d['name'] for d in io_}),
               score_maxabs=max([abs(p['score'] - q['score']) for p, q in zip(it, io_)] or [0.0]),
               inst_mask_iou_min=round(min(pair or [1.0]), 4), inst_mask_iou_mean=round(float(np.mean(pair or [1.0])), 4),
               stack_iou_torch_rfpost=st['iou'], stack_iou_ort=so_['iou'], members_ort=so_['n_members'], comps_ort=so_['n_comps'],
               prec_ort=so_['prec'], rec_ort=so_['rec'])
    # timing: the RfdetrMasker path (preprocess + session.run + postprocess at conf tau)
    tp, ti, tq = [], [], []
    for _ in range(a.reps):
        t = time.perf_counter(); xx = RP.preprocess(bgr[k]); t1 = time.perf_counter()
        oo = dict(zip(onames, sess.run(None, {iname: xx}))); t2 = time.perf_counter()
        RP.postprocess(oo['dets'], oo['labels'], oo['masks'], bgr[k].shape[:2], conf=S.TAU); t3 = time.perf_counter()
        tp.append(t1 - t); ti.append(t2 - t1); tq.append(t3 - t2)
    tf = []
    for _ in range(max(1, a.reps - 1)):
        t = time.perf_counter()
        with torch.no_grad():
            net(torch.from_numpy(x))
        tf.append(time.perf_counter() - t)
    tim = dict(ort_pre_ms=round(1000 * float(np.median(tp)), 1), ort_infer_ms=round(1000 * float(np.median(ti)), 1),
               ort_post_ms=round(1000 * float(np.median(tq)), 1), torch_forward_ms=round(1000 * float(np.median(tf)), 1),
               loadavg=[round(v, 1) for v in os.getloadavg()])
    frames[k] = dict(raw=raw, decoded=dec, timing=tim)
    top = np.argsort(-T['labels'][0, :, 0])[:30]
    ref[k] = dict(x=x, dets=T['dets'], labels=T['labels'], mtop=top, masks_top=T['masks'][0, top],
                  n=len(it), scores=np.array([d['score'] for d in it]), stack_iou=st['iou'])
    print(k, json.dumps(frames[k]), flush=True)

np.savez_compressed(f"{S.SERVE}/smoke/ref_{M['id']}.npz", **{f'{k}_{kk}': v for k in ref for kk, v in ref[k].items()})
out['frames'] = frames
out['worst'] = dict(score_maxabs=max(frames[k]['raw']['score_maxabs'] for k in frames),
                    dets_maxabs=max(frames[k]['raw']['dets_maxabs'] for k in frames),
                    inst_mask_iou_min=min(frames[k]['decoded']['inst_mask_iou_min'] for k in frames),
                    n_match=all(frames[k]['decoded']['n_torch'] == frames[k]['decoded']['n_ort'] for k in frames))
out['loadavg_end'] = os.getloadavg()
json.dump(out, open(f"{S.SERVE}/smoke/export_{M['id']}.json", 'w'), indent=1)
print('SUMMARY', M['id'], json.dumps(out['worst']), 'stack_iou_ort', [frames[k]['decoded']['stack_iou_ort'] for k in S.FRAMES],
      'infer_ms', [frames[k]['timing']['ort_infer_ms'] for k in S.FRAMES], flush=True)
