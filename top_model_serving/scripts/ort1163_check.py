"""Run an exported top_model ONNX under onnxruntime 1.16.3 (the Orin's version; Mac env `ort1163`, py3.9, numpy 1.26) and compare with
the torch reference saved by export_check.py. Only numpy / cv2 / onnxruntime + the live app's rfdetr_post / live_masks.

  OMP_NUM_THREADS=4 /Users/user/anaconda3/envs/ort1163/bin/python ort1163_check.py --id t1s_all
-> smoke/ort1163_<id>.json
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_lib as S

ap = argparse.ArgumentParser()
ap.add_argument('--id', required=True)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--reps', type=int, default=2)
a = ap.parse_args()
M = S.models([a.id])[0]
import onnxruntime as ort
LM, RP = S.live()
S.set_post(RP, M['res'])
R = np.load(f"{S.SERVE}/smoke/ref_{M['id']}.npz")
reg, ex, bgr = S.truth()
so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
t0 = time.time()
sess = ort.InferenceSession(M['onnx'], sess_options=so, providers=['CPUExecutionProvider'])
out = dict(id=M['id'], ort=ort.__version__, numpy=np.__version__, session_s=round(time.time() - t0, 1), frames={})
iname = sess.get_inputs()[0].name; onames = [o.name for o in sess.get_outputs()]
sig = lambda z: 1 / (1 + np.exp(-z))
for k in S.FRAMES:
    x = R[f'{k}_x']
    ti = []
    for _ in range(a.reps):
        t = time.perf_counter(); O = dict(zip(onames, sess.run(None, {iname: x}))); ti.append(time.perf_counter() - t)
    top = R[f'{k}_mtop']
    inst = RP.postprocess(O['dets'], O['labels'], O['masks'], bgr[k].shape[:2], conf=S.TAU)
    sc, _, _ = S.score_frame(inst, reg[k], ex[k])
    xs = RP.preprocess(bgr[k])
    out['frames'][k] = dict(
        input_same_as_ref=float(np.abs(xs - x).max()),
        dets_maxabs=float(np.abs(O['dets'] - R[f'{k}_dets']).max()),
        score_maxabs=float(np.abs(sig(O['labels']) - sig(R[f'{k}_labels'])).max()),
        masklogit_top30_maxabs=float(np.abs(O['masks'][0, top] - R[f'{k}_masks_top']).max()),
        n_inst=len(inst), n_inst_torch=int(R[f'{k}_n']), names=sorted({d['name'] for d in inst}),
        score_maxabs_decoded=float(np.abs(np.array([d['score'] for d in inst]) - R[f'{k}_scores']).max()) if len(inst) == int(R[f'{k}_n']) and len(inst) else None,
        stack_iou=sc['iou'], stack_iou_torch=float(R[f'{k}_stack_iou']), members=sc['n_members'],
        infer_ms=round(1000 * float(np.median(ti)), 1), loadavg=[round(v, 1) for v in os.getloadavg()])
    print(k, json.dumps(out['frames'][k]), flush=True)
json.dump(out, open(f"{S.SERVE}/smoke/ort1163_{M['id']}.json", 'w'), indent=1)
