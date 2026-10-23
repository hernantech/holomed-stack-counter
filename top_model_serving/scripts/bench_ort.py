"""Per-frame ORT CPU timing of the live masker path (rfdetr_post.preprocess -> session.run -> postprocess), 3 real_v2 frames.

  OMP_NUM_THREADS=4 python bench_ort.py --reps 3 OLD  t1s_all  k1_r1296_L1 ...
  (OLD = the current live model ~/work/holomed/rfdetr/export/seg-medium_1k_30ep_op16/inference_model.onnx, 432, 7 classes, conf 0.5)
Runs the models round-robin (model A frame set, model B frame set, ... repeated) so they see the same machine load.
-> smoke/bench_<tag>.json
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_lib as S

ap = argparse.ArgumentParser()
ap.add_argument('ids', nargs='+')
ap.add_argument('--reps', type=int, default=3)
ap.add_argument('--threads', type=int, default=4)
ap.add_argument('--tag', default='mac_cpu')
a = ap.parse_args()
import onnxruntime as ort
LM, RP = S.live()
OLD = dict(id='OLD', onnx=os.path.expanduser('~/work/holomed/rfdetr/export/seg-medium_1k_30ep_op16/inference_model.onnx'), res=432,
           classes=['forcep', 'forcep_stack', 'fork', 'retractor', 'scalpel', 'suction', 'tweezer'], conf=0.5)
_, _, bgr = S.truth()
ms = []
for i in a.ids:
    m = dict(OLD) if i == 'OLD' else dict(S.models([i])[0], classes=['instrument'], conf=S.TAU)
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    m['sess'] = ort.InferenceSession(m['onnx'], sess_options=so, providers=['CPUExecutionProvider'])
    m['iname'] = m['sess'].get_inputs()[0].name; m['onames'] = [o.name for o in m['sess'].get_outputs()]
    m['t'] = dict(pre=[], infer=[], post=[], total=[])
    ms.append(m)


def once(m, k, rec=True):
    S.set_post(RP, m['res'], m['classes'])
    t = time.perf_counter(); x = RP.preprocess(bgr[k]); t1 = time.perf_counter()
    o = dict(zip(m['onames'], m['sess'].run(None, {m['iname']: x}))); t2 = time.perf_counter()
    RP.postprocess(o['dets'], o['labels'], o['masks'], bgr[k].shape[:2], conf=m['conf']); t3 = time.perf_counter()
    if rec:
        for kk, v in (('pre', t1 - t), ('infer', t2 - t1), ('post', t3 - t2), ('total', t3 - t)):
            m['t'][kk].append(v)


for m in ms:
    once(m, S.FRAMES[0], rec=False)   # warm-up
la = [os.getloadavg()]
for r in range(a.reps):
    for m in ms:
        for k in S.FRAMES:
            once(m, k)
    la.append(os.getloadavg())
out = dict(ort=ort.__version__, threads=a.threads, reps=a.reps, frames=list(S.FRAMES), cpu='Apple M1 Max (10 cores), CPU EP',
           loadavg_1m=[round(v[0], 1) for v in la], models={})
for m in ms:
    out['models'][m['id']] = dict(res=m['res'], **{f'{kk}_ms_median': round(1000 * float(np.median(v)), 1) for kk, v in m['t'].items()},
                                  total_ms_min=round(1000 * float(np.min(m['t']['total'])), 1), n=len(m['t']['total']))
    print(m['id'], json.dumps(out['models'][m['id']]), flush=True)
print('loadavg_1m', out['loadavg_1m'])
json.dump(out, open(f'{S.SERVE}/smoke/bench_{a.tag}.json', 'w'), indent=1)
