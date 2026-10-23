#!/usr/bin/env python
"""metal_masks.py - RF-DETR mask models on onnxruntime's CoreML EP vs its CPU EP, on the real_v2 frames. Diagnostic.

  python mac/metal_masks.py --models seg7_432,t1s_all --ep coreml_nn [--limit N] [--out DIR]

For every frame and model: the CPU EP and the CoreML EP run the same preprocessed input, both outputs are decoded with the
model's own post-processing (the frozen rfdetr_post for seg7_432, modelzoo.OnnxMasker.decode for the segcls exports), the
instances are grouped into stacks with the live rule (live_masks.stack_components: all classes, >= 4000 px), and the
component overlapping the frame's stack region most is that frame's stack mask (live_masks 'autoall'). Reported: per-pixel
IoU of the CPU-EP vs CoreML-EP stack masks, component counts, raw-output differences and latency. Each EP's stack masks
are written to <out>/<model>/<ep>/<frame>.npz ('ids' uint8 1080p) so the counter can be run on both (metal_diag maskcount).

EPs (--ep, comma-separated):
  coreml_nn        CoreML EP, NeuralNetwork format, default compute units (CPU + GPU + Neural Engine). ORT 1.19.2's only
                   working CoreML mode on macOS 15: its MLProgram flag aborts the process (CoreML's MLE5 on-device compile
                   raises an uncaught NSException while the session is created)
  coreml_nn_cpu    the same, COREML_FLAG_USE_CPU_ONLY (sanity check)
  coreml_mlp_gpu   ORT >= 1.20 only: MLProgram, MLComputeUnits=CPUAndGPU, AllowLowPrecisionAccumulationOnGPU=0 (fp32 GPU)
  coreml_mlp_all   ORT >= 1.20 only: MLProgram, MLComputeUnits=ALL
No torch import: runs in any env with onnxruntime, opencv and numpy (e.g. a throwaway py3.11 env with a newer ORT).

Results (M1 Max, macOS 15, 2026-10-23; real_v2 frames, other jobs on the machine, so latency ratios only):
  ORT 1.19.2 (the app's), seg7_432, 3 frames: CPU EP 681 ms; coreml_nn 1477 ms (stack-mask IoU mean 0.990, min 0.984);
      coreml_nn_cpu 1784 ms (IoU 0.9999). Slower and not exact: no win.
  ORT 1.31.0 (py3.11 throwaway env), 5 frames per model; MLProgram did not abort:
      seg7_432     CPU EP  342 ms -> coreml_mlp_gpu   74 ms, IoU 1.0 / 1.0 (mean / min)
      t1s_all      CPU EP 1840 ms -> coreml_mlp_gpu  348 ms, IoU 0.9993 / 0.9973
      k1_r1296_L2  CPU EP 7051 ms -> coreml_mlp_gpu 1464 ms, IoU 0.9998 / 0.9993
      coreml_mlp_all (Neural Engine allowed) is no faster than _gpu. Each session compiles for 46-62 s (cache it with the
      EP's ModelCacheDirectory option). Component / instance counts matched the CPU EP on every frame.
  Not adoptable as is: onnxruntime >= 1.20 has no Python 3.9 wheels and the app is Python 3.9 (torch / transformers pins),
  so this needs the app on Python >= 3.10 plus a mask + count parity run. Worth it for the 864 / 1296 px segcls models.
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import macshim  # noqa: E402  (paths, sys.path to the frozen code; nothing heavy at import)
import modelzoo  # noqa: E402

EPS = {
    'coreml_nn': {},
    'coreml_nn_cpu': {'flags': 'COREML_FLAG_USE_CPU_ONLY'},
    'coreml_mlp_gpu': {'ModelFormat': 'MLProgram', 'MLComputeUnits': 'CPUAndGPU', 'AllowLowPrecisionAccumulationOnGPU': '0',
                       'RequireStaticInputShapes': '1'},
    'coreml_mlp_all': {'ModelFormat': 'MLProgram', 'MLComputeUnits': 'ALL', 'RequireStaticInputShapes': '1'},
}


def session(path, ep, threads=4, log_nodes=True):
    """-> (InferenceSession, create seconds). ep = 'cpu' or a key of EPS."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    if ep != 'cpu' and log_nodes:
        so.log_severity_level = 2                  # GetCapability's node count is a warning-level line
    prov = ['CPUExecutionProvider'] if ep == 'cpu' else [('CoreMLExecutionProvider', EPS[ep]), 'CPUExecutionProvider']
    t0 = time.perf_counter()
    s = ort.InferenceSession(path, sess_options=so, providers=prov)
    return s, time.perf_counter() - t0


class Model:
    """One mask model: preprocess / decode from the masker the app builds (modelzoo.build_masker), sessions per EP."""
    def __init__(self, e, threads=4):
        self.e = e
        self.m = modelzoo.build_masker(e, threads)
        self.legacy = e['kind'] == 'legacy'
        if self.legacy:
            import rfdetr_post as RP
            self.RP = RP

    def pre(self, bgr):
        return self.RP.preprocess(bgr) if self.legacy else self.m.preprocess(bgr)

    def post(self, o, hw):
        if self.legacy:
            return self.RP.postprocess(o['dets'], o['labels'], o['masks'], hw, conf=self.e['tau'])
        return self.m.decode(o['dets'], o['labels'], o['masks'], hw)


def run(sess, x):
    t0 = time.perf_counter()
    o = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, {sess.get_inputs()[0].name: x})))
    return o, time.perf_counter() - t0


def stack_mask(inst, region, group):
    import live_masks as LM
    comps = LM.stack_components(inst, group)
    best = max(comps, key=lambda c: int((c & region).sum()), default=None)
    return (best if best is not None and (best & region).sum() > 0 else np.zeros(region.shape, np.uint8)), len(comps)


def iou(a, b):
    a, b = a > 0, b > 0
    u = (a | b).sum()
    return 1.0 if u == 0 else float((a & b).sum() / u)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--models', default='seg7_432,t1s_all')
    ap.add_argument('--ep', default='coreml_nn')
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(macshim.OUT, 'metal', 'masks'))
    ap.add_argument('--no-save', action='store_true')
    a = ap.parse_args()
    import cv2, onnxruntime as ort
    import live_masks as LM
    D = macshim.DATA
    L = [json.loads(l) for l in open(f'{D}/labels.jsonl')]
    lab = {r['frame']: r for r in L}
    fr = sorted(r['frame'] for r in L if r['subset_v2'])[:a.limit or None]
    polys = json.load(open(f'{D}/polygons.json'))['frames']
    reg = {k: LM.region_mask(polys[k]['poly']) for k in ('0496', '0579', '0868')}
    entries = {e['id']: e for e in modelzoo.load_registry()[0]}
    summary = dict(ort=ort.__version__, eps={k: EPS[k] for k in a.ep.split(',')}, models={})
    for mid in a.models.split(','):
        e = entries[mid]
        M = Model(e, a.threads)
        group = list(e['group'])
        sess = {'cpu': session(e['path'], 'cpu', a.threads)}
        for ep in a.ep.split(','):
            sess[ep] = session(e['path'], ep, a.threads)
            print(f'{mid} {ep}: session {sess[ep][1]:.1f} s, providers {sess[ep][0].get_providers()}', flush=True)
        rows = []
        for i, f in enumerate(fr):
            bgr = cv2.imread(f'{D}/frames1080/AccurateCountRaw_{f}.png', cv2.IMREAD_COLOR)
            x = M.pre(bgr)
            region = reg[lab[f]['poly_key']]
            res = {}
            for ep, (s, _) in sess.items():
                o, dt = run(s, x)
                inst = M.post(o, bgr.shape[:2])
                sm, nc = stack_mask(inst, region, group)
                res[ep] = dict(o=o, t=dt, inst=inst, sm=sm, nc=nc)
                if not a.no_save:
                    d = f'{a.out}/{mid}/{ep}'
                    os.makedirs(d, exist_ok=True)
                    np.savez_compressed(f'{d}/{f}.npz', ids=sm.astype(np.uint8))
            row = dict(frame=f, stack=lab[f]['stack'], occluded=lab[f]['occluded'], t_cpu=round(res['cpu']['t'], 4),
                       n_inst_cpu=len(res['cpu']['inst']), n_comp_cpu=res['cpu']['nc'])
            for ep in sess:
                if ep == 'cpu':
                    continue
                r, c = res[ep], res['cpu']
                row.update({f'{ep}_t': round(r['t'], 4), f'{ep}_iou': round(iou(r['sm'], c['sm']), 5),
                            f'{ep}_n_inst': len(r['inst']), f'{ep}_n_comp': r['nc'],
                            f'{ep}_area_d': int(r['sm'].sum()) - int(c['sm'].sum()),
                            **{f'{ep}_maxd_{k}': float(np.abs(r['o'][k].astype(np.float64) - c['o'][k]).max()) for k in ('dets', 'labels', 'masks')}})
            rows.append(row)
            if i < 3 or i % 25 == 0:
                print(mid, i, f, json.dumps({k: v for k, v in row.items() if k.endswith(('_iou', '_t', 'n_comp', 'n_inst', 'area_d', 't_cpu'))}), flush=True)
        os.makedirs(f'{a.out}/{mid}', exist_ok=True)
        with open(f'{a.out}/{mid}/rows_{a.ep.replace(",", "+")}.jsonl', 'w') as fh:
            for r in rows:
                fh.write(json.dumps(r) + '\n')
        S = dict(n=len(rows), cpu_ms=round(float(np.median([r['t_cpu'] for r in rows[2:] or rows])) * 1000, 1))
        for ep in sess:
            if ep == 'cpu':
                continue
            ious = np.array([r[f'{ep}_iou'] for r in rows])
            S[ep] = dict(session_s=round(sess[ep][1], 1), ms=round(float(np.median([r[f'{ep}_t'] for r in rows[2:] or rows])) * 1000, 1),
                         iou_mean=round(float(ious.mean()), 5), iou_min=round(float(ious.min()), 5),
                         frames_iou_lt_0999=int((ious < 0.999).sum()), frames_iou_lt_099=int((ious < 0.99).sum()),
                         frames_iou_lt_095=int((ious < 0.95).sum()),
                         comp_count_diff=int(sum(r[f'{ep}_n_comp'] != r['n_comp_cpu'] for r in rows)),
                         inst_count_diff=int(sum(r[f'{ep}_n_inst'] != r['n_inst_cpu'] for r in rows)),
                         maxd_labels=round(max(r[f'{ep}_maxd_labels'] for r in rows), 4),
                         maxd_masks=round(max(r[f'{ep}_maxd_masks'] for r in rows), 4),
                         maxd_dets=round(max(r[f'{ep}_maxd_dets'] for r in rows), 5))
        summary['models'][mid] = S
        print(mid, json.dumps(S, indent=1), flush=True)
    os.makedirs(a.out, exist_ok=True)
    json.dump(summary, open(f'{a.out}/summary_{a.ep.replace(",", "+")}_{a.models.replace(",", "+")}.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
