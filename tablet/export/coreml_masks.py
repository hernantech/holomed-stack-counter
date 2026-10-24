#!/usr/bin/env python
"""coreml_masks.py - RF-DETR seg-medium (seg7_432, the live masker) on onnxruntime's Core ML EP (MLProgram, fp32 GPU) vs its
CPU EP, on the real_v2 smoke frames. Same preprocessed input, the frozen rfdetr_post decode, live_masks.stack_components.

  python coreml_masks.py [--limit 3] [--units CPUAndGPU|CPUOnly|ALL] [--out DIR]

Reports per frame: instance count / classes, per-instance mask IoU (instances paired by rank), union IoU, stack-component
count and largest-component IoU, latency. Run it in a py>=3.10 env with onnxruntime >= 1.20 (here: ort-coreml, ORT 1.31)
under build/heavy.sh; stderr carries ORT's GetCapability line (nodes / partitions taken by Core ML).
No torch import.
"""
import argparse, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(os.path.dirname(HERE))


def deploy_root():
    d = os.environ.get('HOLOMED_DEPLOY')
    if d:
        return os.path.abspath(d)
    need = ('colsr/CoLSR/main.py', 'colsr/CoLSR/checkpoints/bert-base-uncased', 'colsr/weights/colsr_released_model_only.pth',
            'data/real_v2/frames1080')   # code + the untracked weights / frames (a fresh worktree has only the code)
    if all(os.path.exists(os.path.join(WT, n)) for n in need):
        return WT
    common = subprocess.check_output(['git', '-C', WT, 'rev-parse', '--git-common-dir'], text=True).strip()
    return os.path.dirname(os.path.abspath(os.path.join(WT, common)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=3)
    ap.add_argument('--units', default='CPUAndGPU', choices=['CPUAndGPU', 'CPUOnly', 'ALL'])
    ap.add_argument('--out', default=os.path.join(WT, 'out', 'tablet_export'))
    a = ap.parse_args()
    D = deploy_root()
    sys.path.insert(0, os.path.join(D, 'quinn_quentin_pool_v1', 'code'))
    import numpy as np, cv2, onnxruntime as ort
    import live_masks as LM
    onnx = os.path.join(D, 'top_model_serving', 'onnx', '0_seg7_432', 'seg-medium_1k_30ep_op16.onnx')
    data = os.path.join(D, 'data', 'real_v2')
    L = [json.loads(x) for x in open(f'{data}/labels.jsonl')]
    frames = sorted(r['frame'] for r in L if r['subset_v2'])[:a.limit]
    cache = os.path.join(a.out, 'ort_coreml_cache')
    os.makedirs(cache, exist_ok=True)

    cpu = LM.RfdetrMasker(onnx, threads=int(os.environ.get('OMP_NUM_THREADS', '4')))   # CPU EP (no CUDA here)
    so = ort.SessionOptions()
    so.intra_op_num_threads = int(os.environ.get('OMP_NUM_THREADS', '4'))
    so.log_severity_level = 1
    opts = {'ModelFormat': 'MLProgram', 'MLComputeUnits': a.units, 'AllowLowPrecisionAccumulationOnGPU': '0',
            'RequireStaticInputShapes': '1', 'ModelCacheDirectory': cache}
    t0 = time.perf_counter()
    sess = ort.InferenceSession(onnx, sess_options=so, providers=[('CoreMLExecutionProvider', opts), 'CPUExecutionProvider'])
    create_s = time.perf_counter() - t0
    cml = LM.RfdetrMasker.__new__(LM.RfdetrMasker)
    cml.RP, cml.conf, cml.sess = cpu.RP, cpu.conf, sess
    cml.iname, cml.onames, cml.providers = cpu.iname, cpu.onames, sess.get_providers()

    def iou(x, y):
        u = np.logical_or(x, y).sum()
        return 1.0 if u == 0 else float(np.logical_and(x, y).sum() / u)

    rows = []
    for f in frames:
        bgr = cv2.imread(f'{data}/frames1080/AccurateCountRaw_{f}.png', cv2.IMREAD_COLOR)
        r = {}
        for name, mk in (('cpu', cpu), ('coreml', cml)):
            mk(bgr)                                   # warm (first call per session pays the Core ML load)
            ts = []
            for _ in range(2):
                inst, t = mk(bgr)
                ts.append(t['rf_infer'])
            r[name] = (inst, float(np.median(ts)))
        ia, ib = r['cpu'][0], r['coreml'][0]
        ma = [d['mask'] > 0 for d in ia if d['mask'] is not None]
        mb = [d['mask'] > 0 for d in ib if d['mask'] is not None]
        ua = np.any(ma, 0) if ma else np.zeros(bgr.shape[:2], bool)
        ub = np.any(mb, 0) if mb else np.zeros(bgr.shape[:2], bool)
        ca, cb = LM.stack_components(ia, LM.ALL), LM.stack_components(ib, LM.ALL)
        row = dict(frame=f, n_inst=[len(ia), len(ib)], classes_same=[d['name'] for d in ia] == [d['name'] for d in ib],
                   inst_iou_min=round(min([iou(x, y) for x, y in zip(ma, mb)] or [1.0]), 5), union_iou=round(iou(ua, ub), 5),
                   n_comp=[len(ca), len(cb)], comp0_iou=round(iou(ca[0] > 0, cb[0] > 0), 5) if ca and cb else None,
                   max_d_score=round(max([abs(float(x['score']) - float(y['score'])) for x, y in zip(ia, ib)] or [0.0]), 5),
                   cpu_ms=round(r['cpu'][1] * 1000, 1), coreml_ms=round(r['coreml'][1] * 1000, 1))
        rows.append(row)
        print(json.dumps(row), flush=True)
    S = dict(ort=ort.__version__, opts={k: v for k, v in opts.items() if k != 'ModelCacheDirectory'}, providers=sess.get_providers(),
             session_create_s=round(create_s, 1), n=len(rows),
             all_counts_same=all(x['n_inst'][0] == x['n_inst'][1] and x['n_comp'][0] == x['n_comp'][1] for x in rows),
             min_union_iou=min(x['union_iou'] for x in rows), min_comp0_iou=min((x['comp0_iou'] for x in rows if x['comp0_iou'] is not None), default=None),
             note='latency is contended unless stated; rf_infer only (pre/post excluded)')
    json.dump(dict(summary=S, rows=rows), open(os.path.join(HERE, f'masks_{a.units}.json'), 'w'), indent=1)
    print(json.dumps(S))


if __name__ == '__main__':
    main()
