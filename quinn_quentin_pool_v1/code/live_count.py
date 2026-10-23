#!/usr/bin/env python
"""live_count.py - the pool v1 counter (Quinn x3 + Quentin-last x3) on a live frame + stack mask(s), ONE CoLSR forward.

The reference path (infer_real.py field / CoLSR / token stages + real_v2's exact readout) fused in memory, same math:
  1. BGR frame -> 1920x1080 (cv2 INTER_AREA unless already 1080p); masks -> 1080p (nearest), > 0
  2. field: orient_field.compute_one in memory (Lab float channels, structure tensor sd 1 rho 5, encode, chroma_foreground);
     per stack the 6-channel 384 crop at the build_index ROI of its mask (== infer_real.field_stage, PNG round trips are
     lossless so they are skipped). Runs on a CPU thread while the GPU does step 3.
  3. ONE frozen CoLSR forward: build_tokens.TokExtractor + the cache_colsr_feats s4 (Swin stage 0) and encoder-memory hooks.
     fp32 with TF32 off; --precision fp16 = autocast on this forward only. From it:
       dets + s4/s8/s16 ROI crops, fp16 round trip, released_pca          (== infer_real.run_colsr_stage)
       top-128 frame queries + enc1/enc3/proj ROI crops with pca.npz      (== infer_real.run_token_stage)
       per-ROI top-96 queries (build_tokens.select_roi_tokens)            (== run_token_stage rq_k = 96)
  4. infer_real.qset_inputs (train_qset.QSetData, train=False) -> infer_real.run_qset for each of the 6 heads;
     readout = real_v2.expect(top-3)
  5. pool = mean of the 6 expectations; count = round(pool)

  ~/colsr/venv/bin/python live_count.py eval --out ~/colsr_count/out/parity_fp32 [--precision fp16] [--limit N]
      the 204 real_v2 subset frames (1080p PNGs) with the exact SAM masks -> rows.csv, summary.json
  ~/colsr/venv/bin/python live_count.py resize-check --src4k DIR --ref1080 DIR
"""
import argparse, csv, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOY = os.path.dirname(HERE)
sys.path.insert(0, HERE)
HEADS = [f'quinn_s{i}' for i in range(3)] + [f'quentin_last_s{i}' for i in range(3)]
SIZE = (1920, 1080)
SD, RHO = 1.0, 5.0           # the training field CLI (scripts/run_fields.sh)
DEF_CKPT = os.path.expanduser('~/colsr/CoLSR/results/checkpoint_model_only.pth')
DEF_PAPERS = os.path.expanduser('~/colsr')
RELEASED_SHA = 'eb242856a5175b9edd3d61faad1968e50b9dd77d4a306916fee1a0632a23991b'


def top3_str(top3, nd=2):
    return ' '.join(f'{c}:{q:.{nd}f}' for c, q in top3)


class LiveCounter:
    def __init__(self, ckpt=DEF_CKPT, papers=DEF_PAPERS, device='cuda:0', precision='fp32', deploy=DEPLOY, field_thread=True):
        os.environ['CF_PAPERS'] = papers          # read at import by build_tokens / cache_colsr_feats
        os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
        ckpt, deploy = os.path.abspath(ckpt), os.path.abspath(deploy)  # colsr_infer chdirs into the CoLSR repo
        import numpy as np, torch, cv2
        torch.backends.cudnn.allow_tf32 = False   # CoLSR fp32 everywhere (WORKLOG 15:05; H100 TF32 flipped 116/1811 counts)
        torch.backends.cuda.matmul.allow_tf32 = False
        import build_tokens as BT, cache_colsr_feats as CF, infer_real as IR, orient_field as OF, real_v2 as RV
        from build_field_cache import crop_cont, crop_nearest, S
        self.np, self.torch, self.cv2 = np, torch, cv2
        self.BT, self.CF, self.IR, self.OF, self.RV = BT, CF, IR, OF, RV
        self.crop_cont, self.crop_nearest, self.S = crop_cont, crop_nearest, S
        self.dev, self.fp16 = device, precision == 'fp16'
        assert precision in ('fp32', 'fp16')
        t0 = time.perf_counter()
        BT.set_fp32()
        self.ex = BT.TokExtractor(ckpt, device, os.path.join(deploy, 'out', '_tmp'))
        m = self.ex.model
        m.backbone[0].layers[0].register_forward_hook(self._h_s4)            # == cache_colsr_feats.Extractor._h_s4
        m.transformer.encoder.register_forward_hook(self._h_mem, with_kwargs=True)  # == Extractor._h_enc (memory)
        self.K = json.load(open(f'{deploy}/assets/released_tokens_meta.json'))['K']
        self.rq_k = json.load(open(f'{deploy}/assets/released_tokens_rq96_meta.json'))['K']
        self.pca_tok = BT.load_pca(f'{deploy}/assets/pca.npz', self.ex.device)
        z = np.load(f'{deploy}/assets/released_pca.npz')
        self.pca_rel = {k: (torch.from_numpy(z[f'{k}_mean']).float().to(self.ex.device),
                            torch.from_numpy(z[f'{k}_comp']).float().to(self.ex.device)) for k in ('s4', 's8', 's16')}
        self.heads = []
        for h in HEADS:
            R = IR.load_run(h, device, f'{deploy}/heads/{h}')
            assert R['kind'] == 'qset', (h, R['kind'])
            if R['args'].get('rq'):
                assert R['args']['rq'] == 'released_tokens_rq96', R['args']['rq']
            self.heads.append((h, R))
        self.load_s = round(time.perf_counter() - t0, 1)
        self.load_report = dict(missing=len(self.ex.load_report['missing']), unexpected=len(self.ex.load_report['unexpected']),
                                caption=self.ex.caption, K=self.K, rq_k=self.rq_k, precision=precision, load_s=self.load_s)
        self.pool = None
        if field_thread:
            from concurrent.futures import ThreadPoolExecutor
            self.pool = ThreadPoolExecutor(1)

    def _h_s4(self, mod, inp, out):
        x, H, W = out[0], out[1], out[2]  # (B, H*W, 128) pre-PatchMerging
        self.ex.cap['s4'] = x.view(x.shape[0], H, W, x.shape[-1]).permute(0, 3, 1, 2)

    def _h_mem(self, mod, args, kwargs, out):
        self.ex.cap['memory'] = out[0]

    # ------------------------------------------------------------------ stages
    def field_full(self, bgr):
        """orient_field.compute_one (rgb mode) + infer_real.field_stage's cont / fg arrays, in memory."""
        np, cv2, OF = self.np, self.cv2, self.OF
        t0 = time.perf_counter()
        lab8 = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lab = lab8.astype(np.float32)
        fg = OF.chroma_foreground(bgr)
        theta, coh, l1 = OF.field_of([lab[..., 0], lab[..., 1], lab[..., 2]], SD, RHO)
        enc = OF.encode(theta, coh, l1)                      # R,G,B = c2, s2, energy (== field_rgb.png read [..., ::-1])
        cont = np.dstack([enc.astype(np.float32), lab8[..., 0].astype(np.float32)])
        return cont, (fg * 255).astype(np.uint8), time.perf_counter() - t0

    def field_crop(self, cont, fg255, m, roi):
        np, S = self.np, self.S
        out = np.empty((6, S, S), np.uint8)
        c = self.crop_cont(cont, roi)
        out[[0, 1, 2, 4]] = np.clip(np.rint(c), 0, 255).astype(np.uint8).transpose(2, 0, 1)
        out[3] = self.crop_nearest(fg255, roi)
        out[5] = self.crop_nearest(m.astype(np.uint8) * 255, roi)
        return out

    def colsr(self, bgr, rois):
        """One frozen CoLSR forward -> (tz, cz) laid out like the token-cache / CoLSR-cache npz files infer_real reads."""
        np, torch, BT, CF = self.np, self.torch, self.BT, self.CF
        import torch.nn.functional as F
        from torchvision.ops import roi_align
        from PIL import Image
        tm = {}
        t0 = time.perf_counter()
        H, W = bgr.shape[:2]
        t, _ = self.ex.transform(Image.fromarray(np.ascontiguousarray(bgr[..., ::-1])), None)
        Hr, Wr = int(t.shape[1]), int(t.shape[2])
        tm['colsr_pre'] = time.perf_counter() - t0
        t1 = time.perf_counter()
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.fp16):
            maps, tok, T = self.ex.forward(t)
        torch.cuda.synchronize()
        tm['colsr_fwd'] = time.perf_counter() - t1
        t2 = time.perf_counter()
        with torch.no_grad():
            c = self.ex.cap
            ss, lsi = c['spatial_shapes'], c['level_start_index']
            cm = {'s4': c['s4']}
            for key, lvl in (('s8', 0), ('s16', 1)):
                h, w = int(ss[lvl, 0]), int(ss[lvl, 1]); s = int(lsi[lvl])
                cm[key] = c['memory'][:, s:s + h * w].reshape(1, h, w, -1).permute(0, 3, 1, 2)
            rois_t = torch.tensor(rois, dtype=torch.float32, device=self.ex.device)
            rois_res = rois_t * torch.tensor([Wr / W, Hr / H, Wr / W, Hr / H], device=self.ex.device)
            # dets: pred_boxes + max over caption tokens of sigmoid(pred_logits) (== Extractor.forward; tok holds both)
            cz = dict(dets=torch.cat([tok['boxes'][-1].float(), tok['score'][-1].float()[:, None]], 1).half().cpu().numpy())
            for k, g in (('s4', CF.G4), ('s8', CF.G8), ('s16', CF.G16)):  # == run_colsr_stage + compress_cache
                x = CF.crop_level(F, roi_align, cm[k].float(), CF.STRIDES[k], rois_res, g, Hr, Wr).half().float()
                zero = (x.abs().sum(1, keepdim=True) == 0)
                mean, comp = self.pca_rel[k]
                y = torch.einsum('kc,nchw->nkhw', comp, x - mean[None, :, None, None])
                cz[f'pca_{k}'] = y.masked_fill(zero, 0.0).half().cpu().numpy()
            tok = {k: (v.float() if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in tok.items()}
            maps = {k: v.float() for k, v in maps.items()}
            _, sel = BT.select_tokens(tok, self.K)
            cr = BT.pca_crops(maps, rois_res, Hr, Wr, self.pca_tok, BT.WRITE_KEYS)
            per = [BT.select_roi_tokens(tok, W, H, roi, self.rq_k) for roi in rois]
            rq = {k: np.stack([p[1][k] for p in per]) for k in BT.RQ_KEYS}
            rq['rq_n'] = np.array([p[0] for p in per], np.int32)
            tz = dict(**sel, **rq, **{k: v.cpu().numpy() for k, v in cr.items()})
        tm['colsr_post'] = time.perf_counter() - t2
        info = dict(resized=[Wr, Hr], T=T, n_det023=int((sel['q_score'][-1] > 0.23).sum()), n_in_roi=[int(x) for x in rq['rq_n']])
        return tz, cz, tm, info

    def count(self, bgr, masks, min_rings=0):
        """bgr HxWx3 uint8 (any size; INTER_AREA to 1080p), masks: list of HxW (frame size) arrays (> 0 = stack).
        min_rings > 0 (live grouping): a mask holding fewer CoLSR ring dets (score > 0.40, the released CoLSR-only
        threshold, centre inside the mask dilated 9 px) is not a stack and skips the heads (-> dict(skipped=True, rings)).
        -> dict(stacks=[per-stack readouts or None for an empty mask], t={stage: s}, info)."""
        np, cv2, IR = self.np, self.cv2, self.IR
        T0 = time.perf_counter(); tm = {}
        if bgr.shape[:2] != (SIZE[1], SIZE[0]):
            bgr = cv2.resize(bgr, SIZE, interpolation=cv2.INTER_AREA)
        ms = []
        for m in masks:
            m = np.asarray(m)
            if m.shape != (SIZE[1], SIZE[0]):
                m = cv2.resize(m.astype(np.uint8), SIZE, interpolation=cv2.INTER_NEAREST)
            ms.append((m > 0).astype(np.uint8))
        tm['resize'] = time.perf_counter() - T0
        live = [j for j, m in enumerate(ms) if m.sum() > 0]
        rb = {j: IR.roi_of(ms[j]) for j in live}
        rois = {j: rb[j][0] for j in live}
        fut = self.pool.submit(self.field_full, bgr) if self.pool else None
        out = dict(stacks=[None] * len(ms), t=tm, info={})
        if live:
            tz, cz, tc, info = self.colsr(bgr, [rois[j] for j in live])
            tm.update(tc); out['info'] = info
        t1 = time.perf_counter()
        cont, fg255, tf = fut.result() if fut else self.field_full(bgr)
        tm['field'] = tf; tm['field_wait'] = time.perf_counter() - t1
        H, W = SIZE[1], SIZE[0]
        t2 = time.perf_counter(); th = 0.0
        if live:
            d = cz['dets'].astype(np.float32)
            d = d[d[:, 4] > 0.40]
            u = np.clip((d[:, 0] * W).astype(int), 0, W - 1); v = np.clip((d[:, 1] * H).astype(int), 0, H - 1)
            k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            rings, ring_px = {}, {}
            side = np.maximum(d[:, 2] * W, d[:, 3] * H)  # ring box long side in 1080p px (CoLSR boxes are normalised)
            for j in live:  # dilate inside the mask bbox + 10 px only
                X0, Y0, X1, Y1 = rb[j][1]; X0, Y0, X1, Y1 = max(0, X0 - 10), max(0, Y0 - 10), min(W, X1 + 10), min(H, Y1 + 10)
                sel = np.flatnonzero((u >= X0) & (u < X1) & (v >= Y0) & (v < Y1))
                inm = cv2.dilate(ms[j][Y0:Y1, X0:X1], k9)[v[sel] - Y0, u[sel] - X0] > 0
                rings[j] = int(inm.sum())
                ring_px[j] = round(float(np.median(side[sel[inm]])), 1) if inm.any() else None
        for jj, j in enumerate(live):
            roi = rois[j]
            if min_rings and rings[j] < min_rings:
                out['stacks'][j] = dict(skipped=True, rings=rings[j], ring_px=ring_px[j], roi=[round(x, 2) for x in roi], area=int(ms[j].sum()))
                continue
            field = self.field_crop(cont, fg255, ms[j], roi)
            cache, heads = {}, []
            for name, R in self.heads:  # QSetData inputs depend only on the data options: Quinn x3 / Quentin x3 share them
                key = json.dumps(dict(rq=R['args'].get('rq'), qmax=R['args'].get('qmax'), o=self.IR_opts(R)), sort_keys=True)
                if key not in cache:
                    cache[key] = IR.qset_inputs(W, H, roi, tz, jj, cz, jj, field, R['args'])
                t3 = time.perf_counter()
                o = IR.run_qset(R, cache[key], self.dev)
                th += time.perf_counter() - t3
                heads.append(dict(head=name, top3=o['top3'], e=self.RV.expect(top3_str(o['top3'], 3)),
                                  e2=self.RV.expect(top3_str(o['top3'], 2)), cls=o['cls'], set=round(o['set'], 3),
                                  dsum=round(o['dsum'], 3), nq=o['nq']))
            pool = float(np.mean([h['e'] for h in heads])); pool2 = float(np.mean([h['e2'] for h in heads]))
            out['stacks'][j] = dict(pool=pool, pool2=pool2, count=int(round(pool)), heads=heads, rings=rings[j], ring_px=ring_px[j], roi=[round(x, 2) for x in roi],
                                    area=int(ms[j].sum()), mask_px_in_crop=int((field[5] > 0).sum()))
        tm['heads_gpu'] = th
        tm['heads_all'] = time.perf_counter() - t2
        tm['total'] = time.perf_counter() - T0
        return out

    def IR_opts(self, R):
        import train_qset as TQ
        return TQ.data_opts(R['args'], None)


# ====================================================================== eval (parity on the 204 real_v2 frames)
def cmd_eval(a):
    import numpy as np, cv2, torch
    L = [json.loads(l) for l in open(f'{a.data}/labels.jsonl')]
    fr = sorted(r['frame'] for r in L if r['subset_v2'])
    lab = {r['frame']: r for r in L}
    if a.limit:
        fr = fr[:a.limit]
    ex = {k: (np.load(f'{a.data}/exact/ids_s1920_{k}.npz')['ids'] == 1).astype(np.uint8) for k in ('0496', '0579', '0868')}
    os.makedirs(a.out, exist_ok=True)
    lc = LiveCounter(a.ckpt, a.papers, a.device, a.precision, field_thread=not a.no_thread)
    print('loaded', json.dumps(lc.load_report), flush=True)
    rows, times = [], []
    jl = open(f'{a.out}/rows.jsonl', 'w')
    for i, f in enumerate(fr):
        bgr = cv2.imread(f'{a.data}/frames1080/AccurateCountRaw_{f}.png', cv2.IMREAD_COLOR)
        m = (np.load(f'{a.masks}/{f}.npz')['ids'] > 0).astype(np.uint8) if a.masks else ex[lab[f]['poly_key']]
        r = lc.count(bgr, [m])
        s = r['stacks'][0]
        row = dict(frame=f, stack=lab[f]['stack'], truth=lab[f]['truth'], occluded=lab[f]['occluded'], pool2=round(s['pool2'], 4),
                   pool=round(s['pool'], 4), count=s['count'], roi_side=round(s['roi'][2] - s['roi'][0], 1),
                   **{f"top3_{h['head']}": top3_str(h['top3'], 2) for h in s['heads']},
                   **{f"set_{h['head']}": h['set'] for h in s['heads']}, **{f't_{k}': round(v, 4) for k, v in r['t'].items()})
        rows.append(row); times.append(r['t'])
        jl.write(json.dumps(dict(frame=f, **s, t=r['t'], info=r['info'])) + '\n'); jl.flush()
        if i < 3 or i % 20 == 0:
            print(f"{i:3d} {f} stack {row['stack']:2d} pool {row['pool2']:.3f} count {row['count']:2d} occ {row['occluded']} "
                  + ' '.join(f'{k} {v * 1000:.0f}' for k, v in r['t'].items()), flush=True)
    with open(f'{a.out}/rows.csv', 'w', newline='') as fh:
        w = csv.DictWriter(fh, list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    tt = {k: dict(median_ms=round(float(np.median([t[k] for t in times[3:] or times])) * 1000, 1),
                  p95_ms=round(float(np.percentile([t[k] for t in times[3:] or times], 95)) * 1000, 1)) for k in times[0]}
    S = dict(precision=a.precision, masks=a.masks or 'exact', n=len(rows), load=lc.load_report, timing_excl_first3=tt,
             peak_gpu_alloc_gb=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
             peak_gpu_reserved_gb=round(torch.cuda.max_memory_reserved() / 2 ** 30, 2),
             torch=torch.__version__, cudnn=torch.backends.cudnn.version(),
             tf32=dict(cudnn=torch.backends.cudnn.allow_tf32, matmul=torch.backends.cuda.matmul.allow_tf32))
    json.dump(S, open(f'{a.out}/summary.json', 'w'), indent=1)
    print(json.dumps(S, indent=1))


def cmd_resize_check(a):
    import numpy as np, cv2
    res = {}
    for p in sorted(os.listdir(a.src4k)):
        im = cv2.imread(os.path.join(a.src4k, p), cv2.IMREAD_COLOR)
        mine = cv2.resize(im, SIZE, interpolation=cv2.INTER_AREA)
        ref = cv2.imread(os.path.join(a.ref1080, p), cv2.IMREAD_COLOR)
        d = np.abs(mine.astype(np.int16) - ref.astype(np.int16))
        res[p] = dict(shape=list(im.shape), max_abs=int(d.max()), frac_diff=round(float((d > 0).mean()), 6))
    print(json.dumps(dict(cv2=cv2.__version__, frames=res), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['eval', 'resize-check'])
    ap.add_argument('--data', default=os.path.expanduser('~/colsr_count/data'))
    ap.add_argument('--out', default=os.path.expanduser('~/colsr_count/out/parity_fp32'))
    ap.add_argument('--ckpt', default=DEF_CKPT)
    ap.add_argument('--papers', default=DEF_PAPERS)
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--precision', default='fp32', choices=['fp32', 'fp16'])
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--masks', default='', help="per-frame stack masks <dir>/<frame>.npz ('ids' > 0, 1080p) instead of the exact masks")
    ap.add_argument('--no-thread', action='store_true', help='field on the main thread (no CPU/GPU overlap)')
    ap.add_argument('--src4k', default='')
    ap.add_argument('--ref1080', default='')
    a = ap.parse_args()
    for k in ('data', 'out', 'ckpt', 'papers', 'src4k', 'ref1080', 'masks'):
        if getattr(a, k):
            setattr(a, k, os.path.abspath(os.path.expanduser(getattr(a, k))))
    {'eval': cmd_eval, 'resize-check': cmd_resize_check}[a.cmd](a)


if __name__ == '__main__':
    main()
