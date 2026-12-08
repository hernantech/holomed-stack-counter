#!/usr/bin/env python
"""Multi-layer token cache of the frozen RELEASED CoLSR (text-only prompt, cache_colsr_feats.py preprocessing).

Full local indexing: frame-indexed files have len(index/frames.jsonl) rows, row-indexed files len(index/stacks.jsonl)
rows; c2k-train frames/rows (and frames whose image is not present) stay zero, frame_valid / row_valid = 0.

Per frame (top K queries by final-layer score = max over caption tokens of sigmoid(logits), the dets.f16 rule):
  q_idx      (N,K)        int16   query index into the 900 decoder queries (sorted by final score, desc)
  q_hs       (N,6,K,256)  f16     decoder hs per layer (after the decoder norm = what class/bbox heads read)
  q_ref      (N,7,K,4)    f32     decoder reference boxes (cxcywh, norm.): [l] = input reference of layer l, [6] = final
  q_box      (N,6,K,4)    f32     per-layer predicted boxes (bbox_embed(hs_l) + inv_sig(ref_l)); [5] == pred_boxes
  q_score    (N,6,K)      f32     per-layer score, max over caption tokens (dets rule)
  q_score_lab(N,6,K)      f32     per-layer score, max over label tokens only (between [CLS] and the first '.')
  q_tok      (N,K,T)      f16     final-layer sigmoid per caption token
  q_mem_idx  (N,K)        int32   flat encoder-memory index of the query's two-stage proposal (level via spatial_shapes)
  q_enc_hs   (N,K,256)    f16     selected encoder token (enc_output_norm(enc_output(memory)) at q_mem_idx)
  q_enc_box  (N,K,4)      f32     two-stage proposal box (ref_enc, sigmoid) ; q_enc_score (N,K) f32 its score
  text_mem   (N,T,256)    f16     encoder output text tokens (image-conditioned), what the decoder cross-attends
  frame_shape(N,6)        int16   W, H (original), Wr, Hr (resized), s8 h, w  (s16 = ceil halves)
Per stack row (cache/released ROI + crop_level conventions, fp16-rounded then PCA, out-of-image cells stay 0):
  enc1_s8 / enc3_s8 (M,64,48,48), enc1_s16 / enc3_s16 (M,96,24,24)  encoder memory after layers 1 / 3 (0-based)
  proj_s8 (M,64,48,48), proj_s16 (M,96,24,24)  Swin stage outputs after input_proj[0/1] (pre-encoder)
  layer 5 is NOT written: it equals cache/released_pca s8/s16 (same PCA, verified on every row by this script).
PCA per (layer, level): compress_cache.py logic on --fit-rows random valid rows (rng 0), valid cells only.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.ops import roi_align

WORK = os.path.expanduser(os.environ.get('HOLOMED_WORK', '~/holomed'))
ROOT = os.environ.get('CF_ROOT', os.path.join(WORK, 'colsr_fusion'))
PAPERS = os.environ.get('CF_PAPERS', os.path.join(WORK, 'papers'))
sys.path.insert(0, f'{ROOT}/scripts')
from cache_colsr_feats import crop_level  # noqa: E402

CFG = 'config/cfg_surgcount_vit_b.py'
DATASETS = 'config/datasets_surgcount.json'
NL, NQ, D = 6, 900, 256
LV = {'s8': (8, 48, 64), 's16': (16, 24, 96)}  # stride, grid, K
ENC_LAYERS = (1, 3, 5)
CROP_KEYS = [f'{src}_{lv}' for src in ('enc1', 'enc3', 'enc5', 'proj') for lv in LV]
WRITE_KEYS = [k for k in CROP_KEYS if not k.startswith('enc5')]


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


class TokExtractor:
    def __init__(self, ckpt, device, out_dir):
        sys.path.insert(0, PAPERS)
        import colsr_infer as CI  # chdirs into the CoLSR repo
        from util.misc import nested_tensor_from_tensor_list
        self.nt = nested_tensor_from_tensor_list
        self.args = CI.build_args(CFG, DATASETS, ckpt, out_dir)
        self.device = torch.device(device)
        model, _c, _p = CI.build_model_main(self.args)
        sd = CI.clean_state_dict(torch.load(ckpt, map_location='cpu')['model'])
        res = model.load_state_dict(sd, strict=False)
        self.load_report = dict(missing=list(res.missing_keys), unexpected=list(res.unexpected_keys))
        del sd
        self.model = model.to(self.device).eval()
        self.transform = CI.build_transform(self.args)
        self.caption = self.args.val_label_list[0] + ' .'
        assert model.aux_loss, 'per-layer logits come from aux_outputs'
        self.cap = {}
        enc = model.transformer.encoder
        for i in ENC_LAYERS:
            enc.layers[i].register_forward_hook(self._mk(f'enc{i}'))
        for i in (0, 1):
            model.input_proj[i].register_forward_hook(self._mk(f'proj{i}'))
        enc.register_forward_hook(self._h_enc, with_kwargs=True)
        model.transformer.register_forward_hook(self._h_tr)
        model.transformer.enc_out_class_embed.register_forward_hook(self._h_enccls)

    def _mk(self, key):
        def h(mod, inp, out):
            self.cap[key] = out
        return h

    def _h_enc(self, mod, args, kwargs, out):
        self.cap['memory_text'] = out[1]
        self.cap['spatial_shapes'] = kwargs['spatial_shapes']
        self.cap['level_start_index'] = kwargs['level_start_index']

    def _h_tr(self, mod, inp, out):
        self.cap['hs'], self.cap['refs'], self.cap['hs_enc'], self.cap['ref_enc'] = out[0], out[1], out[2], out[3]

    def _h_enccls(self, mod, inp, out):
        if out.shape[1] > NQ:  # first call = unselected memory logits (the second call is the 900 interm queries)
            self.cap['enc_cls_unsel'] = out

    @torch.no_grad()
    def forward(self, tensor):
        self.cap = {}
        samples = self.nt([tensor.to(self.device, non_blocking=True)])
        assert not samples.mask.any()
        ex = [torch.tensor([]).to(self.device)]
        lab = [torch.tensor([0]).to(self.device)]
        out = self.model(samples, ex, lab, captions=[self.caption])
        c = self.cap
        ss, lsi = c['spatial_shapes'], c['level_start_index']
        maps = {}
        for key, lvl in (('s8', 0), ('s16', 1)):
            h, w = int(ss[lvl, 0]), int(ss[lvl, 1]); s = int(lsi[lvl])
            for i in ENC_LAYERS:
                maps[f'enc{i}_{key}'] = c[f'enc{i}'][:, s:s + h * w].reshape(1, h, w, -1).permute(0, 3, 1, 2)
            maps[f'proj_{key}'] = c[f'proj{lvl}']
            assert tuple(c[f'proj{lvl}'].shape[-2:]) == (h, w)
        logits = torch.stack([a['pred_logits'][0] for a in out['aux_outputs']] + [out['pred_logits'][0]]).sigmoid()
        boxes = torch.stack([a['pred_boxes'][0] for a in out['aux_outputs']] + [out['pred_boxes'][0]])
        ids = out['token']['input_ids'][0].tolist()
        T = len(ids)
        end = ids.index(1012) if 1012 in ids else T - 1
        score = logits.max(-1).values  # (6, 900); padding tokens are -inf -> 0
        score_lab = logits[:, :, 1:end].max(-1).values
        enc_logit = c['enc_cls_unsel'][0].max(-1).values  # (sum_hw,)
        mem_idx = torch.topk(enc_logit, NQ).indices  # == transformer.topk_proposals
        interm = out['interm_outputs']
        tok = dict(hs=torch.stack([h[0] for h in c['hs']]), refs=torch.stack([r[0] for r in c['refs']]),
                   boxes=boxes, score=score, score_lab=score_lab, tok=logits[-1, :, :T],
                   mem_idx=mem_idx, enc_hs=c['hs_enc'][-1][0], enc_box=c['ref_enc'][-1][0],
                   enc_score=interm['pred_logits'][0].sigmoid().max(-1).values,
                   text_mem=c['memory_text'][0], ss=ss)
        return maps, tok, T


def crops_for(maps, rois_res, Hr, Wr, keys):
    out = {}
    for k in keys:
        lv = k.split('_')[1]
        stride, g, _ = LV[lv]
        out[k] = crop_level(F, roi_align, maps[k].float(), stride, rois_res, g, Hr, Wr).half().float()
    return out


def select_tokens(tok, K):
    """Top-K queries by final-layer score -> (idx, per-frame numpy arrays keyed like the q_* / text_mem cache files)."""
    idx = torch.topk(tok['score'][-1], K).indices
    g = lambda x: x.cpu().numpy()  # noqa: E731
    return idx, dict(q_idx=g(idx).astype(np.int16), q_hs=g(tok['hs'][:, idx]).astype(np.float16), q_ref=g(tok['refs'][:, idx]),
                     q_box=g(tok['boxes'][:, idx]), q_score=g(tok['score'][:, idx]), q_score_lab=g(tok['score_lab'][:, idx]),
                     q_tok=g(tok['tok'][idx]).astype(np.float16), q_mem_idx=g(tok['mem_idx'][idx]).astype(np.int32),
                     q_enc_hs=g(tok['enc_hs'][idx]).astype(np.float16), q_enc_box=g(tok['enc_box'][idx]),
                     q_enc_score=g(tok['enc_score'][idx]), text_mem=g(tok['text_mem']).astype(np.float16))


def pca_crops(maps, rois_res, Hr, Wr, pca, keys):
    """crop_level at the ROIs, fp16 round trip, PCA (compress_cache.py rule: all-zero cells stay 0) -> {key: fp16 (n,K,g,g)}."""
    out = {}
    for k, x in crops_for(maps, rois_res, Hr, Wr, keys).items():
        mean, comp = pca[k]
        zero = (x.abs().sum(1, keepdim=True) == 0)
        out[k] = torch.einsum('kc,nchw->nkhw', comp, x - mean[None, :, None, None]).masked_fill(zero, 0.0).half()
    return out


RQ_KEYS = ('rq_idx', 'rq_hs', 'rq_ref', 'rq_box', 'rq_score', 'rq_score_lab', 'rq_tok', 'rq_mem_idx', 'rq_enc_hs',
           'rq_enc_box', 'rq_enc_score')


def select_roi_tokens(tok, W, H, roi, K):
    """Per-ROI query selection (codex: ROI first, then the budget): queries whose final box centre lies in the ROI,
    sorted by final score, first K -> (n_in_roi, arrays keyed rq_* padded with zeros to K)."""
    b = tok['boxes'][-1]
    cx, cy = b[:, 0] * W, b[:, 1] * H
    x0, y0, x1, y1 = roi
    inr = ((cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)).nonzero()[:, 0]
    idx = inr[tok['score'][-1][inr].argsort(descending=True)][:K]
    m = len(idx)
    g = lambda x: x.cpu().numpy()  # noqa: E731
    sel = dict(rq_idx=g(idx).astype(np.int16), rq_hs=g(tok['hs'][:, idx]).astype(np.float16), rq_ref=g(tok['refs'][:, idx]),
               rq_box=g(tok['boxes'][:, idx]), rq_score=g(tok['score'][:, idx]), rq_score_lab=g(tok['score_lab'][:, idx]),
               rq_tok=g(tok['tok'][idx]).astype(np.float16), rq_mem_idx=g(tok['mem_idx'][idx]).astype(np.int32),
               rq_enc_hs=g(tok['enc_hs'][idx]).astype(np.float16), rq_enc_box=g(tok['enc_box'][idx]),
               rq_enc_score=g(tok['enc_score'][idx]))
    out = {}
    for k, v in sel.items():  # pad the query axis (axis 1 for per-layer arrays, else 0) to K
        ax = 1 if v.ndim >= 2 and k in ('rq_hs', 'rq_ref', 'rq_box', 'rq_score', 'rq_score_lab') else 0
        shp = list(v.shape)
        shp[ax] = K
        z = np.zeros(shp, v.dtype)
        sl = [slice(None)] * v.ndim
        sl[ax] = slice(0, m)
        z[tuple(sl)] = v
        out[k] = z
    return len(inr), out


def run_per_roi(a, frames, stacks):
    """--per-roi K: rows-only build (no crops / PCA) of per-ROI top-K queries -> <out>/rq_*.{i16,f16,f32,i32} + rq_n."""
    N, M, K = len(frames), len(stacks), a.per_roi
    has_img = lambda f: os.path.exists(os.path.join(ROOT, f['rgb']))  # noqa: E731
    fvalid = np.array([not (f['dataset'] == 'c2k' and f['split'] == 'train') and has_img(f) for f in frames])
    todo = [i for i in range(N) if fvalid[i]]
    if a.max_frames:
        todo = todo[:a.max_frames]
        fvalid[:] = False
        fvalid[todo] = True
    by_frame = {}
    for r, st in enumerate(stacks):
        if fvalid[st['frame_idx']]:
            by_frame.setdefault(st['frame_idx'], []).append(r)
    os.makedirs(a.out, exist_ok=True)
    set_fp32()
    ex = TokExtractor(a.ckpt, a.device, a.out)
    from PIL import Image
    files, mm = {}, {}

    def mk(name, dtype, shape):
        p = f'{a.out}/{name}'
        with open(p, 'wb') as f:
            f.truncate(int(np.prod(shape)) * np.dtype(dtype).itemsize)
        files[name] = dict(dtype=np.dtype(dtype).name, shape=list(shape))
        return np.memmap(p, dtype, 'r+', shape=shape)

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(todo)

        def __getitem__(self, i):
            fi = todo[i]
            torch.set_num_threads(1)
            img = Image.open(os.path.join(ROOT, frames[fi]['rgb'])).convert('RGB')
            W, H = img.size
            t, _ = ex.transform(img, None)
            return fi, t, W, H
    dl = torch.utils.data.DataLoader(DS(), batch_size=None, shuffle=False, num_workers=a.workers, prefetch_factor=4 if a.workers else None)
    ext = {'int16': 'i16', 'float16': 'f16', 'float32': 'f32', 'int32': 'i32'}
    t0, n, hist = time.time(), 0, []
    for fi, t, W, H in dl:
        _, tok, T = ex.forward(t)
        for r in by_frame.get(fi, []):
            nin, arr = select_roi_tokens(tok, W, H, stacks[r]['roi'], K)
            if not mm:
                for k, v in arr.items():
                    mm[k] = mk(f'{k}.{ext[v.dtype.name]}', v.dtype, (M,) + v.shape)
                mm['rq_n'] = mk('rq_n.i16', np.int16, (M,))
            for k, v in arr.items():
                mm[k][r] = v
            mm['rq_n'][r] = min(nin, 32767)
            hist.append(nin)
        n += 1
        if n % 200 == 0:
            print(f'  {n}/{len(todo)} frames {(time.time() - t0) / n:.3f} s/frame', flush=True)
    for v in mm.values():
        v.flush()
    rv = mk('row_valid.u8', np.uint8, (M,))
    rv[:] = np.array([bool(fvalid[s['frame_idx']]) for s in stacks], np.uint8)
    rv.flush()
    h = np.array(hist)
    meta = dict(created=time.strftime('%Y-%m-%d %H:%M:%S'), ckpt=a.ckpt, caption=ex.caption, K=K, n_rows=M, n_frames=N,
                n_valid_rows=int(rv.sum()), files=files, tf32_convs=False,
                rule='per stack row: queries whose final box centre lies in the ROI, sorted by final score (dets.f16 rule), '
                     'first K; rq_n = number in the ROI before the cap; arrays zero-padded to K (QSetData uses min(rq_n, K, qmax))',
                n_in_roi=dict(mean=float(h.mean()), p50=float(np.median(h)), p90=float(np.percentile(h, 90)), max=int(h.max()),
                              frac_gt_K=float((h > K).mean())),
                timing=dict(total_s=round(time.time() - t0, 1), per_frame_s=round((time.time() - t0) / max(n, 1), 4)))
    json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1)
    open(f'{a.out}/DONE', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    print(f"DONE per-ROI K={K}: {n} frames, {len(h)} rows in {time.time() - t0:.0f}s; in-ROI n mean {h.mean():.1f} "
          f"p90 {np.percentile(h, 90):.0f} max {h.max()} (> K: {(h > K).mean():.3f})", flush=True)


def load_pca(path, dev):
    z = np.load(path)
    keys = sorted({k.rsplit('_', 1)[0] for k in z.files})
    return {k: (torch.from_numpy(z[f'{k}_mean']).float().to(dev), torch.from_numpy(z[f'{k}_comp']).float().to(dev)) for k in keys}


def set_fp32():
    """CoLSR runs in fp32 everywhere (H100 cuDNN TF32 convs drift the features ~20x and flip counts, WORKLOG 15:05)."""
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', default=f'{ROOT}/cache/released_tokens')
    ap.add_argument('--verify-pca', default=f'{ROOT}/cache/released_pca', help='released_pca dir (full or bundle_v1 subset)')
    ap.add_argument('--K', type=int, default=128)
    ap.add_argument('--fit-rows', type=int, default=600)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--threads', type=int, default=2)
    ap.add_argument('--max-frames', type=int, default=0, help='smoke: only the first N valid frames (fit rows among them)')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--per-roi', type=int, default=0, help='rows-only build of per-ROI top-K queries into --out (no crops)')
    a = ap.parse_args()
    if a.per_roi:
        torch.set_num_threads(a.threads)
        return run_per_roi(a, load_jsonl(f'{ROOT}/index/frames.jsonl'), load_jsonl(f'{ROOT}/index/stacks.jsonl'))
    torch.set_num_threads(a.threads)
    tf32 = os.environ.get('CF_TF32', '0') != '0'  # default fp32; CF_TF32=1 = torch's default cuDNN TF32 convs (A/B only)
    set_fp32()
    torch.backends.cudnn.allow_tf32 = tf32
    t_all = time.time()
    frames = load_jsonl(f'{ROOT}/index/frames.jsonl')
    stacks = load_jsonl(f'{ROOT}/index/stacks.jsonl')
    N, M, K = len(frames), len(stacks), a.K
    has_img = lambda f: os.path.exists(os.path.join(ROOT, f['rgb']))  # noqa: E731
    fvalid = np.array([not (f['dataset'] == 'c2k' and f['split'] == 'train') and has_img(f) for f in frames])
    todo = [i for i in range(N) if fvalid[i]]
    if a.max_frames:
        todo = todo[:a.max_frames]
        fvalid[:] = False; fvalid[todo] = True
    rvalid = np.array([bool(fvalid[s['frame_idx']]) for s in stacks])
    by_frame = {}
    for r, s in enumerate(stacks):
        if rvalid[r]:
            by_frame.setdefault(s['frame_idx'], []).append(r)
    vrows = np.flatnonzero(rvalid)
    fit = np.sort(np.random.default_rng(0).choice(vrows, min(a.fit_rows, len(vrows)), replace=False))
    fit_set = set(fit.tolist())
    fit_frames = sorted({stacks[r]['frame_idx'] for r in fit})
    os.makedirs(a.out, exist_ok=True)
    print(f'frames {N} (valid {len(todo)}), rows {M} (valid {len(vrows)}), K {K}, fit rows {len(fit)} '
          f'from {len(fit_frames)} frames -> {a.out}', flush=True)

    ex = TokExtractor(a.ckpt, a.device, a.out)
    dev = ex.device
    print(f'model: missing {len(ex.load_report["missing"])} unexpected {len(ex.load_report["unexpected"])} '
          f'caption {ex.caption!r}', flush=True)
    from PIL import Image

    class DS(torch.utils.data.Dataset):
        def __init__(self, ids):
            self.ids = ids

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, i):
            fi = self.ids[i]
            torch.set_num_threads(1)
            img = Image.open(os.path.join(ROOT, frames[fi]['rgb'])).convert('RGB')
            W, H = img.size
            t, _ = ex.transform(img, None)
            return fi, t, W, H

    def loader(ids):
        return torch.utils.data.DataLoader(DS(ids), batch_size=None, shuffle=False, num_workers=a.workers,
                                           prefetch_factor=4 if a.workers else None)

    def rois_of(rows, W, H, Hr, Wr):
        rois = torch.tensor([stacks[r]['roi'] for r in rows], dtype=torch.float32, device=dev)
        sx, sy = Wr / W, Hr / H
        return rois * torch.tensor([sx, sy, sx, sy], device=dev)

    # ------------------------------------------------------------------ pass 1: PCA fit (enc1, enc3, proj)
    fit_keys = WRITE_KEYS
    cov = {k: torch.zeros(D, D, dtype=torch.float64, device=dev) for k in fit_keys}
    ssum = {k: torch.zeros(D, dtype=torch.float64, device=dev) for k in fit_keys}
    cnt = {k: 0 for k in fit_keys}
    t1 = time.time()
    for fi, t, W, H in loader(fit_frames):
        rows = [r for r in by_frame[fi] if r in fit_set]
        maps, _, _ = ex.forward(t)
        Hr, Wr = int(t.shape[1]), int(t.shape[2])
        cr = crops_for(maps, rois_of(rows, W, H, Hr, Wr), Hr, Wr, fit_keys)
        for k, x in cr.items():
            x = x.permute(0, 2, 3, 1).reshape(-1, 256)
            x = x[x.abs().sum(1) > 0].double()
            cov[k] += x.T @ x; ssum[k] += x.sum(0); cnt[k] += len(x)
    pca, expl = {}, {}
    for k in fit_keys:
        Kk = LV[k.split('_')[1]][2]
        mean = ssum[k] / cnt[k]
        cv = cov[k] / cnt[k] - torch.outer(mean, mean)
        ev, evec = torch.linalg.eigh(cv)
        ev, evec = ev.flip(0), evec.flip(1)
        pca[k] = (mean.float(), evec[:, :Kk].T.float().contiguous())
        expl[k] = float(ev[:Kk].sum() / ev.sum())
    zp = np.load(f'{a.verify_pca}/pca.npz')
    for lv in LV:
        pca[f'enc5_{lv}'] = (torch.from_numpy(zp[f'{lv}_mean']).float().to(dev), torch.from_numpy(zp[f'{lv}_comp']).float().to(dev))
    np.savez(f'{a.out}/pca.npz', **{f'{k}_{n}': v.cpu().numpy() for k, (m, c) in pca.items() for n, v in (('mean', m), ('comp', c))})
    t_fit = time.time() - t1
    print(f'pass 1 (PCA fit, {len(fit_frames)} frames) {t_fit:.0f}s; explained ' +
          ', '.join(f'{k} {v:.4f}' for k, v in expl.items()), flush=True)

    # ------------------------------------------------------------------ files
    T = None
    files = {}

    def mk(name, dtype, shape):
        p = f'{a.out}/{name}'
        nbytes = int(np.prod(shape)) * np.dtype(dtype).itemsize
        with open(p, 'wb') as f:
            f.truncate(nbytes)  # sparse, zero-filled
        files[name] = dict(dtype=np.dtype(dtype).name, shape=list(shape))
        return np.memmap(p, dtype, 'r+', shape=shape)

    mm = {}
    for k in WRITE_KEYS:
        st, g, Kk = LV[k.split('_')[1]]
        mm[k] = mk(f'{k}.f16', np.float16, (M, Kk, g, g))
    vsrc = {}
    for lv in LV:
        st, g, Kk = LV[lv]
        p = f'{a.verify_pca}/{lv}.f16'
        nrow = os.path.getsize(p) // (Kk * g * g * 2)
        vsrc[lv] = np.memmap(p, np.float16, 'r', shape=(nrow, Kk, g, g))
    nrow = vsrc['s8'].shape[0]
    if nrow == M:
        vmap = np.arange(M)
    else:  # bundle_v1 row subset: every stack except c2k-train, in index order (mayo/make_bundle.py)
        keep = [i for i, s in enumerate(stacks) if s['split'] != 'train' or s['dataset'] != 'c2k']
        assert len(keep) == nrow, (len(keep), nrow)
        vmap = np.full(M, -1); vmap[keep] = np.arange(nrow)
    dets_p = f'{a.verify_pca}/dets.f16'
    dets = np.memmap(dets_p, np.float16, 'r', shape=(N, NQ, 5))

    # ------------------------------------------------------------------ pass 2: everything
    vs = {k: dict(maxd=0.0, maxx=0.0, sumd=0.0, n=0) for k in ('enc5_s8', 'enc5_s16')}
    dv = dict(n=0, same_index_frac_sum=0.0, count_mismatch_frames=0)
    tm = dict(load=0.0, fwd=0.0, crop=0.0, write=0.0)
    t2 = time.time(); tp = time.time(); n = 0
    for fi, t, W, H in loader(todo):
        t0 = time.time(); tm['load'] += t0 - tp
        Hr, Wr = int(t.shape[1]), int(t.shape[2])
        maps, tok, Tf = ex.forward(t)
        if dev.type == 'cuda':
            torch.cuda.synchronize(dev)
        t1_ = time.time(); tm['fwd'] += t1_ - t0
        if T is None:
            T = Tf
            Q = dict(q_idx=mk('q_idx.i16', np.int16, (N, K)), q_hs=mk('q_hs.f16', np.float16, (N, NL, K, D)),
                     q_ref=mk('q_ref.f32', np.float32, (N, NL + 1, K, 4)), q_box=mk('q_box.f32', np.float32, (N, NL, K, 4)),
                     q_score=mk('q_score.f32', np.float32, (N, NL, K)), q_score_lab=mk('q_score_lab.f32', np.float32, (N, NL, K)),
                     q_tok=mk('q_tok.f16', np.float16, (N, K, T)), q_mem_idx=mk('q_mem_idx.i32', np.int32, (N, K)),
                     q_enc_hs=mk('q_enc_hs.f16', np.float16, (N, K, D)), q_enc_box=mk('q_enc_box.f32', np.float32, (N, K, 4)),
                     q_enc_score=mk('q_enc_score.f32', np.float32, (N, K)), text_mem=mk('text_mem.f16', np.float16, (N, T, D)),
                     frame_shape=mk('frame_shape.i16', np.int16, (N, 6)))
        assert Tf == T, (Tf, T)
        idx, sel = select_tokens(tok, K)
        g = lambda x: x.cpu().numpy()  # noqa: E731
        for k, v in sel.items():
            Q[k][fi] = v
        ss = tok['ss']
        Q['frame_shape'][fi] = [W, H, Wr, Hr, int(ss[0, 0]), int(ss[0, 1])]
        # dets.f16 check: same queries, same boxes / scores (fp16 cache)
        # query indices are proposal ranks (two-stage top-900 by encoder score): near-ties at fp noise permute
        # them, so match each kept query to its nearest cached box instead of comparing by index
        d = torch.from_numpy(np.asarray(dets[fi], dtype=np.float32)).to(dev)
        bq, sq = tok['boxes'][-1][idx], tok['score'][-1][idx]
        dist = (bq[:, None, :] - d[None, :, :4]).abs().max(-1).values  # (K, 900) max-abs coordinate diff
        dm, jm = dist.min(1)
        sdiff = (sq - d[jm, 4]).abs()
        for thr, tag in ((0.23, 'det'), (0.05, 'cand')):
            sel = sq > thr
            if sel.any():
                dv[f'{tag}_box_maxd'] = max(dv.get(f'{tag}_box_maxd', 0.0), float(dm[sel].max()))
                dv[f'{tag}_score_maxd'] = max(dv.get(f'{tag}_score_maxd', 0.0), float(sdiff[sel].max()))
                dv[f'{tag}_n'] = dv.get(f'{tag}_n', 0) + int(sel.sum())
                dv[f'{tag}_box_gt1e-2'] = dv.get(f'{tag}_box_gt1e-2', 0) + int((dm[sel] > 1e-2).sum())
        cost = dist + (sq[:, None] - d[None, :, 4]).abs()  # joint box + score match (duplicates share boxes)
        j2 = cost.argmin(1)
        bd2 = (bq - d[j2, :4]).abs().max(-1).values; sd2 = (sq - d[j2, 4]).abs()
        sel = sq > 0.23
        if sel.any():
            dv['det_joint_box_maxd'] = max(dv.get('det_joint_box_maxd', 0.0), float(bd2[sel].max()))
            dv['det_joint_score_maxd'] = max(dv.get('det_joint_score_maxd', 0.0), float(sd2[sel].max()))
            dv['det_joint_score_gt0.05'] = dv.get('det_joint_score_gt0.05', 0) + int((sd2[sel] > 0.05).sum())
        cd = int((sq > 0.23).sum()) - int((d[:, 4] > 0.23).sum())
        dv.setdefault('count_diff_hist', {}); dv['count_diff_hist'][str(cd)] = dv['count_diff_hist'].get(str(cd), 0) + 1
        same = (bq - d[idx, :4]).abs().max(-1).values < 1e-2
        dv['same_index_frac_sum'] += float(same.float().mean())
        dv['count_mismatch_frames'] += int(int((sq > 0.23).sum()) != int((d[:, 4] > 0.23).sum()))
        dv['n'] += 1
        rows = by_frame.get(fi, [])
        t2_ = time.time()
        if rows:
            for k, y in pca_crops(maps, rois_of(rows, W, H, Hr, Wr), Hr, Wr, pca, CROP_KEYS).items():
                if k.startswith('enc5'):
                    lv = k.split('_')[1]
                    ref = torch.from_numpy(np.stack([np.asarray(vsrc[lv][vmap[r]], dtype=np.float32) for r in rows])).to(dev)
                    s = vs[k]; dd = (y.float() - ref).abs()
                    s['maxd'] = max(s['maxd'], float(dd.max())); s['maxx'] = max(s['maxx'], float(ref.abs().max()))
                    s['sumd'] += float(dd.sum()); s['n'] += dd.numel()
                else:
                    yy = g(y)
                    for j, r in enumerate(rows):
                        mm[k][r] = yy[j]
        tm['crop'] += time.time() - t2_
        n += 1
        if n % 200 == 0:
            el = time.time() - t2
            print(f'  {n}/{len(todo)} frames {el / n:.3f} s/frame (fwd {tm["fwd"] / n:.3f} crop+pca {tm["crop"] / n:.3f} '
                  f'load-wait {tm["load"] / n:.3f}) peak {torch.cuda.max_memory_allocated(dev) / 2**30 if dev.type == "cuda" else 0:.1f} GiB', flush=True)
        tp = time.time()
    t_main = time.time() - t2
    for v in list(mm.values()) + list(Q.values()):
        v.flush()
    fv = mk('frame_valid.u8', np.uint8, (N,)); fv[:] = fvalid.astype(np.uint8); fv.flush()
    rv = mk('row_valid.u8', np.uint8, (M,)); rv[:] = rvalid.astype(np.uint8); rv.flush()
    dv['same_index_frac'] = dv.pop('same_index_frac_sum') / max(dv['n'], 1)
    ver = dict(dets=dv, enc5_vs_released_pca={k: dict(max_abs_diff=v['maxd'], max_abs_cached=v['maxx'],
                                                      rel=v['maxd'] / max(v['maxx'], 1e-9), mean_abs_diff=v['sumd'] / max(v['n'], 1),
                                                      n_values=v['n']) for k, v in vs.items()})
    print('verify:', json.dumps(ver), flush=True)
    meta = dict(
        created=time.strftime('%Y-%m-%d %H:%M:%S'), ckpt=a.ckpt, caption=ex.caption, n_caption_tokens=T, K=K,
        n_frames=N, n_valid_frames=int(fvalid.sum()), n_rows=M, n_valid_rows=int(rvalid.sum()),
        frame_valid='0 = c2k-train or image not shipped (16 empty C02 scenes of o400/out, no stacks)',
        files=files, pca=dict(fit_rows=len(fit), fit_frames=len(fit_frames), explained=expl,
                             enc5='= cache/released_pca s8/s16 projection (not refitted, not rewritten)',
                             levels={lv: dict(stride=v[0], grid=v[1], K=v[2]) for lv, v in LV.items()}),
        definitions=__doc__, ranking='top-K by final-layer max over caption tokens of sigmoid(logits) (dets.f16 rule); '
        'q_score_lab = label-token-only variant',
        chain_of_look='CoLSR adds no per-query tensor at inference: its additions are a training-time neighbouring '
                      'loss and 64 learnable prompt tokens per encoder layer (bi-attention + text layers), stripped from '
                      'memory_text after every layer -> they act only through the encoder memory / text_mem',
        verify=ver, tf32_convs=tf32, load_report=ex.load_report,
        timing=dict(pass1_fit_s=round(t_fit, 1), pass2_s=round(t_main, 1), per_frame_s={k: round(v / max(n, 1), 4) for k, v in tm.items()},
                    total_s=round(time.time() - t_all, 1), device=torch.cuda.get_device_name(dev) if dev.type == 'cuda' else 'cpu'))
    json.dump(meta, open(f'{a.out}/meta.json', 'w'), indent=1)
    open(f'{a.out}/DONE', 'w').write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    print(f'DONE {n} frames in {t_main:.0f}s (+ fit {t_fit:.0f}s), total {time.time() - t_all:.0f}s', flush=True)


if __name__ == '__main__':
    main()
