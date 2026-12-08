#!/usr/bin/env python
"""QSet: query-level set head over frozen CoLSR internals + dense multi-layer context + orientation field.

Inputs per stack (all from caches, full indexing; scripts/build_tokens.py + cache/released_pca + cache/field):
  query tokens  the <= QMAX in-ROI decoder queries (final box centre inside the ROI, score-sorted): hs of all 6 decoder
                layers (per-layer linear + softmax layer weights), sine(final box) + MLP(per-layer boxes, refs, encoder
                proposal box), MLP(per-layer scores, label scores, per-token logits, proposal score), proposal token,
                and local evidence = roi_align(context map 1/8, query box, 7x7) -> conv -> vector
  context map   1/8: enc1/enc3/enc5/proj s8 + upsampled s16 (1x1 conv each, softmax layer weights) + the field detail
                stream (== train_head.FusionHead: 384 -> 192 -> 96 -> 48 -> 24) + s4 Swin crop / det heat at 1/4;
                context tokens = 48x48 + 24x24 cells with 2-D sine positions (ROI units)
  set reasoner  NL layers over [query tokens + NSLOT learnable missing-instance slots]: self-attn -> cross-attn to the
                context tokens -> FFN, pre-norm, LayerScale residuals initialised at 1e-2
Outputs: per slot instance logit (= CoLSR final-score prior + zero-init MLP) and point (base + 0.25 tanh(zero-init MLP),
ROI units), per layer (deep supervision); density map at 1/4 and a 1..25 count classifier on the shared trunk.
Losses: Hungarian (5 L1 + 2 focal cost) per layer -> focal BCE + 5 L1 + 0.25 |sum p - N|; train_head density + soft CE.
Readouts: cls (argmax), dsum (density sum), set = sum p (rounded), peaks = #(p > 0.5). Best epoch by val count NLL.

v2 options (all off = v1, so v1 checkpoints rebuild identically):
  --handles   match / supervise against handle labels (index/handles.jsonl: label_box_xyxy centres, n20 + c2k); stacks
              without handle labels match on the chain-axis coordinate only (|(pt - gt) . a|, a = field axis); point
              head unbounded (base + zero-init MLP)
  --qaug      query-space aug (train): drop U(0, 0.3) of the queries, score-logit jitter N(0, 0.3), box jitter 10 %
  --qstrip    oriented per-query strip evidence: K = 9 samples of the 1/8 context map + the field along the local
              stack normal (field (c2, s2) at the query) at the stack pitch -> 1-D conv -> vector (queries and slots)
  --recov field   recovery slots placed along the field chain axis at the pitch over the mask extent (learned content)
  --adj W     adjacency loss on matched identities: |diff of predicted v - diff of GT v| sorted along the axis
  --rq TAG    per-ROI query cache (cache/TAG/rq_*, build_tokens.py --per-roi K): ROI-first selection, cap --qmax
  --select set   best.pth = min val set MAE (tie: cls MAE); NLL-best -> best_nll.pth; --stop-epoch for kill tests
  --mask-aug P   train-time jitter of the target-mask channel (dilate / hull / simplify / erode, jitter_mask); the
              ROI crops and the per-ROI query set are cached, so the mask changes only field ch 5 -> trunk + pooling
              masks + stack geometry (axis weights, recovery-slot extent), not the crop or which queries are seen
"""
import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision.ops import roi_align, sigmoid_focal_loss

WORK = os.path.expanduser(os.environ.get('HOLOMED_WORK', '~/holomed'))
ROOT = os.environ.get('CF_ROOT', os.path.join(WORK, 'colsr_fusion'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_head as TH  # noqa: E402
from train_head import CBA, Res, gn, G4, G8, G16, GF, KMAX  # noqa: E402

QMAX, NL_DEC = 48, 6
SRC8 = ('enc1', 'enc3', 'enc5', 'proj')


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def open_sources(root=ROOT, tok_tag='released_tokens', pca_tag='released_pca', rq_tag=None):
    """Memmaps of every cache QSetData reads (frame-indexed q_* / dets, row-indexed crops / field[, row-indexed rq_*])."""
    if rq_tag:
        rd = f'{root}/cache/{rq_tag}'
        rmeta = json.load(open(f'{rd}/meta.json'))
        src = {f.split('.')[0]: np.memmap(f'{rd}/{f}', i['dtype'], 'r', shape=tuple(i['shape'])) for f, i in rmeta['files'].items()}
        return {**open_sources(root, tok_tag, pca_tag), **src}
    td = f'{root}/cache/{tok_tag}'
    meta = json.load(open(f'{td}/meta.json'))
    src = {f.split('.')[0]: np.memmap(f'{td}/{f}', i['dtype'], 'r', shape=tuple(i['shape'])) for f, i in meta['files'].items()}
    n, nf = meta['n_rows'], meta['n_frames']
    pd = f'{root}/cache/{pca_tag}'
    for lv, (k, g) in (('s4', (32, G4)), ('s8', (64, G8)), ('s16', (96, G16))):
        src[f'enc5_{lv}' if lv != 's4' else 's4'] = np.memmap(f'{pd}/{lv}.f16', np.float16, 'r', shape=(n, k, g, g))
    src['dets'] = np.memmap(f'{pd}/dets.f16', np.float16, 'r', shape=(nf, 900, 5))
    src['field'] = np.memmap(f'{root}/cache/field/field.u8', np.uint8, 'r', shape=(n, 6, GF, GF))
    return src


# ============================================================================================ data
class QSetData(Dataset):
    """One item = one stack. src = dict of array-likes (None -> open_sources() lazily in each worker); infer_real
    passes 1-row in-memory arrays with frames=[{width,height}] and stacks=[{roi, frame_idx: 0, points: [], count: 1}]."""

    def __init__(self, rows, stacks, frames, train, src=None, qmax=QMAX, opts=None):
        self.rows, self.stacks, self.frames, self.train, self.src, self.qmax = rows, stacks, frames, train, src, qmax
        self.o = dict(opts or {})  # v2: handles (list | None), qaug, geom, rq_tag, nslot
        yy, xx = np.mgrid[0:G4, 0:G4].astype(np.float32) + 0.5
        self.yy, self.xx = yy, xx

    def __len__(self):
        return len(self.rows)

    def _heat(self, d, x0, y0, side, W, H):  # == train_head.StackSet heat
        cx, cy, sc = d[:, 0] * W, d[:, 1] * H, d[:, 4]
        u = (cx - x0) / side * G4
        v = (cy - y0) / side * G4
        keep = (sc > 0.1) & (u > -3) & (u < G4 + 3) & (v > -3) & (v < G4 + 3)
        heat = np.zeros((G4, G4), np.float32)
        for uu, vv, s in zip(u[keep], v[keep], sc[keep]):
            heat = np.maximum(heat, s * np.exp(-((self.xx - uu) ** 2 + (self.yy - vv) ** 2) / (2 * 1.5 ** 2)))
        return heat

    def _dens(self, pts):  # == train_head.StackSet._gauss(normalise=True) on the G4 grid
        out = np.zeros((G4, G4), np.float32)
        for (u, v) in pts:
            g = np.exp(-((self.xx - u * G4) ** 2 + (self.yy - v * G4) ** 2) / (2 * 1.5 ** 2))
            s = g.sum()
            if s > 1e-6:
                out += g / s
        return out

    def __getitem__(self, i):
        if self.src is None:
            self.src = open_sources(rq_tag=self.o.get('rq_tag'))
        S = self.src
        r = self.rows[i]
        st = self.stacks[r]
        fi = st['frame_idx']
        fr = self.frames[fi]
        W, H = fr['width'], fr['height']
        x0, y0, x1, y1 = st['roi']
        side = x1 - x0
        def roiu(b):  # (...,4) image-normalised cxcywh -> ROI units
            return np.stack([(b[..., 0] * W - x0) / side, (b[..., 1] * H - y0) / side, b[..., 2] * W / side, b[..., 3] * H / side], -1)
        if 'rq_box' in S:  # per-ROI cache: already ROI-selected and score-sorted (row-indexed)
            n = min(int(S['rq_n'][r]), self.qmax, S['rq_box'].shape[2])
            q = dict(hs=np.asarray(S['rq_hs'][r][:, :n], np.float32).transpose(1, 0, 2),
                     box=roiu(np.asarray(S['rq_box'][r][:, :n], np.float32)).transpose(1, 0, 2),
                     ref=roiu(np.asarray(S['rq_ref'][r][:, :n], np.float32)).transpose(1, 0, 2),
                     sc=np.asarray(S['rq_score'][r][:, :n], np.float32).T, scl=np.asarray(S['rq_score_lab'][r][:, :n], np.float32).T,
                     tok=np.asarray(S['rq_tok'][r][:n], np.float32), ench=np.asarray(S['rq_enc_hs'][r][:n], np.float32),
                     encb=roiu(np.asarray(S['rq_enc_box'][r][:n], np.float32)), encs=np.asarray(S['rq_enc_score'][r][:n], np.float32))
        else:
            q, n = self._frame_queries(S, fi, W, H, x0, y0, x1, y1, roiu)
        maps, fld, heat, pts, b = self._rest(S, r, st, fi, W, H, x0, y0, side, q, n)
        return b

    def _frame_queries(self, S, fi, W, H, x0, y0, x1, y1, roiu):
        """v1: queries in the ROI (score-sorted top-K of the frame; final box centre inside the ROI)."""
        box_f = np.asarray(S['q_box'][fi], np.float32)  # (6,K,4)
        cx, cy = box_f[-1, :, 0] * W, box_f[-1, :, 1] * H
        sel = np.flatnonzero((cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1))[:self.qmax]
        n = len(sel)
        q = dict(hs=np.asarray(S['q_hs'][fi], np.float32)[:, sel].transpose(1, 0, 2),     # (n,6,256)
                 box=roiu(box_f[:, sel]).transpose(1, 0, 2),                                # (n,6,4)
                 ref=roiu(np.asarray(S['q_ref'][fi], np.float32)[:, sel]).transpose(1, 0, 2),  # (n,7,4)
                 sc=np.asarray(S['q_score'][fi], np.float32)[:, sel].T,                     # (n,6)
                 scl=np.asarray(S['q_score_lab'][fi], np.float32)[:, sel].T,                # (n,6)
                 tok=np.asarray(S['q_tok'][fi], np.float32)[sel],                           # (n,T)
                 ench=np.asarray(S['q_enc_hs'][fi], np.float32)[sel],                       # (n,256)
                 encb=roiu(np.asarray(S['q_enc_box'][fi], np.float32)[sel]),                # (n,4)
                 encs=np.asarray(S['q_enc_score'][fi], np.float32)[sel])                    # (n,)
        return q, n

    def _rest(self, S, r, st, fi, W, H, x0, y0, side, q, n):
        o = self.o
        # ---- maps
        maps = {k: np.asarray(S[k][r], np.float32) for k in ['s4'] + [f'{s}_{lv}' for s in SRC8 for lv in ('s8', 's16')]}
        fld = np.asarray(S['field'][r], np.float32) / 255.0
        fld[0] = fld[0] * 2 - 1
        fld[1] = fld[1] * 2 - 1
        fld[4] = (fld[4] - 0.5) / 0.25
        fld = TH.fix_field_padding(fld, st['roi'], W, H)
        heat = self._heat(np.asarray(S['dets'][fi], np.float32), x0, y0, side, W, H)
        pts = [((px - x0) / side, (py - y0) / side) for px, py in st['points']]
        hl = o.get('handles')
        hg = [((x - x0) / side, (y - y0) / side) for x, y, k in hl[r]['gt']] if hl is not None else []
        hk = [k for x, y, k in hl[r]['gt']] if hl is not None else []
        if self.train:
            if hl is not None:
                maps, fld, heat, q, (pts, hg) = self.augment(maps, fld, heat, q, (pts, hg))
            else:
                maps, fld, heat, q, pts = self.augment(maps, fld, heat, q, pts)
            if o.get('qaug') and n:
                q, n = self.query_aug(q, n)
            if o.get('mask_aug', 0) > 0 and random.random() < o['mask_aug']:  # before stack_geom: geometry sees it too
                fld[5] = jitter_mask(fld[5], side)
        Q = self.qmax
        T = q['tok'].shape[1] if n else S['q_tok' if 'q_tok' in S else 'rq_tok'].shape[-1]

        def pad(a, shape):
            out = np.zeros((Q,) + shape, np.float32)
            out[:n] = a
            return torch.from_numpy(out)
        gt = np.zeros((KMAX, 2), np.float32)
        npts = min(len(pts), KMAX)
        gt[:npts] = np.asarray(pts, np.float32).reshape(-1, 2)[:npts]
        b = dict(q_hs=pad(q['hs'], (NL_DEC, 256)), q_box=pad(q['box'], (NL_DEC, 4)), q_ref=pad(q['ref'], (NL_DEC + 1, 4)),
                 q_sc=pad(q['sc'], (NL_DEC,)), q_scl=pad(q['scl'], (NL_DEC,)), q_tok=pad(q['tok'], (T,)),
                 q_ench=pad(q['ench'], (256,)), q_encb=pad(q['encb'], (4,)), q_encs=pad(q['encs'], ()),
                 q_mask=torch.arange(Q) < n,
                 field=torch.from_numpy(np.ascontiguousarray(fld)), heat=torch.from_numpy(np.ascontiguousarray(heat)[None]),
                 dens=torch.from_numpy(self._dens(pts)[None]), gt=torch.from_numpy(gt), ngt=torch.tensor(npts),
                 count=torch.tensor(min(st['count'], KMAX), dtype=torch.long), npts=torch.tensor(len(pts), dtype=torch.float32),
                 row=torch.tensor(r))
        for k, v in maps.items():
            b[k] = torch.from_numpy(np.ascontiguousarray(v))
        if hl is not None:  # match targets: handle centre (kind 1) or the DT point (kind 0: chain-axis-only)
            g2 = np.zeros((KMAX, 2), np.float32)
            gk = np.zeros(KMAX, np.float32)
            g2[:npts] = np.asarray(hg, np.float32).reshape(-1, 2)[:npts]
            gk[:npts] = np.asarray(hk, np.float32)[:npts]
            b['gt'], b['gkind'] = torch.from_numpy(g2), torch.from_numpy(gk)
        if o.get('geom'):
            a, pitch, slot_pt = stack_geom(fld, q['box'][:, -1] if n else np.zeros((0, 4), np.float32),
                                           q['sc'][:, -1] if n else np.zeros(0, np.float32), o.get('nslot', 16))
            b['axis'], b['pitch'], b['slot_pt'] = torch.from_numpy(a), torch.tensor(pitch, dtype=torch.float32), torch.from_numpy(slot_pt)
        return maps, fld, heat, pts, b

    @staticmethod
    def query_aug(q, n):
        """Drop U(0, 0.3) of the queries (keep score order), jitter score logits N(0, 0.3), boxes 10 % (centre shift in
        units of the box size, log-normal size), the same shift for every layer's box / ref and the proposal box."""
        keep = np.sort(np.random.permutation(n)[:max(1, int(round(n * (1 - random.uniform(0, 0.3)))))])
        q = {k: v[keep] for k, v in q.items()}
        m = len(keep)
        lj = lambda p: 1 / (1 + np.exp(-(np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))  # noqa: E731
                                          + np.random.normal(0, 0.3, p.shape))))
        q['sc'], q['scl'], q['tok'], q['encs'] = lj(q['sc']), lj(q['scl']), lj(q['tok']), lj(q['encs'])
        wh = q['box'][:, -1, 2:]
        shift = (np.random.normal(0, 0.1, (m, 2)) * wh).astype(np.float32)
        scale = np.exp(np.random.normal(0, 0.1, (m, 2))).astype(np.float32)
        for k in ('box', 'ref'):
            q[k] = q[k].copy()
            q[k][..., :2] += shift[:, None]
            q[k][..., 2:] *= scale[:, None]
        q['encb'] = q['encb'].copy()
        q['encb'][:, :2] += shift
        return q, m

    @staticmethod
    def augment(maps, fld, heat, q, pts):  # pts: one list of (u, v) or a tuple of lists
        """train_head.StackSet.augment geometry (hflip + rot90 k) applied consistently to every map, box, ref and point;
        field c2/s2 sign fixes, field jitter, chroma-FG dropout, field-modality dropout (semantic dropout omitted:
        the query tokens are the core input)."""
        k = random.randint(0, 3)
        hf = random.random() < 0.5

        def tf(a):
            if hf:
                a = a[..., ::-1]
            return np.rot90(a, k, axes=(-2, -1))
        maps = {kk: tf(v) for kk, v in maps.items()}
        fld = tf(fld).copy()
        heat = tf(heat[None])[0]
        if hf:
            fld[1] = -fld[1]
        if k % 2 == 1:
            fld[0], fld[1] = -fld[0], -fld[1]

        def tb(b):  # (...,4) cxcywh ROI units; for points pass (...,2)
            b = b.copy()
            u, v = b[..., 0].copy(), b[..., 1].copy()
            if hf:
                u = 1 - u
            for _ in range(k):  # == train_head: (u, v) -> (v, G - u)
                u, v = v, 1 - u
            b[..., 0], b[..., 1] = u, v
            if b.shape[-1] == 4 and k % 2 == 1:
                b[..., 2], b[..., 3] = b[..., 3].copy(), b[..., 2].copy()
            return b
        q = dict(q, box=tb(q['box']), ref=tb(q['ref']), encb=tb(q['encb']))
        if isinstance(pts, tuple):
            pts = tuple([tuple(p) for p in tb(np.asarray(pl, np.float32))] if pl else pl for pl in pts)
        elif pts:
            pts = [tuple(p) for p in tb(np.asarray(pts, np.float32))]
        g = random.uniform(0.7, 1.1)
        dth = math.radians(random.gauss(0, 3)) * 2
        c, s = fld[0] * g, fld[1] * g
        fld[0] = np.clip(c * math.cos(dth) - s * math.sin(dth), -1, 1)
        fld[1] = np.clip(c * math.sin(dth) + s * math.cos(dth), -1, 1)
        fld[2] = np.clip(fld[2] + random.uniform(-0.05, 0.05), 0, 1)
        if random.random() < 0.3:
            fld[3] = 0.0
        fld[4] = fld[4] * random.uniform(0.8, 1.2) + random.uniform(-0.3, 0.3)
        if random.random() < 0.1:
            fld[:5] = 0.0
        return maps, fld, heat, q, pts


def jitter_mask(m, side):
    """--mask-aug: deployment-like target mask from the exact member-union mask (field channel 5, 384 crop of an ROI of
    `side` frame px; every training frame is 1920 px wide, so frame px = 1920-scale px). One of: dilation by U(0, 32) px;
    convex hull (+ dilation U(0, 16) px half the time); polygon-style vertex simplification (approxPolyDP, eps U(2, 12)
    px, + dilation U(0, 16) px half the time); erosion by U(0, 8) px (kept only if >= 30 % of the area survives).
    Count / density / point targets are unchanged (they come from the members, not the mask)."""
    import cv2
    b = (m > 0.5).astype(np.uint8)
    if b.sum() == 0:
        return m
    s = GF / side  # crop px per frame px

    def disk(r_px):
        k = 2 * int(round(r_px * s)) + 1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    def dil(x, r_px):
        return cv2.dilate(x, disk(r_px)) if r_px * s >= 0.5 else x
    r = random.random()
    if r < 0.35:
        out = dil(b, random.uniform(0, 32))
    elif r < 0.6:
        cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = cv2.fillPoly(np.zeros_like(b), [cv2.convexHull(np.concatenate(cs))], 1)
        if random.random() < 0.5:
            out = dil(out, random.uniform(0, 16))
    elif r < 0.85:
        cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        eps = random.uniform(2, 12) * s
        polys = [cv2.approxPolyDP(c, eps, True) for c in cs if cv2.contourArea(c) > 4]
        out = cv2.fillPoly(np.zeros_like(b), polys, 1) if polys else b
        if random.random() < 0.5:
            out = dil(out, random.uniform(0, 16))
    else:
        rp = random.uniform(0, 8)
        out = cv2.erode(b, disk(rp)) if rp * s >= 0.5 else b
        if out.sum() < 0.3 * b.sum():
            out = b
    return out.astype(np.float32)


def stack_geom(fld, qbox, qsc, nslot):
    """Field geometry of one stack in ROI units (after aug): chain axis a = normal of the mask-weighted mean field
    orientation (STRIP / side-query rule), pitch = median spacing along a of confident query centres (score > 0.3,
    gaps > 0.01; fallback half the median short box side, 0.05), clamped [0.015, 0.25]; nslot recovery points on the
    ring line (score-weighted median perpendicular offset of in-ROI queries with score > 0.1) along a, spaced
    max(pitch, extent / nslot)."""
    m = fld[5] > 0.5
    if m.sum() < 16:
        m = np.ones_like(m)
    th = 0.5 * math.atan2(float(fld[1][m].sum()), float(fld[0][m].sum()))  # line (shank) direction
    a = np.array([-math.sin(th), math.cos(th)], np.float32)  # chain axis
    ap = np.array([math.cos(th), math.sin(th)], np.float32)
    ys, xs = np.nonzero(m[2::4, 2::4])
    xy = np.stack([(xs * 4 + 2.5) / GF, (ys * 4 + 2.5) / GF], 1).astype(np.float32)
    cen = xy.mean(0)
    v = (xy - cen) @ a
    vlo, vhi = np.percentile(v, 2), np.percentile(v, 98)
    conf = qsc > 0.3
    pitch, uoff = None, 0.0
    if conf.sum() >= 2:
        c = qbox[conf, :2]
        d = np.diff(np.sort((c - cen) @ a))
        d = d[d > 0.01]
        if len(d):
            pitch = float(np.median(d))
    lo = qsc > 0.1  # ring line: score-weighted median perpendicular offset of the in-ROI queries (score > 0.1)
    if lo.any():
        u = (qbox[lo, :2] - cen) @ ap
        o = np.argsort(u)
        cw = np.cumsum(qsc[lo][o])
        uoff = float(u[o][np.searchsorted(cw, cw[-1] / 2)])
    if pitch is None:
        pitch = 0.5 * float(np.median(np.minimum(qbox[conf, 2], qbox[conf, 3]))) if conf.any() else 0.05
    pitch = float(np.clip(pitch, 0.015, 0.25))
    sp = max(pitch, float(vhi - vlo) / nslot)
    t = (np.arange(nslot) - (nslot - 1) / 2) * sp + (vlo + vhi) / 2
    slot = cen[None] + t[:, None] * a[None] + uoff * ap[None]
    return a, pitch, slot.astype(np.float32)


# ============================================================================================ model
def sine(x, nf):
    """x (..., D) in ~[0,1] -> (..., D*nf) sin/cos features (DETR-style, temperature 10000, scale 2 pi)."""
    dim_t = 10000 ** (2 * (torch.arange(nf // 2, device=x.device).float()) / nf)
    p = x[..., None] * 2 * math.pi / dim_t
    return torch.cat([p.sin(), p.cos()], -1).flatten(-2)


def mlp(i, h, o, zero_last=False):
    m = nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))
    if zero_last:
        nn.init.zeros_(m[-1].weight)
        nn.init.zeros_(m[-1].bias)
    return m


class SetLayer(nn.Module):
    def __init__(self, d, nh=8, ff=1024, ls=1e-2):
        super().__init__()
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.sa = nn.MultiheadAttention(d, nh, batch_first=True)
        self.ca = nn.MultiheadAttention(d, nh, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.g1, self.g2, self.g3 = (nn.Parameter(torch.full((d,), ls)) for _ in range(3))

    def forward(self, x, qpos, kpm, mem, mpos):
        h = self.n1(x)
        x = x + self.g1 * self.sa(h + qpos, h + qpos, h, key_padding_mask=kpm, need_weights=False)[0]
        h = self.n2(x)
        x = x + self.g2 * self.ca(h + qpos, mem + mpos, mem, need_weights=False)[0]
        return x + self.g3 * self.ff(self.n3(x))


class QStrip(nn.Module):
    """Oriented strip evidence: K samples of the context map (C ch) + the field (6 ch) along the local stack normal
    (direction from the 8x-pooled field (c2, s2) at the point, blended with the stack axis), step = stack pitch."""
    def __init__(self, c, d, K=9):
        super().__init__()
        self.K = K
        self.net = nn.Sequential(nn.Conv1d(c + 6, 128, 3, 1, 1), nn.GELU(), nn.Conv1d(128, 128, 3, 1, 1), nn.GELU(),
                                 nn.Flatten(), nn.Linear(128 * K, d))

    def forward(self, c8, fld, pt, axis, pitch):
        B, Q, _ = pt.shape
        f8 = F.avg_pool2d(fld[:, :2], 8)  # (B,2,48,48) c2, s2
        # orientation lookup is detached from the point: with learned slots pt carries grad, and atan2 / norm have NaN
        # gradients at (c2, s2) = (0, 0) (field dropout, out-of-image padding) -> NaN slot_pt after one step (Mayo 1639).
        # Field-placed slots / query boxes carry no grad here, so their forward and backward are unchanged.
        g = (pt.detach().clamp(-0.5, 1.5) * 2 - 1)[:, :, None]  # (B,Q,1,2)
        cs = F.grid_sample(f8, g, align_corners=False)[..., 0].transpose(1, 2)  # (B,Q,2)
        th = 0.5 * torch.atan2(cs[..., 1], cs[..., 0])
        nl = torch.stack([-torch.sin(th), torch.cos(th)], -1)
        nl = nl * torch.sign((nl * axis[:, None]).sum(-1, keepdim=True) + 1e-6)  # orient like the stack axis
        coh = cs.norm(dim=-1, keepdim=True).clamp(0, 1)
        n = F.normalize(coh * nl + (1 - coh) * axis[:, None], dim=-1)
        k = (torch.arange(self.K, device=pt.device).float() - (self.K - 1) / 2)
        p = pt[:, :, None] + k[None, None, :, None] * pitch[:, None, None, None] * n[:, :, None]  # (B,Q,K,2)
        gg = p * 2 - 1
        a = F.grid_sample(c8, gg, align_corners=False)  # (B,C,Q,K)
        f = F.grid_sample(fld, gg, align_corners=False)  # (B,6,Q,K)
        x = torch.cat([a, f], 1).permute(0, 2, 1, 3).reshape(B * Q, -1, self.K)
        return self.net(x).view(B, Q, -1)


class QSet(nn.Module):
    def __init__(self, T=8, d=256, nslot=16, nlayer=4, c4=96, c8=128, c16=128, handles=False, qstrip=False, recov='learned'):
        super().__init__()
        self.nslot, self.d = nslot, d
        self.handles, self.recov = handles, recov
        self.qstrip = QStrip(c8, d) if qstrip else None
        # detail stream (== FusionHead)
        self.stem = nn.Sequential(CBA(6, 32, 3, 2), Res(32))
        self.d4 = nn.Sequential(CBA(32, 64, 3, 2), Res(64))
        self.d8 = nn.Sequential(CBA(64, 96, 3, 2), Res(96))
        self.d16 = nn.Sequential(CBA(96, 128, 3, 2))
        # multi-layer semantic maps: 1x1 conv per layer, softmax layer weights
        self.p8 = nn.ModuleList([nn.Sequential(gn(64), nn.Conv2d(64, c8, 1)) for _ in SRC8])
        self.p16 = nn.ModuleList([nn.Sequential(gn(96), nn.Conv2d(96, c16, 1)) for _ in SRC8])
        self.w8, self.w16 = nn.Parameter(torch.zeros(len(SRC8))), nn.Parameter(torch.zeros(len(SRC8)))
        self.p4 = nn.Sequential(gn(32), nn.Conv2d(32, 64, 1))
        self.f4 = nn.Sequential(CBA(64 + 64 + 1 + 1, c4, 1), Res(c4))
        self.f8 = nn.Sequential(CBA(c8 + c16 + 96 + 1 + c4, c8, 1), Res(c8), Res(c8))
        self.f16 = nn.Sequential(CBA(c16 + 128 + 1 + c8, c16, 1), Res(c16))
        self.l8 = CBA(c16 + c8, c8)
        self.l4 = CBA(c8 + c4, c4)
        self.r4 = Res(c4)
        self.dens = nn.Sequential(CBA(c4, 64), nn.Conv2d(64, 1, 1))
        nn.init.constant_(self.dens[-1].bias, -4.0)
        # context tokens
        self.t8, self.t16 = nn.Linear(c8, d), nn.Linear(c16, d)
        self.lvl = nn.Parameter(torch.zeros(2, d))
        # query embedding
        self.hs_proj = nn.ModuleList([nn.Linear(256, d) for _ in range(NL_DEC)])
        self.hs_w = nn.Parameter(torch.zeros(NL_DEC))
        self.geo_box = nn.Linear(4 * 64, d)
        self.geo = mlp(NL_DEC * 4 + (NL_DEC + 1) * 4 + 4, 256, d)
        self.scm = mlp(2 * NL_DEC + T + 1, 128, d)
        self.enc = nn.Linear(256, d)
        self.loc = nn.Sequential(nn.Conv2d(c8, 128, 3, 1, 1, bias=False), gn(128), nn.GELU(),
                                 nn.Conv2d(128, 128, 3, 2, 1, bias=False), gn(128), nn.GELU(), nn.Flatten(), nn.Linear(128 * 16, d))
        self.qn = nn.LayerNorm(d)
        self.slots = nn.Parameter(torch.randn(nslot, d) * 0.02)
        g = (torch.arange(4).float() + 0.5) / 4
        sp = torch.stack(torch.meshgrid(g, g, indexing='xy'), -1).reshape(-1, 2)[:nslot]
        self.slot_pt = nn.Parameter(torch.logit(sp))
        self.layers = nn.ModuleList([SetLayer(d) for _ in range(nlayer)])
        self.on = nn.LayerNorm(d)
        self.prob = mlp(d, d, 1, zero_last=True)
        self.pt = mlp(d, d, 2, zero_last=True)
        self.att8, self.att16 = nn.Conv2d(c8, 1, 1), nn.Conv2d(c16, 1, 1)
        self.cls = nn.Sequential(nn.Linear(c8 + c16 + c4 + 2 + d, 256), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(256, 128), nn.GELU(), nn.Linear(128, KMAX))

    def trunk(self, b):
        fld = b['field']
        mask = fld[:, 5:6]
        x = self.stem(fld)
        d4 = self.d4(x)
        d8 = self.d8(d4)
        d16 = self.d16(d8)
        m4, m8, m16 = (F.adaptive_max_pool2d(mask, g) for g in (G4, G8, G16))
        w8, w16 = self.w8.softmax(0), self.w16.softmax(0)
        s8 = sum(w8[j] * p(b[f'{s}_s8']) for j, (s, p) in enumerate(zip(SRC8, self.p8)))
        s16 = sum(w16[j] * p(b[f'{s}_s16']) for j, (s, p) in enumerate(zip(SRC8, self.p16)))
        f4 = self.f4(torch.cat([self.p4(b['s4']), d4, m4, b['heat']], 1))
        f8 = self.f8(torch.cat([s8, F.interpolate(s16, size=G8, mode='bilinear', align_corners=False), d8, m8,
                                F.avg_pool2d(f4, 2)], 1))
        f16 = self.f16(torch.cat([s16, d16, m16, F.avg_pool2d(f8, 2)], 1))
        c8 = self.l8(torch.cat([F.interpolate(f16, size=G8, mode='bilinear', align_corners=False), f8], 1))
        t4 = self.r4(self.l4(torch.cat([F.interpolate(c8, size=G4, mode='bilinear', align_corners=False), f4], 1)))
        dens = F.softplus(self.dens(t4)) * 0.01
        return dict(c8=c8, f16=f16, t4=t4, dens=dens, m4=m4, m8=m8, m16=m16)

    def forward(self, b):
        tr = self.trunk(b)
        c8, f16 = tr['c8'], tr['f16']
        B, Q = b['q_mask'].shape
        dev = c8.device
        # ---- context tokens with 2-D sine positions (cell centres, ROI units)
        def grid_pos(g):
            c = (torch.arange(g, device=dev).float() + 0.5) / g
            return sine(torch.stack(torch.meshgrid(c, c, indexing='xy'), -1).reshape(-1, 2), self.d // 2)
        mem = torch.cat([self.t8(c8.flatten(2).transpose(1, 2)) + self.lvl[0], self.t16(f16.flatten(2).transpose(1, 2)) + self.lvl[1]], 1)
        mpos = torch.cat([grid_pos(G8), grid_pos(G16)], 0)[None]
        # ---- query tokens
        w = self.hs_w.softmax(0)
        hs = sum(w[l] * self.hs_proj[l](b['q_hs'][:, :, l]) for l in range(NL_DEC))
        fb = b['q_box'][:, :, -1]  # final box (B,Q,4) ROI units
        rel = torch.cat([(b['q_box'] - fb[:, :, None]).flatten(2), (b['q_ref'] - fb[:, :, None]).flatten(2),
                         b['q_encb'] - fb], -1).clamp(-2, 2)
        lg = lambda p: torch.logit(p.clamp(1e-4, 1 - 1e-4))  # noqa: E731
        scf = torch.cat([lg(b['q_sc']), lg(b['q_scl']), lg(b['q_tok']), lg(b['q_encs'])[..., None]], -1) / 4
        bx = torch.cat([fb[..., :2] * G8, fb[..., 2:] * G8], -1)  # cxcywh in 1/8 grid cells
        xyxy = torch.cat([bx[..., :2] - bx[..., 2:].clamp(min=2) / 2, bx[..., :2] + bx[..., 2:].clamp(min=2) / 2], -1)
        loc = roi_align(c8, list(xyxy.reshape(B, Q, 4).unbind(0)), output_size=7, spatial_scale=1.0, sampling_ratio=2, aligned=True)
        loc = self.loc(loc).view(B, Q, -1)
        if self.recov == 'field':
            spt = b['slot_pt']
        else:
            spt = self.slot_pt.sigmoid()[None].expand(B, -1, -1)
        tok = hs + self.geo_box(sine(fb.clamp(-1, 2), 64)) + self.geo(rel) + self.scm(scf) + self.enc(b['q_ench']) + loc
        slots = self.slots[None].expand(B, -1, -1)
        if self.qstrip is not None:
            st = self.qstrip(c8, b['field'], torch.cat([fb[..., :2], spt], 1), b['axis'], b['pitch'])
            tok, slots = tok + st[:, :Q], slots + st[:, Q:]
        qt = self.qn(tok)
        qt = qt * b['q_mask'][..., None]
        x = torch.cat([qt, slots], 1)
        base = torch.cat([fb[..., :2], spt], 1)
        qpos = sine(base, self.d // 2)
        prior = torch.cat([lg(b['q_sc'][:, :, -1]), torch.full((B, self.nslot), -4.6, device=dev)], 1)
        valid = torch.cat([b['q_mask'], torch.ones(B, self.nslot, dtype=torch.bool, device=dev)], 1)
        outs = []
        for layer in self.layers:
            x = layer(x, qpos, ~valid, mem, mpos)
            h = self.on(x)
            off = self.pt(h) if self.handles else 0.25 * torch.tanh(self.pt(h))  # v2: unbounded offset
            outs.append(dict(logit=prior + self.prob(h)[..., 0], pt=base + off))
        p = outs[-1]['logit'].sigmoid() * valid
        psum = p.sum(1, keepdim=True)
        setpool = (p.detach()[..., None] * self.on(x)).sum(1) / (psum.detach() + 1)

        def attpool(f, att, m):
            md = F.max_pool2d(m, 5, 1, 2)
            a = att(f).flatten(1) + (md.flatten(1) < 0.5).float() * -1e4
            return (f.flatten(2) * a.softmax(1).unsqueeze(1)).sum(-1)
        t4, dens = tr['t4'], tr['dens']
        z = torch.cat([attpool(c8, self.att8, tr['m8']), attpool(f16, self.att16, tr['m16']),
                       (t4 * F.max_pool2d(tr['m4'], 5, 1, 2)).flatten(2).sum(-1) / (G4 * G4 / 64),
                       torch.log1p(dens.flatten(1).sum(1, keepdim=True).detach()), torch.log1p(psum.detach()), setpool], 1)
        return dict(dens=dens, logits=self.cls(z), layers=outs, valid=valid, p=p, setsum=psum[:, 0])


# ============================================================================================ losses
def pt_dist(pt, gt, kind, axis):
    """(P,2) x (G,2) -> (P,G): L1 for handle GT (kind 1); |(pt - gt) . axis| for kind-0 GT (chain-axis coordinate)."""
    l1 = torch.cdist(pt, gt, p=1)
    if kind is None:
        return l1
    dv = ((pt[:, None] - gt[None]) * axis).sum(-1).abs()
    return torch.where(kind[None] > 0.5, l1, dv)


@torch.no_grad()
def match(logit, pt, valid, gt, ngt, w_pt=5.0, w_cls=2.0, kind=None, axis=None):
    """Hungarian per stack: cost = w_pt * point distance + w_cls * (focal pos cost - focal neg cost)."""
    p = logit.sigmoid()
    pos = 0.25 * (1 - p) ** 2 * -(p + 1e-8).log()
    neg = 0.75 * p ** 2 * -(1 - p + 1e-8).log()
    out = []
    for b in range(len(logit)):
        n = int(ngt[b])
        vi = valid[b].nonzero()[:, 0]
        if n == 0 or len(vi) == 0:
            out.append((vi[:0], vi[:0]))
            continue
        pd = pt_dist(pt[b, vi], gt[b, :n], None if kind is None else kind[b, :n], None if axis is None else axis[b])
        c = w_pt * pd + w_cls * (pos[b, vi] - neg[b, vi])[:, None]
        ri, ci = linear_sum_assignment(c.float().cpu().numpy())
        out.append((vi[torch.as_tensor(ri, device=vi.device)], torch.as_tensor(ci, device=vi.device)))
    return out


def set_losses(o, b, adj=0.0):
    tot, parts = 0.0, defaultdict(float)
    nall = max(float(b['ngt'].sum()), 1.0)
    kind, axis = b.get('gkind'), b.get('axis')
    for li, lo in enumerate(o['layers']):
        m = match(lo['logit'], lo['pt'], o['valid'], b['gt'], b['ngt'], kind=kind, axis=axis)
        tgt = torch.zeros_like(lo['logit'])
        lpt = lo['logit'].new_zeros(())
        ladj, nadj = lo['logit'].new_zeros(()), 0
        for bi, (si, gi) in enumerate(m):
            if len(si):
                tgt[bi, si] = 1.0
                if kind is None:
                    lpt = lpt + (lo['pt'][bi, si] - b['gt'][bi, gi]).abs().sum()
                else:
                    pd = pt_dist(lo['pt'][bi, si], b['gt'][bi, gi], kind[bi, gi], axis[bi] if axis is not None else None)
                    lpt = lpt + pd.diagonal().sum()
                if adj > 0 and len(si) >= 2:  # neighbour gaps along the chain axis, GT order (cf. CoLSR loss_neighbour)
                    vg = (b['gt'][bi, gi] * axis[bi]).sum(-1)
                    order = vg.argsort()
                    vp = (lo['pt'][bi, si] * axis[bi]).sum(-1)[order]
                    ladj = ladj + (vp.diff() - vg[order].diff()).abs().sum()
                    nadj += len(si) - 1
        v = o['valid']
        lf = sigmoid_focal_loss(lo['logit'][v], tgt[v], alpha=0.25, gamma=2.0, reduction='sum') / nall
        lpt = 5.0 * lpt / nall
        lsum = 0.25 * ((lo['logit'].sigmoid() * v).sum(1) - b['ngt'].float()).abs().mean()
        tot = tot + lf + lpt + lsum
        if adj > 0:
            ladj = adj * 5.0 * ladj / max(nadj, 1)
            tot = tot + ladj
        if li == len(o['layers']) - 1:
            parts.update(focal=lf.item(), pt=lpt.item(), setsum=lsum.item())
            if adj > 0:
                parts['adj'] = ladj.item()
    return tot, parts


def losses(o, b, adj=0.0):
    ls, parts = set_losses(o, b, adj)
    ld = F.mse_loss(o['dens'], b['dens'], reduction='sum') / o['dens'].shape[0] * 10.0
    ldsum = (o['dens'].flatten(1).sum(1) - b['npts']).abs().mean() * 0.1
    lcls = -(TH.soft_labels(b['count']) * o['logits'].log_softmax(1)).sum(1).mean()
    parts.update(dens=ld.item(), dsum=ldsum.item(), cls=lcls.item())
    return ls + ld + ldsum + lcls, parts


# ============================================================================================ eval
def summarise(recs):
    """train_head.summarise + a 'set' readout (round(sum p)) per group."""
    res = TH.summarise(recs)
    by = defaultdict(list)
    for r in recs:
        by['all'].append(r)
        by[r['dataset']].append(r)
    for k, rs in by.items():
        e = np.array([round(r['set']) - r['count'] for r in rs])
        res[k]['set'] = dict(mae=float(np.abs(e).mean()), exact=float((e == 0).mean()), off1=float((np.abs(e) <= 1).mean()),
                             bias=float(e.mean()))
    return res


@torch.no_grad()
def evaluate(model, loader, stacks, dev):
    model.eval()
    recs, nll_sum, n = [], 0.0, 0
    for b in loader:
        b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
        o = model(b)
        lp = o['logits'].log_softmax(1)
        tgt = (b['count'] - 1).clamp(0, KMAX - 1)
        nll_sum += F.nll_loss(lp, tgt, reduction='sum').item()
        n += len(tgt)
        prob = lp.exp()
        pc, conf = prob.argmax(1) + 1, prob.max(1).values
        ds = o['dens'].flatten(1).sum(1)
        pk = (o['p'] > 0.5).sum(1)
        for j in range(len(tgt)):
            st = stacks[int(b['row'][j])]
            recs.append(dict(row=int(b['row'][j]), dataset=st['dataset'], arrangement=st.get('arrangement'),
                             count=int(st['count']), cls=int(pc[j]), conf=float(conf[j]), dsum=float(ds[j]),
                             peaks=int(pk[j]), set=float(o['setsum'][j]), nq=int(b['q_mask'][j].sum())))
    model.train()
    return recs, nll_sum / max(n, 1)


def build_model(args, T):
    return QSet(T=T, nslot=args.get('nslot', 16), nlayer=args.get('nlayer', 4), handles=bool(args.get('handles')),
                qstrip=bool(args.get('qstrip')), recov=args.get('recov') or 'learned')


def data_opts(args, stacks):
    """QSetData options from run args (training: + handle targets; inference: geometry only)."""
    o = dict(qaug=bool(args.get('qaug')), rq_tag=args.get('rq') or None, nslot=args.get('nslot', 16),
             mask_aug=float(args.get('mask_aug') or 0.0),  # train-time only (QSetData applies it when train=True)
             geom=bool(args.get('handles') or args.get('qstrip') or (args.get('recov') == 'field') or args.get('adj')))
    if args.get('handles') and stacks is not None:
        o['handles'] = load_jsonl(f'{ROOT}/index/handles.jsonl')
        assert len(o['handles']) == len(stacks) and all(h['uid'] == s['uid'] for h, s in zip(o['handles'], stacks))
    return o


# ============================================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--train-sets', default='nonc2k')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=4e-4)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--nslot', type=int, default=16)
    ap.add_argument('--nlayer', type=int, default=4)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--max-train', type=int, default=0, help='smoke: subsample train / val stacks')
    ap.add_argument('--device', default='cuda')
    # v2
    ap.add_argument('--handles', action='store_true', help='handle-label / chain-axis matching, unbounded point offset')
    ap.add_argument('--qaug', action='store_true', help='query-space augmentation')
    ap.add_argument('--qstrip', action='store_true', help='oriented per-query strip evidence')
    ap.add_argument('--recov', default='learned', choices=['learned', 'field'])
    ap.add_argument('--adj', type=float, default=0.0, help='adjacency (neighbour-gap) loss weight')
    ap.add_argument('--rq', default='', help='per-ROI query cache tag (cache/<tag>, build_tokens --per-roi)')
    ap.add_argument('--qmax', type=int, default=QMAX)
    ap.add_argument('--select', default='nll', choices=['nll', 'set'], help="best.pth rule ('set' = min val set MAE, tie cls MAE)")
    ap.add_argument('--stop-epoch', type=int, default=0, help='kill tests: stop after this many epochs (schedule still --epochs)')
    ap.add_argument('--mask-aug', type=float, default=0.0, help='prob. of a deployment-like target-mask jitter per stack (train only)')
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out_dir = f'{ROOT}/runs/{a.run}'
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a), open(f'{out_dir}/args.json', 'w'), indent=1)
    frames = load_jsonl(f'{ROOT}/index/frames.jsonl')
    stacks = load_jsonl(f'{ROOT}/index/stacks.jsonl')
    tmeta = json.load(open(f'{ROOT}/cache/released_tokens/meta.json'))
    rvalid = np.fromfile(f'{ROOT}/cache/released_tokens/row_valid.u8', np.uint8)
    all_ds = sorted({s['dataset'] for s in stacks})
    tr_ds = set(all_ds) - {'c2k'} if a.train_sets == 'nonc2k' else set(all_ds) if a.train_sets == 'all' else set(a.train_sets.split(','))
    tr = [i for i, s in enumerate(stacks) if s['split'] == 'train' and s['dataset'] in tr_ds and s['points']]
    va = [i for i, s in enumerate(stacks) if s['split'] != 'train' and s['points']]
    assert all(rvalid[i] for i in tr + va), 'token cache lacks some train/val rows'
    if a.max_train:
        tr = random.Random(0).sample(tr, min(a.max_train, len(tr)))
        va = va[::max(1, len(va) // max(1, a.max_train // 4))]
    cnt = defaultdict(int)
    for i in tr:
        cnt[min(stacks[i]['count'], KMAX)] += 1
    w = [1.0 / cnt[min(stacks[i]['count'], KMAX)] ** 0.75 for i in tr]
    sampler = WeightedRandomSampler(w, num_samples=len(tr), replacement=True)
    opts = data_opts(vars(a), stacks)
    dtr, dva = QSetData(tr, stacks, frames, True, qmax=a.qmax, opts=opts), QSetData(va, stacks, frames, False, qmax=a.qmax, opts=opts)
    ltr = DataLoader(dtr, a.bs, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=a.workers > 0)
    lva = DataLoader(dva, a.bs, shuffle=False, num_workers=a.workers, pin_memory=True, persistent_workers=a.workers > 0)
    dev = torch.device(a.device)
    T = tmeta['n_caption_tokens']
    model = build_model(vars(a), T).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(ltr)
    warm = 2 * len(ltr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    log = open(f'{out_dir}/train.log', 'a')

    def P(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True); log.write(s + '\n'); log.flush()
    P(f'run {a.run} QSet train_sets {sorted(tr_ds)} n_train {len(tr)} n_val {len(va)} params {nparam / 1e6:.2f}M '
      f'(slots {a.nslot}, layers {a.nlayer}, T {T}) bs {a.bs} lr {a.lr} epochs {a.epochs} | v2: handles {a.handles} qaug {a.qaug} mask_aug {a.mask_aug} '
      f'qstrip {a.qstrip} recov {a.recov} adj {a.adj} rq {a.rq or "-"} qmax {a.qmax} select {a.select} stop {a.stop_epoch or "-"}')
    best, best_nll, hist = (1e9, 1e9, -1), (1e9, -1), []
    ck = lambda ep: {'model': ema.module.state_dict(), 'epoch': ep, 'args': vars(a), 'T': T, 'kind': 'qset'}  # noqa: E731
    for ep in range(a.stop_epoch or a.epochs):
        t0 = time.time()
        agg, tl, tg = defaultdict(float), 0.0, 0.0
        tq = time.time()
        for b in ltr:
            t1 = time.time(); tl += t1 - tq
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            o = model(b)
            loss, parts = losses(o, b, a.adj)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); ema.update_parameters(model)
            for k, v in parts.items():
                agg[k] += v
            tq = time.time(); tg += tq - t1
        nb = len(ltr)
        recs, nll = evaluate(ema.module, lva, stacks, dev)
        summ = summarise(recs)
        h = dict(epoch=ep, secs=round(time.time() - t0, 1), load_wait_s=round(tl, 1), step_s=round(tg, 1), lr=sched.get_last_lr()[0],
                 val_nll=nll, train={k: v / nb for k, v in agg.items()}, val=summ)
        hist.append(h)
        sa = summ['all']
        P(f"ep {ep:3d} {h['secs']}s (load-wait {tl:.0f}s) nll {nll:.3f} | cls mae {sa['cls']['mae']:.3f} exact {sa['cls']['exact']:.3f} | "
          f"dsum mae {sa['dsum']['mae']:.3f} | set mae {sa['set']['mae']:.3f} exact {sa['set']['exact']:.3f} bias {sa['set']['bias']:+.2f} | "
          f"p>0.5 mae {sa['peaks']['mae']:.3f} | train {', '.join(f'{k} {v / nb:.3f}' for k, v in agg.items())}")
        key = (sa['set']['mae'], sa['cls']['mae'], ep) if a.select == 'set' else (nll, 0.0, ep)
        if key[:2] < best[:2]:
            best = key
            torch.save(ck(ep), f'{out_dir}/best.pth')
            with open(f'{out_dir}/best_val_preds.jsonl', 'w') as f:
                for r in recs:
                    f.write(json.dumps(r) + '\n')
        if a.select != 'nll' and nll < best_nll[0]:
            best_nll = (nll, ep)
            torch.save(ck(ep), f'{out_dir}/best_nll.pth')
        json.dump(hist, open(f'{out_dir}/history.json', 'w'), indent=1)
    torch.save(ck(len(hist) - 1), f'{out_dir}/last.pth')
    final = dict(run=a.run, tag='released_tokens', kind='qset', train_sets=sorted(tr_ds), params=nparam, best_epoch=best[2],
                 select=a.select, best_key=list(best[:2]), best_val_nll=hist[best[2]]['val_nll'], best_val=hist[best[2]]['val'],
                 last_epoch=len(hist) - 1, last_val=hist[-1]['val'],
                 **({'best_nll_epoch': best_nll[1], 'best_nll_val': hist[best_nll[1]]['val']} if a.select != 'nll' else {}))
    json.dump(final, open(f'{out_dir}/final.json', 'w'), indent=1)
    P('FINAL', json.dumps({'best_epoch': best[2], 'all': hist[best[2]]['val']['all']}))


if __name__ == '__main__':
    main()
