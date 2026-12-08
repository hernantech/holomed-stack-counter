#!/usr/bin/env python
"""DEIMv2-style two-stream stack-count head on cached CoLSR features + orientation-field crops.

Semantic stream: cached CoLSR maps (s4 Swin stage-0 128ch @1/4, s8/s16 text-conditioned
encoder memory 256ch @1/8, 1/16) + a detection heat map rendered from CoLSR's 900 boxes.
Detail stream: orientation-field crop (c2, s2, log-energy, fg, grey, target mask) through an
STA-like strided conv stem to the same three scales. Per-scale concat + 1x1 fusion
(as Deimv2DINOv3ConvEncoder), top-down FPN, then three readouts:
  density map (sum = count), centre heatmap (peaks = count), count classifier (distribution).
Layout contract: colsr_fusion/WORKLOG.md "Shared layout".
"""
import argparse, json, math, os, time, random
from collections import defaultdict
import numpy as np
import cv2
cv2.setNumThreads(1)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

WORK = os.path.expanduser(os.environ.get('HOLOMED_WORK', '~/holomed'))
ROOT = os.environ.get('CF_ROOT', os.path.join(WORK, 'colsr_fusion'))
CEN_INT = False  # legacy centre target (deployed P1b); --cen-fix = CenterNet target (cell holding each point = 1)
G4, G8, G16, GF = 96, 48, 24, 384
KMAX = 25  # classifier classes: counts 1..KMAX


def fix_field_padding(fld, roi, W, H):
    """Out-of-image pixels are stored as 0 in every channel; after decoding c2=s2=-1 (coherence 1.41,
    invalid). Neutralise them: c2=s2=0, grey=0 (mean after centring). fld = decoded float (6,GF,GF)."""
    x0, y0, x1, y1 = roi
    side = x1 - x0
    g = (np.arange(GF, dtype=np.float32) + 0.5) / GF * side
    vx = (x0 + g >= 0) & (x0 + g < W)
    vy = (y0 + g >= 0) & (y0 + g < H)
    out = ~(vy[:, None] & vx[None, :])
    if out.any():
        fld[0][out] = 0.0
        fld[1][out] = 0.0
        fld[4][out] = 0.0
    return fld


def cache_channels(tag):
    """(C4, C8, C16) of cache/<tag>: PCA caches record K per level in meta.json."""
    mp = f'{ROOT}/cache/{tag}/meta.json'
    if os.path.exists(mp):
        lv = json.load(open(mp)).get('levels')
        if isinstance(lv, dict) and all(k in lv for k in ('s4', 's8', 's16')) and 'K' in lv['s4']:
            return lv['s4']['K'], lv['s8']['K'], lv['s16']['K']
    return 128, 256, 256


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


class StackSet(Dataset):
    mask_aug = 0.0  # prob. of replacing the exact target mask by a deployment-like one (set from --mask-aug)
    def __init__(self, tag, rows_idx, stacks, frames, train):
        self.rows_idx = rows_idx
        self.stacks = stacks
        self.frames = frames
        self.train = train
        self.tag = tag
        self.opened = False
        yy, xx = np.mgrid[0:G4, 0:G4].astype(np.float32) + 0.5
        self.yy, self.xx = yy, xx

    def _open(self):
        # opened lazily inside each DataLoader worker (never pickle a memmap)
        n, nf = len(self.stacks), len(self.frames)
        c = f'{ROOT}/cache/{self.tag}'
        c4, c8, c16 = cache_channels(self.tag)
        self.s4 = np.memmap(f'{c}/s4.f16', np.float16, 'r', shape=(n, c4, G4, G4))
        self.s8 = np.memmap(f'{c}/s8.f16', np.float16, 'r', shape=(n, c8, G8, G8))
        self.s16 = np.memmap(f'{c}/s16.f16', np.float16, 'r', shape=(n, c16, G16, G16))
        self.dets = np.memmap(f'{c}/dets.f16', np.float16, 'r', shape=(nf, 900, 5))
        self.field = np.memmap(f'{ROOT}/cache/field/field.u8', np.uint8, 'r', shape=(n, 6, GF, GF))
        self.opened = True

    def __len__(self):
        return len(self.rows_idx)

    def _gauss(self, pts, sigma, normalise):
        out = np.zeros((G4, G4), np.float32)
        for (u, v) in pts:
            g = np.exp(-((self.xx - u) ** 2 + (self.yy - v) ** 2) / (2 * sigma ** 2))
            if normalise:
                s = g.sum()
                if s > 1e-6:
                    out += g / s
            else:
                out = np.maximum(out, g)
                if CEN_INT:  # CenterNet target: the cell holding the point is exactly 1 (focal positives are gt >= 0.99)
                    iu, iv = int(math.floor(u)), int(math.floor(v))
                    if 0 <= iu < G4 and 0 <= iv < G4:
                        out[iv, iu] = 1.0
        return out

    def __getitem__(self, i):
        if not self.opened:
            self._open()
        r = self.rows_idx[i]
        st = self.stacks[r]
        fr = self.frames[st['frame_idx']]
        W, H = fr['width'], fr['height']
        x0, y0, x1, y1 = st['roi']
        side = x1 - x0
        s4 = self.s4[r].astype(np.float32)
        s8 = self.s8[r].astype(np.float32)
        s16 = self.s16[r].astype(np.float32)
        fld = self.field[r].astype(np.float32) / 255.0
        # field channels: c2, s2 back to [-1,1]; others [0,1]; grey centred
        fld[0] = fld[0] * 2 - 1
        fld[1] = fld[1] * 2 - 1
        fld[4] = (fld[4] - 0.5) / 0.25
        fld = fix_field_padding(fld, st['roi'], W, H)
        # CoLSR detection heat in ROI coords (G4 grid)
        d = self.dets[st['frame_idx']].astype(np.float32)
        cx, cy, sc = d[:, 0] * W, d[:, 1] * H, d[:, 4]
        u = (cx - x0) / side * G4
        v = (cy - y0) / side * G4
        keep = (sc > 0.1) & (u > -3) & (u < G4 + 3) & (v > -3) & (v < G4 + 3)
        heat = np.zeros((G4, G4), np.float32)
        for uu, vv, ss in zip(u[keep], v[keep], sc[keep]):
            g = ss * np.exp(-((self.xx - uu) ** 2 + (self.yy - vv) ** 2) / (2 * 1.5 ** 2))
            heat = np.maximum(heat, g)
        pts = [((px - x0) / side * G4, (py - y0) / side * G4) for px, py in st['points']]
        if self.train:
            s4, s8, s16, fld, heat, pts = self.augment(s4, s8, s16, fld, heat, pts)
        dens = self._gauss(pts, 1.5, True)
        cen = self._gauss(pts, 1.5, False)
        return dict(
            s4=torch.from_numpy(np.ascontiguousarray(s4)), s8=torch.from_numpy(np.ascontiguousarray(s8)),
            s16=torch.from_numpy(np.ascontiguousarray(s16)), field=torch.from_numpy(np.ascontiguousarray(fld)),
            heat=torch.from_numpy(np.ascontiguousarray(heat)[None]), dens=torch.from_numpy(dens[None]), cen=torch.from_numpy(cen[None]),
            count=torch.tensor(min(st['count'], KMAX), dtype=torch.long), npts=torch.tensor(len(pts), dtype=torch.float32),
            row=torch.tensor(r))

    def augment(self, s4, s8, s16, fld, heat, pts):
        # geometric: flips / rot90 on every spatial map; fix line-orientation encoding (c2, s2)
        k = random.randint(0, 3)
        hf = random.random() < 0.5
        maps = [s4, s8, s16, fld, heat[None]]
        def tf(a):
            if hf:
                a = a[..., ::-1]
            return np.rot90(a, k, axes=(-2, -1))
        maps = [tf(a) for a in maps]
        s4, s8, s16, fld, heat = maps[0], maps[1], maps[2], maps[3].copy(), maps[4][0]
        if hf:  # reflection: theta -> pi - theta  => s2 flips sign
            fld[1] = -fld[1]
        if k % 2 == 1:  # 90 deg rotation: 2*theta += 180 => c2, s2 both flip
            fld[0], fld[1] = -fld[0], -fld[1]
        # transform points identically (grid of size G4, cell centres)
        out = []
        for (u, v) in pts:
            if hf:
                u = G4 - u
            for _ in range(k):  # np.rot90 (counter-clockwise on (row, col)): (u, v) -> (v, G4 - u)
                u, v = v, G4 - u
            out.append((u, v))
        if self.mask_aug > 0 and random.random() < self.mask_aug:
            fld[5] = rough_mask(fld[5])
        # field photometric-style jitter
        g = random.uniform(0.7, 1.1)
        dth = math.radians(random.gauss(0, 3)) * 2
        c, s = fld[0] * g, fld[1] * g
        fld[0] = np.clip(c * math.cos(dth) - s * math.sin(dth), -1, 1)
        fld[1] = np.clip(c * math.sin(dth) + s * math.cos(dth), -1, 1)
        fld[2] = np.clip(fld[2] + random.uniform(-0.05, 0.05), 0, 1)
        if random.random() < 0.3:
            fld[3] = 0.0  # chroma FG dropout (real rims drop out of FG)
        fld[4] = fld[4] * random.uniform(0.8, 1.2) + random.uniform(-0.3, 0.3)
        # modality dropout (never both)
        r = random.random()
        if r < 0.1:
            s4, s8, s16, heat = s4 * 0, s8 * 0, s16 * 0, heat * 0
        elif r < 0.2:
            fld[:5] = 0.0
        return s4, s8, s16, fld, heat, out


def rough_mask(m):
    """Exact union-of-visible-members mask -> what a deployment mask looks like: a hand/detector polygon
    (convex hull, simplified, maybe grown), a loose segmentation (dilated), or a fragmented one (holes,
    like polygon AND fg_chroma on gold/dark parts). Targets are unchanged: still only the stack's members."""
    b = (m > 0.5).astype(np.uint8)
    if b.sum() == 0:
        return m
    r = random.random()
    if r < 0.45:
        cs, _ = cv2.findContours(b, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.approxPolyDP(cv2.convexHull(np.concatenate(cs)), random.uniform(1, 8), True)
        b = cv2.fillPoly(np.zeros_like(b), [hull], 1)
        if random.random() < 0.5:
            k = random.choice([3, 5, 7, 9, 13])
            b = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    elif r < 0.8:
        k = random.choice([5, 7, 9, 13, 17, 21])
        b = cv2.dilate(b, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    else:
        n = random.choice([6, 10, 16])
        noise = cv2.resize(np.random.rand(n, n).astype(np.float32), b.shape[::-1], interpolation=cv2.INTER_CUBIC)
        keep = (noise > random.uniform(0.15, 0.4)).astype(np.uint8)
        b2 = b * keep
        b = b2 if b2.sum() > 0.4 * b.sum() else b
    return b.astype(np.float32)


def gn(c):
    return nn.GroupNorm(8, c)


class CBA(nn.Sequential):
    def __init__(self, i, o, k=3, s=1):
        super().__init__(nn.Conv2d(i, o, k, s, k // 2, bias=False), gn(o), nn.GELU())


class Res(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.a = CBA(c, c)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, bias=False), gn(c))

    def forward(self, x):
        return F.gelu(x + self.b(self.a(x)))


class FusionHead(nn.Module):
    def __init__(self, c4=96, c8=128, c16=128, use_sem=True, use_field=True, cin=(128, 256, 256)):
        super().__init__()
        self.use_sem, self.use_field = use_sem, use_field
        # detail stream (STA-like): 384 -> 192 -> 96 -> 48 -> 24
        self.stem = nn.Sequential(CBA(6, 32, 3, 2), Res(32))
        self.d4 = nn.Sequential(CBA(32, 64, 3, 2), Res(64))
        self.d8 = nn.Sequential(CBA(64, 96, 3, 2), Res(96))
        self.d16 = nn.Sequential(CBA(96, 128, 3, 2))
        # semantic projections
        self.p4 = nn.Sequential(gn(cin[0]), nn.Conv2d(cin[0], 64, 1))
        self.p8 = nn.Sequential(gn(cin[1]), nn.Conv2d(cin[1], 96, 1))
        self.p16 = nn.Sequential(gn(cin[2]), nn.Conv2d(cin[2], 128, 1))
        # per-scale fusion: concat(sem, detail, mask[, heat]) -> 1x1 -> res
        self.f4 = nn.Sequential(CBA(64 + 64 + 1 + 1, c4, 1), Res(c4))
        self.f8 = nn.Sequential(CBA(96 + 96 + 1, c8, 1), Res(c8))
        self.f16 = nn.Sequential(CBA(128 + 128 + 1, c16, 1), Res(c16), Res(c16))
        # top-down FPN
        self.l8 = CBA(c16 + c8, c8)
        self.l4 = CBA(c8 + c4, c4)
        self.r4 = Res(c4)
        # readouts
        self.dens = nn.Sequential(CBA(c4, 64), nn.Conv2d(64, 1, 1))
        self.cen = nn.Sequential(CBA(c4, 64), nn.Conv2d(64, 1, 1))
        nn.init.constant_(self.cen[-1].bias, -2.19)
        nn.init.constant_(self.dens[-1].bias, -4.0)  # start near zero total density
        self.att8 = nn.Conv2d(c8, 1, 1)
        self.att16 = nn.Conv2d(c16, 1, 1)
        self.cls = nn.Sequential(nn.Linear(c8 + c16 + c4 + 1, 256), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(256, 128), nn.GELU(), nn.Linear(128, KMAX))

    def forward(self, b):
        fld = b['field']
        mask = fld[:, 5:6]
        if not self.use_field:
            fld = torch.cat([torch.zeros_like(fld[:, :5]), mask], 1)
        s4, s8, s16, heat = b['s4'], b['s8'], b['s16'], b['heat']
        if not self.use_sem:
            s4, s8, s16, heat = s4 * 0, s8 * 0, s16 * 0, heat * 0
        x = self.stem(fld)
        d4 = self.d4(x)
        d8 = self.d8(d4)
        d16 = self.d16(d8)
        m4 = F.adaptive_max_pool2d(mask, G4)
        m8 = F.adaptive_max_pool2d(mask, G8)
        m16 = F.adaptive_max_pool2d(mask, G16)
        f4 = self.f4(torch.cat([self.p4(s4), d4, m4, heat], 1))
        f8 = self.f8(torch.cat([self.p8(s8), d8, m8], 1))
        f16 = self.f16(torch.cat([self.p16(s16), d16, m16], 1))
        t8 = self.l8(torch.cat([F.interpolate(f16, size=G8, mode='bilinear', align_corners=False), f8], 1))
        t4 = self.r4(self.l4(torch.cat([F.interpolate(t8, size=G4, mode='bilinear', align_corners=False), f4], 1)))
        dens = F.softplus(self.dens(t4)) * 0.01  # per-cell density; sum = count
        cen = self.cen(t4)
        # masked attention pooling for the classifier (mask dilated so thin stacks keep support)
        def attpool(f, att, m):
            md = F.max_pool2d(m, 5, 1, 2)
            a = att(f).flatten(1) + (md.flatten(1) < 0.5).float() * -1e4
            w = a.softmax(1).unsqueeze(1)
            return (f.flatten(2) * w).sum(-1)
        z = torch.cat([attpool(t8, self.att8, m8), attpool(f16, self.att16, m16),
                       (t4 * F.max_pool2d(m4, 5, 1, 2)).flatten(2).sum(-1) / (G4 * G4 / 64),
                       torch.log1p(dens.flatten(1).sum(1, keepdim=True).detach())], 1)
        return dict(dens=dens, cen=cen, logits=self.cls(z))


def focal_center(pred, gt):
    p = pred.sigmoid().clamp(1e-4, 1 - 1e-4)
    pos = gt.ge(0.99).float()
    neg = 1 - pos
    pl = -torch.log(p) * (1 - p) ** 2 * pos
    nl = -torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    npos = pos.sum().clamp(min=1)
    return (pl.sum() + nl.sum()) / npos


def soft_labels(count, sigma=0.6):
    k = torch.arange(1, KMAX + 1, device=count.device).float()
    d = (k[None] - count[:, None].float()) ** 2
    t = torch.exp(-d / (2 * sigma ** 2))
    return t / t.sum(1, keepdim=True)


def losses(out, b):
    ld = F.mse_loss(out['dens'], b['dens'], reduction='sum') / out['dens'].shape[0] * 10.0
    lsum = (out['dens'].flatten(1).sum(1) - b['npts']).abs().mean() * 0.1
    lc = focal_center(out['cen'], b['cen'])
    lcls = -(soft_labels(b['count']) * out['logits'].log_softmax(1)).sum(1).mean()
    return ld + lsum + lc + lcls, dict(dens=ld.item(), dsum=lsum.item(), cen=lc.item(), cls=lcls.item())


@torch.no_grad()
def peaks(cen, thr=0.3):
    p = cen.sigmoid()
    mx = F.max_pool2d(p, 3, 1, 1)
    return ((p == mx) & (p > thr)).flatten(1).sum(1)


@torch.no_grad()
def evaluate(model, loader, stacks, device):
    model.eval()
    recs = []
    nll_sum, n = 0.0, 0
    for b in loader:
        b = {k: v.to(device, non_blocking=True) for k, v in b.items()}
        out = model(b)
        lp = out['logits'].log_softmax(1)
        tgt = (b['count'] - 1).clamp(0, KMAX - 1)
        nll_sum += F.nll_loss(lp, tgt, reduction='sum').item()
        n += len(tgt)
        prob = lp.exp()
        pc = prob.argmax(1) + 1
        conf = prob.max(1).values
        ds = out['dens'].flatten(1).sum(1)
        pk = peaks(out['cen'])
        for j in range(len(tgt)):
            st = stacks[int(b['row'][j])]
            recs.append(dict(row=int(b['row'][j]), dataset=st['dataset'], arrangement=st.get('arrangement'),
                             count=int(st['count']), cls=int(pc[j]), conf=float(conf[j]),
                             dsum=float(ds[j]), peaks=int(pk[j])))
    model.train()
    return recs, nll_sum / max(n, 1)


def summarise(recs):
    def stats(rs):
        if not rs:
            return {}
        out = {'n': len(rs)}
        for key, f in [('cls', lambda r: r['cls']), ('dsum', lambda r: round(r['dsum'])), ('peaks', lambda r: r['peaks'])]:
            e = np.array([f(r) - r['count'] for r in rs])
            out[key] = dict(mae=float(np.abs(e).mean()), exact=float((e == 0).mean()), off1=float((np.abs(e) <= 1).mean()),
                            bias=float(e.mean()))
        agree = np.array([(r['cls'] == round(r['dsum']) == r['peaks']) for r in rs])
        ok = np.array([r['cls'] == r['count'] for r in rs])
        out['agree_frac'] = float(agree.mean())
        out['exact_when_agree'] = float(ok[agree].mean()) if agree.any() else None
        big = [r for r in rs if r['count'] >= 3]
        if big:
            e = np.array([r['cls'] - r['count'] for r in big])
            out['cls_ge3'] = dict(n=len(big), mae=float(np.abs(e).mean()), exact=float((e == 0).mean()))
        return out
    res = {'all': stats(recs)}
    by = defaultdict(list)
    for r in recs:
        by[r['dataset']].append(r)
    for k, v in sorted(by.items()):
        res[k] = stats(v)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--train-sets', default='all', help="'all', 'nonc2k', or comma list of datasets")
    ap.add_argument('--run', required=True)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--bs', type=int, default=32)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=0.05)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no-sem', action='store_true')
    ap.add_argument('--no-field', action='store_true')
    ap.add_argument('--mask-aug', type=float, default=0.0, help='prob. of a deployment-like target mask (train only)')
    ap.add_argument('--density-bal', type=float, default=0.0, help='exponent for packing-density bin balancing (0 = off)')
    ap.add_argument('--cen-fix', action='store_true', help='corrected centre target (integer-cell positives); default = legacy (P1b)')
    ap.add_argument('--cen-legacy', action='store_true', help='no-op, kept for old command lines (legacy is the default)')
    ap.add_argument('--val-sets', default='all', help="'all' or comma list of datasets for val / checkpoint selection (LORO: leave the held-out set out)")
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    global CEN_INT
    CEN_INT = a.cen_fix
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    out_dir = f'{ROOT}/runs/{a.run}'
    os.makedirs(out_dir, exist_ok=True)
    json.dump(vars(a), open(f'{out_dir}/args.json', 'w'), indent=1)
    frames = load_jsonl(f'{ROOT}/index/frames.jsonl')
    stacks = load_jsonl(f'{ROOT}/index/stacks.jsonl')
    all_ds = sorted({s['dataset'] for s in stacks})
    if a.train_sets == 'all':
        tr_ds = set(all_ds)
    elif a.train_sets == 'nonc2k':
        tr_ds = set(all_ds) - {'c2k'}
    else:
        tr_ds = set(a.train_sets.split(','))
    tr = [i for i, s in enumerate(stacks) if s['split'] == 'train' and s['dataset'] in tr_ds and s['points']]
    va = [i for i, s in enumerate(stacks) if s['split'] != 'train' and s['points'] and (a.val_sets == 'all' or s['dataset'] in a.val_sets.split(','))]
    # count-balanced sampling (flattens the P(N) prior of each generator)
    cnt = defaultdict(int)
    for i in tr:
        cnt[min(stacks[i]['count'], KMAX)] += 1
    w = [1.0 / cnt[min(stacks[i]['count'], KMAX)] ** 0.75 for i in tr]
    if a.density_bal > 0:  # also flatten packing density (ROI side per instrument at 1080p); real stack ~44 px
        def dbin(i):
            s = stacks[i]; side = (s['roi'][2] - s['roi'][0]) * 1080 / frames[s['frame_idx']]['height']
            return int(np.digitize(side / max(s['count'], 1), [35, 50, 70, 100, 150]))
        dc = defaultdict(int)
        for i in tr:
            dc[dbin(i)] += 1
        w = [wi / dc[dbin(i)] ** a.density_bal for wi, i in zip(w, tr)]
        print('density bins', dict(sorted(dc.items())), flush=True)
    sampler = WeightedRandomSampler(w, num_samples=len(tr), replacement=True)
    dtr = StackSet(a.tag, tr, stacks, frames, True)
    dtr.mask_aug = a.mask_aug
    dva = StackSet(a.tag, va, stacks, frames, False)
    ltr = DataLoader(dtr, a.bs, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True,
                     persistent_workers=True)
    lva = DataLoader(dva, a.bs, shuffle=False, num_workers=a.workers, pin_memory=True, persistent_workers=True)
    dev = torch.device(a.device)
    cin = cache_channels(a.tag)
    model = FusionHead(use_sem=not a.no_sem, use_field=not a.no_field, cin=cin).to(dev)
    nparam = sum(p.numel() for p in model.parameters())
    ema = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.998))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(ltr)
    warm = 2 * len(ltr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    log = open(f'{out_dir}/train.log', 'a')
    def P(*x):
        s = ' '.join(str(y) for y in x)
        print(s, flush=True); log.write(s + '\n'); log.flush()
    P(f'cache channels {cin}')
    P(f'run {a.run} tag {a.tag} train_sets {sorted(tr_ds)} n_train {len(tr)} n_val {len(va)} params {nparam/1e6:.2f}M')
    best = (1e9, -1)
    hist = []
    step = 0
    for ep in range(a.epochs):
        t0 = time.time()
        agg = defaultdict(float)
        for b in ltr:
            b = {k: v.to(dev, non_blocking=True) for k, v in b.items()}
            out = model(b)
            loss, parts = losses(out, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step(); sched.step(); ema.update_parameters(model)
            step += 1
            for k, v in parts.items():
                agg[k] += v
        nb = len(ltr)
        recs, nll = evaluate(ema.module, lva, stacks, dev)
        summ = summarise(recs)
        h = dict(epoch=ep, secs=round(time.time() - t0, 1), lr=sched.get_last_lr()[0], val_nll=nll,
                 train={k: v / nb for k, v in agg.items()}, val=summ)
        hist.append(h)
        sa = summ['all']
        P(f"ep {ep:3d} {h['secs']}s nll {nll:.3f} | cls mae {sa['cls']['mae']:.3f} exact {sa['cls']['exact']:.3f} | "
          f"dsum mae {sa['dsum']['mae']:.3f} exact {sa['dsum']['exact']:.3f} | peaks mae {sa['peaks']['mae']:.3f} | "
          f"agree {sa['agree_frac']:.2f} | train {', '.join(f'{k} {v/nb:.3f}' for k, v in agg.items())}")
        if nll < best[0]:
            best = (nll, ep)
            torch.save({'model': ema.module.state_dict(), 'epoch': ep, 'args': vars(a)}, f'{out_dir}/best.pth')
            with open(f'{out_dir}/best_val_preds.jsonl', 'w') as f:
                for r in recs:
                    f.write(json.dumps(r) + '\n')
        json.dump(hist, open(f'{out_dir}/history.json', 'w'), indent=1)
    torch.save({'model': ema.module.state_dict(), 'epoch': a.epochs - 1, 'args': vars(a)}, f'{out_dir}/last.pth')
    final = dict(run=a.run, tag=a.tag, train_sets=sorted(tr_ds), params=nparam, best_epoch=best[1], best_val_nll=best[0],
                 best_val=hist[best[1]]['val'], last_val=hist[-1]['val'])
    json.dump(final, open(f'{out_dir}/final.json', 'w'), indent=1)
    P('FINAL', json.dumps({'best_epoch': best[1], 'all': hist[best[1]]['val']['all']}))


if __name__ == '__main__':
    main()
