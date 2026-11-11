"""orientation_v3.py — what else the structure tensor says per kept SAM 3 island, label-free, Mac CPU (2026-10-27 night).
Islands = orientation_features_v2 (1:1 with kept readout stacks, 10-24 x97 + 10-27 x57). ST = Sobel + Gaussian sigma 3 (as v2) unless noted.
  1 DIRECTION PEAKS  coherence-weighted histogram of local tool direction (36 bins / 180 deg, circular Gaussian smooth 1 bin) over the
                     high-energy half of the mask; peaks counted at prominence 0.10 / 0.20 / 0.30 of the max -> dir_pk10/20/30, dir_sep (deg
                     between the two strongest peaks).
  2 RING WINDING     index of the gradient-orientation field around a circle of radius r (32 samples, doubled angle, sum of wrapped steps / 4pi)
                     on a stride-3 grid (sigma-2 field); a round ring eye (gradient radial) gives +1. r = 0.15 / 0.25 x ring_px (CoLSR ring
                     size, 70 px if absent); a loop counts only if >= 60 % of its samples lie in the mask dilated 31 px and their mean
                     coherence >= 0.25. Ring centres = components of |index - 1| < 0.3 (>= 3 cells) -> wind_r15, wind_r25. An eye seen
                     at an angle is a slit and splits into two +1/2 defects, so point defects at r = 5 are counted too -> def_p, def_m, def_net.
  3 DRAPE WEAVE      fine ST (Sobel, sigma 1.5) on the drape band just outside the hull: dominant weave direction(s) + coherence. Inside the hull,
                     drape texture = |dir - weave| < 15 deg and coherence >= 0.7 x drape-band median -> tex_hole map; compared with v2's
                     colour hole map (hull & ~mask & drape colour): IoU, tex lane_frac / n_enclosed vs colour. gold_frac = mask px with
                     HSV hue 12-35 (OpenCV units), sat > 90, val > 90.
  4 FLOW PATHS       ring end = side of the ST axis holding the CoLSR ring-box centres (fallback: wider end band). Seeds every 3 px across
                     the tip band (t in 10-20 % of length from the tip); streamlines follow the sigma-3 tool-direction field (sign kept
                     continuous, 1.5 px steps, stop after 4 off-mask steps) to the mid line; crossings clustered with gap g px, clusters
                     of >= m seeds -> flow_g{3,5,8}_m{1,2}.
  python3 orientation_v3.py   -> results/orientation_v3/{islands,frames}.csv + winding_detail.csv"""
import os, sys, cv2, numpy as np, pandas as pd
from scipy.signal import find_peaks
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orientation_features_v2 as V
OUT = os.path.join(HERE, "results", "orientation_v3"); os.makedirs(OUT, exist_ok=True)
K19 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

def st(g, s):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), s); Jyy = cv2.GaussianBlur(gy * gy, (0, 0), s); Jxy = cv2.GaussianBlur(gx * gy, (0, 0), s)
    tr = Jxx + Jyy; d = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2)
    phi = 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy)                      # gradient orientation
    return phi, d / (tr + 1e-6), tr                                  # phi, coherence, energy

def dir_hist(theta, w, bins=36):
    h = np.bincount(((np.mod(theta, np.pi) / np.pi) * bins).astype(int) % bins, w, bins)
    k = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2); h = np.convolve(np.r_[h[-3:], h, h[:3]], k / k.sum(), "same")[3:-3]
    return h / (h.max() + 1e-9)

def circ_peaks(h, prom):
    hh = np.r_[h, h, h]; p, pr = find_peaks(hh, prominence=prom); keep = (p >= len(h)) & (p < 2 * len(h))
    return p[keep] - len(h), pr["prominences"][keep]

def winding(phi, coh, mk, r, stride=3, K=32):
    H, W = mk.shape; a = np.linspace(0, 2 * np.pi, K, endpoint=False); dy = np.round(r * np.sin(a)).astype(int); dx = np.round(r * np.cos(a)).astype(int)
    ys, xs = np.mgrid[r:H - r:stride, r:W - r:stride]
    if ys.size == 0: return np.zeros((0, 0)), ys, xs
    P = np.stack([2 * phi[ys + dy[k], xs + dx[k]] for k in range(K)], -1); M = np.stack([mk[ys + dy[k], xs + dx[k]] for k in range(K)], -1) > 0
    C = np.stack([coh[ys + dy[k], xs + dx[k]] for k in range(K)], -1)
    d = np.diff(np.concatenate([P, P[..., :1]], -1), axis=-1); d = (d + np.pi) % (2 * np.pi) - np.pi; idx = d.sum(-1) / (4 * np.pi)
    ok = (M.mean(-1) >= 0.6) & ((C * M).sum(-1) / np.maximum(M.sum(-1), 1) >= 0.25)
    return np.where(ok, idx, 0.0), ys, xs

def ring_centres(idx):
    hit = (np.abs(idx - 1) < 0.3).astype(np.uint8); n, lab, s, c = cv2.connectedComponentsWithStats(hit, connectivity=8)
    return [c[k] for k in range(1, n) if s[k, 4] >= 3]

def trace(theta, mk, seeds, a_ring, c0, step=1.5, maxit=1500):
    H, W = mk.shape; vx, vy = np.cos(theta), np.sin(theta); acr = np.array([-a_ring[1], a_ring[0]]); out = []
    for p in seeds:
        p = p.astype(float); prev = a_ring.copy(); off = 0; tprev = (p - c0) @ a_ring
        for _ in range(maxit):
            i, j = int(round(p[1])), int(round(p[0]))
            if not (0 <= i < H and 0 <= j < W): break
            v = np.array([vx[i, j], vy[i, j]]); v = v if v @ prev >= 0 else -v; p = p + step * v; prev = v
            off = 0 if mk[min(max(int(round(p[1])), 0), H - 1), min(max(int(round(p[0])), 0), W - 1)] else off + 1
            if off > 4: break
            t = (p - c0) @ a_ring
            if tprev < 0 <= t: out.append(float((p - c0) @ acr)); break
            tprev = t
    return np.sort(np.array(out))

def clusters(w, gap, m):
    if len(w) == 0: return 0
    br = np.r_[0, np.where(np.diff(w) > gap)[0] + 1, len(w)]; return int(sum((br[k + 1] - br[k]) >= m for k in range(len(br) - 1)))

def island(img, gray, mk_full, x):
    ys, xs = np.where(mk_full); pad = 60; H, W = gray.shape
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad, H), max(xs.min() - pad, 0), min(xs.max() + pad, W)
    g = gray[y0:y1, x0:x1].astype(np.float32); mk = mk_full[y0:y1, x0:x1]; im = img[y0:y1, x0:x1]; m = mk > 0
    phi, coh, en = st(g, 3); theta = phi + np.pi / 2
    # 1 direction peaks
    sel = m & (en > np.percentile(en[m], 50)); h = dir_hist(theta[sel], coh[sel]); o = {}
    for pr in (0.10, 0.20, 0.30): o[f"dir_pk{int(pr * 100)}"] = len(circ_peaks(h, pr)[0])
    p, prm = circ_peaks(h, 0.10); top = p[np.argsort(-prm)][:2]
    o["dir_sep"] = round(float(min(abs(top[0] - top[1]), 36 - abs(top[0] - top[1])) * 5), 1) if len(top) == 2 else 0.0
    # 2 ring winding (sigma-2 field; loops may cross the eye, so the region is the mask dilated 31 px)
    ph2, co2, _ = st(g, 2); md = cv2.dilate(mk, np.ones((31, 31), np.uint8)); rpx = float(x.get("ring_px") or 70); wd = {}
    for f in (0.15, 0.25):
        idx, gy, gx = winding(ph2, co2, md, max(int(round(f * rpx)), 4)); cs = ring_centres(idx) if idx.size else []
        o[f"wind_r{int(f * 100)}"] = len(cs); wd[f] = [(x0 + gx[0, 0] + 3 * c[0], y0 + gy[0, 0] + 3 * c[1]) for c in cs] if idx.size else []
    idx, gy, gx = winding(ph2, co2, md, 5, stride=2)                  # point defects: +1/2 (line ends, slit-eye ends), -1/2 (junctions)
    for nm, v in (("def_p", 0.5), ("def_m", -0.5)):
        hit = (np.abs(idx - v) < 0.2).astype(np.uint8); n, _, s_, _ = cv2.connectedComponentsWithStats(hit); o[nm] = int((s_[1:, 4] >= 2).sum())
    o["def_net"] = o["def_p"] - o["def_m"]
    # 3 drape weave (fine ST)
    phf, chf, enf = st(g, 1.5); thf = phf + np.pi / 2
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); hull = np.zeros_like(mk); cv2.fillPoly(hull, [cv2.convexHull(np.vstack(cnts))], 1)
    band = (cv2.dilate(hull, np.ones((41, 41), np.uint8)) - hull) > 0; band &= ~m
    hd = dir_hist(thf[band], chf[band]); wp, wpr = circ_peaks(hd, 0.2); wdirs = (wp[np.argsort(-wpr)][:2] + 0.5) * np.pi / 36
    cmed = float(np.median(chf[band])); o.update(weave_coh=round(cmed, 3), weave_n=len(wp), weave_deg=";".join(f"{np.degrees(d):.0f}" for d in wdirs))
    dd = np.min([np.abs(((thf - d) + np.pi / 2) % np.pi - np.pi / 2) for d in wdirs], 0) if len(wdirs) else np.full(g.shape, np.pi)
    tex = (hull > 0) & (dd < np.radians(15)) & (chf >= 0.7 * cmed); tex = cv2.morphologyEx(tex.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    lab3 = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32); drape = np.median(lab3[band], 0); spr = np.median(np.linalg.norm(lab3[band] - drape, axis=1))
    col = (hull > 0) & ~m & (np.linalg.norm(lab3 - drape, axis=2) < max(12.0, 3 * spr)); col = cv2.morphologyEx(col.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    hull_a = max(int(hull.sum()), 1); texo = tex & ~m
    o.update(tex_frac=round(texo.sum() / hull_a, 3), col_frac=round(col.sum() / hull_a, 3), tex_col_iou=round((texo & col).sum() / max((texo | col).sum(), 1), 3),
             tex_in_mask=round((tex & m).sum() / max(m.sum(), 1), 3))
    def lanes_enc(hm):
        n, hl, s, _ = cv2.connectedComponentsWithStats(hm.astype(np.uint8)); la = 0; enc = 0; ring_out = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        for k in range(1, n):
            if s[k, 4] < 60: continue
            cc, _ = cv2.findContours((hl == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); (_, _), (rw, rh), _ = cv2.minAreaRect(cc[0])
            if max(rw, rh) / max(min(rw, rh), 1) >= 4: la += s[k, 4]
            bx, by, bw, bh = s[k, :4]; edge = (hl == k); rim = cv2.dilate(edge.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0; rim &= ~edge
            if rim.sum() and m[rim].mean() > 0.9: enc += 1                 # hole ringed by metal = eye seen flat
        return round(la / hull_a, 3), enc
    o["tex_lane_frac"], o["tex_enclosed"] = lanes_enc(texo); o["col_lane_frac"], o["col_enclosed"] = lanes_enc(col)
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV); gm = (hsv[..., 0] >= 12) & (hsv[..., 0] <= 35) & (hsv[..., 1] > 90) & (hsv[..., 2] > 90); o["gold_frac"] = round(float((gm & m).sum() / max(m.sum(), 1)), 3)
    # 4 flow paths
    yy, xx = np.where(m); pts = np.stack([xx, yy], 1).astype(np.float32); c0 = pts.mean(0)
    jxy = cv2.GaussianBlur(cv2.Sobel(g, cv2.CV_32F, 1, 0) * cv2.Sobel(g, cv2.CV_32F, 0, 1), (0, 0), 3)[m].sum()
    jxx = cv2.GaussianBlur(cv2.Sobel(g, cv2.CV_32F, 1, 0) ** 2, (0, 0), 3)[m].sum(); jyy = cv2.GaussianBlur(cv2.Sobel(g, cv2.CV_32F, 0, 1) ** 2, (0, 0), 3)[m].sum()
    tg = 0.5 * np.arctan2(2 * jxy, jxx - jyy); ax = np.array([-np.sin(tg), np.cos(tg)])            # ST tool axis, same as v2
    t = (pts - c0) @ ax; L = np.ptp(t); acr = np.array([-ax[1], ax[0]]); wv = (pts - c0) @ acr
    dm = cv2.dilate(mk_full, K19); bx = [b for b in x.get("viz", {}).get("boxes", []) if b[4] > 0.40 and dm[min(max(int((b[1] + b[3]) / 2), 0), H - 1), min(max(int((b[0] + b[2]) / 2), 0), W - 1)]]
    if bx: sgn = np.sign(np.mean([(np.array([(b[0] + b[2]) / 2 - x0, (b[1] + b[3]) / 2 - y0]) - c0) @ ax for b in bx])) or 1.0; o["ring_end_src"] = "boxes"
    else:
        wid = lambda s_: np.ptp(wv[s_ * t > 0.35 * L]) if (s_ * t > 0.35 * L).sum() > 10 else 0; sgn = 1.0 if wid(1) >= wid(-1) else -1.0; o["ring_end_src"] = "width"
    a_ring = sgn * ax; tr_ = t * sgn; tip = tr_.min(); sb = (tr_ > tip + 0.10 * L) & (tr_ < tip + 0.20 * L)
    seeds = []
    if sb.sum():
        wb = np.floor(wv[sb] / 3).astype(int); P = pts[sb]
        for k in np.unique(wb): seeds.append(P[wb == k][len(P[wb == k]) // 2])
    cr = trace(theta, mk, np.array(seeds), a_ring, c0) if seeds else np.array([])
    o["n_seeds"], o["n_cross"] = len(seeds), len(cr)
    for gp in (3, 5, 8):
        for mm in (1, 2): o[f"flow_g{gp}_m{mm}"] = clusters(cr, gp, mm)
    return o, wd

if __name__ == "__main__":
    rows, det = [], []
    for day, snap, state, truth, plc, fp, masks, stacks in list(V.frames_1024()) + list(V.frames_1027()):
        img = cv2.imread(fp); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); H, W = gray.shape
        info = [(mm, int(mm.sum()), *(lambda ys, xs: ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2))(*np.where(mm))) for mm in masks if mm.sum() > 0]
        for x in stacks:
            if not V.kept(x, W, H) or not info: continue
            rc = ((x["roi"][0] + x["roi"][2]) / 2, (x["roi"][1] + x["roi"][3]) / 2); cand = [i for i in info if i[1] == x["area"]] or info
            mk = min(cand, key=lambda i: np.hypot(i[2] - rc[0], i[3] - rc[1]))[0]; o, wd = island(img, gray, mk, x)
            o.update(day=day, snap=snap, state=state, area=x["area"]); rows.append(o)
            for f, cs in wd.items(): det += [dict(day=day, snap=snap, area=x["area"], r=f, x=round(float(c[0]), 1), y=round(float(c[1]), 1)) for c in cs]
        print(day, snap, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "islands_raw.csv"), index=False); pd.DataFrame(det).to_csv(os.path.join(OUT, "winding_detail.csv"), index=False)
    print(len(rows), "islands ->", OUT)
