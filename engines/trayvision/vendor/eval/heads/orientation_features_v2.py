"""orientation_features_v2.py — one island per KEPT readout stack (1:1 with readout_rule.frame_total), both bench days (2026-10-27 evening).
Fixes v1's gate mismatch: v1 gated islands on the mask centroid and borrowed the NEAREST qq stack, so an island the readout gates out on its
ROI centre (10-27 top-right object, x = 0.93 W) still got counted. Here the island is joined to its stack exactly (qq `area` == mask px and
ROI centre == mask bbox centre, verified 10-27) and only stacks that pass the readout gate are kept.
Features per kept island:
  v1     ro, rings, heads, area, aspect (PCA), solidity, profile strength/peaks_p/valleys_p (stack_profile_count.profile_count), ring_px
  HOLE   drape = median colour of a ring just outside the hull; holes = hull & ~mask & drape-coloured; per hole component: circularity,
         elongation (minAreaRect) -> hole_frac (of hull), n_round (circ >= 0.6, elong <= 2.5), n_lane (elong >= 4), lane_frac, round_frac,
         n_enclosed (holes fully inside the mask = ring eyes seen flat)
  ST     structure tensor (Sobel, Gaussian sigma 3) over the mask: coherence = (l1-l2)/(l1+l2); tool axis = perpendicular to the dominant
         gradient; st_pca_deg = angle between ST axis and PCA axis; ori_spread = circular sd of local orientation (deg) over high-gradient
         mask pixels (fans spread, flush rows don't); profile re-run on the ST axis -> st_strength, st_peaks
  HEADS  heads_sd (6 heads), quinn = mean e of quinn_s*, quentin = mean e of quentin_last_s*, qq_split = |quinn - quentin|
  python3 orientation_features_v2.py   -> results/orientation_v2/islands.csv, frames.csv"""
import csv, glob, json, os, re, sys, cv2, numpy as np
from scipy.signal import find_peaks, savgol_filter
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from stack_profile_count import profile_count
R = os.path.join(HERE, "results"); OUT = os.path.join(R, "orientation_v2"); os.makedirs(OUT, exist_ok=True)
MIN_AREA, EDGE = 3000, 0.08

def kept(x, W, H):
    x0, y0, x1, y1 = x["roi"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return x.get("area", 0) >= MIN_AREA and EDGE * W <= cx <= (1 - EDGE) * W and EDGE * H <= cy <= (1 - EDGE) * H

def ro_of(x):
    r = int(x.get("rings") or 0); c = x.get("count"); return c if (c is not None and r <= 3) else (r if r > 0 else 1)

def profile_on_axis(gray, mk, ax, band=0.3, smooth=5, min_px=6):
    """stack_profile_count.profile_count with the tool axis given (ST) instead of PCA; returns (strength, peaks_p)."""
    ys, xs = np.where(mk > 0); pts = np.stack([xs, ys], 1).astype(np.float32); c = pts.mean(0); acr = np.array([-ax[1], ax[0]])
    t = (pts - c) @ ax; w = (pts - c) @ acr; L = t.max() - t.min(); sel = np.abs(t) < band * L / 2
    if sel.sum() < 50: return 0.0, 0
    wv = w[sel]; gv = gray[ys[sel], xs[sel]].astype(np.float32); bins = np.arange(np.floor(wv.min()), np.ceil(wv.max()) + 1); idx = np.digitize(wv, bins) - 1
    n = np.bincount(idx, None, len(bins)); prof = (np.bincount(idx, gv, len(bins)) / np.maximum(n, 1))[n > 0]
    if len(prof) < 2 * smooth + 3: return 0.0, 0
    sm = savgol_filter(prof, smooth if smooth % 2 else smooth + 1, 2); ac = np.correlate(sm - sm.mean(), sm - sm.mean(), "full")[len(sm) - 1:]; ac /= ac[0] + 1e-9
    apk, _ = find_peaks(ac, distance=min_px); p = int(apk[0]) if len(apk) else 0; strength = float(ac[p]) if p else 0.0
    rms = float(np.sqrt(np.mean((sm - sm.mean()) ** 2))) + 1e-6
    return strength, len(find_peaks(sm, prominence=0.5 * rms, distance=max(3, int(0.6 * p)) if p else min_px)[0])

def feats(img, gray, mk, x):
    H, W = gray.shape; ys, xs = np.where(mk); area = len(xs)
    pts = np.stack([xs, ys], 1).astype(np.float32); c = pts.mean(0); _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    Lal, Lac = float(np.ptp((pts - c) @ vt[0])), float(np.ptp((pts - c) @ vt[1]))
    cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); hull_pts = cv2.convexHull(np.vstack(cnts))
    hull = np.zeros_like(mk); cv2.fillPoly(hull, [hull_pts], 1); hull_a = int(hull.sum()); solidity = area / max(hull_a, 1)
    pr = profile_count(gray, mk) or dict(strength=0.0, peaks_p=0, valleys_p=0)
    # HOLE MAP
    ring = cv2.dilate(hull, np.ones((41, 41), np.uint8)) - hull; ring[mk > 0] = 0
    lab3 = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32); drape = np.median(lab3[ring > 0], 0) if ring.sum() > 100 else np.median(lab3[hull == 0], 0)
    spread = np.median(np.linalg.norm(lab3[ring > 0] - drape, axis=1)) if ring.sum() > 100 else 8.0
    isdrape = (np.linalg.norm(lab3 - drape, axis=2) < max(12.0, 3 * spread)).astype(np.uint8)
    holes = (hull > 0) & (mk == 0) & (isdrape > 0); holes = cv2.morphologyEx(holes.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, hl, st, _ = cv2.connectedComponentsWithStats(holes); n_round = n_lane = 0; a_round = a_lane = 0
    for k in range(1, n):
        a = st[k, 4]
        if a < 60: continue
        hk = (hl == k).astype(np.uint8); cc, _ = cv2.findContours(hk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); per = cv2.arcLength(cc[0], True)
        (_, _), (rw, rh), _ = cv2.minAreaRect(cc[0]); el = max(rw, rh) / max(min(rw, rh), 1); circ = 4 * np.pi * a / max(per * per, 1)
        if circ >= 0.6 and el <= 2.5: n_round += 1; a_round += a
        elif el >= 4: n_lane += 1; a_lane += a
    inner, _ = cv2.findContours(mk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE); n_enc = sum(1 for h in inner if 80 < cv2.contourArea(h) < 0.05 * area) - len(cnts)
    # STRUCTURE TENSOR
    g = gray.astype(np.float32); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), 3); Jyy = cv2.GaussianBlur(gy * gy, (0, 0), 3); Jxy = cv2.GaussianBlur(gx * gy, (0, 0), 3)
    m = mk > 0; sxx, syy, sxy = Jxx[m].sum(), Jyy[m].sum(), Jxy[m].sum(); tr = sxx + syy; det = np.sqrt((sxx - syy) ** 2 + 4 * sxy ** 2)
    coh = float(det / (tr + 1e-9)); th_grad = 0.5 * np.arctan2(2 * sxy, sxx - syy); ax_st = np.array([-np.sin(th_grad), np.cos(th_grad)])   # tool axis ⟂ gradient
    st_pca = float(np.degrees(np.arccos(min(1.0, abs(float(ax_st @ vt[0]))))))
    loc = 0.5 * np.arctan2(2 * Jxy[m], Jxx[m] - Jyy[m]); en = (Jxx[m] + Jyy[m]); sel = en > np.percentile(en, 50)
    R2 = np.hypot(np.mean(np.cos(2 * loc[sel])), np.mean(np.sin(2 * loc[sel]))); ori_spread = float(np.degrees(np.sqrt(-2 * np.log(max(R2, 1e-6))) / 2))
    st_strength, st_peaks = profile_on_axis(gray, mk, ax_st)
    # HEADS
    hs = x.get("heads", []); e = [h["e"] for h in hs]; qn = [h["e"] for h in hs if h["head"].startswith("quinn")]; qt = [h["e"] for h in hs if h["head"].startswith("quentin")]
    return dict(area=area, aspect=round(Lal / max(Lac, 1), 2), solidity=round(solidity, 3), strength=round(pr["strength"], 3), peaks_p=pr["peaks_p"], valleys_p=pr["valleys_p"],
                rings=int(x.get("rings") or 0), heads=x.get("count") if x.get("count") is not None else "", ro=ro_of(x), ring_px=x.get("ring_px") or "",
                hole_frac=round(float(holes.sum()) / max(hull_a, 1), 3), n_round=n_round, n_lane=n_lane, round_frac=round(a_round / max(hull_a, 1), 3), lane_frac=round(a_lane / max(hull_a, 1), 3), n_enclosed=max(n_enc, 0),
                coherence=round(coh, 3), st_pca_deg=round(st_pca, 1), ori_spread=round(ori_spread, 1), st_strength=round(st_strength, 3), st_peaks=st_peaks,
                heads_sd=round(float(np.std(e)), 2) if e else "", quinn=round(float(np.mean(qn)), 2) if qn else "", quentin=round(float(np.mean(qt)), 2) if qt else "",
                qq_split=round(abs(np.mean(qn) - np.mean(qt)), 2) if qn and qt else "")

def frames_1024():
    truth = {r["snapshot"]: r for r in csv.DictReader(open(os.path.join(R, "live_session_2026-10-24/snapshots_graded.csv")))}
    html = open(os.path.join(R, "live_session_2026-10-24/app_eval_report_2026-10-26.html")).read()
    plc = {s: p for s, _, p in re.findall(r"<td>S(\d+)</td><td>(\d+)</td><td>\d+</td><td>([^<]*)</td>", html)}
    for snap, t in sorted(truth.items()):
        lab = cv2.imread(os.path.join(R, f"trayapp_v021_2026-10-26/labelmaps_sam3_c03/{snap}_cam102_raw.png"), cv2.IMREAD_UNCHANGED)
        jp = os.path.join(R, f"trayapp_v021_2026-10-26/json_qq_sam3_c03/{snap}_cam102_raw_count.json")
        masks = [(lab == k).astype(np.uint8) for k in np.unique(lab) if k]
        p = plc.get(t["state"], "—"); p = "unlabelled" if p in ("—", "") else p
        yield "1024", snap, t["state"], float(t["truth_total"]), p, os.path.join(HERE, f"landmark_real_v1/images/live_{snap}_cam102.png"), masks, (json.load(open(jp))["stacks"] if os.path.exists(jp) else [])

def frames_1027():
    D = os.path.join(R, "live_session_2026-10-27")
    for r in csv.DictReader(open(os.path.join(D, "INTERNAL_ours_vs_app_2026-10-27.csv"))):
        stem = f"{r['snapshot']}_cam102_raw"; q = os.path.join(D, "ours_sam3_orientation/qq", stem)
        masks = [(cv2.imread(m, 0) > 0).astype(np.uint8) for m in sorted(glob.glob(os.path.join(q, "m_*.png")))]
        jp = glob.glob(os.path.join(q, "*_count.json"))
        yield "1027", r["snapshot"], r["state"], float(r["truth"]), "unlabelled", os.path.join(D, "frames", stem + ".png"), masks, (json.load(open(jp[0]))["stacks"] if jp else [])

if __name__ == "__main__":
    I, F = [], []
    for day, snap, state, truth, plc, fp, masks, stacks in list(frames_1024()) + list(frames_1027()):
        img = cv2.imread(fp); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); H, W = gray.shape
        info = [(m, int(m.sum()), *(lambda ys, xs: ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2))(*np.where(m))) for m in masks if m.sum() > 0]
        reading = 0; isl = []
        for x in stacks:
            if not kept(x, W, H): continue
            reading += ro_of(x); rc = ((x["roi"][0] + x["roi"][2]) / 2, (x["roi"][1] + x["roi"][3]) / 2)
            cand = [i for i in info if i[1] == x["area"]] or info
            m = min(cand, key=lambda i: np.hypot(i[2] - rc[0], i[3] - rc[1]))[0] if cand else None
            if m is None: continue
            f = feats(img, gray, m, x); f.update(day=day, snap=snap, state=state, truth_total=truth, placement=plc); isl.append(f)
        I += isl
        F.append(dict(day=day, snap=snap, state=state, truth=truth, placement=plc, reading=reading, n_isl=len(isl)))
        print(day, snap, "reading", reading, "islands", len(isl), flush=True)
    for name, rows in (("islands.csv", I), ("frames.csv", F)):
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(OUT, name), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(len(F), "frames", len(I), "islands ->", OUT)
