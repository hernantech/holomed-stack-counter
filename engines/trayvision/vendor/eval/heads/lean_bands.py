"""lean_bands.py — per-tool lean bands from the axis-deviation structure tensor (render: results/orientation_v3/structure_tensor_axis_deviation.jpg).
Mac CPU, label-free, 97 + 57 frames, same kept islands as orientation_v3 (2026-10-27 late night).
Fine field: grey blurred sigma 0.8, Sobel 3, tensor window Gaussian sigma 1 (~3 px). Island axis = sigma-3 ST axis over the mask (as v2).
Pixels: mask & coherence > 0.3 & SHANK band only (drops the ring-end 25 % of length, side from CoLSR ring boxes as v3, and the tip 10 %);
dev = tool direction - island axis, wrapped, kept |dev| <= 15 deg.
  1D  coherence-weighted histogram of dev (0.5 deg bins, Gaussian sigma 1 deg), peaks >= 2 deg apart at prominence 0.10/0.20/0.30 of max -> b1d_10/20/30
  2D  mean-shift on (dev / 2 deg, across-axis w / 20 px), <= 3000 px subsample, clusters holding >= 5 % of pixels; clusters whose dev centres
      lie within 2 deg merge into one lean band -> b2d. dev_sd = coherence-weighted sd of dev.
  python3 lean_bands.py   -> results/orientation_v3/lean_bands.csv, then prints the scoring"""
import os, sys, cv2, numpy as np, pandas as pd
from scipy.signal import find_peaks
from sklearn.cluster import MeanShift
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orientation_features_v2 as V
OUT = os.path.join(HERE, "results", "orientation_v3"); K19 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

def field(g, pre, s):
    if pre: g = cv2.GaussianBlur(g, (0, 0), pre)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), s); Jyy = cv2.GaussianBlur(gy * gy, (0, 0), s); Jxy = cv2.GaussianBlur(gx * gy, (0, 0), s)
    return 0.5 * np.arctan2(2 * Jxy, Jxx - Jyy) + np.pi / 2, np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / (Jxx + Jyy + 1e-6), (Jxx, Jyy, Jxy)

def bands(img_gray, mk_full, x, rng):
    H, W = mk_full.shape; ys, xs = np.where(mk_full); y0, x0 = max(ys.min() - 20, 0), max(xs.min() - 20, 0); y1, x1 = min(ys.max() + 20, H), min(xs.max() + 20, W)
    g = img_gray[y0:y1, x0:x1].astype(np.float32); m = mk_full[y0:y1, x0:x1] > 0
    _, _, (Jxx, Jyy, Jxy) = field(g, 0, 3); tg = 0.5 * np.arctan2(2 * Jxy[m].sum(), Jxx[m].sum() - Jyy[m].sum()); ax = np.array([-np.sin(tg), np.cos(tg)]); axang = np.arctan2(ax[1], ax[0])
    th, coh, _ = field(g, 0.8, 1)
    yy, xx = np.where(m); P = np.stack([xx, yy], 1).astype(np.float32); c0 = P.mean(0); t = (P - c0) @ ax; w = (P - c0) @ np.array([-ax[1], ax[0]]); L = np.ptp(t)
    dm = cv2.dilate(mk_full, K19); bx = [b for b in x.get("viz", {}).get("boxes", []) if b[4] > 0.40 and dm[min(max(int((b[1] + b[3]) / 2), 0), H - 1), min(max(int((b[0] + b[2]) / 2), 0), W - 1)]]
    sgn = (np.sign(np.mean([(np.array([(b[0] + b[2]) / 2 - x0, (b[1] + b[3]) / 2 - y0]) - c0) @ ax for b in bx])) or 1.0) if bx else 1.0
    tr = t * sgn; lo, hi = tr.min(), tr.max(); shank = (tr > lo + 0.10 * L) & (tr < hi - 0.25 * L)
    dev = np.degrees(((th[yy, xx] - axang) + np.pi / 2) % np.pi - np.pi / 2); cw = coh[yy, xx]
    sel = shank & (cw > 0.3) & (np.abs(dev) <= 15); o = dict(n_px=int(sel.sum()), ring_side="boxes" if bx else "none")
    if sel.sum() < 100: return {**o, "b1d_10": 0, "b1d_20": 0, "b1d_30": 0, "b2d": 0, "dev_sd": np.nan}
    d, wt, ww = dev[sel], cw[sel], w[sel]; o["dev_sd"] = round(float(np.sqrt(np.average((d - np.average(d, weights=wt)) ** 2, weights=wt))), 2)
    h = np.bincount(np.clip(((d + 15) / 0.5).astype(int), 0, 59), wt, 60); k = np.exp(-0.5 * (np.arange(-4, 5) / 2.0) ** 2); h = np.convolve(h, k / k.sum(), "same"); h /= h.max()
    for pr in (0.10, 0.20, 0.30): o[f"b1d_{int(pr * 100)}"] = len(find_peaks(np.r_[0, h, 0], prominence=pr, distance=4)[0])
    idx = rng.choice(len(d), min(3000, len(d)), replace=False); Z = np.stack([d[idx] / 2.0, ww[idx] / 20.0], 1)
    lab = MeanShift(bandwidth=1.0, bin_seeding=True).fit_predict(Z); cs = [np.median(d[idx][lab == k]) for k in np.unique(lab) if (lab == k).mean() >= 0.05]
    cs = np.sort(cs); o["b2d"] = int(1 + (np.diff(cs) >= 2).sum()) if len(cs) else 0
    return o

if __name__ == "__main__":
    rng = np.random.default_rng(0); rows = []
    for day, snap, state, truth, plc, fp, masks, stacks in list(V.frames_1024()) + list(V.frames_1027()):
        gray = cv2.cvtColor(cv2.imread(fp), cv2.COLOR_BGR2GRAY); H, W = gray.shape
        info = [(mm, int(mm.sum()), *(lambda ys, xs: ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2))(*np.where(mm))) for mm in masks if mm.sum() > 0]
        for x in stacks:
            if not V.kept(x, W, H) or not info: continue
            rc = ((x["roi"][0] + x["roi"][2]) / 2, (x["roi"][1] + x["roi"][3]) / 2); cand = [i for i in info if i[1] == x["area"]] or info
            mk = min(cand, key=lambda i: np.hypot(i[2] - rc[0], i[3] - rc[1]))[0]
            rows.append(dict(day=day, snap=snap, state=state, area=x["area"], **bands(gray, mk, x, rng)))
    B = pd.DataFrame(rows); B.to_csv(os.path.join(OUT, "lean_bands.csv"), index=False)
    F = pd.read_csv(os.path.join(OUT, "frames.csv"), dtype={"snap": str}); I = pd.read_csv(os.path.join(OUT, "islands.csv"), dtype={"snap": str})
    B["snap"] = B.snap.astype(str); J = I[["day", "snap", "area", "ori_spread", "coherence", "n_enclosed", "plc", "truth_total", "n_isl"]].merge(B.drop(columns=["day", "state"]), on=["snap", "area"])
    pd.set_option("display.width", 220)
    print(J.groupby(["day", "plc"])[["b1d_10", "b1d_20", "b1d_30", "b2d", "dev_sd", "ori_spread"]].mean().round(2).assign(n=J.groupby(["day", "plc"]).size()))
    print("\nfanned + tumbled islands:"); print(J[J.plc.isin(["fanned", "tumbled"])].merge(F[["snap", "state"]], on="snap")[["state", "snap", "plc", "truth_total", "b1d_10", "b1d_20", "b1d_30", "b2d", "dev_sd", "ori_spread"]].to_string(index=False))
    fr = J.groupby("snap")[["b1d_10", "b1d_20", "b1d_30", "b2d", "dev_sd"]].max().reset_index(); G = F.merge(fr, on="snap", how="left")
    lab = G.placement.isin(["compact", "spread", "rings clipped"]); ft = G.placement.isin(["fanned", "tumbled"])
    tests = [("spread>=20", G.spr >= 20)] + [(f"{c}>1", G[c] > 1) for c in ("b1d_10", "b1d_20", "b1d_30", "b2d")] + [(f"dev_sd>={v}", G.dev_sd >= v) for v in (3, 4, 5)]
    print(f"\n{'flag':14s} | 10-24 catch/16  FA | 10-27 catch/8  FA | fanned+tumbled hit /9 | FA on compact/spread/clipped /57")
    for nm, f in tests:
        f = f.fillna(False); a = G.day == 1024; b = G.day == 1027
        print(f"{nm:14s} | {(f & a & G.miss).sum():5d}  {(f & a & ~G.miss).sum():5d}  | {(f & b & G.miss).sum():5d}  {(f & b & ~G.miss).sum():5d} | {(f & ft).sum():5d} | {(f & lab).sum():5d}")
