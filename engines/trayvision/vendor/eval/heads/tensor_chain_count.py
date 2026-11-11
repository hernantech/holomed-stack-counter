r"""tensor_chain_count.py — Sean's idea (2026-10-28): similar tools stacked = a RECURRING SHAPE along the stacking direction. Use the
structure tensor to (1) find the stacking direction (dominant gradient direction across the tools), (2) rotate the island so tools run
vertical, (3) pick the BAND along the tools where the repeat is cleanest (max autocorrelation strength), (4) count peaks there and
(5) count repeats of a one-pitch SHAPE TEMPLATE by normalised cross-correlation ("chain").  Compared with the fixed-axis, fixed-band
profile_count on the same islands (fx 378 + live 97), same keep rule (min_area 3000, edge 0.08).
usage: python3 tensor_chain_count.py --out results/tensor_chain_2026-10-28 [--sources fx,live] [--bands 8] [--sheet 16]"""
import argparse, csv, glob, os, re, cv2, numpy as np
from scipy.signal import find_peaks, savgol_filter
from stack_profile_count import SRC, truth_live, profile_count

def tensor_orientation(gray, mk, sigma=1.0, rho=5.0):
    g = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, 3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, 3)
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), rho); Jyy = cv2.GaussianBlur(gy * gy, (0, 0), rho); Jxy = cv2.GaussianBlur(gx * gy, (0, 0), rho)
    m = mk > 0; sxx, syy, sxy = Jxx[m].sum(), Jyy[m].sum(), Jxy[m].sum()
    theta = 0.5 * np.arctan2(2 * sxy, sxx - syy)            # dominant GRADIENT direction = across the tools = stacking axis
    coh = float(np.sqrt((sxx - syy) ** 2 + 4 * sxy ** 2) / (sxx + syy + 1e-9))
    loc = 0.5 * np.arctan2(2 * Jxy[m], Jxx[m] - Jyy[m]); en = (Jxx[m] + Jyy[m]); sel = en > np.percentile(en, 50)
    R2 = np.hypot(np.mean(np.cos(2 * loc[sel])), np.mean(np.sin(2 * loc[sel]))); spread = float(np.degrees(np.sqrt(-2 * np.log(max(R2, 1e-6))) / 2))
    return float(theta), coh, spread, np.hypot(gx, gy)

def rotate_island(gray, mk, theta):
    ys, xs = np.where(mk > 0); x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
    g = gray[y0:y1, x0:x1]; m = mk[y0:y1, x0:x1].astype(np.uint8); h, w = m.shape; d = int(np.hypot(h, w)) + 4
    M = cv2.getRotationMatrix2D((w / 2, h / 2), np.degrees(theta), 1.0); M[0, 2] += d / 2 - w / 2; M[1, 2] += d / 2 - h / 2
    return cv2.warpAffine(g, M, (d, d), flags=cv2.INTER_LINEAR), cv2.warpAffine(m, M, (d, d), flags=cv2.INTER_NEAREST)

def band_profile(G, Mk, r0, r1):
    sub = G[r0:r1].astype(np.float32); sm_ = Mk[r0:r1] > 0; n = sm_.sum(0); prof = (sub * sm_).sum(0) / np.maximum(n, 1)
    keep = n > 0.3 * max(1, n.max())
    if keep.sum() < 15: return None
    idx = np.where(keep)[0]; prof = prof[idx.min():idx.max() + 1]; prof = np.where(keep[idx.min():idx.max() + 1], prof, np.nan)
    prof = np.interp(np.arange(len(prof)), np.where(~np.isnan(prof))[0], prof[~np.isnan(prof)]); return prof, idx.min()

def peaks_of(prof, min_px=6):
    if len(prof) < 15: return None
    sm = savgol_filter(prof, 5, 2); ac = np.correlate(sm - sm.mean(), sm - sm.mean(), "full")[len(sm) - 1:]; ac /= (ac[0] + 1e-9)
    apk, _ = find_peaks(ac, distance=min_px); period = int(apk[0]) if len(apk) else 0; strength = float(ac[period]) if period and period < len(ac) else 0.0
    rms = float(np.sqrt(np.mean((sm - sm.mean()) ** 2))) + 1e-6
    pk, _ = find_peaks(sm, prominence=0.5 * rms, distance=max(3, int(0.6 * period)) if period else min_px)
    return dict(sm=sm, period=period, strength=strength, peaks=len(pk), pk=pk, by_period=(round(len(sm) / period) if period else 0))

def chain_template(strip, period, pk, thr=0.5):
    """strip: 2D band (rows x cols) with tools vertical. template = the one-pitch-wide column block around the strongest peak;
    NCC along the stacking axis; count matches >= thr separated by >= 0.6 pitch."""
    if period < 4 or len(pk) == 0 or strip.shape[1] < 2 * period: return 0, None
    c = int(pk[len(pk) // 2]); half = period // 2; a, b = max(0, c - half), min(strip.shape[1], c + half)
    T = strip[:, a:b].astype(np.float32)
    if T.shape[1] < 4 or T.std() < 1e-3: return 0, None
    r = cv2.matchTemplate(strip.astype(np.float32), T, cv2.TM_CCOEFF_NORMED)[0]
    mp, _ = find_peaks(r, height=thr, distance=max(3, int(0.6 * period))); return len(mp), r

def whole_shape_chain(G, Mk, min_px=6, frac=0.25, min_lag=0):
    """Sean (2026-10-28): the WHOLE tool (metal shape + its highlight) repeats along the stack. Feature = gradient magnitude (edges +
    highlight rims) of the rotated island, masked; 2D normalised autocorrelation along the stacking axis x: r(d) = <F[:,d:], F[:,:-d]>.
    N identical repeats -> N-1 peaks at d = pitch, 2 pitch, ...; count = (#significant lag peaks) + 1. Pitch = first peak."""
    F = cv2.Sobel(G.astype(np.float32), cv2.CV_32F, 1, 0, 3); F = np.abs(F) * (Mk > 0); F -= F[Mk > 0].mean(); F *= (Mk > 0)
    W = F.shape[1]; cols = np.where((Mk > 0).any(0))[0]
    if len(cols) < 20: return 0, 0, None
    F = F[:, cols.min():cols.max() + 1]; W = F.shape[1]; r = np.zeros(W // 2)
    n0 = (F * F).sum() + 1e-9
    for d in range(1, W // 2):
        a, b = F[:, d:], F[:, :-d]; r[d] = (a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9)
    r[0] = 1.0; lo = max(min_px, int(0.6 * min_lag)) if min_lag else min_px
    # smooth across x at ~ a quarter pitch so the two edges of ONE tool do not register as a 3 px lattice (seen on the first sheet)
    if min_lag >= 8: r = savgol_filter(r, max(5, (int(min_lag / 4) // 2) * 2 + 1), 2)
    pk, pr = find_peaks(r[lo:], distance=lo, prominence=0.02); pk = pk + lo
    if len(pk) == 0: return 0, 0, r
    pitch = int(pk[0]); sig = [d for d, h in zip(pk, r[pk]) if h >= frac * r[pitch] and h > 0.05]
    # keep only peaks that continue the lattice (within 35 % of a multiple of the pitch)
    lat = [d for d in sig if abs(d / pitch - round(d / pitch)) < 0.35]
    return len(lat) + 1, pitch, r

def tensor_count(gray, mk, bands=8):
    th, coh, spread, gmag = tensor_orientation(gray, mk)
    G, Mk = rotate_island(gray, mk, th); ys = np.where(Mk.any(1))[0]
    if len(ys) < bands * 4: return None
    r0, r1 = ys.min(), ys.max() + 1; edges = np.linspace(r0, r1, bands + 1).astype(int); best = None; per_band = []
    for i in range(bands):
        bp = band_profile(G, Mk, edges[i], edges[i + 1])
        if bp is None: per_band.append(None); continue
        prof, off = bp; p = peaks_of(prof)
        if p is None: per_band.append(None); continue
        strip = G[edges[i]:edges[i + 1], off:off + len(prof)] * (Mk[edges[i]:edges[i + 1], off:off + len(prof)] > 0)
        ch, _ = chain_template(strip, p["period"], p["pk"]); p.update(band=i, chain=ch, off=off, rows=(edges[i], edges[i + 1])); per_band.append(p)
        if best is None or p["strength"] > best["strength"]: best = p
    if best is None: return None
    # whole-island (all bands) fallback and the median over the 3 strongest bands (robust to one bright rim)
    top3 = sorted([p for p in per_band if p], key=lambda p: -p["strength"])[:3]
    shape_n, shape_pitch, _ = whole_shape_chain(G, Mk, min_lag=best['period'])
    return dict(shape_chain=shape_n, shape_pitch=shape_pitch, theta=round(np.degrees(th), 1), coherence=round(coh, 3), spread=round(spread, 1), band=best["band"], strength=round(best["strength"], 3),
                period=best["period"], peaks_band=best["peaks"], chain_band=best["chain"], by_period=best["by_period"],
                peaks_top3=int(np.median([p["peaks"] for p in top3])), chain_top3=int(np.median([p["chain"] for p in top3])), G=G, Mk=Mk, best=best)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--sources", default="fx,live"); ap.add_argument("--bands", type=int, default=8)
    ap.add_argument("--sheet", type=int, default=16); ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rows = []; sheet = []
    for src in a.sources.split(","):
        fdir, mdir, mpat = SRC[src]
        for fp in sorted(glob.glob(os.path.join(fdir, "*.jpg")) + glob.glob(os.path.join(fdir, "live_*_cam102.png"))):
            stem = os.path.splitext(os.path.basename(fp))[0]
            if src == "live":
                m = re.search(r"live_(\d+_\d+)_cam102", stem)
                if not m: continue
                snap = m.group(1); mp = os.path.join(mdir, mpat.format(snap=snap)); truth = truth_live.get(snap)
            else:
                if stem.startswith("live"): continue
                mp = os.path.join(mdir, mpat.format(stem=stem)); mm = re.match(r"fx(\d+)_", stem); truth = int(mm.group(1)) if mm else None
            lab = cv2.imread(mp, cv2.IMREAD_UNCHANGED)
            if lab is None or truth is None: continue
            gray = cv2.cvtColor(cv2.imread(fp), cv2.COLOR_BGR2GRAY); H, W = gray.shape; acc = dict(profile=0, peaks_band=0, chain_band=0, peaks_top3=0, chain_top3=0, by_period=0, shape_chain=0); nisl = 0; cohs = []; strs = []
            for k in range(1, int(lab.max()) + 1):
                mk = (lab == k).astype(np.uint8)
                if mk.sum() < a.min_area: continue
                ys, xs = np.where(mk); cx, cy = xs.mean() / W, ys.mean() / H
                if min(cx, 1 - cx) < a.edge or min(cy, 1 - cy) < a.edge: continue
                pr = profile_count(gray, mk); tc = tensor_count(gray, mk, a.bands)
                if pr is None or tc is None: continue
                nisl += 1; acc["profile"] += pr["peaks_p"]
                for key in ("peaks_band", "chain_band", "peaks_top3", "chain_top3", "by_period", "shape_chain"): acc[key] += tc[key]
                cohs.append(tc["coherence"]); strs.append(tc["strength"])
                if len(sheet) < a.sheet and nisl == 1 and (truth >= 5): sheet.append((stem, truth, pr["peaks_p"], tc))
            if nisl == 0: continue
            rows.append(dict(src=src, frame=stem, truth=truth, islands=nisl, coherence=round(max(cohs), 3), strength=round(max(strs), 3), **acc))
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def score(name, key, R):
        e = np.array([r[key] - r["truth"] for r in R]); return f"{name:<16} n={len(R):>3} exact {np.mean(e == 0):>4.0%} ±1 {np.mean(abs(e) <= 1):>4.0%} ±2 {np.mean(abs(e) <= 2):>4.0%} MAE {abs(e).mean():.2f} bias {e.mean():+.2f}"
    lines = []
    for src in a.sources.split(","):
        R = [r for r in rows if r["src"] == src]; lines.append(f"== {src} ==")
        for key in ("profile", "peaks_top3", "shape_chain", "peaks_band", "chain_band", "by_period"): lines.append(score(key, key, R))
        for lo, hi, nm in ((0, 7, "truth<=7"), (8, 12, "truth 8-12"), (13, 99, "truth>=13")):
            Rb = [r for r in R if lo <= r["truth"] <= hi]
            if Rb: lines.append(f"  [{nm}] " + " | ".join(f"{k} ±1 {np.mean(abs(np.array([r[k]-r['truth'] for r in Rb]))<=1):.0%}" for k in ("profile", "peaks_top3", "shape_chain")))
    print("\n".join(lines)); open(os.path.join(a.out, "scores.txt"), "w").write("\n".join(lines) + "\n")
    if sheet:
        tiles = []
        for stem, truth, pp, tc in sheet:
            G, Mk, b = tc["G"], tc["Mk"], tc["best"]; vis = cv2.cvtColor(G, cv2.COLOR_GRAY2BGR); vis[Mk == 0] //= 3
            cv2.rectangle(vis, (0, b["rows"][0]), (vis.shape[1] - 1, b["rows"][1]), (0, 200, 255), 1)
            for x in b["pk"]: cv2.line(vis, (int(b["off"] + x), b["rows"][0]), (int(b["off"] + x), b["rows"][1]), (0, 0, 255), 1)
            s = 440 / max(vis.shape[:2]); vis = cv2.resize(vis, None, fx=s, fy=s); t = np.zeros((500, 460, 3), np.uint8); t[56:56 + vis.shape[0], :vis.shape[1]] = vis
            cv2.putText(t, stem[:30], (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
            cv2.putText(t, f"truth {truth} profile {pp} | top3 {tc['peaks_top3']} shape-chain {tc['shape_chain']} (pitch {tc['shape_pitch']})", (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            cv2.putText(t, f"theta {tc['theta']} coh {tc['coherence']} spread {tc['spread']} s {tc['strength']}", (4, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1); tiles.append(t)
        cols = 4; rws = (len(tiles) + cols - 1) // cols; S = np.zeros((rws * 500, cols * 460, 3), np.uint8)
        for i, t in enumerate(tiles): r_, c_ = divmod(i, cols); S[r_ * 500:(r_ + 1) * 500, c_ * 460:(c_ + 1) * 460] = t
        cv2.imwrite(os.path.join(a.out, "sheet.jpg"), S, [cv2.IMWRITE_JPEG_QUALITY, 88])
