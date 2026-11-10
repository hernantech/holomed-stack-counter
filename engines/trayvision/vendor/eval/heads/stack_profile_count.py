"""stack_profile_count.py — UNSUPERVISED peaks-and-valleys count for a compact stack (Sean's idea, 2026-10-27).
Per SAM 3 island: PCA → tool axis (long) and stacking axis (across). Take a band of the island at the SHANK region (--band of the length,
centred at --at from the tip end is unknown so we use the island centre), project the grey image onto the across-axis (mean along the
tool axis inside the mask), smooth, and count peaks with prominence >= --prom * profile range and spacing >= --min-px.
Also reports the autocorrelation period estimate (width / period). No labels needed. Truth: fx from the filename, live from snapshots_graded.csv.
  python3 stack_profile_count.py --out results/stack_profile_v1 [--sources fx,live]"""
import argparse, csv, glob, os, re, sys, cv2, numpy as np
from scipy.signal import find_peaks, savgol_filter
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "results/stack_profile_v1")); ap.add_argument("--sources", default="fx,live")
ap.add_argument("--band", type=float, default=0.3); ap.add_argument("--prom", type=float, default=0.08); ap.add_argument("--min-px", type=int, default=6); ap.add_argument("--smooth", type=int, default=5)
ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08); ap.add_argument("--sheet-n", type=int, default=12)
if __name__ != "__main__":
    a = None
else:
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
SRC = {"fx": (os.path.join(HERE, "results/fx_frames"), os.path.join(HERE, "results/fx_sam3_c03_labelmaps"), "{stem}.png"),
       "live": (os.path.join(HERE, "landmark_real_v1/images"), os.path.join(HERE, "results/trayapp_v021_2026-10-26/labelmaps_sam3_c03"), "{snap}_cam102_raw.png")}
truth_live = {r["snapshot"]: int(r["truth_total"]) for r in csv.DictReader(open(os.path.join(HERE, "results/live_session_2026-10-24/snapshots_graded.csv"))) if r["truth_total"].strip()}
def profile_count(gray, mk, band=0.3, prom=0.08, min_px=6, smooth=5):
    """Importable: grey image + one island mask -> dict(peaks_p, valleys_p, strength, deep, period, ...) or None. strength > 0.45 = compact stack (sensed)."""
    class _A: pass
    a = _A(); a.band, a.prom, a.min_px, a.smooth = band, prom, min_px, smooth
    ys, xs = np.where(mk > 0); pts = np.stack([xs, ys], 1).astype(np.float32); c = pts.mean(0); u, s, vt = np.linalg.svd(pts - c, full_matrices=False)
    ax, acr = vt[0], vt[1]                       # tool axis (long), stacking axis (across)
    t = (pts - c) @ ax; w = (pts - c) @ acr       # coords along / across
    L = t.max() - t.min(); sel = np.abs(t) < a.band * L / 2    # shank band around the island centre
    if sel.sum() < 50: return None
    wv = w[sel]; gv = gray[ys[sel], xs[sel]].astype(np.float32)
    bins = np.arange(np.floor(wv.min()), np.ceil(wv.max()) + 1); idx = np.digitize(wv, bins) - 1
    prof = np.bincount(idx, gv, len(bins)) / np.maximum(np.bincount(idx, None, len(bins)), 1); n = np.bincount(idx, None, len(bins))
    prof = prof[n > 0]
    if len(prof) < 2 * a.smooth + 3: return None
    k = a.smooth if a.smooth % 2 else a.smooth + 1; sm = savgol_filter(prof, k, 2)
    rng = sm.max() - sm.min(); pk, _ = find_peaks(sm, prominence=a.prom * rng, distance=a.min_px); vl, _ = find_peaks(-sm, prominence=a.prom * rng, distance=a.min_px)
    ac = np.correlate(sm - sm.mean(), sm - sm.mean(), "full")[len(sm) - 1:]; ac /= (ac[0] + 1e-9)
    apk, _ = find_peaks(ac, distance=a.min_px); period = int(apk[0]) if len(apk) else 0
    # scale-free (Sean 2026-10-27): the island's own autocorrelation period = one shank+gap pitch in px; count peaks at >= 0.6 pitch apart,
    # prominence relative to the profile's RMS (not range, which a single bright rim dominates). Periodicity strength = autocorr at the pitch.
    strength = float(ac[period]) if period and period < len(ac) else 0.0
    rms = float(np.sqrt(np.mean((sm - sm.mean()) ** 2))) + 1e-6
    pk2, pr2 = find_peaks(sm, prominence=0.5 * rms, distance=max(3, int(0.6 * period)) if period else a.min_px)
    vl2, vp2 = find_peaks(-sm, prominence=0.5 * rms, distance=max(3, int(0.6 * period)) if period else a.min_px)
    # valley depth: deep (cloth seen through the gap) vs shallow (metal behind) — fraction of valleys deeper than 1.0 rms
    deep = float(np.mean(vp2["prominences"] > 1.0 * rms)) if len(vl2) else 0.0
    width = len(sm); return dict(peaks=len(pk), valleys=len(vl), period=period, by_period=(round(width / period) if period else 0), peaks_p=len(pk2), valleys_p=len(vl2), strength=strength, deep=deep, width=width, prof=sm, axis_deg=float(np.degrees(np.arctan2(ax[1], ax[0]))))
if __name__ == "__main__":
    rows = []; sheet = []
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
            img = cv2.imread(fp); gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); H, W = gray.shape; tot_pk = tot_vl = tot_per = tot_pp = tot_vp = 0; nisl = 0; strs = []; deeps = []
            for k in range(1, int(lab.max()) + 1):
                mk = (lab == k).astype(np.uint8)
                if mk.sum() < a.min_area: continue
                ys, xs = np.where(mk); cx, cy = xs.mean() / W, ys.mean() / H
                if min(cx, 1 - cx) < a.edge or min(cy, 1 - cy) < a.edge: continue
                r = profile_count(gray, mk, a.band, a.prom, a.min_px, a.smooth)
                if r is None: continue
                nisl += 1; tot_pk += r["peaks"]; tot_vl += r["valleys"]; tot_per += r["by_period"]; tot_pp += r["peaks_p"]; tot_vp += r["valleys_p"]; strs.append(r["strength"]); deeps.append(r["deep"])
                if len(sheet) < a.sheet_n and nisl == 1 and (truth >= 5 or src == "live"): sheet.append((stem, truth, r))
            rows.append(dict(src=src, frame=stem, truth=truth, islands=nisl, peaks=tot_pk, valleys=tot_vl, by_period=tot_per, peaks_p=tot_pp, valleys_p=tot_vp, strength=round(max(strs), 3) if strs else 0, deep=round(float(np.mean(deeps)), 2) if deeps else 0))
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def score(name, key, R):
        e = np.array([r[key] - r["truth"] for r in R]); print(f"{name:<22} n={len(R):>3} exact {np.mean(e == 0):>4.0%} +-1 {np.mean(abs(e) <= 1):>4.0%} +-2 {np.mean(abs(e) <= 2):>4.0%} MAE {abs(e).mean():5.2f} bias {e.mean():+5.2f}")
    for src in a.sources.split(","):
        R = [r for r in rows if r["src"] == src]; print(f"=== {src} ({len(R)} frames)")
        for key in ("peaks_p", "valleys_p"):
            score(key, key, R)
            for lo, hi in ((1, 3), (4, 8), (9, 14), (15, 99)):
                b = [r for r in R if lo <= r["truth"] <= hi]
                if b: score(f"   truth {lo}-{hi}", key, b)
    # sheet: profile plots
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(sheet), 1, figsize=(10, 1.6 * len(sheet)))
    for ax_, (stem, truth, r) in zip(np.atleast_1d(axs), sheet):
        ax_.plot(r["prof"], lw=1); pk, _ = find_peaks(r["prof"], prominence=a.prom * (r["prof"].max() - r["prof"].min()), distance=a.min_px); ax_.plot(pk, r["prof"][pk], "r.", ms=6)
        ax_.set_title(f"{stem}  truth {truth}  peaks {r['peaks']}  valleys {r['valleys']}  period {r['period']}px -> {r['by_period']}", fontsize=8); ax_.set_yticks([])
    plt.tight_layout(); plt.savefig(os.path.join(a.out, "profiles_sheet.png"), dpi=110); print("sheet", os.path.join(a.out, "profiles_sheet.png"))
