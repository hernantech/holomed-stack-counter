"""h32_valley.py — H32 revival (2026-10-29): VALLEY counting. Same island rotation / ring+tip cut / 40 lines as plateau_count.py, but per line
count the DARK VALLEYS (cloth / shadow between tools) with a minimum spacing tied to the single-tool shank width u, count = valleys+1,
island count = MEDIAN across lines (not the mode). u is derived from the island itself: high-prominence valleys (>=1.0 rms) on every line,
adjacent spacings pooled, u = median spacing. Sweep min-gap factor f in {0.6, 0.8, 1.0} x u and prominence {0.3, 0.5} rms.
Peninsulas: lines in the jaw-side cut zone whose mask width < 50 % of the jaw-side body width -> median #mask runs there, reported as `pen`.
Scope of truth: tray total per frame; per-island proxy = frames with exactly ONE kept island.
usage: python3 h32_valley.py --frames DIR --labelmaps DIR --qq-json DIR --truth CSV --out DIR [--work-width 1920]"""
import argparse, csv, glob, json, os, re, sys, cv2, numpy as np
from scipy.signal import find_peaks, savgol_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orientation_equations import kept_islands
from tensor_chain_count import tensor_orientation, rotate_island, tensor_count
from plateau_count import plateau
cv2.setNumThreads(4)
FACTORS = (0.6, 0.8, 1.0); PROMS = (0.3, 0.5)

def line_profiles(gray, mk, lines=40, cut=0.22, smooth=5):
    th, coh, spread, _ = tensor_orientation(gray, mk); G, M = rotate_island(gray, mk, th)
    rows = np.where((M > 0).any(1))[0]
    if len(rows) < 12: return None
    r0, r1 = rows.min(), rows.max() + 1; L = r1 - r0
    w_top = (M[r0:r0 + max(2, int(0.15 * L))] > 0).sum(1).mean(); w_bot = (M[r1 - max(2, int(0.15 * L)):r1] > 0).sum(1).mean(); ring_top = w_top >= w_bot
    body0, body1 = int(r0 + cut * L), int(r1 - cut * L)
    if body1 - body0 < 6: return None
    pos = np.linspace(body0, body1 - 1, lines).astype(int); out = []
    for y in pos:
        band = G[max(r0, y - 2):min(r1, y + 3)].astype(np.float32); bm = (M[max(r0, y - 2):min(r1, y + 3)] > 0)
        n = bm.sum(0); prof = (band * bm).sum(0) / np.maximum(n, 1); keep = n > 0
        if keep.sum() < 15: continue
        idx = np.where(keep)[0]; x0 = idx.min(); p = prof[x0:idx.max() + 1]; k = keep[x0:idx.max() + 1]
        p = np.interp(np.arange(len(p)), np.where(k)[0], p[k]); sm = savgol_filter(p, smooth if smooth % 2 else smooth + 1, 2)
        rms = float(np.sqrt(np.mean((sm - sm.mean()) ** 2))) + 1e-6
        out.append(dict(y=int(y), x0=int(x0), sm=sm, rms=rms))
    # peninsulas: jaw-side cut zone (opposite the ring end)
    tip_rows = range(body1, r1) if ring_top else range(r0, body0); body_w = (M[body1 - 3:body1] > 0).sum(1).mean() if ring_top else (M[body0:body0 + 3] > 0).sum(1).mean()
    pen_runs = []
    for y in tip_rows:
        m = M[y] > 0; w = m.sum()
        if w == 0 or w >= 0.5 * body_w: continue
        d = np.diff(np.concatenate([[0], m.astype(np.int8), [0]])); pen_runs.append(int((d == 1).sum()))
    pen = int(np.median(pen_runs)) if pen_runs else 0
    return dict(G=G, M=M, lines=out, r0=r0, r1=r1, body0=body0, body1=body1, ring_top=ring_top, coh=coh, pen=pen)

def shank_unit(lines):
    sp = []
    for l in lines:
        v, _ = find_peaks(-l["sm"], prominence=1.0 * l["rms"], distance=3)
        if len(v) >= 2: sp += list(np.diff(v))
    return float(np.median(sp)) if sp else None

def valley_counts(lp, u):
    res = {}
    for pr in PROMS:
        for f in FACTORS:
            d = max(3, int(round(f * u))) if u else 3; c = []
            for l in lp["lines"]:
                v, _ = find_peaks(-l["sm"], prominence=pr * l["rms"], distance=d); c.append(len(v) + 1)
            res[f"v_p{pr}_f{f}"] = int(np.median(c)) if c else 1
    return res

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frames", required=True); ap.add_argument("--labelmaps", required=True); ap.add_argument("--qq-json", required=True); ap.add_argument("--truth", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--work-width", type=int, default=1920); ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08); ap.add_argument("--dump", default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    truth = {r["snapshot"]: float(r["truth_total"]) for r in csv.DictReader(open(a.truth))}
    for cp in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.truth)), "truth_corrections_*.csv"))):
        for r in csv.DictReader(open(cp)):
            if r["snapshot"] in truth: truth[r["snapshot"]] = float(r["truth_total"])
    rows = []; isl_rows = []; dump = []
    for f in sorted(glob.glob(os.path.join(a.frames, "*.png")) + glob.glob(os.path.join(a.frames, "*.jpg"))):
        stem = os.path.splitext(os.path.basename(f))[0]; snap = re.match(r"(?:live_)?(\d+_\d+)", stem); key = stem if stem in truth else (snap.group(1) if snap and snap.group(1) in truth else None)
        if key is None: continue
        lm = os.path.join(a.labelmaps, stem + ".png")
        if not os.path.exists(lm) and snap: lm = os.path.join(a.labelmaps, snap.group(1) + "_cam102_raw.png")
        qj = os.path.join(a.qq_json, stem + "_count.json")
        if not os.path.exists(qj) and snap: qj = os.path.join(a.qq_json, snap.group(1) + "_cam102_raw_count.json")
        if not (os.path.isfile(lm) and os.path.isfile(qj)): continue
        img = cv2.imread(f); lab = cv2.imread(lm, cv2.IMREAD_UNCHANGED); H, W = img.shape[:2]
        if a.work_width and W > a.work_width:
            sc = a.work_width / W; img = cv2.resize(img, (a.work_width, int(round(H * sc))), interpolation=cv2.INTER_AREA); lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST); H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); stacks = json.load(open(qj))["stacks"]; masks = [(int(v), lab == v) for v in np.unique(lab) if v != 0]
        keys = [f"v_p{p}_f{f}" for p in PROMS for f in FACTORS]
        tot = {k: 0 for k in keys}; tot.update(dict(v_pen=0, v_pitch=0, tensor=0, plateau_min=0, pool=0)); isl = []
        for x, mk in kept_islands([m for _, m in masks], stacks, W, H, a.min_area, a.edge):
            mk8 = mk.astype(np.uint8); tot["pool"] += x.get("count") or 0
            tc = tensor_count(gray, mk8); pl = plateau(gray, mk8); lp = line_profiles(gray, mk8)
            tv = tc["peaks_top3"] if tc else 1; pm = pl["cmin"] if pl else 1; tot["tensor"] += tv; tot["plateau_min"] += pm
            if lp is None: 
                for k in keys: tot[k] += 1
                tot["v_pen"] += 1; tot["v_pitch"] += 1; continue
            u = shank_unit(lp["lines"]); vc = valley_counts(lp, u)
            for k in keys: tot[k] += vc[k]
            tot["v_pen"] += vc["v_p0.5_f0.8"] + lp["pen"]
            # pitch variant: min gap = 0.8 x the tensor band period (tool-to-tool pitch) when available
            per = tc.get("period") if tc else None; d = max(3, int(round(0.8 * per))) if per else 3
            c = [len(find_peaks(-l["sm"], prominence=0.5 * l["rms"], distance=d)[0]) + 1 for l in lp["lines"]]; vp = int(np.median(c)) if c else 1; tot["v_pitch"] += vp
            isl.append(dict(u=u, pen=lp["pen"], tensor=tv, plateau_min=pm, v_pitch=vp, **vc, area=int(mk.sum()), coh=round(float(lp["coh"]), 2)))
            if a.dump is not None: dump.append(dict(frame=stem, G=lp["G"], M=lp["M"], lp=lp, u=u, vc=vc, tv=tv, pm=pm, area=int(mk.sum())))
        rows.append(dict(frame=stem, truth=truth[key], n_isl=len(isl), **tot))
        if len(isl) == 1: isl_rows.append(dict(frame=stem, truth=truth[key], **isl[0]))
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    if isl_rows:
        with open(os.path.join(a.out, "per_island_single.csv"), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(isl_rows[0])); w.writeheader(); w.writerows(isl_rows)
    def score(R, name, key):
        e = np.array([r[key] - r["truth"] for r in R]); return f"{name:<16} n={len(R):>3} exact {np.mean(e == 0):>4.0%} ±1 {np.mean(abs(e) <= 1):>4.0%} ±2 {np.mean(abs(e) <= 2):>4.0%} MAE {abs(e).mean():.2f} bias {e.mean():+.2f}"
    ks = ["pool", "tensor", "plateau_min"] + keys + ["v_pitch", "v_pen"]
    lines = ["== TRAY TOTAL PER FRAME =="] + [score(rows, k, k) for k in ks]
    for lo, hi, nm in ((0, 7, "truth<=7"), (8, 12, "truth 8-12"), (13, 99, "truth>=13")):
        R = [r for r in rows if lo <= r["truth"] <= hi]
        if R: lines.append(f"  [{nm}] n={len(R)} " + " | ".join(f"{k} {np.mean([abs(r[k]-r['truth']) for r in R]):.2f}" for k in ("tensor", "plateau_min", "v_p0.5_f0.8", "v_p0.3_f0.8", "v_pitch", "pool")))
    if isl_rows:
        lines += ["== PER ISLAND (frames with exactly one kept island; truth = frame total) =="] + [score(isl_rows, k, k) for k in ks if k not in ("v_pen", "pool")]
        us = [r["u"] for r in isl_rows if r["u"]]; lines.append(f"  shank unit u: median {np.median(us):.1f} px, IQR {np.percentile(us,25):.1f}-{np.percentile(us,75):.1f} (n={len(us)})")
    print("\n".join(lines)); open(os.path.join(a.out, "scores.txt"), "w").write("\n".join(lines) + "\n")
    if a.dump is not None:
        import pickle; pickle.dump([dict(frame=d["frame"], u=d["u"], vc=d["vc"], tv=d["tv"], pm=d["pm"], area=d["area"], G=d["G"], M=d["M"], lines=[dict(y=l["y"], x0=l["x0"], sm=l["sm"], rms=l["rms"]) for l in d["lp"]["lines"]], body=(d["lp"]["body0"], d["lp"]["body1"]), pen=d["lp"]["pen"]) for d in dump], open(a.dump, "wb"))
if __name__ == "__main__": main()
