"""orientation_equations.py — sense the orientation PER ISLAND, pick the count source that orientation makes reliable, sum (2026-10-27).
Reads results/orientation_v1/islands.csv + frames.csv (orientation_features.py). All thresholds chosen on the same 97 live frames — PROVISIONAL.
Sensor, ORDERED (first match wins), label-free features only:
  SMALL    ro <= 3                                             -> ro          (profile has < 3 periods to lock on)
  TUMBLED  solidity < 0.60 and rings <= 3 and heads >= 2*max(rings,1) -> ro + FLAG (no source is reliable; report, don't trust)
  COMPACT  strength >= 0.45 and solidity >= 0.78                -> round_half_up(mean(peaks_p, heads))   (two independent sources, both reliable here)
  WIDE     aspect < 2.2 and ro >= 8:  heads > 1.3*rings -> FANNED -> rings ;  else DENSE -> max(rings, peaks_p)
  LOOSE    else                                                -> ro (= rings when rings > 3, the readout of record)
  ro = per-island readout of record (readout_rule.frame_total branch order).  Frame = sum over kept islands.
Flag: |estimate - check| > FLAG_K[orientation]  (check: COMPACT heads, LOOSE profile peaks, DENSE rings); TUMBLED always flags.
  python3 orientation_equations.py [--sweep]"""
import argparse, os, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "results/orientation_v1")

def ro_island(rings, heads):
    return heads if (heads is not None and rings <= 3) else (rings if rings > 0 else 1)

def _heads(v):
    return None if v is None or (isinstance(v, str) and v == "") or (not isinstance(v, str) and pd.isna(v)) else int(v)

def sense(r, s_thr=0.45, sol_c=0.78, sol_t=0.60, asp_w=2.2, fan_k=1.3):
    rings = int(r["rings"]); heads = _heads(r["heads"]); ro = ro_island(rings, heads)
    if ro <= 3: return "SMALL", ro, None
    if r["solidity"] < sol_t and rings <= 3 and heads is not None and heads >= 2 * max(rings, 1): return "TUMBLED", ro, None
    if r["strength"] >= s_thr and r["solidity"] >= sol_c:
        p = int(r["peaks_p"]); return "COMPACT", (int(np.floor((p + heads) / 2 + 0.5)) if heads is not None else p), (heads if heads is not None else p)
    if r["aspect"] < asp_w and ro >= 8:
        if heads is not None and heads > fan_k * rings: return "FANNED", rings, int(r["peaks_p"])
        return "DENSE", max(rings, int(r["peaks_p"])), rings
    return "LOOSE", ro, int(r["peaks_p"])

FLAG_K = {"COMPACT": 2, "LOOSE": 3, "DENSE": 3, "FANNED": 99, "SMALL": 99, "TUMBLED": -1}   # TUMBLED always flags
CHECK_NAME = {"COMPACT": "heads", "LOOSE": "peaks", "DENSE": "rings"}

def island_feats(gray, mk, stacks, peaks_src="profile"):
    """Live use: grey frame + one kept island mask + the frame's qq stacks -> the feature dict sense() reads, or None (no profile).
    Same computation as orientation_features.py (PCA aspect, hull solidity, profile_count, qq stack = nearest ROI centre)."""
    import cv2
    from stack_profile_count import profile_count
    pr = profile_count(gray, mk)
    if pr is None: return None
    peaks_p = pr["peaks_p"]
    if peaks_src == "tensor":   # 2026-10-28: tensor-guided band count (tensor_chain_count.tensor_count, median of the 3 most periodic bands) replaces the fixed-axis peaks
        from tensor_chain_count import tensor_count
        tc = tensor_count(gray, mk)
        if tc is not None: peaks_p = tc["peaks_top3"]
    ys, xs = np.where(mk > 0); pts = np.stack([xs, ys], 1).astype(np.float32); c = pts.mean(0); _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    Lal, Lac = float(np.ptp((pts - c) @ vt[0])), float(np.ptp((pts - c) @ vt[1]))
    cnts, _ = cv2.findContours(mk.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solidity = len(xs) / max(cv2.contourArea(cv2.convexHull(np.vstack(cnts))), 1)
    best = min(stacks, key=lambda x: ((x["roi"][0] + x["roi"][2]) / 2 - c[0]) ** 2 + ((x["roi"][1] + x["roi"][3]) / 2 - c[1]) ** 2) if stacks else None
    return dict(rings=int(best.get("rings") or 0) if best else 0, heads=best.get("count") if best else None, solidity=round(solidity, 3),
                aspect=round(Lal / max(Lac, 1), 2), strength=round(pr["strength"], 3), peaks_p=peaks_p, valleys_p=pr["valleys_p"])

def kept_islands(masks, stacks, W, H, min_area=3000, edge=0.08):
    """2026-10-27 evening fix (NOT yet called by live_loop): one island per stack that passes readout_rule.frame_total's gate (area + ROI centre),
    joined exactly (qq `area` == mask px; ROI centre == mask bbox centre). island_feats' nearest-ROI match + mask-centroid gate let a
    readout-gated island (10-27 top-right object) borrow a neighbour's stack: +3 on states 47-50. Use: for x, mk in kept_islands(...): island_feats(gray, mk, [x])."""
    info = []
    for m in masks:
        ys, xs = np.where(m > 0)
        if len(xs): info.append((m, len(xs), (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2))
    out = []
    for x in stacks:
        x0, y0, x1, y1 = x["roi"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if x.get("area", 0) < min_area or not (edge * W <= cx <= (1 - edge) * W and edge * H <= cy <= (1 - edge) * H): continue
        cand = [i for i in info if i[1] == x["area"]] or info
        if cand: out.append((x, min(cand, key=lambda i: np.hypot(i[2] - cx, i[3] - cy))[0]))
    return out

def check_feats(gray, mk):
    """Optional CHECK flag inputs (2026-10-27 night), same code as orientation_features_v2: n_enclosed = mask holes 80 px .. 5 % of area
    minus the number of outer contours (as evaluated — undercounts by 1 per extra component); coherence / ori_spread from the structure
    tensor (Sobel, Gaussian sigma 3) over the mask. CHECK fires on n_enclosed >= 3 (ring eyes seen flat) or ori_spread >= 20 deg with
    coherence < 0.75 (not a parallel stack). Reason text only — never changes the count."""
    import cv2
    area = int((mk > 0).sum()); cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    inner, _ = cv2.findContours(mk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE); n_enc = max(sum(1 for h in inner if 80 < cv2.contourArea(h) < 0.05 * area) - len(cnts), 0)
    g = gray.astype(np.float32); gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), 3); Jyy = cv2.GaussianBlur(gy * gy, (0, 0), 3); Jxy = cv2.GaussianBlur(gx * gy, (0, 0), 3); m = mk > 0
    sxx, syy, sxy = Jxx[m].sum(), Jyy[m].sum(), Jxy[m].sum(); coh = float(np.sqrt((sxx - syy) ** 2 + 4 * sxy ** 2) / (sxx + syy + 1e-9))
    loc = 0.5 * np.arctan2(2 * Jxy[m], Jxx[m] - Jyy[m]); en = Jxx[m] + Jyy[m]; sel = en > np.percentile(en, 50)
    R2 = np.hypot(np.mean(np.cos(2 * loc[sel])), np.mean(np.sin(2 * loc[sel]))); spread = float(np.degrees(np.sqrt(-2 * np.log(max(R2, 1e-6))) / 2))
    why = [w for w, hit in ((f"{n_enc} ring eyes flat", n_enc >= 3), (f"spread {spread:.0f} deg coh {coh:.2f}", spread >= 20 and coh < 0.75)) if hit]
    return dict(n_enclosed=n_enc, coherence=round(coh, 3), ori_spread=round(spread, 1), check=("CHECK: " + ", ".join(why)) if why else "")

def orient_island(f):
    """feature dict -> dict(state, count, flag, reason, rings, heads, peaks) for display: e.g. COMPACT 10 (heads 10, peaks 10)."""
    st, c, chk = sense(f); k = FLAG_K[st]
    if k < 0: reason = "TUMBLED: no reliable source"
    elif chk is not None and abs(c - chk) > k: reason = f"{st}: est {c} vs {CHECK_NAME[st]} {chk} (>{k})"
    else: reason = ""
    return dict(state=st, count=int(c), flag=bool(reason), reason=reason, rings=f["rings"], heads=_heads(f["heads"]), peaks=f["peaks_p"],
                strength=f["strength"], solidity=f["solidity"], aspect=f["aspect"])

def run(isl, fr, **kw):
    rows = []
    for snap, g in isl.groupby("snap"):
        tot = 0; states = []; flag = False
        for _, r in g.iterrows():
            st, c, chk = sense(r, **kw); tot += c; states.append(st)
            if FLAG_K[st] < 0 or (chk is not None and abs(c - chk) > FLAG_K[st]): flag = True
        rows.append(dict(snap=snap, est=tot, sensed="+".join(sorted(set(states))), flag=flag))
    out = fr.merge(pd.DataFrame(rows), on="snap", how="left"); out["est"] = out["est"].fillna(0); out["sensed"] = out["sensed"].fillna("none"); out["flag"] = out["flag"].fillna(False)
    return out

def score(e, t):
    d = np.round(np.asarray(e, float)) - np.asarray(t, float)
    return dict(n=len(d), exact=np.mean(d == 0), pm1=np.mean(abs(d) <= 1), pm2=np.mean(abs(d) <= 2), mae=np.mean(abs(d)), bias=np.mean(d))

def fmt(s): return f"n={s['n']:3d} exact {s['exact']:4.0%} ±1 {s['pm1']:4.0%} ±2 {s['pm2']:4.0%} MAE {s['mae']:.2f} bias {s['bias']:+.2f}"

if __name__ == "__main__":
    import sys; sys.path.insert(0, HERE); from readout_rule import profile_gate
    ap = argparse.ArgumentParser(); ap.add_argument("--sweep", action="store_true"); a = ap.parse_args()
    isl = pd.read_csv(os.path.join(D, "islands.csv")); fr = pd.read_csv(os.path.join(D, "frames.csv"))
    fr["gate"] = [profile_gate(r, p, s)[0] for r, p, s in zip(fr.readout, fr.peaks_p, fr.strength)]
    out = run(isl, fr)
    out["band"] = np.where(out.truth >= 14, "dense>=14", np.where(out.truth <= 3, "truth<=3", out.placement))
    for k in ("readout", "gate", "est"): print(f"{k:8s}", fmt(score(out[k], out.truth)))
    nf = out[~out.flag]; print(f"eq unflagged {fmt(score(nf.est, nf.truth))}  flagged {out.flag.sum()} (err>1 among flagged: {(abs(out[out.flag].est - out[out.flag].truth) > 1).sum()})")
    print("\nper band (readout | gate | eq)")
    for b, g in out.groupby("band"): print(f"  {b:14s}", " | ".join(f"±1 {score(g[k], g.truth)['pm1']:4.0%} MAE {score(g[k], g.truth)['mae']:.2f}" for k in ("readout", "gate", "est")))
    print("\nconfusion placement x sensed"); print(pd.crosstab(out.placement, out.sensed))
    out.to_csv(os.path.join(D, "equation_per_frame.csv"), index=False)
    print("\nmisses (|eq-truth|>1)"); print(out[abs(out.est - out.truth) > 1][["snap", "state", "placement", "truth", "readout", "gate", "est", "sensed", "flag"]].to_string())
    if a.sweep:
        print("\nthreshold sweep (±1 / ±2 / MAE)")
        for name, vals in (("s_thr", (0.35, 0.40, 0.45, 0.50, 0.55)), ("sol_c", (0.70, 0.75, 0.78, 0.80, 0.85)), ("asp_w", (1.9, 2.0, 2.2, 2.4, 2.8)), ("fan_k", (1.1, 1.2, 1.3, 1.5, 2.0)), ("sol_t", (0.5, 0.55, 0.6, 0.65, 0.7))):
            print(f"  {name}: " + "  ".join(f"{v}: {score(o.est, o.truth)['pm1']:.0%}/{score(o.est, o.truth)['pm2']:.0%}/{score(o.est, o.truth)['mae']:.2f}" for v in vals for o in [run(isl, fr, **{name: v})]))
