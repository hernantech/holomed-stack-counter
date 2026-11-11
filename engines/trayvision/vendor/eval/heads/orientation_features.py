"""orientation_features.py — label-free orientation features per kept island + per frame, live 97 (2026-10-27, orientation-equations side chat).
Joins: SAM 3 c0.3 label maps (islands) · qq JSON (rings / heads / count per island ROI) · stack_profile_count.profile_count · placement per state
(app_eval_report table) · truth (snapshots_graded). Extra profile features beyond profile_count: autocorr at 2x / 0.5x pitch (pitch-halving test),
peak-count at the doubled pitch, profile width / pitch. Island shape: PCA aspect, solidity, extent across/along.
  python3 orientation_features.py --out results/orientation_v1"""
import argparse, csv, glob, json, os, re, sys, cv2, numpy as np
from scipy.signal import find_peaks
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from stack_profile_count import profile_count
from readout_rule import frame_total

ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "results/orientation_v1"))
ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
R = os.path.join(HERE, "results"); IMG = os.path.join(HERE, "landmark_real_v1/images")
LAB = os.path.join(R, "trayapp_v021_2026-10-26/labelmaps_sam3_c03"); QQ = os.path.join(R, "trayapp_v021_2026-10-26/json_qq_sam3_c03")
truth = {r["snapshot"]: r for r in csv.DictReader(open(os.path.join(R, "live_session_2026-10-24/snapshots_graded.csv")))}
html = open(os.path.join(R, "live_session_2026-10-24/app_eval_report_2026-10-26.html")).read()
placement = {s: p for s, _, p in re.findall(r"<td>S(\d+)</td><td>(\d+)</td><td>\d+</td><td>([^<]*)</td>", html)}

def ac_at(ac, k):
    k = int(round(k)); return float(ac[k]) if 0 < k < len(ac) else 0.0

isl_rows, fr_rows = [], []
for snap in sorted(truth):
    t = truth[snap]; fp = os.path.join(IMG, f"live_{snap}_cam102.png"); lab = cv2.imread(os.path.join(LAB, f"{snap}_cam102_raw.png"), cv2.IMREAD_UNCHANGED)
    jp = os.path.join(QQ, f"{snap}_cam102_raw_count.json"); stacks = json.load(open(jp))["stacks"] if os.path.exists(jp) else []
    readout, kept = frame_total(stacks, a.min_area, a.edge)
    gray = cv2.cvtColor(cv2.imread(fp), cv2.COLOR_BGR2GRAY); H, W = gray.shape
    st = t["state"]; plc = placement.get(st, "?"); plc = "small" if plc in ("—", "") else plc
    isl = []
    for k in range(1, int(lab.max()) + 1):
        mk = (lab == k).astype(np.uint8); area = int(mk.sum())
        if area < a.min_area: continue
        ys, xs = np.where(mk); cx, cy = xs.mean() / W, ys.mean() / H
        if min(cx, 1 - cx) < a.edge or min(cy, 1 - cy) < a.edge: continue
        r = profile_count(gray, mk)
        if r is None: continue
        # shape
        pts = np.stack([xs, ys], 1).astype(np.float32); c = pts.mean(0); _, s, vt = np.linalg.svd(pts - c, full_matrices=False)
        along = (pts - c) @ vt[0]; across = (pts - c) @ vt[1]; Lal, Lac = float(np.ptp(along)), float(np.ptp(across))
        cnts, _ = cv2.findContours(mk, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); hull = cv2.convexHull(np.vstack(cnts)); solidity = area / max(cv2.contourArea(hull), 1)
        holes = cv2.findContours(mk, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)[0]; nholes = sum(1 for h in holes if cv2.contourArea(h) > 80) - len(cnts)
        # pitch halving test on the same profile
        sm = r["prof"]; ac = np.correlate(sm - sm.mean(), sm - sm.mean(), "full")[len(sm) - 1:]; ac /= (ac[0] + 1e-9); p = r["period"]
        rms = float(np.sqrt(np.mean((sm - sm.mean()) ** 2))) + 1e-6
        pk2x = len(find_peaks(sm, prominence=0.5 * rms, distance=max(3, int(1.2 * p)))[0]) if p else 0
        # match the island to its qq stack by mask centre inside ROI (largest-overlap fallback = nearest ROI centre)
        best, bd = None, 1e18
        for x in stacks:
            x0, y0, x1, y1 = x["roi"]; d = ((x0 + x1) / 2 - c[0]) ** 2 + ((y0 + y1) / 2 - c[1]) ** 2
            if d < bd: best, bd = x, d
        rings = int(best.get("rings") or 0) if best else 0; cnt = best.get("count") if best else None
        hds = [h["e"] for h in best.get("heads", [])] if best else []
        isl.append(dict(snap=snap, state=st, placement=plc, truth_total=float(t["truth_total"]), island=k, area=area, aspect=round(Lal / max(Lac, 1), 2), len_along=round(Lal), len_across=round(Lac),
                        solidity=round(solidity, 3), holes=nholes, period=p, width=r["width"], w_over_p=round(r["width"] / p, 2) if p else 0, strength=round(r["strength"], 3),
                        ac2=round(ac_at(ac, 2 * p), 3) if p else 0, ac_half=round(ac_at(ac, p / 2), 3) if p else 0, deep=round(r["deep"], 2), peaks_p=r["peaks_p"], valleys_p=r["valleys_p"], peaks_2x=pk2x,
                        by_period=r["by_period"], axis_deg=round(r["axis_deg"], 1), rings=rings, heads=cnt if cnt is not None else "", heads_mean=round(float(np.mean(hds)), 2) if hds else "",
                        heads_sd=round(float(np.std(hds)), 2) if hds else "", ring_px=best.get("ring_px", "") if best else ""))
    isl_rows += isl
    agg = lambda key, f=sum: f([i[key] for i in isl]) if isl else 0
    big = max(isl, key=lambda i: i["area"]) if isl else {}
    fr_rows.append(dict(snap=snap, state=st, placement=plc, truth=float(t["truth_total"]), readout=readout, kept=kept, n_isl=len(isl), area=agg("area"),
                        strength=agg("strength", max), deep=round(float(np.mean([i["deep"] for i in isl])), 2) if isl else 0, peaks_p=agg("peaks_p"), valleys_p=agg("valleys_p"),
                        peaks_2x=agg("peaks_2x"), ac2=big.get("ac2", 0), ac_half=big.get("ac_half", 0), aspect=big.get("aspect", 0), solidity=big.get("solidity", 0), holes=agg("holes"),
                        w_over_p=big.get("w_over_p", 0), period=big.get("period", 0), len_across=big.get("len_across", 0), len_along=big.get("len_along", 0),
                        rings=agg("rings"), heads=sum(int(i["heads"]) for i in isl if i["heads"] != ""), heads_sd=max([i["heads_sd"] for i in isl if i["heads_sd"] != ""] or [0])))
for name, rows in (("islands.csv", isl_rows), ("frames.csv", fr_rows)):
    with open(os.path.join(a.out, name), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print(len(fr_rows), "frames", len(isl_rows), "islands ->", a.out)
