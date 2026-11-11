"""lm_end2end_live.py — END-TO-END count on the 97 live frames: SAM 3 islands (c0.3 label maps) → island crop (pad 48, black outside the
island dilated 12 px, the lm_v2b training unit) → landmark detector → chain_count → frame total; vs truth_total in snapshots_graded.csv.
  python3 lm_end2end_live.py --weights results/lm_v2b/best.pt [--conf 0.25] [--p default|measured] [--out results/lm_v2b/e2e_live.csv]"""
import argparse, csv, glob, os, re, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); HERE = os.path.dirname(os.path.abspath(__file__))
from chain_count import count_island, DEFAULT_P
from ultralytics import YOLO
MEASURED = {"ring_metal": 0.25, "ring_hole": 0.13, "shank_gap": 0.05, "shank_profile": 0.06, "boxlock": 0.02, "tip": 0.12}   # lm_v2b val precision 2026-10-27
ap = argparse.ArgumentParser(); ap.add_argument("--weights", required=True); ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--p", default="default")
ap.add_argument("--canonical", action="store_true", help="H34: rotate each island crop rings-up/tips-down (builder canonicalise) before the detector — required for lm_v4c; counts are orientation-free so no box mapping"); ap.add_argument("--imgsz", type=int, default=1024); ap.add_argument("--out", default=""); ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08)
ap.add_argument("--real", default=os.path.join(HERE, "landmark_real_v1")); ap.add_argument("--maps", default=os.path.join(HERE, "results/trayapp_v021_2026-10-26/labelmaps_sam3_c03"))
a = ap.parse_args(); P = {"default": None, "measured": MEASURED}[a.p]
truth = {r["snapshot"]: int(r["truth_total"]) for r in csv.DictReader(open(os.path.join(HERE, "results/live_session_2026-10-24/snapshots_graded.csv"))) if r["truth_total"].strip()}
m = YOLO(a.weights); rows = []
for fp in sorted(glob.glob(os.path.join(a.real, "images", "live_*_cam102.png"))):
    snap = re.search(r"live_(\d+_\d+)_cam102", fp).group(1); img = cv2.imread(fp); H, W = img.shape[:2]
    lab = cv2.imread(os.path.join(a.maps, f"{snap}_cam102_raw.png"), cv2.IMREAD_UNCHANGED)
    if lab is None: continue
    tot = 0; flag = False; nisl = 0; dets = 0; tot_avg = 0.0; tot_med = 0.0; tot_hyb = 0.0; n_dis = 0; tot_conf = 0.0; tot_hyb2 = 0.0
    for k in range(1, int(lab.max()) + 1):
        mk = (lab == k).astype(np.uint8)
        if mk.sum() < a.min_area: continue
        ys, xs = np.where(mk); cx, cy = xs.mean() / W, ys.mean() / H
        if min(cx, 1 - cx) < a.edge or min(cy, 1 - cy) < a.edge: continue
        x0, y0, x1, y1 = max(0, xs.min() - 48), max(0, ys.min() - 48), min(W, xs.max() + 48), min(H, ys.max() + 48)
        crop = img[y0:y1, x0:x1].copy(); dil = cv2.dilate(mk[y0:y1, x0:x1], np.ones((25, 25), np.uint8)); crop[dil == 0] = 0
        if a.canonical:
            from build_lm_v2b_dataset import canonicalise
            crop, _ = canonicalise(crop, dil, mk[y0:y1, x0:x1], ["0 0.5 0.5 0.1 0.1"])   # dummy box: only the rotated crop is used
        r = m.predict(crop, imgsz=a.imgsz, conf=a.conf, device="mps", verbose=False)[0]
        lm = [(int(c), [float(v) for v in b], float(cf)) for b, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        res = count_island(lm, p=P) if lm else dict(count=0, flag=False); tot += res["count"]; flag |= bool(res["flag"]); nisl += 1; dets += len(lm)
        # Sean (2026-10-28): every landmark class is ONE per tool (holes two), so the plain count is the AVERAGE of the class counts; the
        # chain is deployed only when the classes DISAGREE strongly (max/min > 1.5 with >= 2 classes). Flat ring-less tools: holes / 2.
        MULT = {0: 1.0, 1: 2.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0}   # class id -> per-tool multiplicity (2 shank_gap excluded)
        per = {}
        for c, _, _ in lm:
            if c in MULT: per[c] = per.get(c, 0) + 1
        vals = [n / MULT[c] for c, n in per.items()]
        if vals:
            avg_i = float(np.mean(vals)); med_i = float(np.median(vals)); disagree = (len(vals) >= 2 and max(vals) / max(min(vals), 1e-9) > 1.5)
        else: avg_i = med_i = 0.0; disagree = False
        # confident chains only (>= 2 landmark types): orphans not counted — the chain's over-count at high recall is orphans at their own weight
        conf_i = float(res.get("confident", res["count"])) if lm else 0.0
        tot_avg += avg_i; tot_med += med_i; tot_hyb += (res["count"] if (disagree and lm) else avg_i); n_dis += int(disagree); tot_conf += conf_i; tot_hyb2 += (conf_i if (disagree and lm) else avg_i)
    t = truth.get(snap); rows.append(dict(snapshot=snap, truth=t, count=tot, avg=int(round(tot_avg)), med=int(round(tot_med)), hybrid=int(round(tot_hyb)), chain_conf=int(round(tot_conf)), hybrid_conf=int(round(tot_hyb2)), islands=nisl, dets=dets, flag=int(flag), disagree=n_dis))
ok = [r for r in rows if r["truth"] is not None]; err = np.array([r["count"] - r["truth"] for r in ok])
for nm in ("avg", "med", "hybrid", "chain_conf", "hybrid_conf"):
    e2 = np.array([r[nm] - r["truth"] for r in ok]); print(f"{nm:7s} n={len(ok)}  exact {np.mean(e2 == 0):.0%}  +-1 {np.mean(abs(e2) <= 1):.0%}  +-2 {np.mean(abs(e2) <= 2):.0%}  MAE {abs(e2).mean():.2f}  bias {e2.mean():+.2f}")
print(f"chain   weights {os.path.basename(os.path.dirname(os.path.dirname(a.weights)))} conf {a.conf} p={a.p}  n={len(ok)}  exact {np.mean(err == 0):.0%}  +-1 {np.mean(abs(err) <= 1):.0%}  +-2 {np.mean(abs(err) <= 2):.0%}  MAE {abs(err).mean():.2f}  bias {err.mean():+.2f}  flagged {np.mean([r['flag'] for r in ok]):.0%}")
for lo, hi in ((1, 3), (4, 8), (9, 14), (15, 99)):
    b = [r for r in ok if lo <= r["truth"] <= hi]; e = np.array([r["count"] - r["truth"] for r in b])
    if len(b): print(f"   truth {lo:>2}-{hi:<2}: n={len(b):>3} exact {np.mean(e == 0):>4.0%} +-1 {np.mean(abs(e) <= 1):>4.0%} MAE {abs(e).mean():.2f} bias {e.mean():+.2f}")
if a.out:
    with open(a.out, "w", newline="") as f: w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
