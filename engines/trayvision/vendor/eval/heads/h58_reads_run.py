"""Reads for the H58 run, with today's models (lm_v4c + CoLSR hinge head), via servo_reads.reads (same crop path as live_loop).
Wide crops at 1920 and native 4K; each captured zoom frame read directly (no warping: the chained homographies drifted) at native scale and
downscaled to the wide-1920 px-per-tool scale (H55: the models were trained at that scale). Codes/text are never counted."""
import sys, os, json, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from servo_reads import reads
DELTA = os.path.join(HERE, "results/h45_colsr_single_2026-10-29/deltas/hinge_delta_e11.pth")
R = os.path.join(HERE, "results/zoom_probe_2026-10-30/calib"); RUN = f"{R}/run"; OUT = f"{R}/reads"; os.makedirs(OUT, exist_ok=True)
T = {k: v for k, v in json.load(open(f"{R}/targets.json")).items() if not k.startswith("_")}
wide = cv2.imread(f"{RUN}/wide_ref.png"); W = wide.shape[1]
def frame_bbox(f):
    """Tools in a zoom frame: warm metal inside the drape region, union bbox (normalised)."""
    small = cv2.resize(f, (960, 540)); hs = cv2.cvtColor(small, cv2.COLOR_BGR2HSV); hb = cv2.cvtColor(cv2.GaussianBlur(small, (21, 21), 0), cv2.COLOR_BGR2HSV)
    drape = ((hb[:, :, 0] >= 70) & (hb[:, :, 0] <= 115) & (hb[:, :, 1] > 12)).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(drape); i = 1 + int(np.argmax(st[1:, 4])) if n > 1 else 0
    cnt, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = np.zeros((540, 960), np.uint8)
    if cnt: cv2.fillPoly(hull, [cv2.convexHull(max(cnt, key=cv2.contourArea))], 1)
    warm = (((hs[:, :, 0] <= 35) | (hs[:, :, 0] >= 170)) & (hs[:, :, 1] > 45) & (hs[:, :, 2] > 60) & (hull > 0))
    warm[:40, :] = 0; warm[480:, 600:] = 0
    ys, xs = np.where(warm)
    if len(xs) < 200: return None
    x0, x1 = np.percentile(xs, [1, 99]); y0, y1 = np.percentile(ys, [1, 99])
    return dict(x=x0 / 960, y=y0 / 540, w=(x1 - x0) / 960, h=(y1 - y0) / 540)
rows = {}
for name, bb in T.items():
    out = {}
    out["wide_1920"] = reads(cv2.resize(wide, (1920, 1080), interpolation=cv2.INTER_AREA), bb, f"{name}_wide1920", OUT, DELTA)
    out["wide_4k"] = reads(wide, bb, f"{name}_wide4k", OUT, DELTA)
    for tag in ("framed_2", "scan_00", "scan_01"):
        p = f"{RUN}/{name}_{tag}.jpg"
        if not os.path.exists(p): continue
        f = cv2.imread(p); reg = json.load(open(p[:-4] + ".json")); b = frame_bbox(f)
        if b is None: out[tag] = dict(error="no tools found in frame"); continue
        out[f"{tag}_native"] = reads(f, b, f"{name}_{tag}_native", OUT, DELTA, union=True)
        s = 0.5 / max(1.0, reg["mag"])                                            # zoom px -> wide-1920 px per tool
        g = cv2.resize(f, (int(f.shape[1] * s), int(f.shape[0] * s)), interpolation=cv2.INTER_AREA)
        out[f"{tag}_1920scale"] = reads(g, b, f"{name}_{tag}_1920scale", OUT, DELTA, union=True)
        out[f"{tag}_native"]["mag_est"] = reg["mag"]
    rows[name] = out
    print(name, "truth", bb["truth"])
    for k, v in out.items():
        c = v.get("counts", {}); print(f"  {k:22s}", {kk: c.get(kk) for kk in ("colsr_hinge_040", "colsr_hinge_023", "hinge", "tip", "ring_metal", "boxlock")} if c else v.get("error"))
json.dump(rows, open(f"{OUT}/reads.json", "w"), indent=1, default=str)
