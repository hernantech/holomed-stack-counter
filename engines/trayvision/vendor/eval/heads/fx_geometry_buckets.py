"""fx_geometry_buckets.py — per-frame sr_v1 prediction on the PTZ stack clips + geometry of the stack island (perspective = distance of the
island centroid from the optical axis; shape = width/length of the minAreaRect = how fanned/flat the row is; axis angle), then error buckets.
No lean label exists; this uses what the mask itself says. CPU, local.  python3 fx_geometry_buckets.py [--out results/sr_v1/frames_geom.csv]"""
import argparse, glob, os, re, csv, json, statistics, collections
import cv2, numpy as np, torch, torch.nn as nn, torchvision
ap = argparse.ArgumentParser(); ap.add_argument("--weights", default="weights/sr_v1/best.pt"); ap.add_argument("--out", default="results/sr_v1/frames_geom.csv"); a = ap.parse_args()
m = torchvision.models.resnet50(); m.fc = nn.Linear(2048, 1); m.load_state_dict(torch.load(a.weights, map_location="cpu")); m.eval()
ST = {"fx3_01": 3, "fx5_01": 5, "fx8_01": 8, "fx11_01": 11, "fx13_01": 13, "fx16_01": 16, "fx20_auto": 20}
def prep(crop):
    h, w = crop.shape[:2]; s = min(1.0, 512 / max(h, w)); im = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s)))); c = np.zeros((512, 512, 3), np.uint8); oy, ox = (512 - im.shape[0]) // 2, (512 - im.shape[1]) // 2; c[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
    x = torch.from_numpy(c[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0; return ((x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]).unsqueeze(0)
def skin(im, b):
    x0, y0, x1, y1 = b; w, h = x1 - x0, y1 - y0; x0, y0 = max(0, int(x0 - .15 * w)), max(0, int(y0 - .15 * h)); x1, y1 = min(im.shape[1], int(x1 + .15 * w)), min(im.shape[0], int(y1 + .15 * h))
    return float(cv2.inRange(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb), (0, 135, 85), (255, 180, 135)).mean() / 255)
rows = []
for f in sorted(glob.glob("results/fx_frames/*.jpg")):
    stem = os.path.splitext(os.path.basename(f))[0]; lp = f"results/fx_sam3_c03/{stem}.png"
    if not os.path.exists(lp): continue
    lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED); H, W = lab.shape; isl = [(int((lab == k).sum()), k) for k in range(1, int(lab.max()) + 1)]; isl = [(ar, k) for ar, k in isl if 1500 <= ar <= 0.2 * H * W]
    if not isl: continue
    ar, k = max(isl); mk = (lab == k).astype(np.uint8); pts = cv2.findNonZero(mk); (cx, cy), (rw, rh), ang = cv2.minAreaRect(pts); L, Wd = max(rw, rh), min(rw, rh)
    im = cv2.imread(f); ys, xs = np.nonzero(mk); x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    md = cv2.dilate(mk, np.ones((25, 25), np.uint8)); x0, y0, x1, y1 = max(0, x - 60), max(0, y - 60), min(W, x + w + 60), min(H, y + h + 60); crop = im[y0:y1, x0:x1].copy(); crop[~(md[y0:y1, x0:x1] > 0)] = 0
    s = min(1.0, 1024 / max(crop.shape[:2])); crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
    with torch.no_grad(): p = float(m(prep(crop)).item())
    clip = re.sub(r"_\d{4}$", "", stem); st = ST[clip.rsplit("_cam", 1)[0]]
    rows.append({"frame": stem, "clip": clip, "staged": st, "pred": round(p, 2), "skin": round(skin(im, (x0, y0, x1, y1)), 3), "offaxis": round(float(np.hypot(cx - W / 2, cy - H / 2) / (W / 2)), 3), "aspect_w_over_l": round(float(Wd / max(1, L)), 3), "width_px": int(Wd), "length_px": int(L), "area": ar})
with open(a.out, "w", newline="") as fo: w = csv.DictWriter(fo, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
# settled gate per clip, then buckets on settled frames: ratio pred/staged by tercile of each geometry feature
by = collections.defaultdict(list)
for r in rows: by[r["clip"]].append(r)
settled = []
for clip, L in by.items():
    s = sorted(x["skin"] for x in L); thr = s[len(s) // 4] + 0.03; settled += [x for x in L if x["skin"] <= thr]
print("settled frames", len(settled), "of", len(rows))
for feat in ("offaxis", "aspect_w_over_l", "width_px"):
    v = sorted(x[feat] for x in settled); t1, t2 = v[len(v) // 3], v[2 * len(v) // 3]
    for name, sel in (("low", lambda x: x[feat] <= t1), ("mid", lambda x: t1 < x[feat] <= t2), ("high", lambda x: x[feat] > t2)):
        S = [x for x in settled if sel(x)]; ratio = [x["pred"] / x["staged"] for x in S]; big = [x["pred"] / x["staged"] for x in S if x["staged"] >= 11]
        print(f"{feat:<16} {name:<4} n={len(S):>3}  pred/staged median {statistics.median(ratio):.2f}  (stacks>=11: {statistics.median(big) if big else float('nan'):.2f}, n={len(big)})")
# within-clip: does the ratio track the shape within the same count?
print("\nwithin-clip correlation of pred with aspect (same staged count):")
for clip, L in sorted(by.items()):
    S = [x for x in L if x in settled]
    if len(S) < 6: continue
    xs = [x["aspect_w_over_l"] for x in S]; ys = [x["pred"] for x in S]; mx, my = statistics.mean(xs), statistics.mean(ys); num = sum((x - mx) * (y - my) for x, y in zip(xs, ys)); den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    print(f"  {clip:<18} staged {ST[clip.rsplit('_cam',1)[0]]:>2}  r(pred, width/length) = {num / den if den else 0:+.2f}   pred range {min(ys):.1f}-{max(ys):.1f}  aspect range {min(xs):.2f}-{max(xs):.2f}")
