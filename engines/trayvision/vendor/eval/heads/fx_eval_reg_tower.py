r"""fx_eval_reg_tower.py — score a count-regression head on the October PTZ stack clips: biggest SAM 3 island per keyframe (conf-0.3 maps),
decomposer crop recipe, prediction per frame; per clip: median / p25-p75 over ALL frames and over settled frames (per-clip skin gate).
  python fx_eval_reg_tower.py <best.pt> <frames_dir> <sam3_png_dir> <manifest.json> <out.csv> [--img 512]"""
import argparse, glob, json, os, re, statistics, csv, collections
import cv2, numpy as np, torch, torch.nn as nn, torchvision

def norm_axis(crop, target):
    """resize so the island's major axis (minAreaRect of non-black pixels) == target px; 0 = off"""
    if not target: return crop
    g = (crop.max(axis=2) > 8).astype(np.uint8); pts = cv2.findNonZero(g)
    if pts is None or len(pts) < 20: return crop
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts); L = max(w, h)
    if L < 10: return crop
    s = target / L; return cv2.resize(crop, (max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
ap = argparse.ArgumentParser(); ap.add_argument("weights"); ap.add_argument("frames"); ap.add_argument("png"); ap.add_argument("manifest"); ap.add_argument("out"); ap.add_argument("--img", type=int, default=512); ap.add_argument("--norm", type=int, default=0); ap.add_argument("--overlays", default=None, help="dir: write a per-frame overlay with the predicted count"); a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m = torchvision.models.resnet50(); m.fc = nn.Linear(2048, 1); m.load_state_dict(torch.load(a.weights, map_location="cpu")); m = m.to(dev).eval()
man = json.load(open(a.manifest)); staged = {c["file"].replace(".mkv", ""): c["count"] for c in man["clips"]}
def prep(crop):
    crop = norm_axis(crop, a.norm); h, w = crop.shape[:2]; s = min(1.0, a.img / max(h, w)); im = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s)))); c = np.zeros((a.img, a.img, 3), np.uint8); oy, ox = (a.img - im.shape[0]) // 2, (a.img - im.shape[1]) // 2; c[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
    x = torch.from_numpy(c[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0; return ((x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]).unsqueeze(0)
def skin(im, b):
    x0, y0, x1, y1 = b; w, h = x1 - x0, y1 - y0; x0, y0 = max(0, int(x0 - .15 * w)), max(0, int(y0 - .15 * h)); x1, y1 = min(im.shape[1], int(x1 + .15 * w)), min(im.shape[0], int(y1 + .15 * h))
    return float(cv2.inRange(cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb), (0, 135, 85), (255, 180, 135)).mean() / 255)
by = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(a.frames, "*.jpg"))):
    stem = os.path.splitext(os.path.basename(f))[0]; lp = os.path.join(a.png, stem + ".png")
    if not os.path.exists(lp): continue
    lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED); H, W = lab.shape; isl = [(int((lab == k).sum()), k) for k in range(1, int(lab.max()) + 1)]; isl = [(ar, k) for ar, k in isl if 1500 <= ar <= 0.2 * H * W]
    if not isl: continue
    ar, k = max(isl); im = cv2.imread(f); mk = (lab == k).astype(np.uint8); ys, xs = np.nonzero(mk); x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    mk = cv2.dilate(mk, np.ones((25, 25), np.uint8)); x0, y0, x1, y1 = max(0, x - 60), max(0, y - 60), min(W, x + w + 60), min(H, y + h + 60); crop = im[y0:y1, x0:x1].copy(); crop[~(mk[y0:y1, x0:x1] > 0)] = 0
    s = min(1.0, 1024 / max(crop.shape[:2])); crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
    with torch.no_grad(): p = float(m(prep(crop).to(dev)).item())
    if a.overlays:
        os.makedirs(a.overlays, exist_ok=True); ov = im.copy(); cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 255, 255), 5); clipname = re.sub(r"_\d{4}$", "", stem); cv2.putText(ov, f"{stem}  staged {staged.get(clipname, '?')}  pred {p:.1f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 255), 4); cv2.imwrite(os.path.join(a.overlays, stem + '.jpg'), cv2.resize(ov, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    by[re.sub(r"_\d{4}$", "", stem)].append((skin(im, (x0, y0, x1, y1)), p))
rows = []; print(f"{'clip':<18} staged  all: med p25-p75   settled: n med p25-p75  exact%")
for clip, L in sorted(by.items(), key=lambda kv: (staged.get(kv[0], 0), kv[0])):
    st = staged.get(clip); s = sorted(x[0] for x in L); thr = s[len(s) // 4] + 0.03; S = [x for x in L if x[0] <= thr]; P = sorted(x[1] for x in L); Q = sorted(x[1] for x in S)
    ex = 100 * sum(1 for v in Q if round(v) == st) / max(1, len(Q))
    print(f"{clip:<18} {st:>3}    {statistics.median(P):5.1f} {P[len(P)//4]:5.1f}-{P[3*len(P)//4]:<5.1f}   {len(S):>3} {statistics.median(Q):5.1f} {Q[len(Q)//4]:5.1f}-{Q[3*len(Q)//4]:<5.1f}  {ex:3.0f}", flush=True)
    rows.append([clip, st, len(L), round(statistics.median(P), 2), len(S), round(statistics.median(Q), 2), round(Q[len(Q)//4], 2), round(Q[3*len(Q)//4], 2), round(ex)])
with open(a.out, "w", newline="") as f: w = csv.writer(f); w.writerow(["clip", "staged", "frames", "median_all", "settled", "median_settled", "p25", "p75", "exact_settled_%"]); w.writerows(rows)
print("DONE", flush=True)
