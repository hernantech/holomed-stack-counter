"""export_island_crops.py — kept-island crops (bbox + pad, black outside the island) for a frames dir + label maps + qq JSONs, same keep rule as the
readout, so Marigold normals can be run per island. Writes <out>/<stem>_i<k>.png and <out>/index.csv (stem, k, x0, y0, x1, y1)."""
import argparse, csv, glob, json, os, re, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orientation_equations import kept_islands
ap = argparse.ArgumentParser(); ap.add_argument("--frames", required=True); ap.add_argument("--labelmaps", required=True); ap.add_argument("--qq-json", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--work-width", type=int, default=1920); ap.add_argument("--pad", type=int, default=24); ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); rows = []
for f in sorted(glob.glob(os.path.join(a.frames, "*.png")) + glob.glob(os.path.join(a.frames, "*.jpg"))):
    stem = os.path.splitext(os.path.basename(f))[0]; snap = re.match(r"(?:live_)?(\d+_\d+)", stem)
    lm = os.path.join(a.labelmaps, stem + ".png")
    if not os.path.exists(lm) and snap: lm = os.path.join(a.labelmaps, snap.group(1) + "_cam102_raw.png")
    qj = os.path.join(a.qq_json, stem + "_count.json")
    if not os.path.exists(qj) and snap: qj = os.path.join(a.qq_json, snap.group(1) + "_cam102_raw_count.json")
    if not (os.path.isfile(lm) and os.path.isfile(qj)): continue
    img = cv2.imread(f); lab = cv2.imread(lm, cv2.IMREAD_UNCHANGED); H, W = img.shape[:2]
    if a.work_width and W > a.work_width:
        sc = a.work_width / W; img = cv2.resize(img, (a.work_width, int(round(H * sc))), interpolation=cv2.INTER_AREA); lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST); H, W = img.shape[:2]
    stacks = json.load(open(qj))["stacks"]; masks = [(int(v), lab == v) for v in np.unique(lab) if v != 0]
    for k, (x, mk) in enumerate(kept_islands([m for _, m in masks], stacks, W, H, a.min_area, a.edge), 1):
        ys, xs = np.where(mk); x0, y0, x1, y1 = max(0, xs.min() - a.pad), max(0, ys.min() - a.pad), min(W, xs.max() + a.pad), min(H, ys.max() + a.pad)
        crop = img[y0:y1, x0:x1].copy(); crop[~mk[y0:y1, x0:x1]] = 0
        cv2.imwrite(os.path.join(a.out, f"{stem}_i{k}.png"), crop); rows.append(dict(stem=stem, k=k, x0=x0, y0=y0, x1=x1, y1=y1))
with open(os.path.join(a.out, "index.csv"), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("crops", len(rows))
