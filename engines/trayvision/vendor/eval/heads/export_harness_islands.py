"""export_harness_islands.py — write the harness (GX010041–42) stage-1 island crops to disk with the SAME recipe as
sources/visible_islands.py (rim 12 dilated halo, pad 48, black outside, max side 1024) so a per-island head can be scored
against the decomposer. Output: heads/harness_islands/<frame-stem>__isl<k>.jpg + manifest.csv (frame, island, gt_n, bin, pred_<tag>).
GT per island = GT tools (gt.load, visible masks at half res) whose visible pixels fall >= 50 % inside the stage-1 island (rim-dilated);
decomposer count per island = dets in peel/preds/<tag>/<frame>.json with det["island"] == PNG id and score >= 0.25 (harness config A floor).
NOTE: rows.jsonl islands[] are GT-amodal islands (gt.py numbering) and do NOT correspond to stage-1 PNG ids — never join on them.
  python3 heads/export_harness_islands.py --tag islands_B12_mnms05"""
import argparse, csv, json, os, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); EV = os.path.dirname(HERE); PEEL = os.path.join(EV, "peel"); sys.path.insert(0, PEEL); import paths, gt
PRED = os.path.join(PEEL, "..", "..", "Synth", "local", "labels_2026-09-14", "derived", "stage1_pred_all")
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="islands_B12_mnms05"); ap.add_argument("--rim", type=int, default=12); ap.add_argument("--pad", type=int, default=48)
ap.add_argument("--max-side", type=int, default=1024); ap.add_argument("--min-area", type=int, default=1500); ap.add_argument("--manifest-only", action="store_true"); ap.add_argument("--clips", default=None, help="comma list of clip prefixes (default: the held-out harness clips)"); ap.add_argument("--pred-dir", default=None, help="stage-1 label PNG dir (default stage1_pred_all = YOLO metal)"); ap.add_argument("--conf", type=float, default=0.25); ap.add_argument("--out", default=os.path.join(HERE, "harness_islands")); a = ap.parse_args()
PRED = a.pred_dir or PRED; os.makedirs(a.out, exist_ok=True)
BIN = lambda n: "1" if n == 1 else "2-3" if n <= 3 else "4-5" if n <= 5 else "6-10" if n <= 10 else "11+"
man = []
for fr in paths.frames(a.clips.split(',') if a.clips else paths.HELDOUT_CLIPS):
    g = gt.load(fr); tools = g["tools"] if isinstance(g, dict) else g[0]
    pj = os.path.join(PEEL, "preds", a.tag, fr[:-4] + ".json"); dets = json.load(open(pj))["dets"] if os.path.exists(pj) else []
    im = None if a.manifest_only else cv2.imread(os.path.join(paths.IMG, fr))
    lab = cv2.imread(os.path.join(PRED, fr[:-4] + ".png"), cv2.IMREAD_UNCHANGED); H, W = lab.shape[:2]
    for kk in range(1, int(lab.max()) + 1):
        isl = (lab == kk).astype(np.uint8)
        if int(isl.sum()) < a.min_area: continue
        ys, xs = np.nonzero(isl); x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        if a.rim: isl = cv2.dilate(isl, np.ones((2 * a.rim + 1, 2 * a.rim + 1), np.uint8))
        half = cv2.resize(isl, (W // paths.S, H // paths.S), interpolation=cv2.INTER_NEAREST) > 0
        n_gt = sum(1 for t in tools if t["vis"].sum() > 0 and (t["vis"] & half).sum() >= 0.5 * t["vis"].sum())
        n_dec = sum(1 for d in dets if d.get("island") == kk and d["score"] >= a.conf)
        name = f"{fr[:-4]}__isl{kk}.jpg"
        if not a.manifest_only:
            x0, y0 = max(0, x - a.rim - a.pad), max(0, y - a.rim - a.pad); x1, y1 = min(W, x + w + a.rim + a.pad), min(H, y + h + a.rim + a.pad)
            crop = im[y0:y1, x0:x1].copy(); crop[~(isl[y0:y1, x0:x1] > 0)] = 0; ch, cw = crop.shape[:2]
            s = min(1.0, a.max_side / max(ch, cw))
            if s < 1: crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            cv2.imwrite(os.path.join(a.out, name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        man.append([name, fr, kk, n_gt if n_gt else "", BIN(n_gt) if n_gt else "", n_dec, ""])
with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["file", "frame", "island", "gt_n", "bin", f"pred_{a.tag}", "tp"]); w.writerows(man)
import collections; print("islands", len(man), "frames", len(set(m[1] for m in man)), "with gt:", sum(1 for m in man if m[3] != ""), "bins", dict(collections.Counter(m[4] for m in man)))
