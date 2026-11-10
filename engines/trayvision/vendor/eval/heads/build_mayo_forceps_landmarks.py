r"""build_mayo_forceps_landmarks.py — FORCEPS-ONLY subset of the Mayo GoPro final package (labels_2026-09-14/final/package) -> landmark boxes
(our 6 classes, flat convention) + island crops at the lm_v2b unit. Real footage, flat trays, per-instrument VISIBLE masks (uncompressed COCO RLE).
Per frame: keep instruments with family == forceps; decode visible_rle; derive per tool (same geometry as build_colsr_synth_landmarks.derive):
  ring end = wider end; tip = visible far 12 % at the jaw end; shank_profile = visible 30-70 % band; ring_hole = enclosed background inside
  the ring region's hull (flat trays -> holes, no arcs). Islands = connected components of the union of ALL instrument masks (forceps + others,
  dilated 9 px) so crops look like SAM 3 islands; a crop is kept when it holds >= 2 forceps boxes. Boxes of non-forceps tools are NOT written
  (those pixels stay visible in the crop, unlabeled — note for training: other tool types are background here).
Output: <out>/images, <out>/labels (YOLO), manifest.csv (frame, crop, n_forceps_in_crop, n_other_tools, stack_ids), review_sheet.jpg.
usage: python3 build_mayo_forceps_landmarks.py --package <package dir> --images <rf_cache/img> --out <dir> [--max-frames N] [--sheet 20]
"""
import argparse, csv, glob, json, os, random, sys
import cv2, numpy as np
from pycocotools import mask as M
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_colsr_synth_landmarks import derive, CLASSES, C

def rle_to_mask(r):
    rle = {"size": r["size"], "counts": r["counts"]}
    if isinstance(rle["counts"], list): rle = M.frPyObjects(rle, rle["size"][0], rle["size"][1])
    return np.ascontiguousarray(M.decode(rle)).astype(np.uint8)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--package", required=True); ap.add_argument("--images", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--max-frames", type=int, default=0); ap.add_argument("--sheet", type=int, default=20); ap.add_argument("--pad", type=int, default=48); ap.add_argument("--rim", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(os.path.join(a.out, "images"), exist_ok=True); os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    recs = sorted(glob.glob(os.path.join(a.package, "frames", "*.jpg.json"))); random.Random(a.seed).shuffle(recs)
    rows = []; sheet = []; frames_used = 0; cls_counts = {}; n_forceps_boxes = 0
    for rp in recs:
        if a.max_frames and frames_used >= a.max_frames: break
        d = json.load(open(rp)); fname = d["frame"] if d.get("frame", "").endswith(".jpg") else os.path.basename(rp)[:-5]
        ip = os.path.join(a.images, fname)
        if not os.path.exists(ip): continue
        ins = d["instruments"]; forceps = [i for i in ins if i.get("family") == "forceps"]
        if not forceps: continue
        img = cv2.imread(ip); H, W = img.shape[:2]
        if (H, W) != tuple(forceps[0]["visible_rle"]["size"]): continue
        union = np.zeros((H, W), np.uint8); fmasks = []; boxes = []
        for i in ins:
            try: m = rle_to_mask(i["visible_rle"])
            except Exception: continue
            union |= m
            if i.get("family") == "forceps" and m.sum() > 200:
                fmasks.append((i, m))
                for cls, b in derive(m, m, "flat"): boxes.append((C[cls], b, i.get("stack_id")))
        if not boxes: continue
        n, lab = cv2.connectedComponents(cv2.dilate(union, np.ones((9, 9), np.uint8))); got = 0
        for k in range(1, n):
            mk = (lab == k) & (union > 0)
            if mk.sum() < 3000: continue
            ys, xs = np.where(mk); x0, y0, x1, y1 = max(0, xs.min() - a.pad), max(0, ys.min() - a.pad), min(W, xs.max() + a.pad), min(H, ys.max() + a.pad)
            crop = img[y0:y1, x0:x1].copy(); dil = cv2.dilate(mk[y0:y1, x0:x1].astype(np.uint8), np.ones((2 * a.rim + 1,) * 2, np.uint8)); crop[dil == 0] = 0
            cw, ch = x1 - x0, y1 - y0; lines = []; draw = crop.copy(); stacks = set(); nf = 0
            for cls, (bx0, by0, bx1, by1), sid in boxes:
                cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                if not (x0 <= cx < x1 and y0 <= cy < y1) or not dil[min(ch - 1, int(cy - y0)), min(cw - 1, int(cx - x0))]: continue
                lines.append(f"{cls} {(cx - x0) / cw:.6f} {(cy - y0) / ch:.6f} {(bx1 - bx0) / cw:.6f} {(by1 - by0) / ch:.6f}"); stacks.add(sid)
                if cls == C["tip"]: nf += 1
                cv2.rectangle(draw, (int(bx0 - x0), int(by0 - y0)), (int(bx1 - x0), int(by1 - y0)), [(255, 200, 0), (0, 120, 255), (0, 200, 200), (0, 220, 0), (200, 0, 255), (0, 0, 255)][cls], 2)
            if len(lines) < 2: continue
            n_other = sum(1 for i in ins if i.get("family") != "forceps" and x0 <= (int(json.loads(i["bbox_visible"])[0]) + int(json.loads(i["bbox_visible"])[2])) / 2 < x1 and y0 <= (int(json.loads(i["bbox_visible"])[1]) + int(json.loads(i["bbox_visible"])[3])) / 2 < y1) if isinstance(ins[0].get("bbox_visible"), str) else -1
            stem = f"{os.path.splitext(fname)[0]}_i{k}"; cv2.imwrite(os.path.join(a.out, "images", stem + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            open(os.path.join(a.out, "labels", stem + ".txt"), "w").write("\n".join(lines) + "\n"); got += 1; n_forceps_boxes += len(lines)
            for l in lines: cls_counts[CLASSES[int(l.split()[0])]] = cls_counts.get(CLASSES[int(l.split()[0])], 0) + 1
            rows.append(dict(frame=fname, crop=stem, n_forceps_tips=nf, n_other_tools=n_other, stack_ids="|".join(str(s) for s in sorted(stacks, key=str)), boxes=len(lines), crop_w=cw, crop_h=ch))
            if len(sheet) < a.sheet: s = 520 / max(draw.shape[:2]); sheet.append((stem, cv2.resize(draw, None, fx=s, fy=s)))
        if got: frames_used += 1
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if sheet:
        tiles = []
        for stem, im in sheet:
            t = np.zeros((560, 520, 3), np.uint8); t[40:40 + im.shape[0], :im.shape[1]] = im; cv2.putText(t, stem, (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1); tiles.append(t)
        cols = 4; rws = (len(tiles) + cols - 1) // cols; S = np.zeros((rws * 560, cols * 520, 3), np.uint8)
        for i, t in enumerate(tiles): rr, cc = divmod(i, cols); S[rr * 560:(rr + 1) * 560, cc * 520:(cc + 1) * 520] = t
        cv2.imwrite(os.path.join(a.out, "review_sheet.jpg"), S, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"frames used {frames_used}  crops {len(rows)}  boxes {n_forceps_boxes}  per class {cls_counts}")

if __name__ == "__main__":
    main()
