"""lm_gap_sheet.py — the synth→real gap, one picture. Rows = matched counts; columns =
(a) synth v2 crop + GT landmark boxes, (b) same crop + lm_v1 detections, (c) real fx stack island + lm_v1 detections, (d) raw real island, no boxes.
usage: python3 lm_gap_sheet.py --weights best.pt --crops <_crops/v2> --frames <fx frames> --islands <sam3 c03 pngs> --out sheet.jpg --counts 3,5,8,11,16,20"""
import argparse, glob, os, re, numpy as np, cv2
from ultralytics import YOLO
CLASSES = ["ring_metal", "ring_hole", "shank_flat", "shank_profile", "boxlock", "tip"]
COL = {0: (0, 200, 255), 1: (0, 120, 255), 2: (200, 200, 0), 3: (0, 220, 0), 4: (255, 0, 200), 5: (0, 0, 255)}
TW, TH = 420, 760

def fit(img, label):
    s = min((TW - 8) / img.shape[1], (TH - 36) / img.shape[0]); im = cv2.resize(img, None, fx=s, fy=s)
    tile = np.full((TH, TW, 3), 24, np.uint8); tile[32:32 + im.shape[0], 4:4 + im.shape[1]] = im
    cv2.putText(tile, label, (4, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1); return tile

def draw_det(model, img, dev):
    res = model.predict(img, imgsz=1024, conf=0.25, device=dev, verbose=False, max_det=300)[0]
    ov = img.copy(); n = {c: 0 for c in CLASSES}
    for b, c in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.cls.cpu().numpy().astype(int)):
        x0, y0, x1, y1 = b.astype(int); cv2.rectangle(ov, (x0, y0), (x1, y1), COL[int(c)], 2); n[CLASSES[c]] += 1
    return ov, n

def main():
    ap = argparse.ArgumentParser()
    for k in ("weights", "crops", "frames", "islands", "out"): ap.add_argument("--" + k, required=True)
    ap.add_argument("--counts", default="3,5,8,11,16,20"); ap.add_argument("--device", default="mps")
    a = ap.parse_args(); model = YOLO(a.weights); rows = []
    for n in [int(x) for x in a.counts.split(",")]:
        # synth: pick the crop whose aspect is closest to a real on-edge stack island (tall), deterministic
        cands = sorted(glob.glob(os.path.join(a.crops, "counts", f"{n:02d}", "*.jpg")))
        if not cands: continue
        sp = cands[len(cands) // 3]; simg = cv2.imread(sp); h, w = simg.shape[:2]
        gt = simg.copy(); ng = {c: 0 for c in CLASSES}
        for l in open(os.path.join(a.crops, "labels", f"{n:02d}", os.path.basename(sp)[:-4] + ".txt")):
            p = l.split(); c = int(p[0]); cx, cy, bw, bh = [float(v) for v in p[1:5]]
            if c == 5 and float(p[5]) < 0.02: continue
            if c in (0, 3, 4) and float(p[5]) < 0.05: continue
            cv2.rectangle(gt, (int((cx - bw / 2) * w), int((cy - bh / 2) * h)), (int((cx + bw / 2) * w), int((cy + bh / 2) * h)), COL[c], 2); ng[CLASSES[c]] += 1
        sdet, ns = draw_det(model, simg, a.device)
        # real: largest island of the first cam102 frame for this count
        fr = sorted(glob.glob(os.path.join(a.frames, f"fx{n}_*cam102_0001.jpg")))
        if not fr: continue
        img = cv2.imread(fr[0]); lab = cv2.imread(os.path.join(a.islands, os.path.basename(fr[0])[:-4] + ".png"), cv2.IMREAD_UNCHANGED)
        H, W = lab.shape; best = max(((int((lab == k).sum()), k) for k in np.unique(lab) if k != 0 and (lab == k).sum() < 0.2 * H * W))[1]
        ys, xs = np.where(lab == best); y0, x0 = max(0, ys.min() - 48), max(0, xs.min() - 48)
        crop = img[y0:ys.max() + 48, x0:xs.max() + 48].copy(); raw = crop.copy()
        halo = cv2.dilate((lab[y0:ys.max() + 48, x0:xs.max() + 48] == best).astype(np.uint8), np.ones((25, 25), np.uint8)); crop[halo == 0] = 0  # black outside, as the synth crops are
        rdet, nr = draw_det(model, crop, a.device)
        f = lambda d: f"tip {d['tip']} bl {d['boxlock']} rm {d['ring_metal']} rh {d['ring_hole']}"
        rows.append(np.hstack([fit(gt, f"SYNTH n={n} GT: {f(ng)}"), fit(sdet, f"SYNTH n={n} lm_v1: {f(ns)}"),
                               fit(rdet, f"REAL fx{n} lm_v1: {f(nr)}"), fit(raw, f"REAL fx{n} raw (truth {n})")]))
        print(n, "synth GT", f(ng), "| synth det", f(ns), "| real det", f(nr), flush=True)
    sheet = np.vstack(rows); cv2.imwrite(a.out, sheet, [cv2.IMWRITE_JPEG_QUALITY, 88]); print("wrote", a.out, sheet.shape)

if __name__ == "__main__":
    main()
