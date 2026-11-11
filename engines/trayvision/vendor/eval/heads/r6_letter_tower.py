r"""r6_letter_tower.py — SAM 3 'metal' (conf 0.5) on a few frames per September clip -> lettered island overlays (A.. left to right)
so Sean can type a count per letter. Also writes letters.json {frame: [{letter, bbox, area}]} for the later crop/label step.
  python r6_letter_tower.py <frames_dir> <out_dir> [--per-clip 2]"""
import argparse, glob, os, json, re
import cv2, numpy as np
from ultralytics.models.sam.predict import SAM3SemanticPredictor
ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("out"); ap.add_argument("--per-clip", type=int, default=2); ap.add_argument("--weights", default=r"C:\HoloScan_work\sam3\sam3.pt"); ap.add_argument("--conf", type=float, default=0.3); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); p = SAM3SemanticPredictor(overrides=dict(model=a.weights, conf=a.conf, imgsz=1008, device=0, task="segment", mode="predict", retina_masks=True, verbose=False, save=False))
by = {}
for f in sorted(glob.glob(os.path.join(a.frames, "*", "*.jpg"))): by.setdefault(os.path.basename(os.path.dirname(f)), []).append(f)
letters = {}
for clip, fs in sorted(by.items()):
    picks = [fs[len(fs) // 6], fs[len(fs) // 3]][:a.per_clip]
    for f in picks:
        im = cv2.imread(f); H, W = im.shape[:2]; r = p(source=f, text=["metal surgical instrument", "metal"])[0]; union = np.zeros((H, W), np.uint8)
        if r.masks is not None:
            for mk in r.masks.data.cpu().numpy(): union |= cv2.resize(mk.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        n, lab, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(union, np.ones((31, 31), np.uint8)), 8)
        comps = sorted([i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 4000 and st[i, cv2.CC_STAT_AREA] < 0.3 * H * W], key=lambda i: st[i, cv2.CC_STAT_LEFT]); ov = im.copy(); rec = []
        for j, i in enumerate(comps):
            x, y, w, h = [int(v) for v in st[i, :4]]; L = chr(65 + j); cv2.rectangle(ov, (x, y), (x + w, y + h), (0, 255, 255), 6); cv2.putText(ov, L, (x, max(70, y - 14)), cv2.FONT_HERSHEY_SIMPLEX, 2.4, (0, 255, 255), 7); rec.append({"letter": L, "bbox": [x, y, x + w, y + h], "area": int(st[i, cv2.CC_STAT_AREA])})
        stem = clip + "_" + os.path.splitext(os.path.basename(f))[0]; cv2.putText(ov, f"{stem}   {len(comps)} metal islands, A.. left to right", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
        cv2.imwrite(os.path.join(a.out, stem + ".jpg"), cv2.resize(ov, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 85]); letters[stem] = rec; print(stem, "islands", len(comps), flush=True)
json.dump(letters, open(os.path.join(a.out, "letters.json"), "w"), indent=1); print("DONE", flush=True)
