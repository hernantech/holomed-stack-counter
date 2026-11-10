r"""r6_regions_tower.py — per-clip GROUP REGION boxes from reference frames: SAM 3 'metal' (conf 0.3) union -> erode (split touching
groups) -> components -> boxes dilated back, numbered left->right, drawn on the frame. Output regions_<clip>.jpg + regions.json.
The scenes are static (tripod + exposure sweeps), so one set of region boxes per clip serves every frame.
  python r6_regions_tower.py <frames_root> <out_dir> [--erode 45] [--min-area 1500]"""
import argparse, glob, os, json, cv2, numpy as np
from ultralytics.models.sam.predict import SAM3SemanticPredictor
ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("out"); ap.add_argument("--erode", type=int, default=45); ap.add_argument("--min-area", type=int, default=1500); ap.add_argument("--weights", default=r"C:\HoloScan_work\sam3\sam3.pt"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); p = SAM3SemanticPredictor(overrides=dict(model=a.weights, conf=0.3, imgsz=1008, device=0, task="segment", mode="predict", retina_masks=True, verbose=False, save=False))
R = {}
for cdir in sorted(glob.glob(os.path.join(a.frames, "C00*"))):
    clip = os.path.basename(cdir); fs = sorted(glob.glob(os.path.join(cdir, "*.jpg"))); ref = [fs[len(fs) // 6], fs[len(fs) // 4], fs[len(fs) // 3]]
    im0 = cv2.imread(ref[0]); H, W = im0.shape[:2]; union = np.zeros((H, W), np.uint8)
    for f in ref:   # union over 3 bright-ish frames so a dark frame cannot drop a group
        r = p(source=f, text=["metal surgical instrument", "metal"])[0]
        if r.masks is not None:
            for mk in r.masks.data.cpu().numpy(): union |= cv2.resize(mk.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
    big = (union > 0).astype(np.uint8); er = cv2.erode(big, np.ones((a.erode, a.erode), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(er, 8)
    comps = sorted([i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= a.min_area], key=lambda i: st[i, cv2.CC_STAT_LEFT]); ov = im0.copy(); recs = []
    for j, i in enumerate(comps):
        m = cv2.dilate((lab == i).astype(np.uint8), np.ones((a.erode + 20, a.erode + 20), np.uint8)) & big; ys, xs = np.nonzero(m)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()); recs.append({"idx": j + 1, "bbox": [x0, y0, x1, y1], "area": int(m.sum())})
        cv2.rectangle(ov, (x0, y0), (x1, y1), (0, 255, 255), 6); cv2.putText(ov, str(j + 1), (x0, max(70, y0 - 14)), cv2.FONT_HERSHEY_SIMPLEX, 2.6, (0, 255, 255), 7)
    cv2.putText(ov, f"{clip}  {len(recs)} regions (erode {a.erode})", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 0), 4)
    cv2.imwrite(os.path.join(a.out, f"regions_{clip}.jpg"), cv2.resize(ov, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 85]); cv2.imwrite(os.path.join(a.out, f"union_{clip}.png"), big * 255)
    R[clip] = {"ref_frames": [os.path.basename(f) for f in ref], "regions": recs}; print(clip, "regions", len(recs), [r["bbox"] for r in recs], flush=True)
json.dump(R, open(os.path.join(a.out, "regions.json"), "w"), indent=1); print("DONE", flush=True)
