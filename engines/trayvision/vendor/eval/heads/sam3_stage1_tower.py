r"""sam3_stage1_tower.py — SAM 3 (text-prompted) as Phase 1 on a folder of full frames → stage-1 label PNGs in the harness format
(uint16, 0 = background, 1..N = connected components of the union of all accepted masks) + per-frame json (prompt scores, n masks).
Runs through ultralytics' SAM3SemanticPredictor (official sam3.pt) — NOT SAM("sam3.pt"), which builds the interactive model without text support (verified 2026-10-21, ultralytics 8.4.183).  Usage (tower, ROCm venv):
  python sam3_stage1_tower.py <sam3.pt> <frames_dir> <out_dir> [--text "surgical instrument,metal"] [--conf 0.3] [--imgsz 1008]
Verify by result: out_dir must hold one PNG per frame and a sheet is made on the Mac; an exit code proves nothing."""
import argparse, glob, json, os, time
import cv2, numpy as np, torch
from ultralytics.models.sam.predict import SAM3SemanticPredictor
ap = argparse.ArgumentParser(); ap.add_argument("weights"); ap.add_argument("frames"); ap.add_argument("out")
ap.add_argument("--text", default="surgical instrument,metal"); ap.add_argument("--conf", type=float, default=0.1); ap.add_argument("--imgsz", type=int, default=1008)
ap.add_argument("--min-area", type=int, default=400); ap.add_argument("--stride", type=int, default=1, help="process every Nth frame (sorted)"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); texts = [t.strip() for t in a.text.split(",") if t.strip()]
dev = 0 if torch.cuda.is_available() else "cpu"; print("device", dev, "texts", texts, "conf", a.conf, flush=True)
m = SAM3SemanticPredictor(overrides=dict(model=a.weights, conf=a.conf, imgsz=a.imgsz, device=dev, task="segment", mode="predict", retina_masks=True, verbose=False, save=False))
files = sorted(glob.glob(os.path.join(a.frames, "*.jpg")) + glob.glob(os.path.join(a.frames, "*.png")))[::a.stride]
for k, f in enumerate(files):
    stem = os.path.splitext(os.path.basename(f))[0]; op = os.path.join(a.out, stem + ".png")
    if os.path.exists(op): continue
    t0 = time.time(); im = cv2.imread(f); H, W = im.shape[:2]; union = np.zeros((H, W), np.uint8); scores = []
    r = m(source=f, text=texts)[0]
    if r.masks is not None:
        md = r.masks.data.cpu().numpy(); cls = r.boxes.cls.tolist(); sc = r.boxes.conf.tolist()
        for mk, c, s in zip(md, cls, sc):
            mk = cv2.resize(mk.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) if mk.shape != (H, W) else mk.astype(np.uint8)
            union |= mk; scores.append({"text": texts[int(c)] if int(c) < len(texts) else int(c), "score": round(float(s), 4), "area": int(mk.sum())})
    n, lab, st, _ = cv2.connectedComponentsWithStats(union, 8); out = np.zeros((H, W), np.uint16); j = 0
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= a.min_area: j += 1; out[lab == i] = j
    cv2.imwrite(op, out); json.dump({"frame": stem, "texts": texts, "conf": a.conf, "imgsz": a.imgsz, "masks": scores, "islands": j, "seconds": round(time.time() - t0, 2)}, open(os.path.join(a.out, stem + ".json"), "w"))
    print(f"{k+1}/{len(files)} {stem} masks {len(scores)} islands {j} {time.time()-t0:.1f}s", flush=True)
print("DONE", len(files), flush=True)
