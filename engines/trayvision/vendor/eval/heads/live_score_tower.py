r"""live_score_tower.py — OUR branches on the live-session snapshot frames (1080p raw PNGs from Alex's app): SAM 3 label map (conf 0.3) ->
biggest island (area-capped) -> crop (decomposer recipe) -> sr_v1 regression count, ch_v1 class count, B12 decomposer count (box-NMS 0.95
+ mask-IoU 0.5, score>=0.25). One CSV row per frame.  python live_score_tower.py <frames> <sam3_png_dir> <out.csv>"""
import argparse, glob, os, csv, cv2, numpy as np, torch, torch.nn as nn, torchvision
from ultralytics import YOLO
ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("png"); ap.add_argument("out")
ap.add_argument("--reg", default=r"C:\HoloScan_work\runs\sr_v1\best.pt"); ap.add_argument("--cls", default=r"C:\HoloScan_work\runs\ch_v1\weights\best.pt"); ap.add_argument("--b12", default=r"C:\HoloScan_work\B12_best.pt"); a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); reg = torchvision.models.resnet50(); reg.fc = nn.Linear(2048, 1); reg.load_state_dict(torch.load(a.reg, map_location="cpu")); reg = reg.to(dev).eval()
cls = YOLO(a.cls); names = cls.names; dec = YOLO(a.b12)
def prep(crop):
    h, w = crop.shape[:2]; s = min(1.0, 512 / max(h, w)); im = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s)))); c = np.zeros((512, 512, 3), np.uint8); oy, ox = (512 - im.shape[0]) // 2, (512 - im.shape[1]) // 2; c[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
    x = torch.from_numpy(c[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0; return ((x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]).unsqueeze(0)
def mask_nms(masks, scores, thr):
    order = np.argsort(-np.asarray(scores)); keep = []
    for i in order:
        if all((np.logical_and(masks[i], masks[j]).sum() / max(1, np.logical_or(masks[i], masks[j]).sum())) <= thr for j in keep): keep.append(i)
    return keep
rows = []
for f in sorted(glob.glob(os.path.join(a.frames, "*.png")) + glob.glob(os.path.join(a.frames, "*.jpg"))):
    stem = os.path.splitext(os.path.basename(f))[0]; lp = os.path.join(a.png, stem + ".png")
    if not os.path.exists(lp): continue
    lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED); H, W = lab.shape; isl = [(int((lab == k).sum()), k) for k in range(1, int(lab.max()) + 1)]; isl = [(ar, k) for ar, k in isl if 1500 <= ar <= 0.2 * H * W]
    row = dict(frame=stem, islands=len(isl), reg=None, cls=None, dec=None, big_area=0)
    if isl:
        im = cv2.imread(f); ar, k = max(isl); mk = (lab == k).astype(np.uint8); ys, xs = np.nonzero(mk); x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        md = cv2.dilate(mk, np.ones((25, 25), np.uint8)); x0, y0, x1, y1 = max(0, x - 60), max(0, y - 60), min(W, x + w + 60), min(H, y + h + 60); crop = im[y0:y1, x0:x1].copy(); crop[~(md[y0:y1, x0:x1] > 0)] = 0
        s = min(1.0, 1024 / max(crop.shape[:2])); crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
        with torch.no_grad(): row["reg"] = round(float(reg(prep(crop).to(dev)).item()), 2)
        r = cls.predict(crop, imgsz=512, device=0 if dev.type == "cuda" else "cpu", verbose=False, half=False)[0]; row["cls"] = int(names[int(r.probs.top1)])
        r = dec.predict(crop, imgsz=1024, conf=0.05, iou=0.95, device=0 if dev.type == "cuda" else "cpu", verbose=False, max_det=100, retina_masks=True, half=False)[0]; n = 0
        if r.masks is not None and len(r.masks):
            m = r.masks.data.cpu().numpy() > 0.5; sc = r.boxes.conf.tolist(); keep = mask_nms(list(m), sc, 0.5); n = sum(1 for i in keep if sc[i] >= 0.25)
        row["dec"] = n; row["big_area"] = ar
    rows.append(row); print(row, flush=True)
with open(a.out, "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("DONE", len(rows), flush=True)
