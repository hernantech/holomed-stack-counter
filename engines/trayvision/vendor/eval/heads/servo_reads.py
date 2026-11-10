"""servo_reads.py — feature reads on one stack for the H50 zoom proof (2026-10-30). Same heads and crop path as live_loop:
lm_v4c landmarks (conf 0.25) and the CoLSR hinge head (thr 0.23 and 0.40) on the canonical island crop (landmark_median.canonical_crop).
The island mask is built from colour distance to the local drape (LAB), inside a given bbox, closed and kept as the largest blob.
reads(frame, bbox_norm, tag, out_dir) -> dict(counts, px_per_hinge, crop path, drawn path)."""
import os, sys, cv2, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from landmark_median import canonical_crop, load_model, HingeHead
NAMES = {0: "ring_metal", 1: "ring_hole", 2: "shank_gap", 3: "shank", 4: "boxlock", 5: "tip", 6: "hinge"}
COL = {0: (0, 200, 255), 1: (255, 160, 0), 3: (180, 180, 180), 4: (255, 0, 255), 5: (0, 255, 0), 6: (0, 80, 255)}
_M = {}

def stack_mask(frame, b, pad=0.04, thr=22, union=False):
    H, W = frame.shape[:2]
    x0, y0 = max(0, int((b["x"] - pad) * W)), max(0, int((b["y"] - pad) * H)); x1, y1 = min(W, int((b["x"] + b["w"] + pad) * W)), min(H, int((b["y"] + b["h"] + pad) * H))
    roi = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2LAB).astype(np.float32)
    k = max(4, int(0.03 * min(roi.shape[:2])))
    border = np.concatenate([roi[:k].reshape(-1, 3), roi[-k:].reshape(-1, 3), roi[:, :k].reshape(-1, 3), roi[:, -k:].reshape(-1, 3)])
    ref = np.median(border, 0); d = np.sqrt(((roi - ref) ** 2).sum(-1))
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV); drape = (hsv[:, :, 0] >= 60) & (hsv[:, :, 0] <= 130) & (hsv[:, :, 1] > 20)
    m = ((d > thr) & ~drape).astype(np.uint8) * 255; s = max(3, int(0.006 * W))   # drape-hued pixels (towel, roll, their shadows) are never metal
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((s, s), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((3 * s, 2 * s), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    full = np.zeros((H, W), np.uint8)
    if n > 1:
        bx0, bx1 = int(b["x"] * W) - x0, int((b["x"] + b["w"]) * W) - x0          # largest blob whose centroid lies inside the unpadded bbox
        cand = [i for i in range(1, n) if bx0 <= st[i, 0] + st[i, 2] / 2 <= bx1] or list(range(1, n))
        if union: full[y0:y1, x0:x1] = np.isin(lab, [k for k in cand if st[k, 4] > 0.002 * lab.size]).astype(np.uint8) * 255
        else:
            i = max(cand, key=lambda k: st[k, 4]); full[y0:y1, x0:x1] = (lab == i).astype(np.uint8) * 255
    return full

def models(delta):
    if "yolo" not in _M: _M["yolo"] = load_model()
    if "hinge" not in _M: _M["hinge"] = HingeHead(delta, thr=0.23)
    return _M["yolo"], _M["hinge"]

def reads(frame, bbox, tag, out_dir, delta, mask=None, union=False):
    os.makedirs(out_dir, exist_ok=True); yolo, hinge = models(delta)
    mk = stack_mask(frame, bbox, union=union) if mask is None else mask
    cc = canonical_crop(frame, mk)
    if cc is None: return dict(tag=tag, error="empty mask")
    cp = os.path.join(out_dir, f"{tag}_crop.jpg"); cv2.imwrite(cp, cc, [cv2.IMWRITE_JPEG_QUALITY, 95])
    r = yolo.predict(cc, imgsz=1024, conf=0.25, device="cpu", verbose=False)[0]
    boxes = [(int(c), [float(v) for v in b]) for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy())]
    counts = {NAMES[c]: sum(1 for k, _ in boxes if k == c) for c in (0, 1, 3, 4, 5, 6)}
    h = hinge.count(cc); hb = [b for b in h.get("boxes", [])]
    counts["colsr_hinge_023"] = sum(1 for b in hb if b[4] >= 0.23); counts["colsr_hinge_040"] = sum(1 for b in hb if b[4] >= 0.40)
    sides = sorted([min(b[2] - b[0], b[3] - b[1]) for b in hb if b[4] >= 0.40]); px_hinge = round(float(np.median(sides)), 1) if sides else None
    vis = cc.copy()
    for c, b in boxes:
        if c in COL: cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), COL[c], 2)
    for b in hb:
        col = (0, 0, 255) if b[4] >= 0.40 else (0, 140, 255); cv2.rectangle(vis, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), col, 3)
    lab = f"{tag}: crop {cc.shape[1]}x{cc.shape[0]} | hinge(0.40) {counts['colsr_hinge_040']} (0.23) {counts['colsr_hinge_023']} | YOLO tip {counts['tip']} hinge {counts['hinge']} ring {counts['ring_metal']} boxlock {counts['boxlock']}"
    cv2.rectangle(vis, (0, 0), (vis.shape[1], 34), (20, 20, 20), -1); cv2.putText(vis, lab, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    dp = os.path.join(out_dir, f"{tag}_drawn.jpg"); cv2.imwrite(dp, vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
    mp = os.path.join(out_dir, f"{tag}_mask.png"); cv2.imwrite(mp, mk)
    return dict(tag=tag, crop=cp, drawn=dp, mask=mp, crop_wh=[int(cc.shape[1]), int(cc.shape[0])], counts=counts, px_per_hinge_box=px_hinge,
                hinge_secs=h.get("secs"), mask_frac=round(float((mk > 0).mean()), 4))
