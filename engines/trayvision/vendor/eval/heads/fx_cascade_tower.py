r"""fx_cascade_tower.py — OUR cascade on the 2026-10-14 two-camera forceps-stack clips (tower, ROCm venv).
Per keyframe: SAM 3 stage-1 label PNG (from sam3_stage1_tower.py) -> islands (rim 12 dilated halo, pad 48, black outside, max side 1024,
min area scaled) -> B12 decomposer (box-NMS 0.95, then greedy MASK-IoU NMS 0.5 per island, count = dets with score >= 0.25)
-> count head (YOLO11m-cls @512) on the same crop. Writes per-frame JSON, overlays (verify by result), and a per-clip summary CSV:
median-over-frames of the biggest island's decomposer count / head count vs the STAGED count from manifest.json.
  python fx_cascade_tower.py <frames_dir> <sam3_png_dir> <manifest.json> <out_dir> --b12 <best.pt> --head <best.pt>
Caveats baked in: counts are as staged (not pixel-verified); fx3_01 is not a settled 3 (count builds 1->4) and is reported but flagged;
every take has hands/restaging, so we report the MEDIAN over frames and the per-frame series, no hand gate yet."""
import argparse, csv, glob, json, os, re, statistics, time
import cv2, numpy as np, torch
from ultralytics import YOLO

ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("png"); ap.add_argument("manifest"); ap.add_argument("out")
ap.add_argument("--b12", required=True); ap.add_argument("--head", required=True); ap.add_argument("--rim", type=int, default=12); ap.add_argument("--pad", type=int, default=48)
ap.add_argument("--max-side", type=int, default=1024); ap.add_argument("--min-area", type=int, default=1500); ap.add_argument("--conf", type=float, default=0.25)
ap.add_argument("--mask-iou", type=float, default=0.5); ap.add_argument("--max-frac", type=float, default=0.2, help="skip stage-1 islands larger than this fraction of the frame (the drape false positive at SAM 3 conf 0.1)"); ap.add_argument("--overlay-every", type=int, default=8); a = ap.parse_args()
os.makedirs(os.path.join(a.out, "frames"), exist_ok=True); os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
dev = 0 if torch.cuda.is_available() else "cpu"; dec = YOLO(a.b12); head = YOLO(a.head); names = head.names
man = json.load(open(a.manifest)); staged = {c["file"].replace(".mkv", ""): c for c in man["clips"]}

def mask_nms(masks, scores, thr):
    """greedy NMS on mask IoU (half res), highest score first; returns kept indices"""
    order = np.argsort(-np.asarray(scores)); keep = []
    small = [cv2.resize(m.astype(np.uint8), (m.shape[1] // 2, m.shape[0] // 2), interpolation=cv2.INTER_NEAREST) > 0 for m in masks]
    for i in order:
        ok = True
        for j in keep:
            inter = np.logical_and(small[i], small[j]).sum(); union = np.logical_or(small[i], small[j]).sum()
            if union and inter / union > thr: ok = False; break
        if ok: keep.append(i)
    return keep

files = sorted(glob.glob(os.path.join(a.frames, "*.jpg"))); rows = []
for k, f in enumerate(files):
    stem = os.path.splitext(os.path.basename(f))[0]; op = os.path.join(a.out, "frames", stem + ".json")
    if os.path.exists(op): rows.append(json.load(open(op))); continue
    lp = os.path.join(a.png, stem + ".png")
    if not os.path.exists(lp): continue
    t0 = time.time(); im = cv2.imread(f); H, W = im.shape[:2]; lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED); islands = []; ov = im.copy() if k % a.overlay_every == 0 else None
    for kk in range(1, int(lab.max()) + 1):
        isl = (lab == kk).astype(np.uint8); area = int(isl.sum())
        if area < a.min_area or area > a.max_frac * H * W: continue
        ys, xs = np.nonzero(isl); x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
        isl = cv2.dilate(isl, np.ones((2 * a.rim + 1, 2 * a.rim + 1), np.uint8))
        x0, y0 = max(0, x - a.rim - a.pad), max(0, y - a.rim - a.pad); x1, y1 = min(W, x + w + a.rim + a.pad), min(H, y + h + a.rim + a.pad)
        crop = im[y0:y1, x0:x1].copy(); crop[~(isl[y0:y1, x0:x1] > 0)] = 0; ch, cw = crop.shape[:2]
        s = min(1.0, a.max_side / max(ch, cw)); cin = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else crop
        r = dec.predict(cin, imgsz=1024, conf=0.05, iou=0.95, device=dev, verbose=False, max_det=100, retina_masks=True, half=False)[0]
        n_dec = 0; fams = []
        if r.masks is not None and len(r.masks):
            md = r.masks.data.cpu().numpy() > 0.5; sc = r.boxes.conf.tolist(); cl = r.boxes.cls.tolist()
            keep = mask_nms(list(md), sc, a.mask_iou); kept = [(sc[i], int(cl[i])) for i in keep if sc[i] >= a.conf]; n_dec = len(kept); fams = [c for _, c in kept]
        rh = head.predict(cin, imgsz=512, device=dev, verbose=False, half=False)[0]; p = rh.probs.data.tolist(); top = int(np.argmax(p)); n_head = int(names[top]); conf_head = float(p[top])
        islands.append({"island": kk, "area": area, "bbox": [int(x0), int(y0), int(x1), int(y1)], "dec": n_dec, "dec_fams": fams, "head": n_head, "head_conf": round(conf_head, 3)})
        if ov is not None:
            col = (0, 255, 0) if n_dec == n_head else (0, 200, 255); cv2.rectangle(ov, (x0, y0), (x1, y1), col, 3)
            cv2.putText(ov, f"dec {n_dec} head {n_head} ({conf_head:.2f})", (x0, max(30, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.0, col, 3)
    big = max(islands, key=lambda i: i["area"]) if islands else None
    row = {"frame": stem, "clip": re.sub(r"_\d{4}$", "", stem), "islands": islands, "big_dec": big["dec"] if big else 0, "big_head": big["head"] if big else 0,
           "big_head_conf": big["head_conf"] if big else 0, "sum_dec": sum(i["dec"] for i in islands), "sum_head": sum(i["head"] for i in islands), "seconds": round(time.time() - t0, 2)}
    json.dump(row, open(op, "w")); rows.append(row)
    if ov is not None:
        cv2.putText(ov, f"{stem}  staged {staged.get(row['clip'], {}).get('count', '?')}  big-island dec {row['big_dec']} / head {row['big_head']}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 4)
        cv2.imwrite(os.path.join(a.out, "overlays", stem + ".jpg"), cv2.resize(ov, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"{k + 1}/{len(files)} {stem} islands {len(islands)} big dec {row['big_dec']} head {row['big_head']} {time.time() - t0:.1f}s", flush=True)

# per-clip summary
by = {}
for r in rows: by.setdefault(r["clip"], []).append(r)
with open(os.path.join(a.out, "summary.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["clip", "take", "cam", "staged", "frames", "dec_median", "head_median", "dec_exact_frames_%", "head_exact_frames_%", "agree_frames_%", "agree_and_exact_%", "note"])
    for clip, rs in sorted(by.items()):
        c = staged.get(clip, {}); st = c.get("count"); d = [r["big_dec"] for r in rs]; h = [r["big_head"] for r in rs]; n = len(rs)
        dm = statistics.median(d) if d else 0; hm = statistics.median(h) if h else 0
        de = 100 * sum(1 for v in d if v == st) / n; he = 100 * sum(1 for v in h if v == st) / n; ag = 100 * sum(1 for x, y in zip(d, h) if x == y) / n; ae = 100 * sum(1 for x, y in zip(d, h) if x == y == st) / n
        note = "fx3_01 is NOT a settled 3 (count builds 1->4 during the clip)" if clip.startswith("fx3_01") else ""
        w.writerow([clip, c.get("take"), c.get("camera_ip", "").split(".")[-1], st, n, dm, hm, f"{de:.0f}", f"{he:.0f}", f"{ag:.0f}", f"{ae:.0f}", note])
        print(f"{clip:<22} staged {st:>3}  dec med {dm:>5}  head med {hm:>5}  dec-exact {de:3.0f}%  head-exact {he:3.0f}%  agree {ag:3.0f}%  agree&exact {ae:3.0f}%  {note}", flush=True)
print("DONE", len(rows), flush=True)
