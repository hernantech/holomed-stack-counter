"""sam3_parts_probe.py — H22 (Sean, 2026-10-28): prompt SAM 3 INSIDE island crops for PARTS with many phrasings, score each phrase against the
hand-drawn landmark boxes (centre-in-box recall / precision, conf 0.1 and 0.3), no training. Keeps only detections whose centre is on metal
(the crop is black outside the island). Reports the best 1-2 phrases per part and the per-island part count vs the hand box count.
usage: python3 sam3_parts_probe.py --crops <dir with images/ and labels/> --out <dir> [--weights weights/sam3.pt] [--max-crops N] [--only live]"""
import argparse, glob, os, sys, time, json, csv, cv2, numpy as np
CL = ["ring_metal", "ring_hole", "shank_gap", "shank_profile", "boxlock", "tip"]
PHRASES = {  # part -> phrasings (anatomical / plain shape / function)
    "ring_metal": ["ring handle", "finger ring", "finger loop", "circular scissor handle", "metal ring", "loop"],
    "ring_hole": ["finger hole", "hole", "opening in a ring"],
    "tip": ["forceps tip", "jaw tip", "pointed tip", "clamp jaws", "serrated jaws", "tip of a surgical instrument"],
    "boxlock": ["box lock", "hinge", "joint", "pivot", "screw", "hinge of scissors"],
    "shank_profile": ["shank", "shaft", "long thin metal rod", "handle"],
}
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--crops", required=True); ap.add_argument("--out", required=True); ap.add_argument("--weights", default="weights/sam3.pt")
    ap.add_argument("--max-crops", type=int, default=0); ap.add_argument("--only", default="live"); ap.add_argument("--imgsz", type=int, default=1008); ap.add_argument("--device", default="mps")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from ultralytics.models.sam.predict import SAM3SemanticPredictor
    model = SAM3SemanticPredictor(overrides=dict(model=a.weights, conf=0.05, imgsz=a.imgsz, device=a.device, task="segment", mode="predict", retina_masks=True, verbose=False))
    texts = [p for part in PHRASES for p in PHRASES[part]]; part_of = {p: part for part in PHRASES for p in PHRASES[part]}
    imgs = sorted(p for sp in ("train", "val") for p in glob.glob(os.path.join(a.crops, "images", sp, "*")) if os.path.basename(p).startswith(a.only))
    if a.max_crops: imgs = imgs[:a.max_crops]
    def gt_boxes(p):
        sp = "train" if "/train/" in p else "val"; st = os.path.splitext(os.path.basename(p))[0]; H, W = cv2.imread(p).shape[:2]; out = {c: [] for c in CL}
        for l in open(os.path.join(a.crops, "labels", sp, st + ".txt")):
            c, x, y, w, h = map(float, l.split()); out[CL[int(c)]].append([(x - w / 2) * W, (y - h / 2) * H, (x + w / 2) * W, (y + h / 2) * H])
        return out
    stats = {p: {t: dict(tp=0, fp=0, fn=0, pred=0) for t in (0.1, 0.3)} for p in texts}; per_crop = []; t0 = time.time(); dets_all = {}
    for i, p in enumerate(imgs):
        img = cv2.imread(p); H, W = img.shape[:2]; metal = img.sum(2) > 30; gt = gt_boxes(p); st = os.path.splitext(os.path.basename(p))[0]
        t1 = time.time(); res = model(img, text=texts); dt = time.time() - t1
        dets = []  # (phrase, conf, box)
        for r in res:
            if r.boxes is None: continue
            xyxy = r.boxes.xyxy.cpu().numpy(); cls = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy()
            for b, c, s in zip(xyxy, cls, cf):
                cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
                if not (0 <= cx < W and 0 <= cy < H) or not metal[cy, cx]: continue
                if 0 <= c < len(texts): dets.append((texts[c], float(s), [float(v) for v in b]))
        dets_all[st] = dets
        row = dict(crop=st)
        for ph in texts:
            part = part_of[ph]; G = gt[part]
            for thr in (0.1, 0.3):
                D = [b for q, s, b in dets if q == ph and s >= thr]; used = set(); tp = 0
                for g in G:
                    for j, b in enumerate(D):
                        if j in used: continue
                        if g[0] <= (b[0] + b[2]) / 2 <= g[2] and g[1] <= (b[1] + b[3]) / 2 <= g[3]: used.add(j); tp += 1; break
                S = stats[ph][thr]; S["tp"] += tp; S["fn"] += len(G) - tp; S["fp"] += len(D) - tp; S["pred"] += len(D)
                if thr == 0.3: row[f"{ph}|n"] = len(D); row[f"{part}|gt"] = len(G)
        per_crop.append(row); print(f"{i + 1}/{len(imgs)} {st} {dt:.1f}s dets {len(dets)}", flush=True)
    json.dump(dets_all, open(os.path.join(a.out, "dets.json"), "w"))
    lines = [f"crops {len(imgs)} | {len(texts)} phrases in one call | {(time.time() - t0) / max(1, len(imgs)):.1f} s per crop", f"{'part':14s} {'phrase':30s} {'thr':>4s} {'recall':>7s} {'prec':>6s} {'tp':>4s} {'fp':>4s} {'fn':>4s}"]
    best = {}
    for part in PHRASES:
        for ph in PHRASES[part]:
            for thr in (0.1, 0.3):
                S = stats[ph][thr]; R = S["tp"] / max(1, S["tp"] + S["fn"]); P = S["tp"] / max(1, S["tp"] + S["fp"]); lines.append(f"{part:14s} {ph:30s} {thr:4.1f} {R:7.2f} {P:6.2f} {S['tp']:4d} {S['fp']:4d} {S['fn']:4d}")
                f1 = 2 * P * R / max(1e-9, P + R)
                if f1 > best.get(part, (0, "", 0))[0]: best[part] = (f1, ph, thr)
    lines.append("\nBEST per part (F1 of centre-in-box): " + "; ".join(f"{k}: '{v[1]}' @{v[2]} F1 {v[0]:.2f}" for k, v in best.items()))
    print("\n".join(lines)); open(os.path.join(a.out, "scores.txt"), "w").write("\n".join(lines) + "\n")
    with open(os.path.join(a.out, "per_crop.csv"), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=sorted({k for r in per_crop for k in r}, key=lambda k: (k != "crop", k))); w.writeheader(); w.writerows(per_crop)
if __name__ == "__main__": main()
