"""sam3_instance_count.py — Sean (2026-10-28): "what happens if we literally prompt 'forcep'?" SAM 3 text prompts for the WHOLE TOOL inside each kept
island (crop with margin, black outside); the number of instance masks per island is the count. Scored per frame vs truth next to the pool and
the readout rule; conf sweep; several phrasings. No training.
usage: python3 sam3_instance_count.py --frames DIR --labelmaps DIR --qq-json DIR --truth CSV --out DIR [--work-width 1920] [--max-frames N]"""
import argparse, csv, glob, json, os, re, sys, time, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orientation_equations import kept_islands
PHRASES = ["forcep", "forceps", "hemostat", "surgical clamp", "surgical scissors", "needle holder", "metal surgical instrument"]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frames", required=True); ap.add_argument("--labelmaps", required=True); ap.add_argument("--qq-json", required=True); ap.add_argument("--truth", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default="weights/sam3.pt"); ap.add_argument("--work-width", type=int, default=1920); ap.add_argument("--max-frames", type=int, default=0); ap.add_argument("--pad", type=int, default=32); ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08); ap.add_argument("--device", default="mps")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from ultralytics.models.sam.predict import SAM3SemanticPredictor
    model = SAM3SemanticPredictor(overrides=dict(model=a.weights, conf=0.05, imgsz=1008, device=a.device, task="segment", mode="predict", retina_masks=True, verbose=False))
    truth = {r["snapshot"]: float(r["truth_total"]) for r in csv.DictReader(open(a.truth))}
    for cp in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.truth)), "truth_corrections_*.csv"))):
        for r in csv.DictReader(open(cp)):
            if r["snapshot"] in truth: truth[r["snapshot"]] = float(r["truth_total"])
    frames = sorted(glob.glob(os.path.join(a.frames, "*.png")) + glob.glob(os.path.join(a.frames, "*.jpg")))
    if a.max_frames: frames = frames[:a.max_frames]
    rows = []; t0 = time.time(); THR = (0.1, 0.2, 0.3, 0.5)
    for f in frames:
        stem = os.path.splitext(os.path.basename(f))[0]; snap = re.match(r"(?:live_)?(\d+_\d+)", stem); key = stem if stem in truth else (snap.group(1) if snap and snap.group(1) in truth else None)
        if key is None: continue
        lm = os.path.join(a.labelmaps, stem + ".png")
        if not os.path.exists(lm) and snap: lm = os.path.join(a.labelmaps, snap.group(1) + "_cam102_raw.png")
        qj = os.path.join(a.qq_json, stem + "_count.json")
        if not os.path.exists(qj) and snap: qj = os.path.join(a.qq_json, snap.group(1) + "_cam102_raw_count.json")
        if not (os.path.isfile(lm) and os.path.isfile(qj)): continue
        img = cv2.imread(f); lab = cv2.imread(lm, cv2.IMREAD_UNCHANGED); H, W = img.shape[:2]
        if a.work_width and W > a.work_width:
            sc = a.work_width / W; img = cv2.resize(img, (a.work_width, int(round(H * sc))), interpolation=cv2.INTER_AREA); lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST); H, W = img.shape[:2]
        stacks = json.load(open(qj))["stacks"]; masks = [(int(v), lab == v) for v in np.unique(lab) if v != 0]
        tot = {(p, t): 0 for p in PHRASES for t in THR}; pool = 0; readout = 0; nisl = 0
        for x, mk in kept_islands([m for _, m in masks], stacks, W, H, a.min_area, a.edge):
            nisl += 1; rings = int(x.get("rings") or 0); heads = x.get("count"); pool += heads or 0; readout += heads if (heads is not None and rings <= 3) else (rings if rings > 0 else 1)
            ys, xs = np.where(mk); x0, y0, x1, y1 = max(0, xs.min() - a.pad), max(0, ys.min() - a.pad), min(W, xs.max() + a.pad), min(H, ys.max() + a.pad)
            crop = img[y0:y1, x0:x1].copy(); crop[~mk[y0:y1, x0:x1]] = 0; cm = mk[y0:y1, x0:x1]
            res = model(crop, text=PHRASES)
            for r in res:
                if r.boxes is None: continue
                cls = r.boxes.cls.cpu().numpy().astype(int); cf = r.boxes.conf.cpu().numpy(); xyxy = r.boxes.xyxy.cpu().numpy()
                for c, s, b in zip(cls, cf, xyxy):
                    cx, cy = int((b[0] + b[2]) / 2), int((b[1] + b[3]) / 2)
                    if not (0 <= cx < cm.shape[1] and 0 <= cy < cm.shape[0]) or not cm[cy, cx]: continue
                    for t in THR:
                        if s >= t: tot[(PHRASES[c], t)] += 1
        row = dict(frame=stem, truth=truth[key], islands=nisl, pool=pool, readout=readout); row.update({f"{p}@{t}": n for (p, t), n in tot.items()}); rows.append(row)
        print(f"{stem} truth {truth[key]:.0f} pool {pool} readout {readout} | " + " ".join(f"{p}@0.3={tot[(p, 0.3)]}" for p in PHRASES[:4]) + f"  ({time.time() - t0:.0f}s)", flush=True)
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def score(name, key):
        e = np.array([r[key] - r["truth"] for r in rows]); return f"{name:<34} n={len(rows):>3} exact {np.mean(e == 0):>4.0%} ±1 {np.mean(abs(e) <= 1):>4.0%} ±2 {np.mean(abs(e) <= 2):>4.0%} MAE {abs(e).mean():.2f} bias {e.mean():+.2f}"
    lines = [score("pool alone", "pool"), score("readout rule", "readout")] + [score(f"SAM3 '{p}' @{t}", f"{p}@{t}") for p in PHRASES for t in THR]
    print("\n".join(lines)); open(os.path.join(a.out, "scores.txt"), "w").write("\n".join(lines) + "\n")
if __name__ == "__main__": main()
