r"""lm_eval_tower.py — the landmark gate: does a detector trained on synth v2 find tips / rings / boxlocks on REAL frames?
usage: python lm_eval_tower.py --weights best.pt --out <dir> --truth lm_truth.csv --frames <dir> [--frames <dir> ...] [--imgsz 3840] [--conf 0.25]
Truth: csv frame,truth_total (basename match); fx clip frames fall back to the count in their name (fx11_01_cam102_0001.jpg -> 11).
Full-frame inference at native 4K (imgsz 3840) so a tool on the wide cam is about the size of a synth crop tool (imgsz 1024 training);
no SAM 3 islands in this gate on purpose -- it measures detection, not the cascade.
Outputs: per_frame.csv (counts per class + truth), summary.txt (tip / boxlock / ring_metal-pair counts vs truth: exact, +-1, MAE,
Spearman), overlays/<frame>.jpg for up to 24 frames (every class its own colour), sheet.jpg contact sheet.
Verify by result: per_frame.csv rows == frames scored; summary numbers are the gate."""
import argparse, csv, glob, os, re, math
import numpy as np, cv2
from ultralytics import YOLO

CLASSES = ["ring_metal", "ring_hole", "shank_flat", "shank_profile", "boxlock", "tip"]
COL = {0: (0, 200, 255), 1: (0, 120, 255), 2: (200, 200, 0), 3: (0, 220, 0), 4: (255, 0, 200), 5: (0, 0, 255)}

def spearman(a, b):
    if len(a) < 3: return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--truth", default=""); ap.add_argument("--frames", action="append", required=True)
    ap.add_argument("--imgsz", type=int, default=3840); ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--overlays", type=int, default=24); ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "overlays"), exist_ok=True)
    truth = {}
    if a.truth and os.path.exists(a.truth):
        for r in csv.DictReader(open(a.truth)):
            truth[r["frame"]] = float(r["truth_total"])
    frames = []
    for d in a.frames:
        frames += sorted(glob.glob(os.path.join(d, "*.png")) + glob.glob(os.path.join(d, "*.jpg")))
    frames = frames[::a.stride]
    print(f"[lm_eval] {len(frames)} frames, truth rows {len(truth)}", flush=True)
    model = YOLO(a.weights)
    rows, keep_ov = [], max(1, len(frames) // max(1, a.overlays))
    for i, f in enumerate(frames):
        base = os.path.basename(f)
        t = truth.get(base)
        if t is None:
            m = re.match(r"fx(\d+)_", base)
            t = float(m.group(1)) if m else float("nan")
        res = model.predict(f, imgsz=a.imgsz, conf=a.conf, device=0, verbose=False, max_det=600)[0]
        cls = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.zeros(0, int)
        n = {c: int((cls == k).sum()) for k, c in enumerate(CLASSES)}
        rows.append({"frame": base, "truth_total": t, **{"n_" + c: n[c] for c in CLASSES}})
        if i % keep_ov == 0:
            img = cv2.imread(f)
            for b, k, s in zip(res.boxes.xyxy.cpu().numpy(), cls, res.boxes.conf.cpu().numpy()):
                x0, y0, x1, y1 = b.astype(int)
                cv2.rectangle(img, (x0, y0), (x1, y1), COL[int(k)], 3)
            txt = f"truth {t:g}  tip {n['tip']}  boxlock {n['boxlock']}  ring_metal {n['ring_metal']}  ring_hole {n['ring_hole']}"
            cv2.putText(img, txt, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (255, 255, 255), 6)
            cv2.putText(img, txt, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 0, 0), 2)
            cv2.imwrite(os.path.join(a.out, "overlays", os.path.splitext(base)[0] + ".jpg"), cv2.resize(img, None, fx=0.5, fy=0.5), [cv2.IMWRITE_JPEG_QUALITY, 85])
        if i % 20 == 0:
            print(f"  {i}/{len(frames)} {base} truth={t} tip={n['tip']} boxlock={n['boxlock']} rm={n['ring_metal']}", flush=True)
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    lines = [f"frames {len(rows)}  weights {a.weights}  imgsz {a.imgsz} conf {a.conf}"]
    have = [r for r in rows if not (isinstance(r["truth_total"], float) and math.isnan(r["truth_total"]))]
    for name, est in [("tip", lambda r: r["n_tip"]), ("boxlock", lambda r: r["n_boxlock"]),
                      ("ring_metal/2", lambda r: r["n_ring_metal"] / 2.0), ("max(tip,boxlock)", lambda r: max(r["n_tip"], r["n_boxlock"]))]:
        e = np.array([est(r) for r in have], float); t = np.array([r["truth_total"] for r in have], float)
        if not len(t): continue
        d = np.round(e) - t
        lines.append(f"{name:18s} exact {np.mean(d == 0):.1%}  +-1 {np.mean(np.abs(d) <= 1):.1%}  +-2 {np.mean(np.abs(d) <= 2):.1%}  "
                     f"MAE {np.mean(np.abs(d)):.2f}  bias {np.mean(d):+.2f}  spearman {spearman(e, t):.3f}  n={len(t)}")
        for lo, hi in [(1, 3), (4, 8), (9, 14), (15, 99)]:
            sel = (t >= lo) & (t <= hi)
            if sel.any():
                lines.append(f"    truth {lo:2d}-{hi:2d}: n={sel.sum():3d} exact {np.mean(d[sel] == 0):.0%} +-1 {np.mean(np.abs(d[sel]) <= 1):.0%} MAE {np.mean(np.abs(d[sel])):.2f} bias {np.mean(d[sel]):+.2f}")
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    ovs = sorted(glob.glob(os.path.join(a.out, "overlays", "*.jpg")))[:24]
    if ovs:
        tiles = [cv2.resize(cv2.imread(p), (960, 540)) for p in ovs]
        cols = 4; rws = math.ceil(len(tiles) / cols)
        sheet = np.zeros((rws * 540, cols * 960, 3), np.uint8)
        for j, tl in enumerate(tiles):
            r, c = divmod(j, cols); sheet[r * 540:(r + 1) * 540, c * 960:(c + 1) * 960] = tl
        cv2.imwrite(os.path.join(a.out, "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 80])
    print("DONE lm_eval", flush=True)

if __name__ == "__main__":
    main()
