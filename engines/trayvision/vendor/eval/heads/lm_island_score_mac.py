"""lm_island_score_mac.py — scale-matched landmark gate: run the lm detector on SAM 3 ISLAND crops (not full frames).
usage: python3 lm_island_score_mac.py --weights best.pt --frames <dir of jpg> --islands <dir of <frame>.png uint16 label maps> --out <dir>
Island map: 0 = background, k = island k (fx_cascade / sam3_stage1 c03 output). Islands over --max-frac of the frame are skipped
(drape swallow, same rule as the cascade). Crop = island bbox + pad, context kept (no black-out), detector at imgsz 1024.
Truth per frame from the filename (fx11_01_cam102_0001 -> 11; fx clips are one stack, so frame total == island sum).
Outputs per_island.csv, per_frame.csv, summary.txt, sheet.jpg (island crops with boxes)."""
import argparse, csv, glob, os, re, math
import numpy as np, cv2
from ultralytics import YOLO

CLASSES = ["ring_metal", "ring_hole", "shank_flat", "shank_profile", "boxlock", "tip"]
COL = {0: (0, 200, 255), 1: (0, 120, 255), 2: (200, 200, 0), 3: (0, 220, 0), 4: (255, 0, 200), 5: (0, 0, 255)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True); ap.add_argument("--frames", required=True)
    ap.add_argument("--islands", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--pad", type=int, default=48); ap.add_argument("--max-frac", type=float, default=0.2)
    ap.add_argument("--min-area", type=int, default=1500); ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024); ap.add_argument("--device", default="mps")
    ap.add_argument("--blackout", type=int, default=-1, help="rim px: black outside the island mask dilated by this (synth crops are black outside); -1 keeps context")
    ap.add_argument("--truth-csv", default="", help="snapshots_graded.csv: truth_total by snapshot id (for the live frames, whose names carry no count)")
    a = ap.parse_args()
    truth_by_snap = {r["snapshot"]: float(r["truth_total"]) for r in csv.DictReader(open(a.truth_csv))} if a.truth_csv else {}
    os.makedirs(a.out, exist_ok=True)
    model = YOLO(a.weights)
    isl_rows, fr_rows, tiles = [], [], []
    for f in sorted(glob.glob(os.path.join(a.frames, "*.jpg")) + glob.glob(os.path.join(a.frames, "*.png"))):
        stem = os.path.splitext(os.path.basename(f))[0]
        lp = os.path.join(a.islands, stem + ".png")
        if not os.path.exists(lp):
            continue
        img = cv2.imread(f); lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED)
        H, W = lab.shape[:2]
        m = re.match(r"fx(\d+)_", stem); ms = re.match(r"(\d{8}_\d{6})", stem)
        truth = float(m.group(1)) if m else (truth_by_snap.get(ms.group(1), float("nan")) if ms else float("nan"))
        tot = {c: 0 for c in CLASSES}; n_isl = 0
        for k in [int(v) for v in np.unique(lab) if v != 0]:
            mk = lab == k; area = int(mk.sum())
            if area < a.min_area or area > a.max_frac * H * W:
                continue
            ys, xs = np.where(mk)
            x0, x1 = max(0, xs.min() - a.pad), min(W, xs.max() + a.pad + 1)
            y0, y1 = max(0, ys.min() - a.pad), min(H, ys.max() + a.pad + 1)
            crop = img[y0:y1, x0:x1].copy()
            if a.blackout >= 0:
                halo = cv2.dilate(mk[y0:y1, x0:x1].astype(np.uint8), np.ones((2 * a.blackout + 1, 2 * a.blackout + 1), np.uint8))
                crop[halo == 0] = 0
            res = model.predict(crop, imgsz=a.imgsz, conf=a.conf, device=a.device, verbose=False, max_det=300)[0]
            # map the MODEL's class ids to the 6 report columns by NAME: a tips-only model emits id 0 = "tip", not ring_metal
            # (bug found by the 3D chat 2026-10-26: all detections landed in ring_metal and every class showed MAE == mean truth)
            idx2c = {i: (CLASSES.index(nm) if nm in CLASSES else -1) for i, nm in model.names.items()}
            raw = res.boxes.cls.cpu().numpy().astype(int) if res.boxes is not None else np.zeros(0, int)
            cls = np.array([idx2c.get(int(x), -1) for x in raw], int)
            n = {c: int((cls == i).sum()) for i, c in enumerate(CLASSES)}
            for c in CLASSES: tot[c] += n[c]
            n_isl += 1
            isl_rows.append({"frame": stem, "island": k, "area": area, "w": x1 - x0, "h": y1 - y0, "truth_frame": truth, **{"n_" + c: n[c] for c in CLASSES}})
            if len(tiles) < 24 and (k == 1 or n_isl == 1):
                ov = crop.copy()
                for b, ci in zip(res.boxes.xyxy.cpu().numpy(), cls):
                    if ci < 0: continue
                    bx0, by0, bx1, by1 = b.astype(int); cv2.rectangle(ov, (bx0, by0), (bx1, by1), COL[int(ci)], 2)
                s = 600.0 / max(ov.shape[:2]); ov = cv2.resize(ov, None, fx=s, fy=s)
                tile = np.zeros((640, 600, 3), np.uint8); tile[40:40 + ov.shape[0], :ov.shape[1]] = ov
                cv2.putText(tile, f"{stem} t={truth:g} tip {n['tip']} bl {n['boxlock']} rm {n['ring_metal']} rh {n['ring_hole']}", (4, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                tiles.append(tile)
        fr_rows.append({"frame": stem, "truth": truth, "islands": n_isl, **{"n_" + c: tot[c] for c in CLASSES}})
        print(f"{stem} truth={truth:g} islands={n_isl} tip={tot['tip']} boxlock={tot['boxlock']} rm={tot['ring_metal']} rh={tot['ring_hole']} sp={tot['shank_profile']}", flush=True)
    for name, rows in [("per_island.csv", isl_rows), ("per_frame.csv", fr_rows)]:
        with open(os.path.join(a.out, name), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    t = np.array([r["truth"] for r in fr_rows], float); lines = [f"frames {len(fr_rows)} imgsz {a.imgsz} conf {a.conf} pad {a.pad} blackout {a.blackout}"]
    for name, est in [("tip", lambda r: r["n_tip"]), ("boxlock", lambda r: r["n_boxlock"]), ("ring_metal/2", lambda r: r["n_ring_metal"] / 2.0),
                      ("ring_hole/2", lambda r: r["n_ring_hole"] / 2.0), ("shank_profile", lambda r: r["n_shank_profile"])]:
        e = np.array([est(r) for r in fr_rows], float); d = np.round(e) - t
        sp = np.corrcoef(np.argsort(np.argsort(e)), np.argsort(np.argsort(t)))[0, 1]
        lines.append(f"{name:14s} exact {np.mean(d == 0):.0%}  +-1 {np.mean(np.abs(d) <= 1):.0%}  +-2 {np.mean(np.abs(d) <= 2):.0%}  MAE {np.mean(np.abs(d)):.2f}  bias {np.mean(d):+.2f}  spearman {sp:+.2f}")
    open(os.path.join(a.out, "summary.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
    if tiles:
        cols = 4; rws = math.ceil(len(tiles) / cols); sheet = np.zeros((rws * 640, cols * 600, 3), np.uint8)
        for j, tl in enumerate(tiles):
            r, c = divmod(j, cols); sheet[r * 640:(r + 1) * 640, c * 600:(c + 1) * 600] = tl
        cv2.imwrite(os.path.join(a.out, "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])

if __name__ == "__main__":
    main()
