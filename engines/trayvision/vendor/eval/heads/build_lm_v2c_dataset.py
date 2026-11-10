"""build_lm_v2c_dataset.py — same real labels as lm_v2a but the TRAINING UNIT IS THE ISLAND CROP, exactly what the gate scores:
per frame, the union of per-tool masks is split into touching groups (dilate 9 px → connected components); each group becomes one crop =
bbox + pad 48, black outside the group mask dilated by 12 px, labels (mask-derived tip / ring_metal / shank_profile / ring_hole) re-expressed
in crop coordinates and kept only if their centre lies inside the group. lm_v2a trained on FULL 4K frames resized to 1024 (tools ~¼ scale)
and was then scored on 1,400-px island crops — a 3-4× scale mismatch that produced 1.2 tips per 10.9-tool stack. This builder removes it.
Split by CLIP (val = --val-clip). Optional synth minority = island crops already in the same unit (landmarks_v2_det or the full_fix tar).
usage: python3 build_lm_v2c_dataset.py --src heads/landmark_lightbox_v2a --out <dir> --val-clip C0022 [--synth-dir <images/train dir> --synth-max N]
"""
import argparse, glob, json, os, shutil, sys, collections, random, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derive_landmarks_from_masks import decode, landmarks_all

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--out", required=True); ap.add_argument("--val-clip", default="C0022")
    ap.add_argument("--synth-dir", default=""); ap.add_argument("--synth-max", type=int, default=0); ap.add_argument("--pad", type=int, default=48); ap.add_argument("--rim", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0); a = ap.parse_args(); random.seed(a.seed)
    if os.path.isdir(a.out): shutil.rmtree(a.out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", s)); os.makedirs(os.path.join(a.out, "labels", s))
    n = collections.Counter(); boxes = collections.Counter()
    for rp in sorted(glob.glob(os.path.join(a.src, "records", "*.json"))):
        name = os.path.basename(rp)[:-5]; ip = os.path.join(a.src, "images", name)
        img = cv2.imread(ip) if os.path.exists(ip) else None
        if img is None: continue
        H, W = img.shape[:2]; masks = decode(json.load(open(rp)), H, W)
        if not masks: continue
        per_tool = landmarks_all(masks)
        union = np.zeros((H, W), np.uint8)
        for m in masks: union |= m
        ng, grp = cv2.connectedComponents(cv2.dilate(union, np.ones((9, 9), np.uint8)))
        split = "val" if name.startswith(a.val_clip) else "train"
        for g in range(1, ng):
            gm = (grp == g).astype(np.uint8) & union
            if gm.sum() < 1500: continue
            ys, xs = np.where(gm); x0, x1 = max(0, xs.min() - a.pad), min(W, xs.max() + a.pad + 1); y0, y1 = max(0, ys.min() - a.pad), min(H, ys.max() + a.pad + 1)
            crop = img[y0:y1, x0:x1].copy(); halo = cv2.dilate(gm[y0:y1, x0:x1], np.ones((2 * a.rim + 1, 2 * a.rim + 1), np.uint8)); crop[halo == 0] = 0
            cw, ch = x1 - x0, y1 - y0; lines = []
            for bxs in per_tool:
                for c, (bx0, by0, bx1, by1) in bxs:
                    cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                    if not (0 <= int(cy) < H and 0 <= int(cx) < W) or grp[int(cy), int(cx)] != g: continue
                    mg = 10 if c in (5, 0) else 0
                    X0, Y0, X1, Y1 = max(0, bx0 - mg - x0), max(0, by0 - mg - y0), min(cw - 1, bx1 + mg - x0), min(ch - 1, by1 + mg - y0)
                    if X1 - X0 < 4 or Y1 - Y0 < 4: continue
                    lines.append(f"{c} {((X0 + X1) / 2) / cw:.6f} {((Y0 + Y1) / 2) / ch:.6f} {(X1 - X0) / cw:.6f} {(Y1 - Y0) / ch:.6f}"); boxes[c] += 1
            if not lines: continue
            stem = f"{os.path.splitext(name)[0]}_g{g}"
            cv2.imwrite(os.path.join(a.out, "images", split, stem + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            open(os.path.join(a.out, "labels", split, stem + ".txt"), "w").write("\n".join(lines) + "\n"); n[("real", split)] += 1
    if a.synth_dir and a.synth_max:
        pool = sorted(glob.glob(os.path.join(a.synth_dir, "*.jpg"))); random.shuffle(pool)
        for ip in pool[: a.synth_max]:
            lp = os.path.join(os.path.dirname(os.path.dirname(ip)).replace("images", "labels") if "/images/" in ip else os.path.dirname(ip), "")  # unused
            lab = ip.replace("/images/", "/labels/")[:-4] + ".txt"
            if not os.path.exists(lab): continue
            shutil.copy(os.path.realpath(ip), os.path.join(a.out, "images", "train", "synth_" + os.path.basename(ip)))
            shutil.copy(lab, os.path.join(a.out, "labels", "train", "synth_" + os.path.basename(ip)[:-4] + ".txt")); n[("synth", "train")] += 1
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate(["ring_metal", "ring_hole", "shank_gap", "shank_profile", "boxlock", "tip"]): f.write(f"  {i}: {c}\n")
    print("crops:", dict(n)); print("real boxes per class:", {["ring_metal", "ring_hole", "shank_gap", "shank_profile", "boxlock", "tip"][k]: v for k, v in sorted(boxes.items())})

if __name__ == "__main__":
    main()
