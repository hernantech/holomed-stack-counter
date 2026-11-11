"""build_lm_v2a_dataset.py — REAL-anchored landmark set from the September lightbox per-tool masks (no hand labels).
Labels per tool come from derive_landmarks_from_masks.landmarks_all (axis ends with row-consensus ring side, holes, shank segment):
  tip (5), ring_metal (0), shank_profile (3), ring_hole (1). boxlock / shank_gap are not derivable → absent (the detector simply never
  sees them; fine for a tips+rings gate). Split by CLIP: val = --val-clip (whole clip), everything else train. Synth minority from
  landmarks_v2_det/images/train at --synth-frac of the real train count. Images are symlinked; tar with -h.
usage: python3 build_lm_v2a_dataset.py --src heads/landmark_lightbox_v2a --synth <landmarks_v2_det> --out <dir> --val-clip C0022 --synth-frac 0.3
"""
import argparse, glob, json, os, random, shutil, sys, collections, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from derive_landmarks_from_masks import decode, landmarks_all

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--synth", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--val-clip", default="C0022"); ap.add_argument("--synth-frac", type=float, default=0.3); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); random.seed(a.seed)
    if os.path.isdir(a.out): shutil.rmtree(a.out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", s)); os.makedirs(os.path.join(a.out, "labels", s))
    n = collections.Counter(); boxes = collections.Counter()
    for rp in sorted(glob.glob(os.path.join(a.src, "records", "*.json"))):
        name = os.path.basename(rp)[:-5]; ip = os.path.join(a.src, "images", name)
        if not os.path.exists(ip): continue
        img = cv2.imread(ip)
        if img is None: continue
        H, W = img.shape[:2]; rec = json.load(open(rp)); masks = decode(rec, H, W)
        if not masks: continue
        lines = []
        for bxs in landmarks_all(masks):
            for c, (x0, y0, x1, y1) in bxs:
                mg = 10 if c in (5, 0) else 0
                x0, y0, x1, y1 = max(0, x0 - mg), max(0, y0 - mg), min(W - 1, x1 + mg), min(H - 1, y1 + mg)
                if x1 - x0 < 4 or y1 - y0 < 4: continue
                lines.append(f"{c} {((x0 + x1) / 2) / W:.6f} {((y0 + y1) / 2) / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}"); boxes[c] += 1
        split = "val" if name.startswith(a.val_clip) else "train"
        os.symlink(os.path.abspath(ip), os.path.join(a.out, "images", split, name))
        open(os.path.join(a.out, "labels", split, os.path.splitext(name)[0] + ".txt"), "w").write("\n".join(lines) + "\n")
        n[("real", split)] += 1
    real_train = n[("real", "train")]
    if a.synth and real_train:
        pool = sorted(glob.glob(os.path.join(a.synth, "images", "train", "*.jpg"))); random.shuffle(pool)
        for img in pool[: int(a.synth_frac * real_train)]:
            lab = os.path.join(a.synth, "labels", "train", os.path.basename(img)[:-4] + ".txt")
            if not os.path.exists(lab): continue
            os.symlink(os.path.realpath(img), os.path.join(a.out, "images", "train", "synth_" + os.path.basename(img)))
            shutil.copy(lab, os.path.join(a.out, "labels", "train", "synth_" + os.path.basename(img)[:-4] + ".txt")); n[("synth", "train")] += 1
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate(["ring_metal", "ring_hole", "shank_gap", "shank_profile", "boxlock", "tip"]): f.write(f"  {i}: {c}\n")
    print("images:", dict(n)); print("real boxes per class:", {["ring_metal", "ring_hole", "shank_gap", "shank_profile", "boxlock", "tip"][k]: v for k, v in sorted(boxes.items())})

if __name__ == "__main__":
    main()
