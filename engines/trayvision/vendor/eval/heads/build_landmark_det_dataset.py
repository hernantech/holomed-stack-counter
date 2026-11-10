"""build_landmark_det_dataset.py — YOLO detection set from the 3D chat's v2 crops (landmark gate, 2026-10-25).

Source: Synth/local/rowgen/_crops/v2/{counts/NN/*.jpg, labels/NN/*.txt}; label lines are
`cls cx cy w h vis` with cls in make_labels_v2.CLASSES = ring_metal ring_hole shank_flat shank_profile boxlock tip.

The 6th field is NOT one quantity across classes (read from make_labels_v2.py, verified 2026-10-25):
  ring_metal     own visible px / amodal px inside the box  (a real visibility ratio)
  ring_hole      background fraction inside the loop        (openness, already gated >= 0.12 at creation)
  shank_flat     background fraction in the drape gap       (0 when the gap is not visible; ~51 % of boxes)
  shank_profile  frac_in(own, box)  = box fill by own visible px
  boxlock        frac_in(own, box)  = box fill
  tip            frac_in(own, box)  = box fill  -> a fully visible tip fills ~11 % of its square box
So a flat threshold kills every tip. Per-class cutoffs sit at the empirical "truly hidden" tail:
tip >= 0.02 drops 2.1 % (the 3D chat measured 1.9 % of tips occluded), the fill/ratio classes >= 0.05,
shank_flat >= 0.05 (gap not visible = no landmark), ring_hole kept whole.
Split is by scene id (w\d+_s\d+) so views of one scene never straddle train/val.
"""
import argparse, glob, os, re, random, shutil, collections

CLASSES = ["ring_metal", "ring_hole", "shank_flat", "shank_profile", "boxlock", "tip"]
THRESH = {0: 0.05, 1: 0.0, 2: 0.05, 3: 0.05, 4: 0.05, 5: 0.02}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    labels = sorted(glob.glob(os.path.join(a.crops, "labels", "*", "*.txt")))
    scenes = sorted({re.match(r"(w\d+_s\d+)", os.path.basename(p)).group(1) for p in labels})
    random.Random(a.seed).shuffle(scenes)
    val = set(scenes[: int(len(scenes) * a.val_frac)])
    if os.path.isdir(a.out):
        shutil.rmtree(a.out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", s)); os.makedirs(os.path.join(a.out, "labels", s))
    kept = collections.Counter(); dropped = collections.Counter(); n = collections.Counter()
    for lp in labels:
        stem = os.path.basename(lp)[:-4]
        cnt = os.path.basename(os.path.dirname(lp))
        img = os.path.join(a.crops, "counts", cnt, stem + ".jpg")
        if not os.path.exists(img):
            continue
        split = "val" if re.match(r"(w\d+_s\d+)", stem).group(1) in val else "train"
        out = []
        for l in open(lp):
            p = l.split()
            if len(p) < 6:
                continue
            c, v = int(p[0]), float(p[5])
            if v >= THRESH[c]:
                out.append(" ".join(p[:5])); kept[c] += 1
            else:
                dropped[c] += 1
        os.symlink(os.path.abspath(img), os.path.join(a.out, "images", split, stem + ".jpg"))
        open(os.path.join(a.out, "labels", split, stem + ".txt"), "w").write("\n".join(out) + ("\n" if out else ""))
        n[split] += 1
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate(CLASSES):
            f.write(f"  {i}: {c}\n")
        f.write("# per-class vis cutoffs (6th label field, class-specific meaning): " +
                ", ".join(f"{CLASSES[k]}>={v}" for k, v in THRESH.items()) + "\n")
    print("images", dict(n), "scenes", len(scenes), "val scenes", len(val))
    for i, c in enumerate(CLASSES):
        print(f"  {c:14s} kept {kept[i]:6d}  dropped {dropped[i]:6d}  ({dropped[i] / max(1, kept[i] + dropped[i]):.1%})")

if __name__ == "__main__":
    main()
