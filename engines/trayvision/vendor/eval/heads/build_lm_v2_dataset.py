"""build_lm_v2_dataset.py — lm_v2 training set = Sean's REAL landmark boxes (status "done" only) + a synth minority.
Split rules (never by frame): lightbox frames by CLIP (val = one whole clip), fx frames by CLIP (count), live frames by STATE
(state id from results/live_session_2026-10-24/snapshots_graded.csv). Synth goes to train only. Real val frames are the gate.
Class ids are shared: real classes.txt (ring_metal ring_hole shank_gap shank_profile boxlock tip) == synth landmarks_v2_det ids.
usage: python3 build_lm_v2_dataset.py --real landmark_real_v1 --synth <landmarks_v2_det> --out <dir> --synth-frac 0.3 --val-lightbox C0022 --val-fx 13 --val-live-every 4
"""
import argparse, csv, glob, os, random, re, shutil, collections

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True); ap.add_argument("--synth", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--synth-frac", type=float, default=0.3, help="synth images as a fraction of REAL train images")
    ap.add_argument("--val-lightbox", default="C0022"); ap.add_argument("--val-fx", default="13"); ap.add_argument("--val-live-every", type=int, default=4)
    ap.add_argument("--graded", default="results/live_session_2026-10-24/snapshots_graded.csv"); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); random.seed(a.seed)
    status = {}
    sp = os.path.join(a.real, "status.json")
    if os.path.exists(sp):
        import json; status = json.load(open(sp))
    state_of = {}
    if os.path.exists(a.graded):
        for r in csv.DictReader(open(a.graded)): state_of[r["snapshot"]] = r["state"]
    if os.path.isdir(a.out): shutil.rmtree(a.out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", s)); os.makedirs(os.path.join(a.out, "labels", s))
    n = collections.Counter(); boxes = collections.Counter()
    def put(img, lab, split, tag):
        os.symlink(os.path.abspath(img), os.path.join(a.out, "images", split, os.path.basename(img)))
        shutil.copy(lab, os.path.join(a.out, "labels", split, os.path.splitext(os.path.basename(img))[0] + ".txt"))
        n[(tag, split)] += 1
        for l in open(lab):
            if l.strip(): boxes[(split, int(l.split()[0]))] += 1
    live_states = sorted({state_of.get(m.group(1), "?") for f in glob.glob(os.path.join(a.real, "images", "live_*")) for m in [re.search(r"live_(\d+_\d+)_", f)] if m})
    val_states = set(live_states[::a.val_live_every])
    for lab in sorted(glob.glob(os.path.join(a.real, "labels", "*.txt"))):
        stem = os.path.basename(lab)[:-4]
        if status.get(stem) != "done": continue
        img = ([p for p in glob.glob(os.path.join(a.real, "images", stem + ".*"))] or [None])[0]
        if not img: continue
        if stem.startswith("C00"): split, tag = ("val" if stem.startswith(a.val_lightbox) else "train"), "lightbox"
        elif stem.startswith("fx"): split, tag = ("val" if re.match(rf"fx{a.val_fx}_", stem) else "train"), "fx"
        elif stem.startswith("live_"):
            m = re.search(r"live_(\d+_\d+)_", stem); st = state_of.get(m.group(1), "?") if m else "?"
            split, tag = ("val" if st in val_states else "train"), "live"
        else: split, tag = "train", "other"
        put(img, lab, split, tag)
    real_train = sum(v for (t, s), v in n.items() if s == "train")
    if a.synth and real_train:
        pool = sorted(glob.glob(os.path.join(a.synth, "images", "train", "*.jpg"))); random.shuffle(pool)
        for img in pool[: int(a.synth_frac * real_train)]:
            lab = os.path.join(a.synth, "labels", "train", os.path.basename(img)[:-4] + ".txt")
            if os.path.exists(lab): put(os.path.realpath(img), lab, "train", "synth")
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate([l.strip() for l in open(os.path.join(a.real, "classes.txt")) if l.strip()]): f.write(f"  {i}: {c}\n")
    print("images per (source, split):", dict(sorted(n.items())))
    print("boxes per (split, class):", dict(sorted(boxes.items())))
    print("live val states:", sorted(val_states), "of", len(live_states))

if __name__ == "__main__":
    main()
