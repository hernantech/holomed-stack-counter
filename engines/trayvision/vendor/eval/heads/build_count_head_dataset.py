"""build_count_head_dataset.py — island crop -> instrument COUNT dataset for the per-island count classifier (the 'cls' readout of the
reconcile layer). Sources: real honest islands (v6f, 7-family labels) + 2D synth islands + 3D synth islands. Label = number of label
lines in the YOLO-seg txt (capped at MAXC; the top class means 'MAXC or more'). Val = v6f val only (real, held-out clips 41/42 never
appear in v6f train/val — they are the harness). Output: <out>/images/{train,val}/<src>__<stem>.jpg (hard links) + manifest.csv.
  python3 build_count_head_dataset.py --out Synth/local/labels_2026-09-14/derived/count_head_v1 [--maxc 12] [--synth2d N] [--synth3d N]"""
import argparse, csv, glob, os, random, collections
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--maxc", type=int, default=12)
ap.add_argument("--synth2d", type=int, default=10000); ap.add_argument("--synth3d", type=int, default=100000); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
D = "Synth/local/labels_2026-09-14/derived"; random.seed(a.seed)
SRC = {"real_train": (f"{D}/islands_v6f_black_ring/train", "train", None), "real_val": (f"{D}/islands_v6f_black_ring/val", "val", None),
       "syn2d": (f"{D}/islands_2d_v3_10k", "train", a.synth2d), "syn3d": (f"{D}/islands_3d_v3/train", "train", a.synth3d)}
rows = []; hist = collections.defaultdict(collections.Counter)
for src, (root, split, cap) in SRC.items():
    imgs = sorted(glob.glob(f"{root}/images/*.jpg")); random.shuffle(imgs); imgs = imgs[:cap] if cap else imgs
    od = f"{a.out}/images/{split}"; os.makedirs(od, exist_ok=True)
    for ip in imgs:
        lp = ip.replace("/images/", "/labels/")[:-4] + ".txt"
        if not os.path.exists(lp): continue
        n = sum(1 for l in open(lp) if l.strip())
        if n == 0: continue
        c = min(n, a.maxc); dst = f"{od}/{src}__{os.path.basename(ip)}"
        if not os.path.exists(dst):
            try: os.link(ip, dst)
            except OSError: import shutil; shutil.copy2(ip, dst)
        rows.append((f"images/{split}/{os.path.basename(dst)}", n, c, src, split)); hist[src][c] += 1
with open(f"{a.out}/manifest.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["path", "count", "label", "source", "split"]); w.writerows(rows)
print("rows", len(rows), "| by source:", {s: sum(h.values()) for s, h in hist.items()})
for s, h in hist.items(): print(f"  {s:<10}", dict(sorted(h.items())))
