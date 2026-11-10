"""r6_make_stack_set.py — build the September stack-head set from SAM 3 label maps + Sean's counts (counts.json), WITHOUT fixed regions
(the stacks move between frames). Rule per frame: islands >= --min-area sorted by area DESC; if the number of islands == number of groups
in the clip, assign counts by size rank (groups sorted DESC by count: C0019 16,3 · C0020 16,3,3 · C0021 16,3,3 · C0022 18,3 · C0023 17,6,3 ·
C0017 4 · C0018 11); otherwise skip the frame (hand / merge / dark loss). Crops use the decomposer recipe (rim 12, pad 48, black outside,
max side 1024) -> <out>/train/<NN>/ (val = --val-clip islands, default none: validation is the October PTZ clips). Writes stats + one
contact sheet per count folder for Sean's eye.
  python3 r6_make_stack_set.py <frames_root> <sam3_root> <counts.json> <out> [--min-area 20000]"""
import argparse, glob, json, os, collections, random
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("frames"); ap.add_argument("sam3"); ap.add_argument("counts"); ap.add_argument("out"); ap.add_argument("--min-area", type=int, default=20000)
ap.add_argument("--rim", type=int, default=12); ap.add_argument("--pad", type=int, default=48); ap.add_argument("--max-side", type=int, default=1024); ap.add_argument("--max-frac", type=float, default=0.35); a = ap.parse_args()
C = json.load(open(a.counts)); groups = {c: sorted([g["count"] for g in v["groups"]], reverse=True) for c, v in C["per_stack_splits"].items()}
stats = collections.Counter(); per = collections.defaultdict(collections.Counter); samples = collections.defaultdict(list)
for clip, counts in sorted(groups.items()):
    for f in sorted(glob.glob(os.path.join(a.frames, clip, "*.jpg"))):
        stem = os.path.splitext(os.path.basename(f))[0]; lp = os.path.join(a.sam3, clip, stem + ".png")
        if not os.path.exists(lp): stats["no_png"] += 1; continue
        lab = cv2.imread(lp, cv2.IMREAD_UNCHANGED); H, W = lab.shape; n = int(lab.max())
        isl = [(int((lab == k).sum()), k) for k in range(1, n + 1)]; isl = [(ar, k) for ar, k in isl if a.min_area <= ar <= a.max_frac * H * W]; isl.sort(reverse=True)
        # island invariant: a merged island is ONE island whose label is everything inside it. Minors are all 3-stacks here, so:
        # n islands == n groups -> size rank; 1 island -> clip total; fewer islands than groups -> smallest islands = 3 each, biggest = total - 3*(n-1)
        total = sum(counts); minors = counts[1:]
        if len(isl) == len(counts): labels = counts
        elif len(isl) == 1: labels = [total]
        elif 1 < len(isl) < len(counts) and minors and all(m == minors[0] for m in minors): labels = [total - minors[0] * (len(isl) - 1)] + [minors[0]] * (len(isl) - 1)
        else: stats[f"skip_{clip}_n{len(isl)}"] += 1; continue
        if len(isl) != len(counts): stats[f"merged_{clip}_n{len(isl)}"] += 1
        im = None
        for (ar, k), cnt in zip(isl, labels):
            m = (lab == k).astype(np.uint8); ys, xs = np.nonzero(m); x, y, w, h = xs.min(), ys.min(), xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            m = cv2.dilate(m, np.ones((2 * a.rim + 1, 2 * a.rim + 1), np.uint8)); x0, y0 = max(0, x - a.rim - a.pad), max(0, y - a.rim - a.pad); x1, y1 = min(W, x + w + a.rim + a.pad), min(H, y + h + a.rim + a.pad)
            if im is None: im = cv2.imread(f)
            crop = im[y0:y1, x0:x1].copy(); crop[~(m[y0:y1, x0:x1] > 0)] = 0; s = min(1.0, a.max_side / max(crop.shape[:2]))
            if s < 1: crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            d = os.path.join(a.out, "train", f"{cnt:02d}"); os.makedirs(d, exist_ok=True); name = f"{clip}_{stem}_k{k}_n{cnt}.jpg"; cv2.imwrite(os.path.join(d, name), crop, [cv2.IMWRITE_JPEG_QUALITY, 93])
            per[clip][cnt] += 1; stats["crops"] += 1; samples[cnt].append(os.path.join(d, name))
print("crops", stats["crops"], "| per clip:", {c: dict(v) for c, v in per.items()}); print("skips:", {k: v for k, v in stats.items() if k.startswith("skip")})
json.dump({"stats": dict(stats), "per_clip": {c: dict(v) for c, v in per.items()}, "rule": "islands by area desc == groups by count desc; frame skipped if island count != group count"}, open(os.path.join(a.out, "stats.json"), "w"), indent=1)
random.seed(0); os.makedirs(os.path.join(a.out, "sheets"), exist_ok=True); T = 256
for cnt, fs in samples.items():
    pick = random.sample(fs, min(48, len(fs))); tiles = []
    for p in pick:
        im = cv2.imread(p); h, w = im.shape[:2]; s = T / max(h, w); im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s)))); c = np.zeros((T, T, 3), np.uint8); c[:im.shape[0], :im.shape[1]] = im
        cv2.putText(c, os.path.basename(p)[:14], (3, T - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1); tiles.append(c)
    while len(tiles) % 8: tiles.append(np.zeros((T, T, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 8]) for i in range(0, len(tiles), 8)]); cv2.putText(sheet, f"count {cnt}  ({len(fs)} crops, 48 shown)", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.imwrite(os.path.join(a.out, "sheets", f"count_{cnt:02d}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 82])
print("sheets written to", os.path.join(a.out, "sheets"))
