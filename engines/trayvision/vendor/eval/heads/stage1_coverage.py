"""stage1_coverage.py — how well does a Phase-1 (metal) label map cover the GT visible tools on the harness frames?
Per frame at half res: pixel recall / precision of (label>0) vs the union of GT visible masks; per-tool coverage (fraction of the tool's
visible pixels inside label>0) → tools covered >= 50 % / >= 90 %; islands per frame; GT tools per island (how much decomposing is left).
  python3 heads/stage1_coverage.py --pred <label_png_dir> [--name sam3_s1] [--pred2 <other dir> --name2 yolo]"""
import argparse, os, sys, json, cv2, numpy as np, collections
HERE = os.path.dirname(os.path.abspath(__file__)); PEEL = os.path.join(os.path.dirname(HERE), "peel"); sys.path.insert(0, PEEL); import paths, gt
ap = argparse.ArgumentParser(); ap.add_argument("--pred", required=True); ap.add_argument("--name", default="pred"); ap.add_argument("--pred2"); ap.add_argument("--name2", default="pred2"); a = ap.parse_args()
def score(pdir):
    S = collections.Counter(); per_isl = collections.Counter(); miss = []
    for fr in paths.frames(paths.HELDOUT_CLIPS):
        g = gt.load(fr); lab = cv2.imread(os.path.join(pdir, fr[:-4] + ".png"), cv2.IMREAD_UNCHANGED)
        if lab is None: S["missing_frames"] += 1; continue
        H, W = lab.shape; labh = cv2.resize(lab, (W // paths.S, H // paths.S), interpolation=cv2.INTER_NEAREST); m = labh > 0
        u = np.zeros_like(m)
        for t in g["tools"]: u |= t["vis"]
        S["tp"] += int((m & u).sum()); S["fn"] += int((~m & u).sum()); S["fp"] += int((m & ~u).sum()); S["frames"] += 1; S["islands"] += int(labh.max())
        cnt = collections.Counter()
        for t in g["tools"]:
            v = int(t["vis"].sum())
            if v == 0: continue
            c = (t["vis"] & m).sum() / v; S["tools"] += 1; S["cov50"] += c >= 0.5; S["cov90"] += c >= 0.9
            if c < 0.5: miss.append((fr, t["family"], v, round(float(c), 2)))
            ids = labh[t["vis"]]; ids = ids[ids > 0]
            if len(ids): cnt[int(np.bincount(ids).argmax())] += 1
        for k, n in cnt.items(): per_isl["1" if n == 1 else "2-3" if n <= 3 else "4-5" if n <= 5 else "6-10" if n <= 10 else "11+"] += 1
    r = S["tp"] / max(1, S["tp"] + S["fn"]); p = S["tp"] / max(1, S["tp"] + S["fp"])
    return S, r, p, per_isl, miss
rows = []
for d, n in [(a.pred, a.name)] + ([(a.pred2, a.name2)] if a.pred2 else []):
    S, r, p, per_isl, miss = score(d)
    rows.append(f"| {n} | {S['frames']} | {100*r:.1f} % | {100*p:.1f} % | {100*S['cov50']/max(1,S['tools']):.1f} % | {100*S['cov90']/max(1,S['tools']):.1f} % | {S['islands']/max(1,S['frames']):.1f} | " + " / ".join(f"{per_isl[b]}" for b in ["1","2-3","4-5","6-10","11+"]) + " |")
    fam = collections.Counter(m[1] for m in miss); print(f"{n}: tools <50 % covered = {len(miss)} by family {dict(fam.most_common())}")
print("\n| stage 1 | frames | pixel recall | pixel precision | tools ≥50 % covered | tools ≥90 % | islands/frame | tools in islands of 1 / 2-3 / 4-5 / 6-10 / 11+ |\n|---|---|---|---|---|---|---|---|")
print("\n".join(rows))
