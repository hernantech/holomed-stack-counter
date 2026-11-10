"""propagate_labels.py — copy Sean's hand labels to OTHER frames of the same unchanged scene, so he labels one frame per state/clip.
Two cases, both guarded and both written as status "auto" (not "done") so they are distinguishable and reviewable in the editor:
  live  : snapshots of the SAME STATE (state id from snapshots_graded.csv) are the same static tray → copy boxes verbatim, but only if the
          SAM 3 island map of the target differs from the source by < --max-area-change (a hand in frame or a re-stage fails this).
  clip  : frames of the same September clip (C00xx_*) where only the turntable rotated → estimate a 2-D similarity transform source→target
          from ORB matches on the tray (RANSAC), warp each box centre, keep the box size, and SNAP each warped box to the nearest mask-derived
          landmark of the same class in the target frame if one lies within --snap-px (the lightbox frames carry per-tool masks). Boxes with
          no snap stay warped; frames whose transform has < --min-inliers matches are skipped.
usage: python3 propagate_labels.py --real landmark_real_v1 [--mode live|clip|both] [--dry]
"""
import argparse, csv, glob, json, os, re, sys, cv2, numpy as np, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))

def read_labels(p): return [tuple(float(x) for x in l.split()[:5]) for l in open(p) if l.strip()] if os.path.exists(p) else []
def write_labels(p, rows): open(p, "w").write("\n".join(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in rows) + ("\n" if rows else ""))

def live_propagate(real, status, graded, max_change, dry):
    state_of = {r["snapshot"]: r["state"] for r in csv.DictReader(open(graded))}
    maps = os.path.join(HERE, "results/trayapp_v021_2026-10-26/labelmaps_sam3_c03"); done = 0
    by_state = collections.defaultdict(list)
    for p in glob.glob(os.path.join(real, "images", "live_*_cam102.png")):
        m = re.search(r"live_(\d+_\d+)_cam102", p); by_state[state_of.get(m.group(1), "?")].append(m.group(1))
    for st, snaps in by_state.items():
        src = [s for s in snaps if status.get(f"live_{s}_cam102") == "done"]
        if not src: continue
        s0 = src[0]; a0 = cv2.imread(os.path.join(maps, f"{s0}_cam102_raw.png"), cv2.IMREAD_UNCHANGED) > 0
        rows = read_labels(os.path.join(real, "labels", f"live_{s0}_cam102.txt"))
        for s in snaps:
            stem = f"live_{s}_cam102"
            if status.get(stem) in ("done", "auto"): continue
            a = cv2.imread(os.path.join(maps, f"{s}_cam102_raw.png"), cv2.IMREAD_UNCHANGED) > 0
            change = abs(int(a.sum()) - int(a0.sum())) / max(1, int(a0.sum())); iou = (a & a0).sum() / max(1, (a | a0).sum())
            if change > max_change or iou < 0.8: print(f"  skip {stem}: area change {change:.0%}, IoU {iou:.2f}"); continue
            if not dry: write_labels(os.path.join(real, "labels", stem + ".txt"), rows); status[stem] = "auto"
            done += 1; print(f"  live state {st}: {s0} -> {s} ({len(rows)} boxes, IoU {iou:.2f})")
    return done

def clip_propagate(real, status, snap_px, min_inliers, dry, chain=True):
    total = 0; hop = 0
    while True:
        got = _clip_pass(real, status, snap_px, min_inliers, dry, hop)
        total += got; hop += 1
        if not chain or got == 0 or hop > 6: break
    return total

def _clip_pass(real, status, snap_px, min_inliers, dry, hop):
    from derive_landmarks_from_masks import decode, landmarks_all
    orb = cv2.ORB_create(4000); bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True); done = 0
    by_clip = collections.defaultdict(list)
    for p in glob.glob(os.path.join(real, "images", "C00*.jpg")): by_clip[os.path.basename(p)[:5]].append(os.path.basename(p)[:-4])
    for clip, stems in by_clip.items():
        hand = [s for s in stems if os.path.exists(os.path.join(real, "labels", s + ".txt")) and os.path.getsize(os.path.join(real, "labels", s + ".txt")) > 0 and status.get(s) != "auto"]
        anchors = hand + ([s for s in stems if status.get(s) == "auto" and status.get(s + "#iou", 0) >= 0.9] if hop > 0 else [])
        if not anchors: continue
        pending = [s for s in stems if s not in hand and status.get(s) != "auto"]
        if not pending: continue
        # each pending frame takes the anchor with the MOST ORB inliers (closest in rotation); hop 0 = hand frames only
        feats = {}
        def feat(st):
            if st not in feats:
                im = cv2.imread(os.path.join(real, "images", st + ".jpg")); k, d = orb.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None); feats[st] = (im, k, d)
            return feats[st]
        for s in pending:
            img, k1, d1 = feat(s); H, W = img.shape[:2]
            best = None
            for a in anchors:
                img0, k0, d0 = feat(a)
                if d0 is None or d1 is None: continue
                mt = sorted(bf.match(d0, d1), key=lambda m: m.distance)[:800]
                P0 = np.float32([k0[m.queryIdx].pt for m in mt]); P1 = np.float32([k1[m.trainIdx].pt for m in mt])
                M, inl = cv2.estimateAffinePartial2D(P0, P1, method=cv2.RANSAC, ransacReprojThreshold=4.0)
                if M is None: continue
                if best is None or int(inl.sum()) > best[1]: best = (a, int(inl.sum()), M)
            if best is None or best[1] < min_inliers: print(f"  skip {s}: {0 if best is None else best[1]} inliers (hop {hop})"); continue
            s0, ninl, M = best; rows0 = read_labels(os.path.join(real, "labels", s0 + ".txt"))
            ang = abs(np.degrees(np.arctan2(M[1, 0], M[0, 0])))
            if ang > 120: print(f"  skip {s}: rotation {ang:.0f} deg from {s0} (> 120: end-for-end flips pass the silhouette guard)"); continue
            rp = os.path.join(real, "records", s + ".jpg.json"); rp0 = os.path.join(real, "records", s0 + ".jpg.json"); cands = collections.defaultdict(list); iou = None
            if os.path.exists(rp) and os.path.exists(rp0):
                m1 = decode(json.load(open(rp)), H, W); m0 = decode(json.load(open(rp0)), H, W)
                u1 = np.zeros((H, W), np.uint8); u0 = np.zeros((H, W), np.uint8)
                for m in m1: u1 |= m
                for m in m0: u0 |= m
                u0w = cv2.warpAffine(u0, M, (W, H), flags=cv2.INTER_NEAREST); iou = float((u0w & u1).sum()) / max(1, (u0w | u1).sum())
                if iou < 0.80: print(f"  skip {s}: silhouette IoU after warp {iou:.2f} (< 0.80: a tool moved, fell or leaned)"); continue
                for bxs in landmarks_all(m1):
                    for c, (x0, y0, x1, y1) in bxs: cands[c].append(((x0 + x1) / 2, (y0 + y1) / 2))
            out = []; obb = []; snapped = 0
            for c, cx, cy, w, h in rows0:
                x, y, bw, bh = cx * W, cy * H, w * W, h * H
                corners = np.float32([[x - bw / 2, y - bh / 2], [x + bw / 2, y - bh / 2], [x + bw / 2, y + bh / 2], [x - bw / 2, y + bh / 2]])
                q = (M[:, :2] @ corners.T).T + M[:, 2]; nx, ny = q[:, 0].mean(), q[:, 1].mean()
                if cands.get(int(c)):
                    d = [((px - nx) ** 2 + (py - ny) ** 2) ** 0.5 for px, py in cands[int(c)]]; j = int(np.argmin(d))
                    if d[j] <= snap_px: q = q + np.float32([cands[int(c)][j][0] - nx, cands[int(c)][j][1] - ny]); nx, ny = cands[int(c)][j]; snapped += 1
                if not (0 < nx < W and 0 < ny < H): continue
                X0, Y0, X1, Y1 = max(0, q[:, 0].min()), max(0, q[:, 1].min()), min(W - 1, q[:, 0].max()), min(H - 1, q[:, 1].max())
                out.append((c, (X0 + X1) / 2 / W, (Y0 + Y1) / 2 / H, (X1 - X0) / W, (Y1 - Y0) / H)); obb.append((int(c), *[v for pt in q for v in (pt[0] / W, pt[1] / H)]))
            os.makedirs(os.path.join(real, "labels_obb"), exist_ok=True)
            if not dry:
                open(os.path.join(real, "labels_obb", s + ".txt"), "w").write("\n".join(" ".join([str(o[0])] + [f"{v:.6f}" for v in o[1:]]) for o in obb) + "\n")
                write_labels(os.path.join(real, "labels", s + ".txt"), out); status[s] = "auto"; status[s + "#iou"] = round(iou, 3) if iou is not None else 0; status[s + "#from"] = s0
            done += 1; print(f"  clip {clip} hop {hop}: {s0} -> {s} ({len(out)} boxes, {ninl} inliers, {ang:.0f} deg, snapped {snapped}, IoU {iou if iou is None else round(iou,2)})")
    return done

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--real", required=True); ap.add_argument("--mode", default="both")
    ap.add_argument("--graded", default=os.path.join(HERE, "results/live_session_2026-10-24/snapshots_graded.csv"))
    ap.add_argument("--max-area-change", type=float, default=0.10); ap.add_argument("--snap-px", type=float, default=40); ap.add_argument("--min-inliers", type=int, default=60)
    ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    sp = os.path.join(a.real, "status.json"); status = json.load(open(sp)) if os.path.exists(sp) else {}
    n = 0
    if a.mode in ("live", "both"): n += live_propagate(a.real, status, a.graded, a.max_area_change, a.dry)
    if a.mode in ("clip", "both"): n += clip_propagate(a.real, status, a.snap_px, a.min_inliers, a.dry)
    if not a.dry: json.dump(status, open(sp, "w"), indent=0)
    print("propagated", n, "frames", "(dry run)" if a.dry else "")

if __name__ == "__main__":
    main()
