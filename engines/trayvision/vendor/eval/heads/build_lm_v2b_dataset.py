"""build_lm_v2b_dataset.py — Sean's HAND-DRAWN landmark boxes (landmark_real_v1, full-frame YOLO, status "done") → island-crop training set
(the gate's unit: island bbox + pad 48, black outside the island dilated 12 px). Island maps per source:
  live_<snap>_cam102.png  -> results/trayapp_v021_2026-10-26/labelmaps_sam3_c03/<snap>_cam102_raw.png   (SAM 3 c0.3, live bench)
  fx<count>_..._<n>.jpg   -> results/fx_sam3_c03_labelmaps/<stem>.png                                        (SAM 3 c0.3, PTZ clips)
  C00xx_f......jpg        -> union of the per-tool masks in landmark_real_v1/records (lightbox)
A box joins a crop when its centre falls inside that island (dilated 12 px). Split: fx by clip count (--val-fx), live by state id every
--val-live-every (snapshots_graded.csv), lightbox by clip (--val-lightbox). Optional synth island minority via --synth-dir/--synth-max.
usage: python3 build_lm_v2b_dataset.py --real landmark_real_v1 --out <dir> [--val-fx 13 --val-live-every 4 --val-lightbox C0022] [--synth-dir DIR --synth-max N]
"""
import argparse, csv, glob, json, os, re, shutil, sys, random, collections, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
HERE = os.path.dirname(os.path.abspath(__file__))

def canonicalise(crop, dil_c, mk_c, lines, terr=None):
    """H34: rotate the crop so the tool axis is vertical, ring end UP (wider end), tips down; boxes (YOLO lines, normalised to the crop)
    become the tight axis-aligned box of their rotated corners. Uses the same structure tensor as the gate (tensor_chain_count)."""
    from tensor_chain_count import tensor_orientation
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY); ch, cw = gray.shape
    try: th, coh, spread, _ = tensor_orientation(gray, mk_c.astype(np.uint8))
    except Exception: return crop, lines
    # tensor th = dominant GRADIENT direction (across the tools); tool axis = th + 90 deg. Rotate so the tool axis maps to vertical.
    ang = np.degrees(th)                     # rotating by -ang makes the gradient direction horizontal -> tools vertical
    d = int(np.hypot(ch, cw)) + 4; M = cv2.getRotationMatrix2D((cw / 2, ch / 2), ang, 1.0); M[0, 2] += d / 2 - cw / 2; M[1, 2] += d / 2 - ch / 2
    rot = cv2.warpAffine(crop, M, (d, d), flags=cv2.INTER_LINEAR); rmk = cv2.warpAffine(mk_c.astype(np.uint8), M, (d, d), flags=cv2.INTER_NEAREST)
    rter = cv2.warpAffine((terr > 0).astype(np.uint8), M, (d, d), flags=cv2.INTER_NEAREST) if terr is not None else None   # H226 territory (test option)
    ys, xs = np.where(rmk > 0)
    if len(ys) < 50: return crop, lines
    # ring end = the wider end along the vertical axis -> put it at the TOP (flip 180 if it is at the bottom)
    L = ys.max() - ys.min() + 1; top = (ys < ys.min() + 0.2 * L); bot = (ys > ys.max() - 0.2 * L)
    w_top = np.ptp(xs[top]) if top.sum() > 5 else 0; w_bot = np.ptp(xs[bot]) if bot.sum() > 5 else 0
    if w_bot > w_top:
        M2 = cv2.getRotationMatrix2D((d / 2, d / 2), 180, 1.0); rot = cv2.warpAffine(rot, M2, (d, d)); rmk = cv2.warpAffine(rmk, M2, (d, d), flags=cv2.INTER_NEAREST); rter = cv2.warpAffine(rter, M2, (d, d), flags=cv2.INTER_NEAREST) if rter is not None else None; M = np.vstack([M2, [0, 0, 1]]) @ np.vstack([M, [0, 0, 1]]); M = M[:2]
        ys, xs = np.where(rmk > 0)
    # tight crop around the rotated island (+ pad 24), transform boxes
    px0, px1 = max(0, xs.min() - 24), min(d, xs.max() + 25); py0, py1 = max(0, ys.min() - 24), min(d, ys.max() + 25)
    if rter is not None and (rter > 0).any():   # H226: crop edges + black-out from the island's TERRITORY (orientation / ring end above stay mask-driven)
        ty, tx = np.where(rter > 0); px0, px1 = max(0, min(px0, tx.min())), min(d, max(px1, tx.max() + 1)); py0, py1 = max(0, min(py0, ty.min())), min(d, max(py1, ty.max() + 1))
        out = rot[py0:py1, px0:px1].copy(); out[rter[py0:py1, px0:px1] == 0] = 0
    else:
        out = rot[py0:py1, px0:px1].copy(); rdil = cv2.dilate(rmk, np.ones((25, 25), np.uint8))[py0:py1, px0:px1]; out[rdil == 0] = 0
    ow, oh = px1 - px0, py1 - py0; new = []
    for l in lines:
        c, x, y, w, h = l.split(); x, y, w, h = float(x) * cw, float(y) * ch, float(w) * cw, float(h) * ch
        corners = np.array([[x - w / 2, y - h / 2, 1], [x + w / 2, y - h / 2, 1], [x + w / 2, y + h / 2, 1], [x - w / 2, y + h / 2, 1]], float)
        rc = corners @ M.T; X0, Y0 = rc[:, 0].min() - px0, rc[:, 1].min() - py0; X1, Y1 = rc[:, 0].max() - px0, rc[:, 1].max() - py0
        X0, Y0, X1, Y1 = max(0, X0), max(0, Y0), min(ow - 1, X1), min(oh - 1, Y1)
        # a loose axis-aligned box on a diagonal tool gets LOOSER when rotated (its AABB grows), so tighten to the metal actually inside the
        # rotated box polygon: box := AABB of (rotated mask ∩ polygon). Negative-space classes (ring_hole) keep the polygon's AABB.
        if int(c) != 1:
            poly = np.zeros((oh, ow), np.uint8); cv2.fillPoly(poly, [np.round(rc[:, :2] - [px0, py0]).astype(np.int32)], 1)
            inside = (poly > 0) & (rmk[py0:py1, px0:px1] > 0); iy, ix = np.where(inside)
            if len(ix) >= 20: X0, Y0, X1, Y1 = float(ix.min()), float(iy.min()), float(ix.max() + 1), float(iy.max() + 1)
        if X1 - X0 < 3 or Y1 - Y0 < 3: continue
        new.append(f"{c} {((X0 + X1) / 2) / ow:.6f} {((Y0 + Y1) / 2) / oh:.6f} {(X1 - X0) / ow:.6f} {(Y1 - Y0) / oh:.6f}")
    return out, new

def island_map_for(stem, real):
    if stem.startswith("live_"):
        m = re.match(r"live_(\d+_\d+)_cam102", stem); p = os.path.join(HERE, "results/trayapp_v021_2026-10-26/labelmaps_sam3_c03", f"{m.group(1)}_cam102_raw.png") if m else ""
        return cv2.imread(p, cv2.IMREAD_UNCHANGED) if p and os.path.exists(p) else None
    if stem.startswith("fx"):
        p = os.path.join(HERE, "results/fx_sam3_c03_labelmaps", stem + ".png"); return cv2.imread(p, cv2.IMREAD_UNCHANGED) if os.path.exists(p) else None
    if stem.startswith("C00"):
        rp = os.path.join(real, "records", stem + ".jpg.json")
        if not os.path.exists(rp): return None
        from derive_landmarks_from_masks import decode
        img = cv2.imread(os.path.join(real, "images", stem + ".jpg")); H, W = img.shape[:2]
        union = np.zeros((H, W), np.uint8)
        for m in decode(json.load(open(rp)), H, W): union |= m
        n, lab = cv2.connectedComponents(cv2.dilate(union, np.ones((9, 9), np.uint8))); out = np.zeros((H, W), np.uint16); out[union > 0] = lab[union > 0]; return out
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--val-fx", default="13"); ap.add_argument("--val-live-every", type=int, default=4); ap.add_argument("--val-lightbox", default="C0022")
    ap.add_argument("--graded", default=os.path.join(HERE, "results/live_session_2026-10-24/snapshots_graded.csv"))
    ap.add_argument("--synth-dir", default=""); ap.add_argument("--synth-max", type=int, default=0); ap.add_argument("--pad", type=int, default=48); ap.add_argument("--rim", type=int, default=12)
    ap.add_argument("--legacy-remap", default="AUTO", help="frames labelled BEFORE the 2026-10-28 convention (old 2 shank_gap = the wide per-tool shank -> 3 shank; old 3 shank_profile = the converged section before the jaw -> 6 hinge). Label files untouched; remap at build time only for listed frames.  = off"); ap.add_argument("--canonical", action="store_true", help="H34 (Sean 2026-10-28): rotate each island crop so the tool axis is vertical with the RING end up / tips down (structure-tensor axis + wider-end rule) and transform the boxes into that frame (rotated corners -> tight axis-aligned box). Canonical pose for labelling and detection; loose diagonal boxes become tight"); ap.add_argument("--drop-gap", action="store_true", help="2026-10-28 (H9): drop class 2 shank_gap from the labels (gaps are derivable from adjacent shanks; AP 0.01-0.10; occlusion overcount path). Label files untouched."); ap.add_argument("--include-auto", action="store_true", help="also take propagated frames (status auto) — for the hand-only vs hand+propagated A/B"); ap.add_argument("--min-area", type=int, default=1500); ap.add_argument("--max-frac", type=float, default=0.2); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.legacy_remap == "AUTO": a.legacy_remap = os.path.join(a.real, "legacy_frames_2026-10-28.txt")   # v1 root: remap list; v2 root (converted on disk): no file -> no remap
    legacy = set(l.strip() for l in open(a.legacy_remap) if l.strip()) if a.legacy_remap and os.path.exists(a.legacy_remap) else set(); random.seed(a.seed)
    status = json.load(open(os.path.join(a.real, "status.json"))) if os.path.exists(os.path.join(a.real, "status.json")) else {}
    state_of = {r["snapshot"]: r["state"] for r in csv.DictReader(open(a.graded))} if os.path.exists(a.graded) else {}
    states = sorted(set(state_of.values()), key=lambda s: int(s) if s.isdigit() else 0); val_states = set(states[::a.val_live_every])
    if os.path.isdir(a.out): shutil.rmtree(a.out)
    for s in ("train", "val"):
        os.makedirs(os.path.join(a.out, "images", s)); os.makedirs(os.path.join(a.out, "labels", s))
    n = collections.Counter(); boxes = collections.Counter(); skipped = collections.Counter()
    for lab_path in sorted(glob.glob(os.path.join(a.real, "labels", "*.txt"))):
        stem = os.path.basename(lab_path)[:-4]
        if status.get(stem) not in (("done", "auto") if a.include_auto else ("done",)): skipped["not_done"] += 1; continue
        img_p = ([p for p in glob.glob(os.path.join(a.real, "images", stem + ".*"))] or [None])[0]
        if not img_p: skipped["no_image"] += 1; continue
        img = cv2.imread(img_p); H, W = img.shape[:2]; lab = island_map_for(stem, a.real)
        if lab is None: skipped["no_island_map"] += 1; continue
        if lab.shape[:2] != (H, W): lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
        gt = []
        for l in open(lab_path):
            p = l.split()
            if len(p) >= 5: gt.append((int(p[0]), float(p[1]) * W, float(p[2]) * H, float(p[3]) * W, float(p[4]) * H))
        if stem.startswith("fx"): split = "val" if re.match(rf"fx{a.val_fx}_", stem) else "train"
        elif stem.startswith("live_"): m = re.match(r"live_(\d+_\d+)_", stem); split = "val" if (m and state_of.get(m.group(1)) in val_states) else "train"
        else: split = "val" if stem.startswith(a.val_lightbox) else "train"
        for k in [int(v) for v in np.unique(lab) if v != 0]:
            mk = (lab == k).astype(np.uint8); area = int(mk.sum())
            if area < a.min_area or area > a.max_frac * H * W: continue
            dil = cv2.dilate(mk, np.ones((2 * a.rim + 1, 2 * a.rim + 1), np.uint8))
            ys, xs = np.where(mk); x0, x1 = max(0, xs.min() - a.pad), min(W, xs.max() + a.pad + 1); y0, y1 = max(0, ys.min() - a.pad), min(H, ys.max() + a.pad + 1)
            crop = img[y0:y1, x0:x1].copy(); crop[dil[y0:y1, x0:x1] == 0] = 0; cw, ch = x1 - x0, y1 - y0; lines = []
            for c, cx, cy, bw, bh in gt:
                if legacy and stem in legacy: c = {3: 6}.get(int(c), int(c)); c = -1 if int(c) == 2 else c   # 2026-10-28 convention remap: 3 -> hinge, gaps dropped (see --legacy-remap)
                if c == -1 or (a.drop_gap and int(c) == 2): continue   # H9: shank_gap dropped from training; label files untouched
                if not (0 <= int(cy) < H and 0 <= int(cx) < W) or dil[int(cy), int(cx)] == 0: continue
                X0, Y0, X1, Y1 = max(0, cx - bw / 2 - x0), max(0, cy - bh / 2 - y0), min(cw - 1, cx + bw / 2 - x0), min(ch - 1, cy + bh / 2 - y0)
                if X1 - X0 < 3 or Y1 - Y0 < 3: continue
                lines.append(f"{c} {((X0 + X1) / 2) / cw:.6f} {((Y0 + Y1) / 2) / ch:.6f} {(X1 - X0) / cw:.6f} {(Y1 - Y0) / ch:.6f}"); boxes[c] += 1
            if not lines: continue
            if a.canonical:
                crop, lines = canonicalise(crop, dil[y0:y1, x0:x1], mk[y0:y1, x0:x1], lines)
                if not lines: continue
            out_stem = f"{stem}_i{k}"
            cv2.imwrite(os.path.join(a.out, "images", split, out_stem + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            open(os.path.join(a.out, "labels", split, out_stem + ".txt"), "w").write("\n".join(lines) + "\n")
            n[(stem.split("_")[0][:4] if not stem.startswith("fx") else "fx", split)] += 1
    if a.synth_dir and a.synth_max:
        pool = sorted(glob.glob(os.path.join(a.synth_dir, "*.jpg"))); random.shuffle(pool)
        for ip in pool[: a.synth_max]:
            lp = ip.replace("/images/", "/labels/")[:-4] + ".txt"
            if not os.path.exists(lp): continue
            shutil.copy(os.path.realpath(ip), os.path.join(a.out, "images", "train", "synth_" + os.path.basename(ip))); shutil.copy(lp, os.path.join(a.out, "labels", "train", "synth_" + os.path.basename(ip)[:-4] + ".txt")); n[("synth", "train")] += 1
    with open(os.path.join(a.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(a.out)}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, c in enumerate([l.strip() for l in open(os.path.join(a.real, "classes.txt")) if l.strip()]): f.write(f"  {i}: {c}\n")
    print("crops per (source, split):", dict(sorted(n.items()))); print("boxes per class id:", dict(sorted(boxes.items()))); print("skipped:", dict(skipped))

if __name__ == "__main__":
    main()
