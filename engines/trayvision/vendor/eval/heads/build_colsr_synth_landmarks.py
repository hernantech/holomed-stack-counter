r"""build_colsr_synth_landmarks.py — Alex's colsr_stackgen c2k renders -> landmark boxes (our 6 classes) + island crops at the lm_v2b unit.
Runs on the TOWER (data lives there). Per sample (meta.json + rgb.png + ids map + amodal masks):
  scale filter   px/mm = f_px / camera height within [--pxmm-lo, --pxmm-hi] (rig = 2.53 at 1080p)
  per instrument amodal mask -> PCA axis; RING END = the end whose across-axis width is larger (rings are wide, jaws are narrow)
    tip            : the far 12 % of the tool at the jaw end, VISIBLE pixels only (ids map == this instance); skipped when hidden
    ring_metal     : pose 'edge'  -> visible ring-region bbox (the rim arc)
    ring_hole      : pose 'flat'  -> background holes inside the ring region's convex hull (one box per hole, visible only)
    shank_profile  : visible pixels in the 30-70 % band along the axis (one box per tool)
    boxlock / shank_gap : not derived (v1)
  island crops   : connected components of the ids map (dilated 9 px) -> bbox + pad 48, black outside the island dilated 12 px
Output: <out>/images/*.jpg, <out>/labels/*.txt (YOLO, classes = landmark_real_v1/classes.txt order), <out>/manifest.csv, review sheet.
usage: python build_colsr_synth_landmarks.py <shard_dir> <out_dir> [--pxmm-lo 2.0 --pxmm-hi 3.3] [--max-samples N] [--sheet 24]
"""
import argparse, csv, glob, json, math, os, random, sys
import cv2, numpy as np

CLASSES = ["ring_metal", "ring_hole", "shank_gap", "shank_profile", "boxlock", "tip", "hinge"]
C = {n: i for i, n in enumerate(CLASSES)}

def pca_axis(mask):
    ys, xs = np.where(mask > 0); pts = np.stack([xs, ys], 1).astype(np.float32); c = pts.mean(0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False); ax = vt[0]; t = (pts - c) @ ax; w = (pts - c) @ vt[1]
    return pts, c, ax, vt[1], t, w

def band_width(t, w, lo, hi):
    s = (t >= lo) & (t <= hi); return float(w[s].max() - w[s].min()) if s.sum() > 5 else 0.0

def bbox(pts):
    x0, y0 = pts.min(0); x1, y1 = pts.max(0); return [float(x0), float(y0), float(x1 + 1), float(y1 + 1)]

def derive(amodal, visible, pose):
    """amodal, visible: uint8 masks of ONE instrument. returns list of (cls, [x0,y0,x1,y1]) in frame px."""
    if amodal.sum() < 200: return []
    pts, c, ax, acr, t, w = pca_axis(amodal); L = t.max() - t.min(); t0, t1 = t.min(), t.max()
    # ring end = wider end (rings), jaw end = narrower
    w_lo, w_hi = band_width(t, w, t0, t0 + 0.2 * L), band_width(t, w, t1 - 0.2 * L, t1)
    ring_at_hi = w_hi >= w_lo
    tip_sel = (t >= t1 - 0.12 * L) if not ring_at_hi else (t <= t0 + 0.12 * L)
    ring_sel = (t >= t1 - 0.22 * L) if ring_at_hi else (t <= t0 + 0.22 * L)
    mid_sel = (t >= t0 + 0.30 * L) & (t <= t0 + 0.70 * L)
    out = []
    vis_pts = {tuple(p) for p in np.argwhere(visible > 0)[:, ::-1]} if visible.sum() < 200000 else None
    def visible_subset(sel):
        P = pts[sel].astype(int)
        if len(P) == 0: return P
        v = visible[P[:, 1], P[:, 0]] > 0; return P[v]
    tp = visible_subset(tip_sel)
    if len(tp) >= 0.35 * tip_sel.sum() and len(tp) > 15: out.append(("tip", bbox(tp)))
    sh = visible_subset(mid_sel)
    if len(sh) >= 0.3 * mid_sel.sum() and len(sh) > 30: out.append(("shank_profile", bbox(sh)))
    rp = visible_subset(ring_sel)
    if len(rp) > 30:
        if pose == "edge":
            out.append(("ring_metal", bbox(rp)))
        else:
            # holes: background inside the hull of the ring region, visible-only region
            hull = cv2.convexHull(rp.reshape(-1, 1, 2).astype(np.int32)); hm = np.zeros_like(amodal); cv2.fillConvexPoly(hm, hull, 1)
            holes = (hm > 0) & (amodal == 0); n, lab, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8))
            for k in range(1, n):
                if st[k, cv2.CC_STAT_AREA] < 40: continue
                x, y, ww, hh = st[k, 0], st[k, 1], st[k, 2], st[k, 3]
                # a hole must be enclosed: its bbox strictly inside the ring bbox
                rx0, ry0, rx1, ry1 = bbox(rp)
                if x > rx0 and y > ry0 and x + ww < rx1 and y + hh < ry1: out.append(("ring_hole", [float(x), float(y), float(x + ww), float(y + hh)]))
    return out

# ---- v2 (2026-10-28): boxes to SEAN'S HAND DEFINITION, measured on his 29 hand frames (median box side as a multiple of the ring_metal
# box side = the tool's ring width u): tip 1.34u (whole jaw region), ring_hole 1.45u (whole ring eye), shank_profile 1.26u (one box per
# tool, mid-shank), boxlock 0.55u (at the pivot, ~0.38 L from the ring end), ring_metal 1.00u (on-edge rim). v1 boxed the far 12 % of visible
# pixels for a tip (5x too small in area) and the enclosed background blob for a hole (4x too small) — the cross-fire test showed the synth
# model finds the right PLACES on real crops, so the box definition was the transfer failure. Visible-only: a landmark is skipped when
# < 35 % of its region is visible. shank_gap is not derived (dropped class, see H9).
HAND = {"tip": 1.34, "ring_hole": 1.45, "shank_profile": 1.26, "boxlock": 0.55, "ring_metal": 1.00, "hinge": 0.55}

def _sq(cx, cy, side, H, W):
    h = side / 2; return [float(max(0, cx - h)), float(max(0, cy - h)), float(min(W, cx + h)), float(min(H, cy + h))]

def derive_v2(amodal, visible, pose):
    if amodal.sum() < 200: return []
    H, W = amodal.shape; pts, c, ax, acr, t, w = pca_axis(amodal); L = t.max() - t.min(); t0, t1 = t.min(), t.max()
    w_lo, w_hi = band_width(t, w, t0, t0 + 0.2 * L), band_width(t, w, t1 - 0.2 * L, t1)
    ring_at_hi = w_hi >= w_lo; u = max(w_hi if ring_at_hi else w_lo, 8.0)          # ring-end width in px
    if pose != "edge": u = u / 2.0                                                  # flat: the ring end spans BOTH rings; the unit is one ring
    u = min(u, 0.30 * L)                                                           # guard: a ring is never wider than ~30 % of the tool
    sgn = -1.0 if ring_at_hi else 1.0                                              # +ax points from the ring end toward the jaw
    def along(frac):                                                               # point on the axis at frac of L from the RING end
        tr = (t1 if ring_at_hi else t0) + sgn * frac * L; return c + ax * tr
    def vis_frac(sel):
        P = pts[sel].astype(int); return 0.0 if len(P) == 0 else float((visible[P[:, 1], P[:, 0]] > 0).mean())
    out = []
    # tip: the visible extreme at the jaw end, box 1.34u centred a little inside the extreme
    jaw_sel = (t <= t0 + 0.12 * L) if ring_at_hi else (t >= t1 - 0.12 * L)
    if vis_frac(jaw_sel) >= 0.35:
        P = pts[jaw_sel]; ext = P[np.argmin(P @ ax)] if ring_at_hi else P[np.argmax(P @ ax)]
        inward = (c - ext) / (np.linalg.norm(c - ext) + 1e-9); cen = ext + inward * 0.4 * HAND["tip"] * u   # box sits on the jaw, extreme near its outer edge
        out.append(("tip", _sq(cen[0], cen[1], HAND["tip"] * u, H, W)))
    # shank: one box per tool at 0.55 L from the ring end
    lo_, hi_ = ((t1 - 0.65 * L, t1 - 0.45 * L) if ring_at_hi else (t0 + 0.45 * L, t0 + 0.65 * L)); mid_sel = (t >= lo_) & (t <= hi_)
    if vis_frac(mid_sel) >= 0.35:
        cen = along(0.55); out.append(("shank_profile", _sq(cen[0], cen[1], HAND["shank_profile"] * u, H, W)))
    # boxlock: the pivot, 0.38 L from the ring end
    lo_, hi_ = ((t1 - 0.44 * L, t1 - 0.32 * L) if ring_at_hi else (t0 + 0.32 * L, t0 + 0.44 * L)); bl_sel = (t >= lo_) & (t <= hi_)
    if vis_frac(bl_sel) >= 0.35:
        cen = along(0.38); out.append(("boxlock", _sq(cen[0], cen[1], HAND["boxlock"] * u, H, W)))
    # hinge (2026-10-28, class 6): where the two shank lines converge just before the jaw = the narrowest across-width in the 0.65-0.88 L band
    lo_, hi_ = ((t1 - 0.88 * L, t1 - 0.65 * L) if ring_at_hi else (t0 + 0.65 * L, t0 + 0.88 * L)); hs = (t >= lo_) & (t <= hi_)
    if hs.sum() > 20 and vis_frac(hs) >= 0.35:
        tb = t[hs]; wb = w[hs]; bins = np.linspace(tb.min(), tb.max(), 12); widths = [np.ptp(wb[(tb >= bins[i]) & (tb < bins[i + 1])]) if ((tb >= bins[i]) & (tb < bins[i + 1])).sum() > 3 else np.inf for i in range(11)]
        k_ = int(np.argmin(widths)); tm = 0.5 * (bins[k_] + bins[k_ + 1]); cen = c + ax * tm; out.append(("hinge", _sq(cen[0], cen[1], HAND["hinge"] * u, H, W)))
    # ring end: edge pose -> one ring_metal box on the rim; flat pose -> one ring_hole box per enclosed hole (or the ring region if the hole is hidden)
    ring_sel = (t >= t1 - 0.22 * L) if ring_at_hi else (t <= t0 + 0.22 * L)
    if vis_frac(ring_sel) >= 0.35:
        if pose == "edge":
            cen = along(0.10); out.append(("ring_metal", _sq(cen[0], cen[1], HAND["ring_metal"] * u, H, W)))
        else:
            rp = pts[ring_sel].astype(np.int32); hull = cv2.convexHull(rp.reshape(-1, 1, 2)); hm = np.zeros_like(amodal); cv2.fillConvexPoly(hm, hull, 1)
            holes = (hm > 0) & (amodal == 0); n, lab, st, cents = cv2.connectedComponentsWithStats(holes.astype(np.uint8)); got = 0
            for k in range(1, n):
                if st[k, cv2.CC_STAT_AREA] < 40: continue
                x, y, ww, hh = st[k, 0], st[k, 1], st[k, 2], st[k, 3]; rx0, ry0, rx1, ry1 = bbox(rp)
                if x > rx0 and y > ry0 and x + ww < rx1 and y + hh < ry1:
                    out.append(("ring_hole", _sq(cents[k][0], cents[k][1], HAND["ring_hole"] * u, H, W))); got += 1
            if got == 0:
                cen = along(0.10); out.append(("ring_hole", _sq(cen[0], cen[1], HAND["ring_hole"] * u, H, W)))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("shard"); ap.add_argument("out"); ap.add_argument("--spec", choices=("v1", "hand"), default="v1", help="box definition: v1 (far-12%% tip etc.) or hand (Sean's box sizes, 2026-10-28)"); ap.add_argument("--pxmm-lo", type=float, default=2.0); ap.add_argument("--pxmm-hi", type=float, default=3.3)
    ap.add_argument("--max-samples", type=int, default=0); ap.add_argument("--sheet", type=int, default=24); ap.add_argument("--pad", type=int, default=48); ap.add_argument("--rim", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); os.makedirs(os.path.join(a.out, "images"), exist_ok=True); os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    metas = sorted(glob.glob(os.path.join(a.shard, "*", "*", "meta.json"))); random.Random(a.seed).shuffle(metas)
    rows = []; sheet = []; kept = 0; skipped = {"scale": 0, "noisl": 0}
    for mp in metas:
        if a.max_samples and kept >= a.max_samples: break
        d = os.path.dirname(mp); m = json.load(open(mp)); r = m["recipe"]
        h = m["camera"]["location"][2] - m["scene"]["sheet"]["z_top"]; f_px = 960 / math.tan(math.radians(r["camera"]["hfov_deg"] / 2)); pxmm = f_px / (h * 1000)
        if not (a.pxmm_lo <= pxmm <= a.pxmm_hi): skipped["scale"] += 1; continue
        rgb = cv2.imread(os.path.join(d, "rgb.png"), cv2.IMREAD_COLOR); ids = cv2.imread(os.path.join(d, "render_00_ids_raw16.png"), cv2.IMREAD_UNCHANGED)
        if rgb is None or ids is None: continue
        ids = ids[..., 0] if ids.ndim == 3 else ids; H, W = ids.shape
        inst = m["instances"]; am_dir = os.path.join(d, m["files"]["amodal_dir"])
        # id value per instance: the ids map encodes instance_id; verify by matching amodal mask majority
        boxes = []
        for i, it in enumerate(inst, 1):
            ap_ = os.path.join(am_dir, f"{i:03d}_raw16.png")
            if not os.path.exists(ap_): continue
            am = cv2.imread(ap_, cv2.IMREAD_UNCHANGED); am = (am[..., 0] if am.ndim == 3 else am) > 0
            vals = ids[am]; vals = vals[vals > 0]
            if len(vals) == 0: continue
            iid = int(np.bincount(vals).argmax()); vis = (ids == iid) & am
            for cls, b in (derive_v2 if a.spec == "hand" else derive)(am.astype(np.uint8), vis.astype(np.uint8), it.get("pose", "edge")): boxes.append((C[cls], b))
        if not boxes: continue
        metal = (ids > 0).astype(np.uint8); n, lab = cv2.connectedComponents(cv2.dilate(metal, np.ones((9, 9), np.uint8)))
        got = 0
        for k in range(1, n):
            mk = (lab == k) & (metal > 0)
            if mk.sum() < 3000: continue
            ys, xs = np.where(mk); x0, y0, x1, y1 = max(0, xs.min() - a.pad), max(0, ys.min() - a.pad), min(W, xs.max() + a.pad), min(H, ys.max() + a.pad)
            crop = rgb[y0:y1, x0:x1].copy(); dil = cv2.dilate(mk[y0:y1, x0:x1].astype(np.uint8), np.ones((2 * a.rim + 1,) * 2, np.uint8)); crop[dil == 0] = 0
            cw, ch = x1 - x0, y1 - y0; lines = []; draw = crop.copy()
            for cls, (bx0, by0, bx1, by1) in boxes:
                cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
                if not (x0 <= cx < x1 and y0 <= cy < y1) or not mk[min(H - 1, int(cy)), min(W - 1, int(cx))] and not dil[min(ch - 1, int(cy - y0)), min(cw - 1, int(cx - x0))]: continue
                lines.append(f"{cls} {(cx - x0) / cw:.6f} {(cy - y0) / ch:.6f} {(bx1 - bx0) / cw:.6f} {(by1 - by0) / ch:.6f}")
                cv2.rectangle(draw, (int(bx0 - x0), int(by0 - y0)), (int(bx1 - x0), int(by1 - y0)), [(255, 200, 0), (0, 120, 255), (0, 200, 200), (0, 220, 0), (200, 0, 255), (0, 0, 255)][cls], 2)
            if len(lines) < 2: continue
            stem = f"{m['sample_id']}_i{k}"; cv2.imwrite(os.path.join(a.out, "images", stem + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            open(os.path.join(a.out, "labels", stem + ".txt"), "w").write("\n".join(lines) + "\n"); got += 1
            rows.append(dict(stem=stem, sample=m["sample_id"], family=r["family"], align=r["align"], n_forceps=m["n_forceps"], pxmm=round(pxmm, 2), elev=round(r["camera"]["elev_deg"], 1), boxes=len(lines)))
            if len(sheet) < a.sheet: s = 520 / max(draw.shape[:2]); sheet.append((stem, cv2.resize(draw, None, fx=s, fy=s)))
        if got: kept += 1
        else: skipped["noisl"] += 1
    with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if sheet:
        tiles = []
        for stem, im in sheet:
            t = np.zeros((560, 520, 3), np.uint8); t[40:40 + im.shape[0], :im.shape[1]] = im; cv2.putText(t, stem, (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1); tiles.append(t)
        cols = 4; rws = (len(tiles) + cols - 1) // cols; S = np.zeros((rws * 560, cols * 520, 3), np.uint8)
        for i, t in enumerate(tiles): rr, cc = divmod(i, cols); S[rr * 560:(rr + 1) * 560, cc * 520:(cc + 1) * 520] = t
        cv2.imwrite(os.path.join(a.out, "review_sheet.jpg"), S, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cls_counts = {}
    for lp in glob.glob(os.path.join(a.out, "labels", "*.txt")):
        for l in open(lp): cls_counts[CLASSES[int(l.split()[0])]] = cls_counts.get(CLASSES[int(l.split()[0])], 0) + 1
    print(f"samples kept {kept}  crops {len(rows)}  skipped {skipped}  boxes per class {cls_counts}")

if __name__ == "__main__":
    main()
