"""cutpaste_landmarks.py — H59 (2026-10-30): landmark boxes for the copy-paste synth, as a WRAPPER around the existing generator
(Synth/local/cutpaste_synth.py, lib Synth/local/cutpaste/lib_v5 — both untouched).

  label   : pseudo-label every usable cutout ONCE (lm_v4c_r2_s2 YOLO + the H45 CoLSR hinge head), at RIG scale on a real rig towel,
            on the same island-crop recipe the detector trains on (pad 48, black outside the island dilated 12 px). Writes
            <root>/images + labels (YOLO, crop coords, label-app format = Sean's audit), <root>/meta.json (crop<->cutout transform,
            per-class counts, `qualifies` flag). Self-consistency = exactly 1 hinge (YOLO, with a CoLSR hinge centre inside it),
            exactly 1 tip, <= 1 boxlock, rings (ring_metal) 1-2 or holes (ring_hole) 1-2, exactly 1 shank, every box conf >= 0.35.
  compose : run cutpaste_synth.main() with the lib filtered to qualifying cutouts and a few monkeypatches that RECORD each paste
            (cutout id, rotation, final tile size, offset). Each cutout's landmark boxes are rasterised in cutout coords, put through
            the SAME PIL rotate/resize as the tile, placed at the offset, and kept only where >= 40 % of the box stays visible
            (metal classes: box ∩ this tool's visible pixels; ring_hole: box minus later tools). Box = AABB of the visible part.
            Writes <out>/landmarks/NNNNN.txt (YOLO, full scene coords, after the generator's output scale).
  crops   : scene islands (union of visible tools, from _masks) → canonical island crops exactly like build_lm_v2b_dataset
            (pad 48, rim 12, canonicalise) with the propagated boxes → <set>/images/train + labels/train.
The cutout library is 3.575 px/mm (Mayo GoPro 4K); the rig is ~2.53 px/mm at 1920x1080. compose builds the scene on rig
backgrounds upscaled by 3.575/2.53 and writes it back at scale 2.53/3.575, so tools land at rig scale."""
import argparse, glob, json, math, os, random, re, subprocess, sys
import numpy as np, cv2
HEADS = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HEADS, "..", ".."))
SYNTH = os.path.join(PROJ, "Synth", "local")
LIB = os.path.join(SYNTH, "cutpaste", "lib_v5")
LIB_PXMM, RIG_PXMM = 3.575, 2.53
S_RIG = RIG_PXMM / LIB_PXMM
NAMES = ["ring_metal", "ring_hole", "shank_gap", "shank", "boxlock", "tip", "hinge"]
APP_PY = "/Applications/HolomedStackCounter.app/Contents/Resources/python/bin/python3"
HINGE_DELTA = os.path.join(HEADS, "results/h45_colsr_single_2026-10-29/deltas/hinge_delta_e11.pth")
YOLO_W = os.path.join(HEADS, "results/lm_v4c_r2_s2/best.pt")


def usable_cutouts():
    L = json.load(open(os.path.join(LIB, "lib.json")))
    return [e for e in L if e["family"] == "clamps" and not e.get("exclude") and e.get("geom") != "polygon"]


def island_crop(img, mk, pad=48, rim=12):
    dil = cv2.dilate(mk.astype(np.uint8), np.ones((2 * rim + 1, 2 * rim + 1), np.uint8)); ys, xs = np.where(mk)
    H, W = mk.shape; x0, x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1); y0, y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
    crop = img[y0:y1, x0:x1].copy(); crop[dil[y0:y1, x0:x1] == 0] = 0
    return crop, dil[y0:y1, x0:x1], (x0, y0)


class Hinge:
    def __init__(self, thr=0.40):
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="4")
        self.p = subprocess.Popen([APP_PY, os.path.join(HEADS, "hinge_server.py"), "--delta", HINGE_DELTA, "--thr", str(thr), "--device", "cpu"],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1, env=env)
        while True:                                       # wait for the server's ready line (first JSON-free line or 'ready')
            line = self.p.stdout.readline()
            if not line or "ready" in line.lower(): break
    def __call__(self, path):
        self.p.stdin.write(path + "\n"); self.p.stdin.flush()
        while True:
            line = self.p.stdout.readline()
            if not line: return []
            line = line.strip()
            if line.startswith("{"):
                return json.loads(line).get("boxes", [])
    def close(self):
        try: self.p.stdin.close(); self.p.wait(10)
        except Exception: self.p.kill()


def cmd_label(a):
    from ultralytics import YOLO
    import torch; torch.set_num_threads(4)
    root = a.root; os.makedirs(os.path.join(root, "images"), exist_ok=True); os.makedirs(os.path.join(root, "labels"), exist_ok=True)
    open(os.path.join(root, "classes.txt"), "w").write("\n".join(NAMES) + "\n")
    bg_full = cv2.imread(a.bg); model = YOLO(YOLO_W); hinge = Hinge(0.40); meta = {}
    for e in usable_cutouts():
        rgba = cv2.imread(os.path.join(LIB, e["file"]), cv2.IMREAD_UNCHANGED)
        h0, w0 = rgba.shape[:2]; w1, h1 = max(1, int(round(w0 * S_RIG))), max(1, int(round(h0 * S_RIG)))
        sm = cv2.resize(rgba, (w1, h1), interpolation=cv2.INTER_AREA); al = sm[..., 3].astype(np.float32) / 255.0
        PADC = 80; Hc, Wc = h1 + 2 * PADC, w1 + 2 * PADC
        bx, by = int(a.bg_xy[0] * bg_full.shape[1]), int(a.bg_xy[1] * bg_full.shape[0])
        canvas = bg_full[by:by + Hc, bx:bx + Wc].copy()
        if canvas.shape[:2] != (Hc, Wc): canvas = cv2.resize(bg_full, (Wc, Hc))
        roi = canvas[PADC:PADC + h1, PADC:PADC + w1].astype(np.float32)
        canvas[PADC:PADC + h1, PADC:PADC + w1] = (roi * (1 - al[..., None]) + sm[..., :3].astype(np.float32) * al[..., None]).astype(np.uint8)
        mk = np.zeros((Hc, Wc), np.uint8); mk[PADC:PADC + h1, PADC:PADC + w1] = (sm[..., 3] > 128)
        crop, dil, (cx0, cy0) = island_crop(canvas, mk)
        stem = f"cut_{e['id']:05d}"; ip = os.path.join(root, "images", stem + ".jpg"); cv2.imwrite(ip, crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        ch, cw = crop.shape[:2]
        r = model.predict(crop, imgsz=1024, conf=0.25, device="cpu", verbose=False)[0]
        boxes = [(int(c), [float(v) for v in b], float(cf)) for b, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
        hb = hinge(ip)
        cnt = {n: sum(1 for c, _, _ in boxes if c == i) for i, n in enumerate(NAMES)}
        yh = [b for c, b, _ in boxes if c == 6]
        agree = len(yh) == 1 and any(yh[0][0] <= (h[0] + h[2]) / 2 <= yh[0][2] and yh[0][1] <= (h[1] + h[3]) / 2 <= yh[0][3] for h in hb)
        conf_ok = all(cf >= 0.35 for _, _, cf in boxes)
        q = (cnt["hinge"] == 1 and agree and cnt["tip"] == 1 and cnt["boxlock"] <= 1 and (1 <= cnt["ring_metal"] <= 2 or 1 <= cnt["ring_hole"] <= 2)
             and cnt["shank"] == 1 and conf_ok)
        lines = [f"{c} {((b[0] + b[2]) / 2) / cw:.6f} {((b[1] + b[3]) / 2) / ch:.6f} {(b[2] - b[0]) / cw:.6f} {(b[3] - b[1]) / ch:.6f}" for c, b, _ in boxes]
        open(os.path.join(root, "labels", stem + ".txt"), "w").write("\n".join(lines) + ("\n" if lines else ""))
        # crop px -> cutout px: x_cut = (x_crop + cx0 - PADC) / S_RIG
        meta[stem] = dict(cut=e["id"], file=e["file"], tnum=e.get("tnum"), L_mm=e["L_mm"], counts=cnt, colsr_hinges=len(hb), hinge_agree=agree,
                          min_conf=round(min([cf for _, _, cf in boxes] or [0]), 3), qualifies=bool(q), crop_off=[int(cx0 - PADC), int(cy0 - PADC)], scale=S_RIG,
                          crop_wh=[cw, ch], cut_wh=[w0, h0])
        print(stem, cnt, "colsr", len(hb), "agree", agree, "Q" if q else "-", flush=True)
    hinge.close(); json.dump(meta, open(os.path.join(root, "meta.json"), "w"), indent=1)
    st = {k: ("auto") for k in meta}; json.dump(st, open(os.path.join(root, "status.json"), "w"))
    pri = sorted(meta, key=lambda k: (not meta[k]["qualifies"], k)); open(os.path.join(root, "priority.txt"), "w").write("\n".join(pri) + "\n")
    print("cutouts", len(meta), "qualify", sum(m["qualifies"] for m in meta.values()))


def cut_boxes(root, stem, meta):
    """boxes of one cutout in CUTOUT pixel coords (from the audit crop labels, which Sean may have corrected)."""
    m = meta[stem]; cw, ch = m["crop_wh"]; ox, oy = m["crop_off"]; s = m["scale"]; out = []
    lp = os.path.join(root, "labels", stem + ".txt")
    for l in open(lp):
        p = l.split()
        if len(p) < 5: continue
        c, x, y, w, h = int(p[0]), float(p[1]) * cw, float(p[2]) * ch, float(p[3]) * cw, float(p[4]) * ch
        out.append((c, [(x - w / 2 + ox) / s, (y - h / 2 + oy) / s, (x + w / 2 + ox) / s, (y + h / 2 + oy) / s]))
    return out


def cmd_compose(a):
    from PIL import Image, ImageEnhance
    sys.path.insert(0, SYNTH)
    import cutpaste_synth as CS
    meta = json.load(open(os.path.join(a.root, "meta.json")))
    keep = {m["cut"]: k for k, m in meta.items() if m["qualifies"] or (a.include_audited and os.path.exists(os.path.join(a.root, "status.json")) and json.load(open(os.path.join(a.root, "status.json"))).get(k) == "done")}
    # filtered lib dir (symlinks; generator code untouched)
    flib = os.path.join(a.out, "_lib"); os.makedirs(flib, exist_ok=True)
    L = [e for e in json.load(open(os.path.join(LIB, "lib.json"))) if e["id"] in keep]
    for e in L:
        d = os.path.join(flib, e["file"])
        if not os.path.exists(d): os.symlink(os.path.join(LIB, e["file"]), d)
    json.dump(L, open(os.path.join(flib, "lib.json"), "w"))
    BOX = {e["id"]: cut_boxes(a.root, keep[e["id"]], meta) for e in L}
    REC = []                                       # one entry per labelled paste, in paste order
    orig_oriented = CS.Cut.oriented
    def oriented(self, yaw_deg, flip_rings):
        rot = yaw_deg - self.e["yaw_deg"]
        if (self.heavy_sign < 0) ^ flip_rings: rot += 180.0
        t = orig_oriented(self, yaw_deg, flip_rings); t._h59 = dict(cut=self.e["id"], rot=rot, src=self.im.size, rotsize=t.size); return t
    CS.Cut.oriented = oriented
    orig_resize = Image.Image.resize
    def resize(self, *ar, **kw):
        r = orig_resize(self, *ar, **kw)
        if hasattr(self, "_h59"): r._h59 = self._h59
        return r
    Image.Image.resize = resize
    orig_enh = ImageEnhance.Brightness.enhance
    def enhance(self, f):
        r = orig_enh(self, f)
        if hasattr(self.image, "_h59"): r._h59 = self.image._h59
        return r
    ImageEnhance.Brightness.enhance = enhance
    orig_paste = Image.Image.paste
    def paste(self, im, box=None, mask=None):
        if mask is not None and hasattr(mask, "_h59") and box is not None:
            REC.append(dict(mask._h59, ox=int(box[0]), oy=int(box[1]), size=mask.size))
        return orig_paste(self, im, box, mask)
    Image.Image.paste = paste
    argv = ["cutpaste_synth.py", "--lib", flib, "--out", a.out, "--n", str(a.n), "--seed", str(a.seed), "--pxmm", str(LIB_PXMM), "--scale", f"{S_RIG:.6f}",
            "--roi", a.roi, "--pile-boost", str(a.pile_boost)]
    for g in a.bg: argv += ["--bg", g]
    sys.argv = argv; CS.main()
    Image.Image.paste = orig_paste; Image.Image.resize = orig_resize; ImageEnhance.Brightness.enhance = orig_enh; CS.Cut.oriented = orig_oriented
    # ---- attach landmark boxes scene by scene (pastes are recorded in the same order the generator appends instances)
    os.makedirs(os.path.join(a.out, "landmarks"), exist_ok=True); ri = 0; stats = dict(kept=0, dropped=0)
    for sp in sorted(glob.glob(os.path.join(a.out, "scenes", "*.json"))):
        sc = json.load(open(sp)); W, H = sc["size"]; s = sc["scale"]; stem = os.path.basename(sp)[:-5]
        ids = np.array(Image.open(os.path.join(a.out, "_masks", stem + ".png")))           # visible instance ids at output scale
        Ho, Wo = ids.shape; lines = []
        for inst in sc["instances"]:
            r = REC[ri]; ri += 1
            assert r["cut"] == inst["cut"], (stem, r["cut"], inst["cut"])
            for c, (x0, y0, x1, y1) in BOX.get(inst["cut"], []):
                # rasterise the box in cutout coords, push it through the same rotate/resize as the tile, place at the offset
                bm = np.zeros((r["src"][1], r["src"][0]), np.uint8); cv2.rectangle(bm, (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1))), 255, -1)
                bi = Image.fromarray(bm).rotate(-r["rot"], expand=True, resample=Image.NEAREST)
                if bi.size != r["size"]: bi = orig_resize(bi, r["size"], Image.NEAREST)
                full = np.zeros((H, W), np.uint8); bw, bh = bi.size; ox, oy = r["ox"], r["oy"]
                xa, ya, xb, yb = max(ox, 0), max(oy, 0), min(ox + bw, W), min(oy + bh, H)
                if xb <= xa or yb <= ya: continue
                full[ya:yb, xa:xb] = np.array(bi)[ya - oy:yb - oy, xa - ox:xb - ox]
                fo = cv2.resize(full, (Wo, Ho), interpolation=cv2.INTER_NEAREST) > 0
                z = inst["z"]
                if c == 1:      # negative space: hidden only where a LATER (higher z) tool covers it
                    tot = fo.sum(); vis = fo & ~(ids > z)
                else:           # metal: the part of the box on this tool that is still visible
                    tot = (fo & ((ids == z) | (ids > z))).sum(); vis = fo & (ids == z)
                if tot == 0 or vis.sum() / tot < 0.40: stats["dropped"] += 1; continue
                ys, xs = np.nonzero(vis); X0, Y0, X1, Y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                if c == 1: ys, xs = np.nonzero(fo & ~(ids > z)); X0, Y0, X1, Y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                if X1 - X0 < 3 or Y1 - Y0 < 3: stats["dropped"] += 1; continue
                lines.append(f"{c} {((X0 + X1) / 2) / Wo:.6f} {((Y0 + Y1) / 2) / Ho:.6f} {(X1 - X0) / Wo:.6f} {(Y1 - Y0) / Ho:.6f}"); stats["kept"] += 1
        open(os.path.join(a.out, "landmarks", stem + ".txt"), "w").write("\n".join(lines) + ("\n" if lines else ""))
    assert ri == len(REC), (ri, len(REC))
    print("landmark boxes kept", stats["kept"], "dropped (< 40 % visible)", stats["dropped"])


def cmd_crops(a):
    from PIL import Image
    from build_lm_v2b_dataset import canonicalise
    from scipy import ndimage
    for s in ("images/train", "labels/train"): os.makedirs(os.path.join(a.set, s), exist_ok=True)
    n = 0
    for ip in sorted(glob.glob(os.path.join(a.out, "images", "*.jpg"))):
        stem = os.path.basename(ip)[:-4]; img = cv2.imread(ip); H, W = img.shape[:2]
        ids = np.array(Image.open(os.path.join(a.out, "_masks", stem + ".png")))
        if ids.shape != (H, W): ids = cv2.resize(ids, (W, H), interpolation=cv2.INTER_NEAREST)
        gt = []
        lp = os.path.join(a.out, "landmarks", stem + ".txt")
        for l in open(lp):
            p = l.split()
            if len(p) >= 5: gt.append((int(p[0]), float(p[1]) * W, float(p[2]) * H, float(p[3]) * W, float(p[4]) * H))
        lab, nb = ndimage.label(cv2.dilate((ids > 0).astype(np.uint8), np.ones((3, 3), np.uint8)))
        for k in range(1, nb + 1):
            mk = (lab == k) & (ids > 0)
            if mk.sum() < 1500 or mk.sum() > 0.2 * H * W: continue
            crop, dil, (x0, y0) = island_crop(img, mk.astype(np.uint8)); ch, cw = crop.shape[:2]; lines = []
            member = ndimage.binary_fill_holes(dil > 0).astype(np.uint8)
            for c, cx, cy, bw, bh in gt:
                yy, xx = int(cy) - y0, int(cx) - x0
                if not (0 <= yy < ch and 0 <= xx < cw) or member[yy, xx] == 0: continue   # build_lm_v2b_dataset rule (centre in island dilated 12), holes filled so a ring box centred on its hole counts
                X0, Y0, X1, Y1 = max(0, cx - bw / 2 - x0), max(0, cy - bh / 2 - y0), min(cw - 1, cx + bw / 2 - x0), min(ch - 1, cy + bh / 2 - y0)
                if X1 - X0 < 3 or Y1 - Y0 < 3: continue
                lines.append(f"{c} {((X0 + X1) / 2) / cw:.6f} {((Y0 + Y1) / 2) / ch:.6f} {(X1 - X0) / cw:.6f} {(Y1 - Y0) / ch:.6f}")
            if not lines: continue
            crop, lines = canonicalise(crop, dil, mk[y0:y0 + ch, x0:x0 + cw].astype(np.uint8), lines)
            if not lines: continue
            o = f"cp{a.tag}_{stem}_i{k}"; cv2.imwrite(os.path.join(a.set, "images/train", o + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            open(os.path.join(a.set, "labels/train", o + ".txt"), "w").write("\n".join(lines) + "\n"); n += 1
    print("composite island crops written:", n)



def cmd_derive(a):
    """Geometric completion of the pseudo-labels for FLAT single cutouts (the detector misses flat rings/shanks off its training domain):
    ring_hole (class 1, Sean's flat-tool convention = the box around the whole finger ring) from the alpha-mask TOPOLOGY: every enclosed
    hole of the tool mask → its ring = mask pixels within 0.35 x hole size of the hole → box = AABB(hole ∪ ring). shank (class 3) = AABB of
    the mask pixels between the boxlock and the hinge along the tool axis (PCA), Sean's convention (rings → boxlock → shank → hinge → tip).
    boxlock / hinge / tip stay the detector's. Qualifies = 2 rings, exactly 1 hinge with a CoLSR hinge centre inside, 1 tip, 1 boxlock.
    Pseudo originals kept in labels_pseudo/."""
    import shutil
    root = a.root; meta = json.load(open(os.path.join(root, "meta.json"))); os.makedirs(os.path.join(root, "labels_pseudo"), exist_ok=True)
    nq = 0
    for stem, m in meta.items():
        lp = os.path.join(root, "labels", stem + ".txt"); bp = os.path.join(root, "labels_pseudo", stem + ".txt")
        if not os.path.exists(bp): shutil.copy(lp, bp)
        img = cv2.imread(os.path.join(root, "images", stem + ".jpg")); ch, cw = img.shape[:2]
        rgba = cv2.imread(os.path.join(LIB, m["file"]), cv2.IMREAD_UNCHANGED); s = m["scale"]; ox, oy = m["crop_off"]
        al = cv2.resize(rgba[..., 3], (max(1, int(round(rgba.shape[1] * s))), max(1, int(round(rgba.shape[0] * s)))), interpolation=cv2.INTER_AREA) > 128
        mk = np.zeros((ch, cw), bool); px, py = -ox, -oy                    # cutout placed at (-ox, -oy) in crop coords
        h1, w1 = al.shape; ya, xa = max(py, 0), max(px, 0); yb, xb = min(py + h1, ch), min(px + w1, cw)
        mk[ya:yb, xa:xb] = al[ya - py:yb - py, xa - px:xb - px]
        # holes = background components not connected to the crop border
        inv = (~mk).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 8)
        holes = [k for k in range(1, n) if st[k, 0] > 0 and st[k, 1] > 0 and st[k, 0] + st[k, 2] < cw and st[k, 1] + st[k, 3] < ch and st[k, 4] >= 40
                 and max(st[k, 2], st[k, 3]) / max(1, min(st[k, 2], st[k, 3])) <= 2.2 and st[k, 4] / max(1, st[k, 2] * st[k, 3]) >= 0.45]   # round finger holes, not the slit between the shanks
        holes = sorted(holes, key=lambda k: -st[k, 4])[:2]
        rings = []
        for k in holes:
            hm = (lab == k).astype(np.uint8); hs = max(st[k, 2], st[k, 3]); r = max(3, int(0.35 * hs))
            ring = (cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0) & (mk | (hm > 0))
            ys, xs = np.nonzero(ring); rings.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        det = []
        for l in open(bp):
            p = l.split()
            if len(p) >= 5:
                c, x, y, w, h = int(p[0]), float(p[1]) * cw, float(p[2]) * ch, float(p[3]) * cw, float(p[4]) * ch
                if c in (4, 5, 6): det.append((c, [x - w / 2, y - h / 2, x + w / 2, y + h / 2]))
        cnt = {c: sum(1 for d in det if d[0] == c) for c in (4, 5, 6)}
        shank = None
        if cnt[6] == 1 and (cnt[4] == 1 or len(rings) == 2):
            ys, xs = np.nonzero(mk); P = np.stack([xs, ys], 1).astype(float); mu = P.mean(0); _, _, V = np.linalg.svd(P - mu, full_matrices=False); ax = V[0]
            hg = [d[1] for d in det if d[0] == 6][0]; th = (np.array([(hg[0] + hg[2]) / 2, (hg[1] + hg[3]) / 2]) - mu) @ ax
            if cnt[4] == 1:
                bl = [d[1] for d in det if d[0] == 4][0]; tb = (np.array([(bl[0] + bl[2]) / 2, (bl[1] + bl[3]) / 2]) - mu) @ ax
            else:                                       # no boxlock found: the shank starts where the ring boxes end (toward the hinge)
                ends = [max(((np.array([[r[0], r[1]], [r[2], r[1]], [r[0], r[3]], [r[2], r[3]]], float) - mu) @ ax) * np.sign(th)) * np.sign(th) for r in rings]
                tb = max(ends, key=lambda v: v * np.sign(th))
            pr = (P - mu) @ ax; lo, hi = min(tb, th), max(tb, th); sel = (pr >= lo) & (pr <= hi)
            if sel.sum() > 50: sx, sy = P[sel, 0], P[sel, 1]; shank = [sx.min(), sy.min(), sx.max() + 1, sy.max() + 1]
        boxes = [(1, b) for b in rings] + det + ([(3, shank)] if shank is not None else [])
        q = len(rings) == 2 and cnt[6] == 1 and m["hinge_agree"] and cnt[5] == 1 and cnt[4] <= 1 and shank is not None
        m.update(derived=True, rings_from_holes=len(rings), qualifies=bool(q)); nq += q
        lines = [f"{c} {((b[0] + b[2]) / 2) / cw:.6f} {((b[1] + b[3]) / 2) / ch:.6f} {(b[2] - b[0]) / cw:.6f} {(b[3] - b[1]) / ch:.6f}" for c, b in boxes]
        open(lp, "w").write("\n".join(lines) + ("\n" if lines else ""))
    json.dump(meta, open(os.path.join(root, "meta.json"), "w"), indent=1)
    pri = sorted(meta, key=lambda k: (not meta[k]["qualifies"], k)); open(os.path.join(root, "priority.txt"), "w").write("\n".join(pri) + "\n")
    print("cutouts", len(meta), "qualify after derivation", nq)
    # audit sheet
    tiles = []
    col = {1: (255, 0, 255), 3: (0, 255, 255), 4: (255, 128, 0), 5: (0, 255, 0), 6: (255, 255, 255), 0: (0, 0, 255)}
    for stem in pri[:24]:
        im = cv2.imread(os.path.join(root, "images", stem + ".jpg")); ch, cw = im.shape[:2]
        for l in open(os.path.join(root, "labels", stem + ".txt")):
            c, x, y, w, h = l.split(); c = int(c); x, y, w, h = float(x) * cw, float(y) * ch, float(w) * cw, float(h) * ch
            cv2.rectangle(im, (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2)), col.get(c, (200, 200, 200)), 2)
        cv2.putText(im, stem + (" Q" if meta[stem]["qualifies"] else ""), (5, 20), 0, 0.6, (255, 255, 255), 2)
        f = 360 / max(im.shape[:2]); im = cv2.resize(im, (int(im.shape[1] * f), int(im.shape[0] * f))); t = np.zeros((360, 360, 3), np.uint8); t[:im.shape[0], :im.shape[1]] = im; tiles.append(t)
    while len(tiles) % 6: tiles.append(np.zeros((360, 360, 3), np.uint8))
    sheet = np.vstack([np.hstack(tiles[i:i + 6]) for i in range(0, len(tiles), 6)]); cv2.imwrite(os.path.join(root, "H59_cutout_labels_sheet.jpg"), sheet)



if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("label"); p.add_argument("--root", required=True); p.add_argument("--bg", required=True); p.add_argument("--bg-xy", type=float, nargs=2, default=[0.62, 0.45])
    p = sp.add_parser("compose"); p.add_argument("--root", required=True); p.add_argument("--out", required=True); p.add_argument("--bg", action="append", required=True)
    p.add_argument("--n", type=int, default=200); p.add_argument("--seed", type=int, default=1); p.add_argument("--roi", default="0.12,0.02,0.90,0.95"); p.add_argument("--pile-boost", type=float, default=2.0)
    p.add_argument("--include-audited", action="store_true")
    p = sp.add_parser("crops"); p.add_argument("--out", required=True); p.add_argument("--set", required=True); p.add_argument("--tag", default="")
    p = sp.add_parser("derive"); p.add_argument("--root", required=True)
    a = ap.parse_args(); {"label": cmd_label, "compose": cmd_compose, "crops": cmd_crops, "derive": lambda a: cmd_derive(a)}[a.cmd](a)

