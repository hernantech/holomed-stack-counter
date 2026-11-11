"""landmark_median.py — the landmark FEATURE MEDIAN per island as a second count (H35 revival, 2026-10-29), importable by live_loop.
Per kept island: crop pad 48, black outside the island dilated 25 px, canonicalise (H34), lm_v4c at conf 0.25 → per present class
n / multiplicity (ring_metal 1, ring_hole 2, shank_profile 1, boxlock 1, tip 1, hinge 1), median. Frame value = round(sum over islands).
ring_source: 'yolo'  = lm_v4c ring_metal + ring_hole as detected;
             'colsr' = the counter's frozen CoLSR ring boxes (stack['viz']['boxes'], score >= 0.23) replace ring_metal and ring_hole is
                       dropped — measured 2026-10-29 (results/h35_dedup_2026-10-29/h35.md): tray total per frame 0.78 (10-24) / 0.81 (10-27)
                       vs 1.35 / 1.98 with YOLO rings; the app's boxes already come ~1 per true tool, so NO de-dup (k >= 0.2 deletes real rings).
blend_gate_median: gate unless |median - gate| > 1, then round(mean) — 10-24 0.67 -> 0.54 (Δ -0.13 [-0.24, -0.04]), 10-27 0.54 -> 0.47
(Δ -0.07 [-0.25, +0.07]); in-sample, both sessions. CPU is fine (~1 s per island at imgsz 1024, 4 threads)."""
import os, sys
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
MULT = {0: 1.0, 1: 2.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.0}
CONF, COLSR_MIN = 0.25, 0.23
NEAR = float(os.environ.get('TV_LM_NEAR', '0') or 0)   # 0.5.1 (--log-near): also keep landmark boxes in [NEAR, CONF) and hinge boxes in [server thr, thr) as 'near' (inspector data); counts use exactly the boxes they used before
DEFAULT_WEIGHTS = os.path.join(HERE, "results", "lm_v4c", "best.pt")


def load_model(weights=DEFAULT_WEIGHTS, threads=4):
    import torch; torch.set_num_threads(threads)
    from ultralytics import YOLO
    return YOLO(weights)


TERR = {}   # H226 test option (live_loop --territory N): id(island mask) -> its territory mask (full frame); empty = today's behaviour


def territories(masks, N):
    """H226 (Sean 11-07): each island's 'breathing room' = pixels within N px of it AND closer to it than to any other kept island
    (nearest-island split). Tips / shank ends SAM 3 missed stay in their own island's crop; no other island can enter it."""
    H_, W_ = masks[0].shape; L = np.zeros((H_, W_), np.int32)
    for i, m in enumerate(masks): L[m > 0] = i + 1
    dist, lab = cv2.distanceTransformWithLabels((L == 0).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    own = np.zeros(int(lab.max()) + 1, np.int32); own[lab[L > 0]] = L[L > 0]; owner = own[lab]
    return [((owner == i + 1) & (dist <= N)) | (m > 0) for i, m in enumerate(masks)]


def island_crop(img, mk, pad=48):
    """The island crop every landmark head sees (h35_live_infer / e2e_refit path): pad 48, black outside the island dilated 25 px.
    Returns (crop, dil, mk_crop, (x0, y0)) or None if the island is empty."""
    t = TERR.get(id(mk))
    mk = (mk > 0).astype(np.uint8); H, W = mk.shape; ys, xs = np.where(mk)
    if len(xs) < 50: return None
    x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad), min(H, ys.max() + pad)
    if t is not None:   # H226: crop box covers the whole territory; black outside the territory (not outside the mask + 25 px)
        ty, tx = np.where(t); x0, y0, x1, y1 = min(x0, tx.min()), min(y0, ty.min()), max(x1, tx.max() + 1), max(y1, ty.max() + 1)
        crop = img[y0:y1, x0:x1].copy(); dil = t[y0:y1, x0:x1].astype(np.uint8); crop[dil == 0] = 0
        return crop, dil, mk[y0:y1, x0:x1], (x0, y0)
    crop = img[y0:y1, x0:x1].copy(); dil = cv2.dilate(mk[y0:y1, x0:x1], np.ones((25, 25), np.uint8)); crop[dil == 0] = 0
    return crop, dil, mk[y0:y1, x0:x1], (x0, y0)


def canonical_crop(img, mk, pad=48):
    """Canonical (H34) island crop with no boxes — what --hinge-weights runs on. None if the island is empty."""
    from build_lm_v2b_dataset import canonicalise
    c = island_crop(img, mk, pad)
    if c is None: return None
    return canonicalise(c[0], c[1], c[2], [], terr=(c[1] if TERR else None))[0]


class HingeHead:
    """H45 single-class CoLSR hinge head (2026-10-29) as a persistent subprocess under the APP's python (hinge_server.py): one box per tool
    on live islands; count = queries with score >= thr (no NMS). thr 0.40 = the in-sample live pick (h45.md); 0.23 = CoLSR's own box_threshold.
    CPU cost 2.5-3.5 s per island crop. The server loads once; crops are passed as JPEG files (quality 95, as h45_live_crops.py)."""
    APY = os.environ.get("HM_COLSR_PY", "/Applications/HolomedStackCounter.app/Contents/Resources/python/bin/python3")   # Thor port: the python that has the CoLSR / GroundingDINO CUDA build

    def __init__(self, delta, thr=0.40, device="cpu", tmpdir=None):
        import subprocess, tempfile, json
        self.tmp = tmpdir or tempfile.mkdtemp(prefix="hinge_"); self.n = 0; self.thr = thr
        env = dict(os.environ, PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"))
        self.p = subprocess.Popen([self.APY, os.path.join(HERE, "hinge_server.py"), "--delta", delta, "--thr", str(thr), "--device", device],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=env, cwd=HERE)
        line = self.p.stdout.readline()
        while line and not line.startswith("{"): line = self.p.stdout.readline()
        self.info = json.loads(line) if line else {}
        if not self.info.get("ready"): raise RuntimeError(f"hinge server did not start: {line!r}")

    def count(self, ccrop, thr=None):
        """Boxes with score >= thr (default: the server's thr). The server keeps every box >= its own thr, so a per-call thr must be >= that;
        start the server at the LOWEST thr any scene needs (live_loop uses min(--hinge-thr, --hinge-thr-bundled)) and count per scene here."""
        import json, time
        self.n += 1; fp = os.path.join(self.tmp, f"c{self.n % 8}.jpg"); cv2.imwrite(fp, ccrop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        t0 = time.time(); self.p.stdin.write(fp + "\n"); self.p.stdin.flush(); r = json.loads(self.p.stdout.readline())
        r["secs"] = round(time.time() - t0, 2)
        if thr is not None and "boxes" in r:
            if NEAR > 0: r["near"] = [b for b in r["boxes"] if b[4] < thr]   # 0.5.1: scored by the server (>= its thr) but under the count thr
            r["boxes"] = [b for b in r["boxes"] if b[4] >= thr]; r["n"] = len(r["boxes"])
        return r

    def close(self):
        try: self.p.stdin.close(); self.p.wait(timeout=10)
        except Exception: self.p.kill()


def frame_hinges(img, kept, head, thr=None, save_prefix=None, flips=None, skip=None, k0=0):
    """kept = [(stack, mask)] from kept_islands. Returns (hinge_total, per-island list of dict(n, secs)) at thr (None = the server's).
    save_prefix (H155): also keep each canonical crop as <prefix>_i<k>.png, lossless, k = index in kept. The live app's tip head reads it.
    flips (H162): per-island rotate 180 before the head, for heads trained tips-down; the saved crop stays as captured.
    skip (0.5.0): per-island True = the namer called it non-forceps -> no hinge read (n=None, counted 1 by the caller)."""
    per = []
    for k, (x, mk) in enumerate(kept):
        cc = canonical_crop(img, mk)
        if cc is None: per.append(dict(n=0, secs=0.0)); continue
        if save_prefix: cv2.imwrite(f"{save_prefix}_i{k + k0}.png", cc)   # k0 (0.5.1): island index when called one island at a time
        if skip and skip[k]: per.append(dict(n=None, secs=0.0, skipped="non-forceps", boxes=[])); continue
        r = head.count(cv2.rotate(cc, cv2.ROTATE_180) if flips and flips[k] else cc, thr); per.append(dict(n=int(r.get("n", 0)), secs=r.get("secs", 0.0), error=r.get("error"), boxes=r.get("boxes", []), **({"near": r["near"], "flip": bool(flips and flips[k])} if "near" in r else {})))   # hinge boxes logged (H61b)
    return sum(int(p["n"] or 0) for p in per), per


def blend_median3_bundled(pool_total, refit_total, hinge_total):
    """H39 hinge on bundles (2026-10-30): bundled scene, per frame median(pool, lm_v4c re-fit chain, hinge at thr 0.23).
    Offline on the 268 graded Round 6 frames: 1.13 (33/78/86) vs pool 1.30 (results/h39_combiner_2026-10-29/h39.md 'Hinge on bundles')."""
    if refit_total is None or hinge_total is None: return pool_total
    return int(round(float(np.median([pool_total, refit_total, hinge_total]))))


def blend_median3(final, hinge_total, ring_median):
    """H39 hinge term: median(gate final, hinge total, CoLSR-ring median) per frame. Offline 10-24 0.67 -> 0.43, 10-27 0.54 -> 0.47."""
    if hinge_total is None or ring_median is None: return final
    return int(round(float(np.median([final, hinge_total, ring_median]))))


def island_landmarks(img, mk, stack, model, ring_source="yolo", device="cpu", pad=48):
    """Returns dict(lm=[(cls, [x0,y0,x1,y1], conf)] in canonical-crop px, med=float, rings=int, colsr_raw=int) or None if the island is empty."""
    from build_lm_v2b_dataset import canonicalise
    c = island_crop(img, mk, pad)
    if c is None: return None
    crop, dil, mkc, (x0, y0) = c; mk = mkc
    ch, cw = crop.shape[:2]; lines = []; boxes = []
    if ring_source == "colsr" and stack is not None:
        boxes = [b for b in (stack.get("viz") or {}).get("boxes", []) if len(b) >= 5 and b[4] >= COLSR_MIN]
        for i, b in enumerate(boxes):
            bx0, by0, bx1, by1 = b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0
            lines.append(f"{i + 10} {(bx0 + bx1) / 2 / cw:.6f} {(by0 + by1) / 2 / ch:.6f} {(bx1 - bx0) / cw:.6f} {(by1 - by0) / ch:.6f}")
    ccrop, clines = canonicalise(crop, dil, mk, lines, terr=(dil if TERR else None))
    oh, ow = ccrop.shape[:2]
    r = model.predict(ccrop, imgsz=1024, conf=(min(CONF, NEAR) if NEAR > 0 else CONF), device=device, verbose=False)[0]
    lm = [(int(c), [float(v) for v in b], float(cf)) for b, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    near = [l for l in lm if l[2] < CONF]; lm = [l for l in lm if l[2] >= CONF]   # 0.5.1: below-cut boxes kept aside, never counted (empty unless TV_LM_NEAR)
    lm_yolo = list(lm)   # the detector's own landmarks, every class — the re-fit chain always runs on these (H39 FANNED rule measured refit_yolo)
    if ring_source == "colsr":
        lm = [l for l in lm if l[0] not in (0, 1)]
        for l in clines:
            c, x, y, w, h = l.split(); i = int(c) - 10; x, y, w, h = float(x) * ow, float(y) * oh, float(w) * ow, float(h) * oh
            lm.append((0, [x - w / 2, y - h / 2, x + w / 2, y + h / 2], float(boxes[i][4])))
    per = {}
    for c, _, _ in lm:
        if c in MULT: per[c] = per.get(c, 0) + 1
    med = float(np.median([n / MULT[c] for c, n in per.items()])) if per else 0.0
    yolo_rings = [l for l in lm_yolo if l[0] in (0, 1)] if (NEAR > 0 and ring_source == "colsr") else []   # 0.5.1 inspector: the detector's own ring_metal / ring_hole boxes, which the colsr count path drops
    return dict(lm=lm, med=med, rings=sum(1 for c, _, _ in lm if c == 0), colsr_raw=len(boxes), refit=refit_chain(lm_yolo), near=near, yolo_rings=yolo_rings)


def refit_chain(lm):
    """The re-fit chain count (chain_refit_lm_v4c_2026-10-28/refit.md): chain_count DEFAULT_P, shank in, orphans at p/2 = round(confident + 0.5 single)."""
    if not lm: return 0
    from chain_count import count_island
    r = count_island(lm); return int(round(r["confident"] + 0.5 * r["single"]))


def blend_fanned(pool, refit, t=2):
    """H39 FANNED rule (2026-10-29, results/h39_combiner_2026-10-29/by_state.md): bundled scene, FANNED islands only — the pool unless the
    re-fit chain differs by more than t, then round(mean). Fixed, no fit: 268 Round 6 frames 1.30 -> 1.24 (Δ -0.07 [-0.12, -0.01]); the 25
    FANNED islands 2.28 -> 1.56 (Δ -0.72 [-1.24, -0.16]). Round 6 "FANNED" is a draped bundle whose tips fan, not the bench flat fan."""
    if refit is None: return pool
    return int(round((pool + refit) / 2.0)) if abs(refit - pool) > t else pool


def frame_median(img, kept, model, ring_source="yolo", device="cpu"):
    """kept = [(stack, mask)] from orientation_equations.kept_islands. Returns (rounded frame median, per-island list)."""
    per = []
    for x, mk in kept:
        o = island_landmarks(img, mk, x, model, ring_source, device)
        per.append(dict(med=round(o["med"], 2), rings=o["rings"], colsr_raw=o["colsr_raw"], n_lm=len(o["lm"]), refit=o["refit"],
                        boxes=[[c, [round(v, 1) for v in b], round(cf, 3)] for c, b, cf in o["lm"]], **({"near": [[c, [round(v, 1) for v in b], round(cf, 3)] for c, b, cf in o["near"]], "yolo_rings": [[c, [round(v, 1) for v in b], round(cf, 3)] for c, b, cf in o["yolo_rings"]]} if NEAR > 0 else {})) if o else dict(med=0.0, rings=0, colsr_raw=0, n_lm=0, refit=0, boxes=[]))
        # 2026-10-30 (H61b): per-island landmark boxes [cls, [x0,y0,x1,y1] in canonical-crop px, conf] are logged so the
        # between-the-rings leaning cue and other geometry cues can be computed on any future capture. Counts are unchanged.
    return int(round(sum(p["med"] for p in per))), per


def blend_gate_median(final, med):
    """H35 blend: the gate unless the landmark median disagrees by more than 1, then the rounded mean of the two."""
    if med is None: return final
    return int(round((final + med) / 2.0)) if abs(med - final) > 1 else final


# ------------------------------------------------------------------------------------------------------------------------------------
# 2026-10-30 COUNT CASCADE (Sean's order, for the live app; opt-in via live_loop --cascade; nothing above changes):
#   tray polygon (live_loop) → SAM 3 island (live_loop) → CLASSIFY forceps stack vs other instrument → NORMALISE tips-down → features.
# CLASSIFY is a swappable step; today's rule = H54 "zero hinges": the hinge head finds no hinge → the island is another instrument
# (fork, tweezer, scalpel ...), shown but not counted. The hinge head is orientation-insensitive (H56), so it classifies on the
# rule-canonical crop. NORMALISE: the canonical rule (structure-tensor axis, WIDER end up = rings up, tips down) flips on fans and
# bundles (9-43 % of islands, H56), so the landmark detector checks it: if the detected tip boxes sit in the upper half, the crop is
# rotated 180° and every head runs again on the flipped crop (same logic as _eval/shank_app/canon.py flip). Every decision is logged.

def _zero_hinge(n_hinge, **_):
    """H54: an island with no detected hinge is not a forceps stack (13/16 non-forceps tools, 0/118 forceps islands on 10-29)."""
    return "other" if n_hinge == 0 else "forceps"


class H74Probe:
    """H74 forceps-or-other probe (results/h74_island_classifier_2026-10-29/h74.md): logistic regression on concat(L2-normalised CLIP
    ViT-L/14 image features, L2-normalised DINOv2-base pooler output (Resize256/CenterCrop224/ImageNet norm)) of the island crop
    (island_crop pad 48, black outside the dilated island) padded to a white square. Offline only: models from the local HF cache."""
    DIR = os.path.join(HERE, "results", "h74_island_classifier_2026-10-29")

    def __init__(self, device="cpu"):
        for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "DO_NOT_TRACK"): os.environ.setdefault(k, "1")
        import json, torch, torchvision.transforms as TT
        from transformers import CLIPModel, CLIPProcessor, AutoModel
        self.torch = torch; self.dev = device
        w = np.load(os.path.join(self.DIR, "h74_probe_clip_dino.npz")); self.coef = w["coef"][0].astype(np.float64); self.b = float(w["intercept"][0])
        self.thr = json.load(open(os.path.join(self.DIR, "h74_probe_clip_dino.json")))["threshold_other_below"]
        self.cm = CLIPModel.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).to(device).eval()
        self.cp = CLIPProcessor.from_pretrained("openai/clip-vit-large-patch14", local_files_only=True).image_processor
        self.dm = AutoModel.from_pretrained("facebook/dinov2-base", local_files_only=True).to(device).eval()
        self.dt = TT.Compose([TT.Resize(256), TT.CenterCrop(224), TT.ToTensor(), TT.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    @staticmethod
    def square(crop):
        h, w = crop.shape[:2]; s_ = max(h, w); o = np.full((s_, s_, 3), 255, np.uint8); o[(s_ - h) // 2:(s_ - h) // 2 + h, (s_ - w) // 2:(s_ - w) // 2 + w] = crop; return o

    def p_forceps(self, crop_bgr):
        import time
        from PIL import Image
        im = Image.fromarray(cv2.cvtColor(self.square(crop_bgr), cv2.COLOR_BGR2RGB)); t = time.time()
        with self.torch.no_grad():
            fc = self.cm.get_image_features(pixel_values=self.cp(images=[im], return_tensors="pt")["pixel_values"].to(self.dev)).float().cpu().numpy()[0]
            fd = self.dm(pixel_values=self.dt(im)[None].to(self.dev)).pooler_output.float().cpu().numpy()[0]
        x = np.concatenate([fc / np.linalg.norm(fc), fd / np.linalg.norm(fd)])
        return float(1.0 / (1.0 + np.exp(-(x @ self.coef + self.b)))), time.time() - t


_H74 = {}


def _h74(n_hinge, crop=None, device="cpu", **_):
    """H74: other if P(forceps) < 0.15 OR the hinge head finds no hinge (h74.md: 10-29 held out 118/118 forceps kept, 16/16 fork/tweezer
    rejected; tonight's 28/28 stacks kept)."""
    if device not in _H74: _H74[device] = H74Probe(device)
    pr = _H74[device]; p, secs = pr.p_forceps(crop)
    return ("other" if (p < pr.thr or n_hinge == 0) else "forceps"), dict(p_forceps=round(p, 4), probe_secs=round(secs, 3), thr=pr.thr)


CLASSIFIERS = {"zero-hinge": _zero_hinge, "none": lambda **_: "forceps", "h74": _h74}


def _tip_y(lm, h):
    ys = [((b[1] + b[3]) / 2) / h for c, b, _ in lm if c == 5]
    return (float(np.mean(ys)) if ys else None), len(ys)


def island_cascade(img, mk, stack, model, hinge, ring_source="yolo", device="cpu", hinge_thr=None, classifier="zero-hinge", pad=48, normalise="detected"):
    """One kept island through the cascade. Returns dict(cls, decision, orient, med, rings, colsr_raw, refit, n_lm, boxes,
    hinge_n, hinge_boxes, hinge_secs) or None if the island is empty. For cls == 'other' only the classification fields are filled."""
    from build_lm_v2b_dataset import canonicalise
    c = island_crop(img, mk, pad)
    if c is None: return None
    crop, dil, mkc, (x0, y0) = c
    ch, cw = crop.shape[:2]; lines = []; boxes = []
    if ring_source == "colsr" and stack is not None:
        boxes = [b for b in (stack.get("viz") or {}).get("boxes", []) if len(b) >= 5 and b[4] >= COLSR_MIN]
        for i, b in enumerate(boxes):
            bx0, by0, bx1, by1 = b[0] - x0, b[1] - y0, b[2] - x0, b[3] - y0
            lines.append(f"{i + 10} {(bx0 + bx1) / 2 / cw:.6f} {(by0 + by1) / 2 / ch:.6f} {(bx1 - bx0) / cw:.6f} {(by1 - by0) / ch:.6f}")
    ccrop, clines = canonicalise(crop, dil, mkc, lines)            # rule: wider end up
    oh, ow = ccrop.shape[:2]
    # 1. CLASSIFY (hinge head on the rule crop)
    hr = hinge.count(ccrop, hinge_thr); n_h = int(hr.get("n", 0)); secs = float(hr.get("secs", 0.0))
    cls = CLASSIFIERS[classifier](n_hinge=n_h, crop=crop, device=device); extra = {}
    if isinstance(cls, tuple): cls, extra = cls
    decision = dict(classifier=classifier, hinges_on_rule_crop=n_h, result=cls, **extra)
    if cls != "forceps":
        return dict(cls=cls, decision=decision, orient=None, med=0.0, rings=0, colsr_raw=len(boxes), refit=0, n_lm=0, boxes=[],
                    hinge_n=0, hinge_boxes=hr.get("boxes", []), hinge_secs=round(secs, 2))
    # 2. NORMALISE tips-down, verified by the detector
    def _pred(im):
        r = model.predict(im, imgsz=1024, conf=CONF, device=device, verbose=False)[0]
        return [(int(c_), [float(v) for v in b], float(cf)) for b, c_, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]
    lm_yolo = _pred(ccrop); ty, nt = _tip_y(lm_yolo, oh)
    flipped = normalise == "detected" and ty is not None and ty < 0.5   # 2026-10-30 H70: the flip cost a tool on a 9-stack -> opt-in
    orient = dict(rule="wider-end-up (structure-tensor axis)", normalise=normalise, tips=nt, tip_y_frac=None if ty is None else round(ty, 3), flipped=bool(flipped))
    if flipped:
        ccrop = cv2.rotate(ccrop, cv2.ROTATE_180)
        clines = [" ".join([l.split()[0], f"{1 - float(l.split()[1]):.6f}", f"{1 - float(l.split()[2]):.6f}", l.split()[3], l.split()[4]]) for l in clines]
        lm_yolo = _pred(ccrop); ty2, nt2 = _tip_y(lm_yolo, oh); orient.update(after_flip_tip_y_frac=None if ty2 is None else round(ty2, 3), after_flip_tips=nt2)
        hr = hinge.count(ccrop, hinge_thr); secs += float(hr.get("secs", 0.0))   # feature count on the normalised crop
    # 3. FEATURES on the normalised crop (same median / ring source / re-fit chain as island_landmarks)
    lm = list(lm_yolo)
    if ring_source == "colsr":
        lm = [l for l in lm if l[0] not in (0, 1)]
        for l in clines:
            c_, x, y, w, h = l.split(); i = int(c_) - 10; x, y, w, h = float(x) * ow, float(y) * oh, float(w) * ow, float(h) * oh
            lm.append((0, [x - w / 2, y - h / 2, x + w / 2, y + h / 2], float(boxes[i][4])))
    per = {}
    for c_, _, _ in lm:
        if c_ in MULT: per[c_] = per.get(c_, 0) + 1
    med = float(np.median([n / MULT[c_] for c_, n in per.items()])) if per else 0.0
    return dict(cls=cls, decision=decision, orient=orient, med=round(med, 2), rings=sum(1 for c_, _, _ in lm if c_ == 0), colsr_raw=len(boxes),
                refit=refit_chain(lm_yolo), n_lm=len(lm), boxes=[[c_, [round(v, 1) for v in b], round(cf, 3)] for c_, b, cf in lm],
                hinge_n=int(hr.get("n", 0)), hinge_boxes=hr.get("boxes", []), hinge_secs=round(secs, 2))
