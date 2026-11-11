"""derive_landmarks_from_masks.py — landmark PRE-LABELS from per-tool instance masks (Roboflow lightbox-kjr3t, Sean's Sept Sony stacks).
For each tool mask: principal axis → two ends. Ring end = the end whose local width is larger (the loop / rim band); tip end = the other.
  tip        : box around the last TIP_FRAC of the axis, width = local mask width + margin (jaw-sized, not a fixed square)
  ring_metal : box around the last RING_FRAC of the axis at the ring end
  ring_hole  : holes inside the mask (contour hierarchy) at the ring end, if visible (flat tools) — bbox of each hole
  shank_profile : box of the middle 35–75 % of the axis
  boxlock    : NOT derived (needs SKU); left for Sean
Output: YOLO txt per frame in <out>/labels/<name>.txt (classes as landmarks_v2_det data.yaml), plus a preview jpg when --preview.
usage: python3 derive_landmarks_from_masks.py --cache _eval/roboflow/lightbox_cache --names C0022_f000889.jpg[,…] --images <dir with the jpgs> --out <dir> [--preview]
"""
import argparse, base64, json, os, zlib, numpy as np, cv2
from pycocotools import mask as mu
CLASSES = ["ring_metal", "ring_hole", "shank_flat", "shank_profile", "boxlock", "tip"]
COL = {0: (0, 200, 255), 1: (0, 120, 255), 2: (200, 200, 0), 3: (0, 220, 0), 4: (255, 0, 200), 5: (0, 0, 255)}
TIP_FRAC, RING_FRAC = 0.10, 0.16

def decode(rec, H, W):
    out = []
    for b in rec["annotation"]["boxes"]:
        if b.get("type") != "mask" or b["label"] != "Forcep":
            continue
        raw = zlib.decompress(base64.b64decode(b["mask"])).decode()
        m = mu.decode({"size": [H, W], "counts": raw.encode()})
        if m.sum() > 500:
            out.append(m.astype(np.uint8))
    return out

def analyse(m):
    """Axis geometry of one mask: ends, widths at each end, holes. Ring-end choice is made later by row consensus."""
    ys, xs = np.where(m > 0); pts = np.stack([xs, ys], 1).astype(np.float32)
    c = pts.mean(0); u, s, vt = np.linalg.svd(pts - c, full_matrices=False); ax = vt[0]; per = vt[1]
    t = (pts - c) @ ax; lo, hi = t.min(), t.max(); L = hi - lo
    def seg(a, b):
        sel = (t >= lo + a * L) & (t <= lo + b * L); p = pts[sel]
        if len(p) < 5: return None
        return [int(p[:, 0].min()), int(p[:, 1].min()), int(p[:, 0].max()), int(p[:, 1].max())]
    def width(a, b):
        sel = (t >= lo + a * L) & (t <= lo + b * L); w = (pts[sel] - c) @ per
        return float(np.percentile(w, 95) - np.percentile(w, 5)) if sel.sum() > 5 else 0.0
    holes = []
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is not None:
        for i, h in enumerate(hier[0]):
            if h[3] != -1 and cv2.contourArea(cs[i]) > 150:
                x, y, w, hh = cv2.boundingRect(cs[i]); holes.append([x, y, x + w, y + hh])
    hole_side = None  # which end the holes sit at, if any (flat ring handles) — overrides the width rule
    if holes:
        hc = np.array([[(h[0] + h[2]) / 2, (h[1] + h[3]) / 2] for h in holes], np.float32); th = ((hc - c) @ ax).mean()
        hole_side = "hi" if th > 0 else "lo"
    return dict(c=c, ax=ax, L=L, end_lo=c + ax * lo, end_hi=c + ax * hi, w_lo=width(0.0, RING_FRAC), w_hi=width(1 - RING_FRAC, 1.0),
                seg=seg, holes=holes, hole_side=hole_side)

def choose_ring_ends(tools):
    """Row consensus: parallel neighbours share a ring side. Init = wider end (or hole side), then 3 rounds of neighbour voting.
    Curved-jaw clamps on edge have a jaw end WIDER than the rim band, which is what the plain width rule gets wrong."""
    ring_hi = [t["hole_side"] == "hi" if t["hole_side"] else t["w_hi"] > t["w_lo"] for t in tools]
    for _ in range(3):
        new = list(ring_hi)
        for i, a in enumerate(tools):
            if a["hole_side"]: continue
            votes = []
            for j, b in enumerate(tools):
                if i == j: continue
                if np.linalg.norm(a["c"] - b["c"]) > 0.7 * max(a["L"], b["L"]): continue
                if abs(float(np.dot(a["ax"], b["ax"]))) < np.cos(np.radians(20)): continue
                rb = b["end_hi"] if ring_hi[j] else b["end_lo"]
                votes.append(np.linalg.norm(a["end_hi"] - rb) < np.linalg.norm(a["end_lo"] - rb))  # True: a's ring is at hi
            if len(votes) >= 2:
                new[i] = sum(votes) > len(votes) / 2
        ring_hi = new
    return ring_hi

def landmarks_all(masks):
    tools = [analyse(m) for m in masks]; ring_hi = choose_ring_ends(tools); out = []
    for t, rh in zip(tools, ring_hi):
        boxes = []
        tip = t["seg"](0.0, TIP_FRAC) if rh else t["seg"](1 - TIP_FRAC, 1.0)
        ring = t["seg"](1 - RING_FRAC, 1.0) if rh else t["seg"](0.0, RING_FRAC)
        shank = t["seg"](0.35, 0.75)
        if tip: boxes.append((5, tip))
        if ring: boxes.append((0, ring))
        if shank: boxes.append((3, shank))
        for h in t["holes"]: boxes.append((1, h))
        out.append(boxes)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--names", required=True)
    ap.add_argument("--images", required=True); ap.add_argument("--out", required=True); ap.add_argument("--preview", action="store_true")
    a = ap.parse_args(); os.makedirs(os.path.join(a.out, "labels"), exist_ok=True)
    if a.preview: os.makedirs(os.path.join(a.out, "preview"), exist_ok=True)
    for name in a.names.split(","):
        rec = json.load(open(os.path.join(a.cache, name + ".json")))
        img = cv2.imread(os.path.join(a.images, name)); H, W = img.shape[:2]
        masks = decode(rec, H, W); lines = []; ov = img.copy()
        for boxes in landmarks_all(masks):
            for c, (x0, y0, x1, y1) in boxes:
                # tip/ring boxes get a margin so the box covers the visible feature, not just the mask pixels
                mg = 10 if c in (5, 0) else 0
                x0, y0, x1, y1 = max(0, x0 - mg), max(0, y0 - mg), min(W - 1, x1 + mg), min(H - 1, y1 + mg)
                lines.append(f"{c} {((x0 + x1) / 2) / W:.6f} {((y0 + y1) / 2) / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
                if a.preview: cv2.rectangle(ov, (x0, y0), (x1, y1), COL[c], 3)
        open(os.path.join(a.out, "labels", name[:-4] + ".txt"), "w").write("\n".join(lines) + "\n")
        n = {CLASSES[c]: sum(1 for l in lines if l.startswith(f"{c} ")) for c in range(6)}
        print(name, "tools", len(masks), n, flush=True)
        if a.preview: cv2.imwrite(os.path.join(a.out, "preview", name), ov, [cv2.IMWRITE_JPEG_QUALITY, 85])

if __name__ == "__main__":
    main()
