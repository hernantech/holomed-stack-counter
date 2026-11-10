"""ratchet_propose.py - propose ONE ratchet (lm_v4c class 4) box per tool; rules in results/ratchet_marks/README.md. CPU only."""
import os, sys, json, csv
import cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results", "ratchet_marks"); os.makedirs(OUT + "/img", exist_ok=True)
LIB = os.path.join(HERE, "results", "h159_audited_composites_2026-11-01")
C = os.path.join(R, "app/runs/capture_1103_skus/recordings/20261103_154735")
MARGIN, CONF, TARGET = 48, 0.25, 640

def prep(rgba, M3=None):
    """rgba already canonical (rings up). Returns the detector input (black outside dilated island, margin 48) + island offset."""
    a = rgba[..., 3] > 0; bgr = rgba[..., :3].copy(); bgr[~a] = 0
    h, w = a.shape; can = np.zeros((h + 2 * MARGIN, w + 2 * MARGIN, 3), np.uint8); can[MARGIN:MARGIN + h, MARGIN:MARGIN + w] = bgr
    mk = np.zeros(can.shape[:2], np.uint8); mk[MARGIN:MARGIN + h, MARGIN:MARGIN + w] = a
    dil = cv2.dilate(mk, np.ones((25, 25), np.uint8)); can[dil == 0] = 0
    return can

def detect(model, can):
    r = model.predict(can, imgsz=1024, conf=CONF, device="cpu", verbose=False)[0]
    return [(int(c), [float(v) for v in b], float(cf)) for b, c, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy())]

def decide(lm, ring_edge, hinge_top):
    """ring_edge / hinge_top in detector-input y px. Returns (box, conf, cands)."""
    c4 = [(b, cf) for c, b, cf in lm if c == 4]; cands = []
    for b, cf in c4:
        cy = (b[1] + b[3]) / 2; cands.append(dict(box=b, conf=cf, cy=cy, inband=bool(b[3] > ring_edge and cy <= hinge_top)))
    ib = [c for c in cands if c["inband"] and c["conf"] >= CONF]
    best = max(ib, key=lambda c: c["conf"]) if ib else None
    return best, cands

def main():
    from ultralytics import YOLO
    import torch; torch.set_num_threads(4)
    model = YOLO(os.path.join(HERE, "results", "lm_v4c", "best.pt")); items = []
    for r in csv.DictReader(open(os.path.join(LIB, "v9_lib.csv"))):
        p = r["path"] if os.path.isabs(r["path"]) else os.path.join(HERE, "results/h137_large_pile_cp_2026-10-30", r["path"])
        im = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if im is None or im.shape[2] < 4: print("SKIP", r["id"], p); continue
        can = prep(im); rb = json.loads(r["rb"]); hb = json.loads(r["hb"])
        best, cands = decide(detect(model, can), rb[3] + MARGIN, hb[1] + MARGIN)
        name = "lib:" + r["id"]; cv2.imwrite(f"{OUT}/img/{name.replace(':', '_')}.png", can)
        items.append(dict(name=name, source="library", pose=r["state"], img=f"img/{name.replace(':', '_')}.png", ring_edge=rb[3] + MARGIN, hinge_top=hb[1] + MARGIN,
                          proposal=best, cands=cands, note=""))
    marks = json.load(open(os.path.join(C, "marks/marks.json"))); mf = json.load(open(os.path.join(C, "masks/mask_final.json")))
    for key in sorted(mf):
        st = mf[key]["status"]
        if st not in ("good", "partial_ring_held") or key not in marks: continue
        tool, pose = key.split("/"); m = marks[key]
        f = os.path.join(C, "masks", tool, pose + "_cutout.png"); im = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        if im is None: print("SKIP", key); continue
        rz = m["ring_zone"]; hg = m["hinge"]; rc = np.array([(rz[0] + rz[2]) / 2, (rz[1] + rz[3]) / 2]); hc = np.array([(hg[0] + hg[2]) / 2, (hg[1] + hg[3]) / 2])
        v = hc - rc; ang = np.degrees(np.arctan2(v[1], v[0]))      # direction ring->hinge; rotate to point +y (down)
        h, w = im.shape[:2]; d = int(np.hypot(h, w)) + 4
        M = cv2.getRotationMatrix2D((w / 2, h / 2), ang - 90, 1.0)   # cv2 angle>0 = counter-clockwise; checked below via ring/hinge y
        M[0, 2] += d / 2 - w / 2; M[1, 2] += d / 2 - h / 2
        rot = cv2.warpAffine(im, M, (d, d), flags=cv2.INTER_LINEAR)
        pt = lambda x, y: M @ np.array([x, y, 1.0])
        if pt(*rc)[1] > pt(*hc)[1]:     # sign convention safeguard: rings must end up on top
            M = cv2.getRotationMatrix2D((w / 2, h / 2), ang + 90, 1.0); M[0, 2] += d / 2 - w / 2; M[1, 2] += d / 2 - h / 2
            rot = cv2.warpAffine(im, M, (d, d), flags=cv2.INTER_LINEAR); assert pt(*rc)[1] < pt(*hc)[1]
        ys, xs = np.where(rot[..., 3] > 0); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        rot = rot[y0:y1, x0:x1]; s = TARGET / (y1 - y0); rot = cv2.resize(rot, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        rot[..., 3] = (rot[..., 3] > 127).astype(np.uint8) * 255
        tr = lambda x, y: (pt(x, y) - np.array([x0, y0])) * s + MARGIN
        corners = lambda b: [tr(b[0], b[1]), tr(b[2], b[1]), tr(b[2], b[3]), tr(b[0], b[3])]
        ring_edge = max(c[1] for c in corners(rz)); hinge_top = min(c[1] for c in corners(hg))
        can = prep(rot); best, cands = decide(detect(model, can), ring_edge, hinge_top)
        name = f"sku:{key}"; fn = name.replace(":", "_").replace("/", "_")
        cv2.imwrite(f"{OUT}/img/{fn}.png", can)
        items.append(dict(name=name, source="sku", pose=pose.replace("_flipped", ""), mask_status=st, img=f"img/{fn}.png", ring_edge=float(ring_edge), hinge_top=float(hinge_top),
                          proposal=best, cands=cands, note="finger on ring end" if st != "good" else ""))
    json.dump(dict(rules="README.md", conf=CONF, items=items), open(OUT + "/proposed.json", "w"), indent=1)
    from collections import Counter
    c = Counter((i["source"], i["pose"], "proposed" if i["proposal"] else "hidden") for i in items)
    for k in sorted(c): print(k, c[k])
if __name__ == "__main__": main()
