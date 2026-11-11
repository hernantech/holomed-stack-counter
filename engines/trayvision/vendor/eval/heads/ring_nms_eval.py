"""ring_nms_eval.py — does greedy NMS on CoLSR ring boxes fix the multi-island ring stacking (S22/S54/S55)? Mac CPU, read-only on the app (2026-10-27).
App ring count (live_count.py:186-198): CoLSR dets with score > 0.40 whose centre lies inside the island mask dilated by a 19x19 ellipse,
NO NMS. The qq JSON's viz.boxes (macshim.py:308) = CoLSR dets with centre in the ROI and score > 0.26, [x0,y0,x1,y1,score] in 1080p px.
Here: rebuild `rings` from viz.boxes (checked against the JSON), then greedy NMS at --iou per island, recount, and re-score readout +
orientation on 10-24 (97) and 10-27 (57) with the NMS ring count swapped in. Islands = orientation_features_v2 (1:1 with kept readout stacks).
  python3 ring_nms_eval.py [--iou 0.5]"""
import argparse, os, sys, cv2, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import orientation_features_v2 as V
from orientation_equations import sense
K19 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))

def nms(b, iou):
    b = sorted(b, key=lambda x: -x[4]); keep = []
    for x in b:
        ok = True
        for y in keep:
            ix = max(0, min(x[2], y[2]) - max(x[0], y[0])); iy = max(0, min(x[3], y[3]) - max(x[1], y[1])); inter = ix * iy
            if inter / ((x[2] - x[0]) * (x[3] - x[1]) + (y[2] - y[0]) * (y[3] - y[1]) - inter + 1e-9) > iou: ok = False; break
        if ok: keep.append(x)
    return keep

def ring_counts(stack, mk, iou):
    H, W = mk.shape; dm = cv2.dilate(mk, K19)
    b = [x for x in stack.get("viz", {}).get("boxes", []) if x[4] > 0.40 and dm[min(max(int((x[1] + x[3]) / 2), 0), H - 1), min(max(int((x[0] + x[2]) / 2), 0), W - 1)]]
    return len(b), len(nms(b, iou))

def ro(r, h):
    return h if (h is not None and r <= 3) else (r if r > 0 else 1)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--iou", type=float, default=0.5); a = ap.parse_args()
    I = pd.read_csv(os.path.join(V.OUT, "islands.csv"), dtype={"snap": str}); rows = []
    for day, snap, state, truth, plc, fp, masks, stacks in list(V.frames_1024()) + list(V.frames_1027()):
        H, W = cv2.imread(fp, cv2.IMREAD_GRAYSCALE).shape
        info = [(m, int(m.sum()), *(lambda ys, xs: ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2))(*np.where(m))) for m in masks if m.sum() > 0]
        for x in stacks:
            if not V.kept(x, W, H): continue
            rc = ((x["roi"][0] + x["roi"][2]) / 2, (x["roi"][1] + x["roi"][3]) / 2); cand = [i for i in info if i[1] == x["area"]] or info
            mk = min(cand, key=lambda i: np.hypot(i[2] - rc[0], i[3] - rc[1]))[0]; rep, kept_n = ring_counts(x, mk, a.iou)
            rows.append(dict(day=day, snap=snap, area=x["area"], rings_json=int(x.get("rings") or 0), rings_rep=rep, rings_nms=kept_n))
    R = pd.DataFrame(rows); print(f"rings rebuilt from viz.boxes == JSON rings: {(R.rings_rep == R.rings_json).sum()}/{len(R)} islands; NMS@{a.iou} changes {(R.rings_nms != R.rings_json).sum()} islands")
    I = I.merge(R[["snap", "area", "rings_nms"]], on=["snap", "area"], how="left"); F = pd.read_csv(os.path.join(V.OUT, "frames.csv"), dtype={"snap": str})
    def score(e, t):
        d = np.round(np.asarray(e, float)) - np.asarray(t, float); return f"exact {np.mean(d == 0):4.0%} ±1 {np.mean(abs(d) <= 1):4.0%} ±2 {np.mean(abs(d) <= 2):4.0%} MAE {np.mean(abs(d)):.2f}"
    for nm in (False, True):
        J = I.copy()
        if nm: J["rings"] = J["rings_nms"]
        hd = [None if pd.isna(h) else int(h) for h in pd.to_numeric(J.heads, errors="coerce")]
        J["ro2"] = [ro(int(r), h) for r, h in zip(J.rings, hd)]; J["or2"] = [sense(r)[1] for _, r in J.iterrows()]
        g = J.groupby("snap")[["ro2", "or2"]].sum().reset_index(); o = F.merge(g, on="snap", how="left").fillna({"ro2": 0, "or2": 0})
        for d in (1024, 1027):
            x = o[o.day == d]; print(f"{'NMS ' if nm else 'app '}rings {d}: readout {score(x.ro2, x.truth)} | orientation {score(x.or2, x.truth)}")
    R.to_csv(os.path.join(V.OUT, f"ring_nms_{a.iou}.csv"), index=False)
    ch = R[R.rings_nms != R.rings_json].merge(F[["snap", "truth", "n_isl"]], on="snap"); print(ch.to_string())
