"""oracle_hand_frames.py — chain_count oracle on every HAND-labelled frame in landmark_real_v1 (perfect landmarks, conf 1.0).
fx frames: islands from the Roboflow mask record (truth per island = masks); live frames: whole frame, truth from --truth 'stem=N,...'.
  python3 oracle_hand_frames.py [--gap-onedge 0.5] [--truth live_20261024_053506_cam102=2,...]"""
import sys, os, json, glob, argparse, collections, cv2, numpy as np; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chain_count import count_island
from derive_landmarks_from_masks import decode
ap = argparse.ArgumentParser(); ap.add_argument("--real", default="landmark_real_v1"); ap.add_argument("--gap-onedge", type=float, default=0.5); ap.add_argument("--truth", default=""); ap.add_argument("--stems", default="")
a = ap.parse_args(); R = a.real; truth = dict((k, int(v)) for k, v in (kv.split("=") for kv in a.truth.split(",") if kv))
st = json.load(open(f"{R}/status.json")); stems = a.stems.split(",") if a.stems else sorted(s for s, v in st.items() if v == "done")
print(f"{'frame':<34}{'truth':>6}{'oracle':>8}{'single':>8}  flag  per-island")
for stem in stems:
    im = next(iter(glob.glob(f"{R}/images/{stem}.*")), None)
    if not im: continue
    H, W = cv2.imread(im).shape[:2]; rows = [[float(x) for x in l.split()] for l in open(f"{R}/labels/{stem}.txt") if l.strip()]
    rp = f"{R}/records/{stem}.jpg.json"
    if os.path.exists(rp):
        masks = decode(json.load(open(rp)), H, W); u = np.zeros((H, W), np.uint8)
        for m in masks: u |= m
        _, grp = cv2.connectedComponents(cv2.dilate(u, np.ones((9, 9), np.uint8))); grp = cv2.dilate(grp.astype(np.uint16), np.ones((41, 41), np.uint8))
        tpi = collections.Counter(int(np.bincount(grp[m > 0]).argmax()) for m in masks); T = len(masks)
    else:
        grp = np.ones((H, W), np.uint16); tpi = {}; T = truth.get(stem, "?")
    per = collections.defaultdict(list)
    for r in rows:
        g = int(grp[min(H - 1, int(r[2] * H)), min(W - 1, int(r[1] * W))]) or 1
        per[g].append((int(r[0]), [(r[1] - r[3] / 2) * W, (r[2] - r[4] / 2) * H, (r[1] + r[3] / 2) * W, (r[2] + r[4] / 2) * H], 1.0))
    res = {g: count_island(lm, gap_onedge=a.gap_onedge) for g, lm in sorted(per.items())}
    tot = sum(r["count"] for r in res.values()); single = sum(r["single"] for r in res.values()); flag = any(r["flag"] for r in res.values())
    print(f"{stem:<34}{str(T):>6}{tot:>8}{single:>8.1f}  {'FLAG' if flag else '    '}  " + " ".join(f"{tpi.get(g, '?')}->{r['count']}" for g, r in res.items()))
