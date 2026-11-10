"""fx_hand_gate.py — settled-frame recompute of the stack-clip cascade: a frame is SETTLED when the skin-pixel fraction (YCrCb skin band)
inside the biggest island's box (grown 15 %) is below --skin. Per clip: settled frames, decomposer mode/median, head mode on settled frames.
  python3 fx_hand_gate.py <frames_jpg_dir> <cascade_frames_json_dir> [--skin 0.01]"""
import argparse, glob, json, os, collections, statistics, csv
import cv2, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("jpg"); ap.add_argument("js"); ap.add_argument("--skin", type=float, default=0.01); ap.add_argument("--out", default=None); a = ap.parse_args()
ST = {"fx3_01": 3, "fx5_01": 5, "fx8_01": 8, "fx11_01": 11, "fx13_01": 13, "fx16_01": 16, "fx20_auto": 20}
def skin_frac(im, box):
    x0, y0, x1, y1 = box; w, h = x1 - x0, y1 - y0; x0, y0 = max(0, int(x0 - 0.15 * w)), max(0, int(y0 - 0.15 * h)); x1, y1 = min(im.shape[1], int(x1 + 0.15 * w)), min(im.shape[0], int(y1 + 0.15 * h))
    c = cv2.cvtColor(im[y0:y1, x0:x1], cv2.COLOR_BGR2YCrCb); m = cv2.inRange(c, (0, 135, 85), (255, 180, 135)); return float(m.mean() / 255)
by = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(a.js, "*.json"))):
    r = json.load(open(f)); isl = r["islands"]
    if not isl: continue
    big = max(isl, key=lambda i: i["area"]); im = cv2.imread(os.path.join(a.jpg, r["frame"] + ".jpg")); sf = skin_frac(im, big["bbox"])
    by[r["clip"]].append((sf, big["dec"], big["head"], r["frame"]))
rows = []
print(f"{'clip':<18} staged  settled/all  dec mode   dec med   dec p25-p75   head mode   | all-frames dec med")
for clip, L in sorted(by.items(), key=lambda kv: (ST[kv[0].rsplit('_cam', 1)[0]], kv[0])):
    st = ST[clip.rsplit("_cam", 1)[0]]; S = [x for x in L if x[0] < a.skin]; d = [x[1] for x in S]; h = [x[2] for x in S]; dall = [x[1] for x in L]
    if not d: print(f"{clip:<18} {st:>3}     0/{len(L)}  (no settled frames at skin<{a.skin})"); rows.append([clip, st, 0, len(L), "", "", "", "", statistics.median(dall)]); continue
    dm = collections.Counter(d).most_common(1)[0]; hm = collections.Counter(h).most_common(1)[0]; q = sorted(d)
    print(f"{clip:<18} {st:>3}     {len(S):>3}/{len(L):<3}   {dm[0]:>3} ({dm[1]:>2}x)   {statistics.median(d):>5}     {q[len(q)//4]:>3}-{q[3*len(q)//4]:<3}       {hm[0]:>3} ({hm[1]:>2}x)   | {statistics.median(dall)}")
    rows.append([clip, st, len(S), len(L), dm[0], statistics.median(d), f"{q[len(q)//4]}-{q[3*len(q)//4]}", hm[0], statistics.median(dall)])
if a.out:
    with open(a.out, "w", newline="") as f: w = csv.writer(f); w.writerow(["clip", "staged", "settled", "all", "dec_mode", "dec_median", "dec_p25_p75", "head_mode", "dec_median_all_frames"]); w.writerows(rows)
