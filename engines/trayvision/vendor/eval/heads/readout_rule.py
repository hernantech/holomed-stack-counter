"""readout_rule.py — the per-island readout of record (2026-10-26) over HolomedStackCounter `qq.py image` JSONs, exactly as scored.
usage: python3 readout_rule.py --json <dir of *_count.json> --graded results/live_session_2026-10-24/snapshots_graded.csv [--min-area 3000] [--edge 0.08]
Gate (both conditions, per island): area >= min_area AND the ROI CENTRE ((x0+x1)/2, (y0+y1)/2 of stack["roi"], the 1.15x square) lies
inside the central frame: edge*W < cx < (1-edge)*W and edge*H < cy < (1-edge)*H, with W,H = 1920,1080 (raw cam102 PNG).
Readout per kept island: rings = int(stack["rings"] or 0); count = stack.get("count") (the rounded pool, None when the app skipped);
  if count is not None and rings <= 3 -> count
  elif rings > 0               -> rings
  else                         -> 1 if area > 3000 else 0      (a ring-less island is one tool)
Frame total = sum over kept islands; a frame with no JSON or no kept island reads 0 (never "refused").
THE BRANCHES ARE ORDERED. `count` wins whenever the app produced one and rings <= 3 — including ring-less islands that still got a
count; the area floor (= 1) applies ONLY when there is no count. Testing "rings == 0 -> 1" first is the natural misreading and
costs -0.50 bias / +0.15 MAE (found by the app-eval chat, 2026-10-26).
"""
import argparse, csv, glob, json, os, re, numpy as np

def frame_total(stacks, min_area=3000, edge=0.08, W=1920, H=1080):
    tot = 0; kept = 0
    for x in stacks:
        area = x.get("area", 0); x0, y0, x1, y1 = x["roi"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        if area < min_area: continue
        if cx < edge * W or cx > (1 - edge) * W or cy < edge * H or cy > (1 - edge) * H: continue
        kept += 1
        r = int(x.get("rings") or 0); c = x.get("count"); fl = 1 if area > 3000 else 0
        tot += c if (c is not None and r <= 3) else (r if r > 0 else fl)
    return tot, kept

def profile_gate(reading, profile_peaks, strength, s_thr=0.45, dense=12):
    """Sean's orientation gate (2026-10-27, PROVISIONAL — chosen on the 97 live frames, validate on capture day).
    strength = max autocorrelation-at-pitch over the frame's kept islands (stack_profile_count.profile_count); > s_thr is a SENSED
    compact/flush stack (fired on 17/22 compact frames and 0/75 others on 10-24). Returns (count, state):
      compact sensed            -> profile peak count            (compact: ±1 100 % vs readout 82 %)
      readout >= dense          -> round(mean(readout, profile)) (dense band: ±1 69 % vs 31 %)
      else                      -> readout of record             (spread/fanned/small: readout already 80-100 %)
    Live 97 with this gate: exact 35 % / ±1 81 % / MAE 1.08 (readout alone 29 / 74 / 1.09)."""
    if strength > s_thr: return profile_peaks, "COMPACT"
    if reading >= dense: return int(round((reading + profile_peaks) / 2)), "DENSE"
    return reading, "open"

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", required=True); ap.add_argument("--graded", required=True)
    ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08); ap.add_argument("--out", default="")
    a = ap.parse_args()
    truth = {r["snapshot"]: r for r in csv.DictReader(open(a.graded))}
    have = {re.match(r"(\d+_\d+)_", os.path.basename(p)).group(1): p for p in glob.glob(os.path.join(a.json, "*_count.json"))}
    rows = []; kept_total = 0
    for snap in sorted(truth):
        st = json.load(open(have[snap]))["stacks"] if snap in have else []
        tot, kept = frame_total(st, a.min_area, a.edge); kept_total += kept
        rows.append(dict(snapshot=snap, state=truth[snap]["state"], truth=float(truth[snap]["truth_total"]), readout=tot, islands_kept=kept, islands_all=len(st)))
    t = np.array([r["truth"] for r in rows]); e = np.array([r["readout"] for r in rows], float); d = np.round(e) - t
    print(f"frames {len(rows)} islands kept {kept_total}  exact {np.mean(d == 0):.0%}  ±1 {np.mean(np.abs(d) <= 1):.0%}  ±2 {np.mean(np.abs(d) <= 2):.0%}  MAE {np.mean(np.abs(d)):.2f}  bias {np.mean(d):+.2f}")
    for lo, hi in [(1, 3), (4, 7), (8, 12), (13, 99)]:
        s = (t >= lo) & (t <= hi); print(f"  {lo:2d}-{hi:2d}: n={s.sum():3d} exact {np.mean(d[s] == 0):.0%} ±1 {np.mean(np.abs(d[s]) <= 1):.0%} MAE {np.mean(np.abs(d[s])):.2f} bias {np.mean(d[s]):+.2f}")
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
