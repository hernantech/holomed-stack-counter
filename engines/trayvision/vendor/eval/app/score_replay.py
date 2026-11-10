#!/usr/bin/env python3
"""Score an app REPLAY run of the 10-29 session against Sean's truth.
Each count carries src_pts (seconds into the replayed raw.mp4 of its first frame); wall = WALL0 + pts (r2 cam102: 1793295607,
from the session states.csv). The state whose [start_wall, end_wall] holds that wall is the one counted; truth =
per_state_truthnow.csv 'truth' (the score_truth keying); --ref gives the offline median3 for the same state.
Columns: first = the job's first frame alone (no vote); vote = per-island mode (what the app shows); modeT = mode of the frame totals.
Only the first job per state is scored; snapshots are listed but not scored. Usage: python3 score_replay.py runs/<run>"""
import argparse, csv, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); SES = os.path.join(HERE, "..", "heads", "results", "live_session_2026-10-29")
ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--wall0", type=float, default=1793295607); ap.add_argument("--rec", default="r2")
ap.add_argument("--ref", default="per_state_truth_h54_poly+drop.csv", help="offline per-state scoring file for the comparison column (median3 + tray polygon + zero-hinge drop, the H54 run)")
a = ap.parse_args()
states = [r for r in csv.DictReader(open(os.path.join(SES, "states.csv"))) if r["rec"] == a.rec]
truth = {r["state_id"]: r for r in csv.DictReader(open(os.path.join(SES, "per_state_truthnow.csv")))}
ref = {r["state_id"]: r for r in csv.DictReader(open(os.path.join(SES, a.ref)))}
hist = json.load(open(os.path.join(a.run, "history.json")))
rows = []; seen = set()
for h in hist:
    if h.get("src_pts") is None: continue
    w = a.wall0 + h["src_pts"]
    st = next((s for s in states if float(s["start_wall"]) - 0.5 <= w <= float(s["end_wall"]) + 0.5), None)
    sid = st["state_id"] if st else "-"; t = truth.get(sid, {})
    tv = int(t["truth"]) if t.get("truth", "") not in ("", None) else None
    kind = h.get("kind", "auto"); dup = (sid in seen) or sid == "-"
    rows.append(dict(kind=kind, pts=h["src_pts"], state=sid, truth=tv, vote=h["total"], first=h.get("first", h["total"]), modeT=h.get("mode_frames", h["total"]),
                     reads=h.get("frame_totals", [h["total"]]), offline=ref.get(sid, {}).get("med3_total") or "", secs=h["secs"], still_to_count=h["still_to_count"],
                     job_secs=h.get("job_secs"), scored=(kind == "auto" and tv is not None and not dup)))
    if kind == "auto" and sid != "-": seen.add(sid)
print(f"{'kind':>8} {'pts':>6} {'state':>6} {'truth':>5} {'first':>5} {'vote':>4} {'modeT':>5} {'reads':>9} {'offl':>4} {'s/frame':>7} {'job s':>6} {'still->final s':>14}")
for r in rows:
    print(f"{r['kind']:>8} {r['pts']:6.1f} {r['state']:>6} {str(r['truth']):>5} {r['first']:5d} {r['vote']:4d} {str(r['modeT']):>5} {','.join(map(str, r['reads'])):>9} {r['offline']:>4} {r['secs']:7.1f} {str(r['job_secs']):>6} {r['still_to_count']:14.1f}{'' if r['scored'] or r['kind'] != 'auto' else '  (not scored: no state / same state again)'}")
sc = [r for r in rows if r["scored"]]
def stat(k):
    e = [r[k] - r["truth"] for r in sc]; n = len(e)
    return f"exact {sum(x == 0 for x in e)}/{n}, within 1 {sum(abs(x) <= 1 for x in e)}/{n}, MAE {sum(abs(x) for x in e) / n:.2f}"
if sc:
    print(f"\nstates scored {len(sc)} (automatic mode, first job per state)")
    for k, lab in (("first", "first frame only"), ("vote", "per-island mode (shown)"), ("modeT", "mode of frame totals")): print(f"  {lab:26s} {stat(k)}")
    m3 = [r for r in sc if r["offline"] != ""]
    if m3: print(f"  {'offline median3 (ref)':26s} MAE {sum(abs(int(float(r['offline'])) - r['truth']) for r in m3) / len(m3):.2f} on {len(m3)} of these states")
    print(f"  reads per job: {[len(r['reads']) for r in sc]}")
json.dump(rows, open(os.path.join(a.run, "score.json"), "w"), indent=1)
