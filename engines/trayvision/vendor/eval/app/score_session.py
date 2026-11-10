#!/usr/bin/env python3
"""Score an app replay of Sean's live 10-29 evening recording against his reconciled truth (reconcile.json, 49 counts).
Replay frame capture time = session start + OFFSET + video pts; OFFSET 3.5 s was measured by matching 6 recorded count frames
to the video (spread 0.2 s). Each new count is matched to the reconciled count whose frames are nearest in capture time.
Usage: python3 score_session.py runs/<replay> [--max-gap 30]"""
import argparse, json, os
REC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", "live_1029_1951_noflip", "recordings", "20261029_195522")
ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--offset", type=float, default=3.5); ap.add_argument("--max-gap", type=float, default=30.0)
a = ap.parse_args()
t0 = json.load(open(os.path.join(REC, "session.json")))["started"]; L = [json.loads(l) for l in open(os.path.join(REC, "counts.jsonl"))]
truth = {int(k): v["truth"] for k, v in json.load(open(os.path.join(REC, "reconcile.json"))).items() if v.get("truth") is not None}
HAND = {3, 5, 7, 18, 27, 30, 32}
ref = []   # (k, [capture times of its frames], truth, shown live)
for k, c in enumerate(L):
    if k not in truth: continue
    fr = [r["frame"] for r in c.get("reads") or []] or [os.path.basename(c["frame"])]
    ref.append((k, [int(f.split("_")[1]) / 1000 for f in fr], truth[k], c["total"]))
hist = [h for h in json.load(open(os.path.join(a.run, "history.json"))) if h.get("kind", "auto") == "auto" and h.get("src_pts") is not None]
rows = []
for h in hist:
    t = t0 + a.offset + h["src_pts"]
    k, ts, tv, live = min(ref, key=lambda r: min(abs(t - x) for x in r[1])); gap = min(abs(t - x) for x in ts)
    rows.append(dict(t=round(t - t0, 1), k=k, gap=round(gap, 1), truth=tv, app=h["total"], no_rule=h.get("no_rule", h["total"]), live=live,
                     rule=h.get("rule"), hand_k=k in HAND, skin=h.get("skin"), n=h.get("n_reads"),
                     last=(h.get("frame_totals") or [h["total"]])[-1], first=h.get("first", h["total"]), modeT=h.get("mode_frames", h["total"])))
ok = [r for r in rows if r["gap"] <= a.max_gap]
def mae(v, key): return sum(abs(r[key] - r["truth"]) for r in v) / len(v) if v else float("nan")
def ex(v, key): return f"exact {sum(r[key] == r['truth'] for r in v)}/{len(v)}, within 1 {sum(abs(r[key] - r['truth']) <= 1 for r in v)}/{len(v)}"
print(f"{'t s':>6} {'live#':>5} {'gap':>5} {'truth':>5} {'app':>4} {'noRule':>6} {'live':>4} {'reads':>5}")
for r in rows: print(f"{r['t']:6.1f} {r['k']:5d} {r['gap']:5.1f} {r['truth']:5d} {r['app']:4d} {r['no_rule']:6d} {r['live']:4d} {str(r['n']):>5}{'  RULE' if r['rule'] else ''}{'  (live count had a hand)' if r['hand_k'] else ''}{'  (too far, not scored)' if r['gap'] > a.max_gap else ''}")
nh = [r for r in ok if not r["hand_k"]]
print(f"\nnew counts {len(rows)}, scored (gap <= {a.max_gap:.0f} s) {len(ok)}, live counts matched {len({r['k'] for r in ok})}/{len(ref)}")
for lab, v in (("all scored", ok), ("matched to non-hand live counts", nh)):
    print(f"  {lab:32s} n {len(v):2d}: app {mae(v, 'app'):.2f} ({ex(v, 'app')}) · without rule {mae(v, 'no_rule'):.2f} · live app on the matched counts {mae(v, 'live'):.2f}")
print("\n  readings without the rule (frame totals are each frame's median3):")
for lab, v in (("all scored", ok), ("matched to non-hand live counts", nh), ("truth >= 6", [r for r in ok if r["truth"] >= 6])):
    print(f"  {lab:32s} n {len(v):2d}: " + " · ".join(f"{key} {mae(v, key):.2f}" for key in ("last", "first", "no_rule", "modeT")) + "   (no_rule = per-island vote)")
print("  live 10-29 evening, same four (n 49 / 43 no hands): last 0.71/0.65 · first 0.90/0.86 · vote 0.73/0.67 · modeT 0.76/0.70")
print("  reference (live, per count): shown 0.73 (n 49) · without hand counts 0.67 (n 43) · rule offline 0.61 / 0.53")
json.dump(rows, open(os.path.join(a.run, "score_session.json"), "w"), indent=1)
