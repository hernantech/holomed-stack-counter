#!/usr/bin/env python3
"""Validate H95b R1 on an app replay of Sean's 10-29 evening recording: rebuild each count's last read from runs/<run>/counts/*.json,
apply the ratchet lean rule per island, add the lifts to the shown total, score with score_session's matching. Usage: validate_ratchet.py runs/<run>"""
import json, os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import app as APP
from vote import lean_ratchet
run = sys.argv[1]
H = [h for h in json.load(open(os.path.join(run, "history.json"))) if h.get("kind", "auto") == "auto" and h.get("src_pts") is not None]
S = json.load(open(os.path.join(run, "score_session.json")))
assert len(H) == len(S), (len(H), len(S))
J = sorted(glob.glob(os.path.join(run, "counts", "live_*_cam102.json")), key=lambda p: int(os.path.basename(p).split("_")[1]))
names = [os.path.basename(p)[:-5] for p in J]
rows = []
for h, s in zip(H, S):
    k0 = names.index(h["first_frame"][:-4]); last = J[k0 + h["n_reads"] - 1]
    isl = APP.summarise(json.load(open(last)), (1080, 1920))["islands"]
    fired = lean_ratchet(isl, shown=h['total']); lift = sum(n - e for _, e, n, _ in fired)
    rows.append(dict(s, lean=h["total"] + lift, lift=lift, fired=fired))
def m(v, k): return sum(abs(r[k] - r["truth"]) for r in v) / len(v)
ok = [r for r in rows if r["gap"] <= 30]
print(f"{run}: counts {len(ok)}, rule fired on {sum(1 for r in ok if r['fired'])} count(s), lifted {sum(1 for r in ok if r['lift'])}")
print(f"  shown {m(ok, 'app'):.3f} -> with ratchet lean {m(ok, 'lean'):.3f}")
for r in ok:
    if r["fired"]: print(f"   t {r['t']} truth {r['truth']} shown {r['app']} -> {r['lean']} fired {r['fired']}")
json.dump(rows, open(os.path.join(run, "validate_ratchet.json"), "w"), indent=1)
