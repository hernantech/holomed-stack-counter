"""grade_qq_batch.py — grade a folder of HolomedStackCounter `qq.py image --auto` outputs against the live-session truth.
usage: python3 grade_qq_batch.py --json <dir with *_count.json> --graded results/live_session_2026-10-24/snapshots_graded.csv --tag v021_new [--out csv]
Per frame: total = sum of counted stacks' readout (first of: shown, count, pool rounded), refusal = all stacks skipped / no stack.
Reports exact / ±1 / ±2 / MAE / bias on answered frames, refusal rate by truth band, and the same for the v0.1.0 live display (app_total).
"""
import argparse, csv, glob, json, os, re, numpy as np

def readout(st):
    for k in ("shown", "count", "pool", "count_raw"):
        v = st.get(k)
        if isinstance(v, (int, float)) and v is not None: return float(v)
    return None

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--json", required=True); ap.add_argument("--graded", required=True)
    ap.add_argument("--tag", default="run"); ap.add_argument("--out", default="")
    a = ap.parse_args()
    truth = {r["snapshot"]: r for r in csv.DictReader(open(a.graded))}
    rows = []
    have = {re.match(r"(\d+_\d+)_", os.path.basename(jp)).group(1): jp for jp in glob.glob(os.path.join(a.json, "*_count.json"))}
    for snap, tr in sorted(truth.items()):
        jp = have.get(snap)
        d = json.load(open(jp)) if jp else {"stacks": []}  # no json = Phase 1 found no stack = a refusal
        stacks = d.get("stacks", []); vals = [readout(s) for s in stacks if not s.get("skipped")]
        vals = [v for v in vals if v is not None]
        total = sum(vals) if vals else None
        rows.append(dict(snapshot=snap, truth=float(tr["truth_total"]), state=tr["state"], n_stacks=len(stacks), n_skipped=sum(1 for s in stacks if s.get("skipped")),
                         rings=sum(int(s.get("rings") or 0) for s in stacks), total=total, v010_live=float(tr["app_total"]) if tr["app_total"] not in ("", None) else None))
    t = np.array([r["truth"] for r in rows]); ans = np.array([r["total"] is not None for r in rows])
    print(f"[{a.tag}] frames {len(rows)}  answered {ans.sum()} ({ans.mean():.0%})  refused {(~ans).sum()} ({(~ans).mean():.0%})")
    for lo, hi in [(1, 3), (4, 7), (8, 12), (13, 99)]:
        s = (t >= lo) & (t <= hi); print(f"   truth {lo:2d}-{hi:2d}: n={s.sum():3d} refused {(~ans[s]).mean():.0%}" if s.any() else "")
    def score(name, est):
        sel = np.array([e is not None for e in est]); e = np.array([x for x in est if x is not None], float); tt = t[sel]; d = np.round(e) - tt
        print(f"   {name:28s} n={len(e):3d} exact {np.mean(d == 0):.0%}  ±1 {np.mean(np.abs(d) <= 1):.0%}  ±2 {np.mean(np.abs(d) <= 2):.0%}  MAE {np.mean(np.abs(d)):.2f}  bias {np.mean(d):+.2f}")
        for lo, hi in [(1, 3), (4, 7), (8, 12), (13, 99)]:
            s = (tt >= lo) & (tt <= hi)
            if s.any(): print(f"      {lo:2d}-{hi:2d}: n={s.sum():3d} exact {np.mean(d[s] == 0):.0%} ±1 {np.mean(np.abs(d[s]) <= 1):.0%} MAE {np.mean(np.abs(d[s])):.2f} bias {np.mean(d[s]):+.2f}")
    score(f"{a.tag} (answered frames)", [r["total"] for r in rows])
    score("v0.1.0 live display (same frames)", [r["v010_live"] for r in rows])
    # refusal-as-miss: count a refusal as 0 so the two are comparable on all frames
    score(f"{a.tag} raw ring boxes (sum over stacks)", [float(r["rings"]) if r["n_stacks"] else None for r in rows])
    score(f"{a.tag} refusal counted as 0", [r["total"] if r["total"] is not None else 0.0 for r in rows])
    if a.out:
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    main()
