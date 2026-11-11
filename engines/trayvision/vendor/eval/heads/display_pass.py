"""display_pass.py — the on-screen layer after the per-frame count (2026-10-29, master).
Two validated rules, composed offline here and importable by live_loop:
  H38 PAIR  : two cameras on the same tray → fuse the two per-frame finals.  gate: MAX of the two (Round 6, 105 pairs: 0.93 vs best single 1.22);
              pool/bundled: MIN of the two (1.10 vs 1.19). Mechanism: occlusion hides rings (gate reads low → take max); the pool reads loose
              masks high (→ take min).
  H37 FLAG  : doubt the gate when the landmark chain AND the landmark feature median both differ from it by >1 on the SAME side
              (10-27: 19 % flagged, gate MAE 1.27 flagged / 0.37 unflagged, 3/5 misses caught; 10-24: 9 %, 1.22/0.61, 3/8).
Usage (offline):  python3 display_pass.py --a A/per_frame.csv [--b B/per_frame.csv --pair-rule max|min] [--landmarks e2e.csv] [--out dir]
Frames pair by stem with the camera id removed (fx11_01_cam102_0001 <-> fx11_01_cam129_0001). Landmarks join on the exact frame stem.
Scope of every printed number: tray total per frame, exact / ±1 / ±2 / MAE, n = frames with truth."""
import argparse, csv, os, re, sys
import numpy as np

CAM = re.compile(r"_cam\d+")
def pair_key(stem): return CAM.sub("", stem)

def fuse_pair(final_a, final_b, rule="max"):
    """H38. Either side may be None (camera dropped a frame) → the other wins."""
    if final_a is None: return final_b
    if final_b is None: return final_a
    return {"max": max, "min": min, "mean": lambda x, y: int(round((x + y) / 2.0))}[rule](final_a, final_b)

def landmark_flag(gate, refit, med):
    """H37 same-direction rule. Returns the flag text or ''. Never changes the count."""
    if gate is None or refit is None or med is None: return ""
    d1, d2 = refit - gate, med - gate
    if abs(d1) > 1 and abs(d2) > 1 and np.sign(d1) == np.sign(d2):
        return f"CHECK: landmarks read {'higher' if d1 > 0 else 'lower'} (chain {refit:g}, median {med:g} vs {gate:g})"
    return ""

def load(p):
    R = {}
    for r in csv.DictReader(open(p)):
        R[r["frame"]] = dict(final=int(round(float(r["final"]))) if r.get("final") not in (None, "") else None,
                             truth=float(r["truth"]) if r.get("truth") not in (None, "", "None") else None, raw=r)
    return R

def score(pairs, name):
    d = np.array([e - t for e, t in pairs if t is not None], float)
    if not len(d): print(f"{name:34s} n=0"); return
    print(f"{name:34s} n={len(d):<4d} {np.mean(d == 0) * 100:3.0f}/{np.mean(np.abs(d) <= 1) * 100:4.0f}/{np.mean(np.abs(d) <= 2) * 100:4.0f}/{np.mean(np.abs(d)):.2f}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True); ap.add_argument("--b", default=""); ap.add_argument("--pair-rule", default="max", choices=("max", "min", "mean"))
    ap.add_argument("--landmarks", default="", help="e2e csv with frame,truth,gate,refit,med columns (chain_refit_lm_v4c_2026-10-28/e2e_*.csv)")
    ap.add_argument("--out", default=""); ap.add_argument("--split-cams", action="store_true", help="--a holds both cameras; pair them by stem")
    a = ap.parse_args()
    A = load(a.a); rows = []
    print(f"# scope: tray total per frame, exact/±1/±2/MAE")
    if a.b or a.split_cams:
        # one file holding both cameras (Round 6 replays): A = the lower camera id per pair, B = the higher
        if a.split_cams or os.path.abspath(a.b) == os.path.abspath(a.a):
            groups = {}
            for k, v in A.items(): groups.setdefault(pair_key(k), []).append((k, v))
            A = {}; B = {}
            for g in groups.values():
                if len(g) != 2: continue
                (ka, va), (kb, vb) = sorted(g); A[ka] = va; B[kb] = vb
        else: B = load(a.b)
        Bk = {pair_key(k): (k, v) for k, v in B.items()}
        pa, pb, pf = [], [], []
        for k, v in A.items():
            m = Bk.get(pair_key(k))
            if not m: continue
            kb, vb = m
            if v["truth"] is None or vb["truth"] is None or v["truth"] != vb["truth"]: continue
            f = fuse_pair(v["final"], vb["final"], a.pair_rule)
            pa.append((v["final"], v["truth"])); pb.append((vb["final"], vb["truth"])); pf.append((f, v["truth"]))
            rows.append(dict(frame=pair_key(k), a=k, b=kb, final_a=v["final"], final_b=vb["final"], fused=f, truth=v["truth"]))
        score(pa, f"A alone ({os.path.basename(os.path.dirname(a.a)) or a.a})"); score(pb, "B alone"); score(pf, f"H38 pair {a.pair_rule}")
        agree = sum(1 for r in rows if r["final_a"] == r["final_b"]); print(f"cams agree on {agree}/{len(rows)} pairs")
    if a.landmarks:
        L = {r["frame"]: r for r in csv.DictReader(open(a.landmarks))}
        fl, un, miss, caught = [], [], 0, 0
        for k, v in A.items():
            r = L.get(k)
            if r is None or v["truth"] is None: continue
            gate = v["final"]; refit, med = float(r["refit"]), float(r["med"])
            if int(round(float(r["gate"]))) != gate: print(f"WARNING gate mismatch {k}: loop {gate} vs landmarks csv {r['gate']}", file=sys.stderr)
            txt = landmark_flag(gate, refit, med); err = abs(gate - v["truth"])
            (fl if txt else un).append((gate, v["truth"]))
            if err > 1: miss += 1; caught += bool(txt)
            rows.append(dict(frame=k, final=gate, truth=v["truth"], flag=txt))
        n = len(fl) + len(un)
        print(f"H37 flagged {len(fl)}/{n} = {len(fl) / max(n, 1) * 100:.0f} %"); score(fl, "gate on FLAGGED frames"); score(un, "gate on unflagged frames"); print(f"gate misses (|err|>1) caught {caught}/{miss}")
    if a.out and rows:
        os.makedirs(a.out, exist_ok=True); p = os.path.join(a.out, "display_pass.csv")
        keys = sorted({k for r in rows for k in r}); w = csv.DictWriter(open(p, "w", newline=""), fieldnames=keys); w.writeheader(); w.writerows(rows); print("wrote", p)

if __name__ == "__main__":
    main()
