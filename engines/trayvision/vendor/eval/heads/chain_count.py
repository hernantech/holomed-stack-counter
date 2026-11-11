"""chain_count.py — counting-by-explanation for ONE island (Sean's design, 2026-10-25/26).
Input: landmarks = list of (cls, [x0,y0,x1,y1], conf) in island-crop pixels; classes = ring_metal ring_hole shank_gap shank_profile boxlock tip.
A tool is a chain ring -> (boxlock) -> shank -> tip along ITS OWN axis (tools in a stack are near-parallel, but the island's principal
axis is not the tool axis — a tool's tip and ring can sit 300 px apart across the island axis, measured on C0019). So linking is
tip<->ring PAIRING with a consistent tool length, shank/boxlock/hole attached when they lie on the tip->ring segment.
  P(chain) = 1 - prod_k (1 - p_k) over landmark types in the chain (p_k = measured precision of class k; defaults below)
  count = round(sum_chains P(chain)); confident mass = chains with >= 2 types; flag when single-landmark mass >= 1.0
No detector in this file: tested with oracle landmarks first (chain_count_oracle.py)."""
import numpy as np

CLASSES = ["ring_metal", "ring_hole", "shank_gap", "shank_profile", "boxlock", "tip", "hinge"]
DEFAULT_P = {"ring_metal": 0.85, "ring_hole": 0.9, "shank_gap": 0.8, "shank_profile": 0.6, "boxlock": 0.7, "tip": 0.8, "hinge": 0.7}

def _c(b): return np.array([(b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0])
def _seg_dist(p, a, b):
    ab = b - a; t = float(np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-9), 0, 1)); return float(np.linalg.norm(p - (a + t * ab))), t

def count_island(landmarks, p=None, debug=False, gap_onedge=0.5):
    p = {**DEFAULT_P, **(p or {})}
    if not landmarks: return dict(count=0, mass=0.0, confident=0.0, single=0.0, flag=False, chains=[])
    L = [dict(i=i, cls=CLASSES[k], c=_c(b), w=b[2] - b[0], h=b[3] - b[1], conf=conf) for i, (k, b, conf) in enumerate(landmarks)]
    tips = [x for x in L if x["cls"] == "tip"]; rings = [x for x in L if x["cls"] == "ring_metal"]
    mids = [x for x in L if x["cls"] in ("shank_profile", "shank_gap", "boxlock", "hinge")]; holes = [x for x in L if x["cls"] == "ring_hole"]   # hinge (class 6, 2026-10-28) rides the tip->ring segment like a boxlock
    # FLAT tools show their rings as HOLES, often with no arc labelled at all (Sean's C0020 frame, 2026-10-27): a hole with no ring_metal
    # within 1.5 lanes is promoted to a ring anchor so tip<->ring pairing can happen; it keeps its own class for the probability.
    lane0 = float(np.median([max(x["w"], x["h"]) for x in tips] or [max(x["w"], x["h"]) for x in L])) * 0.8 + 8
    # Sean's frame live_061449 (2026-10-27): an arc INSIDE / on the rim of a labelled hole is the SAME ring (a leaning flat ring shows
    # both) — merge it into the hole instead of letting it float as a lone 0.85 anchor. Arc centre within 0.6 of the hole's size.
    same_ring = set()
    for r in rings:
        for h in holes:
            if np.linalg.norm(h["c"] - r["c"]) < 0.6 * max(h["w"], h["h"]) + 4: same_ring.add(r["i"]); break
    rings = [r for r in rings if r["i"] not in same_ring]
    promoted = [h for h in holes if not any(np.linalg.norm(h["c"] - r["c"]) < 1.5 * lane0 for r in rings)]
    # a flat tool has TWO holes side by side: merge mutual-nearest hole pairs closer than 2.5 lanes into ONE anchor at their midpoint
    merged = []; usedh = set()
    # Sean's rule (2026-10-27, live_20261024_053716): a flat tool's two holes FLANK its boxlock. When two tools cross, mutual-nearest
    # pairs a hole of A with a hole of B; so first pair holes through boxlocks (two nearest holes within 2.5 lanes on opposite sides,
    # angle between them > 90 deg), then fall back to mutual-nearest for the rest.
    for bl in [x for x in mids if x["cls"] == "boxlock"]:
        near = sorted((np.linalg.norm(h["c"] - bl["c"]), i) for i, h in enumerate(promoted) if i not in usedh and np.linalg.norm(h["c"] - bl["c"]) < 2.5 * lane0)
        for a_ in range(len(near)):
            for b_ in range(a_ + 1, len(near)):
                i, j = near[a_][1], near[b_][1]; va, vb = promoted[i]["c"] - bl["c"], promoted[j]["c"] - bl["c"]
                if np.dot(va, vb) < 0:
                    m = dict(promoted[i]); m["c"] = (promoted[i]["c"] + promoted[j]["c"]) / 2; merged.append(m); usedh.update({i, j}); break
            else: continue
            break
    for i, h in enumerate(promoted):
        if i in usedh: continue
        d = [(np.linalg.norm(h["c"] - o["c"]), j) for j, o in enumerate(promoted) if j != i and j not in usedh]
        if d:
            dist, j = min(d); back = min((np.linalg.norm(promoted[j]["c"] - o["c"]), k) for k, o in enumerate(promoted) if k != j and k not in usedh)[1]
            if dist < 2.5 * lane0 and back == i:
                m = dict(h); m["c"] = (h["c"] + promoted[j]["c"]) / 2; merged.append(m); usedh.update({i, j}); continue
        merged.append(h); usedh.add(i)
    rings = rings + merged; holes = [h for h in holes if h not in promoted]
    lane = float(np.median([max(x["w"], x["h"]) for x in tips] or [max(x["w"], x["h"]) for x in L])) * 0.8 + 8
    used = set(); chains = []
    # --- 1. tip<->ring pairs with a consistent tool length -------------------------------------------------
    if tips and rings:
        d = np.array([[np.linalg.norm(t["c"] - r["c"]) for r in rings] for t in tips])
        # tool length: NOT "nearest ring" (that is a neighbour's ring, 19–327 px on C0018 vs the true ~830). Use pairs that a
        # shank/boxlock supports (lies on the tip->ring segment at 20–85 % of its length); fall back to the island's extent.
        support = {}
        for ti, t in enumerate(tips):
            for ri, r in enumerate(rings):
                n = sum(1 for m in mids if (lambda ds: ds[0] < max(lane, 0.08 * d[ti, ri]) and 0.2 < ds[1] < 0.85)(_seg_dist(m["c"], t["c"], r["c"])))
                if n: support[(ti, ri)] = n
        if support:
            Lest = float(np.median([d[k] for k in support]))
        else:
            allc = np.array([x["c"] for x in L]); Lest = 0.9 * float(max(np.linalg.norm(a - b) for a in allc for b in allc))
        # 2026-10-28 (Sean's chain render on a 22-stack showed CROSSED chains): in a stack of identical tools every cross pair has the
        # right LENGTH, so length alone cannot pick partners. Add the tool DIRECTION: the stack axis = tips' centroid -> rings' centroid
        # (tools in a stack are near-parallel); a candidate pair must point along it (< 35 deg) and loses score with its angle. Then
        # assign pairs as a best overall one-to-one matching (Hungarian) instead of first-come.
        axis = np.mean([r["c"] for r in rings], 0) - np.mean([t["c"] for t in tips], 0); axis = axis / (np.linalg.norm(axis) + 1e-9)
        ANG_MAX = 35.0; BIG = 1e6; cost = np.full((len(tips), len(rings)), BIG)
        for ti, t in enumerate(tips):
            for ri, r in enumerate(rings):
                if abs(d[ti, ri] - Lest) > 0.3 * Lest: continue
                v = (r["c"] - t["c"]) / (d[ti, ri] + 1e-9); ang = float(np.degrees(np.arccos(np.clip(np.dot(v, axis), -1, 1))))
                if ang > ANG_MAX: continue
                cost[ti, ri] = -(support.get((ti, ri), 0) * 2 - abs(d[ti, ri] - Lest) / Lest - ang / 25.0)
        try:
            from scipy.optimize import linear_sum_assignment
            rr, cc = linear_sum_assignment(cost); cands = sorted(((-cost[i, j], i, j) for i, j in zip(rr, cc) if cost[i, j] < BIG), reverse=True)
        except Exception:
            cands = sorted(((-cost[i, j], i, j) for i in range(len(tips)) for j in range(len(rings)) if cost[i, j] < BIG), reverse=True)
        for score, ti, ri in cands:
            t, r = tips[ti], rings[ri]
            if ("t", ti) in used or ("r", ri) in used: continue
            members = [t, r]; types = {"tip", r["cls"]}
            for m in mids:
                if ("m", m["i"]) in used: continue
                dist, s = _seg_dist(m["c"], t["c"], r["c"])
                if dist < max(lane, 0.08 * d[ti, ri]) and 0.1 < s < 0.95 and m["cls"] not in types:   # tolerance scales with tool length (long flat tools)
                    members.append(m); types.add(m["cls"]); used.add(("m", m["i"]))
            nh = 0
            for hsk in sorted(holes, key=lambda h: np.linalg.norm(h["c"] - r["c"])):  # a hole near the ring belongs to this tool (flat state) → second rim likely too
                if ("h", hsk["i"]) in used or nh >= 1: continue   # a tool has TWO rings: the anchor + at most ONE more (live_061449: a chain swallowed 4 holes)
                if np.linalg.norm(hsk["c"] - r["c"]) < 2.5 * lane: members.append(hsk); types.add("ring_hole"); used.add(("h", hsk["i"])); nh += 1
            used.add(("t", ti)); used.add(("r", ri)); chains.append(dict(types=types, members=members))
    # --- 2. leftovers. Majority tool direction + length from the formed pairs lets a ring+shank (tip hidden) or tip+shank
    #        (ring hidden) still link as one tool; whatever remains is a single-landmark weak chain. ---------------------
    dirs = [(ch["members"][1]["c"] - ch["members"][0]["c"]) for ch in chains if len(ch["members"]) >= 2 and "tip" in ch["types"] and "ring_metal" in ch["types"]]
    if dirs:
        v = np.mean([x / (np.linalg.norm(x) + 1e-9) for x in dirs], 0); v /= (np.linalg.norm(v) + 1e-9)  # tip -> ring
        Lest_ = float(np.median([np.linalg.norm(x) for x in dirs]))
    else:
        v = None
    def attach_mids(anchor, from_tip):
        got = []
        for m in mids:
            if ("m", m["i"]) in used or v is None: continue
            # expected shank position: 0.57 of the way from tip to ring (measured on masks)
            exp = anchor["c"] + (v if from_tip else -v) * 0.57 * Lest_
            if np.linalg.norm(m["c"] - exp) < max(lane, 0.25 * Lest_): got.append(m); used.add(("m", m["i"]))
        return got
    for ti, t in enumerate(tips):
        if ("t", ti) in used: continue
        ms = attach_mids(t, True); chains.append(dict(types={"tip", *{m["cls"] for m in ms}}, members=[t, *ms])); used.add(("t", ti))
    ring_mids = {}
    for ri, r in enumerate(rings):
        if ("r", ri) in used: continue
        ring_mids[ri] = attach_mids(r, False)
    # Sean's rule (2026-10-27): a boxlock is the CONNECTOR between a tool's two rings — it lives at the ring end, so attach a lone boxlock
    # to the chain whose ring anchor is nearest (within 3 lanes); a lone shank near a chain's tip is that tool's jaw-side shank.
    for m in mids:
        if ("m", m["i"]) in used or m["cls"] == "shank_gap": continue
        best, bd = None, 3.0 * lane
        for ch in chains:
            if m["cls"] in ch["types"]: continue
            tt = [x for x in ch["members"] if x["cls"] == "tip"]; rr = [x for x in ch["members"] if x["cls"] in ("ring_metal", "ring_hole")]
            if not (tt and rr): continue                      # only chains with a known tip->ring axis can absorb a stray landmark
            dist, sp = _seg_dist(m["c"], tt[0]["c"], rr[0]["c"])   # dist = across the tool's own axis, sp = position along it (0 tip .. 1 ring)
            if m["cls"] == "boxlock":
                ok = dist < 1.5 * lane and 0.6 < sp <= 1.0 + 1e-6 and float(np.linalg.norm(m["c"] - rr[0]["c"])) < 3.0 * lane
            else:
                ok = dist < 1.0 * lane and sp < 0.6                 # jaw-side shank: ON the tool's axis, tip half — a stray shank off-axis is another tool
            if ok and dist < bd: best, bd = ch, dist
        if best is not None: best["members"].append(m); best["types"].add(m["cls"]); used.add(("m", m["i"]))
    for m in mids:
        if ("m", m["i"]) in used: continue
        if m["cls"] == "shank_gap": continue   # a gap is drape BETWEEN tools: evidence about neighbours, never a tool by itself (Sean's C0019 frame, 2026-10-27)
        # a stray shank/boxlock near an existing tip->ring segment is that tool's (curved shanks sit off the straight segment);
        # only a shank near nothing becomes its own weak chain
        best, bd = None, max(2.0 * lane, 0.12 * (Lest_ if dirs else lane * 10))
        for ch in chains:
            if m["cls"] in ch["types"] or not ("tip" in ch["types"] and "ring_metal" in ch["types"]): continue
            t = next(x for x in ch["members"] if x["cls"] == "tip"); r = next(x for x in ch["members"] if x["cls"] == "ring_metal")
            dist, s = _seg_dist(m["c"], t["c"], r["c"])
            if dist < bd and 0.1 < s < 0.95: best, bd = ch, dist
        if best is not None:
            best["members"].append(m); best["types"].add(m["cls"]); used.add(("m", m["i"])); continue
        chains.append(dict(types={m["cls"]}, members=[m])); used.add(("m", m["i"]))
    free_r = [ri for ri in range(len(rings)) if ("r", ri) not in used]
    while free_r:
        ri = free_r.pop(0); r = rings[ri]; members = [r, *ring_mids.get(ri, [])]; types = {r["cls"], *{m["cls"] for m in ring_mids.get(ri, [])}}
        # second rim of the same flat tool: another free ring within 2.2 lanes with a hole between
        for rj in list(free_r):
            if np.linalg.norm(rings[rj]["c"] - r["c"]) < 2.2 * lane and any(_seg_dist(h["c"], r["c"], rings[rj]["c"])[0] < lane for h in holes):
                members.append(rings[rj]); free_r.remove(rj); break
        for hsk in holes:
            if ("h", hsk["i"]) in used: continue
            if np.linalg.norm(hsk["c"] - r["c"]) < 2.5 * lane: members.append(hsk); types.add("ring_hole"); used.add(("h", hsk["i"]))
        chains.append(dict(types=types, members=members))
    # Sean's rule (2026-10-27, live_20261024_053626): a gap is ambiguous — inside a flat tool, or a lane BETWEEN leaning on-edge tools.
    # The ring end disambiguates: a chain whose rings show as HOLES is flat (gap = full weight); a chain with arcs only / no ring is
    # on edge, where cloth lanes are between tools, so its gap counts at p * gap_onedge. Gaps never seed, so this only trims chain P.
    def _pk(ch, t): return p[t] * (gap_onedge if (t == "shank_gap" and "ring_hole" not in ch["types"]) else 1.0)
    out = [dict(P=1.0 - float(np.prod([1.0 - _pk(ch, t) for t in ch["types"]])), types=sorted(ch["types"]), n=len(ch["members"]), idx=[m["i"] for m in ch["members"]]) for ch in chains]
    mass = sum(ch["P"] for ch in out); confident = sum(ch["P"] for ch in out if len(ch["types"]) >= 2); single = mass - confident
    return dict(count=int(round(mass)), mass=mass, confident=confident, single=single, flag=single >= 1.0, chains=out, lane=lane)

if __name__ == "__main__":
    lm = []
    for u in (0, 60, 120):
        lm += [(0, [u, 0, u + 40, 40], 0.9), (3, [u + 5, 100, u + 35, 300], 0.8)]
        if u != 60: lm.append((5, [u + 10, 320, u + 30, 350], 0.9))
    r = count_island(lm); print(r["count"], round(r["mass"], 2), r["flag"], [c["types"] for c in r["chains"]])
