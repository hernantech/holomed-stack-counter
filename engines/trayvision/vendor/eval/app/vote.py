"""Multi-frame vote for the live app (2026-10-30, Sean): up to 3 reads of the same tray, each through the full cascade.
Per island: islands are matched across reads by centre; an island's read in one frame is the median of its sources
(gate, hinge, landmark median) — the per-island form of median3 — and its final = the MODE of its reads (median if all differ).
An island seen in fewer than half the reads is dropped; 'other' (classifier) by majority of its reads; other islands count 0.
The mode of the frame totals is logged alongside for comparison (the 10-29 audit: last frame 0.49 vs mode of frames 0.43)."""
import collections
import numpy as np

MATCH = 0.08   # max centre distance, as a fraction of frame width/height


def mode_or_median(v):
    v = [int(x) for x in v if x is not None]
    if not v: return None
    c = collections.Counter(v).most_common()
    if len(c) == 1 or c[0][1] > c[1][1]: return c[0][0]
    return int(np.floor(float(np.median(v)) + 0.5))


def island_read(e):
    if e.get("other"): return 0
    s = [x for x in (e.get("count"), e.get("hinge"), e.get("lm_median")) if x is not None]
    return int(np.floor(float(np.median(s)) + 0.5)) if s else 0


def vote(reads, mode="island"):
    """reads = list of summarise() dicts (same tray). Returns a summary dict in the same shape, plus vote fields.
    mode: island = per-island mode (below); totals = mode of the frame totals; last = the last read as it is (2026-10-30: the last frame
    scored best WITHOUT the gate-outlier rule on Sean's live 10-29 evening counts, 0.71 vs vote 0.73 vs first 0.90; WITH the rule the
    per-island vote wins, 0.61 vs 0.63 live and 0.93 vs 0.98 on the CPU replay, so island stays the app default)."""
    if mode in ("last", "totals") and len(reads) > 1:
        ft = [r["total"] for r in reads]; out = dict(reads[-1])
        if mode == "totals": out["total"] = mode_or_median(ft)
        out["vote"] = dict(n=len(reads), frame_totals=ft, mode_frames=mode_or_median(ft), island_total=None, mode=mode); return out
    if len(reads) == 1:
        r = dict(reads[0]); r["vote"] = dict(n=1, frame_totals=[r["total"]], mode_frames=r["total"], island_total=None); return r
    clusters = []   # each: list of (read index, island)
    for ri, r in enumerate(reads):
        for e in r["islands"]:
            best = None; bd = MATCH
            for c in clusters:
                if any(m[0] == ri for m in c): continue
                cx = np.mean([m[1]["cx"] for m in c]); cy = np.mean([m[1]["cy"] for m in c]); d = max(abs(cx - e["cx"]), abs(cy - e["cy"]))
                if d < bd: best, bd = c, d
            (best.append((ri, e)) if best is not None else clusters.append([(ri, e)]))
    kmax = max(len(r["islands"]) for r in reads)   # 0.4.2e: never more islands than any single read saw; merge the closest pair that never share a read
    while len(clusters) > kmax:
        best = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if {m[0] for m in clusters[i]} & {m[0] for m in clusters[j]}: continue
                d = abs(np.mean([m[1]["cx"] for m in clusters[i]]) - np.mean([m[1]["cx"] for m in clusters[j]])) + abs(np.mean([m[1]["cy"] for m in clusters[i]]) - np.mean([m[1]["cy"] for m in clusters[j]]))
                if best is None or d < best[0]: best = (d, i, j)
        if best is None: break
        clusters[best[1]] += clusters.pop(best[2])
    n = sum(1 for r in reads if r["islands"]) or len(reads); isl = []   # 0.4.2d: a read that found no island does not outvote reads that did
    for c in clusters:
        if len(c) * 2 < n: continue   # seen in fewer than half the reads
        ref = c[-1][1]; other = sum(1 for _, e in c if e.get("other")) * 2 > len(c)
        rd = [island_read(e) for _, e in c]; fin = 0 if other else mode_or_median(rd)
        e = dict(ref, cx=round(float(np.mean([m[1]["cx"] for m in c])), 4), cy=round(float(np.mean([m[1]["cy"] for m in c])), 4),
                 count=fin, other=other, reads=rd, n_seen=len(c), check=(not other) and (max(rd) - min(rd) > 1 or bool(ref.get("check"))))
        isl.append(e)
    isl.sort(key=lambda e: (e["cy"], e["cx"]))
    tot = int(sum(e["count"] for e in isl)); ft = [r["total"] for r in reads]
    out = dict(reads[-1]); out.update(islands=isl, total=tot, check=any(e["check"] for e in isl),
                                      vote=dict(n=n, frame_totals=ft, mode_frames=mode_or_median(ft), island_total=tot))
    return out


def gate_rule(s, mode="hinge"):
    """H71 gate-outlier rule, exactly as validated (live 10-29 evening per count 0.71 -> 0.63; 10-29 held-out per state 0.39 -> 0.38;
    never worse): on the count's tray totals (gate, rounded landmark median, hinge; from its last read, as recorded), if the gate is
    <= both others AND min(landmarks, hinge) - gate >= 2, show the hinge total; else the median3 / vote total as before.
    Islands where the same condition holds island by island are marked rule_hinge (display only)."""
    s["rule"] = None
    if mode == "off": return s
    for e in s.get("islands", []):
        g, l, h = e.get("count"), e.get("lm_median"), e.get("hinge")
        e["rule_hinge"] = (not e.get("other")) and None not in (g, l, h) and g <= min(round(l), h) and min(round(l), h) - g >= 2
    g, l, h = s.get("gate"), s.get("lm_median"), s.get("hinge_total")
    if None in (g, l, h): return s
    l = int(round(l))
    if g <= min(l, h) and min(l, h) - g >= 2:
        s["rule"] = dict(name="hinge", gate=g, landmarks=l, hinge=h, before=s["total"]); s["total"] = int(h)
    return s


H87_DIR = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "heads", "results", "h87_two_view_2026-10-29")


def cross_view(s, z, H, max_px=150.0, hinge_max=False, rule_mode="hinge"):
    """H87 (2026-10-30): match the zoom view's islands (z) to the wide view's (s) through the tray-plane homography H (zoom -> wide,
    1920x1080 px), Hungarian on centroids within max_px. Per wide island: zoom read + "views disagree" when the per-island reads
    (median of gate, hinge, landmark median) differ. Never changes the count unless hinge_max: then the hinge total becomes the sum of
    max(wide, zoom) hinge per matched island (H87: 10-29 -0.073 [-0.128, -0.018]; live -0.043, noise) and median3 + the gate rule are
    recomputed from the tray totals."""
    import numpy as np, cv2
    from scipy.optimize import linear_sum_assignment
    A = s.get("islands") or []; B = [e for e in (z.get("islands") or []) if not e.get("other")]
    match = {}
    if A and B:
        q = cv2.perspectiveTransform(np.float32([[e["cx"] * 1920, e["cy"] * 1080] for e in B]).reshape(-1, 1, 2), np.array(H, np.float64)).reshape(-1, 2)
        Dm = np.linalg.norm(np.float32([[e["cx"] * 1920, e["cy"] * 1080] for e in A])[:, None] - q[None], axis=2)
        for i, j in zip(*linear_sum_assignment(Dm)):
            if Dm[i, j] <= max_px: match[i] = (j, float(Dm[i, j]))
    n_dis = 0
    for i, e in enumerate(A):
        if i in match:
            b = B[match[i][0]]; e["zoom_read"] = island_read(b); e["zoom_hinge"] = b.get("hinge"); e["zoom_px"] = round(match[i][1], 1)
            e["views_disagree"] = (not e.get("other")) and e["zoom_read"] != island_read(e); n_dis += e["views_disagree"]
        else: e["zoom_read"] = None; e["views_disagree"] = False
    s["cross"] = dict(matched=len(match), wide=len(A), zoom=len(B), disagree=n_dis)
    if hinge_max and match and None not in (s.get("gate"), s.get("lm_median"), s.get("hinge_total")):
        hm = int(s["hinge_total"]) + sum(max(0, int(B[j].get("hinge") or 0) - int(A[i].get("hinge") or 0)) for i, (j, _) in match.items() if not A[i].get("other"))
        g, l = s["gate"], s["lm_median"]; m3 = int(np.floor(float(np.median([g, hm, l])) + 0.5))
        s["cross"].update(hinge_max=hm, before=s["total"]); s["total"] = m3; s["hinge_total"] = hm; gate_rule(s, rule_mode)
    return s


RATCHET = 4   # YOLO landmark class 4, machine name "boxlock", called the RATCHET (Sean 2026-10-30)


def island_prod(e):
    """H80/H95b per-island production estimate: hinge if the gate-outlier condition holds, else round-half-up median(gate, lm, hinge)."""
    import numpy as np
    g, l, h = e.get("count"), e.get("lm_median"), e.get("hinge")
    if None in (g, l, h): return None
    lr = int(round(l))
    if g <= min(lr, h) and min(lr, h) - g >= 2: return int(h)
    return int(np.floor(float(np.median([g, l, h])) + 0.5))


def lean_ratchet(islands, zoom_hinge=None, shown=None):
    """H95b R1 (R2 with zoom_hinge), per island of ONE read, tray scenes only: r = ratchet boxes (class 4 in the island's landmark
    detections) / max(est, 1), est = island_prod; if 0.15 < r < 0.40 and est >= 4 -> max(est, hinge[, zoom hinge]).
    shown = the count's shown total after median3 + gate-outlier (+ vote): with one counted island it is that island's est.
    Returns [(island index, est, new, r)] for the islands where it fires (new - est is the lift). Held out (h95b.md): 10-24 -0.091, 10-29 -0.033,
    live -0.024, 10-27 0; R6 bundles untouched with the rule off for bundles."""
    out = []; real = [e for e in islands if not e.get("other")]
    for i, e in enumerate(islands):
        if e.get("other"): continue
        est = int(shown) if (shown is not None and len(real) == 1) else island_prod(e)   # one island: its current count IS the shown count
        if est is None or est < 4: continue
        y = sum(1 for b in (e.get("lm_boxes") or []) if int(b[0]) == RATCHET); r = y / max(est, 1)
        if 0.15 < r < 0.40:
            hs = [int(e.get("hinge") or 0)] + ([int(zoom_hinge[i])] if zoom_hinge and zoom_hinge.get(i) is not None else [])
            new = max(est, *hs)
            out.append((i, est, new, round(r, 3)))
    return out
