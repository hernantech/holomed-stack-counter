r"""ring_arc_pairs.py — Sean's ring theory (2026-10-28, H18): rings in a stack are CUT by the neighbours but the circles do not move. Find ARCS on the
metal edges, give each a curvature sign (which side its circle centre lies, along the STACKING axis from the structure tensor), order them along the
stacking axis and PAIR the k-th "+" arc with the k-th "-" arc one ring DIAMETER apart (locked distance, ±tol). The k-th pair is one ring; unpaired arcs
are hidden rings. A seed dropped at each pair's centre "ripples" outward (36 rays to the first metal) and verifies the ring: hits at ~D/2 on both sides
= ring; the ellipse of the hits gives the lean (minor/major = cos lean); rays that hit early or never = the occluded part.
Per island: n_pairs, n_unpaired, lean per pair, verified fraction. Tools = pairs / rings-per-tool (2 for clamps). Scored vs truth per frame on the three
graded sets, next to CoLSR rings (from the qq JSON) and the readout.
usage: python3 ring_arc_pairs.py --frames DIR --labelmaps DIR --qq-json DIR --truth CSV --out DIR [--work-width 1920] [--rings-per-tool 2] [--sheet 12]
"""
import argparse, csv, glob, json, os, re, sys, cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orientation_equations import kept_islands
from tensor_chain_count import tensor_orientation

def ring_band(mk, axis_stack, D):
    """The RING END of the island: along the TOOL axis (perpendicular to the stacking axis) the end whose across-width is larger (rings are wide,
    jaws narrow). Returns a bool mask of the band within 1.6 D of that end."""
    ys, xs = np.where(mk > 0); P = np.stack([xs, ys], 1).astype(np.float64); tool = np.array([-axis_stack[1], axis_stack[0]])
    t = P @ tool; w = P @ axis_stack; t0, t1 = t.min(), t.max(); L = t1 - t0
    def width(lo, hi): sel = (t >= lo) & (t <= hi); return np.ptp(w[sel]) if sel.sum() > 5 else 0.0
    ring_hi = width(t1 - 0.2 * L, t1) >= width(t0, t0 + 0.2 * L)
    band = np.zeros_like(mk, bool); sel = (t >= t1 - 1.6 * D) if ring_hi else (t <= t0 + 1.6 * D); band[ys[sel], xs[sel]] = True
    return band

def normal_edges(nrm_bgr, mk):
    """Normals PNG (xyz -> rgb) -> edge map of the NORMAL DISCONTINUITY ||grad n|| (geometry only: a specular highlight has no normal change,
    a ring rim does). Returns a Canny edge image and the discontinuity magnitude (0-255)."""
    n = nrm_bgr[..., ::-1].astype(np.float32) / 127.5 - 1.0; n /= (np.linalg.norm(n, axis=2, keepdims=True) + 1e-6)
    gm = np.zeros(mk.shape, np.float32)
    for c in range(3):
        gx = cv2.Sobel(n[..., c], cv2.CV_32F, 1, 0, 3); gy = cv2.Sobel(n[..., c], cv2.CV_32F, 0, 1, 3); gm += gx * gx + gy * gy
    gm = np.sqrt(gm); gm[mk == 0] = 0; g8 = np.clip(gm / (np.percentile(gm[mk > 0], 99) + 1e-6) * 255, 0, 255).astype(np.uint8)
    e = cv2.Canny(cv2.GaussianBlur(g8, (0, 0), 1.0), 40, 110); e[mk == 0] = 0; return e, g8

def arcs_from_edges(gray, mk, D_guess, axis_stack=None, min_len=12, edges=None):
    """Edge contours inside the island's RING BAND -> arc pieces with a fitted circle. Keeps pieces whose radius ~ D/2 and that span >= 60 deg;
    duplicates (same circle) merged. `edges` (optional) replaces the grey Canny, e.g. normal-discontinuity edges."""
    if edges is None:
        g = cv2.GaussianBlur(gray, (0, 0), 1.0); e = cv2.Canny(g, 40, 110); e[mk == 0] = 0
    else: e = edges.copy(); e[mk == 0] = 0
    if axis_stack is not None: e[~ring_band(mk, axis_stack, D_guess)] = 0
    cnts, _ = cv2.findContours(e, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE); arcs = []
    step = max(min_len, int(0.6 * D_guess))                # piece ~ 0.6 D of contour (~70 deg of a ring of diameter D)
    for c in cnts:
        P = c.reshape(-1, 2).astype(np.float64)
        if len(P) < min_len: continue
        for s in range(0, len(P) - min_len + 1, max(4, step // 3)):
            Q = P[s:s + step]
            if len(Q) < min_len: continue
            # algebraic circle fit
            A = np.c_[2 * Q, np.ones(len(Q))]; b = (Q ** 2).sum(1)
            try: sol, *_ = np.linalg.lstsq(A, b, rcond=None)
            except np.linalg.LinAlgError: continue
            cx, cy = sol[0], sol[1]; r = np.sqrt(max(sol[2] + cx ** 2 + cy ** 2, 1e-9)); res = np.abs(np.hypot(Q[:, 0] - cx, Q[:, 1] - cy) - r).mean()
            if not (0.30 * D_guess <= r <= 0.75 * D_guess) or res > 0.08 * r: continue
            ang = np.arctan2(Q[:, 1] - cy, Q[:, 0] - cx); span = np.ptp(np.unwrap(ang))
            if span < 1.05: continue                     # < 60 deg: a shank curve, not a ring
            arcs.append(dict(c=(cx, cy), r=r, mid=Q[len(Q) // 2], span=span, res=res, n=len(Q)))
    # merge duplicates: same circle (centre within 0.25 D, radius within 25 %) -> keep the longest-span piece
    arcs.sort(key=lambda a: -a["span"]); kept = []
    for a in arcs:
        if any(np.hypot(a["c"][0] - b["c"][0], a["c"][1] - b["c"][1]) < 0.25 * D_guess and abs(a["r"] - b["r"]) < 0.25 * b["r"] for b in kept): continue
        kept.append(a)
    return kept

def pair_arcs(arcs, axis, D, tol=0.3):
    """Sign = side of the circle centre relative to the arc, along the stacking axis. Order by position along the axis; pair k-th + with k-th -
    at |delta along axis| ~ D (±tol). Greedy in order; an arc pairs at most once."""
    for a in arcs:
        a["t"] = float(np.dot(a["mid"], axis)); a["tc"] = float(np.dot(np.array(a["c"]), axis)); a["sign"] = 1 if a["tc"] > a["t"] else -1
    plus = sorted([a for a in arcs if a["sign"] > 0], key=lambda a: a["t"]); minus = sorted([a for a in arcs if a["sign"] < 0], key=lambda a: a["t"])
    pairs = []; used = set()
    for a in plus:                                        # "+" arc: centre further along the axis -> its partner "-" arc lies ~D further along
        best = None
        for j, b in enumerate(minus):
            if j in used: continue
            d = b["t"] - a["t"]
            if abs(d - D) <= tol * D and (best is None or abs(d - D) < abs(best[1] - D)): best = (j, d)
        if best is not None: used.add(best[0]); pairs.append((a, minus[best[0]]))
    unpaired = len(plus) + len(minus) - 2 * len(pairs); return pairs, unpaired, len(plus), len(minus)

def ripple(gray_metal, seed, D, n=36):
    """Rays from the seed to the first metal pixel; returns hit distances (nan = no hit within 0.9 D) and the ellipse axis ratio of the hits."""
    H, W = gray_metal.shape; hits = []; pts = []
    for k in range(n):
        th = 2 * np.pi * k / n; dx, dy = np.cos(th), np.sin(th); d = 0.0; hit = np.nan
        while d < 0.9 * D:
            x, y = int(round(seed[0] + dx * d)), int(round(seed[1] + dy * d))
            if not (0 <= x < W and 0 <= y < H): break
            if gray_metal[y, x]: hit = d; pts.append((x, y)); break
            d += 1.0
        hits.append(hit)
    hits = np.array(hits); ok = np.isfinite(hits).mean(); ratio = np.nan
    if len(pts) >= 6:
        el = cv2.fitEllipse(np.array(pts, np.float32)); a_, b_ = sorted(el[1]); ratio = a_ / max(b_, 1e-6)
    return hits, ok, ratio

def island_rings(gray, mk, D_guess, normals=None):
    edges = None; src = gray
    if normals is not None:
        edges, g8 = normal_edges(normals, mk); src = g8          # tensor on the normal-discontinuity map: stacking axis from geometry, not highlights
    th, coh, spread, _ = tensor_orientation(src, mk); axis = np.array([np.cos(th), np.sin(th)])   # stacking axis (dominant gradient direction)
    arcs = arcs_from_edges(gray, mk, D_guess, axis, edges=edges)
    if not arcs: return dict(pairs=0, unpaired=0, plus=0, minus=0, D=D_guess, leans=[], verified=0.0, arcs=[], pair_list=[], axis=axis, rings=0, rings_both=0, clusters=[], hough=0, hough_list=[])
    D = float(np.median([2 * a["r"] for a in arcs])) if len(arcs) >= 3 else D_guess
    pairs, unpaired, npl, nmi = pair_arcs(arcs, axis, D)
    # Sean's locked-diameter pairing, robust form: the "+" and "-" arcs of ONE ring share the SAME circle centre (that is what "D apart along
    # the stacking axis" means). Cluster arcs by centre (0.30 D) ignoring the inner/outer band edge (radius within 45 %): one cluster = one ring;
    # a cluster holding both signs = verified ring; a single-sign cluster = a ring whose far arc is hidden under the neighbour.
    clusters = []
    for a_ in sorted(arcs, key=lambda z: -z["span"]):
        for cl in clusters:
            if np.hypot(a_["c"][0] - cl["c"][0], a_["c"][1] - cl["c"][1]) < 0.30 * D and abs(a_["r"] - cl["r"]) < 0.45 * cl["r"]: cl["signs"].add(a_["sign"]); cl["n"] += 1; break
        else: clusters.append(dict(c=a_["c"], r=a_["r"], signs={a_["sign"]}, n=1))
    n_rings = len(clusters); n_both = sum(1 for cl in clusters if len(cl["signs"]) == 2)
    # Sean (2026-10-28): "if we drop enough points on the arcs, the full circles are interpretable" = VOTING. Every edge point in the ring
    # band votes for the circles it could lie on (Hough); a ring cut into fragments still accumulates all its votes. Radius band from D.
    band = ring_band(mk, axis, D); src8 = (edges if edges is not None else cv2.Canny(cv2.GaussianBlur(gray, (0, 0), 1.0), 40, 110)).copy(); src8[~band] = 0
    hc = cv2.HoughCircles(cv2.GaussianBlur(src8, (0, 0), 1.2), cv2.HOUGH_GRADIENT, dp=1.2, minDist=max(4, int(0.15 * D)), param1=80, param2=int(max(8, 0.12 * D)), minRadius=int(0.35 * D), maxRadius=int(0.70 * D))
    hough = [] if hc is None else [(float(x), float(y), float(r)) for x, y, r in hc[0]]
    hough = [h for h in hough if band[min(mk.shape[0] - 1, int(h[1])), min(mk.shape[1] - 1, int(h[0]))]]
    n_hough = len(hough)
    metal = (mk > 0) & (gray > np.percentile(gray[mk > 0], 35))   # bright metal inside the island; dark = holes / cloth
    leans = []; ver = []
    for a, b in pairs:
        seed = ((a["mid"] + b["mid"]) / 2.0); hits, ok, ratio = ripple(metal.astype(np.uint8), seed, D)
        ver.append(ok); leans.append(ratio)
    return dict(pairs=len(pairs), unpaired=unpaired, plus=npl, minus=nmi, D=D, leans=leans, verified=float(np.mean(ver)) if ver else 0.0, arcs=arcs, pair_list=pairs, axis=axis, rings=n_rings, rings_both=n_both, clusters=clusters, hough=n_hough, hough_list=hough)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frames", required=True); ap.add_argument("--labelmaps", required=True); ap.add_argument("--qq-json", required=True)
    ap.add_argument("--truth", required=True); ap.add_argument("--out", required=True); ap.add_argument("--work-width", type=int, default=1920); ap.add_argument("--rings-per-tool", type=float, default=2.0)
    ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08); ap.add_argument("--sheet", type=int, default=12); ap.add_argument("--d-guess", type=float, default=0.0); ap.add_argument("--normals-dir", default="", help="per-island normals PNGs (<stem>_i<k>.png, from export_island_crops.py + normals_batch.py) + index.csv in the crops dir")
    ap.add_argument("--crops-index", default="", help="index.csv written by export_island_crops.py (crop boxes)")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    truth = {}; other = {}
    for r in csv.DictReader(open(a.truth)):
        truth[r["snapshot"]] = float(r["truth_total"])
        cl = r.get("classes") or ""; other[r["snapshot"]] = sum(int(x.split(":")[1]) for x in cl.split(";") if ":" in x and not x.startswith("forcep")) if cl else 0
    for cp in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.truth)), "truth_corrections_*.csv"))):
        for r in csv.DictReader(open(cp)):
            if r["snapshot"] in truth: truth[r["snapshot"]] = float(r["truth_total"])
    rows = []; tiles = []; cidx = {}
    if a.crops_index:
        for r in csv.DictReader(open(a.crops_index)): cidx[(r["stem"], int(r["k"]))] = (int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"]))
    for f in sorted(glob.glob(os.path.join(a.frames, "*.png")) + glob.glob(os.path.join(a.frames, "*.jpg"))):
        stem = os.path.splitext(os.path.basename(f))[0]; snap = re.match(r"(?:live_)?(\d+_\d+)", stem); key = stem if stem in truth else (snap.group(1) if snap and snap.group(1) in truth else None)
        if key is None: continue
        lm = os.path.join(a.labelmaps, stem + ".png")
        if not os.path.exists(lm): lm = os.path.join(a.labelmaps, (snap.group(1) + "_cam102_raw.png") if snap else "")
        qj = os.path.join(a.qq_json, stem + "_count.json")
        if not os.path.exists(qj) and snap: qj = os.path.join(a.qq_json, snap.group(1) + "_cam102_raw_count.json")
        if not (os.path.isfile(lm) and os.path.isfile(qj)): continue
        img = cv2.imread(f); lab = cv2.imread(lm, cv2.IMREAD_UNCHANGED); H, W = img.shape[:2]
        if a.work_width and W > a.work_width:
            sc = a.work_width / W; img = cv2.resize(img, (a.work_width, int(round(H * sc))), interpolation=cv2.INTER_AREA); lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST); H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); stacks = json.load(open(qj))["stacks"]
        masks = [(int(v), lab == v) for v in np.unique(lab) if v != 0]
        tot = dict(colsr=0, pairs=0, unpaired=0, est=0.0, est_hi=0.0, readout=0, rings=0, rings_both=0, hough=0); leans = []; ver = []
        for k_isl, (x, mk) in enumerate(kept_islands([m for _, m in masks], stacks, W, H, a.min_area, a.edge), 1):
            mk8 = mk.astype(np.uint8); rings = int(x.get("rings") or 0); heads = x.get("count"); normals = None
            if a.normals_dir:
                npth = os.path.join(a.normals_dir, f"{stem}_i{k_isl}.png"); box = cidx.get((stem, k_isl))
                if os.path.exists(npth) and box:
                    nc = cv2.imread(npth); x0_, y0_, x1_, y1_ = box; normals = np.full((H, W, 3), 127, np.uint8)
                    nc = cv2.resize(nc, (x1_ - x0_, y1_ - y0_), interpolation=cv2.INTER_LINEAR); normals[y0_:y1_, x0_:x1_] = nc
            boxes = (x.get("viz") or {}).get("boxes") or []
            Dg = a.d_guess or (float(np.median([max(b[2] - b[0], b[3] - b[1]) for b in boxes if len(b) >= 4])) if boxes else 0.0) or 0.08 * max(np.ptp(np.where(mk)[0]), np.ptp(np.where(mk)[1]))
            r = island_rings(gray, mk8, Dg, normals)
            if r["rings"] == 0 and rings == 0: tot["ringless"] = tot.get("ringless", 0) + 1   # a ring-less island is one tool (scalpel, suction, tweezer) — same rule as the readout
            tot["colsr"] += rings; tot["rings"] += r["rings"]; tot["rings_both"] += r["rings_both"]; tot["hough"] += r["hough"]; tot["pairs"] += r["pairs"]; tot["unpaired"] += r["unpaired"]; tot["est"] += r["pairs"] / a.rings_per_tool; tot["est_hi"] += (r["pairs"] + r["unpaired"] / 2) / a.rings_per_tool
            tot["readout"] += heads if (heads is not None and rings <= 3) else (rings if rings > 0 else 1); leans += [l for l in r["leans"] if np.isfinite(l)]; ver.append(r["verified"])
            if len(tiles) < a.sheet and truth[key] >= 5 and r["pairs"] > 0:
                ys, xs = np.where(mk); x0, y0, x1, y1 = max(0, xs.min() - 20), max(0, ys.min() - 20), min(W, xs.max() + 20), min(H, ys.max() + 20); d = img[y0:y1, x0:x1].copy()
                for arc in r["arcs"]: cv2.circle(d, (int(arc["mid"][0] - x0), int(arc["mid"][1] - y0)), 3, (0, 0, 255) if arc["sign"] > 0 else (255, 128, 0), -1)
                for hx, hy, hr in r["hough_list"]: cv2.circle(d, (int(hx - x0), int(hy - y0)), int(hr), (255, 0, 255), 2)
                for p, q in r["pair_list"]: cv2.line(d, (int(p["mid"][0] - x0), int(p["mid"][1] - y0)), (int(q["mid"][0] - x0), int(q["mid"][1] - y0)), (0, 255, 0), 1)
                s = 440 / max(d.shape[:2]); d = cv2.resize(d, None, fx=s, fy=s); t = np.zeros((500, 460, 3), np.uint8); t[52:52 + d.shape[0], :d.shape[1]] = d
                cv2.putText(t, f"{stem[:28]} tray total {truth[key]:.0f}  ({other.get(key, 0)} ring-less tools elsewhere -> this island ~{truth[key] - other.get(key, 0):.0f})", (4, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
                cv2.putText(t, f"colsr {rings} | arcs +{r['plus']} -{r['minus']} clusters {r['rings']} HOUGH {r['hough']} D {r['D']:.0f}", (4, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1); tiles.append(t)
        rows.append(dict(frame=stem, truth=truth[key], ringless=tot.get("ringless", 0), colsr_rings=tot["colsr"], hough=tot["hough"], rings=tot["rings"], rings_both=tot["rings_both"], rings_per_truth=round(tot["rings"] / max(truth[key], 1), 2), arc_pairs=tot["pairs"], unpaired=tot["unpaired"], est_tools=round(tot["est"]), est_hi=round(tot["est_hi"]), colsr_tools=round(tot["colsr"] / a.rings_per_tool), readout=tot["readout"], lean_med=round(float(np.median(leans)), 2) if leans else None, verified=round(float(np.mean(ver)), 2) if ver else None))
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def score(name, key):
        e = np.array([r[key] - r["truth"] for r in rows]); return f"{name:<18} n={len(rows):>3} exact {np.mean(e == 0):>4.0%} ±1 {np.mean(abs(e) <= 1):>4.0%} ±2 {np.mean(abs(e) <= 2):>4.0%} MAE {abs(e).mean():.2f} bias {e.mean():+.2f}"
    rpt = float(np.median([r["rings_per_truth"] for r in rows])); print(f"median rings per true tool: {rpt:.2f}")
    hpt = float(np.median([r["hough"] / max(r["truth"], 1) for r in rows])); print(f"median hough circles per true tool: {hpt:.2f}")
    for r in rows: r["rings_tools"] = round(r["rings"] / max(rpt, 0.5)) + r["ringless"]; r["rings_tools1"] = r["rings"] + r["ringless"]; r["rings_tools2"] = round(r["rings"] / 2) + r["ringless"]; r["hough_tools"] = round(r["hough"] / max(hpt, 0.5)) + r["ringless"]; r["hough_tools1"] = r["hough"] + r["ringless"]
    lines = [score("readout rule", "readout"), score(f"colsr rings/{a.rings_per_tool:g}", "colsr_tools"), score("ring clusters /1", "rings_tools1"), score("ring clusters /2", "rings_tools2"), score(f"ring clusters /{rpt:.2f}", "rings_tools"), score("hough circles /1", "hough_tools1"), score(f"hough circles /{hpt:.2f}", "hough_tools"), score("arc pairs/rpt", "est_tools")]
    print("\n".join(lines)); open(os.path.join(a.out, "scores.txt"), "w").write("\n".join(lines) + "\n")
    if tiles:
        cols = 4; rws = (len(tiles) + cols - 1) // cols; S = np.zeros((rws * 500, cols * 460, 3), np.uint8)
        for i, t in enumerate(tiles): r_, c_ = divmod(i, cols); S[r_ * 500:(r_ + 1) * 500, c_ * 460:(c_ + 1) * 460] = t
        cv2.imwrite(os.path.join(a.out, "sheet.jpg"), S, [cv2.IMWRITE_JPEG_QUALITY, 88])

if __name__ == "__main__": main()
