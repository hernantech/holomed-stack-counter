"""plateau_count.py — H32 (Sean, 2026-10-28): cut the ring zone and the tip zone off the island, run MANY lines across the body perpendicular
to the tool axis (structure tensor), count bumps per line with a fixed prominence and NO pitch estimate, and take the value most lines agree
on (the plateau / mode). In the gapped stretch a tool gives two bumps, near the hinge one, so the plateau is where every tool is one bump.
No spacing is ever estimated, so one bad region cannot poison the count (the runaway mechanism). Peninsulas (tips beyond the body) are
step 2 (not here). Scored vs truth on the 3 sets next to profile_count and the tensor band count on the same kept islands.
usage: python3 plateau_count.py --frames DIR --labelmaps DIR --qq-json DIR --truth CSV --out DIR [--work-width 1920] [--lines 40] [--cut 0.22]"""
import argparse, csv, glob, json, os, re, sys, cv2, numpy as np
from scipy.signal import find_peaks, savgol_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from orientation_equations import kept_islands
from tensor_chain_count import tensor_orientation, rotate_island, tensor_count
from stack_profile_count import profile_count

def plateau(gray, mk, lines=40, cut=0.22, prom=0.5, smooth=5):
    th, coh, spread, _ = tensor_orientation(gray, mk); G, M = rotate_island(gray, mk, th)       # tools vertical, stacking across x
    rows = np.where((M > 0).any(1))[0]
    if len(rows) < 12: return None
    r0, r1 = rows.min(), rows.max() + 1; L = r1 - r0
    # which end is the RING end: the wider end (across-width of the mask) -> cut `cut` of L there and `cut` at the tip end
    w_top = (M[r0:r0 + max(2, int(0.15 * L))] > 0).sum(1).mean(); w_bot = (M[r1 - max(2, int(0.15 * L)):r1] > 0).sum(1).mean()
    body0, body1 = int(r0 + cut * L), int(r1 - cut * L)
    if body1 - body0 < 6: return None
    counts = []; pos = np.linspace(body0, body1 - 1, lines).astype(int)
    for y in pos:
        band = G[max(r0, y - 2):min(r1, y + 3)].astype(np.float32); bm = (M[max(r0, y - 2):min(r1, y + 3)] > 0)
        n = bm.sum(0); prof = (band * bm).sum(0) / np.maximum(n, 1); keep = n > 0
        if keep.sum() < 15: continue
        idx = np.where(keep)[0]; p = prof[idx.min():idx.max() + 1]; k = keep[idx.min():idx.max() + 1]
        p = np.interp(np.arange(len(p)), np.where(k)[0], p[k]); sm = savgol_filter(p, smooth if smooth % 2 else smooth + 1, 2)
        rms = float(np.sqrt(np.mean((sm - sm.mean()) ** 2))) + 1e-6; pk, _ = find_peaks(sm, prominence=prom * rms, distance=3)
        counts.append(len(pk))
    if not counts: return None
    c = np.array(counts); vals, freq = np.unique(c, return_counts=True); mode = int(vals[np.argmax(freq)])
    # the LOWER plateau: a tool is two bumps (its shank edges) over most of the body and one bump near the hinge, so the count is the value
    # the lower lines settle on, not the most common value. low_mode = mode of the lines at or below the median.
    low = c[c <= np.median(c)]; lv, lf = np.unique(low, return_counts=True); low_mode = int(lv[np.argmax(lf)]) if len(low) else mode
    return dict(mode=mode, median=int(np.median(c)), p25=int(np.percentile(c, 25)), p10=int(np.percentile(c, 10)), low_mode=low_mode, cmin=int(c.min()), n_lines=len(c), agree=float(freq.max() / len(c)), ring_top=bool(w_top >= w_bot), coherence=round(coh, 3))

def valley_count(gray, mk, lines=40, cut=0.22):
    """H33 (Sean, 2026-10-28): count the DARK cloth valleys between tools instead of bright bumps. Per line across the body (tensor axis):
    threshold metal vs cloth (Otsu on the body), bright runs = metal, dark runs = cloth. Touching tools leave no valley, so each bright
    run is measured against a single-tool width u learned from the island's own narrow runs (median of the lowest-quartile run widths):
    run of width w counts round(w / u), at least 1. Line count = sum over runs; island count = median across lines. Also returns the plain
    valleys+1 count (dark runs wider than 0.3 u) for the record."""
    th, coh, spread, _ = tensor_orientation(gray, mk); G, M = rotate_island(gray, mk, th)
    rows = np.where((M > 0).any(1))[0]
    if len(rows) < 12: return None
    r0, r1 = rows.min(), rows.max() + 1; L = r1 - r0; body0, body1 = int(r0 + cut * L), int(r1 - cut * L)
    if body1 - body0 < 6: return None
    body = G[body0:body1]; bm = M[body0:body1] > 0
    if bm.sum() < 100: return None
    t_otsu, _ = cv2.threshold(body[bm].astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pos = np.linspace(body0, body1 - 1, lines).astype(int); per_line = []; widths = []; vall = []
    for y in pos:
        band = G[max(r0, y - 2):min(r1, y + 3)].astype(np.float32); m_ = M[max(r0, y - 2):min(r1, y + 3)] > 0
        n = m_.sum(0); prof = (band * m_).sum(0) / np.maximum(n, 1); keep = n > 0
        if keep.sum() < 15: continue
        idx = np.where(keep)[0]; p = prof[idx.min():idx.max() + 1]; bright = p > t_otsu
        runs = []; dark = []; i = 0
        while i < len(bright):
            j = i
            while j < len(bright) and bright[j] == bright[i]: j += 1
            (runs if bright[i] else dark).append(j - i); i = j
        if runs: per_line.append((runs, dark)); widths += runs
    if not widths: return None
    w = np.array(widths); u = float(np.median(w[w <= np.percentile(w, 25)])) if len(w) >= 4 else float(np.median(w)); u = max(u, 2.0)
    counts = []; vcounts = []
    for runs, dark in per_line:
        counts.append(int(sum(max(1, int(round(r / u))) for r in runs))); vcounts.append(1 + sum(1 for d in dark if d >= 0.3 * u))
    return dict(width_count=int(np.median(counts)), valley_count=int(np.median(vcounts)), unit=round(u, 1), n_lines=len(counts))

def mask_valleys(mk, gray, lines=40, cut=0.22):
    """H33 v2 (Sean): valleys are the HOLES IN THE MASK between metal runs along each line (the island mask is metal-only, so there is no
    cloth inside it). Follow each hole from line to line along the tool axis (overlap in x): a hole that narrows and CLOSES toward the jaw
    end is a within-tool shank gap (triangle); a hole that persists to the jaw cut is between tools. Count = persistent valleys + 1,
    with each metal run also resolved by width against the single-tool unit u (median of the lowest-quartile run widths)."""
    th, coh, spread, _ = tensor_orientation(gray, mk); G, M = rotate_island(gray, mk, th); M = M > 0
    rows = np.where(M.any(1))[0]
    if len(rows) < 12: return None
    r0, r1 = rows.min(), rows.max() + 1; L = r1 - r0
    w_top = M[r0:r0 + max(2, int(0.15 * L))].sum(1).mean(); w_bot = M[r1 - max(2, int(0.15 * L)):r1].sum(1).mean(); ring_top = w_top >= w_bot
    body0, body1 = int(r0 + cut * L), int(r1 - cut * L)
    if body1 - body0 < 6: return None
    pos = np.linspace(body0, body1 - 1, lines).astype(int)
    if not ring_top: pos = pos[::-1]                 # walk from the ring end toward the jaw end
    tracks = []; per_line = []; widths = []
    for y in pos:
        m = M[y]; runs = []; holes = []; i = 0; xs = np.where(m)[0]
        if len(xs) < 10: continue
        a_, b_ = xs.min(), xs.max() + 1; seg = m[a_:b_]
        while i < len(seg):
            j = i
            while j < len(seg) and seg[j] == seg[i]: j += 1
            (runs if seg[i] else holes).append((a_ + i, a_ + j)); i = j
        widths += [b - a for a, b in runs]; per_line.append((runs, holes))
        # link holes to tracks by x-overlap with the previous line
        new = []
        for h in holes:
            hit = None
            for t in tracks:
                if t["open"] and not (h[1] <= t["last"][0] or h[0] >= t["last"][1]): hit = t; break
            if hit: hit["last"] = h; hit["w"].append(h[1] - h[0]); hit["n"] += 1
            else: new.append(dict(last=h, w=[h[1] - h[0]], n=1, open=True, born=len(per_line)))
        for t in tracks:
            if t["open"] and not any(not (h[1] <= t["last"][0] or h[0] >= t["last"][1]) for h in holes): t["open"] = False; t["died"] = len(per_line)
        tracks += new
    if not per_line: return None
    nl = len(per_line); wv = np.array(widths); u = max(2.0, float(np.median(wv[wv <= np.percentile(wv, 25)])) if len(wv) >= 4 else float(np.median(wv)))
    persistent = [t for t in tracks if t["open"] or t["died"] >= nl - 1]                      # reaches the jaw cut
    closing = [t for t in tracks if not t["open"] and t["n"] >= 3 and t["w"][-1] <= t["w"][0]]   # narrowed and closed: within-tool
    # count at the jaw-side lines: metal runs resolved by width, holes = persistent valleys
    tail = per_line[-max(3, nl // 4):]
    width_counts = [int(sum(max(1, int(round((b - a) / u))) for a, b in runs)) for runs, holes in tail]
    return dict(persistent=len(persistent), closing=len(closing), valley_plus1=len(persistent) + 1, width_jaw=int(np.median(width_counts)), unit=round(u, 1), n_lines=nl)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--frames", required=True); ap.add_argument("--labelmaps", required=True); ap.add_argument("--qq-json", required=True); ap.add_argument("--truth", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--work-width", type=int, default=1920); ap.add_argument("--lines", type=int, default=40); ap.add_argument("--cut", type=float, default=0.22); ap.add_argument("--prom", type=float, default=0.5); ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    truth = {r["snapshot"]: float(r["truth_total"]) for r in csv.DictReader(open(a.truth))}
    for cp in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.truth)), "truth_corrections_*.csv"))):
        for r in csv.DictReader(open(cp)):
            if r["snapshot"] in truth: truth[r["snapshot"]] = float(r["truth_total"])
    rows = []
    for f in sorted(glob.glob(os.path.join(a.frames, "*.png")) + glob.glob(os.path.join(a.frames, "*.jpg"))):
        stem = os.path.splitext(os.path.basename(f))[0]; snap = re.match(r"(?:live_)?(\d+_\d+)", stem); key = stem if stem in truth else (snap.group(1) if snap and snap.group(1) in truth else None)
        if key is None: continue
        lm = os.path.join(a.labelmaps, stem + ".png")
        if not os.path.exists(lm) and snap: lm = os.path.join(a.labelmaps, snap.group(1) + "_cam102_raw.png")
        qj = os.path.join(a.qq_json, stem + "_count.json")
        if not os.path.exists(qj) and snap: qj = os.path.join(a.qq_json, snap.group(1) + "_cam102_raw_count.json")
        if not (os.path.isfile(lm) and os.path.isfile(qj)): continue
        img = cv2.imread(f); lab = cv2.imread(lm, cv2.IMREAD_UNCHANGED); H, W = img.shape[:2]
        if a.work_width and W > a.work_width:
            sc = a.work_width / W; img = cv2.resize(img, (a.work_width, int(round(H * sc))), interpolation=cv2.INTER_AREA); lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST); H, W = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); stacks = json.load(open(qj))["stacks"]; masks = [(int(v), lab == v) for v in np.unique(lab) if v != 0]
        tot = dict(plateau=0, plateau_med=0, plateau_p25=0, plateau_p10=0, plateau_low=0, plateau_min=0, width=0, valleys=0, profile=0, tensor=0, readout=0, pool=0); agree = []
        for x, mk in kept_islands([m for _, m in masks], stacks, W, H, a.min_area, a.edge):
            mk8 = mk.astype(np.uint8); rings = int(x.get("rings") or 0); heads = x.get("count")
            tot["pool"] += heads or 0; tot["readout"] += heads if (heads is not None and rings <= 3) else (rings if rings > 0 else 1)
            pr = profile_count(gray, mk8); tc = tensor_count(gray, mk8); pl = plateau(gray, mk8, a.lines, a.cut, a.prom)
            tot["profile"] += pr["peaks_p"] if pr else 1; tot["tensor"] += tc["peaks_top3"] if tc else 1
            tot["plateau"] += pl["mode"] if pl else 1; tot["plateau_med"] += pl["median"] if pl else 1; tot["plateau_p25"] += pl["p25"] if pl else 1; tot["plateau_p10"] += pl["p10"] if pl else 1; tot["plateau_low"] += pl["low_mode"] if pl else 1; tot["plateau_min"] += pl["cmin"] if pl else 1
            if pl: agree.append(pl["agree"])
            vc = mask_valleys(mk8, gray, a.lines, a.cut); tot["width"] += vc["width_jaw"] if vc else 1; tot["valleys"] += vc["valley_plus1"] if vc else 1; tot["closing"] = tot.get("closing", 0) + (vc["closing"] if vc else 0)
        tot.setdefault("closing", 0); rows.append(dict(frame=stem, truth=truth[key], agree=round(float(np.mean(agree)), 2) if agree else None, **tot))
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def score(name, key):
        e = np.array([r[key] - r["truth"] for r in rows]); return f"{name:<22} n={len(rows):>3} exact {np.mean(e == 0):>4.0%} ±1 {np.mean(abs(e) <= 1):>4.0%} ±2 {np.mean(abs(e) <= 2):>4.0%} MAE {abs(e).mean():.2f} bias {e.mean():+.2f}"
    lines = [score(k, k) for k in ("readout", "pool", "profile", "tensor", "plateau_min", "width", "valleys")]
    for lo, hi, nm in ((0, 7, "truth<=7"), (8, 12, "truth 8-12"), (13, 99, "truth>=13")):
        R = [r for r in rows if lo <= r["truth"] <= hi]
        if R: lines.append(f"  [{nm}] n={len(R)} " + " | ".join(f"{k} MAE {np.mean([abs(r[k]-r['truth']) for r in R]):.2f}" for k in ("profile", "tensor", "plateau_min", "width", "valleys", "pool")))
    print("\n".join(lines)); open(os.path.join(a.out, "scores.txt"), "w").write("\n".join(lines) + "\n")
if __name__ == "__main__": main()
