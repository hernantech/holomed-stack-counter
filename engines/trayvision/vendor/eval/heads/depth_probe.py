"""depth_probe.py — H23 probe (2026-10-29): does monocular depth (Depth Anything V2 Large, relative inverse depth, MPS) resolve tool-by-tool
layer order on island crops? Marigold depth fp16 is 2.58 GB (not cached) so DA-V2-L (1.34 GB) stands in. Per island (single kept-island
frames only, so per-island truth == frame truth): crop (bbox+pad, NO blackout for the model), depth map, tensor-axis body profile of depth
and of grey (same band as plateau_count: cut 0.22 L at each end), peaks/valleys counts vs truth. Writes crops/, depth/, per_island.csv.
usage: python3 depth_probe.py --out results/depth_probe_2026-10-29 [--n 10]"""
import argparse, csv, glob, json, os, sys, cv2, numpy as np, torch
from scipy.signal import find_peaks, savgol_filter
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tensor_chain_count import tensor_orientation, rotate_island
SP = "/private/tmp/claude-503/-Users-user-ClaudeTools/fec4beca-81e4-4332-9e2e-dc793ce00a80/scratchpad"
R = "results"
SETS = {
 "bench1024": dict(frames=f"{SP}/live_raw_frames", ext=".png", labelmaps=f"{R}/trayapp_v021_2026-10-26/labelmaps_sam3_c03", js=f"{R}/tensor_gate_2026-10-28/live1024_tensor",
                   truth=f"{R}/live_session_2026-10-24/snapshots_graded.csv", key="snapshot"),
 "bench1027": dict(frames=f"{R}/live_session_2026-10-27/frames", ext=".png", masks=f"{R}/live_session_2026-10-27/ours_sam3_orientation_v2/qq", js=f"{R}/tensor_gate_2026-10-28/live1027_tensor",
                   truth=f"{R}/tensor_gate_2026-10-28/truth_1027.csv", key="snapshot"),
 "bundleR6":  dict(frames=f"{R}/fx_frames", ext=".jpg", labelmaps=f"{R}/fx_sam3_c03_labelmaps", js=f"{R}/tensor_gate_2026-10-28/fx_tensor",
                   truth=f"{R}/scene_2026-10-28/truth_fx_graded.csv", key="snapshot"),
}
def load_truth(p):
    t = {r["snapshot"]: float(r["truth_total"]) for r in csv.DictReader(open(p))}
    for cp in glob.glob(os.path.join(os.path.dirname(p), "truth_corrections_*.csv")):
        for r in csv.DictReader(open(cp)):
            if r["snapshot"] in t: t[r["snapshot"]] = float(r["truth_total"])
    return t
def frame_and_mask(S, stem, isl):
    img = cv2.imread(os.path.join(S["frames"], stem + S["ext"])); H, W = img.shape[:2]
    if W > 1920: img = cv2.resize(img, (1920, int(round(H * 1920 / W))), interpolation=cv2.INTER_AREA); H, W = img.shape[:2]
    x0, y0, x1, y1 = [int(v) for v in isl["roi"]]
    if "labelmaps" in S:
        lab = cv2.imread(os.path.join(S["labelmaps"], stem + ".png"), cv2.IMREAD_UNCHANGED)
        if lab.shape[1] != W: lab = cv2.resize(lab, (W, H), interpolation=cv2.INTER_NEAREST)
        sub = lab[max(0, y0):y1, max(0, x0):x1]; vals, cnt = np.unique(sub[sub > 0], return_counts=True)
        if not len(vals): return None
        mk = (lab == vals[np.argmax(cnt)])
    else:
        best = None
        for mp in glob.glob(os.path.join(S["masks"], stem, "m_*.png")):
            m = cv2.imread(mp, cv2.IMREAD_UNCHANGED) > 0; ov = m[max(0, y0):y1, max(0, x0):x1].sum()
            if best is None or ov > best[0]: best = (ov, m)
        if best is None or best[0] == 0: return None
        mk = cv2.dilate(best[1].astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))).astype(bool)   # undo the 4 px erosion
    return img, mk
def body_profile(G, M, cut=0.22):
    rows = np.where((M > 0).any(1))[0]
    if len(rows) < 12: return None
    r0, r1 = rows.min(), rows.max() + 1; L = r1 - r0; b0, b1 = int(r0 + cut * L), int(r1 - cut * L)
    sub = G[b0:b1].astype(np.float32); bm = M[b0:b1] > 0; n = bm.sum(0); prof = (sub * bm).sum(0) / np.maximum(n, 1); keep = n > 0.3 * max(1, n.max())
    if keep.sum() < 15: return None
    idx = np.where(keep)[0]; p = prof[idx.min():idx.max() + 1]; k = keep[idx.min():idx.max() + 1]
    return np.interp(np.arange(len(p)), np.where(k)[0], p[k])
def count_peaks(p, prom=0.5, smooth=7):
    sm = savgol_filter(p, smooth, 2) if len(p) > smooth else p; rms = float(np.std(sm)) + 1e-6
    pk, _ = find_peaks(sm, prominence=prom * rms, distance=3); vl, _ = find_peaks(-sm, prominence=prom * rms, distance=3)
    return len(pk), len(vl), sm
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--n", type=int, default=10); a = ap.parse_args()
    for d in ("crops", "crops_black", "depth", "depth_npy"): os.makedirs(os.path.join(a.out, d), exist_ok=True)
    # ---- select single-kept-island frames, spread over truth values
    picks = []
    for sname, S in SETS.items():
        truth = load_truth(S["truth"]); cands = {}
        for jp in sorted(glob.glob(os.path.join(S["js"], "*.json"))):
            j = json.load(open(jp)); stem = j["frame"]; key = stem if stem in truth else stem.replace("_cam102_raw", "")
            if key not in truth or len(j["islands"]) != 1: continue
            if sname == "bundleR6" and "cam129" in stem: continue
            cands.setdefault(truth[key], []).append((stem, j))
        vals = sorted(cands); per = max(1, a.n // max(1, len(vals))); chosen = []
        for v in vals: chosen += [(v, s, j) for s, j in cands[v][::max(1, len(cands[v]) // per)][:per]]
        while len(chosen) < a.n and any(len(cands[v]) > sum(1 for c in chosen if c[0] == v) for v in vals):
            for v in vals:
                used = [c[1] for c in chosen]; extra = [c for c in cands[v] if c[0] not in used]
                if extra and len(chosen) < a.n: chosen.append((v, *extra[len(extra) // 2]))
        print(sname, "single-island frames:", sum(len(x) for x in cands.values()), "truth values:", {v: len(cands[v]) for v in vals}, "picked", len(chosen[:a.n]))
        picks += [(sname, *c) for c in chosen[:a.n]]
    # ---- depth model
    from transformers import pipeline
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    pipe = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Large-hf", device=dev)
    rows = []
    for sname, tv, stem, j in picks:
        S = SETS[sname]; fm = frame_and_mask(S, stem, j["islands"][0])
        if fm is None: print("skip (no mask)", sname, stem); continue
        img, mk = fm; ys, xs = np.where(mk); H, W = mk.shape; pad = 32
        x0, y0, x1, y1 = max(0, xs.min() - pad), max(0, ys.min() - pad), min(W, xs.max() + pad), min(H, ys.max() + pad)
        crop = img[y0:y1, x0:x1]; cm = mk[y0:y1, x0:x1]; tag = f"{sname}_{stem}"
        cv2.imwrite(os.path.join(a.out, "crops", tag + ".png"), crop); cb = crop.copy(); cb[~cm] = 0; cv2.imwrite(os.path.join(a.out, "crops_black", tag + ".png"), cb)
        from PIL import Image
        out = pipe(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)))
        d = out["predicted_depth"]; d = d.squeeze().float().cpu().numpy() if hasattr(d, "cpu") else np.asarray(d, dtype=np.float32)
        d = cv2.resize(d, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_LINEAR)      # relative INVERSE depth: larger = closer
        np.save(os.path.join(a.out, "depth_npy", tag + ".npy"), d)
        dm = d[cm]; lo, hi = np.percentile(dm, 1), np.percentile(dm, 99); vis = ((np.clip(d, lo, hi) - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8)
        vis = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO); vis[~cm] = (vis[~cm] * 0.25).astype(np.uint8); cv2.imwrite(os.path.join(a.out, "depth", tag + ".png"), vis)
        # ---- tensor-axis body profiles: grey and depth, same rotation
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY); th, coh, spread, _ = tensor_orientation(gray, cm.astype(np.uint8))
        Gg, M = rotate_island(gray, cm.astype(np.uint8), th); Gd, _ = rotate_island(d.astype(np.float32), cm.astype(np.uint8), th)
        pg = body_profile(Gg, M); pd_ = body_profile(Gd, M)
        if pg is None or pd_ is None: print("skip (profile)", tag); continue
        gpk, gvl, gsm = count_peaks(pg); dpk, dvl, dsm = count_peaks(pd_)
        # depth steps: count sign-consistent jumps of the smoothed depth derivative above 0.5 std
        dd = np.diff(dsm); steps = int(((np.abs(dd) > 0.5 * dd.std() + 1e-9) & (np.sign(dd) != np.roll(np.sign(dd), 1))).sum() // 2)
        o = j["orientation"][0] if j.get("orientation") else {}
        rows.append(dict(set=sname, stem=stem, truth=int(tv), state=o.get("state", ""), gate_count=o.get("count"), rings=o.get("rings"), heads=o.get("heads"), depth_peaks=dpk, depth_valleys=dvl, depth_steps=steps, grey_peaks=gpk, grey_valleys=gvl,
                         depth_rel_range=round(float((hi - lo) / max(abs(np.median(dm)), 1e-6)), 3), coh=round(coh, 3), area=int(cm.sum()), tag=tag))
        np.save(os.path.join(a.out, "depth_npy", tag + "_prof.npy"), np.stack([np.interp(np.linspace(0, 1, 400), np.linspace(0, 1, len(gsm)), gsm), np.interp(np.linspace(0, 1, 400), np.linspace(0, 1, len(dsm)), dsm)]))
        print(f"{tag:<60} truth {int(tv):>2}  depth pk/vl/steps {dpk:>2}/{dvl:>2}/{steps:>2}  grey pk {gpk:>2}  gate {o.get('count')}  {o.get('state','')}", flush=True)
    with open(os.path.join(a.out, "per_island.csv"), "w", newline="") as fh: w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("DONE", len(rows))
if __name__ == "__main__": main()
