#!/usr/bin/env python
"""build_field_cache.py - colsr_fusion task A2: cache/field/field.u8 = memmap uint8 [N_stacks, 6, 384, 384] in stacks.jsonl order.

channels: 0 c2, 1 s2 (orient_field encoding 127.5(x+1)), 2 log-energy (field B), 3 fg_chroma*255, 4 grey L (8-bit Lab L of
rgb.png, 0-255, = the luminance channel orient_field feeds the structure tensor), 5 target-stack visible mask*255 (union of
member visible masks).

Geometry (same convention as roi_align(aligned=True)): continuous px, pixel (i,j) spans [i,i+1)x[j,j+1); crop pixel u
covers [x0 + u*s, x0 + (u+1)*s), s = side/384.  Continuous channels: bilinear warp onto an n-times finer grid
(n = ceil(s), so the warp never minifies) followed by an exact n x n box average (cv2 INTER_AREA at an integer factor) =
bilinear + anti-alias.  Masks (fg_chroma, target): nearest at the crop-pixel centre.  Everything outside the image is 0 in
ALL channels (contract), i.e. c2 = s2 = 0 there (decodes to -1, not neutral): the trainer can rebuild the in-image
window from roi + frame width/height.

  taskset -c 0-18 ~/miniconda3/bin/python build_field_cache.py [--workers 10]      (paths under $HOLOMED_WORK, default ~/holomed)
"""
import argparse, collections, hashlib, json, math, os, sys, time
from multiprocessing import Pool
import cv2, numpy as np

WORK = os.path.expanduser(os.environ.get("HOLOMED_WORK", "~/holomed"))
R = os.path.join(WORK, "colsr_fusion")
TOOL = os.path.join(WORK, "colsr_stackgen", "tools", "orient_field.py")
RT230 = os.path.join(WORK, "or_foundation", "mock_layout", "dataset400", "rt230")
S = 384
CH = ["c2", "s2", "log_energy", "fg_chroma", "grey_L", "target_mask"]
OUTD = f"{R}/cache/field"; MM = f"{OUTD}/field.u8"


def ids_of(fr):
    if fr["dataset"] == "rt230":
        return cv2.imread(f'{RT230}/ids/{fr["key"]}.png', cv2.IMREAD_UNCHANGED)
    return np.load(os.path.join(os.path.dirname(fr["rgb"]), "masks.npz"))["ids"]


def crop_cont(img, roi):
    """img HxWxC float32 -> SxSxC float32 (bilinear on an n-x grid + n x n box average)."""
    x0, y0, x1, y1 = roi; s = (x1 - x0) / S; n = max(1, math.ceil(s - 1e-9)); t = s / n; G = S * n
    M = np.array([[t, 0, x0 - 0.5 + 0.5 * t], [0, t, y0 - 0.5 + 0.5 * t]], np.float64)
    big = cv2.warpAffine(img, M, (G, G), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    if big.ndim == 2: big = big[..., None]
    return big if n == 1 else cv2.resize(big, (S, S), interpolation=cv2.INTER_AREA).reshape(S, S, -1)


def crop_nearest(img, roi):
    x0, y0, x1, y1 = roi; s = (x1 - x0) / S
    M = np.array([[s, 0, x0 - 0.5 + 0.5 * s], [0, s, y0 - 0.5 + 0.5 * s]], np.float64)
    return cv2.warpAffine(img, M, (S, S), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def work(job):
    fr, items, n_rows = job
    try:
        t0 = time.perf_counter()
        fd = fr["field_dir"]
        fld = cv2.imread(os.path.join(fd, "field_rgb.png"), cv2.IMREAD_COLOR)[..., ::-1]       # file R,G,B = c2, s2, energy
        fg = cv2.imread(os.path.join(fd, "fg_chroma.png"), cv2.IMREAD_UNCHANGED)
        bgr = cv2.imread(fr["rgb"], cv2.IMREAD_COLOR); L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]
        ids = ids_of(fr)
        H, W = ids.shape
        assert fld.shape[:2] == fg.shape == L.shape == (H, W) == (fr["height"], fr["width"]), (fr["frame_id"], fld.shape, fg.shape, L.shape, ids.shape)
        cont = np.dstack([fld.astype(np.float32), L.astype(np.float32)])                        # c2, s2, E, L
        mm = np.memmap(MM, np.uint8, "r+", shape=(n_rows, 6, S, S))
        st = dict(points=0, off=0, mask_px=[], frame_id=fr["frame_id"])
        for row, s in items:
            roi = s["roi"]
            c = crop_cont(cont, roi)
            out = np.empty((6, S, S), np.uint8)
            out[[0, 1, 2, 4]] = np.clip(np.rint(c), 0, 255).astype(np.uint8).transpose(2, 0, 1)
            out[3] = crop_nearest(fg, roi)
            tm = np.isin(ids, s["members"]).astype(np.uint8) * 255
            out[5] = crop_nearest(tm, roi)
            mm[row] = out
            for (x, y), k in zip(s["points"], s["point_ids"]):
                st["points"] += 1; st["off"] += int(ids[int(y), int(x)] != k)
            st["mask_px"].append(int((out[5] > 0).sum()))
        mm.flush(); del mm
        st["s"] = time.perf_counter() - t0; st["n"] = len(items)
        return st
    except Exception as e:
        import traceback
        return dict(frame_id=fr["frame_id"], error=repr(e), tb=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=10); a = ap.parse_args()
    a.workers = min(a.workers, 10)
    F = [json.loads(l) for l in open(f"{R}/index/frames.jsonl")]
    Srows = [json.loads(l) for l in open(f"{R}/index/stacks.jsonl")]
    N = len(Srows); os.makedirs(OUTD, exist_ok=True)
    for f in F:
        for nm in ("field_rgb.png", "fg_chroma.png"):
            assert os.path.exists(os.path.join(f["field_dir"], nm)), f["field_dir"] + "/" + nm
    if os.path.exists(f"{OUTD}/DONE"): os.remove(f"{OUTD}/DONE")
    mm = np.memmap(MM, np.uint8, "w+", shape=(N, 6, S, S)); del mm
    by = collections.defaultdict(list)
    for i, s in enumerate(Srows): by[s["frame_idx"]].append((i, s))
    jobs = [(F[fi], items, N) for fi, items in sorted(by.items())]
    jobs.sort(key=lambda j: -len(j[1]))                       # big frames first for balance
    t0 = time.time(); res = []
    with Pool(a.workers, initializer=cv2.setNumThreads, initargs=(1,)) as pool:
        for i, r in enumerate(pool.imap_unordered(work, jobs, chunksize=2), 1):
            res.append(r)
            if "error" in r: print("ERROR", r["frame_id"], r["tb"], flush=True)
            if i % 250 == 0 or i == len(jobs): print(f"  {i}/{len(jobs)} frames  {time.time() - t0:.1f} s", flush=True)
    errs = [r for r in res if "error" in r]
    if errs: sys.exit(f"{len(errs)} errors")
    wall = time.time() - t0
    pts = sum(r["points"] for r in res); off = sum(r["off"] for r in res); mpx = [p for r in res for p in r["mask_px"]]
    fmeta = {ds: json.load(open(f"{R}/fields/{ds}/field_meta.json")) for ds in sorted({f["dataset"] for f in F})}
    tool_sha = hashlib.sha256(open(TOOL, "rb").read()).hexdigest()
    for ds, m in fmeta.items():
        assert m["fields"]["rgb"]["script_sha256"] == tool_sha and (m["fields"]["rgb"]["sd"], m["fields"]["rgb"]["rho"]) == (1.0, 5.0), ds
    field_wall = {ds: sum(r["wall_s"] for r in m["runs"] if r["input"] == "rgb") for ds, m in fmeta.items()}
    meta = {"file": "field.u8", "shape": [N, 6, S, S], "dtype": "uint8", "order": "stacks.jsonl row order", "channels": CH,
            "channel_notes": {"c2": "orient_field R = round(127.5*(coh*cos2theta+1))", "s2": "orient_field G = round(127.5*(coh*sin2theta+1))",
                              "log_energy": "orient_field B = round(255*min(log10(l1+1)/6.5,1))", "fg_chroma": "orient_field fg_chroma.png (0/255)",
                              "grey_L": "cv2.COLOR_BGR2LAB L of rgb.png (8-bit, 0-255)", "target_mask": "union of the stack's member visible masks, 0/255"},
            "decode": "x = v/127.5 - 1; theta = 0.5*atan2(s2, c2) (line direction, image x right / y down, mod pi); coh = hypot(c2, s2)",
            "geometry": "crop pixel u covers [x0+u*s, x0+(u+1)*s), s = (x1-x0)/384, roi from stacks.jsonl in continuous px (pixel i spans [i,i+1)) = roi_align aligned=True",
            "resampling": {"continuous (c2,s2,log_energy,grey_L)": "bilinear warp onto an n-x grid (n=ceil(s)) + exact n x n box average (anti-aliased bilinear)",
                           "masks (fg_chroma,target_mask)": "nearest at crop-pixel centres"},
            "outside_image": "0 in all channels (contract); note c2=s2=0 decodes to -1, rebuild the in-image window from roi + frame size if needed",
            "orient_field": {"script": TOOL, "script_sha256": tool_sha, "sd": 1.0, "rho": 5.0, "input": "rgb (8-bit Lab float32)", "e_scale": 6.5,
                             "fields_root": f"{R}/fields/<dataset>/<key>/field_rgb.png + fg_chroma.png", "python": sys.executable,
                             "cv2": cv2.__version__, "numpy": np.__version__, "field_wall_s_per_dataset": field_wall,
                             "field_frames": sum(m["counts"]["frames"] for m in fmeta.values())},
            "timing": {"crop_wall_s": round(wall, 1), "workers": a.workers, "frames": len(jobs), "stacks": N,
                       "worker_s_per_frame_mean": round(float(np.mean([r["s"] for r in res])), 3)},
            "checks": {"points": pts, "points_off_member_mask": off, "target_mask_px_in_crop": {"min": int(min(mpx)), "p5": int(np.percentile(mpx, 5)),
                       "median": int(np.median(mpx)), "max": int(max(mpx))}, "stacks_with_empty_target_mask": int(sum(p == 0 for p in mpx))},
            "written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "bytes": os.path.getsize(MM)}
    json.dump(meta, open(f"{OUTD}/meta.json", "w"), indent=1)
    open(f"{OUTD}/DONE", "w").write(f"stacks {N}\nshape {N},6,{S},{S}\nwritten {meta['written']}\n")
    print(json.dumps({k: meta[k] for k in ("shape", "timing", "checks")}, indent=1))


if __name__ == "__main__":
    main()
