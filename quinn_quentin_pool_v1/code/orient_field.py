#!/usr/bin/env python
"""orient_field.py - dense structure-tensor orientation field stored as a dataset (an input to the fusion head beside RGB
and Marigold normals).  `compute` reads pixels only (no ground truth), so the same call runs on real camera frames.

  <out>/<key>/field_rgb.png | field_nrm.png    8-bit RGB PNG, file channels R,G,B = c2, s2, energy
        c2 = coh*cos(2*theta), s2 = coh*sin(2*theta)  -> round(127.5*(x+1));   energy -> round(255*min(log10(l1+1)/6.5, 1))
        decode: x = v/127.5 - 1;  theta = 0.5*atan2(s2, c2);  coh = hypot(c2, s2);  log10(l1+1) = B/255*6.5
        theta = line direction in image coords (x right, y down), defined mod pi; coh = structure_tensor's own (squared)
        coherence; the field is dense and unmasked (mask of ones), computed at native resolution.
  <out>/<key>/fg_chroma.png                    1-bit PNG, chroma_foreground with its original constants; NOT applied to the field
  <out>/field_meta.json, <out>/index.jsonl     parameters + hashes + counts; one row per frame
  key = <case>/<sample_id> (the two parent directories) or the file stem for a flat directory of frames.

  python orient_field.py selftest
  python orient_field.py compute --glob '<DATA>/*/*/rgb.png' --out <OUT> [--workers 8] [--skip-done]
  python orient_field.py compute --input normals --glob '<NRM>/*.png' --out <OUT>              # the globbed files are the normal maps
  python orient_field.py compute --input normals --glob '<DATA>/*/*/rgb.png' --normals-root <NRM> --normals-name normals16.png,normals.png --out <OUT>
  python orient_field.py validate --out <OUT> --data-root <DATA> [--input normals]    # the only mode that scores against ground truth
  python orient_field.py sheet --out <OUT> --data-root <DATA> [--input normals] [--sheet sheet.jpg]
      validation.json / sheet.jpg for the RGB field, validation_nrm.json / sheet_nrm.jpg for the normals field
"""
import argparse, ast, glob, hashlib, json, math, os, struct, sys, tempfile, time, zlib
from multiprocessing import Pool
import cv2, numpy as np

PROBE = "~/holomed/papers/stack_orientation_probe.py"      # origin of the two verbatim functions below (lines 24-46)
DATA = "~/holomed/colsr_stackgen/data_c2k"
OUT = "~/holomed/colsr_stackgen/data_c2k_orient"
NAMES = ("chroma_foreground", "structure_tensor")
SD, RHO, E_SCALE = 1.0, 5.0, 6.5
FIELD = {"rgb": "field_rgb.png", "normals": "field_nrm.png"}; FG = "fg_chroma.png"
COL = {"rgb": "field_rgb", "normals": "field_nrm"}          # index.jsonl column of each field
VALID = {"rgb": "validation.json", "normals": "validation_nrm.json"}; SHEET = {"rgb": "sheet.jpg", "normals": "sheet_nrm.jpg"}
GATE = dict(band=(0.30, 0.60), min_px=30, tol_deg=10.0, median_deg=2.5, within=0.93, vis_frac=0.75, within_vis=0.97, frame_flag=0.70)
VIS_E0, VIS_E1 = 2.5, 3.5                                  # sheet only: energy gate ramps over log10(l1+1) in [2.5, 3.5]

# ---- verbatim copy of stack_orientation_probe.py:24-46; `selftest` asserts source-text and output identity ----
def chroma_foreground(bgr, s_max=70, v_min=45):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    fg = ((hsv[..., 1] < s_max) & (hsv[..., 2] > v_min)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(fg, 8)
    keep = np.zeros_like(fg)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] > 1500: keep[lab == i] = 1
    return keep

def structure_tensor(chans, mask, sd=2.0, rho=10.0):
    J11 = J22 = J12 = 0
    for c in chans:
        g = cv2.GaussianBlur(c, (0, 0), sd)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        J11 = J11 + gx * gx; J22 = J22 + gy * gy; J12 = J12 + gx * gy
    m = mask.astype(np.float32)
    J11, J22, J12 = (cv2.GaussianBlur(J * m, (0, 0), rho) for J in (J11, J22, J12))
    theta = 0.5 * np.arctan2(2 * J12, J11 - J22) + np.pi / 2      # line (not gradient) direction
    tr, det = J11 + J22, J11 * J22 - J12 ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0)); l1, l2 = tr / 2 + disc, tr / 2 - disc
    coh = ((l1 - l2) / (l1 + l2 + 1e-6)) ** 2
    return theta, coh, l1
# ---- end of verbatim copy ----


def func_sources(path):
    src = open(path).read()
    return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in NAMES}


def sha256(x):
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def encode(theta, coh, l1):
    """-> uint8 HxWx3 in FILE order R,G,B = c2, s2, energy."""
    out = np.empty(theta.shape + (3,), np.uint8)
    out[..., 0] = np.clip(np.rint(127.5 * (coh * np.cos(2 * theta) + 1)), 0, 255)
    out[..., 1] = np.clip(np.rint(127.5 * (coh * np.sin(2 * theta) + 1)), 0, 255)
    out[..., 2] = np.rint(255 * np.minimum(np.log10(np.maximum(l1, 0) + 1) / E_SCALE, 1))
    return out


def decode(rgb, e_scale=E_SCALE):
    """uint8 HxWx3 (R,G,B) -> theta in (-pi/2, pi/2], coh, log10(l1+1)."""
    c2 = rgb[..., 0].astype(np.float32) / 127.5 - 1; s2 = rgb[..., 1].astype(np.float32) / 127.5 - 1
    return 0.5 * np.arctan2(s2, c2), np.hypot(c2, s2), rgb[..., 2].astype(np.float32) * (e_scale / 255)


def angdiff(a, b):
    d = np.abs(a - b) % np.pi
    return np.minimum(d, np.pi - d)


def write_atomic(path, data):
    tmp = os.path.join(os.path.dirname(path), ".%s.%d.tmp" % (os.path.basename(path), os.getpid()))
    with open(tmp, "wb") as f: f.write(data if isinstance(data, bytes) else data.encode())
    os.replace(tmp, path)
    return len(data)


def png_bytes(img, *params):
    ok, buf = cv2.imencode(".png", img, list(params)); assert ok
    return buf.tobytes()


def write_field(path, rgb):                                 # cv2 encodes B,G,R: flip so the file really holds R,G,B
    return write_atomic(path, png_bytes(np.ascontiguousarray(rgb[..., ::-1]), cv2.IMWRITE_PNG_COMPRESSION, 3))


def read_field(path):
    bgr = cv2.imread(path, cv2.IMREAD_COLOR); assert bgr is not None, "unreadable " + path
    return bgr[..., ::-1]


def png_size(path):
    with open(path, "rb") as f: b = f.read(26)
    return struct.unpack(">IIBB", b[16:26])                 # width, height, bit depth, colour type (2 = RGB, 0 = grey)


def key_of(path, mode):
    if mode == "stem": return os.path.splitext(os.path.basename(path))[0]
    d = os.path.dirname(path)
    return os.path.basename(os.path.dirname(d)) + "/" + os.path.basename(d)


def find_normals(root, key, names):
    """<root>/<key>/<name> for each name in order (list the 16-bit PNG first to prefer it), then flat <root>/<key>.png|jpg."""
    cands = [os.path.join(root, key, n) for n in names]
    cands += [os.path.join(root, k + e) for k in dict.fromkeys((key, os.path.basename(key))) for e in (".png", ".jpg", ".jpeg")]
    return next((c for c in cands if os.path.exists(c)), None)


def load_normals(path):
    """Normal map (file R,G,B = (n+1)/2, 8- or 16-bit) -> [n_x, n_y, n_z] float32 on a 0-255 scale, bit depth."""
    src = cv2.imread(path, cv2.IMREAD_UNCHANGED); assert src is not None and src.ndim == 3, "unreadable normal map " + str(path)
    bits = 16 if src.dtype == np.uint16 else 8
    src = src.astype(np.float32) * np.float32(255.0 / 65535.0) if bits == 16 else src
    return [src[..., 2].astype(np.float32), src[..., 1].astype(np.float32), src[..., 0].astype(np.float32)], bits


def field_of(chans, sd, rho):
    return structure_tensor(chans, np.ones(chans[0].shape, np.uint8), sd=sd, rho=rho)


def _init():
    cv2.setNumThreads(1)


def compute_one(job):
    key, src, nrm, out, mode, sd, rho, skip = job
    d = os.path.join(out, key); fp = os.path.join(d, FIELD[mode]); fgp = os.path.join(d, FG); t0 = time.perf_counter()
    f = "field_rgb" if mode == "rgb" else "field_nrm"; row = {"key": key}
    if "/" in key: row["case"], row["sample_id"] = key.split("/")
    try:
        if skip and os.path.exists(fp) and (mode != "rgb" or os.path.exists(fgp)):
            w, h = png_size(fp)[:2]; row.update({f: key + "/" + FIELD[mode], f + "_bytes": os.path.getsize(fp), "skipped": True})
            row.update(dict(h=h, w=w, fg_chroma=key + "/" + FG, fg_chroma_bytes=os.path.getsize(fgp)) if mode == "rgb" else dict(nrm_h=h, nrm_w=w))
            return row
        os.makedirs(d, exist_ok=True)
        if mode == "rgb":
            bgr = cv2.imread(src, cv2.IMREAD_COLOR); assert bgr is not None, "unreadable " + src
            lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32); chans = [lab[..., 0], lab[..., 1], lab[..., 2]]
            fg = chroma_foreground(bgr)
            row.update(h=bgr.shape[0], w=bgr.shape[1], src_rgb=src, fg_chroma=key + "/" + FG,
                       fg_chroma_bytes=write_atomic(fgp, png_bytes(fg * 255, cv2.IMWRITE_PNG_BILEVEL, 1)), fg_frac=round(float(fg.mean()), 5))
        else:
            assert nrm, "no normal map for " + key
            chans, bits = load_normals(nrm); row.update(src_nrm=nrm, nrm_bits=bits, nrm_h=chans[0].shape[0], nrm_w=chans[0].shape[1])
        theta, coh, l1 = field_of(chans, sd, rho); enc = encode(theta, coh, l1)
        row.update({f: key + "/" + FIELD[mode], f + "_bytes": write_field(fp, enc), f + "_coh_mean": round(float(coh.mean()), 4),
                    f + "_e_max": round(float(np.log10(max(float(l1.max()), 0) + 1)), 3), f + "_e_sat": round(float((enc[..., 2] == 255).mean()), 6),
                    f + "_s": round(time.perf_counter() - t0, 3)})
        return row
    except Exception as e:
        return {"key": key, "error": repr(e)}


def load_index(out):
    p = os.path.join(out, "index.jsonl")
    return {r["key"]: r for r in map(json.loads, open(p))} if os.path.exists(p) else {}


def cmd_compute(a):
    out = os.path.abspath(os.path.expanduser(a.out)); mode = a.input
    if bool(a.glob) == bool(a.list): sys.exit("give exactly one of --glob / --list")
    paths = glob.glob(os.path.expanduser(a.glob), recursive=True) if a.glob else [os.path.expanduser(l.strip()) for l in open(os.path.expanduser(a.list)) if l.strip() and not l.startswith("#")]
    paths = sorted(os.path.abspath(p) for p in paths)
    if not paths: sys.exit("no input files")
    kmode = a.key if a.key != "auto" else ("parents" if len({os.path.dirname(p) for p in paths}) == len(paths) else "stem")
    keys = [key_of(p, kmode) for p in paths]
    if len(set(keys)) != len(keys): sys.exit("duplicate keys in %s mode; pass --key parents|stem" % kmode)
    meta_p = os.path.join(out, "field_meta.json"); meta = json.load(open(meta_p)) if os.path.exists(meta_p) else {}
    prev = meta.get("fields", {}).get(mode)
    if (prev and (prev["sd"], prev["rho"]) != (a.sd, a.rho)) or (meta and meta["encoding"]["e_scale"] != E_SCALE):
        sys.exit("%s already holds a %s field with other parameters (%s); use a fresh --out" % (out, mode, prev))
    root = os.path.abspath(os.path.expanduser(a.normals_root)) if a.normals_root else None; names = a.normals_name.split(",")
    jobs = [(k, p, (find_normals(root, k, names) if root else p) if mode == "normals" else None, out, mode, a.sd, a.rho, a.skip_done) for k, p in zip(keys, paths)]
    os.makedirs(out, exist_ok=True); rows = load_index(out); failed = []; n_skip = 0; t0 = time.time()
    print("%d inputs, key mode %s, input %s, sd %g rho %g, %d workers -> %s" % (len(jobs), kmode, mode, a.sd, a.rho, a.workers, out), flush=True)
    with Pool(a.workers, initializer=_init) as pool:
        for i, r in enumerate(pool.imap_unordered(compute_one, jobs, chunksize=1), 1):
            if "error" in r: failed.append(r)
            else: n_skip += r.pop("skipped", False); rows.setdefault(r["key"], {}).update(r)
            if i % 100 == 0 or i == len(jobs): print("  %d/%d  %.1f s  %.2f frames/s" % (i, len(jobs), time.time() - t0, i / max(time.time() - t0, 1e-6)), flush=True)
    wall = time.time() - t0; rows = [rows[k] for k in sorted(rows)]
    write_atomic(os.path.join(out, "index.jsonl"), "".join(json.dumps(r) + "\n" for r in rows))
    mine = func_sources(os.path.abspath(__file__)); cases = {}
    for r in rows: cases[r.get("case", "")] = cases.get(r.get("case", ""), 0) + 1
    script = sha256(open(os.path.abspath(__file__), "rb").read())
    for f in meta.get("fields", {}).values(): f.setdefault("script_sha256", meta.get("sha256", {}).get("script"))   # a field keeps the hash of the script that computed it
    meta.setdefault("fields", {})[mode] = {
        "file": FIELD[mode], "script_sha256": script, "sd": a.sd, "rho": a.rho, "mask": "none (ones); dense, native resolution",
        "input": "8-bit Lab (cv2.COLOR_BGR2LAB) as float32, 3 channels" if mode == "rgb" else "normal map n_x,n_y,n_z scaled to 0-255 float32 (16-bit PNG scaled by 255/65535)"}
    meta.update({
        "format": "orient_field/1", "script": os.path.abspath(__file__), "source_functions": "stack_orientation_probe.py:24-46 (verbatim copy)",
        "encoding": {"file_channel_order": "R,G,B", "bits": 8, "R": "c2 = coh*cos(2*theta)", "G": "s2 = coh*sin(2*theta)", "B": "energy = log10(l1+1)",
                     "rg_scale": 127.5, "rg_offset": 1.0, "e_scale": E_SCALE, "rg_encode": "round(127.5*(x+1))", "b_encode": "round(255*min(log10(l1+1)/e_scale, 1))",
                     "decode": "x = v/127.5 - 1; theta = 0.5*atan2(s2, c2); coh = hypot(c2, s2); log10(l1+1) = B/255*e_scale",
                     "theta": "line direction, image coords (x right, y down), defined mod pi",
                     "coh": "structure_tensor's own squared coherence ((l1-l2)/(l1+l2+1e-6))**2", "png_compression": 3},
        "fg_chroma": {"file": FG, "png": "1-bit (0/255 when read with cv2)", "applied_to_field": False,
                      "s_max": chroma_foreground.__defaults__[0], "v_min": chroma_foreground.__defaults__[1], "min_component_area": 1500},
        "sha256": {"chroma_foreground": sha256(mine["chroma_foreground"]), "structure_tensor": sha256(mine["structure_tensor"]), "script": script},
        "counts": {"frames": len(rows), "by_case": cases, "field_rgb": sum("field_rgb" in r for r in rows), "fg_chroma": sum("fg_chroma" in r for r in rows),
                   "field_nrm": sum("field_nrm" in r for r in rows), "bytes": sum(v for r in rows for k, v in r.items() if k.endswith("_bytes"))}})
    meta.setdefault("runs", []).append({"when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "host": os.uname().nodename, "input": mode, "requested": len(jobs),
                                        "written": len(jobs) - n_skip - len(failed), "skipped": n_skip, "failed": len(failed), "workers": a.workers, "wall_s": round(wall, 1), "script_sha256": script})
    write_atomic(meta_p, json.dumps(meta, indent=1) + "\n")
    for r in failed[:20]: print("FAILED", r["key"], r["error"])
    print("written %d, skipped %d, failed %d in %.1f s; index %d frames, %.2f GB -> %s" % (
        len(jobs) - n_skip - len(failed), n_skip, len(failed), wall, len(rows), meta["counts"]["bytes"] / 2 ** 30, out))
    sys.exit(1 if failed else 0)


# ---- ground truth (validate scores against it; sheet only draws it) ----
def instance_axes(m):
    """meta.json -> [(instance, ring-end px, tip-end px)]: long axis = local X of matrix_world, ring end at ring_sign*L/2."""
    K = np.array(m["camera"]["K"], float); w2c = np.array(m["camera"]["world_to_cam_opencv"], float); out = []
    for it in m["instances"]:
        M = np.array(it["matrix_world"], float); ends = []
        for x in (it["ring_sign"] * 0.5 * it["length_m"], -it["ring_sign"] * 0.5 * it["length_m"]):
            uv = K @ (w2c[:3, :3] @ (M @ np.array([x, 0, 0, 1.0]))[:3] + w2c[:3, 3]); ends.append(uv[:2] / uv[2])
        out.append((it, ends[0], ends[1]))
    return out


def validate_one(job):
    key, out, data, e_scale, mode = job
    try:
        d = os.path.join(data, key); m = json.load(open(os.path.join(d, "meta.json")))
        ids = cv2.imread(os.path.join(d, m.get("files", {}).get("ids_raw16", "render_00_ids_raw16.png")), cv2.IMREAD_UNCHANGED)
        assert ids is not None, "no ID map"; ids = ids[..., 2] if ids.ndim == 3 else ids      # red channel (cv2 order B,G,R[,A])
        theta, coh, _ = decode(read_field(os.path.join(out, key, FIELD[mode])), e_scale)
        assert theta.shape == ids.shape, "field %s vs ID map %s" % (theta.shape, ids.shape)
        mp = os.path.join(d, "masks.npz"); amodal = np.load(mp)["amodal"] if os.path.exists(mp) else None
        ys, xs = np.nonzero(ids); idv = ids[ys, xs]; rec = m.get("recipe", {}); rows = []; lo, hi = GATE["band"]
        for i, (it, pr, pt) in enumerate(instance_axes(m)):
            k = it["instance_id"]; u = pt - pr; Lpx = float(np.hypot(u[0], u[1])); u = u / Lpx; sel = idv == k; y, x = ys[sel], xs[sel]
            if amodal is not None: area = int(amodal[i].sum())
            else:
                ap = cv2.imread(os.path.join(d, m.get("files", {}).get("amodal_dir", "render_00_amodal"), "%03d_raw16.png" % k), cv2.IMREAD_UNCHANGED)
                area = int((ap.reshape(ap.shape[0], ap.shape[1], -1)[..., 0] > 0).sum()) if ap is not None else 0
            s = (x - pr[0]) * u[0] + (y - pr[1]) * u[1]; band = (s >= lo * Lpx) & (s <= hi * Lpx)
            row = dict(key=key, id=int(k), case=m.get("case", ""), family=rec.get("family", ""), bed=rec.get("photometric", {}).get("bed_mode", -1),
                       pose=it.get("pose", ""), gold=bool(it.get("gold", False)), Lpx=round(Lpx, 1), vis_px=int(sel.sum()),
                       vis_frac=round(float(sel.sum()) / area, 4) if area else None, nband=int(band.sum()))
            if row["nband"] >= GATE["min_px"]:
                dd = angdiff(theta[y[band], x[band]], math.atan2(u[1], u[0])); cc = coh[y[band], x[band]]
                row.update(err=round(float(np.degrees(np.median(dd))), 3), err_w=round(float(np.degrees((dd * cc).sum() / max(float(cc.sum()), 1e-6))), 3),
                           coh=round(float(np.median(cc)), 3))
            rows.append(row)
        return key, rows, None
    except Exception as e:
        return key, [], repr(e)


def summ(R):
    e = np.array([r["err"] for r in R], float)
    if not len(e): return {"n": 0}
    return {"n": len(e), "median_deg": round(float(np.median(e)), 3), "p90_deg": round(float(np.percentile(e, 90)), 2), "within_5": round(float((e <= 5).mean()), 4),
            "within_10": round(float((e <= GATE["tol_deg"]).mean()), 4), "coh_median": round(float(np.median([r["coh"] for r in R])), 3)}


def cmd_validate(a):
    out = os.path.abspath(os.path.expanduser(a.out)); data = os.path.abspath(os.path.expanduser(a.data_root))
    e_scale = json.load(open(os.path.join(out, "field_meta.json")))["encoding"]["e_scale"]
    mode = a.input; keys = sorted(k for k, r in load_index(out).items() if COL[mode] in r); t0 = time.time()
    with Pool(a.workers, initializer=_init) as pool:
        res = pool.map(validate_one, [(k, out, data, e_scale, mode) for k in keys], chunksize=4)
    errors = [{"key": k, "error": e} for k, _, e in res if e]; inst = [r for _, rows, _ in res for r in rows]; ev = [r for r in inst if "err" in r]
    err = np.array([r["err"] for r in ev], float); hv = np.array([r["vis_frac"] is not None and r["vis_frac"] >= GATE["vis_frac"] for r in ev], bool)
    tol = GATE["tol_deg"]; med = float(np.median(err)); w = float((err <= tol).mean()); wv = float((err[hv] <= tol).mean())
    gates = {"median_err_deg": {"value": round(med, 3), "limit": "<= %g" % GATE["median_deg"], "n": len(err), "pass": med <= GATE["median_deg"]},
             "within_10deg": {"value": round(w, 4), "limit": ">= %g" % GATE["within"], "n": len(err), "n_within": int((err <= tol).sum()), "pass": w >= GATE["within"]},
             "within_10deg_vis75": {"value": round(wv, 4), "limit": ">= %g" % GATE["within_vis"], "n": int(hv.sum()), "n_within": int((err[hv] <= tol).sum()), "pass": wv >= GATE["within_vis"]}}
    frames = []
    for k, rows, e in res:
        R = [r for r in rows if "err" in r]; fe = [r["err"] for r in R]
        frames.append({"key": k, "n_inst": len(rows), "n_eval": len(R), "n_within": sum(x <= tol for x in fe),
                       "within_10": round(sum(x <= tol for x in fe) / len(fe), 4) if fe else None, "median_deg": round(float(np.median(fe)), 3) if fe else None})
    flagged = sorted((f for f in frames if f["n_eval"] and f["within_10"] < GATE["frame_flag"]), key=lambda f: (f["within_10"], -f["median_deg"]))

    def by(fn):
        g = {}
        for r in ev: g.setdefault(str(fn(r)), []).append(r)
        return {k: summ(v) for k, v in sorted(g.items())}
    vb = lambda r: "unknown" if r["vis_frac"] is None else "<0.50" if r["vis_frac"] < 0.5 else "0.50-0.75" if r["vis_frac"] < 0.75 else "0.75-0.95" if r["vis_frac"] < 0.95 else ">=0.95"
    have = set(keys); want = sorted(os.path.relpath(os.path.dirname(p), data) for p in glob.glob(os.path.join(data, "*", "*", "meta.json")))
    cols = ("key", "id", "pose", "gold", "Lpx", "vis_px", "vis_frac", "nband", "err", "err_w", "coh")
    doc = {"out": out, "input": mode, "field": FIELD[mode], "data_root": data, "when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "params": GATE, "passed": all(g["pass"] for g in gates.values()) and not errors,
           "gates": gates,
           "counts": {"frames": len(keys), "frame_errors": len(errors), "instances": len(inst), "evaluated": len(ev), "not_evaluated_band_px_lt_%d" % GATE["min_px"]: len(inst) - len(ev),
                      "evaluated_vis75": int(hv.sum()), "vis_frac_unknown": sum(r["vis_frac"] is None for r in inst), "frames_without_evaluated_instance": sum(not f["n_eval"] for f in frames),
                      "data_root_samples": len(want), "data_root_samples_without_field": len([k for k in want if k not in have])},
           "err_deg_percentiles": {"p%g" % q: round(float(np.percentile(err, q)), 3) for q in (5, 25, 50, 75, 90, 95, 99)},
           "err_w_deg_median": round(float(np.median([r["err_w"] for r in ev])), 3),
           "by_case": by(lambda r: r["case"]), "by_family": by(lambda r: r["family"]), "by_pose": by(lambda r: r["pose"]), "by_gold": by(lambda r: r["gold"]),
           "by_bed_mode": by(lambda r: r["bed"]), "by_vis_frac": by(vb),
           "flagged_frames_within10_lt_%g" % GATE["frame_flag"]: flagged, "missing_fields": [k for k in want if k not in have][:200], "errors": errors,
           "frames": frames, "instances": {"columns": cols, "rows": [[r.get(c) for c in cols] for r in inst]}}
    write_atomic(os.path.join(out, VALID[mode]), json.dumps(doc) + "\n")
    print("%d frames, %d instances, %d evaluated (%d with >= %g visible), %d not evaluated (< %d px in band), %d frame errors, %.1f s" % (
        len(keys), len(inst), len(ev), int(hv.sum()), GATE["vis_frac"], len(inst) - len(ev), GATE["min_px"], len(errors), time.time() - t0))
    for n, g in gates.items(): print("  %-20s %-8s %s  (limit %s, n=%d)" % (n, g["value"], "PASS" if g["pass"] else "FAIL", g["limit"], g["n"]))
    print("  frames with < %g of instances within %g deg: %d" % (GATE["frame_flag"], tol, len(flagged)))
    for f in flagged: print("    %s  %d/%d within, median %.1f deg" % (f["key"], f["n_within"], f["n_eval"], f["median_deg"]))
    if doc["counts"]["data_root_samples_without_field"]: print("  WARNING: %d samples under %s have no field" % (doc["counts"]["data_root_samples_without_field"], data))
    for e in errors[:20]: print("  ERROR", e["key"], e["error"])
    print("-> %s  %s" % (os.path.join(out, VALID[mode]), "PASSED" if doc["passed"] else "FAILED"))
    sys.exit(0 if doc["passed"] else 1)


def field_vis(rgb, e_scale):
    """hue = theta, value = coherence gated by energy."""
    theta, coh, lg = decode(rgb, e_scale); hue = ((theta % np.pi) / np.pi * 179).astype(np.uint8)
    val = np.clip(coh * np.clip((lg - VIS_E0) / (VIS_E1 - VIS_E0), 0, 1), 0, 1)
    return cv2.cvtColor(np.stack([hue, np.full_like(hue, 255), (val * 255).astype(np.uint8)], -1), cv2.COLOR_HSV2BGR)


def put(img, txt, org=(8, 20), scale=0.5):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA); cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def cmd_sheet(a):
    out = os.path.abspath(os.path.expanduser(a.out)); data = os.path.abspath(os.path.expanduser(a.data_root)); idx = load_index(out)
    fm = json.load(open(os.path.join(out, "field_meta.json"))); e_scale = fm["encoding"]["e_scale"]
    mode = a.input; keys = sorted(k for k, r in idx.items() if COL[mode] in r); by = {}; pick = []
    for k in keys: by.setdefault(k.split("/")[0] if "/" in k else "", []).append(k)
    for c in sorted(by): pick += [(by[c][len(by[c]) * (j + 1) // (a.per_case + 1)], "") for j in range(min(a.per_case, len(by[c])))]
    vp = os.path.join(out, VALID[mode]); fr = {f["key"]: f for f in json.load(open(vp))["frames"]} if os.path.exists(vp) else {}
    worst = sorted((f for f in fr.values() if f["n_eval"]), key=lambda f: (f["within_10"], -f["median_deg"]))
    pick += [(f["key"], "WORST  ") for f in worst if f["key"] not in dict(pick)][: a.worst]
    tiles = []; lo, hi = GATE["band"]
    for key, tag in pick:
        bgr = cv2.imread(idx[key].get("src_rgb") or os.path.join(data, key, "rgb.png"), cv2.IMREAD_COLOR); mp = os.path.join(data, key, "meta.json")
        if os.path.exists(mp):                              # projected long axes: green = full, yellow = scored 30-60% band, red dot = ring end
            for it, pr, pt in instance_axes(json.load(open(mp))):
                P = lambda t: tuple(int(round(v)) for v in pr + t * (pt - pr))
                cv2.line(bgr, P(0), P(1), (0, 255, 0), 2, cv2.LINE_AA); cv2.line(bgr, P(lo), P(hi), (0, 255, 255), 5, cv2.LINE_AA); cv2.circle(bgr, P(0), 8, (0, 0, 255), -1, cv2.LINE_AA)
        vis = field_vis(read_field(os.path.join(out, key, FIELD[mode])), e_scale); h = int(round(a.tile_w * bgr.shape[0] / bgr.shape[1])); f = fr.get(key)
        pair = [(bgr, "%s%s%s" % (tag, key, "  within 10deg %d/%d  median %.1f deg" % (f["n_within"], f["n_eval"], f["median_deg"]) if f and f["n_eval"] else ""))]
        if mode == "normals": pair.append((cv2.imread(idx[key]["src_nrm"], cv2.IMREAD_COLOR), "normal map (field input)"))
        pair.append((vis, "%s: hue = theta, value = coherence x energy gate" % FIELD[mode])); lab = [l for _, l in pair]
        pair = [cv2.resize(x, (a.tile_w, h), interpolation=cv2.INTER_AREA) for x, _ in pair]
        for x, l in zip(pair, lab): put(x, l)
        tiles.append(cv2.copyMakeBorder(np.hstack(pair), 2, 2, 2, 2, cv2.BORDER_CONSTANT))
    hm = max(t.shape[0] for t in tiles); tiles = [cv2.copyMakeBorder(t, 0, hm - t.shape[0], 0, 0, cv2.BORDER_CONSTANT) for t in tiles]
    rows = [np.hstack(tiles[i:i + a.cols] + [np.zeros_like(tiles[0])] * (a.cols - len(tiles[i:i + a.cols]))) for i in range(0, len(tiles), a.cols)]
    W = rows[0].shape[1]; head = np.zeros((44, W, 3), np.uint8); bw = min(720, W // 2)
    ramp = np.tile(np.linspace(0, 179, bw).astype(np.uint8)[None], (16, 1))
    head[4:20, W - bw - 60:W - 60] = cv2.cvtColor(np.stack([ramp, np.full_like(ramp, 255), np.full_like(ramp, 255)], -1), cv2.COLOR_HSV2BGR)
    for dg in (0, 45, 90, 135, 180): put(head, "%d" % dg, (W - bw - 60 + int(dg / 180 * bw) - 8, 38), 0.45)
    put(head, "orient_field sheet: %s %s | sd %g rho %g | left: RGB + projected long axes (yellow = scored band, red = ring end) | theta deg (0 = image x, 90 = image y):" % (
        os.path.basename(out), FIELD[mode], fm["fields"][mode]["sd"], fm["fields"][mode]["rho"]), (8, 18), 0.45)
    sheet = os.path.abspath(os.path.expanduser(a.sheet)) if a.sheet else os.path.join(out, SHEET[mode])
    ok, buf = cv2.imencode(".jpg", np.vstack([head] + rows), [cv2.IMWRITE_JPEG_QUALITY, 88]); assert ok; write_atomic(sheet, buf.tobytes())
    print("%d frames (%d per case + %d worst) -> %s" % (len(pick), a.per_case, sum(1 for _, t in pick if t), sheet))


def png_raw(path):
    """Independent PNG decode (zlib only; 8-bit, non-interlaced) -> colour type, HxWxC uint8 in on-disk sample order."""
    b = open(path, "rb").read(); assert b[:8] == b"\x89PNG\r\n\x1a\n"; p = 8; idat = b""
    while p < len(b):
        n, typ = struct.unpack(">I4s", b[p:p + 8]); body = b[p + 8:p + 8 + n]; p += 12 + n
        if typ == b"IHDR": w, h, depth, ctype, _, _, lace = struct.unpack(">IIBBBBB", body)
        elif typ == b"IDAT": idat += body
    assert depth == 8 and lace == 0; c = {0: 1, 2: 3, 6: 4}[ctype]
    raw = np.frombuffer(zlib.decompress(idat), np.uint8).reshape(h, 1 + w * c); out = np.zeros((h, w * c), np.int32)
    for y in range(h):
        f = raw[y, 0]; line = raw[y, 1:].astype(np.int32); up = out[y - 1] if y else np.zeros(w * c, np.int32); cur = out[y]
        for x in range(w * c):
            l = cur[x - c] if x >= c else 0; ul = up[x - c] if x >= c else 0; t = up[x]
            if f == 4: pa, pb, pc = abs(t - ul), abs(l - ul), abs(l + t - 2 * ul); pred = l if pa <= pb and pa <= pc else (t if pb <= pc else ul)
            else: pred = (0, l, t, (l + t) // 2)[f]
            cur[x] = (line[x] + pred) & 255
    return ctype, out.astype(np.uint8).reshape(h, w, c)


def cmd_selftest(a):
    probe = os.path.expanduser(a.probe); frame = os.path.expanduser(a.frame) if a.frame else sorted(glob.glob(os.path.join(os.path.expanduser(DATA), "*", "*", "rgb.png")))[0]
    # 1. the copies against the originals: same source text, and the same output on a real frame (originals exec'd from their AST)
    theirs, mine = func_sources(probe), func_sources(os.path.abspath(__file__)); ns = {"cv2": cv2, "np": np}
    for n in NAMES: assert mine[n] == theirs[n], "source text of %s differs from %s" % (n, probe)
    for node in ast.parse(open(probe).read()).body:
        if isinstance(node, ast.FunctionDef) and node.name in NAMES: exec(compile(ast.Module([node], type_ignores=[]), probe, "exec"), ns)
    bgr = cv2.imread(frame, cv2.IMREAD_COLOR); assert bgr is not None, frame
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32); chans = [lab[..., 0], lab[..., 1], lab[..., 2]]; ones = np.ones(bgr.shape[:2], np.uint8)
    fg = chroma_foreground(bgr); assert np.array_equal(fg, ns["chroma_foreground"](bgr)) and fg.any() and not fg.all()
    for args in ((chans, ones, SD, RHO), (chans, fg, SD, RHO), (chans, fg)):
        for x, y in zip(structure_tensor(*args), ns["structure_tensor"](*args)): assert x.dtype == y.dtype and np.array_equal(x, y)
    print("ok  copies == originals: source text identical; outputs identical on %s (chroma_foreground; structure_tensor at sd %g rho %g unmasked and masked, and at its defaults)" % (frame, SD, RHO))
    print("    sha256 chroma_foreground %s\n    sha256 structure_tensor  %s" % (sha256(mine["chroma_foreground"]), sha256(mine["structure_tensor"])))
    # 2. encode/decode round trip on random values: half an 8-bit step on c2/s2 (1/255) and on energy (e_scale/510)
    rng = np.random.default_rng(0); th = rng.uniform(0, np.pi, (256, 256)).astype(np.float32); co = rng.uniform(0, 1, th.shape).astype(np.float32)
    l1 = (10 ** rng.uniform(0, 7.5, th.shape)).astype(np.float32); enc = encode(th, co, l1); thd, cod, lgd = decode(enc)
    assert enc.dtype == np.uint8 and np.abs(cod - co).max() <= math.sqrt(2) / 255 + 1e-5
    e5 = np.degrees(angdiff(thd, th)[co >= 0.5]).max(); e1 = np.degrees(angdiff(thd, th)[co >= 0.1]).max(); assert e5 < 0.33 and e1 < 1.65, (e5, e1)
    lg = np.minimum(np.log10(l1 + 1), E_SCALE); assert np.abs(lgd - lg).max() <= E_SCALE / 510 + 1e-4 and (enc[..., 2][np.log10(l1 + 1) >= E_SCALE] == 255).all()
    print("ok  encode/decode round trip: coh err max %.4f, theta err max %.3f deg (coh >= 0.5) / %.3f deg (coh >= 0.1), log-energy err max %.4f" % (np.abs(cod - co).max(), e5, e1, np.abs(lgd - lg).max()))
    with tempfile.TemporaryDirectory() as td:
        # 3. channel order on disk, checked with a PNG decoder that does not go through cv2
        small = enc[:24, :40]; p = os.path.join(td, "small.png"); write_field(p, small); ctype, raw = png_raw(p)
        assert ctype == 2 and np.array_equal(raw, small) and not np.array_equal(raw, small[..., ::-1]) and np.array_equal(read_field(p), small)
        print("ok  file sample order is R,G,B = c2, s2, energy (zlib PNG decode of a written field, 8-bit colour type 2); read_field returns the same array")
        # 4. angle convention: gratings whose lines run at a known angle in image coords (x right, y down)
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32); worst = 0.0
        for deg in (0, 30, 60, 90, 135, 170):
            phi = math.radians(deg); img = (127.5 + 100 * np.sin(2 * np.pi * (-math.sin(phi) * xx + math.cos(phi) * yy) / 16.0)).astype(np.float32)
            p = os.path.join(td, "g.png"); write_field(p, encode(*field_of([img], SD, RHO))); thd, cod, _ = decode(read_field(p)); c = slice(32, -32)
            e = float(np.degrees(angdiff(thd[c, c], phi)).max()); worst = max(worst, e); assert e < 1.0 and cod[c, c].min() > 0.9, (deg, e, cod[c, c].min())
        print("ok  angle convention: decoded theta = line direction atan2(dy, dx) mod pi on gratings at 0/30/60/90/135/170 deg (max err %.2f deg)" % worst)
        # 5. the real frame through the whole path: compute -> PNG on disk -> decode
        theta, coh, l1 = field_of(chans, SD, RHO); enc = encode(theta, coh, l1); p = os.path.join(td, FIELD["rgb"]); nb = write_field(p, enc)
        assert png_size(p) == (bgr.shape[1], bgr.shape[0], 8, 2) and np.array_equal(read_field(p), enc); thd, cod, lgd = decode(read_field(p)); m = coh > 0.5
        e = np.degrees(angdiff(thd[m], theta[m])); assert e.max() < 0.33 and np.abs(cod - coh).max() <= math.sqrt(2) / 255 + 1e-5
        pf = os.path.join(td, FG); write_atomic(pf, png_bytes(fg * 255, cv2.IMWRITE_PNG_BILEVEL, 1)); back = cv2.imread(pf, cv2.IMREAD_UNCHANGED)
        assert png_size(pf)[2:] == (1, 0) and np.array_equal(back, fg * 255)
        print("ok  real frame via disk: %d KB field, theta err median %.3f / max %.3f deg where coh > 0.5 (%.1f%% of px), coh err max %.4f, energy max log10 %.2f (scale %g), 1-bit mask round trip exact" % (
            nb // 1024, np.median(e), e.max(), 100 * m.mean(), np.abs(cod - coh).max(), float(np.log10(l1.max() + 1)), E_SCALE))
    print("selftest passed")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0]); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("compute"); p.add_argument("--glob", default=""); p.add_argument("--list", default=""); p.add_argument("--input", choices=("rgb", "normals"), default="rgb")
    p.add_argument("--normals-root", default="", help="normal maps live here by key; without it the --glob/--list files are the normal maps")
    p.add_argument("--normals-name", default="normals16.png,normals.png", help="file name(s) under <normals-root>/<key>/, in order of preference")
    p.add_argument("--out", default=OUT); p.add_argument("--sd", type=float, default=SD); p.add_argument("--rho", type=float, default=RHO)
    p.add_argument("--workers", type=int, default=8); p.add_argument("--skip-done", action="store_true")
    p.add_argument("--key", choices=("auto", "parents", "stem"), default="auto", help="auto: <case>/<sample_id> when every input sits alone in its directory, else the file stem")
    p.set_defaults(fn=cmd_compute)
    p = sub.add_parser("validate"); p.add_argument("--out", default=OUT); p.add_argument("--data-root", default=DATA); p.add_argument("--input", choices=("rgb", "normals"), default="rgb"); p.add_argument("--workers", type=int, default=8); p.set_defaults(fn=cmd_validate)
    p = sub.add_parser("sheet"); p.add_argument("--out", default=OUT); p.add_argument("--data-root", default=DATA); p.add_argument("--sheet", default=""); p.add_argument("--input", choices=("rgb", "normals"), default="rgb")
    p.add_argument("--per-case", type=int, default=2); p.add_argument("--worst", type=int, default=4); p.add_argument("--tile-w", type=int, default=640); p.add_argument("--cols", type=int, default=2)
    p.set_defaults(fn=cmd_sheet)
    p = sub.add_parser("selftest"); p.add_argument("--probe", default=PROBE); p.add_argument("--frame", default=""); p.set_defaults(fn=cmd_selftest)
    a = ap.parse_args(); a.fn(a)


if __name__ == "__main__":
    main()
