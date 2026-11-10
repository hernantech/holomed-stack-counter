"""live_loop.py — the demo loop, one frame at a time (readout of record, 2026-10-26). Composes pieces that are each already measured:
  Phase 1   SAM 3 "metal" conf 0.3 (ultralytics SAM3SemanticPredictor) -> island label map   [or --labelmaps DIR of precomputed maps]
  Gate      per island: area >= 3000 px AND ROI centre inside the central (1-2*edge) of the frame (centre-based, never extent-based)
  Counter   HolomedStackCounter v0.2.1 `qq.py image --mask` per island (frozen CoLSR ring boxes + QSet heads)  [--qq-json DIR to reuse]
  Readout   readout_rule.frame_total branch order: heads if rings<=3 else ring boxes; ring-less island = 1
  Gate      --gate orientation (default; verified held-out 2026-10-27 night): per READOUT-KEPT island (kept_islands) sense SMALL/TUMBLED/COMPACT/FANNED/DENSE/LOOSE and take the count
            source that orientation makes reliable, frame = sum (orientation_equations.py; docs/ORIENTATION_EQUATIONS_2026-10-27.md)
            --gate profile = readout_rule.profile_gate (frame-max strength) · --gate off = readout of record only
  Flags     NOT_A_ROW: rings>0 and rings/count<=0.35 (candidate, 1 FP/91 on 10-24) · NO_RINGS: rings==0 (head count untrusted)
  Display   per-island count + flag, tray total, hysteresis: the displayed integer changes only when the new reading differs by >=1
            on two consecutive updates (kills rounding flicker; 31 % of 10-24 frames sat within 0.15 of a .5 edge)
Validation: run over the 97 live frames with --labelmaps results/trayapp_v021_2026-10-26/labelmaps_sam3_c03 --qq-json .../json_qq_sam3_c03
the `reading` column must reproduce readout_rule.py exactly (29 % / ±1 74 % / MAE 1.09); `final` must be 35 / 81 / 1.08 with
--gate profile and 40 / ±1 84 / ±2 92 / MAE 0.86 with --gate orientation (40 / 85 / 93 / 0.84 with the 2026-10-28 truth correction of 20261024_064335: 14 -> 10, applied automatically from truth_corrections_*.csv) — those rows are with --erode 0. With the 2026-10-28 DEFAULT --erode 4 --peaks tensor: 10-24 reading 37/79/93/0.91, final 42/92/99/0.67; 10-27 reading 53/89/98/0.61, final 61/91/96/0.54; graded Round 6 --scene bundled final 31/76/81/1.37. Anything else is a bug in this file, not a new result.
usage: python3 live_loop.py --frames <dir> --out <dir> [--labelmaps DIR] [--qq-json DIR] [--sam3 sam3.pt --device mps] [--truth snapshots_graded.csv]
"""
import argparse, time, csv, glob, json, os, re, subprocess, sys, numpy as np, cv2
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from readout_rule import frame_total, profile_gate
from orientation_equations import island_feats, orient_island, kept_islands, check_feats
try:
    import joblib; _SIZE = joblib.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "island_size_gbr_1024.joblib"))   # component 7: island-size regressor, METRIC ONLY (Sean 2026-10-27)
except Exception:
    _SIZE = None

QQ_PY = "/Applications/HolomedStackCounter.app/Contents/Resources/python/bin/python3"
QQ_DIR = "/Applications/HolomedStackCounter.app/Contents/Resources/app/mac"
NOT_A_ROW = lambda r, c: (r > 0 and c is not None and c > 0 and r / c <= 0.35)

TEXTS = ["metal surgical instrument", "metal"]

SAM_FLOOR, SAM_BIG = 0.15, 0.01   # H161: predictor runs at the floor; below conf a mask counts only when nothing reached conf and it covers >= 1 % of the frame (11-01: stack scored 0.24-0.29, count fell to 0; 0 fires on 32 empty frames)

def phase1_sam3(model, img, conf=0.3, imgsz=1008, min_area=400):
    res = model(img, text=TEXTS)  # SAM3SemanticPredictor accepts the prompt per call (verified on MPS 2026-10-26, ~1.4 s/frame at 1080p)
    H, W = img.shape[:2]; union = np.zeros((H, W), np.uint8); low = np.zeros((H, W), np.uint8)
    for r in res:
        if r.masks is None: continue
        for m, c in zip(r.masks.data.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            b = (cv2.resize(m.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
            if c >= conf: union |= b
            elif b.mean() >= SAM_BIG: low |= b
    if not union.any(): union = low
    n, lab, st, _ = cv2.connectedComponentsWithStats(union)
    out = np.zeros((H, W), np.uint16); k = 0
    for i in range(1, n):
        if st[i, 4] >= min_area: k += 1; out[lab == i] = k
    return out

def islands_from_map(lab, min_area=1500, max_frac=0.2):
    H, W = lab.shape; out = []
    for k in [int(v) for v in np.unique(lab) if v != 0]:
        m = lab == k; a = int(m.sum())
        if a < min_area or a > max_frac * H * W: continue
        out.append((k, m))
    return out

def run_qq(frame_path, masks, workdir):
    os.makedirs(workdir, exist_ok=True); args = []
    for k, m in masks:
        p = os.path.abspath(os.path.join(workdir, f"m_{k}.png")); cv2.imwrite(p, (m * 255).astype(np.uint8)); args += ["--mask", p]
    r = subprocess.run([QQ_PY, "qq.py", "--device", "metal", "image", os.path.abspath(frame_path), *args, "--out", os.path.abspath(workdir)], cwd=QQ_DIR, capture_output=True, text=True, env=dict(os.environ, PYTHONNOUSERSITE="1"))   # PYTHONNOUSERSITE: the bundled python must not see ~/Library site-packages (2026-10-27: silent empty stacks without it)
    open(os.path.join(workdir, "qq.log"), "w").write(r.stdout[-4000:] + "\n--- stderr ---\n" + r.stderr[-4000:])
    j = glob.glob(os.path.join(workdir, "*_count.json")); return json.load(open(j[0]))["stacks"] if j else []

# Bundled scene weights (rings, heads, peaks_p, peaks_top3) per sensed state — equation chat fit on graded Round 6 (take held out 38/68/78/1.40; pool alone 1.41).
DRAPED_W = {"SMALL": (0.0, 1.0, 0.0, 0.0), "TUMBLED": (0.14, 0.86, 0.0, 0.0), "FANNED": (0.33, 0.42, 0.25, 0.0), "DENSE": (0.0, 0.0, 0.30, 0.70), "LOOSE": (0.10, 0.45, 0.06, 0.39)}   # refit on GRADED Round 6 (268 clean frames), 2026-10-28 14:30

def rows_flags_tmp(per_island): return "|".join(p["flag"] for p in per_island)


def write_partial(a, stem, kept_h, per, namer_per):
    """0.5.1: islands finished so far in this read, each built exactly as the hinge-led orientation[] entry below (non-forceps = 1)."""
    isl = []
    for k, hp in enumerate(per):
        ys_, xs_ = np.where(kept_h[k][1]); other_ = bool(namer_per and namer_per[k].get("cls") not in (None, "forceps"))
        c_ = 1 if (other_ and hp.get("n") is None) else int(hp.get("n") or 0)
        isl.append(dict(k=k, label=k + 1, state="OTHER" if other_ else "HINGE", count=c_, centre=[round(float(xs_.mean())), round(float(ys_.mean()))], hinge=hp, namer=(namer_per[k] if namer_per else None)))
    fp = os.path.join(a.out, stem + ".partial"); tmp = fp + ".tmp"
    json.dump(dict(frame=stem, n_islands=len(kept_h), done=isl, t=time.time()), open(tmp, "w")); os.replace(tmp, fp)


def overlap_islands(img, kept_h, a, LMM, NAMER, HINGE, HTHR, stem, T):
    """0.5.1 (Sean 11-07, CPU/GPU combo): the 0.5.0 sequence landmarks(all, CPU) -> namer(all, GPU) -> hinge(each, GPU server) becomes a
    pipeline: a CPU thread runs the landmark detector island by island and sets each island's tips-down flip; the main thread runs the namer
    meanwhile, then each island's hinge read as soon as that island's flip is known. Same functions, same inputs, same order of results."""
    import threading
    from landmark_median import frame_median, canonical_crop, frame_hinges
    n = len(kept_h); lm_per = [None] * n; flips = [None] * n; ev = [threading.Event() for _ in range(n)]; err = []
    def cpu():
        try:
            for k, (x_, mk_) in enumerate(kept_h):
                _, p = frame_median(img, [kept_h[k]], LMM, a.ring_source, a.lm_device); p_ = p[0]; lm_per[k] = p_
                cc_ = canonical_crop(img, mk_); ys_ = [(b_[1][1] + b_[1][3]) / 2 for b_ in (p_.get("boxes") or []) if int(b_[0]) == 5 and b_[2] >= 0.25]
                flips[k] = cc_ is not None and bool(ys_) and float(np.mean(ys_)) < 0.5 * cc_.shape[0]; ev[k].set()
        except Exception as e_:
            err.append(e_)
            for e2 in ev: e2.set()
    th = threading.Thread(target=cpu, daemon=True); th.start()
    ccs = [canonical_crop(img, mk_) for _, mk_ in kept_h]; idx = [i for i, c in enumerate(ccs) if c is not None]
    try: res_ = NAMER.classify([ccs[i] for i in idx])
    except Exception as e_: res_ = [dict(error=str(e_)[:120]) for _ in idx]; print(f"namer error: {e_}", flush=True)
    namer_per = [dict(cls=None, error="empty crop") for _ in kept_h]
    for i, r_ in zip(idx, res_): namer_per[i] = r_
    T.append(('namer', time.time()))
    skip = [bool(namer_per and namer_per[k].get("cls") not in (None, "forceps")) for k in range(n)] if (namer_per and not a.namer_guard) else None
    per = []
    for k in range(n):
        ev[k].wait()
        if err: raise err[0]
        _, hp = frame_hinges(img, [kept_h[k]], HINGE, HTHR, os.path.join(a.save_crops, stem) if a.save_crops else None, [flips[k]], skip=([skip[k]] if skip else None), k0=k)
        per.append(hp[0])
        if a.partial and a.count_source == "hinge":
            try: write_partial(a, stem, kept_h, per, namer_per)
            except Exception as e_: print(f"partial write failed: {e_}", flush=True)
    th.join()
    return sum(int(p["n"] or 0) for p in per), per, int(round(sum(p["med"] for p in lm_per))), lm_per, flips, namer_per

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--labelmaps", default=""); ap.add_argument("--qq-json", default="")
    ap.add_argument("--sam3", default=""); ap.add_argument("--device", default="mps"); ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--truth", default=""); ap.add_argument("--min-area", type=int, default=3000); ap.add_argument("--edge", type=float, default=0.08)
    ap.add_argument("--gate", choices=("off", "profile", "orientation"), default="orientation", help="orientation = DEFAULT (2026-10-27 night: with kept_islands, held-out 57 states 60/86/95/0.65 vs readout 51/86/95/0.75; 97 frames 40/84/92/0.86 vs 29/74/89/1.09); off = readout of record; profile = profile_gate; orientation = per-island orientation equation")
    ap.add_argument("--hold", choices=("hyst2", "mode7", "mode7plain"), default="hyst2", help="display rule: hyst2 = 2-frame hysteresis with re-stage reset (default); mode7 = mode of the last 7 frames, change only when >= 4 agree, +/-1 changes need all 7, FREEZE on a transition (island count change or NO_RINGS jump) — candidate from the 10-27 full-session replay (changed-in-window 20 -> 14 of 57, exact 60 -> 70 %), PROVISIONAL; for CONTINUOUS feeds only — never for sparse snapshot sets. mode7plain = the same vote with NO transition trigger (equation chat re-score 10-28: fewest in-window changes, 12/57; the 7-frame vote alone absorbs 3 hand frames)")
    ap.add_argument("--peaks", choices=("profile", "tensor"), default="profile", help="profile source for the gate: profile = fixed-axis stack_profile_count (default, validated); tensor = tensor-guided band count (2026-10-28)"); ap.add_argument("--draped", action="store_true", help="VOID 2026-10-28 (it detected a 4K/1080p mask mis-pairing, see log) — kept for the record, do not use: add the DRAPED state = not SMALL and structure-tensor coherence < 0.5; island count = 0.24*rings + 0.73*heads + 0.03*tensor peaks (frame total rounded). Held-out fx 21/57/79/2.10 vs gate 2.99; bench unchanged"); ap.add_argument("--work-width", type=int, default=1920, help="2026-10-28 FIX (equation chat found it): HolomedStackCounter qq.py returns roi/area/boxes in ITS frame (1920 wide). Frames and label maps wider than this are resized to it at load (INTER_AREA / INTER_NEAREST) so kept_islands area-joins, the edge gate and min_area mean the same thing as on the bench. Round 6 frames are 3840x2160 and were mis-joined before this. 0 = off"); ap.add_argument("--scene", choices=("bench", "bundled", "draped"), default="bench", help="2026-10-28 scene-level mode (state-weight fit, equation chat, corrected 1920 join): bench = the orientation gate as validated, tools LAID across the roll or small stacks side by side; bundled (alias: draped) = ONE tight bundle of 3-20 tools hung over the same towel roll with the rings piled on each other (Round 6) — same drape, same roll, so no colour cue separates them and CoLSR rings hide each other (bias -3.3): per sensed state a WEIGHTED sum of rings/heads/profile/tensor instead of one source (fit on Round 6, leave-one-take-out 37/59/71/1.64 vs pool 2.00 vs gate 2.69). Operator toggle until a second draped session exists"); ap.add_argument("--bundled-weights", action="store_true", help="bundled scene: use the fitted per-state weight table instead of the pool count (Round 6 graded: table 1.40 vs pool 1.41 MAE — a tie; the pool is the default because it is simpler)"); ap.add_argument("--dense-cap", type=float, default=0.0, help="cap the DENSE count at this multiple of heads when heads exist (1.5 tested: bench untouched, fx 2.69 -> 2.61; runaway profile 42 -> 27 on a truth of 20). 0 = off"); ap.add_argument("--hold-window-s", type=float, default=0.0, help="2026-10-28 (arm4k hold test): size the mode7/mode7plain vote in SECONDS, not frames: votes = max(3, round(window_s * fps)). A 7-frame vote is meaningless below ~3 updates/s. 0 = 7 frames as before"); ap.add_argument("--fps", type=float, default=1.0, help="update rate of the frame sequence being replayed (1 fps replay = 1.0; live loop ~0.7)"); ap.add_argument("--erode", type=int, default=4, help="DEFAULT 4 since 2026-10-28 16:10: erode each island mask by this radius (px, ellipse kernel) BEFORE the counter sees it (the pool heads were trained on exact visible unions; a loose mask reads high). Re-scored end to end: gate 10-24 0.84 -> 0.67, 10-27 0.65 -> 0.54, bundled Round 6 1.48 -> 1.37; readout 1.07 -> 0.91 / 0.75 -> 0.61. Never removed an island on 454. 0 = the pre-16:10 validated rows"); ap.add_argument("--no-profile", action="store_true", help="legacy alias for --gate off")
    ap.add_argument("--profile-mask", choices=("original", "eroded", "restored"), default="original", help="2026-10-29 H47: which island mask the SENSING side (profile / tensor / state features / kept_islands join) sees when --erode > 0. original = the un-eroded SAM 3 island (current behaviour, the counter alone gets the eroded mask); eroded = the same eroded mask the counter gets; restored = the eroded mask dilated back with a 9x9 box (the H46 worker's mask). The counter input is never changed by this flag")
    ap.add_argument("--check-flag", action="store_true", help="orientation gate only: add the optional CHECK reason (n_enclosed >= 3 or ori_spread >= 20 deg & coherence < 0.75) to orient_flag — text only, never changes the count")
    ap.add_argument("--landmarks", default="", help="2026-10-29 H37: csv with frame,refit,med (lm_v4c re-fit chain + feature median per frame, chain_refit_lm_v4c_2026-10-28/e2e_*.csv). Adds the same-direction CHECK flag to orient_flag when chain AND median differ from the gate by >1 on the same side (10-27: 19 %% flagged, gate MAE 1.27 flagged / 0.37 unflagged; 10-24: 9 %%). Text only, never changes the count")
    ap.add_argument("--pair-dir", default="", help="2026-10-29 H38: out dir of the OTHER camera's live_loop run on the same trays; frames pair by stem with _camNNN removed. The two finals fuse BEFORE the hold rule: gate scenes take the MAX (Round 6, 105 pairs: 0.93 vs 1.22 best single), bundled scenes take the MIN of the pool (1.10 vs 1.19). Missing partner frame = this camera alone")
    ap.add_argument("--pair-rule", default="", choices=("", "max", "min", "mean"), help="override the scene default for --pair-dir (bench/gate = max, bundled = min)")
    ap.add_argument("--lm-weights", default="", help="2026-10-29 H35: landmark detector weights (results/lm_v4c/best.pt) — runs the landmark FEATURE MEDIAN per kept island (landmark_median.py) and logs it as lm_median; nothing else changes unless --blend is set. CPU is fine (~1 s/island)")
    ap.add_argument("--lm-device", default="cpu", help="device for --lm-weights (cpu default: the GPU is usually held by SAM 3 / the counter)")
    ap.add_argument("--ring-source", default="yolo", choices=("yolo", "colsr"), help="ring source of the landmark median: yolo = lm_v4c rings; colsr = the counter's frozen CoLSR ring boxes replace ring_metal, ring_hole dropped (measured 2026-10-29: tray total 0.78 / 0.81 vs 1.35 / 1.98 on 10-24 / 10-27)")
    ap.add_argument("--blend", default="", choices=("", "gate-median", "median3"), help="2026-10-29 H35: gate-median = keep the per-frame final unless the landmark median differs from it by > 1, then round(mean(final, median)). Needs --lm-weights. Fitted on 10-24 (0.67 -> 0.54, Δ -0.13 [-0.24, -0.04]) and 10-27 (0.54 -> 0.47, Δ -0.07 [-0.25, +0.07]) with --ring-source colsr; applied BEFORE the pair fusion and the hold rule")
    ap.add_argument("--hinge-weights", default="", help="2026-10-29 H45: CoLSR single-class HINGE delta (results/h45_colsr_single_2026-10-29/deltas/hinge_delta_e11.pth). Runs the hinge head on each kept island's canonical crop (same crop as --lm-weights) through a persistent subprocess under the app's python (hinge_server.py); logs hinge_n per island + hinge_total per frame. One box per tool on live islands; 2.5-3.5 s per crop on CPU. Nothing else changes unless --blend median3 / --hinge-flag")
    ap.add_argument("--overlap", action="store_true", help="0.5.1: same steps and inputs, run side by side - the landmark detector (CPU) works island k+1 while the namer (in-process GPU) and the hinge server (GPU process) work island k. Needs --hinge-tips-down + --namer-npz; outputs identical by construction (checked 11-07 on saved frames)")
    ap.add_argument("--territory", type=int, default=0, help="H226 TEST option (Sean 11-07, not in the app): the crops the landmark detector / namer / hinge head see are cut from each island's territory (within N px of its SAM 3 mask and closer to it than to any other island) instead of the mask + 25 px. Rotation + ring end stay mask-driven. 0 = today")
    ap.add_argument("--log-near", action="store_true", help="0.5.1: log near-miss boxes for the check-island inspector: landmarks scored 0.10-0.25 and hinge boxes 0.23-0.40 (lm_islands[].near, hinge_islands[].near). Counts unchanged. Must be set before landmark_median is imported (done at startup)")
    ap.add_argument("--partial", action="store_true", help="0.5.1: after each island's hinge read, write <out>/<stem>.partial (JSON) with the islands finished so far, so the app can show each island's final as soon as it lands")
    ap.add_argument("--hinge-tips-down", action="store_true", help="H162: head trained tips-down (h152a): rotate each island 180 when its landmark tips sit in the top half, as app/tips.py. Runs the landmark step first.")
    ap.add_argument("--hinge-thr", type=float, default=0.40, help="hinge head score threshold (0.40 = in-sample live pick: hinge alone 0.55 / 0.56 per island; 0.23 = CoLSR box_threshold)")
    ap.add_argument("--hinge-device", default="cpu")
    ap.add_argument("--hinge-thr-bundled", type=float, default=0.23, help="2026-10-30: hinge head threshold used when --scene bundled (0.23 = CoLSR box_threshold; H39 'Hinge on bundles': hinge23 1.68 vs hinge40 2.05 on the 268). The server runs at min(--hinge-thr, this) and each scene counts at its own threshold")
    ap.add_argument("--hinge-flag", action="store_true", help="text CHECK in orient_flag when |hinge_total - final| > 1 (offline: 10-24 flags 19 %%, catches 6/8 gate misses; 10-27 12 %%, 1/5). Never changes the count")
    ap.add_argument("--blend-fanned-bundled", action="store_true", help="2026-10-29 H39: bundled scene only — on islands the gate reads as FANNED, blend the pool with the lm_v4c RE-FIT chain, t=2 (pool unless |chain - pool| > 2, then round(mean)); every other island stays pool. Needs --lm-weights. Fixed rule, measured on Round 6: 268 frames 1.30 -> 1.24, the 25 FANNED islands 2.28 -> 1.56 (results/h39_combiner_2026-10-29/by_state.md)")
    ap.add_argument("--tray-polygon", default="off", help="2026-10-30 H49: drop islands whose centroid is outside the tray (drape) polygon BEFORE counting, before every source and blend; logged as off_tray. off = previous behaviour (frozen configs reproduce); auto = derive from the first --tray-frames frames of this run (static camera; heads/tray_polygon.py, drape hue majority) and save tray_polygon_auto.json beside the outputs; PATH = a saved polygon JSON (normalised x,y). Recommended on the demo path: auto")
    ap.add_argument("--tray-frames", type=int, default=5, help="frames used by --tray-polygon auto (majority vote; hands / tools vote out)")
    ap.add_argument("--cascade", default=None, choices=["zero-hinge", "h74", "none"], help="2026-10-30 count cascade (Sean): per kept island CLASSIFY forceps stack vs other instrument with this classifier (zero-hinge = H54: no hinge found -> other, shown but not counted), then NORMALISE tips-down (canonical rule, landmark detector checks the tips are in the lower half, else 180 deg flip and re-run), then landmarks + hinge on the normalised crop. Needs --gate orientation, --lm-weights and --hinge-weights. Every decision is logged in lm_islands. Default off: unchanged")
    ap.add_argument("--normalise", default="off", choices=["off", "detected"], help="with --cascade: tips-down step. off (default, H70: the detected flip cost a tool on a 9-stack live) = canonical rule only; detected = flip 180 deg when the detected tips sit in the upper half")
    ap.add_argument("--h74-check", action="store_true", help="2026-10-30: run the H74 forceps-or-other probe on every kept island and log P(forceps) as h74_islands (doubt only, never changes the count). Default off")
    ap.add_argument("--watch", action="store_true", help="2026-10-30 live app (_eval/app): keep running and process each NEW frame that appears in --frames (name order), until <frames>/STOP exists; models stay loaded between frames. Needs --tray-polygon off or PATH (the app derives the polygon itself). Default off: the frames folder is read once, as before")
    ap.add_argument("--save-crops", default="", help="2026-10-31 H155 live app: keep each island's canonical crop (the hinge head's) as <dir>/<stem>_i<k>.png for the app's tip head. Default off. Not on the --cascade path")
    ap.add_argument("--counter-server", action="store_true", help="2026-10-30 live app: run the delivered counter as ONE persistent process (heads/counter_server.py under its own python; parity with qq.py image checked to the digit) instead of starting qq.py per frame. Default off = run_qq per frame, as before")
    ap.add_argument("--counter-device", default="metal", help="device for --counter-server (metal = the delivered default; cpu)")
    ap.add_argument("--count-source", default="gate", choices=["gate", "hinge"], help="0.5.0 (H218, 2026-11-06): gate = as before (delivered counter + orientation gate + hinge + landmark median, blends). hinge = hinge-led: the delivered counter and the gate are NOT run; each kept island's count = its hinge-head boxes >= --hinge-thr (offline H218: NoScale alone at every size 80.9 %% / MAE 0.29 vs the 0.4.3 rule 78.9 %% / 0.33 on rig_cam102, never worse); landmarks still run (tips-down flip). Needs --hinge-weights")
    ap.add_argument("--namer-npz", default="", help="0.5.0: run the H215 island namer IN-PROCESS before the hinge head (app/namer_core.py; 'default' = app/namer_model_h215.npz or NAMER_NPZ): an island called non-forceps counts 1 and skips the hinge head (Sean: a non-forceps island counts 1). Output namer_islands per kept island. Off = ''")
    ap.add_argument("--namer-device", default="auto", help="device for --namer-npz (auto = cuda > mps > cpu)")
    ap.add_argument("--namer-guard", action="store_true", help="with --namer-npz: still run the hinge head on non-forceps islands (the app's 0.4.3 guard, counter read >= 5 keeps the count + CHECK). Default off = skip the hinge entirely")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    if a.log_near: os.environ["TV_LM_NEAR"] = "0.10"
    if a.count_source == "hinge":
        if not a.hinge_weights: raise SystemExit("--count-source hinge needs --hinge-weights")
        if a.cascade: raise SystemExit("--count-source hinge is not the --cascade path")
        a.blend = ""; a.hinge_flag = False; a.counter_server = False; a.h74_check = False   # nothing to blend against: the hinge IS the count
        print("H218 hinge-led count: delivered counter, orientation gate, blends, h74 and hinge flag OFF; count = hinge boxes per island", flush=True)
    if a.cascade and not (a.gate == "orientation" and a.lm_weights and a.hinge_weights): raise SystemExit("--cascade needs --gate orientation, --lm-weights and --hinge-weights")
    LM = {}
    if a.landmarks:
        for r in csv.DictReader(open(a.landmarks)):
            try: LM[r["frame"]] = (float(r["refit"]), float(r["med"]))
            except (KeyError, ValueError): pass
        print(f"H37 landmarks loaded for {len(LM)} frames", flush=True)
    PAIR = {}
    if a.pair_dir:
        from display_pass import pair_key
        for pj in glob.glob(os.path.join(a.pair_dir, "*.json")):
            try: d = json.load(open(pj)); PAIR.setdefault(pair_key(d["frame"]), {})[d["frame"]] = int(round(d["final"]))   # per camera stem, so a frame never reads its own camera
            except Exception: pass
        print(f"H38 pair frames loaded: {len(PAIR)} from {a.pair_dir}", flush=True)
    if a.no_profile: a.gate = "off"
    LMM = None
    if a.lm_weights:
        from landmark_median import load_model
        LMM = load_model(a.lm_weights); print(f"H35 landmark median: {a.lm_weights} on {a.lm_device}, ring source {a.ring_source}, blend {a.blend or 'off'}", flush=True)
    elif a.blend or a.blend_fanned_bundled: raise SystemExit("--blend / --blend-fanned-bundled need --lm-weights")
    HINGE = None
    if a.hinge_weights:
        from landmark_median import HingeHead
        HINGE = HingeHead(a.hinge_weights, min(a.hinge_thr, a.hinge_thr_bundled), a.hinge_device); print(f"H45 hinge head: {HINGE.info} (bench thr {a.hinge_thr}, bundled thr {a.hinge_thr_bundled})", flush=True)
    elif a.blend == "median3" or a.hinge_flag: raise SystemExit("--blend median3 / --hinge-flag need --hinge-weights")
    NAMER = None
    if a.namer_npz:
        sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "app")))
        from namer_core import Namer
        NAMER = Namer(npz=(None if a.namer_npz == "default" else a.namer_npz), device=a.namer_device); print(f"H215 namer in-process: {NAMER.info}", flush=True)
    if a.blend == "median3" and LMM is None: raise SystemExit("--blend median3 needs --lm-weights (bench: the CoLSR-ring median, so --ring-source colsr; bundled: the re-fit chain)")
    if a.blend == "median3" and a.scene == "bench" and a.ring_source != "colsr": raise SystemExit("--blend median3 on the bench scene needs --ring-source colsr (the CoLSR-ring median)")
    HTHR = a.hinge_thr_bundled if a.scene in ("bundled", "draped") else a.hinge_thr   # 2026-10-30: scene-aware hinge threshold
    model = None
    if a.sam3:
        from ultralytics.models.sam.predict import SAM3SemanticPredictor
        model = SAM3SemanticPredictor(overrides=dict(model=a.sam3, conf=min(a.conf, SAM_FLOOR), imgsz=1008, device=a.device, task="segment", mode="predict", retina_masks=True, verbose=False, half=(os.environ.get("TV_SAM3_HALF") == "1"),
                                                     **(dict(save=False) if a.watch else {})))   # live app: no annotated copies in heads/runs/segment (Sean 2026-10-30: everything stays under _eval/app/runs)
        model.set_prompts({"text": ["metal surgical instrument", "metal"]}) if hasattr(model, "set_prompts") else None
    truth = {r["snapshot"]: float(r["truth_total"]) for r in csv.DictReader(open(a.truth))} if a.truth else {}
    # truth corrections (2026-10-28): a graded file is never edited; a sibling truth_corrections_*.csv (snapshot, truth_total, was, ...) overrides it.
    for cp in (sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(a.truth)), "truth_corrections_*.csv"))) if a.truth else []):
        for r in csv.DictReader(open(cp)):
            if r["snapshot"] in truth: truth[r["snapshot"]] = float(r["truth_total"]); print(f"truth correction {r['snapshot']}: {r.get('was')} -> {r['truth_total']} ({os.path.basename(cp)})", flush=True)
    shown = None; pending = None; prev_area = None; rows = []
    FRAMES = sorted(glob.glob(os.path.join(a.frames, "*.png")) + glob.glob(os.path.join(a.frames, "*.jpg")))
    if a.watch:   # live app: frames arrive while we run; yield each new one once, stop on <frames>/STOP
        if a.tray_polygon == "auto": raise SystemExit("--watch needs --tray-polygon off or PATH (derive it before starting)")
        def _watch(d):
            import time as _t
            done = set()
            while True:
                new = sorted(x for x in glob.glob(os.path.join(d, "*.png")) + glob.glob(os.path.join(d, "*.jpg")) if x not in done)
                for x in new:
                    done.add(x); yield x
                if not new:
                    if os.path.exists(os.path.join(d, "STOP")): return
                    _t.sleep(0.05)
        FRAMES = _watch(a.frames)
    _CS = None
    if a.counter_server:   # one persistent delivered-counter process (heads/counter_server.py)
        _CS = subprocess.Popen([QQ_PY, os.path.join(os.path.dirname(os.path.abspath(__file__)), "counter_server.py"), "--device", a.counter_device],
                               cwd=QQ_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(os.path.join(a.out, "counter_server.log"), "a"), text=True,
                               env=dict(os.environ, PYTHONNOUSERSITE="1"))
        print(f"counter server: {_CS.stdout.readline().strip()}", flush=True)
    def _count(frame_path, masks_list, workdir):
        if _CS is None: return run_qq(frame_path, masks_list, workdir)
        os.makedirs(workdir, exist_ok=True); paths = []
        for k, m in masks_list:
            mp = os.path.abspath(os.path.join(workdir, f"m_{k}.png")); cv2.imwrite(mp, (m * 255).astype(np.uint8)); paths.append(mp)
        _CS.stdin.write(json.dumps({"image": os.path.abspath(frame_path), "masks": paths, "out": os.path.abspath(workdir)}) + "\n"); _CS.stdin.flush()
        rep = json.loads(_CS.stdout.readline())
        if not rep.get("ok"): print(f"counter server error: {rep.get('error')}", flush=True); return []
        return json.load(open(rep["json"]))["stacks"]
    TRAY = None
    if a.tray_polygon != "off":
        import tray_polygon as _TP
        if a.tray_polygon == "auto":
            _d = _TP.derive(FRAMES[:max(1, a.tray_frames)]); TRAY = _d["polygon"]
            json.dump(_d, open(os.path.join(a.out, "tray_polygon_auto.json"), "w"), indent=1)
            print(f"H49 tray polygon (auto, {_d['n_frames']} frames): {len(TRAY)} pts, {_d['area_frac'] * 100:.0f} % of frame", flush=True)
        else:
            TRAY = _TP.load(a.tray_polygon); print(f"H49 tray polygon loaded: {a.tray_polygon} ({len(TRAY)} pts)", flush=True)
    _TRAY_MT = os.path.getmtime(a.tray_polygon) if a.tray_polygon not in ("off", "auto") and os.path.exists(a.tray_polygon) else None
    for f in FRAMES:
        if _TRAY_MT is not None:   # 0.5.1 Reset tray (Sean 11-07): the app rewrites the polygon file; pick it up before the next frame, no restart
            try:
                _mt = os.path.getmtime(a.tray_polygon)
                if _mt != _TRAY_MT: TRAY = _TP.load(a.tray_polygon); _TRAY_MT = _mt; print(f"H49 tray polygon RELOADED: {len(TRAY)} pts", flush=True)
            except Exception as _e: print(f"tray polygon reload failed, keeping the old one: {_e}", flush=True)
        stem = os.path.splitext(os.path.basename(f))[0]; _T = [('start', time.time())]; img = cv2.imread(f); H, W = img.shape[:2]   # _T: per-stage timing, measurement only (11-03)
        # Phase 1
        if a.labelmaps and os.path.exists(os.path.join(a.labelmaps, stem + ".png")):
            lab = cv2.imread(os.path.join(a.labelmaps, stem + ".png"), cv2.IMREAD_UNCHANGED)
        elif model is not None:
            lab = phase1_sam3(model, img, a.conf)
        else:
            raise SystemExit("need --labelmaps or --sam3")
        if a.work_width and W > a.work_width:   # bring frame + label map to the counter's frame (see --work-width)
            sc = a.work_width / W; img = cv2.resize(img, (a.work_width, int(round(H * sc))), interpolation=cv2.INTER_AREA)
            lab = cv2.resize(lab, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST); H, W = img.shape[:2]
            fw = os.path.join(a.out, "work_frames", stem + ".png"); os.makedirs(os.path.dirname(fw), exist_ok=True)
            if not os.path.exists(fw): cv2.imwrite(fw, img)
            f = fw   # run_qq (if no --qq-json) must see the same frame the masks were cut on
        _T.append(('sam3', time.time())); masks = islands_from_map(lab)
        if a.erode > 0:   # see --erode; keep-rule unaffected (checked on 454 islands); applied to the mask the counter gets, not to the sensing masks
            K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * a.erode + 1, 2 * a.erode + 1)); masks_qq = [(k, cv2.erode(m.astype(np.uint8), K).astype(bool)) for k, m in masks]
        else: masks_qq = masks
        # H47 (2026-10-29): sensing masks — see --profile-mask; default keeps the validated behaviour (un-eroded)
        if a.erode > 0 and a.profile_mask == "eroded": masks_sense = masks_qq
        elif a.erode > 0 and a.profile_mask == "restored": masks_sense = [(k, cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)) for k, m in masks_qq]
        else: masks_sense = masks
        off_tray = []
        if TRAY is not None:   # H49: islands outside the tray polygon never reach the counter or any source
            from tray_polygon import inside as _in_tray
            def _keep(m):
                ys_, xs_ = np.nonzero(m)
                return True if len(xs_) == 0 else _in_tray(xs_.mean() / W, ys_.mean() / H, TRAY)
            drop = {k for k, m in masks if not _keep(m)}
            for k, m in masks:
                if k in drop: ys_, xs_ = np.nonzero(m); off_tray.append(dict(island=int(k), cx=round(float(xs_.mean() / W), 4), cy=round(float(ys_.mean() / H), 4), area=int(m.sum()), reason="off_tray"))
            masks = [(k, m) for k, m in masks if k not in drop]; masks_qq = [(k, m) for k, m in masks_qq if k not in drop]; masks_sense = [(k, m) for k, m in masks_sense if k not in drop]
        # Counter
        if a.qq_json and os.path.exists(os.path.join(a.qq_json, stem + "_count.json")):
            stacks = json.load(open(os.path.join(a.qq_json, stem + "_count.json")))["stacks"]
        elif a.count_source == "hinge":   # 0.5.0 hinge-led: no delivered counter; one pseudo stack per eroded island (roi = bbox, area = px) so the keep rule (area + ROI centre) and the island order are unchanged; the masks are still written for the app's outlines
            stacks = []; qd = os.path.join(a.out, "qq", stem); os.makedirs(qd, exist_ok=True)
            for k, m in masks:   # 0.5.1 (Sean 11-07): the FULL SAM 3 island mask too (f_*), so the page outline shows what SAM 3 found - the 4 px eroded m_* hid thin tips at 52 in
                if m.any(): cv2.imwrite(os.path.join(qd, f"f_{k}.png"), (m.astype(np.uint8) * 255))
            for k, m in masks_qq:
                ys_, xs_ = np.nonzero(m)
                if len(xs_) == 0: continue
                cv2.imwrite(os.path.join(qd, f"m_{k}.png"), (m * 255).astype(np.uint8))
                stacks.append(dict(roi=[int(xs_.min()), int(ys_.min()), int(xs_.max()) + 1, int(ys_.max()) + 1], area=int(len(xs_)), rings=0, count=None, viz={}, island=int(k)))
        else:
            stacks = [] if ((TRAY is not None or a.watch) and not masks_qq) else _count(f, masks_qq, os.path.join(a.out, "qq", stem))
        _T.append(('counter', time.time()))
        if TRAY is not None:   # replays (--qq-json) carry stacks for dropped islands: drop by ROI centre with the same rule
            _n0 = len(stacks); stacks = [x for x in stacks if _in_tray((x["roi"][0] + x["roi"][2]) / 2 / W, (x["roi"][1] + x["roi"][3]) / 2 / H, TRAY)]
            if len(stacks) < _n0 and not off_tray: off_tray.append(dict(stacks_dropped=_n0 - len(stacks), reason="off_tray"))
        # Gate + readout + flags, per island
        total, kept = frame_total(stacks, a.min_area, a.edge, W, H)
        per_island = []
        for x in stacks:
            x0, y0, x1, y1 = x["roi"]; cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            gated = x.get("area", 0) < a.min_area or cx < a.edge * W or cx > (1 - a.edge) * W or cy < a.edge * H or cy > (1 - a.edge) * H
            r = int(x.get("rings") or 0); c = x.get("count")
            read = (c if (c is not None and r <= 3) else (r if r > 0 else 1)) if not gated else 0
            flag = "GATED" if gated else ("NO_RINGS" if r == 0 else ("NOT_A_ROW" if NOT_A_ROW(r, c) else "ok"))
            per_island.append(dict(roi=[round(v) for v in x["roi"]], area=x.get("area"), rings=r, count=c, read=read, flag=flag))
        # Orientation sense (Sean 2026-10-27): grey profile across each kept island (mask-centre gate). `profile`/`strength` = frame sum / max
        # (logged for every gate); `orientation` senses + counts PER ISLAND and sums — one periodic island no longer switches the whole frame.
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY); prof_peaks = 0; strength = 0.0; orient = []
        if a.gate != "off" and a.count_source != "hinge":
            # 2026-10-27 evening fix (equation chat): one island per READOUT-KEPT stack, joined exactly (qq area == mask px), gated on the ROI
            # centre like frame_total. The old mask-centroid gate + nearest-ROI match let a gated-out island borrow a neighbour's stack (+3 on 4 states).
            for k, (x, mk) in enumerate(kept_islands([m for _, m in masks_sense], stacks, W, H, a.min_area, a.edge), 1):
                mk = mk.astype(np.uint8); f = island_feats(gray, mk, [x], a.peaks)
                if f is None: continue
                prof_peaks += f["peaks_p"]; strength = max(strength, f["strength"])
                if a.gate == "orientation":
                    ys, xs = np.where(mk); o = orient_island(f); o["label"] = int(k); o["centre"] = [round(float(xs.mean())), round(float(ys.mean()))]
                    if a.check_flag or a.draped: o.update(check_feats(gray, mk))
                    if a.dense_cap and o["state"] == "DENSE" and o["heads"] is not None and o["count"] > a.dense_cap * o["heads"]:
                        o["reason"] = f"DENSE cap: {o['count']} -> {int(round(a.dense_cap * o['heads']))} (heads {o['heads']})"; o["count"] = int(round(a.dense_cap * o["heads"]))
                    if a.scene in ("bundled", "draped") and o["state"] != "COMPACT":
                        tp = f["peaks_p"] if a.peaks == "tensor" else None
                        if tp is None:
                            from tensor_chain_count import tensor_count
                            tc = tensor_count(gray, mk); tp = tc["peaks_top3"] if tc else f["peaks_p"]
                        pp = f["peaks_p"] if a.peaks != "tensor" else None
                        if pp is None:
                            from stack_profile_count import profile_count
                            pr_ = profile_count(gray, mk); pp = pr_["peaks_p"] if pr_ else tp
                        hd = o["heads"]
                        if hd is None: hd = o["rings"] if o["rings"] > 0 else pp
                        if a.bundled_weights:   # the fitted table (Round 6 graded, take held out: 38/68/78/1.40) — ties the pool; kept as an option
                            Wt = DRAPED_W[o["state"]]; o["count_f"] = Wt[0] * o["rings"] + Wt[1] * hd + Wt[2] * pp + Wt[3] * tp
                            o["reason"] = f"bundled {o['state']}: {Wt[0]:.2f}*{o['rings']} + {Wt[1]:.2f}*{hd} + {Wt[2]:.2f}*{pp} + {Wt[3]:.2f}*{tp} = {o['count_f']:.1f}"
                        else:                   # Round 6 graded (268 clean frames): pool alone 33/68/80/1.41 vs gate 2.35 — on a bundle, read the pool
                            o["count_f"] = float(hd); o["reason"] = f"bundled {o['state']}: pool {hd} (rings {o['rings']}, tensor {tp})"
                        o["flag"] = False
                    if a.draped and o["state"] != "SMALL" and o["coherence"] < 0.5:
                        tp = f["peaks_p"] if a.peaks == "tensor" else None
                        if tp is None:
                            from tensor_chain_count import tensor_count
                            tc = tensor_count(gray, mk); tp = tc["peaks_top3"] if tc else f["peaks_p"]
                        if o["heads"] is not None:
                            o["count_f"] = 0.24 * o["rings"] + 0.73 * o["heads"] + 0.03 * tp
                            o["reason"] = f"DRAPED: coh {o['coherence']:.2f} rings {o['rings']} heads {o['heads']} tensor {tp} -> {o['count_f']:.1f}"; o["state"] = "DRAPED"; o["flag"] = False
                    if _SIZE is not None:   # component 7: island-size regressor, logged per island, NEVER added to the count (Sean 2026-10-27)
                        try: o["size_reg"] = round(float(_SIZE["model"].predict([[f.get("area", int(mk.sum())), f["aspect"], f["solidity"], f["strength"], f["peaks_p"], f["rings"], (f["heads"] or 0)]])[0]), 2)
                        except Exception: o["size_reg"] = None
                    orient.append(o)
        # H12 (2026-10-28, equation chat): islands dropped by the keep rule are spares on the carpet beyond the drape; counting them hurts on both
        # bench sets (10-24 0.86 -> 1.61, 10-27 0.65 -> 1.12). Keep the drop; show a TEXT flag when a dropped island's mask touches the frame border,
        # because in real use that could be a tray tool cut off. Never changes the count.
        _T.append(('gate', time.time())); edge_note = ""
        if masks:
            for k, m in masks:
                if int(m.sum()) < a.min_area: continue
                ys_, xs_ = np.where(m); cx_, cy_ = xs_.mean(), ys_.mean()
                inside = a.edge * W < cx_ < (1 - a.edge) * W and a.edge * H < cy_ < (1 - a.edge) * H
                touches = xs_.min() == 0 or ys_.min() == 0 or xs_.max() >= W - 1 or ys_.max() >= H - 1
                if not inside and touches: edge_note = "EDGE: tools at frame edge not counted"; break
        if a.count_source == "hinge": final, state = 0, "hinge"   # filled after the hinge block
        elif a.gate == "orientation":
            final = int(round(sum(o.get("count_f", o["count"]) for o in orient))); state = "+".join(sorted({o["state"] for o in orient})) or "none"
            if final == 0 and total > 0: final = total; state += "+ro0"   # 10-27 replay S26: FANNED with 0 rings returned 0 → never show 0 for a non-empty tray
        elif a.gate == "profile": final, state = profile_gate(total, prof_peaks, strength)
        else: final, state = total, "off"
        # H35 (2026-10-29): landmark feature median per kept island (uneroded sensing masks, the counter's stacks) → second count; optional blend
        lm_med = None; lm_per = []; hinge_total = None; hinge_per = []
        if a.cascade:   # 2026-10-30 cascade: classify -> normalise tips-down -> features, per kept island (same list the gate labels index)
            from landmark_median import island_cascade
            casc = []
            for x, mk in kept_islands([m for _, m in masks], stacks, W, H, a.min_area, a.edge):
                c = island_cascade(img, mk, x, LMM, HINGE, a.ring_source, a.lm_device, HTHR, a.cascade, normalise=a.normalise)
                casc.append(c or dict(cls="forceps", decision=dict(classifier=a.cascade, result="empty crop"), orient=None, med=0.0, rings=0, colsr_raw=0, refit=0, n_lm=0, boxes=[], hinge_n=0, hinge_boxes=[], hinge_secs=0.0))
            n_other = 0
            for o in orient:
                if 1 <= o["label"] <= len(casc) and casc[o["label"] - 1]["cls"] != "forceps":
                    n_other += 1; o["count_f"] = 0.0; o["state"] = "OTHER"; o["flag"] = False
                    o["reason"] = f"OTHER instrument ({casc[o['label'] - 1]['decision']['classifier']}: {casc[o['label'] - 1]['decision'].get('hinges_on_rule_crop')} hinges) - shown, not counted"
            if n_other:   # recompute without the other instruments; no ro0 fallback, because a 0 here can be a tray of non-forceps tools
                final = int(round(sum(o.get("count_f", o["count"]) for o in orient))); state = "+".join(sorted({o["state"] for o in orient})) or "none"
            fc = [c for c in casc if c["cls"] == "forceps"]
            hinge_per = [dict(n=c["hinge_n"], secs=c["hinge_secs"], boxes=c["hinge_boxes"], cls=c["cls"]) for c in casc]; hinge_total = sum(c["hinge_n"] for c in fc)
            lm_per = [dict(med=c["med"], rings=c["rings"], colsr_raw=c["colsr_raw"], n_lm=c["n_lm"], refit=c["refit"], boxes=c["boxes"], cls=c["cls"], classify=c["decision"], orient=c["orient"]) for c in casc]
            lm_med = int(round(sum(c["med"] for c in fc)))
        lm_done = False
        if HINGE is not None and not a.cascade:   # H45 hinge head per kept island (same canonical crop as the landmark median)
            from landmark_median import frame_hinges
            kept_h = kept_islands([m for _, m in masks], stacks, W, H, a.min_area, a.edge); flips = None
            if a.territory > 0:   # H226 test: territory crops for this frame's kept islands (keyed by the mask objects every crop call receives)
                import landmark_median as _LM
                _LM.TERR.clear()
                if kept_h: _LM.TERR.update({id(mk_): t_ for (_, mk_), t_ in zip(kept_h, _LM.territories([mk_ for _, mk_ in kept_h], a.territory))})
            if a.overlap and a.hinge_tips_down and LMM is not None and NAMER is not None:   # 0.5.1 overlap: identical steps, CPU landmarks beside the GPU namer/hinge
                hinge_total, hinge_per, lm_med, lm_per, flips, namer_per = overlap_islands(img, kept_h, a, LMM, NAMER, HINGE, HTHR, stem, _T); lm_done = True
            else:
                if a.hinge_tips_down and LMM is not None:   # H162: landmarks first, their tips set the rotation; the landmark block below reuses this result
                    from landmark_median import frame_median, canonical_crop
                    lm_med, lm_per = frame_median(img, kept_h, LMM, a.ring_source, a.lm_device); lm_done = True; flips = []
                    for (x_, mk_), p_ in zip(kept_h, lm_per):
                        cc_ = canonical_crop(img, mk_); ys_ = [(b_[1][1] + b_[1][3]) / 2 for b_ in (p_.get("boxes") or []) if int(b_[0]) == 5 and b_[2] >= 0.25]
                        flips.append(cc_ is not None and bool(ys_) and float(np.mean(ys_)) < 0.5 * cc_.shape[0])
                namer_per = None
                if NAMER is not None:   # 0.5.0 namer FIRST (Sean): one batched DINOv3 forward over the islands' canonical crops; non-forceps -> count 1, hinge skipped
                    from landmark_median import canonical_crop
                    ccs = [canonical_crop(img, mk_) for _, mk_ in kept_h]; idx = [i for i, c in enumerate(ccs) if c is not None]
                    try: res_ = NAMER.classify([ccs[i] for i in idx])
                    except Exception as e_: res_ = [dict(error=str(e_)[:120]) for _ in idx]; print(f"namer error: {e_}", flush=True)
                    namer_per = [dict(cls=None, error="empty crop") for _ in kept_h]
                    for i, r_ in zip(idx, res_): namer_per[i] = r_
                    _T.append(('namer', time.time()))
                skip = [bool(namer_per and namer_per[k].get("cls") not in (None, "forceps")) for k in range(len(kept_h))] if (namer_per and not a.namer_guard) else None
                hinge_total, hinge_per = frame_hinges(img, kept_h, HINGE, HTHR, os.path.join(a.save_crops, stem) if a.save_crops else None, flips, skip=skip)
            if a.count_source == "hinge":   # hinge-led: the per-island count is the hinge read (non-forceps island = 1); the output keeps the orientation[] shape the app reads
                orient = []
                for k, ((x_, mk_), hp) in enumerate(zip(kept_h, hinge_per), 1):
                    ys_, xs_ = np.where(mk_); other_ = bool(namer_per and namer_per[k - 1].get("cls") not in (None, "forceps"))
                    c_ = 1 if (other_ and hp.get("n") is None) else int(hp.get("n") or 0)
                    orient.append(dict(state="OTHER" if other_ else "HINGE", count=c_, count_f=float(c_), flag=False, reason=("non-forceps: counts 1" if other_ else ""), rings=0, heads=None, peaks=None, label=int(k), centre=[round(float(xs_.mean())), round(float(ys_.mean()))], hinge_skipped=hp.get("n") is None))
                final = int(sum(o["count"] for o in orient)); state = "hinge" + ("+other" if any(o["state"] == "OTHER" for o in orient) else ""); hinge_total = sum(int(hp.get("n") or 0) for hp in hinge_per)
        _T.append(('landmarks+old_hinge+crops', time.time())); gate_pre_blend = final   # H45 flag compares the hinge count with the GATE, not the blended final
        if LMM is not None:
            from landmark_median import frame_median, blend_gate_median
            if not a.cascade and not lm_done: lm_med, lm_per = frame_median(img, kept_islands([m for _, m in masks], stacks, W, H, a.min_area, a.edge), LMM, a.ring_source, a.lm_device)
            if a.blend_fanned_bundled and a.scene in ("bundled", "draped") and a.gate == "orientation":
                from landmark_median import blend_fanned
                changed = []
                for o in orient:   # o["label"] = 1-based index into kept_islands, the same list lm_per was built from
                    if o["state"] != "FANNED" or "count_f" not in o or not (1 <= o["label"] <= len(lm_per)): continue
                    pool_c = int(round(o["count_f"])); r = lm_per[o["label"] - 1]["refit"]; b = blend_fanned(pool_c, r, 2)
                    if b != pool_c: o["reason"] += f" | FANNED blend with re-fit chain {r} -> {b}"; o["count_f"] = float(b); changed.append(f"{pool_c}|{r}")
                if changed:
                    final = int(round(sum(o.get("count_f", o["count"]) for o in orient))); state += "+fanned(" + ",".join(changed) + ")"
            if a.blend == "gate-median":
                b = blend_gate_median(final, lm_med)
                if b != final: state += f"+blend({final}|{lm_med})"; final = b
            elif a.blend == "median3" and a.scene == "bench" and hinge_total is not None:   # H39 hinge term: median(gate, hinge, CoLSR-ring median)
                from landmark_median import blend_median3
                b = blend_median3(final, hinge_total, lm_med)
                if b != final: state += f"+med3({final}|{hinge_total}|{lm_med})"; final = b
            elif a.blend == "median3" and a.scene in ("bundled", "draped") and hinge_total is not None:   # 2026-10-30 H39 hinge on bundles: median(pool, re-fit chain, hinge@0.23)
                from landmark_median import blend_median3_bundled
                refit_total = int(sum(p.get("refit", 0) for p in lm_per if p.get("cls", "forceps") == "forceps"))
                b = blend_median3_bundled(final, refit_total, hinge_total)
                if b != final: state += f"+med3b({final}|{refit_total}|{hinge_total})"; final = b
        # H38 (2026-10-29): fuse with the other camera's final for the same tray frame, before the hold rule
        if PAIR:
            from display_pass import pair_key, fuse_pair
            cands = {k: v for k, v in PAIR.get(pair_key(stem), {}).items() if k != stem}
            if not cands:   # live use: the partner camera's loop writes its JSON while this one runs — look again for this frame only
                for pj in glob.glob(os.path.join(a.pair_dir, re.sub(r"_cam\d+", "_cam*", stem) + ".json")):
                    if os.path.basename(pj) == stem + ".json": continue   # never pair a frame with itself
                    try: v = int(round(json.load(open(pj))["final"])); cands[os.path.basename(pj)[:-5]] = v; PAIR.setdefault(pair_key(stem), {})[os.path.basename(pj)[:-5]] = v
                    except Exception: pass
            other = next(iter(cands.values())) if cands else None
            if other is not None:
                rule = a.pair_rule or ("min" if a.scene in ("bundled", "draped") else "max")
                fused = fuse_pair(final, other, rule)
                if fused != final: state += f"+pair{rule}({final}|{other})"
                final = fused
        h74_per = []
        if a.h74_check:   # 2026-10-30: H74 probe per kept island as a DOUBT only ("other tool?" when P(forceps) < 0.15); never changes the count
            from landmark_median import _H74, H74Probe, island_crop
            if a.lm_device not in _H74: _H74[a.lm_device] = H74Probe(a.lm_device)
            for x_, mk_ in kept_islands([m for _, m in masks], stacks, W, H, a.min_area, a.edge):
                c_ = island_crop(img, mk_, 48)
                if c_ is None: h74_per.append(dict(p=None)); continue
                p_, s_ = _H74[a.lm_device].p_forceps(c_[0]); h74_per.append(dict(p=round(p_, 4), secs=round(s_, 3), doubt=p_ < _H74[a.lm_device].thr))
        oflag = "|".join([o["reason"] for o in orient if o["flag"]] + [o["check"] for o in orient if o.get("check")] + ([edge_note] if edge_note else []))
        if a.hinge_flag and hinge_total is not None and abs(hinge_total - gate_pre_blend) > 1:   # H45 doubt flag — text only, vs the pre-blend gate (offline 19 % / 12 %)
            oflag = (oflag + "|" if oflag else "") + f"CHECK: hinges read {'higher' if hinge_total > gate_pre_blend else 'lower'} ({hinge_total} vs gate {gate_pre_blend})"
        # H37 (2026-10-29): landmark disagreement flag — text only
        if LM and stem in LM:
            from display_pass import landmark_flag
            lf = landmark_flag(final, LM[stem][0], LM[stem][1])
            if lf: oflag = (oflag + "|" if oflag else "") + lf
        # Hysteresis on the displayed integer — but reset on a re-stage: total kept-island area jumping > 25 % means the scene changed
        # (Alex's own occlusion gate uses the same 25 % area rule), and smoothing across a state change is exactly the S25-style lag.
        area_now = sum(x.get("area", 0) for x in stacks)
        restaged = prev_area is not None and prev_area > 0 and abs(area_now - prev_area) / prev_area > 0.25
        prev_area = area_now
        if a.hold in ("mode7", "mode7plain"):
            import collections as _c
            if "hold_hist" not in globals(): globals()["hold_hist"] = []; globals()["last_isl"] = None
            transition = a.hold == "mode7" and ((last_isl is not None and kept != last_isl) or ("NO_RINGS" in rows_flags_tmp(per_island) and shown is not None and final > 2 * shown)); globals()["last_isl"] = kept
            if transition: globals()["hold_hist"] = []
            else:
                nv = max(3, int(round(a.hold_window_s * a.fps))) if a.hold_window_s else 7
                hold_hist.append(final); del hold_hist[:-nv]; m, c = _c.Counter(hold_hist).most_common(1)[0]
                if shown is None: shown = m
                elif c >= (nv + 1) // 2 and m != shown and not (abs(m - shown) <= 1 and c < nv): shown = m
            if shown is None: shown = final
        elif shown is None or restaged: shown = final; pending = None
        elif final != shown:
            shown = final if pending == final else shown; pending = final if pending != final else None
        else: pending = None
        snap = re.match(r"(\d+_\d+)", stem); t = truth.get(stem) if stem in truth else (truth.get(snap.group(1)) if snap else None)  # truth keyed by full stem first (fx clips), then by snapshot id
        size_reg_total = round(sum((o.get("size_reg") or 0) for o in orient), 1) if orient else None
        rows.append(dict(frame=stem, reading=total, profile=prof_peaks, strength=round(strength, 3), state=state, final=final, size_reg=size_reg_total, shown=shown, truth=t, islands_kept=kept, flags="|".join(sorted({p["flag"] for p in per_island if p["flag"] not in ("ok", "GATED")})) or "ok", orient_flag=oflag or "ok"))
        rows[-1]["lm_median"] = lm_med; rows[-1]["hinge_total"] = hinge_total; rows[-1]["hinge_secs"] = round(sum(h["secs"] for h in hinge_per), 2) if hinge_per else None
        _T.append(('rest', time.time())); _tm = {n: round(t - _T[i][1], 3) for i, (n, t) in enumerate(_T[1:])}
        json.dump(dict(timing_s=_tm, off_tray=off_tray, frame=stem, reading=total, count_source=a.count_source, namer_islands=(namer_per if (HINGE is not None and not a.cascade) else None), profile=prof_peaks, strength=strength, state=state, final=final, shown=shown, islands=per_island, orientation=orient, orient_flag=oflag, lm_median=lm_med, lm_islands=lm_per, ring_source=(a.ring_source if LMM is not None else None), hinge_total=hinge_total, hinge_islands=hinge_per, hinge_thr=(HTHR if HINGE is not None else None), refit_total=(int(sum(p.get("refit", 0) for p in lm_per)) if lm_per else None),
                       **({"h74_islands": h74_per} if a.h74_check else {}),
                       display=[f"{o['state']} {o['count']} (heads {o['heads']}, peaks {o['peaks']}, rings {o['rings']})" + (" FLAG" if o["flag"] else "") + (" CHECK" if o.get("check") else "") for o in orient]), open(os.path.join(a.out, stem + ".json"), "w"), indent=1)
        print(f"{stem} reading {total} profile {prof_peaks} s {strength:.2f} {state} final {final} shown {shown} truth {t} flags {rows[-1]['flags']} {oflag}" + (f" lm_median {lm_med}" if lm_med is not None else "") + (f" hinge {hinge_total} ({rows[-1]['hinge_secs']} s)" if hinge_total is not None else ""), flush=True)
        if a.partial:   # 0.5.1: the full JSON is out, the partial has done its job
            try: os.remove(os.path.join(a.out, stem + ".partial"))
            except OSError: pass
    if HINGE is not None: HINGE.close()
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    if truth:
        t = np.array([r["truth"] for r in rows if r["truth"] is not None], float)
        for name in ("reading", "final", "shown"):
            e = np.array([r[name] for r in rows if r["truth"] is not None], float); d = np.round(e) - t
            print(f"{name:8s} exact {np.mean(d == 0):.0%}  ±1 {np.mean(np.abs(d) <= 1):.0%}  ±2 {np.mean(np.abs(d) <= 2):.0%}  MAE {np.mean(np.abs(d)):.2f}  bias {np.mean(d):+.2f}")

if __name__ == "__main__":
    main()
