"""Fit the wide->zoom pose model from the registered poses of the H58 run and write heads/zoom_calib.json + the footprint sheet."""
import json, glob, os, math, numpy as np, cv2
R = "results/zoom_probe_2026-10-30/calib"; RUN = f"{R}/run"
wide = cv2.imread(f"{RUN}/wide_ref.png"); H, W = wide.shape[:2]
poses = []
for p in sorted(glob.glob(f"{RUN}/*.json")):
    if os.path.basename(p).split(".")[0] in ("grid", "stacks", "idle_watch", "final_home"): continue
    d = json.load(open(p))
    if not isinstance(d, dict) or "fp" not in d: continue
    poses.append(dict(name=os.path.basename(p)[:-5], **{k: d[k] for k in ("cx", "cy", "mag", "rot", "inliers", "fp")}, how=d.get("how", "direct")))
home = [p for p in poses if p["name"] == "home_ref"][0]
# pan pivot: the view centre moves on a circle when only pan changes (grid tilt+2 -> pan+ -> pan+2)
pts = [p for p in poses if p["name"] in ("grid_tilt+2", "grid_pan+", "grid_pan+2")]
A = np.array([[2 * p["cx"] * W, 2 * p["cy"] * H, 1.0] for p in pts]); b = np.array([(p["cx"] * W) ** 2 + (p["cy"] * H) ** 2 for p in pts])
cxp, cyp, c = np.linalg.solve(A, b); rad = math.sqrt(c + cxp ** 2 + cyp ** 2)
# check: the rotation of the view vs the angle swept around the pivot (should be ~equal for a nadir-pointing camera)
ang = [math.degrees(math.atan2(p["cy"] * H - cyp, p["cx"] * W - cxp)) for p in pts]; rot = [p["rot"] for p in pts]
sweep = [(ang[i] - ang[0]) for i in range(3)]; drot = [(rot[i] - rot[0]) for i in range(3)]
# tilt: distance from the pivot after tilt steps (home -> tilt+1 -> tilt+2)
tl = [p for p in poses if p["name"] in ("home_ref", "grid_tilt+1", "grid_tilt+2")]
rads = [math.hypot(p["cx"] * W - cxp, p["cy"] * H - cyp) for p in tl]
# zoom: magnification vs absolute zoom position from the chained sweep (way up only; it is monotone there)
ch = json.load(open(f"{R}/chain.json")); zm = [(d["z"], d["r"]["mag"]) for d in ch[:9] if d["r"]]
# residual of the registration: home registered repeatedly through the run (preset 2 is not repeatable, so this mixes both)
homes = [json.loads(l)["reg"] for l in open(f"{RUN}/run.jsonl") if '"step": "home"' in l and json.loads(l)["reg"]]
hx = np.array([[h["cx"] * W, h["cy"] * H] for h in homes]); spread = float(np.linalg.norm(hx - hx.mean(0), axis=1).max()) if len(hx) else None
# registration residual proper: direct vs chained estimate of the same frame (absz3 run, low zoom, both available)
a3 = json.load(open(f"{R}/absz3.json")); diffs = [math.hypot((d["chained"]["cx"] - d["free"]["cx"]) * W, (d["chained"]["cy"] - d["free"]["cy"]) * H) for d in a3 if d["chained"] and d["free"] and d["free"]["inliers"] >= 100]
calib = dict(date="2026-10-30", wide_size=[W, H], focus_limit_mag=3.1,
    pan_pivot_px=[round(cxp, 1), round(cyp, 1)], pan_pivot_norm=[round(cxp / W, 4), round(cyp / H, 4)], pan_circle_radius_px=round(rad, 1),
    pan_sweep_deg_vs_view_rot_deg=[[round(s, 1), round(d, 1)] for s, d in zip(sweep, drot)],
    tilt_radius_px_home_t1_t2=[round(r, 1) for r in rads],
    rates=dict(tilt_px_per_velocity_second=2307.7, tilt_dir_in_view=[-0.0261, -0.9997], pan_deg_per_velocity_second=29.1),
    zoom_abs_position_to_mag=zm, home_ref=dict(cx=home["cx"], cy=home["cy"], mag=home["mag"], rot=home["rot"]),
    home_repeat_spread_px=round(spread, 1) if spread else None, n_home_checks=len(homes),
    registration_direct_vs_chained_px=[round(x, 1) for x in diffs],
    model=("view centre = pivot + r(tilt) * (cos phi, sin phi); phi turns with pan (~1:1 with the view's in-plane rotation); "
           "magnification from zoom, with the view centre drifting as zoom changes; inverse used live = closed loop on the registered footprint"),
    notes=["camera self-zooms ~35-40 s after the last command (idle/park action in its web UI): re-home before each use",
           "absolute zoom moves are unreliable (commanded zoom-outs zoomed in); ContinuousMove pulses + measured magnification only",
           "autofocus re-triggers after a ContinuousMove; a focus 'Move' on the imaging service breaks focus and does not recover",
           "preset 2 is not repeatable: up to ~3 % of frame height between recalls"])
json.dump(calib, open("zoom_calib.json", "w"), indent=1); print(json.dumps({k: calib[k] for k in ("pan_pivot_norm", "pan_circle_radius_px", "pan_sweep_deg_vs_view_rot_deg", "tilt_radius_px_home_t1_t2", "home_repeat_spread_px", "registration_direct_vs_chained_px", "zoom_abs_position_to_mag")}, indent=0))
# sheet: every registered footprint on the wide frame
vis = wide.copy(); cols = {"home": (255, 255, 255), "grid": (0, 200, 255), "framed": (0, 0, 255), "scan": (0, 255, 0)}
for p in poses:
    kind = "home" if "home" in p["name"] else "grid" if p["name"].startswith("grid") else "framed" if "framed" in p["name"] else "scan"
    cv2.polylines(vis, [np.array(p["fp"], np.int32)], True, cols[kind], 6)
    c = np.array(p["fp"]).mean(0).astype(int); cv2.putText(vis, f'{p["name"].replace("_flat6","").replace("_edge12","")} {p["mag"]:.2f}x', (int(c[0]) - 140, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 1.3, cols[kind], 3)
cv2.circle(vis, (int(cxp), int(cyp)), 18, (255, 0, 255), -1); cv2.putText(vis, "pan pivot", (int(cxp) + 25, int(cyp)), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 255), 4)
T = json.load(open(f"{R}/targets.json"))
for k, t in T.items():
    if k.startswith("_"): continue
    cv2.rectangle(vis, (int(t["x"] * W), int(t["y"] * H)), (int((t["x"] + t["w"]) * W), int((t["y"] + t["h"]) * H)), (255, 0, 255), 4)
cv2.putText(vis, "H58 zoom footprints registered into the wide frame: white home, orange grid, red framed, green scan stops; magenta = targets + pan pivot", (40, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 4)
cv2.imwrite(f"{R}/H58_calib_sheet.jpg", cv2.resize(vis, (1920, 1080)), [cv2.IMWRITE_JPEG_QUALITY, 88]); print("sheet written")
