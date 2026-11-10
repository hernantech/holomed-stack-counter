"""h58_run.py — calibration grid + frame/scan both stacks + verified home, with the zoom stream recorded for the proof video."""
import sys, os, time, json, subprocess, pickle, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import zoom_aim as Z
OUT = os.path.join(HERE, "results/zoom_probe_2026-10-30/calib/run"); os.makedirs(OUT, exist_ok=True)
Z.LOGF[0] = open(f"{OUT}/run.jsonl", "w")
T = {k: v for k, v in json.load(open(os.path.join(HERE, "results/zoom_probe_2026-10-30/calib/targets.json"))).items() if not k.startswith("_")}
rec = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-rtsp_transport", "tcp", "-i", Z.ZOOM_URL, "-map", "0:v:0", "-c:v", "copy",
                        "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", f"{OUT}/zoom_stream.mp4"], stdin=subprocess.DEVNULL)
Z.log("record_start", pid=rec.pid)
wide_frame = Z.grab_once(Z.WIDE_URL); cv2.imwrite(f"{OUT}/wide_ref.png", wide_frame); wide = Z.Wide(wide_frame)
zr = Z.Reader(Z.ZOOM_URL); tr = Z.Tracker(wide)
def save(tag, f, r):
    cv2.imwrite(f"{OUT}/{tag}.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 92]); json.dump(r, open(f"{OUT}/{tag}.json", "w"))
try:
    Z.goto(2); time.sleep(6); f, home = Z.observe(zr, tr, "home ref"); save("home_ref", f, home)
    # 1) rates
    cur = Z.calibrate_rates(zr, tr)
    # 2) grid of poses for the calibration sheet: tilt steps x pan turns x zoom levels (closed loop, all registered)
    grid = []
    t0 = time.time()
    for name, kw in (("tilt+1", dict(tilt=0.4, dur=0.6)), ("tilt+2", dict(tilt=0.4, dur=0.6)), ("pan+", dict(pan=0.6, dur=1.5)), ("pan+2", dict(pan=0.6, dur=1.5)),
                     ("pan-", dict(pan=-0.6, dur=3.0)), ("tilt-", dict(tilt=-0.4, dur=1.2))):
        f, r = Z.move(zr, tr, tag=f"grid {name}", **kw)
        if r: grid.append(dict(name=name, **{k: r[k] for k in ("cx", "cy", "mag", "rot", "inliers", "how", "fp")})); save(f"grid_{name}", f, r); cur = r
    for gm in (1.5, 2.2, 2.9):
        cur = Z.zoom_to(zr, tr, cur, gm); f, r = Z.observe(zr, tr, f"grid zoom {gm}")
        if r: grid.append(dict(name=f"zoom{gm}", **{k: r[k] for k in ("cx", "cy", "mag", "rot", "inliers", "how", "fp")})); save(f"grid_zoom{gm}", f, r); cur = r
    Z.log("grid_done", secs=round(time.time() - t0, 1), n=len(grid)); json.dump(grid, open(f"{OUT}/grid.json", "w"))
    cur = Z.go_home(zr, tr, home)
    # 3) both stacks: frame, home, scan, home
    res = {}
    for name, bb in T.items():
        cur, shots, ts = Z.frame_island(zr, tr, cur, bb)
        for i, (f, r) in enumerate(shots): save(f"{name}_framed_{i}", f, r)
        cur = Z.go_home(zr, tr, home)
        cur, frames, tsc = Z.scan_island(zr, tr, cur, bb)
        for i, (f, r) in enumerate(frames): save(f"{name}_scan_{i:02d}", f, r)
        cur = Z.go_home(zr, tr, home)
        res[name] = dict(frame_secs=ts, n_framed=len(shots), framed_mag=(shots[-1][1]["mag"] if shots else None), scan_secs=tsc, n_scan=len(frames),
                         scan_mags=[round(r["mag"], 2) for _, r in frames])
        Z.log("stack_done", stack=name, **res[name])
    json.dump(res, open(f"{OUT}/stacks.json", "w"), indent=1)
finally:
    end = Z.go_home(zr, tr, home if 'home' in dir() else {"cx": 0.505, "cy": 0.424})
    zr.close(); time.sleep(3); rec.terminate(); rec.wait(10); Z.log("record_stop")
