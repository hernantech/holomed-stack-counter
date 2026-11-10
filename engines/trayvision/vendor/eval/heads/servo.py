"""servo.py — closed-loop zoom servo for the .129 PTZ (H50, 2026-10-30). Never touches .102.
Readback we have: (1) the OSD pose text Pxxx-Tyy-Zzzz, burnt into the frame for ~1-3 s after any move command, read with macOS Vision
(servo_ocr.py); (2) the image itself: the target stack located as the gold/brass blob nearest the previous target centre (LAB b > 140,
closed), with a multi-scale template-match score logged as a cross-check.
Control: ContinuousMove pulses (pan/tilt to centre, zoom to fill), each followed by Stop and a re-measure. Zoom stops when the target fills
FILL of the limiting frame dimension; an optional SWEEP keeps pulsing zoom on the centre, waits for autofocus, and records sharpness per Z
to find where focus breaks. Always ends with GotoPreset 2 (wide), verified by OSD Z readback.
Every step is logged as JSON lines (wall time, step, pose, bbox, fill, sharpness) for the proof-video overlay."""
import cv2, json, numpy as np, os, sys, threading, time, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
CAM = "192.168.1.129"; RTSP = f"rtsp://{CAM}:554/media/live/1/1"; PTZ = f"http://{CAM}/onvif/ptz_service"
SW, SH = 960, 540   # working scale for locate/sharpness


class Reader:
    """Keeps the newest decoded frame of the RTSP stream."""
    def __init__(self, url=RTSP):
        self.cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG); self.f = None; self.t = 0.0; self.lock = threading.Lock(); self.run = True
        threading.Thread(target=self._loop, daemon=True).start()
        t0 = time.time()
        while self.f is None and time.time() - t0 < 10: time.sleep(0.05)
    def _loop(self):
        while self.run:
            ok, f = self.cap.read()
            if ok:
                with self.lock: self.f, self.t = f, time.time()
    def get(self, newer_than=0.0, timeout=3.0):
        t0 = time.time()
        while time.time() - t0 < timeout:
            with self.lock:
                if self.f is not None and self.t > newer_than: return self.f.copy(), self.t
            time.sleep(0.02)
        with self.lock: return (self.f.copy() if self.f is not None else None), self.t
    def close(self): self.run = False; time.sleep(0.2); self.cap.release()


LOGF = [None]
def log(step, **kw):
    d = dict(wall=round(time.time(), 3), step=step, **kw)
    print(json.dumps(d), flush=True)
    if LOGF[0]: LOGF[0].write(json.dumps(d) + "\n"); LOGF[0].flush()
    return d


def _soap(body):
    env = ('<s:Envelope xmlns:s="http://www.w3.org/2003/05/soap-envelope"><s:Body>' + body + '</s:Body></s:Envelope>').encode()
    req = urllib.request.Request(PTZ, data=env, headers={"Content-Type": "application/soap+xml"})
    try: return urllib.request.urlopen(req, timeout=6).getcode()
    except urllib.error.HTTPError as e: return e.code

def goto(preset):
    return _soap(f'<GotoPreset xmlns="http://www.onvif.org/ver20/ptz/wsdl"><ProfileToken>000</ProfileToken><PresetToken>{preset}</PresetToken></GotoPreset>')

def stop():
    return _soap('<Stop xmlns="http://www.onvif.org/ver20/ptz/wsdl"><ProfileToken>000</ProfileToken><PanTilt>true</PanTilt><Zoom>true</Zoom></Stop>')

def pulse(pan=0.0, tilt=0.0, zoom=0.0, dur=0.3):
    """ContinuousMove at the given velocities for dur seconds, then Stop."""
    v = ""   # the velocity SPACE must be declared or this camera ignores PanTilt (measured 2026-10-30)
    if pan or tilt: v += f'<PanTilt x="{pan:.3f}" y="{tilt:.3f}" space="http://www.onvif.org/ver10/tptz/PanTiltSpaces/VelocityGenericSpace" xmlns="http://www.onvif.org/ver10/schema"/>'
    if zoom: v += f'<Zoom x="{zoom:.3f}" space="http://www.onvif.org/ver10/tptz/ZoomSpaces/VelocityGenericSpace" xmlns="http://www.onvif.org/ver10/schema"/>'
    c1 = _soap(f'<ContinuousMove xmlns="http://www.onvif.org/ver20/ptz/wsdl"><ProfileToken>000</ProfileToken><Velocity>{v}</Velocity></ContinuousMove>')
    time.sleep(dur); c2 = stop(); return c1, c2


def towel_px(hsv):
    """Drape pixels: blue-green hue 65-125 with some saturation (measured: drape hue ~78, sat ~48; carpet hue ~14)."""
    return (hsv[:, :, 0] >= 65) & (hsv[:, :, 0] <= 125) & (hsv[:, :, 1] > 22)

def towel_hull(small):
    """Convex hull of the blue drape (hue 80-125). Gold blobs outside it are carpet / off-tray."""
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV); t = towel_px(hsv).astype(np.uint8) * 255
    t = cv2.morphologyEx(t, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(t)
    if n < 2: return np.ones(small.shape[:2], np.uint8) * 255
    i = 1 + int(np.argmax(st[1:, 4])); cnt, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(max(cnt, key=cv2.contourArea)); m = np.zeros(small.shape[:2], np.uint8); cv2.fillPoly(m, [hull], 255); return m

def gold_mask(small):
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    m = ((~towel_px(hsv)) & (hsv[:, :, 2] > 70)).astype(np.uint8) * 255   # metal = anything on the drape that is not drape-coloured
    m[cv2.erode(towel_hull(small), np.ones((9, 9), np.uint8)) == 0] = 0
    m[:40, :] = 0; m[SH - 60:, int(SW * 0.62):] = 0          # OSD clock/name strips
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((25, 15), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return m

def locate(frame, prev_c=(0.5, 0.5), min_area=600):
    """Target = the gold blob whose centroid is nearest prev_c (normalised). Returns dict(cx, cy, x, y, w, h) normalised, or None."""
    small = cv2.resize(frame, (SW, SH)); m = gold_mask(small)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        if st[i, 4] < min_area: continue
        cx, cy = cen[i][0] / SW, cen[i][1] / SH; d = (cx - prev_c[0]) ** 2 + (cy - prev_c[1]) ** 2
        if best is None or d < best[0]: best = (d, i, cx, cy)
    if best is None: return None
    _, i, cx, cy = best; x, y, w, h, a = st[i]
    return dict(cx=round(cx, 4), cy=round(cy, 4), x=round(x / SW, 4), y=round(y / SH, 4), w=round(w / SW, 4), h=round(h / SH, 4), area=int(a))

def target_mask(frame, box, dil=31):
    """Full-res binary mask of the located target blob (for the landmark crop)."""
    H, W = frame.shape[:2]; small = cv2.resize(frame, (SW, SH)); m = gold_mask(small)
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    c = (box["cx"] * SW, box["cy"] * SH); i = min(range(1, n), key=lambda k: (cen[k][0] - c[0]) ** 2 + (cen[k][1] - c[1]) ** 2)
    mk = (lab == i).astype(np.uint8) * 255; mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_NEAREST)
    return cv2.dilate(mk, np.ones((dil, dil), np.uint8))

def sharpness(frame, box):
    """Laplacian variance of the target bbox, resized to a fixed 400 px height (comparable across zoom levels)."""
    H, W = frame.shape[:2]; x0, y0 = int(box["x"] * W), int(box["y"] * H); x1, y1 = int((box["x"] + box["w"]) * W), int((box["y"] + box["h"]) * H)
    c = cv2.cvtColor(frame[max(0, y0):y1, max(0, x0):x1], cv2.COLOR_BGR2GRAY)
    if c.size == 0: return 0.0
    s = 400.0 / c.shape[0]; c = cv2.resize(c, (max(8, int(c.shape[1] * s)), 400), interpolation=cv2.INTER_AREA)
    return round(float(cv2.Laplacian(c, cv2.CV_64F).var()), 1)

def template_score(frame, tmpl_small, scale):
    """Cross-check: best normalised correlation of the wide-frame template rescaled by `scale`, inside the current frame (960 scale)."""
    small = cv2.resize(frame, (SW, SH)); t = cv2.resize(tmpl_small, None, fx=scale, fy=scale)
    if t.shape[0] >= SH or t.shape[1] >= SW or t.shape[0] < 8: return None
    r = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED); _, mx, _, loc = cv2.minMaxLoc(r)
    return dict(score=round(float(mx), 3), x=round(loc[0] / SW, 4), y=round(loc[1] / SH, 4), w=round(t.shape[1] / SW, 4), h=round(t.shape[0] / SH, 4))


def read_pose(rd, after, window=2.5):
    """OCR the OSD for up to `window` s after a move; returns the first P/T/Z read or None."""
    from servo_ocr import pose
    t_end = time.time() + window; last = after
    while time.time() < t_end:
        f, t = rd.get(newer_than=last, timeout=1.0); last = t
        if f is None: continue
        H, W = f.shape[:2]; p = pose(cv2.resize(f, (1920, 1080)))
        if p: return dict(P=p["P"], T=p["T"], Z=p["Z"])
        time.sleep(0.25)
    return None


def calibrate(rd, box):
    """Measure image shift per (velocity x second) for pan and tilt with one small pulse each (and its reverse)."""
    cal = {}
    for axis in ("pan", "tilt"):
        f0, t0 = rd.get(); b0 = locate(f0, (box["cx"], box["cy"]))
        kw = {axis: 0.25}; pulse(dur=0.35, **kw); time.sleep(0.9)
        f1, _ = rd.get(newer_than=time.time() - 0.05); b1 = locate(f1, (b0["cx"], b0["cy"]))
        dx, dy = b1["cx"] - b0["cx"], b1["cy"] - b0["cy"]
        rate = (dx if axis == "pan" else dy) / (0.25 * 0.35)
        kw = {axis: -0.25}; pulse(dur=0.35, **kw); time.sleep(0.9)
        cal[axis] = rate; log("calibrate", axis=axis, dx=round(dx, 4), dy=round(dy, 4), rate=round(rate, 3))
    return cal


def centre(rd, box, cal, tol=0.035, it=8, vel=0.2):
    for k in range(it):
        f, _ = rd.get(newer_than=time.time() - 0.05); b = locate(f, (box["cx"], box["cy"]))
        if b is None: log("centre_lost"); return box
        box = b; ex, ey = b["cx"] - 0.5, b["cy"] - 0.5
        log("centring", box=b, ex=round(ex, 3), ey=round(ey, 3))
        if abs(ex) < tol and abs(ey) < tol: return box
        # move so that the target moves by -ex: d(cx) = rate * vel * dur  ->  dur = -ex / (rate * vel)
        for axis, e in (("pan", ex), ("tilt", ey)):
            if abs(e) < tol or abs(cal[axis]) < 1e-3: continue
            v = vel if (-e / cal[axis]) > 0 else -vel; dur = min(1.2, max(0.08, abs(e / (cal[axis] * vel))))
            pulse(dur=dur, **{axis: v})
        time.sleep(0.8)
    return box


def settle_af(rd, box, tmax=10.0, step=0.5):
    """Sample sharpness until it plateaus (3 samples within 4 %) or tmax."""
    hist = []; t0 = time.time()
    while time.time() - t0 < tmax:
        time.sleep(step); f, _ = rd.get(newer_than=time.time() - 0.05); b = locate(f, (box["cx"], box["cy"])) or box
        s = sharpness(f, b); hist.append(s); log("settling_af", sharp=s, box=b)
        if len(hist) >= 4 and max(hist[-3:]) > 0 and (max(hist[-3:]) - min(hist[-3:])) / max(hist[-3:]) < 0.04: break
    return hist[-1] if hist else 0.0, round(time.time() - t0, 1)


def run_target(rd, name, init_box, out_dir, cal=None, fill=0.85, sweep=True, zlim_pulses=14, tmpl_small=None):
    os.makedirs(out_dir, exist_ok=True); res = dict(name=name); t_start = time.time()
    log("target_start", target=name)
    goto(2); time.sleep(4.0)
    f, _ = rd.get(); box = locate(f, (init_box["cx"], init_box["cy"])); log("located_wide", target=name, box=box)
    res["wide_box"] = box
    cv2.imwrite(os.path.join(out_dir, f"{name}_wide_4k.jpg"), f)
    if cal is None: cal = calibrate(rd, box); res["cal"] = cal
    box = centre(rd, box, cal)
    # stage 1: zoom until the target fills `fill` of the limiting frame dimension
    zoom_steps = []; z_pose = None
    for k in range(zlim_pulses):
        lim = max(box["h"], box["w"] / 1.0)
        if box["h"] >= fill or box["w"] >= fill: break
        tp = time.time(); pulse(zoom=0.4, dur=0.3); p = read_pose(rd, tp, 2.0); z_pose = p or z_pose
        f, _ = rd.get(newer_than=time.time() - 0.05); b = locate(f, (box["cx"], box["cy"]))
        if b is None: log("zoom_lost", k=k); break
        box = b; zs = dict(k=k, pose=p, box=b); zoom_steps.append(zs); log("zooming", k=k, pose=p, box=b, fill_h=b["h"], fill_w=b["w"])
        if abs(b["cx"] - 0.5) > 0.06 or abs(b["cy"] - 0.5) > 0.06: box = centre(rd, box, cal, it=3)
    s_fit, t_af = settle_af(rd, box); f, tf = rd.get(newer_than=time.time() - 0.05)
    res.update(fit_pose=z_pose, fit_box=box, fit_sharp=s_fit, fit_af_s=t_af, fit_pulses=len(zoom_steps))
    log("settled_reading", target=name, stage="fit", pose=z_pose, box=box, sharp=s_fit)
    frames = []
    for i in range(3):
        f, tf = rd.get(newer_than=tf); p = os.path.join(out_dir, f"{name}_fit_{i}_4k.jpg"); cv2.imwrite(p, f); frames.append(p); time.sleep(0.4)
    res["fit_frames"] = frames
    # stage 2: sweep — keep zooming on the centre, settle AF each step, record sharpness vs Z to find where focus breaks
    if sweep:
        sw = []
        for k in range(8):
            tp = time.time(); pulse(zoom=0.4, dur=0.3); p = read_pose(rd, tp, 2.0)
            f, _ = rd.get(newer_than=time.time() - 0.05); b = locate(f, (0.5, 0.5), min_area=300) or dict(cx=0.5, cy=0.5, x=0.3, y=0.3, w=0.4, h=0.4)
            s, t_af = settle_af(rd, b, tmax=8.0)
            f, tf = rd.get(newer_than=time.time() - 0.05); fp = os.path.join(out_dir, f"{name}_sweep{k:02d}_4k.jpg"); cv2.imwrite(fp, f)
            gs = round(float(cv2.Laplacian(cv2.cvtColor(cv2.resize(f, (SW, SH)), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var()), 1)
            sw.append(dict(k=k, pose=p, sharp_target=s, sharp_frame=gs, af_s=t_af, frame=fp)); log("sweep", target=name, k=k, pose=p, sharp=s, sharp_frame=gs)
        res["sweep"] = sw
    goto(2); th = time.time(); p = read_pose(rd, th, 3.0); log("home", target=name, pose=p)
    res["home_pose"] = p; res["secs"] = round(time.time() - t_start, 1)
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--targets", required=True, help="json: {name: {cx, cy}} normalised in the .129 wide frame")
    ap.add_argument("--fill", type=float, default=0.85); ap.add_argument("--no-sweep", action="store_true")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); LOGF[0] = open(os.path.join(a.out, "servo_log.jsonl"), "a")
    T = json.load(open(a.targets)); rd = Reader(); results = {}; cal = None
    try:
        for name, b in T.items():
            r = run_target(rd, name, b, os.path.join(a.out, name), cal=cal, fill=a.fill, sweep=not a.no_sweep); cal = r.get("cal", cal); results[name] = r
            json.dump(results, open(os.path.join(a.out, "servo_results.json"), "w"), indent=1)
    finally:
        goto(2); time.sleep(3); log("final_home"); rd.close()
    print(json.dumps({k: dict(secs=v["secs"], fit_pose=v.get("fit_pose"), home=v.get("home_pose")) for k, v in results.items()}))


# ---------------------------------------------------------------------------------------------------------------------------------------
# v2 (2026-10-30): view-matching servo. Colour segmentation is fragile under this camera's drifting white balance, so the readback is:
#   Z from the OSD (OCR) = zoom ratio vs preset 2 (Z001), and WHERE the view is = the current frame scaled by 1/s template-matched inside
#   the wide reference (1920x1080), s searched around Z. Pan/tilt gains are re-measured after every pulse (the camera slows pan with zoom).
def where(frame, wide_g, s_est):
    """-> dict(cx, cy, w, h, s, score) of the current view inside the wide reference (normalised), or None."""
    g = cv2.cvtColor(cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    best = None
    for f in (0.8, 0.9, 1.0, 1.1, 1.25):
        s = max(1.0, s_est * f); tw, th = int(1920 / s), int(1080 / s)
        if tw < 64 or tw >= 1920: 
            if s <= 1.001: return dict(cx=0.5, cy=0.5, w=1.0, h=1.0, s=1.0, score=1.0)
            continue
        t = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA)
        r = cv2.matchTemplate(wide_g, t, cv2.TM_CCOEFF_NORMED); _, mx, _, loc = cv2.minMaxLoc(r)
        if best is None or mx > best["score"]:
            best = dict(cx=round((loc[0] + tw / 2) / 1920, 4), cy=round((loc[1] + th / 2) / 1080, 4), w=round(tw / 1920, 4), h=round(th / 1080, 4), s=round(s, 2), score=round(float(mx), 3))
    return best

def read_z(rd, after, window=2.2):
    p = read_pose(rd, after, window); return (p["Z"] if p else None), p

def centre_sharp(frame):
    g = cv2.cvtColor(cv2.resize(frame, (960, 540)), cv2.COLOR_BGR2GRAY)[135:405, 240:720]
    return round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)

def detail_gain(frame, wide4k, view):
    """Laplacian variance of the zoomed frame (at 1920) / that of the SAME region cut from the wide 4K frame and upscaled to 1920.
    > 1: the zoom resolves detail the 4K wide frame does not have; <= 1: optical/focus limit reached."""
    H, W = wide4k.shape[:2]; x0 = int((view["cx"] - view["w"] / 2) * W); y0 = int((view["cy"] - view["h"] / 2) * H)
    x1 = int((view["cx"] + view["w"] / 2) * W); y1 = int((view["cy"] + view["h"] / 2) * H)
    crop = wide4k[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if crop.size == 0: return None
    a = cv2.cvtColor(cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(cv2.resize(crop, (1920, 1080), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2GRAY)
    la, lb = cv2.Laplacian(a, cv2.CV_64F).var(), cv2.Laplacian(b, cv2.CV_64F).var()
    return round(float(la / lb), 2) if lb > 0 else None

class Servo2:
    def __init__(self, rd, wide4k):
        self.rd = rd; self.wide4k = wide4k; self.wide_g = cv2.cvtColor(cv2.resize(wide4k, (1920, 1080), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        self.z = 1; self.gain = {"pan": None, "tilt": None}

    def look(self):
        f, t = self.rd.get(newer_than=time.time() - 0.05); v = where(f, self.wide_g, self.z); return f, v

    def zoom_to(self, z_goal, tag):
        for k in range(30):
            if self.z is not None and abs(self.z - z_goal) <= max(1, 0.12 * z_goal): break
            d = 1 if (self.z or 1) < z_goal else -1; gap = abs(z_goal - (self.z or 1))
            v, dur = (0.02, 0.1) if gap <= 3 else (0.05, 0.12)
            tp = time.time(); pulse(zoom=d * v, dur=dur); z, p = read_z(self.rd, tp)
            if z is not None: self.z = z
            log("zooming", target=tag, goal=z_goal, Z=self.z, pose=p)
        return self.z

    def centre_on(self, tcx, tcy, tag, tol_frac=0.12, it=10):
        f, v = self.look()
        for k in range(it):
            if v is None: log("view_lost", target=tag); return v
            ex, ey = tcx - v["cx"], tcy - v["cy"]; tol = tol_frac * v["w"]
            log("centring", target=tag, view=v, ex=round(ex, 4), ey=round(ey, 4), tol=round(tol, 4), Z=self.z)
            if abs(ex) <= tol and abs(ey) <= tol * 1.78: return v
            for axis, e in (("pan", ex), ("tilt", ey)):
                if abs(e) <= (tol if axis == "pan" else tol * 1.78): continue
                g = self.gain[axis]
                if g is None:   # measure: a known pulse, see how far the view centre moves in wide units
                    vel, dur = (1.0, 1.5) if axis == "pan" else (0.3, 0.5)
                    pulse(dur=dur, **{axis: vel}); time.sleep(0.9); f2, v2 = self.look()
                    if v2 is None: continue
                    dm = (v2["cx"] - v["cx"]) if axis == "pan" else (v2["cy"] - v["cy"]); g = dm / (vel * dur)
                    if abs(g) < 1e-3: g = 0.05 if axis == "pan" else 0.05
                    self.gain[axis] = g; log("gain_measured", target=tag, axis=axis, gain=round(g, 4), moved=round(dm, 4)); v = v2
                    e = (tcx - v["cx"]) if axis == "pan" else (tcy - v["cy"])
                vm = 1.0 if axis == "pan" else 0.3; vel = vm if e / g > 0 else -vm; dur = min(4.0 if axis == "pan" else 1.5, max(0.08, abs(e / (g * vm))))
                p0 = v; pulse(dur=dur, **{axis: vel}); time.sleep(0.9); f2, v2 = self.look()
                if v2 is not None:
                    dm = (v2["cx"] - p0["cx"]) if axis == "pan" else (v2["cy"] - p0["cy"]); g_new = dm / (vel * dur)
                    if abs(g_new) > 1e-3 and np.sign(g_new) == np.sign(g): self.gain[axis] = 0.5 * g + 0.5 * g_new
                    v = v2
        return v

    def settle(self, tag, tmax=9.0):
        hist = []; t0 = time.time()
        while time.time() - t0 < tmax:
            time.sleep(0.5); f, _ = self.rd.get(newer_than=time.time() - 0.05); s = centre_sharp(f); hist.append(s)
            log("settling_af", target=tag, sharp=s, Z=self.z)
            if len(hist) >= 4 and (max(hist[-3:]) - min(hist[-3:])) / max(1e-6, max(hist[-3:])) < 0.05: break
        return hist[-1] if hist else 0.0, round(time.time() - t0, 1)

    def home(self, tag):
        goto(2); th = time.time(); z, p = read_z(self.rd, th, 4.0); time.sleep(3.0)
        f, v = self.look(); self.z = 1 if (z is None or z <= 1) else z
        ok = v is not None and v["w"] > 0.95 and abs(v["cx"] - 0.5) < 0.03
        log("home", target=tag, pose=p, view=v, verified=bool(ok)); return ok, p

def run2(out, targets, zoom_steps=(1.5, 2.5, 3.5, 5, 7, 10, 14)):
    """targets: {name: {cx, cy, w, h}} in the wide reference. Per target: centre, then zoom through zoom_steps (re-centring each step),
    AF settle, 2 frames saved + detail gain; then home and verify."""
    os.makedirs(out, exist_ok=True); LOGF[0] = open(os.path.join(out, "servo_log.jsonl"), "a")
    rd = Reader(); goto(2); time.sleep(5); wide4k, _ = rd.get(newer_than=time.time() - 0.05)
    cv2.imwrite(os.path.join(out, "wide_ref_4k.jpg"), wide4k); sv = Servo2(rd, wide4k); res = {}
    try:
        for name, t in targets.items():
            t0 = time.time(); log("target_start", target=name, goal=t); steps = []
            fit = round(min(0.85 / t["h"], 0.85 / t["w"]), 2); zs = sorted(set([fit] + [z for z in zoom_steps if z > fit + 0.4]))
            for z_goal in zs:
                ts = time.time(); sv.zoom_to(z_goal, name); v = sv.centre_on(t["cx"], t["cy"], name)
                sharp, af_s = sv.settle(name); f, v = sv.look()
                paths = []
                for i in range(2):
                    g, _ = rd.get(newer_than=time.time() - 0.05); p = os.path.join(out, name, f"{name}_z{z_goal:g}_{i}_4k.jpg"); os.makedirs(os.path.dirname(p), exist_ok=True); cv2.imwrite(p, g); paths.append(p); time.sleep(0.35)
                dg = detail_gain(f, wide4k, v) if v else None
                st = dict(z_goal=z_goal, Z=sv.z, view=v, sharp=sharp, af_s=af_s, detail_gain=dg, frames=paths, secs=round(time.time() - ts, 1),
                          target_in_view=bool(v and abs(t["cx"] - v["cx"]) < v["w"] / 2 and abs(t["cy"] - v["cy"]) < v["h"] / 2))
                steps.append(st); log("settled_reading", target=name, **{k: st[k] for k in ("z_goal", "Z", "view", "sharp", "af_s", "detail_gain", "secs")})
            ok, p = sv.home(name); res[name] = dict(fit=fit, steps=steps, home_verified=ok, home_pose=p, secs=round(time.time() - t0, 1))
            json.dump(res, open(os.path.join(out, "servo_results.json"), "w"), indent=1)
    finally:
        sv.home("final"); rd.close()
    return res


# ---------------------------------------------------------------------------------------------------------------------------------------
# v3 (2026-10-30, after the zoom calibration sweep results/zoom_probe_2026-10-30/servo/zcal/): the OSD Z is a zoom MOTOR position, not the
# magnification (Z003 ~ 1.27x, Z004 ~ 1.66x, Z007 ~ 2.4-3.2x, Z012 ~ 4.6x). Focus resolves up to ~3.2x (detail gain vs the native 4K wide
# crop 2.8) and collapses from ~4.1x on (inside the lens's minimum focus distance at this mount height). So the servo steers by the MEASURED
# magnification (view match scale) and never exceeds MAX_SCALE.
MAX_SCALE = 3.3

def where_scale(frame, wide_g, s_prev):
    """Search s in [0.8, 1.5] x s_prev (never below 1, never a template narrower than 240 px = 8x): a tiny template matches anything."""
    g = cv2.cvtColor(cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY); best = None
    s = max(1.0, s_prev * 0.8); s_hi = min(8.0, max(1.3, s_prev * 1.5))
    while s <= s_hi:
        tw, th = int(1920 / s), int(1080 / s)
        if tw >= 1920: s *= 1.03; continue
        t = cv2.resize(g, (tw, th), interpolation=cv2.INTER_AREA); r = cv2.matchTemplate(wide_g, t, cv2.TM_CCOEFF_NORMED); _, mx, _, loc = cv2.minMaxLoc(r)
        if best is None or mx > best["score"]:
            best = dict(cx=round((loc[0] + tw / 2) / 1920, 4), cy=round((loc[1] + th / 2) / 1080, 4), w=round(tw / 1920, 4), h=round(th / 1080, 4), s=round(s, 3), score=round(float(mx), 3))
        s *= 1.03
    if s_prev <= 1.05 and (best is None or best["score"] < 0.5): return dict(cx=0.5, cy=0.5, w=1.0, h=1.0, s=1.0, score=1.0)
    return best

class Servo3(Servo2):
    def __init__(self, rd, wide4k):
        super().__init__(rd, wide4k); self.s = 1.0
    def look(self):
        f, t = self.rd.get(newer_than=time.time() - 0.05); v = where_scale(f, self.wide_g, self.s)
        if v and v["score"] >= 0.40 and 0.75 * self.s <= v["s"] <= 1.5 * self.s: self.s = v["s"]
        elif v is not None: v = dict(v, rejected=True)
        return f, v
    def zoom_to(self, s_goal, tag):
        s_goal = min(s_goal, MAX_SCALE)
        for k in range(25):
            f, v = self.look()
            if abs(self.s - s_goal) <= 0.08 * s_goal: break
            d = 1 if self.s < s_goal else -1
            tp = time.time(); pulse(zoom=d * 0.02, dur=0.1); z, p = read_z(self.rd, tp, 1.6)
            if z is not None: self.z = z
            time.sleep(0.6); f, v = self.look(); log("zooming", target=tag, goal=s_goal, scale=self.s, Z=self.z, pose=p, view=v)
        return self.s
    def home(self, tag):
        goto(2); th = time.time(); z, p = read_z(self.rd, th, 4.0); time.sleep(4.0); self.s = 1.0
        f, v = self.look(); ok = v is not None and v["s"] <= 1.06
        log("home", target=tag, pose=p, view=v, verified=bool(ok)); return ok, p

def run3(out, targets, scales=(2.0, 2.6, 3.2)):
    """Per target: fit-to-island scale, then the given scales (capped at MAX_SCALE), centring on the target each step; AF settle; 2 frames; home."""
    os.makedirs(out, exist_ok=True); LOGF[0] = open(os.path.join(out, "servo_log.jsonl"), "a")
    rd = Reader(); goto(2); time.sleep(5); wide4k, _ = rd.get(newer_than=time.time() - 0.05)
    cv2.imwrite(os.path.join(out, "wide_ref_4k.jpg"), wide4k); sv = Servo3(rd, wide4k); res = {}
    try:
        for name, t in targets.items():
            t0 = time.time(); log("target_start", target=name, goal=t); steps = []
            fit = round(min(0.85 / t["h"], 0.85 / t["w"], MAX_SCALE), 2)
            for s_goal in sorted(set([fit] + [s for s in scales if s > fit + 0.25])):
                ts = time.time(); sv.zoom_to(s_goal, name); v = sv.centre_on(t["cx"], t["cy"], name); sv.zoom_to(s_goal, name); v = sv.centre_on(t["cx"], t["cy"], name, it=4)
                sharp, af_s = sv.settle(name); f, v = sv.look(); paths = []
                for i in range(2):
                    g, _ = rd.get(newer_than=time.time() - 0.05); p = os.path.join(out, name, f"{name}_s{s_goal:g}_{i}_4k.jpg"); os.makedirs(os.path.dirname(p), exist_ok=True); cv2.imwrite(p, g); paths.append(p); time.sleep(0.35)
                dg = detail_gain(f, wide4k, v) if v else None
                st = dict(s_goal=s_goal, scale=sv.s, Z=sv.z, view=v, sharp=sharp, af_s=af_s, detail_gain=dg, frames=paths, secs=round(time.time() - ts, 1),
                          target_in_view=bool(v and abs(t["cx"] - v["cx"]) < v["w"] / 2 and abs(t["cy"] - v["cy"]) < v["h"] / 2))
                steps.append(st); log("settled_reading", target=name, **{k: st[k] for k in ("s_goal", "scale", "Z", "view", "sharp", "af_s", "detail_gain", "secs")})
            ok, p = sv.home(name); res[name] = dict(fit=fit, steps=steps, home_verified=ok, home_pose=p, secs=round(time.time() - t0, 1))
            json.dump(res, open(os.path.join(out, "servo_results.json"), "w"), indent=1)
    finally:
        sv.home("final"); rd.close()
    return res
