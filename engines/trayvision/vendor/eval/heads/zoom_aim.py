"""zoom_aim.py — wide→zoom camera calibration and island framing/scanning for the bench rig (H58, 2026-10-30).
The wide camera (.102) is never commanded. The zoom camera (.129) is driven by ONVIF ContinuousMove pulses (velocity space declared,
see servo.pulse). Readback = registering the zoom frame into the wide reference frame (SIFT + RANSAC homography): gives the zoom view's
footprint in wide pixels, its centre, magnification vs wide, and in-plane rotation. The OSD P/T/Z text is logged when readable.
Facts: focus holds to ~3.2x; pan rotates the image (camera near nadir); OSD Z runs ahead of the lens -> settle on the IMAGE."""
import cv2, json, math, numpy as np, os, subprocess, sys, threading, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import servo
from servo import pulse, goto, stop, Reader
WIDE_URL = "rtsp://192.168.1.102:554/media/live/1/1"; ZOOM_URL = "rtsp://192.168.1.129:554/media/live/1/1"
FOCUS_LIMIT = 3.1          # max magnification vs wide that stays sharp (measured ~3.2x)
LOGF = [None]
PRIOR = [None]   # last good registration, used to bound the next match
def log(step, **kw):
    d = dict(wall=round(time.time(), 3), step=step, **kw); print(json.dumps(d), flush=True)
    if LOGF[0]: LOGF[0].write(json.dumps(d) + "\n"); LOGF[0].flush()
    return d

def grab_once(url):
    p = f"/tmp/_grab_{os.getpid()}.png"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-rtsp_transport", "tcp", "-i", url, "-frames:v", "1", p], check=True)
    return cv2.imread(p)

def _mask(g, bgr=None):
    """Feature mask: OSD strips out; with the colour image, drape-coloured pixels out too (the weave repeats and matches in many places).
    Kept: the tools, the carpet, and a band along every drape edge."""
    m = np.full(g.shape, 255, np.uint8); H, W = g.shape
    m[:int(0.07 * H), :int(0.2 * W)] = 0; m[int(0.88 * H):, :int(0.3 * W)] = 0; m[int(0.88 * H):, int(0.6 * W):] = 0   # OSD strips
    if bgr is not None:
        hsv = cv2.cvtColor(cv2.GaussianBlur(bgr, (9, 9), 0), cv2.COLOR_BGR2HSV)
        drape = ((hsv[:, :, 0] >= 70) & (hsv[:, :, 0] <= 115) & (hsv[:, :, 1] > 12)).astype(np.uint8)
        k = max(5, int(0.01 * W)); drape = cv2.erode(drape, np.ones((k, k), np.uint8))   # keep a band at drape edges / tool borders
        m[drape > 0] = 0
    return m

class Wide:
    """The wide reference: native frame + SIFT features at 1920 wide (the scale every zoom frame is brought to before matching)."""
    def __init__(self, frame, ww=1920):
        self.f = frame; self.H, self.W = frame.shape[:2]; self.levels = {}
        for lw, nf in ((ww, 10000), (self.W, 30000)):            # 1920 for low magnification, native 4K for zoomed views
            c = cv2.resize(frame, (lw, int(lw * self.H / self.W)), interpolation=cv2.INTER_AREA) if lw != self.W else frame
            g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)
            k, d = cv2.SIFT_create(nfeatures=nf).detectAndCompute(g, _mask(g, c)); self.levels[lw] = (k, d, self.W / lw)
        self.ww = ww; self.k, self.d, self.k_scale = self.levels[ww]

def _reg1(zframe, wide, m, ratio=0.8, roi=None):
    lw = wide.ww if m < 1.6 else wide.W                             # wide level: 1920 near home, native 4K when zoomed
    wk, wd, wks = wide.levels[lw]
    if roi is not None:                                              # only wide features inside the predicted footprint (wide-native px)
        x0, y0, x1, y1 = roi; pts = np.float32([k.pt for k in wk]) * wks
        sel = np.where((pts[:, 0] >= x0) & (pts[:, 0] <= x1) & (pts[:, 1] >= y0) & (pts[:, 1] <= y1))[0]
        if len(sel) < 30: return None
        wk = [wk[i] for i in sel]; wd = wd[sel]
    zw = max(480, int(round(lw / m)))                               # bring the zoom view to that level's pixel scale
    gz = cv2.resize(zframe, (zw, int(zw * zframe.shape[0] / zframe.shape[1])), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(gz, cv2.COLOR_BGR2GRAY); k, d = cv2.SIFT_create(nfeatures=8000).detectAndCompute(g, _mask(g, gz))
    if d is None or len(k) < 20: return None
    mm = cv2.BFMatcher().knnMatch(d, wd, k=2); good = [x for x in mm if len(x) == 2 and x[0].distance < ratio * x[1].distance]
    if len(good) < 15: return None
    pz = np.float32([k[a.queryIdx].pt for a, _ in good]); pw = np.float32([wk[a.trainIdx].pt for a, _ in good]) * wks
    H, inl = cv2.findHomography(pz, pw, cv2.RANSAC, 10.0)
    if H is None or inl is None: return None
    ni = int(inl.sum())
    h, w = g.shape; c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    fp = cv2.perspectiveTransform(c, H).reshape(-1, 2); ctr = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H).reshape(2)
    A = H[:2, :2]; det = np.linalg.det(A)
    if det <= 0: return None                                         # mirrored = a wrong solution
    fpw = (np.linalg.norm(fp[1] - fp[0]) + np.linalg.norm(fp[2] - fp[3])) / 2   # footprint width in wide-native px
    mag = wide.W / fpw; rot = math.degrees(math.atan2(A[1, 0], A[0, 0]))
    # sanity: a near-rectangular footprint (homography of a planar tray), plausible magnification
    sides = [np.linalg.norm(fp[(i + 1) % 4] - fp[i]) for i in range(4)]
    if not (0.6 < mag < 6) or max(sides) / max(1e-6, min(sides)) > 3.5: return None
    # map the zoom frame (any resolution) into wide-native px: zoom px -> resized px -> wide
    Sz = np.diag([zw / zframe.shape[1], zw / zframe.shape[1], 1.0]); Hfull = H @ Sz
    return dict(fp=fp.round(1).tolist(), cx=round(float(ctr[0] / wide.W), 4), cy=round(float(ctr[1] / wide.H), 4), mag=round(float(mag), 3),
                rot=round(float(rot), 1), inliers=ni, H=Hfull.tolist())

def register(zframe, wide, m_hint=None, prior=None):
    """prior = a previous registration (its footprint + 35 % margin bounds where this view can be): matching is restricted to that region,
    which removes the drape-weave ambiguity at high zoom. Without a prior: hinted magnification first, then a ladder, whole wide frame."""
    if prior is not None:
        fp = np.array(prior["fp"]); x0, y0 = fp.min(0); x1, y1 = fp.max(0); mx, my = 0.35 * (x1 - x0), 0.35 * (y1 - y0)
        roi = (x0 - mx, y0 - my, x1 + mx, y1 + my); best = None
        for f in (1.0, 0.8, 1.25, 1.5, 0.67):
            r = _reg1(zframe, wide, prior["mag"] * f, roi=roi)
            if r and (best is None or r["inliers"] > best["inliers"]): best = r
            if best and best["inliers"] >= 80: break
        if best and best["inliers"] >= 20: return best
    tries = ([m_hint] if m_hint else []) + [1.0, 1.6, 2.3, 3.0, 4.0]
    best = None
    for m in tries:
        r = _reg1(zframe, wide, m)
        if r and (best is None or r["inliers"] > best["inliers"]): best = r
        if best and best["inliers"] >= 120: break
    return best if best and best["inliers"] >= 25 else None

def sharp(frame):
    g = cv2.cvtColor(cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)[60:480, 120:840]
    return round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)

def osd(frame):
    try:
        from servo_ocr import pose
        H, W = frame.shape[:2]; c = frame[int(0.86 * H):, :int(0.35 * W)]
        p = pose(cv2.resize(c, (int(c.shape[1] * 1920 / W * 1.5), int(c.shape[0] * 1920 / W * 1.5))))
        return dict(P=p["P"], T=p["T"], Z=p["Z"]) if p else None
    except Exception: return None

def settle(zr, wide, tmax=14.0, need=3):
    """Wait until the registered footprint stops moving and sharpness stops rising (OSD runs ahead of the lens)."""
    t0 = time.time(); last = None; stable = 0; best = None; pose_seen = None; tlast = 0
    while time.time() - t0 < tmax:
        f, tlast = zr.get(newer_than=tlast, timeout=2.0)
        if f is None: continue
        if pose_seen is None: pose_seen = osd(f)
        r = register(f, wide, m_hint=(last or {}).get('mag'), prior=(last or PRIOR[0])); s = sharp(f)
        if r is None: stable = 0; last = None; time.sleep(0.3); continue
        if last is not None:
            dc = math.hypot(r["cx"] - last["cx"], r["cy"] - last["cy"]); dm = abs(r["mag"] - last["mag"]) / last["mag"]; dr = abs(r["rot"] - last["rot"])
            ds = (s - last["s"]) / max(1.0, last["s"])
            stable = stable + 1 if (dc < 0.004 and dm < 0.015 and dr < 0.8 and ds < 0.08) else 0
        r["s"] = s; last = r; best = (f, r)
        if stable >= need: break
        time.sleep(0.25)
    if best: best[1]["pose"] = pose_seen; best[1]["settle_s"] = round(time.time() - t0, 1)
    return best

def home(zr, wide, ref=None):
    """GotoPreset 2, wait for the image to settle, verify magnification ~1 and the view matches the home reference."""
    for attempt in (1, 2):
        goto(2); time.sleep(3.0); b = settle(zr, wide, tmax=16)
        if not b: continue
        r = b[1]; ok = r["mag"] < 1.12 and (ref is None or (abs(r["cx"] - ref["cx"]) < 0.02 and abs(r["cy"] - ref["cy"]) < 0.02))
        log("home", attempt=attempt, ok=ok, reg={k: r[k] for k in ("cx", "cy", "mag", "rot", "inliers")}, pose=r.get("pose"))
        if ok: return r
    return None


# ---------------------------------------------------------------------------------------------------------------------------------
# Control model (measured 2026-10-30, results/zoom_probe_2026-10-30/calib/): the camera hangs near nadir, so in WIDE coordinates
#   tilt slides the view along a direction u that turns with the view's in-plane rotation (u = R(rot) * TILT_DIR0),
#   pan spins the view about a pivot near the home view centre (rotation ~deg per velocity-second),
#   zoom scales the view about a point that is NOT the view centre (the centre drifts as magnification changes).
# The controller therefore never trusts a model blindly: every move is followed by registration into the wide frame and a correction.
CAL = dict(tilt_rate=None, tilt_dir0=(0.0, -1.0), pan_rate=None)

def px(r, wide):  return np.array([r["cx"] * wide.W, r["cy"] * wide.H])

def rot2(a):
    a = math.radians(a); return np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])

def wait_still(zr, tmax=14.0, need=3):
    """Wait until the image stops changing and sharpness stops rising (autofocus done). Returns the newest frame."""
    t0 = time.time(); tl = 0; prev = None; ser = []; f = None
    while time.time() - t0 < tmax:
        g, tl = zr.get(newer_than=tl, timeout=2.0)
        if g is None: continue
        f = g; small = cv2.cvtColor(cv2.resize(f, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
        s = sharp(f); ser.append((s, float(np.abs(small - prev).mean()) if prev is not None else 99.0)); prev = small
        if len(ser) >= need + 1 and all(d < 1.5 for _, d in ser[-need:]) and ser[-1][0] >= 0.9 * max(x for x, _ in ser[-need - 1:]): break
        time.sleep(0.35)
    return f

def observe(zr, tr, tag=""):
    f = wait_still(zr); r = tr.update(f)
    log("observe", tag=tag, reg=(r and {k: r[k] for k in ("cx", "cy", "mag", "rot", "inliers", "how")}), sharp=sharp(f) if f is not None else None)
    return f, r

def move(zr, tr, pan=0.0, tilt=0.0, zoom=0.0, dur=0.4, tag=""):
    pulse(pan=pan, tilt=tilt, zoom=zoom, dur=dur); return observe(zr, tr, tag=f"{tag} pan={pan} tilt={tilt} zoom={zoom} dur={dur}")

def calibrate_rates(zr, tr):
    """Tilt: wide px moved per velocity-second and its direction relative to the view rotation. Pan: degrees of view rotation per v.s."""
    v, d = 0.4, 0.6
    _, a = observe(zr, tr, "cal start"); _, b = move(zr, tr, tilt=v, dur=d, tag="cal tilt+"); _, c = move(zr, tr, tilt=-v, dur=d, tag="cal tilt-")
    dv = px(b, tr.wide) - px(a, tr.wide); n = float(np.linalg.norm(dv))
    CAL["tilt_rate"] = n / (v * d); CAL["tilt_dir0"] = tuple((rot2(-a["rot"]) @ (dv / max(n, 1e-6))).round(4).tolist())
    _, e = move(zr, tr, pan=0.6, dur=1.5, tag="cal pan+"); _, g = move(zr, tr, pan=-0.6, dur=1.5, tag="cal pan-")
    dr = (e["rot"] - c["rot"] + 180) % 360 - 180; CAL["pan_rate"] = dr / (0.6 * 1.5)
    log("calibrated", **CAL); return g

def aim(zr, tr, cur, target_px, tol_px=60, it=16):
    """Bring the view centre onto target_px (wide-native px): pan turns the tilt axis toward the target, tilt slides along it."""
    for k in range(it):
        e = target_px - px(cur, tr.wide); dist = float(np.linalg.norm(e))
        log("aim", k=k, err_px=round(dist, 1), view={kk: cur[kk] for kk in ("cx", "cy", "mag", "rot")})
        if dist <= tol_px: return cur
        u = rot2(cur["rot"]) @ np.array(CAL["tilt_dir0"]); along = float(e @ u); perp = float(e[0] * (-u[1]) + e[1] * u[0])
        if abs(perp) > max(tol_px, 0.35 * abs(along)) and abs(CAL["pan_rate"] or 0) > 0.5:
            ang = math.degrees(math.atan2(perp, along))
            if ang > 90: ang -= 180
            if ang < -90: ang += 180
            v = 0.6; dur = min(3.0, max(0.2, abs(ang) / (abs(CAL["pan_rate"]) * v)))
            _, r = move(zr, tr, pan=math.copysign(v, ang * CAL["pan_rate"]), dur=dur, tag=f"aim turn {ang:.0f}deg")
        else:
            v = 0.4 if abs(along) > 400 else 0.2; dur = min(2.5, max(0.12, abs(along) / (CAL["tilt_rate"] * v)))
            _, r = move(zr, tr, tilt=math.copysign(v, along), dur=dur, tag=f"aim slide {along:.0f}px")
        if r: cur = r
    return cur

def zoom_to(zr, tr, cur, mag_goal, target_px=None, it=20):
    """Continuous zoom pulses, measured magnification after each (the lens lags the motor: never trust a pulse size), re-aim on drift."""
    mag_goal = min(mag_goal, FOCUS_LIMIT)
    for k in range(it):
        m = cur["mag"]; err = mag_goal / m
        log("zoom", k=k, mag=m, goal=mag_goal)
        if 0.94 <= err <= 1.06: break
        d = 1 if err > 1 else -1; dur = 0.08 if abs(err - 1) < 0.25 else 0.15
        _, r = move(zr, tr, zoom=0.1 * d, dur=dur, tag=f"zoom -> {mag_goal:.2f}")
        if r: cur = r
        if target_px is not None and k % 2 == 1: cur = aim(zr, tr, cur, target_px, tol_px=max(40, 0.08 * tr.wide.W / cur["mag"]), it=3)
    return cur

def footprint_fits(cur, bbox, wide, margin=0.06):
    """True when the wide bbox (normalised) lies inside the current footprint with a margin."""
    fp = np.array(cur["fp"], np.float32); poly = cv2.convexHull(fp)
    x0, y0, x1, y1 = bbox["x"] * wide.W, bbox["y"] * wide.H, (bbox["x"] + bbox["w"]) * wide.W, (bbox["y"] + bbox["h"]) * wide.H
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return all(cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in ((x0 - mx, y0 - my), (x1 + mx, y0 - my), (x1 + mx, y1 + my), (x0 - mx, y1 + my)))

def fit_mag(bbox, wide, rot, margin=0.08):
    """Largest magnification whose footprint (W/m x H/m, rotated by rot) still contains the bbox with a margin."""
    bw, bh = bbox["w"] * wide.W * (1 + 2 * margin), bbox["h"] * wide.H * (1 + 2 * margin); a = math.radians(rot)
    need_w = abs(bw * math.cos(a)) + abs(bh * math.sin(a)); need_h = abs(bw * math.sin(a)) + abs(bh * math.cos(a))
    return min(wide.W / need_w, wide.H / need_h)

def frame_island(zr, tr, cur, bbox, grabs=3):
    """Aim at the bbox centre, zoom to the largest magnification that still contains it (<= FOCUS_LIMIT), re-aim, grab sharp frames."""
    t0 = time.time(); tgt = np.array([(bbox["x"] + bbox["w"] / 2) * tr.wide.W, (bbox["y"] + bbox["h"] / 2) * tr.wide.H])
    cur = aim(zr, tr, cur, tgt, tol_px=0.03 * tr.wide.W)
    goal = min(FOCUS_LIMIT, fit_mag(bbox, tr.wide, cur["rot"]))
    cur = zoom_to(zr, tr, cur, goal, target_px=tgt)
    cur = aim(zr, tr, cur, tgt, tol_px=0.02 * tr.wide.W / cur["mag"] + 20, it=6)
    shots = []
    for i in range(grabs):
        f, r = observe(zr, tr, f"frame grab {i}")
        if r: shots.append((f, r))
    log("framed", secs=round(time.time() - t0, 1), mag=cur["mag"], fits=footprint_fits(cur, bbox, tr.wide), goal=round(goal, 2))
    return cur, shots, round(time.time() - t0, 1)

def scan_island(zr, tr, cur, bbox, mag=None, overlap=0.2):
    """Sweep the bbox along its long axis at a fixed magnification near the focus limit: one sharp frame per stop (~20 % overlap)."""
    t0 = time.time(); W, H = tr.wide.W, tr.wide.H; mag = min(FOCUS_LIMIT, mag or FOCUS_LIMIT * 0.9)
    long_is_y = bbox["h"] * H >= bbox["w"] * W
    cx, cy = (bbox["x"] + bbox["w"] / 2) * W, (bbox["y"] + bbox["h"] / 2) * H
    L = (bbox["h"] * H) if long_is_y else (bbox["w"] * W)
    view_along = (H / mag) if long_is_y else (W / mag)               # footprint extent along the long axis (rotation ~0 near home)
    step = view_along * (1 - overlap); n = max(1, int(math.ceil((L - view_along) / step)) + 1)
    starts = [(-L / 2 + view_along / 2) + i * step for i in range(n)]
    stops = [np.array([cx, cy + o]) if long_is_y else np.array([cx + o, cy]) for o in starts]
    log("scan_plan", n=n, mag=round(mag, 2), stops=[s.round(0).tolist() for s in stops], view_along=round(view_along, 1))
    cur = aim(zr, tr, cur, stops[0], tol_px=0.03 * W); cur = zoom_to(zr, tr, cur, mag, target_px=stops[0])
    frames = []
    for i, sp in enumerate(stops):
        cur = aim(zr, tr, cur, sp, tol_px=0.12 * view_along, it=6)
        f, r = observe(zr, tr, f"scan stop {i}")
        if r: frames.append((f, r))
    log("scanned", secs=round(time.time() - t0, 1), n_frames=len(frames))
    return cur, frames, round(time.time() - t0, 1)

def go_home(zr, tr, ref):
    """GotoPreset 2, wait for the image to stop, verify by registration against the home reference; repeat once if off."""
    for attempt in (1, 2):
        goto(2); time.sleep(3.0); f = wait_still(zr, tmax=16); r = register(f, tr.wide)
        ok = bool(r) and r["mag"] < 1.08 and abs(r["cx"] - ref["cx"]) < 0.01 and abs(r["cy"] - ref["cy"]) < 0.01
        log("home", attempt=attempt, ok=ok, reg=(r and {k: r[k] for k in ("cx", "cy", "mag", "rot", "inliers")}), osd=osd(f))
        if r: tr.f, tr.r = f, dict(r, how="direct")
        if ok: return r
    return r

# ---------------------------------------------------------------------------------------------------------------------------------
# Island canvas: every zoom frame is warped back into WIDE geometry at a chosen upscale S, so a framed view, a scan mosaic and the wide
# crops are all read by the same heads on the same geometry (no box de-duplication needed across scan frames).
def canvas_box(bbox, wide, pad=0.06):
    x0 = max(0, int((bbox["x"] - pad * bbox["w"]) * wide.W)); y0 = max(0, int((bbox["y"] - pad * bbox["h"]) * wide.H))
    x1 = min(wide.W, int((bbox["x"] + bbox["w"] * (1 + pad)) * wide.W)); y1 = min(wide.H, int((bbox["y"] + bbox["h"] * (1 + pad)) * wide.H))
    return x0, y0, x1, y1

def warp_to_canvas(zframe, H_zoom_to_wide, box, S):
    """zoom frame -> canvas of the wide box (x0,y0,x1,y1) upscaled by S. Returns (canvas BGR, valid mask)."""
    x0, y0, x1, y1 = box; Wc, Hc = int((x1 - x0) * S), int((y1 - y0) * S)
    T = np.array([[S, 0, -x0 * S], [0, S, -y0 * S], [0, 0, 1.0]]) @ np.array(H_zoom_to_wide)
    img = cv2.warpPerspective(zframe, T, (Wc, Hc), flags=cv2.INTER_CUBIC)
    m = cv2.warpPerspective(np.full(zframe.shape[:2], 255, np.uint8), T, (Wc, Hc), flags=cv2.INTER_NEAREST)
    m = cv2.erode(m, np.ones((9, 9), np.uint8))
    return img, m

def mosaic(frames_regs, box, S):
    """Stitch registered zoom frames into one canvas; where frames overlap keep the locally sharper pixel (per 64 px tile)."""
    x0, y0, x1, y1 = box; Wc, Hc = int((x1 - x0) * S), int((y1 - y0) * S)
    out = np.zeros((Hc, Wc, 3), np.uint8); best = np.full((Hc, Wc), -1.0, np.float32); cover = np.zeros((Hc, Wc), np.uint8)
    for f, r in frames_regs:
        img, m = warp_to_canvas(f, r["H"], box, S)
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32); lap = np.abs(cv2.Laplacian(g, cv2.CV_32F))
        sh = cv2.blur(lap, (64, 64)); take = (m > 0) & (sh > best)
        out[take] = img[take]; best[take] = sh[take]; cover[m > 0] = 255
    return out, cover


# ---------------------------------------------------------------------------------------------------------------------------------
# Chained registration: zoom view k is matched to zoom view k-1 (same camera, similar scale -> strong match), then composed with view k-1's
# map into the wide frame. Re-anchored directly to the wide frame whenever that match is strong (>= ANCHOR_MIN inliers).
ANCHOR_MIN = 120
def _pair(fa, fb, w=1920, ratio=0.78):
    """Homography mapping frame fa (px of fa at full res) -> frame fb (full res). Both from the zoom camera."""
    sa = w / fa.shape[1]; sb = w / fb.shape[1]
    ga = cv2.cvtColor(cv2.resize(fa, (w, int(fa.shape[0] * sa)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(fb, (w, int(fb.shape[0] * sb)), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    s = cv2.SIFT_create(nfeatures=10000); ka, da = s.detectAndCompute(ga, _mask(ga)); kb, db = s.detectAndCompute(gb, _mask(gb))
    if da is None or db is None: return None, 0
    mm = cv2.BFMatcher().knnMatch(da, db, k=2); good = [a for a, b in (x for x in mm if len(x) == 2) if a.distance < ratio * b.distance]
    if len(good) < 20: return None, len(good)
    pa = np.float32([ka[a.queryIdx].pt for a in good]); pb = np.float32([kb[a.trainIdx].pt for a in good])
    H, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 4.0)
    if H is None: return None, 0
    Sa = np.diag([sa, sa, 1.0]); Sb_inv = np.diag([1 / sb, 1 / sb, 1.0])
    return Sb_inv @ H @ Sa, int(inl.sum())

def _from_H(Hfull, zframe, wide, inliers, how):
    h, w = zframe.shape[:2]; c = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    fp = cv2.perspectiveTransform(c, Hfull).reshape(-1, 2); ctr = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), Hfull).reshape(2)
    fpw = (np.linalg.norm(fp[1] - fp[0]) + np.linalg.norm(fp[2] - fp[3])) / 2; A = Hfull[:2, :2] * (w / 1.0)
    rot = math.degrees(math.atan2(Hfull[1, 0] - Hfull[2, 0] * ctr[1], Hfull[0, 0] - Hfull[2, 0] * ctr[0]))
    return dict(fp=fp.round(1).tolist(), cx=round(float(ctr[0] / wide.W), 4), cy=round(float(ctr[1] / wide.H), 4), mag=round(float(wide.W / fpw), 3),
                rot=round(float(rot), 1), inliers=int(inliers), H=np.asarray(Hfull).tolist(), how=how)

class Tracker:
    """Keeps the last zoom frame and its map into the wide frame."""
    def __init__(self, wide): self.wide = wide; self.f = None; self.r = None
    def update(self, f):
        rd = register(f, self.wide, prior=self.r)
        if rd and rd["inliers"] >= ANCHOR_MIN: rd["how"] = "direct"; self.f, self.r = f, rd; return rd
        if self.f is not None:
            Hp, n = _pair(f, self.f)
            if Hp is not None and n >= 40:
                rc = _from_H(np.array(self.r["H"]) @ Hp, f, self.wide, n, "chained")
                if 0.6 < rc["mag"] < 6: self.f, self.r = f, rc; return rc
        if rd: rd["how"] = "direct-weak"; self.f, self.r = f, rd; return rd
        return None
