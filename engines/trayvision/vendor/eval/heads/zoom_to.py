"""zoom_to.py v2 — "zoom to this hinge" on the .129 PTZ: FEED-FORWARD aim while wide, one zoom burst, then 1-2 fine corrections (H140 v2, 2026-10-31). .102 is only read, never commanded.
Why v2 (v1 = zoom_to.py.bak, 0/6 at 3x, 32 s): pan and tilt are not polar about one pivot. A gimbal model (zoom_rig.json, fit offline on 70 logged registrations; pan axis ~10 deg off the tray normal) says a target just
right of home needs ~+45 deg pan, which v1 reached by accident. Registration between zoom pulses failed because AF blurs the frame for ~2 s, not because of the priors: so no registration until AF is back.
A short zoom pulse (0.08-0.15 s, v0.1) is one x1.34 step; a single hold of 1.6 s gives ~3x in one command, which is what v2 sends. Zoom scales about the fixed point zoom_rig.json:zoom_fp, which is not the frame centre, so the aim anchors the target at the pixel that lands centred.
Usage:
  python3 zoom_to.py go X Y --out <dir> [--stay]     one look at wide-4K pixel (X, Y); camera commands
  python3 zoom_to.py go X Y --dry-run                plan only: branch, pulses, predicted footprint. No network.
  python3 zoom_to.py sim --out <dir>                 closed-loop simulation on the logged wide frame. No network.
  python3 zoom_to.py lag <out>                       measure command-to-frame lag on both streams; camera commands
  (v1 gain sweep: zoom_to.py.bak gain <out>)
Keep ptz_keeper.py OFF while commands run and restart it afterwards (.129 drives itself to Z015 ~32 s after the last command)."""
import argparse, cv2, json, math, numpy as np, os, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from servo import Reader, pulse, goto, stop, RTSP
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp|fflags;nobuffer|flags;low_delay|max_delay;0|reorder_queue_size;0|probesize;32768|analyzeduration;0"     # after the import: servo sets this var too
WIDE_URL = "rtsp://192.168.1.102:554/media/live/1/1"; SUB_URL = RTSP.replace("/1/1", "/1/2")     # /1/2 documented in SMOKETEST_LOG; 704x576 on the .102 twin (DEPLOY_LOG); not yet opened on .129
RIG = json.load(open(os.path.join(HERE, "zoom_rig.json"))); G = np.array(RIG["g"]); FP = np.array(RIG["zoom_fp"], float)
MAG_OK = (2.5, 3.5)     # spec floor; 3.3-3.4x frames were sharp in H58, blur starts ~4x
LOG = [None]
W4, H4 = 3840, 2160; C4 = np.array([W4 / 2, H4 / 2])
class Clock:
    now = staticmethod(time.time); sleep = staticmethod(time.sleep)
CLK = Clock()
def log(step, **kw):
    d = dict(wall=round(CLK.now(), 2), step=step, **kw); print(json.dumps(d), flush=True)
    if LOG[0]: LOG[0].write(json.dumps(d) + "\n"); LOG[0].flush()
    return d

def grab_wide():
    p = tempfile.mktemp(suffix=".png")
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-rtsp_transport", "tcp", "-i", WIDE_URL, "-frames:v", "1", p], check=True)
    f = cv2.imread(p); os.remove(p); return f

def tray_mask(f):
    """255 = usable for matching. Drape hull only (no carpet), OSD strips out, ArUco sheet out."""
    H, W = f.shape[:2]; s = cv2.resize(f, (960, 540), interpolation=cv2.INTER_AREA); hsv = cv2.cvtColor(s, cv2.COLOR_BGR2HSV)
    d = (~((hsv[..., 0] < 35) & (hsv[..., 1] > 40))).astype(np.uint8) * 255    # not carpet (brown/orange): v1's drape-hue test kept 2 % of the pale 10-31 drape. Gold tools sit inside the hull either way
    d = cv2.morphologyEx(cv2.morphologyEx(d, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)), cv2.MORPH_OPEN, np.ones((15, 15), np.uint8)); n, lab, st, _ = cv2.connectedComponentsWithStats(d)
    m = np.zeros((540, 960), np.uint8)
    if n > 1:
        i = 1 + int(np.argmax(st[1:, 4])); c, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.fillPoly(m, [cv2.convexHull(max(c, key=cv2.contourArea))], 255)
    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
    a = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)).detectMarkers(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY))
    for q in (a[0] or []):                 # the marker's paper sheet: marker quad grown 1.6x about its centre
        q = q.reshape(-1, 2) * W / 960; c = q.mean(0); cv2.fillPoly(m, [np.int32(c + 1.6 * (q - c))], 0)
    m[:int(.07 * H), :int(.2 * W)] = 0; m[int(.88 * H):, int(.6 * W):] = 0
    return m

def zoom_mask(g):
    h, w = g.shape; m = np.full(g.shape, 255, np.uint8)
    m[:int(.07 * h), :int(.2 * w)] = 0; m[int(.88 * h):, :int(.3 * w)] = 0; m[int(.88 * h):, int(.6 * w):] = 0; return m

class Wide:
    def __init__(self, f): self.f = f; self.H, self.W = f.shape[:2]; self.m = tray_mask(f); self.sift_lo = cv2.SIFT_create(contrastThreshold=0.02); self.sift_hi = cv2.SIFT_create(nfeatures=12000, contrastThreshold=0.02)

def register(z, wide, prior):
    """z->wide homography. prior gives the expected footprint (polygon in wide px) and magnification; only that part of the wide frame is searched."""
    m = prior["mag"]; fp = np.array(prior["fp"]); pad = prior.get("pad", 0.3) * max(np.ptp(fp[:, 0]), np.ptp(fp[:, 1]))
    x0, y0 = np.maximum((fp.min(0) - pad).astype(int), 0); x1, y1 = (fp.max(0) + pad).astype(int); x1 = min(x1, wide.W); y1 = min(y1, wide.H)
    s = 0.5 if m < 1.5 or "H" in prior else 1.0                     # working scale; at native scale the drape weave wins (348 inliers, 680 px off, logged z03)
    crop = wide.f[y0:y1, x0:x1]; mk = wide.m[y0:y1, x0:x1]
    if s != 1.0: crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_AREA); mk = cv2.resize(mk, (crop.shape[1], crop.shape[0]), interpolation=cv2.INTER_NEAREST)
    gw = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY); sift = wide.sift_lo if s != 1.0 else wide.sift_hi; kw, dw = sift.detectAndCompute(gw, mk)
    zs = s * wide.W / (z.shape[1] * m)                               # zoom frame -> wide working scale
    gz = cv2.cvtColor(cv2.resize(z, None, fx=zs, fy=zs, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    kz, dz = sift.detectAndCompute(gz, zoom_mask(gz))
    if dw is None or dz is None or len(kw) < 12 or len(kz) < 12: return None
    good = [a for a, b in (x for x in cv2.BFMatcher().knnMatch(dz, dw, k=2) if len(x) == 2) if a.distance < 0.82 * b.distance]
    if len(good) < 12: return None
    pz = np.float32([kz[g.queryIdx].pt for g in good]) / zs
    pw = np.float32([kw[g.trainIdx].pt for g in good]) / s + (x0, y0)
    if "H" in prior:                                                # guided: a match must land near where the gimbal model says that pixel looks, so repeated weave cannot vote
        P = np.asarray(prior["H"]); q = np.c_[pz * W4 / z.shape[1], np.ones(len(pz))] @ P.T; q = q[:, :2] / q[:, 2:]
        keep = np.hypot(*(q - pw).T) < prior.get("guide", 200.0); pz = pz[keep]; pw = pw[keep]
        if len(pz) < 12: return None
    H, inl = cv2.findHomography(pz, pw, cv2.USAC_MAGSAC, 10.0, maxIters=5000)
    if H is None or inl is None or int(inl.sum()) < 12: return None
    h, w = z.shape[:2]; c = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    if np.linalg.det(H[:2, :2]) <= 0: return None
    sides = [np.linalg.norm(c[(i + 1) % 4] - c[i]) for i in range(4)]; mag = float(wide.W / ((sides[0] + sides[2]) / 2))
    aspect = ((sides[0] + sides[2]) / 2) / ((sides[1] + sides[3]) / 2)
    if not (0.7 < mag < 5) or max(sides) / min(sides) > 2.2 or not 1.1 < aspect < 2.6: return None
    if not 0.55 < mag / m < 1.8: return None
    ctr = cv2.perspectiveTransform(np.float32([[[w / 2, h / 2]]]), H).reshape(2)
    A = H[:2, :2] / H[2, 2]
    return dict(H=H, fp=c.tolist(), mag=round(mag, 3), cx=float(ctr[0]), cy=float(ctr[1]), rot=round(math.degrees(math.atan2(A[1, 0], A[0, 0])), 1), inl=int(inl.sum()))

def home_prior(wide):
    W, H = wide.W, wide.H; return dict(mag=1.0, fp=[[0, 0], [W, 0], [W, H], [0, H]], pad=0.0)

def to_zoom(r, x, y):
    return cv2.perspectiveTransform(np.float32([[[x, y]]]), np.linalg.inv(r["H"])).reshape(2)

def err_of(r, t, z):
    h, w = z.shape[:2]; p = to_zoom(r, *t); d = (p - (w / 2, h / 2)) / (w, h); return float(np.hypot(*d)), p

def refine(z, wide, r, t, half=110):
    """NCC of the wide patch around t, warped into zoom px by H, inside the zoom frame: the local position of the target, free of homography error."""
    H = r["H"]; p = to_zoom(r, *t); hz = int(half * r["mag"] * z.shape[1] / wide.W); sr = int(.09 * z.shape[1])
    T = np.array([[1, 0, -(p[0] - hz)], [0, 1, -(p[1] - hz)], [0, 0, 1.]])
    patch = cv2.warpPerspective(wide.f, T @ np.linalg.inv(H), (2 * hz, 2 * hz), flags=cv2.INTER_LINEAR)
    x0, y0 = max(0, int(p[0] - hz - sr)), max(0, int(p[1] - hz - sr)); x1, y1 = min(z.shape[1], int(p[0] + hz + sr)), min(z.shape[0], int(p[1] + hz + sr))
    a = cv2.cvtColor(z[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY); b = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    if a.shape[0] <= b.shape[0] or a.shape[1] <= b.shape[1]: return None
    q = 4; res = cv2.matchTemplate(cv2.resize(a, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA), cv2.resize(b, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA), cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res); return dict(ncc=round(float(mx), 3), x=x0 + q * loc[0] + hz, y=y0 + q * loc[1] + hz)

def sharp(z, frac=0.3):
    h, w = z.shape[:2]; c = z[int(h / 2 - frac * h):int(h / 2 + frac * h), int(w / 2 - frac * w):int(w / 2 + frac * w)]
    g = cv2.cvtColor(cv2.resize(c, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY); return round(float(cv2.Laplacian(g, cv2.CV_64F).var()), 1)

# ---- gimbal model (fit: results/h140_zoom_spot_2026-10-31/v2/fit_rig.py). z px -> wide px at pan th, tilt ta (deg, model zero, home = zoom_rig.json:home), zoom gz relative to home
def rotv(v): return cv2.Rodrigues(np.asarray(v, float))[0]
def rig_H(th, ta, gz=1.0, g=None, fp=None):
    g = G if g is None else g; fp = FP if fp is None else fp; Cx, Cy, h, f = g[:4]
    pa = np.array([math.sin(g[7]) * math.cos(g[8]), math.sin(g[7]) * math.sin(g[8]), math.cos(g[7])]); tx = np.array([math.cos(g[9]) * math.cos(g[10]), math.cos(g[9]) * math.sin(g[10]), math.sin(g[9])])
    R = rotv(pa * math.radians(th)) @ rotv(tx * math.radians(ta)) @ rotv(g[4:7])
    Z = np.array([[1 / gz, 0, fp[0] * (1 - 1 / gz)], [0, 1 / gz, fp[1] * (1 - 1 / gz)], [0, 0, 1.]])
    K = np.array([[1 / f, 0, -W4 / 2 / f], [0, 1 / f, -H4 / 2 / f], [0, 0, 1.]])
    return np.array([[h, 0, Cx], [0, h, Cy], [0, 0, 1.]]) @ R @ K @ Z
def pj(H, p):
    q = H @ np.array([p[0], p[1], 1.]); return q[:2] / q[2]
def rot_of(H):
    A = H[:2, :2] / H[2, 2]; return math.degrees(math.atan2(A[1, 0], A[0, 0]))
def wrap(a): return (a + 180) % 360 - 180
def aim_solve(t, px, seed, gz=1.0):
    """(pan, tilt) that puts wide point t on pixel px, Newton from seed. None if unreachable: the view centre cannot reach a disc around the pan axis."""
    x = np.array(seed, float)
    for _ in range(40):
        e = pj(rig_H(x[0], x[1], gz), px) - t
        if np.hypot(*e) < .5: return x
        J = np.column_stack([(pj(rig_H(x[0] + .05, x[1], gz), px) - pj(rig_H(x[0] - .05, x[1], gz), px)) / .1, (pj(rig_H(x[0], x[1] + .05, gz), px) - pj(rig_H(x[0], x[1] - .05, gz), px)) / .1])
        try: d = np.linalg.solve(J.T @ J + 1e-3 * np.eye(2), J.T @ -e)
        except np.linalg.LinAlgError: return None
        x += np.clip(d, -15, 15)
    return None
def branches(t, px, gz=1.0):
    out = []
    for th in range(-180, 180, 30):
        for ta in (-5, 5):
            x = aim_solve(t, px, (th, ta), gz)
            if x is None or not RIG["tilt_min_stop"] <= x[1] < 20: continue      # tilt hits a hard stop at model -3.6 (5 live looks pinned there)
            x[0] = wrap(x[0])
            if not any(abs(wrap(x[0] - o[0])) < .5 and abs(x[1] - o[1]) < .5 for o in out): out.append(x)
    return out
def pose_of(r, seed, gz=1.0):
    """Measured (pan, tilt): Gauss-Newton on centre + rot, same weights as the fit, so it stays defined where centre alone is ill-conditioned."""
    x = np.array(seed, float); y = np.array([r["cx"], r["cy"]])
    def res(v):
        H = rig_H(v[0], v[1], gz); return np.r_[(pj(H, C4) - y) / 12, wrap(rot_of(H) - r["rot"]) / 1.5]
    for _ in range(12):
        e = res(x); J = np.column_stack([(res(x + (.05, 0)) - res(x - (.05, 0))) / .1, (res(x + (0, .05)) - res(x - (0, .05))) / .1])
        d = np.linalg.solve(J.T @ J + 1e-3 * np.eye(2), J.T @ -e); x += np.clip(d, -10, 10)
        if np.abs(d).max() < .02: break
    return x
def footprint(p, gz):
    H = rig_H(p[0], p[1], gz); return [pj(H, c).tolist() for c in ((0, 0), (W4, 0), (W4, H4), (0, H4))]
# ---- pulse tables, measured 2026-10-30/31 (v2/pulses.json), (dur s, deg). Velocity is steeply nonlinear and every row has an intercept (Stop latency + ramp): interpolate, never scale.
PAN = {.2: [(.5, .55), (.99, .72)], .4: [(.2, 1.5), (.33, 2.7), (.5, 4.16), (.77, 5.55), (1.34, 9.44)], .6: [(.6, 16), (1.09, 22), (1.22, 23.5), (1.5, 28), (2.14, 35), (2.82, 44), (3.0, 45)], .7: [(.8, 31), (1.1, 40), (1.31, 47), (1.44, 49.6), (2.5, 68)], -.7: [(.92, 39.5), (2.0, 62.3), (2.15, 65.5), (2.8, 72)]}      # v >= 0.7 saturates (v0.85 and v1.0 live: 32 deg at 0.6 s, 44 at 1.2 s)
TILT = {.1: [(.3, .16), (.6, .29)], .2: [(.23, .3), (.35, .6), (.49, .78), (.84, 1.0)], .4: [(.08, 2.0), (.23, 2.8), (.3, 3.8), (.46, 4.75), (.6, 5.6), (1.24, 9.1)]}
TILT_Z = {.2: [(.25, .6), (.6, .8)], .4: [(.53, 2.4), (.81, 3.2), (1.25, 5.0)]}       # at 2.2-3.4x; v0.2 scatters 0-87 wide px per pulse
PAN_Z = {.4: [(.3, .5), (1.2, 4.0)]}                                                 # at >2x: GUESS, no short pan logged when zoomed; v0.6 gave ~10 deg/s
def inv(tab, a):
    d = [p[0] for p in tab]; y = [p[1] for p in tab]
    if a <= y[0]: return d[0]
    if a >= y[-1]: return d[-1] + (a - y[-1]) * (d[-1] - d[-2]) / max(y[-1] - y[-2], .05)
    return float(np.interp(a, y, d))
def pan_cmd(deg, mag):
    a = abs(deg)
    if a < .25: return None
    if mag > 1.5: v = .4; d = min(inv(PAN_Z[.4], a), 2.0)
    elif a <= .72: v, d = .2, inv(PAN[.2], a)
    elif a <= 12: v, d = .4, inv(PAN[.4], a)
    elif a <= 31: v, d = .6, inv(PAN[.6], a)
    else: v, d = .7, inv(PAN[math.copysign(.7, deg)], a)
    return math.copysign(v, deg), round(d, 3)
def tilt_cmd(deg, mag):
    a = abs(deg)
    if mag > 1.5:
        if a < .3: return None
        v = .2 if a < 1.2 else .4; return math.copysign(v, deg), round(min(inv(TILT_Z[v], a), 1.5), 3)
    if a < .08: return None
    if a <= .29: v, d = .1, inv(TILT[.1], a)
    elif a <= 1.0: v, d = .2, inv(TILT[.2], a)
    elif a < 2.0: v, d = .2, min(.84 + (a - 1) / .6, 1.5)
    else: v, d = .4, inv(TILT[.4], a * (1.3 if deg > 0 else 1.0))     # live 10-31: tilt + undershot by ~1.3 deg on 6 of 6 looks, tilt - did not
    return math.copysign(v, deg), round(d, 3)

class Cam:
    """The real camera. Control frames come from the substream when it opens (fallback main); final frames always from the 4K main stream."""
    def __init__(self, sub=True):
        self.main = Reader(); self.ctrl = None; self.lag = RIG["lag_main"]
        if sub:
            try:
                r = Reader(SUB_URL)
                if r.f is not None: self.ctrl = r; self.lag = RIG["lag_ctrl"]
                else: r.close()
            except Exception as e: log("sub failed", e=str(e))
        self.ctrl = self.ctrl or self.main; log("streams", ctrl="sub" if self.ctrl is not self.main else "main", size=None if self.ctrl.f is None else self.ctrl.f.shape[:2], lag=self.lag)
    def pulse(self, **k): pulse(**k); return CLK.now()
    def stop(self): stop()
    def home(self): goto(2)
    def fresh(self, main=False, newer=0.0, timeout=1.5): return (self.main if main else self.ctrl).get(newer_than=newer, timeout=timeout)
    def close(self):
        self.main.close()
        if self.ctrl is not self.main: self.ctrl.close()

def view(f):
    """Substream is 704x576 non-square: back to 16:9 so register's scale and aspect logic hold."""
    h, w = f.shape[:2]; return f if abs(w / h - 16 / 9) < .02 else cv2.resize(f, (int(h * 16 / 9), h), interpolation=cv2.INTER_LINEAR)
def settle(cam, t_stop, main=False, tmax=None):
    """Newest frame after a move. Earlier than t_stop + lag a still frame proves nothing: the gap between the pan and tilt bursts also looks still (bit the first sim run)."""
    lag = (RIG["lag_main"] if main else cam.lag) + .1; tmax = tmax or lag + 1.5; tl = 0; prev = None; f = None
    while True:
        g, tl = cam.fresh(main, newer=tl, timeout=.6)
        if g is not None and tl > t_stop:
            f = g; s = cv2.cvtColor(cv2.resize(f, (240, 135), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY).astype(np.float32)
            if prev is not None:
                if float(np.abs(s - prev).mean()) < .7 and CLK.now() - t_stop >= lag: return view(f)
            prev = s
        if CLK.now() - t_stop > tmax: return None if f is None else view(f)

def wait_af(cam, tmin=1.5, tmax=6.0, thr=300.0):
    """After zoom AF takes 2.5-3.7 s from Stop (live: laplacian 5-30 until then, then >1000 within one 0.4 s step). Read on the 4K stream, because a view reads as settled long before it is sharp."""
    t0 = CLK.now(); tl = 0
    while CLK.now() - t0 < tmax:
        f, tl = cam.fresh(main=True, newer=tl, timeout=.6)
        if f is not None and CLK.now() - t0 > tmin and sharp(view(f)) >= thr: return round(CLK.now() - t0, 2)
    return round(CLK.now() - t0, 2)

def prior_at(p, gz, pad=.3, guide=200.0): return dict(mag=.957 * gz, fp=footprint(p, gz), pad=pad, H=rig_H(p[0], p[1], gz), guide=guide)
def locate(f, wide, p, gz):
    """Registration gated by the model: thin fits on the zoomed drape can be false (26 inliers put a view 700 px off in the sim)."""
    c = pj(rig_H(p[0], p[1], gz), C4)
    for pad, gd in ((.3, 200.), (.8, 450.)):
        r = register(f, wide, prior_at(p, gz, pad, gd))
        if r and r["inl"] >= 20 and math.hypot(r["cx"] - c[0], r["cy"] - c[1]) < 350: return r
    return None
def anchor(gz, goal):
    """Pixel where the target must sit at relative zoom gz so that it lands at the frame centre at goal: zoom scales about FP."""
    return FP + (C4 - FP) / (goal / gz)
def miss(r, t, z, gz, goal):
    """Target's error against the anchor, as a fraction of the frame at the goal zoom (metric of the 5 % spec)."""
    p = to_zoom(r, *t) * W4 / z.shape[1]; d = (p - anchor(gz, goal)) * (goal / gz) / (W4, H4); return float(np.hypot(*d)), p

def send(cam, dp, mag):
    """Pan burst, then tilt burst; the model says order does not matter. Returns the Stop time of the last one, or None if nothing to send."""
    a = pan_cmd(dp[0], mag); b = tilt_cmd(dp[1], mag); t = None
    if a: t = cam.pulse(pan=a[0], dur=a[1])
    if b: t = cam.pulse(tilt=b[0], dur=b[1])
    return t, a, b

def plan(t, p0=None):
    p0 = np.array(RIG["home"] if p0 is None else p0, float); goal = RIG["zoom_goal"]; px = anchor(1.0, goal); bs = branches(np.array(t, float), px)
    if not bs: return None
    def cost(b):                                                     # seconds of motion, then stay inside the tilt range ever seen
        d = b - p0; a = pan_cmd(d[0], 1.0); c = tilt_cmd(d[1], 1.0)
        return (a[1] if a else 0) + (c[1] if c else 0)
    return sorted(bs, key=cost)

def zoom_to(cam, wide, tx, ty, home=None, tol=.05, budget=15.0):
    """Stage 1 feed-forward at 1x; stage 2 up to 2 corrections at 1x; stage 3 zoom burst, no reads until AF is back; stage 4 up to 2 fine corrections; stage 5 final 4K frame."""
    t0 = CLK.now(); t = np.array([float(tx), float(ty)]); el = lambda: round(CLK.now() - t0, 2); res = dict(target=[tx, ty], ok=False, reason=None, stages={}); moves = 0
    goal = RIG["zoom_goal"]; p = pose_of(home, RIG["home"]) if home else np.array(RIG["home"], float); bs = plan(t, p)
    if not bs: res["reason"] = "unreachable"; res["seconds"] = el(); log("done", **res); return res
    want = bs[0]; ts, a, b = send(cam, want - p, 1.0); moves += 1; log("ff", t=el(), pose=p.round(2).tolist(), want=want.round(2).tolist(), pan=a, tilt=b, branches=[x.round(1).tolist() for x in bs]); res["stages"]["ff"] = el(); p = want; budget += max(0, el() - 3)      # a long pan must not eat the correction that pays for it
    for k in range(3):                                               # 1x: registration is easy here and pulses have authority, so all accuracy is bought now
        z = settle(cam, ts) if ts else cam.fresh()[0]; ts = None; r = locate(z, wide, p, 1.0) if z is not None else None
        if r is None: log("lost 1x", k=k, t=el()); break
        p = pose_of(r, p); e, _ = miss(r, t, z, 1.0, goal); log("aim", k=k, t=el(), err=round(e, 3), pose=p.round(2).tolist(), c=[round(r["cx"]), round(r["cy"])], rot=r["rot"], inl=r["inl"])
        if e < .9 * tol or el() > .5 * budget or k == 2: break
        w = aim_solve(t, anchor(1.0, goal), p)
        if w is None: res["reason"] = "unreachable near pan axis"; break
        ts, a, b = send(cam, w - p, 1.0); moves += 1; log("correct", k=k, t=el(), d=(w - p).round(2).tolist(), pan=a, tilt=b)
        if ts is None: break
        p = w
    res["stages"]["aim"] = el()
    if res["reason"] is None:                                        # one burst: pulses count, registration between them would only see AF blur
        ts = cam.pulse(zoom=.1, dur=RIG["zoom_hold_s"]); moves += 1; gz = goal; log("zoom", t=el()); res["af_s"] = wait_af(cam); res["stages"]["zoom"] = el()
        for k in range(3):                                           # read the real zoom and aim on the 4K stream: it is settled, lag no longer matters
            z, _ = cam.fresh(main=True); z = view(z); r = locate(z, wide, p, gz)
            if r is None:
                log("lost zoomed", k=k, t=el()); CLK.sleep(.4); continue
            gz = r["mag"] / .957; p = pose_of(r, p, gz); e, _ = miss(r, t, z, gz, gz); log("zoomed", k=k, t=el(), mag=r["mag"], err=round(e, 3), rot=r["rot"], inl=r["inl"])
            if r["mag"] < MAG_OK[0] and el() < budget: ts = cam.pulse(zoom=.1, dur=.1); moves += 1; gz *= RIG["zoom_step"]; wait_af(cam); continue
            if r["mag"] > MAG_OK[1]: ts = cam.pulse(zoom=-.1, dur=.1); moves += 1; gz /= RIG["zoom_step"]; wait_af(cam); continue
            if e < tol * .8 or el() > budget - 2.5 or k == 2: break
            w = aim_solve(t, C4, p, gz)
            if w is None: break
            ts, a, b = send(cam, w - p, r["mag"]); moves += 1; log("fine", k=k, t=el(), d=(w - p).round(2).tolist(), pan=a, tilt=b)
            if ts is None: break
            p = w; settle(cam, ts, main=True); wait_af(cam, tmin=.5, tmax=3.0)
        res["stages"]["fine"] = el(); tl = 0; best = None                # final: sharpest of a few fresh 4K frames, centring measured on that frame
        for _ in range(3):
            f, tl = cam.fresh(main=True, newer=tl)
            if f is not None:
                s = sharp(view(f))
                if best is None or s > best[0]: best = (s, view(f))
        s, z = best; r2 = locate(z, wide, p, gz); res.update(sharp=s, _frame=z)
        if r2 is None: res["reason"] = "lost at final"
        else:
            e, pp = err_of(r2, t, z); rf = refine(z, wide, r2, t); er = e; ph = pp
            if rf and rf["ncc"] > .5: ph = np.array([rf["x"], rf["y"]]); er = float(np.hypot((ph[0] - z.shape[1] / 2) / z.shape[1], (ph[1] - z.shape[0] / 2) / z.shape[0]))
            g = er <= tol and s >= 200 and r2["mag"] >= MAG_OK[0]
            res.update(ok=bool(g), reason=None if g else ("off centre" if er > tol else "low zoom" if r2["mag"] < MAG_OK[0] else "not sharp"), err=round(er, 4), err_h=round(e, 4), ncc=rf and rf["ncc"], mag=r2["mag"], rot=r2["rot"], inl=r2["inl"], H=r2["H"].tolist(), target_zoom_px=[round(float(x)) for x in ph])
    res["seconds"] = el(); res["moves"] = moves; cam.stop(); log("done", **{k: v for k, v in res.items() if k not in ("H", "_frame")}); return res

def wait_home(cam, wide, tmax=12):
    """GotoPreset 2, verified on the image: not trusted until registration reads ~1x and stops moving."""
    t0 = CLK.now(); cam.home(); CLK.sleep(2.0); last = None; p = home_prior(wide)
    while CLK.now() - t0 < tmax:
        z = settle(cam, CLK.now() - cam.lag + .15, tmax=1.5); r = register(z, wide, p) if z is not None else None
        if r:
            log("home?", mag=r["mag"], cx=round(r["cx"]), cy=round(r["cy"]), rot=r["rot"], inl=r["inl"])
            if last and r["mag"] < 1.1 and math.hypot(r["cx"] - last["cx"], r["cy"] - last["cy"]) < 15: return r
            last = r
    return None

def measure_lag(out, n=4):
    """Command-to-first-changed-frame on each stream. Small tilt out and back at home."""
    os.makedirs(out, exist_ok=True); LOG[0] = open(f"{out}/lag.log", "a"); cam = Cam(); rows = []
    for rd, name in ((cam.ctrl, "ctrl"), (cam.main, "main")):
        for i in range(n):
            f0, tl = rd.get(); s0 = cv2.resize(cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY), (240, 135)).astype(np.float32); time.sleep(.8)
            v = .4 if i % 2 == 0 else -.4; t0 = time.time(); pulse(tilt=v, dur=.15); t1 = None
            while time.time() - t0 < 4:
                f, tl = rd.get(newer_than=tl, timeout=.5)
                if f is None: continue
                if np.abs(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (240, 135)).astype(np.float32) - s0).mean() > 2: t1 = time.time(); break
            rows.append(dict(stream=name, first_change_s=t1 and round(t1 - t0, 3))); log("lag", **rows[-1]); time.sleep(1.5)
    json.dump(rows, open(f"{out}/lag.json", "w")); cam.close(); return rows

# ---- simulator: no network. Truth = a gimbal fitted on 3/4 of the records with perturbed fixed point and pulse noise, so the controller is not inverting its own model.
class SimCam:
    def __init__(self, wide_f, seed=0, lag=1.0, truth_g=None, sub=True, stick=.0):
        self.f = wide_f; self.rs = np.random.default_rng(seed); self.t = 1000.0; self.lag = lag; self.main_lag = lag + .4; self.hist = []; self.g = np.array(G if truth_g is None else truth_g); self.sub = sub
        self.fp = FP + self.rs.normal(0, 15, 2); self.stepz = RIG["zoom_step"] * self.rs.normal(1, .02); self.p = np.array(RIG["home"], float); self.gz = 1.0; self.last_zoom = -99.0; self.stick = stick; self.home(); self.t += 3; self.push(); self.sent = []
    def now(self): return self.t
    def sleep(self, s): self.t += s
    def push(self): self.hist.append((self.t, self.p.copy(), self.gz, self.last_zoom))
    def pulse(self, pan=0.0, tilt=0.0, zoom=0.0, dur=.3):
        self.t += .2 + dur + .2; self.sent.append(dict(pan=pan, tilt=tilt, zoom=zoom, dur=dur))
        if pan:
            tab = (PAN_Z if self.gz > 1.5 else PAN).get(round(abs(pan), 1)); y = float(np.interp(dur, *zip(*tab))) if dur <= tab[-1][0] else tab[-1][1] + (dur - tab[-1][0]) * (tab[-1][1] - tab[-2][1]) / (tab[-1][0] - tab[-2][0])
            if tab is PAN[.6] and dur < 1.22: y = 10 + 11.5 * dur
            self.p[0] += math.copysign(y, pan) * self.rs.normal(1, .04)
        if tilt:
            tab = (TILT_Z if self.gz > 1.5 else TILT).get(round(abs(tilt), 1)); y = float(np.interp(dur, *zip(*tab))) if dur <= tab[-1][0] else tab[-1][1] + (dur - tab[-1][0]) * (tab[-1][1] - tab[-2][1]) / (tab[-1][0] - tab[-2][0])
            if self.gz > 1.5 and abs(tilt) < .3 and self.rs.random() < .3: y = 0
            self.p[1] += math.copysign(y, tilt) * self.rs.normal(1, .08)
        if zoom: self.gz *= self.stepz ** math.copysign(1, zoom); self.last_zoom = self.t
        self.push(); return self.t
    def stop(self): self.t += .2
    def home(self): self.p = np.array(RIG["home"], float) + self.rs.normal(0, .12, 2); self.gz = 1.0; self.t += .5; self.push()
    def frame(self, main):
        tv = self.t - (self.main_lag if main else self.lag); st = self.hist[0]
        for h in self.hist:
            if h[0] <= tv: st = h
        H = rig_H(st[1][0], st[1][1], st[2], self.g, self.fp)
        out = (W4, H4) if main else (1024, 576); S = np.diag([out[0] / W4, out[1] / H4, 1.]); z = cv2.warpPerspective(self.f, S @ np.linalg.inv(H), out, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        ab = tv - st[3]
        if 0 <= ab < 2.0: z = cv2.GaussianBlur(z, (0, 0), (9 if main else 3) * (1 - ab / 2.2))
        return z
    def fresh(self, main=False, newer=0.0, timeout=1.5):
        self.t += .1; c0 = time.perf_counter(); z = self.frame(main); self.t += .01; return z, self.t
    def close(self): pass

def timed(fn):
    """Sim clock: add the real CPU time of registration, the only thing that is not simulated."""
    def w(*a, **k):
        c0 = time.perf_counter(); out = fn(*a, **k)
        if isinstance(CLK.now.__self__ if hasattr(CLK.now, "__self__") else None, SimCam): CLK.now.__self__.t += time.perf_counter() - c0
        return out
    return w

def sim(out, n_seeds=3, lag=1.0, truth=None):
    global register
    os.makedirs(out, exist_ok=True); LOG[0] = open(f"{out}/sim.log", "w"); B = os.path.join(HERE, "results/h140_zoom_spot_2026-10-31"); wf = cv2.imread(B + "/wide_ref.jpg"); wide = Wide(wf); register = timed(register)
    tg = np.array(json.load(open(truth))["g"]) if truth else None
    hinges = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in json.load(open(B + "/base/hinges_wide.json"))]
    far = [(1500, 1250), (2500, 1300), (2600, 800), (1250, 800), (2000, 300), (1100, 1200)]; rows = []
    for seed in range(n_seeds):
        for t in hinges + far:
            cam = SimCam(wf, seed=seed * 100 + int(t[0]), lag=lag, truth_g=tg); CLK.now = cam.now; CLK.sleep = cam.sleep
            h = register(view(cam.fresh()[0]), wide, home_prior(wide)); r = zoom_to(cam, wide, t[0], t[1], home=h); r.pop("_frame", None); r.pop("H", None); r["seed"] = seed; rows.append(r)
            print(round(t[0]), round(t[1]), r.get("ok"), r.get("reason"), "s", r.get("seconds"), "mag", r.get("mag"), "err", r.get("err"), "rot", r.get("rot"), "moves", r.get("moves"), flush=True)
    json.dump(rows, open(f"{out}/sim_results.json", "w"), indent=0); ok = [r for r in rows if r.get("ok")]
    print(f"OK {len(ok)}/{len(rows)}; time median {np.median([r['seconds'] for r in rows]):.1f}, max {max(r['seconds'] for r in rows):.1f}; err of ok median {np.median([r['err'] for r in ok]) if ok else None}"); return rows

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("cmd"); a.add_argument("xy", nargs="*"); a.add_argument("--out", default="."); a.add_argument("--stay", action="store_true"); a.add_argument("--dry-run", action="store_true"); a.add_argument("--no-sub", action="store_true"); a.add_argument("--lag", type=float, default=1.0); a.add_argument("--seeds", type=int, default=3); a.add_argument("--truth")
    o = a.parse_args()
    if o.cmd == "sim": sim(o.out, n_seeds=o.seeds, lag=o.lag, truth=o.truth)
    elif o.cmd == "lag": print(measure_lag(o.xy[0]))
    elif o.cmd == "go" and o.dry_run:
        t = (float(o.xy[0]), float(o.xy[1])); p0 = np.array(RIG["home"]); bs = plan(t) or []; goal = RIG["zoom_step"] ** 4
        print(json.dumps(dict(target=t, home=RIG["home"], anchor_px=anchor(1, goal).round(0).tolist(), branches=[dict(pose=b.round(2).tolist(), dpan=round(float(b[0] - p0[0]), 1), dtilt=round(float(b[1] - p0[1]), 2), pan=pan_cmd(b[0] - p0[0], 1), tilt=tilt_cmd(b[1] - p0[1], 1), rot=round(rot_of(rig_H(b[0], b[1])), 1), final_fp=np.round(footprint(b, goal)).tolist()) for b in bs], note="no network used")))
    elif o.cmd == "go":
        os.makedirs(o.out, exist_ok=True); LOG[0] = open(f"{o.out}/zoom_to.log", "a"); cam = Cam(sub=not o.no_sub); wide = Wide(grab_wide())
        tp = wait_home(cam, wide); res = zoom_to(cam, wide, float(o.xy[0]), float(o.xy[1]), home=tp)
        f = res.pop("_frame", None)
        if f is not None: cv2.imwrite(f"{o.out}/zoom_4k.jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(json.dumps({k: v for k, v in res.items() if k != "H"})); json.dump(res, open(f"{o.out}/result.json", "w"))
        if not o.stay: cam.home()
        cam.close()
    else: sys.exit("use zoom_to.py.bak for the v1 gain sweep" if o.cmd == "gain" else a.format_usage())
