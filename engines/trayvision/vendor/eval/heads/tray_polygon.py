"""tray_polygon.py — static tray polygon from wide frames (H49, 2026-10-30; algorithm identical to
results/live_session_2026-10-29/tray_polygon.py, which produced tray_polygon_r{1,2}[_cam129].json).
The light-blue drape / roll / underlay is segmented by hue (measured: drape H 72 S 28 V 181, underlay H 80, roll H 72; carpet H 7-16 S > 120)
on each frame, pixels voted tray in a majority of frames (hands / tools vote out), close/open, largest component, convex hull, normalised.
  derive(frames, cam="cam102") -> dict(polygon=[[x,y] normalised], frame_w, frame_h, area_frac, method)   frames = list of BGR images or paths
  load(path) -> polygon [[x,y] normalised]
  inside(cx, cy, polygon) -> bool   (normalised coords, ray casting)"""
import json, cv2, numpy as np

METHOD = "HSV hue 55-95 (drape/roll/underlay, measured) majority over frames, close/open, largest component, convex hull"

def derive(frames, cam="cam102", min_votes=None):
    ims = [cv2.imread(f) if isinstance(f, str) else f for f in frames]
    ims = [im for im in ims if im is not None]
    if not ims: raise ValueError("no frames")
    votes = None; H, W = ims[0].shape[:2]
    for im in ims:
        if im.shape[:2] != (H, W): im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        m = (cv2.inRange(hsv, (55, 8, 50), (115, 255, 255)) > 0).astype(np.uint8)
        votes = m if votes is None else votes + m
    need = min_votes if min_votes is not None else (len(ims) // 2 + 1)        # 5 frames -> 3, as in the original script
    acc = ((votes >= need) * 255).astype(np.uint8)
    acc = cv2.morphologyEx(acc, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8)); acc = cv2.morphologyEx(acc, cv2.MORPH_OPEN, np.ones((21, 21), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(acc)
    if n < 2: raise ValueError("no tray-coloured region found")
    k = 1 + int(np.argmax(st[1:, 4])); mask = (lab == k).astype(np.uint8)
    hull = cv2.convexHull(cv2.findNonZero(mask)).reshape(-1, 2); poly = cv2.approxPolyDP(hull, 6, True).reshape(-1, 2)
    return dict(cam=cam, frame_w=W, frame_h=H, polygon=[[round(float(x) / W, 4), round(float(y) / H, 4)] for x, y in poly],
                area_frac=round(float(st[k, 4]) / (W * H), 4), n_frames=len(ims), method=METHOD)

def load(path):
    d = json.load(open(path)); return d.get("polygon", d) if isinstance(d, dict) else d

def inside(cx, cy, pg):
    x, y = cx, cy; n = len(pg); ins = False; j = n - 1
    for i in range(n):
        xi, yi = pg[i]; xj, yj = pg[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / ((yj - yi) or 1e-9) + xi): ins = not ins
        j = i
    return ins
