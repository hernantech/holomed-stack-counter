#!/usr/bin/env python3
"""TrayVision engine, holomed-engine/1 (draft). Sean's live_loop.py runs UNMODIFIED (vendor/) as a --watch subprocess;
this adapter only moves frames in and reshapes its per-read JSON out. Stateless per frame: one read, no vote.
Loopback only. GET /models, GET /health, POST /infer (raw BGR uint8; headers X-Model-ID, X-Frame-Identity, X-Frame-Width, X-Frame-Height)."""
import glob, http.server, json, os, subprocess, sys, threading, time
import cv2, numpy as np
# Every path is configurable (container: set these; native Thor defaults below).
env = os.environ.get
H = env('TV_HOME', os.path.expanduser('~/holomed')); E = env('TV_ENGINE_DIR', os.path.dirname(os.path.abspath(__file__)))
V = E + '/vendor/eval/heads'; M = env('TV_MODELS', H + '/models/sean'); RUN = env('TV_RUN', E + '/run')
PY_MAIN = env('TV_PY_MAIN', H + '/venv_hf/bin/python')      # live_loop: ultralytics (SAM 3, YOLO) + transformers 4.57 (DINOv3 namer)
PY_COLSR = env('TV_PY_COLSR', H + '/venv_app/bin/python')    # hinge subprocess: transformers 4.39.1 + the sm_110 CoLSR kernel
COLSR_APP = env('TV_COLSR_APP', H + '/deployment'); COLSR_SUPPORT = env('TV_COLSR_SUPPORT', COLSR_APP + '/colsr')
WARMUP = env('TV_WARMUP_FRAME', H + '/testdata/frame_live.png')
PORT = int(env('TV_ENGINE_PORT', '8781')); BIND = env('TV_ENGINE_BIND', '127.0.0.1'); POLY = env('TV_TRAY_POLYGON', E + '/tray_polygon.json')
APPROX_PX = float(env('TV_POLY_APPROX_PX', '1.5'))   # outline simplification in pixels; 0 = none
if not 0 <= APPROX_PX < float('inf'): raise ValueError('TV_POLY_APPROX_PX must be a finite number of pixels, 0 or more')
LOG = env('TV_LOG', E + '/live_loop.log')   # container: the code dir is read-only, so the log goes to the state volume
# Identity. A second instance (other tray window, newer copy of Sean's tree) runs under another engine name, so both stay
# on the worker's menu: TV_ENGINE_NAME must equal that instance's name in the worker's HOLOMED_ENGINES.
MODEL_ID = 'tv_h229a'; SCHEMA = 'holomed-engine/1'
ENGINE = dict(name=env('TV_ENGINE_NAME', 'trayvision'), version=env('TV_ENGINE_VERSION', 'tv_20261109'))
LABEL = env('TV_MODEL_LABEL', 'TrayVision (Sean) — SAM 3 + namer + CoLSR h229a hinge count')
SNAPSHOT = env('TV_SOURCE_SNAPSHOT', '')    # where and when the vendored tree was copied from, shown in the menu row's artifacts
MIN_POLY, MAX_POLY, MAX_POLYS = 3, 4096, 256   # holomed-engine/1: points per outline, outlines per instance

def scene_polygon(path):
    """The normalised (0..1) tray polygon the harness stillness gate watches (spec 6.1); None if the file is missing or not normalised."""
    try:
        p = json.load(open(path)); p = p.get('polygon') if isinstance(p, dict) else p
    except (OSError, ValueError):
        return None
    ok = isinstance(p, list) and len(p) >= 3 and all(isinstance(q, (list, tuple)) and len(q) == 2 and
                                                     all(isinstance(v, (int, float)) and 0 <= v <= 1 for v in q) for q in p)
    return [[float(x), float(y)] for x, y in p] if ok else None

SCENE = scene_polygon(POLY)
# counting.vote / scene.polygon (spec 6.1): the read policy Sean's app was validated with; the harness runs the vote, the engine stays one read per call.
MODEL = dict(id=MODEL_ID, label=LABEL, task='count',
             input=dict(accepts=[[1920, 1080]], color='bgr8', note='validated on 1080p frames (ffmpeg downscale of the 4K camera)'),
             output=dict(grid_wh=[1920, 1080]), classes=['forceps_stack', 'fork', 'retractor', 'scalpel_handle', 'scissors',
             'self_retainer', 'suction', 'suction_accessory', 'tweezers'], counting=dict(per_instance=True, image=True,
             vote=dict(reads=3, interval_s=1.0, match=0.08, floor=1, fixed_sources=['namer_other'], recheck=dict(equal=3, cap=9))),
             **(dict(scene=dict(polygon=SCENE)) if SCENE else {}), enabled=True, reason='', qualification='single read per frame; Sean\'s 3-read vote + CHECK not applied (harness job)',
             **(dict(artifacts=dict(source_snapshot=SNAPSHOT, tray_polygon=os.path.basename(POLY))) if SNAPSHOT else {}))
ST = dict(ready=False, error=None, warmup_s=None, started=time.time(), n=0); LOCK = threading.Lock(); PROC = [None]

def start_loop():
    for d in ('frames', 'out', 'crops'):
        os.makedirs(f'{RUN}/{d}', exist_ok=True); [os.remove(f) for f in glob.glob(f'{RUN}/{d}/*') if os.path.isfile(f)]
    env = dict(os.environ, TV_SAM3_HALF='1', TV_LM_DEVICE='cuda', NVIDIA_TF32_OVERRIDE='0', NAMER_T_FORCEPS='0.20',
               HM_COLSR_PY=PY_COLSR, HM_COLSR_APP=COLSR_APP, HM_COLSR_SUPPORT=COLSR_SUPPORT,
               YOLO_AUTOINSTALL='False', YOLO_OFFLINE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    cmd = [PY_MAIN, V + '/live_loop.py', '--frames', RUN + '/frames', '--out', RUN + '/out', '--watch',
           '--sam3', M + '/sam3.pt', '--device', 'cuda', '--tray-polygon', POLY, '--min-area', '400', '--gate', 'orientation', '--erode', '4',
           '--peaks', 'tensor', '--lm-weights', M + '/lm_v4c/best.pt', '--lm-device', 'cuda', '--ring-source', 'colsr', '--save-crops', RUN + '/crops',
           '--count-source', 'hinge', '--overlap', '--log-near', '--namer-npz', M + '/namer_model_h219.npz', '--namer-device', 'auto',
           '--hinge-weights', M + '/colsr_deltas/h229a_s42_delta_e11.pth', '--hinge-thr', '0.40', '--hinge-device', 'auto',
           '--blend', 'median3', '--hinge-flag', '--hinge-tips-down']   # = Sean's live CountLane command (app.py:133-149) minus the Mac-only counter server
    PROC[0] = subprocess.Popen(cmd, cwd=V, env=env, stdout=open(LOG, 'a'), stderr=subprocess.STDOUT)

def read(frame, timeout=180):
    ST['n'] += 1; stem = f'f{ST["n"]:09d}'; tmp = f'{RUN}/frames/.{stem}.png'; out = f'{RUN}/out/{stem}.json'
    cv2.imwrite(tmp, frame); os.replace(tmp, f'{RUN}/frames/{stem}.png'); t0 = time.time()
    while not os.path.exists(out):
        if PROC[0].poll() is not None: raise RuntimeError(f'live_loop exited ({PROC[0].returncode}); see live_loop.log')
        if time.time() - t0 > timeout: raise TimeoutError('no result from live_loop')
        time.sleep(0.01)
    time.sleep(0.005); d = json.load(open(out)); qq = f'{RUN}/out/qq/{stem}'
    d['_masks'] = {int(os.path.basename(f)[2:-4]): cv2.imread(f, cv2.IMREAD_GRAYSCALE) for f in glob.glob(qq + '/m_*.png')}
    for f in [f'{RUN}/frames/{stem}.png', out, f'{RUN}/out/{stem}.partial'] + glob.glob(f'{RUN}/crops/{stem}*') + glob.glob(qq + '/*') + [qq]:
        try: os.rmdir(f) if os.path.isdir(f) else os.remove(f)
        except OSError: pass
    return d, time.time() - t0

def polygons(m):
    """Outlines of one island mask, each a polygon the contract accepts (3..4096 points; at most 256 per instance).
    The size filter runs on the raw contour, but simplifying can collapse a thin fragment (a 3 px strip) to its two end
    points. Such a fragment keeps its own contour, which has at least 3 points and a real area; nothing is invented and
    nothing is dropped. An outline that is still too long keeps 4096 of its points, evenly spaced along it."""
    cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cs = sorted((c for c in cs if cv2.contourArea(c) >= 20 and len(c) >= MIN_POLY), key=cv2.contourArea, reverse=True)[:MAX_POLYS]
    out = []
    for c in cs:
        p = cv2.approxPolyDP(c, APPROX_PX, True).reshape(-1, 2)
        if len(p) < MIN_POLY: p = c.reshape(-1, 2)            # simplified to a point or a line: send the contour itself
        if len(p) > MAX_POLY: p = p[np.linspace(0, len(p) - 1, MAX_POLY).astype(int)]   # one pass, whatever the setting
        out.append([[int(x), int(y)] for x, y in p])
    return out

def island_masks(d, isl):
    """island index -> mask: match each island to the m_<k>.png whose pixel count equals its area (live_loop's own numbering differs)."""
    masks, out, used = d.get('_masks', {}), {}, set()
    for i, a in enumerate(isl):
        for k, m in masks.items():
            if k not in used and m is not None and int((m > 0).sum()) == a.get('area'): out[i] = m; used.add(k); break
    return out

def to_contract(d, ident, w, h, wall):
    allisl, hin, nam, ori = (d.get(k) or [] for k in ('islands', 'hinge_islands', 'namer_islands', 'orientation'))
    # live_loop's islands[] also lists islands it dropped (flag GATED: eroded area < 400 px or edge band); the
    # orientation/hinge/namer lists hold the kept islands only, in the same order. Pair only kept islands with them.
    isl = [a for a in allisl if a.get('flag') != 'GATED']
    gated = [dict(xyxy=a.get('roi'), area=a.get('area')) for a in allisl if a.get('flag') == 'GATED']
    if len(isl) != len(ori) or (hin and len(hin) != len(isl)) or (nam and len(nam) != len(isl)):
        raise ValueError(f'island lists misaligned: kept {len(isl)}, orientation {len(ori)}, hinge {len(hin)}, namer {len(nam)}')
    inst = []; mk = island_masks(d, isl)
    for i, a in enumerate(isl):
        hi = hin[i] if i < len(hin) else {}; nm = nam[i] if i < len(nam) else {}; o = ori[i] if i < len(ori) else {}
        other = nm.get('cls') not in (None, 'forceps'); x0, y0, x1, y1 = a['roi']
        name = nm.get('cls') if other else 'forceps_stack'; cv = o.get('count')
        if hi.get('error') and not other: cv = None   # hinge-server error: live_loop records n=0, but it is a MISSING read, not a count of 0
        sc = (nm.get('p') or {}).get(nm.get('cls')) if other else nm.get('p_forceps')   # confidence of the reported class
        inst.append(dict(id=i + 1, class_name=name, class_id=MODEL['classes'].index(name) if name in MODEL['classes'] else None,
                         score=float(sc) if isinstance(sc, (int, float)) else 0.0,
                         xyxy=[x0, y0, x1, y1], polys=polygons(mk[i]) if i in mk else [[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]], polys_source='mask' if i in mk else 'bbox', centre=o.get('centre'), area=a.get('area'),
                         count=dict(value=int(round(cv)) if isinstance(cv, (int, float)) else None, source='namer_other' if other else ('hinge_error' if hi.get('error') else 'hinge')),
                         attrs=dict(namer=dict(cls=nm.get('cls'), p_forceps=nm.get('p_forceps'), sku=nm.get('model')),
                                    hinge=dict(n=hi.get('n'), flip=hi.get('flip'), error=hi.get('error'), boxes=hi.get('boxes'), near=hi.get('near')))))
    return dict(schema=SCHEMA, model_id=MODEL_ID, frame_identity=ident, engine=dict(ENGINE),
                metadata=dict(coordinate_space='input_pixels', input_wh=[w, h], output_hw=[h, w], polys='island mask outlines (approxPolyDP %.1f px)' % APPROX_PX, off_tray=d.get('off_tray'), gated=gated),
                instances=inst, count=dict(value=int(round(d['final'])) if isinstance(d.get('final'), (int, float)) and all(x['count']['value'] is not None for x in inst) else None, kind='single_read_sum'),
                timings_ms=dict({k: round(v * 1000, 1) for k, v in (d.get('timing_s') or {}).items() if isinstance(v, (int, float))}, engine_wall=round(wall * 1000, 1)))

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, obj, retry_after=None):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header('Content-Type', 'application/json')
        if retry_after: self.send_header('Retry-After', str(retry_after))
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        if self.path == '/models': return self.send(200, dict(schema=SCHEMA, engine=dict(ENGINE, source='vendor/VENDOR_SOURCE'), models=[MODEL]))
        if self.path == '/health':
            tail = open(LOG).read()[-600:].splitlines()[-4:] if os.path.exists(LOG) else []
            return self.send(200, dict(schema=SCHEMA, ready=ST['ready'], error=ST['error'], process_alive=PROC[0] is not None and PROC[0].poll() is None,
                                       warmup_s=ST['warmup_s'], frames=ST['n'], log_tail=tail,
                                       models={MODEL_ID: dict(ready=ST['ready'], error=ST['error'])}, device='cuda'))
        self.send(404, dict(error='not_found'))
    def do_POST(self):
        if self.path != '/infer': return self.send(404, dict(error='not_found'))
        if self.headers.get('X-Model-ID') != MODEL_ID: return self.send(400, dict(error='unknown_model'))
        if not ST['ready']: return self.send(503, dict(error='not_ready'), retry_after=5)
        if not LOCK.acquire(blocking=False): return self.send(503, dict(error='inference_busy'), retry_after=1)
        try:
            w, h = int(self.headers['X-Frame-Width']), int(self.headers['X-Frame-Height'])
            body = self.rfile.read(int(self.headers['Content-Length']))
            if len(body) != w * h * 3: return self.send(400, dict(error='bad_frame_size'))
            frame = np.frombuffer(body, np.uint8).reshape(h, w, 3)
            d, wall = read(frame); self.send(200, to_contract(d, self.headers.get('X-Frame-Identity', ''), w, h, wall))
        except Exception as e:
            self.send(500, dict(error='engine_error', detail=str(e)[:300]))
        finally:
            LOCK.release()

def warmup():
    try:
        t = time.time(); read(cv2.imread(WARMUP), timeout=600); ST['warmup_s'] = round(time.time() - t, 1); ST['ready'] = True
    except Exception as e:
        ST['error'] = f'warmup failed: {e}'

def watchdog():
    """If live_loop (or its hinge server, which kills it) dies, exit so the supervisor (systemd / the box) restarts the whole engine.
    Otherwise every /infer would fail forever while /health still said ready."""
    while True:
        time.sleep(2)
        if PROC[0] is not None and PROC[0].poll() is not None:
            ST['ready'] = False; ST['error'] = f'live_loop exited ({PROC[0].returncode}); engine restarting'
            sys.stderr.write(f'{time.strftime("%F %T")} {ST["error"]}\n'); sys.stderr.flush(); os._exit(3)

if __name__ == '__main__':
    start_loop(); threading.Thread(target=warmup, daemon=True).start(); threading.Thread(target=watchdog, daemon=True).start()
    http.server.ThreadingHTTPServer((BIND, PORT), Handler).serve_forever()
