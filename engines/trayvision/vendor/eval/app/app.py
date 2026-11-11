"""app.py — TrayVision, Sean's live tray counter (started 2026-10-30). Its own app; it does not modify the delivered counter app.

Lanes
  CAPTURE   ffmpeg decodes the wide camera (RTSP, 4K HEVC) or a recorded file / frames folder, scaled to 1920 wide (the pipeline's
            work frame); newest frame wins. Optional second camera shown picture-in-picture only.
  STILL     motion energy inside the tray polygon (heads/tray_polygon.py, derived from the first frames); a count is taken only after
            the tray has been still for --still-s seconds; while hands/tools move the display says "holding" and keeps the last count.
  COUNT     one persistent heads/live_loop.py --watch process (SAM 3 islands, keep rule, tray polygon, the delivered counter via
            heads/counter_server.py, orientation gate, two-way ring blend, optional three-way median with the hinge head). The app drops
            the still frame into its watch folder and reads back the per-frame JSON. All counting logic lives in live_loop (not forked).
  UI        local web page (this Mac only by default; --lan to show it on the iPad): tray with islands outlined + counts, the total, CHECK where sources disagree by > 1,
            per-island source breakdown, lane timings, a record button.
  RECORD    both cameras (stream copy) + camera audio + counts.jsonl + count frames + states.csv/tray polygon in the format the truth app
            (_eval/truth_app) reads, so a live session becomes a scored session.

Run (rig):    python3 _eval/app/app.py --source rtsp://192.168.1.102:554/media/live/1/1 --cam2 rtsp://192.168.1.129:554/media/live/1/1
Run (replay): python3 _eval/app/app.py --source <raw.mp4> [--start 300 --duration 240] --sam3-device cpu --counter-device cpu
Then open http://127.0.0.1:8780/ (with --lan: http://<this-mac>:8780/)

PRIVATE BY DEFAULT (Sean 2026-10-30): the page listens on 127.0.0.1 only; every library and subprocess runs offline (env below);
nothing is uploaded anywhere; recordings and logs stay under _eval/app/runs. See README "Network" for the socket check.
"""
VERSION = "0.5.1"   # 0.5.1 11-07 (Sean): CPU/GPU overlap in the count loop (live_loop --overlap: landmarks on CPU beside the GPU namer + hinge server; identical outputs) and islands shown ONE AT A TIME (live_loop --partial: on the last read each island's final appears as soon as its hinge read lands; the tray total still waits for the full final); --no-overlap / --no-stream-islands restore 0.5.0; 0.5.0 11-06 SPEED (H218): hinge-led count (--count-source hinge: no delivered counter / gate / h74 in the loop), NoScale read ONCE per island inside live_loop (the hx lane was a bit-exact duplicate: 283/283 reads), namer FIRST in-process (non-forceps = 1, hinge skipped), Tip Live lane off by default (adds nothing: H218), device auto (cuda > mps > cpu), display rule = 3-frame finals that persist, blank until an island's own final, CHECK on any read disagreement; old behaviour via --count-source gate --tip-head --hx-lane --namer-mode lane --hinge-band 3,13 --unsure-recount --h74-check; 0.4.3 11-06 H215 island namer (other tool = 1, named list); 0.1 10-29 first runs, 0.2 10-29 evening recording, 0.3 10-31 runs, 0.4 11-01 rule X, 0.4.1 zero fix + new hinge in the old count, 0.4.2 hinge head h159a s43, 0.4.2c hinge alone at est 5-12 (--size-rule x restores rule X), 0.4.2d empty reads ignored in the vote, unsure-island recount, mismatch reports, 0.4.2e vote never splits one island into several, 0.4.2f hinge rule from 3 tools, 0.4.2g Count now = manual hold until pressed again
import os
OFFLINE_ENV = dict(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", YOLO_OFFLINE="1", DO_NOT_TRACK="1", HF_HUB_DISABLE_TELEMETRY="1")
os.environ.update(OFFLINE_ENV)   # before any other import; inherited by live_loop, counter_server, hinge_server, qq.py, ffmpeg
from vote import vote, gate_rule, cross_view, H87_DIR, lean_ratchet, island_read
from hand import skin_fraction, hand_blob
from tips import TipLane, apply_tips, HINGE_DELTA, HINGE_PROMPT
from namer import NamerLane, apply_namer
import failrep
import argparse, collections, glob, json, os, queue, re, shutil, signal, subprocess, sys, threading, time
import http.server, socketserver, urllib.parse
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
HEADS = os.path.abspath(os.path.join(HERE, "..", "heads"))
sys.path.insert(0, HEADS)
import tray_polygon as TP  # noqa: E402

W1920 = 1920


# ----------------------------------------------------------------------------------------------------------------------------- capture
class Capture(threading.Thread):
    """ffmpeg → raw BGR frames at --fps, 1920 wide. Keeps the newest frame and a short motion history."""

    def __init__(self, src, fps, start=0.0, duration=0.0, realtime=True, name="cam102"):
        super().__init__(daemon=True)
        self.src, self.fps, self.t_start, self.duration, self.realtime, self.name = src, fps, start, duration, realtime, name
        self.lock = threading.Lock(); self.frame = None; self.t = 0.0; self.n = 0; self.eof = False; self.err = ""
        self.size = None; self.wall0 = time.time(); self.rate = 1.0

    def _probe(self):
        r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "csv=p=0"]
                           + (["-rtsp_transport", "tcp"] if self.src.startswith("rtsp") else []) + [self.src], capture_output=True, text=True, timeout=20)
        w, h = [int(v) for v in r.stdout.strip().split(",")[:2]]
        return W1920, int(round(h * W1920 / w / 2) * 2)

    def run(self):
        try:
            if self.src.startswith("dir:"):
                return self._run_dir(self.src[4:])
            self.size = self._probe(); w, h = self.size
            cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error"]
            if self.src.startswith("rtsp"): cmd += ["-rtsp_transport", "tcp", "-fflags", "nobuffer", "-flags", "low_delay"]
            else:
                if self.realtime: cmd += ["-readrate", str(self.rate)] if self.rate != 1 else ["-re"]
                if self.t_start: cmd += ["-ss", str(self.t_start)]
            hw = os.environ.get("TV_HWACCEL", "videotoolbox" if sys.platform == "darwin" else "")   # 0.5.0: Apple hwaccel only on macOS; Thor: TV_HWACCEL=cuda (nvdec, unverified) or empty
            cmd += (["-hwaccel", hw] if hw else []) + ["-i", self.src]
            if self.duration and not self.src.startswith("rtsp"): cmd += ["-t", str(self.duration)]
            cmd += ["-an", "-vf", f"fps={self.fps},scale={w}:{h}", "-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            nb = w * h * 3
            while True:
                buf = p.stdout.read(nb)
                if len(buf) < nb: break
                with self.lock:
                    self.frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy(); self.t = time.time(); self.n += 1
            self.err = p.stderr.read().decode(errors="ignore")[-400:]
        except Exception as e:
            self.err = str(e)
        self.eof = True

    def _run_dir(self, d):
        files = sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png")))
        for f in files:
            im = cv2.imread(f)
            if im is None: continue
            if im.shape[1] != W1920: im = cv2.resize(im, (W1920, int(round(im.shape[0] * W1920 / im.shape[1]))), interpolation=cv2.INTER_AREA)
            with self.lock: self.frame = im; self.t = time.time(); self.n += 1; self.size = (im.shape[1], im.shape[0])
            time.sleep(float(os.environ.get("TV_DIR_HOLD", 0)) or (1.0 / self.fps if self.realtime else 0.0))   # H165: TV_DIR_HOLD = seconds each still is shown, so the stillness gate fires
        self.eof = True

    def latest(self):
        with self.lock: return (None if self.frame is None else self.frame), self.t, self.n


# ----------------------------------------------------------------------------------------------------------------------------- stillness
class Stillness:
    """Mean absolute difference between consecutive frames inside the tray polygon (480 px wide grey, blurred)."""

    def __init__(self, polygon, size, thr, still_s):
        w, h = size; self.sw = 480; self.sh = int(round(h * self.sw / w))
        self.mask = np.zeros((self.sh, self.sw), np.uint8)
        pts = np.array([[x * self.sw, y * self.sh] for x, y in polygon], np.int32); cv2.fillPoly(self.mask, [pts], 1)
        self.mask = self.mask.astype(bool); self.prev = None; self.thr = thr; self.still_s = still_s
        self.still_since = None; self.energy = 0.0; self.period = 0; self.moving = True; self.hist = collections.deque(maxlen=200)

    def update(self, frame, t):
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(frame, (self.sw, self.sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.prev is not None:
            self.energy = float(np.abs(g.astype(np.int16) - self.prev.astype(np.int16))[self.mask].mean())
        self.prev = g; self.hist.append((t, self.energy))
        if self.energy > self.thr:
            if not self.moving: self.moving = True
            self.still_since = None
        else:
            if self.still_since is None: self.still_since = t
            if self.moving and t - self.still_since >= self.still_s:
                self.moving = False; self.period += 1      # a new still period begins: one count per still period
        return not self.moving


# ----------------------------------------------------------------------------------------------------------------------------- count lane
class CountLane:
    """One persistent live_loop --watch process. submit(frame) → JSON when ready."""

    def __init__(self, a, run_dir, tray_path, tag=""):
        self.frames = os.path.join(run_dir, "count_frames" + tag); self.out = os.path.join(run_dir, "counts" + tag)
        os.makedirs(self.frames, exist_ok=True); os.makedirs(self.out, exist_ok=True)
        cmd = [sys.executable, os.path.join(HEADS, "live_loop.py"), "--frames", self.frames, "--out", self.out, "--watch",
               "--sam3", os.path.join(HEADS, "weights", "sam3.pt"), "--device", a.sam3_device,
               "--counter-server", "--counter-device", a.counter_device, "--tray-polygon", tray_path, "--min-area", str(a.min_area),
               "--gate", "orientation", "--erode", "4", "--peaks", "tensor",
               "--lm-weights", os.path.join(HEADS, "results", "lm_v4c", "best.pt"), "--lm-device", os.environ.get("TV_LM_DEVICE", "cpu"), "--ring-source", "colsr"]   # Thor platform variant 11-08: TV_LM_DEVICE=cuda moves the landmark YOLO to the GPU (default cpu = Mac behaviour)
        casc = a.cascade != "off" or a.normalise != "off"   # cascade path: classify (optional) -> tips-down (optional) -> features
        if a.h74_check: cmd += ["--h74-check"]
        if not tag: os.makedirs(os.path.join(run_dir, "count_crops"), exist_ok=True); cmd += ["--save-crops", os.path.join(run_dir, "count_crops")]   # 0.5.0: crops always kept (dev page, optional lanes)
        if a.count_source == "hinge": cmd += ["--count-source", "hinge"]   # 0.5.0 hinge-led: no delivered counter / gate / blends in the loop
        if a.count_source == "hinge" and a.overlap: cmd += ["--overlap"]   # 0.5.1: CPU landmarks beside the GPU namer + hinge (identical outputs)
        if a.count_source == "hinge" and a.log_near: cmd += ["--log-near"]   # 0.5.1: near-miss landmark + hinge boxes logged for the check-island inspector (counts unchanged)
        if a.count_source == "hinge" and a.stream_islands: cmd += ["--partial"]   # 0.5.1: <stem>.partial after each island's hinge read
        if a.namer and a.namer_mode == "inloop": cmd += ["--namer-npz", a.namer_npz, "--namer-device", a.namer_device] + (["--namer-guard"] if a.namer_guard else [])
        if casc: cmd += ["--cascade", a.cascade if a.cascade != "off" else "none", "--normalise", a.normalise]
        if a.median3 or casc:
            cmd += ["--hinge-weights", os.path.join(HEADS, "results", "h45_colsr_single_2026-10-29", "deltas", "hinge_delta_e11.pth") if a.old_hinge else HINGE_DELTA,
                    "--hinge-thr", "0.40", "--hinge-device", a.hinge_device, "--blend", "median3", "--hinge-flag"] + ([] if a.old_hinge else ["--hinge-tips-down"])
        else:
            cmd += ["--blend", "gate-median"]
        env = dict(os.environ, OMP_NUM_THREADS=str(a.threads), **OFFLINE_ENV)
        self.log = open(os.path.join(run_dir, f"count_lane{tag}.log"), "a")
        self.p = subprocess.Popen(cmd, cwd=HEADS, stdout=self.log, stderr=subprocess.STDOUT, env=env)
        self.busy = None; self.cmd = cmd

    def submit(self, frame, stem):
        fp = os.path.join(self.frames, stem + ".png"); tmp = fp + ".part"   # the watcher only lists *.png / *.jpg
        ok, buf = cv2.imencode(".png", frame); open(tmp, "wb").write(buf.tobytes()); os.replace(tmp, fp)   # atomic rename
        self.busy = dict(stem=stem, t=time.time(), frame=fp)

    def poll(self):
        if not self.busy: return None
        jp = os.path.join(self.out, self.busy["stem"] + ".json")
        if os.path.exists(jp):
            try: d = json.load(open(jp))
            except Exception: return None
            r = dict(self.busy, json=d, secs=time.time() - self.busy["t"]); self.busy = None
            return r
        return None

    def poll_partial(self):
        """0.5.1: the islands live_loop has finished so far on the frame in flight (None if no partial yet)."""
        if not self.busy: return None
        try: return json.load(open(os.path.join(self.out, self.busy["stem"] + ".partial")))
        except Exception: return None

    def alive(self): return self.p.poll() is None

    def stop(self):
        open(os.path.join(self.frames, "STOP"), "w").close()
        try: self.p.wait(timeout=20)
        except Exception: self.p.kill()


# ----------------------------------------------------------------------------------------------------------------------------- recorder
class Recorder:
    def __init__(self, run_dir, a): self.run_dir = run_dir; self.a = a; self.dir = None; self.procs = []; self.log = None; self.states = []

    def start(self):
        if self.dir: return self.dir
        self.dir = os.path.join(self.run_dir, "recordings", time.strftime("%Y%m%d_%H%M%S")); os.makedirs(os.path.join(self.dir, "frames"), exist_ok=True)
        self.t0 = time.time(); self.log = open(os.path.join(self.dir, "counts.jsonl"), "a"); self.states = []
        for src, name in ((self.a.source, "cam102"), (self.a.cam2, "cam129")):
            if not src or not src.startswith("rtsp"): continue
            out = os.path.join(self.dir, f"raw_{name}.mp4"); wav = os.path.join(self.dir, f"audio_{name}.wav")
            cmd = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-rtsp_transport", "tcp", "-i", src,
                   "-map", "0:v:0", "-c:v", "copy", "-movflags", "+frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", out,
                   "-map", "0:a:0?", "-c:a", "pcm_s16le", "-ar", "16000", "-ac", "1", "-f", "wav", wav]
            self.procs.append(subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=open(out + ".log", "w")))
        json.dump(dict(started=self.t0, app="trayvision", version=VERSION, source=self.a.source, cam2=self.a.cam2), open(os.path.join(self.dir, "session.json"), "w"), indent=1)
        return self.dir

    def add(self, rec):
        if not self.dir: return
        self.log.write(json.dumps(rec) + "\n"); self.log.flush()
        fr = os.path.join(self.dir, "frames", os.path.basename(rec["frame"]))
        try: shutil.copy(rec["frame"], fr)
        except Exception: fr = rec["frame"]
        self.states.append(dict(rec=rec, frame=fr))

    def note(self, rec):   # an extra line in counts.jsonl (operator truth), no frame copy, no state row
        if self.dir: self.log.write(json.dumps(rec) + "\n"); self.log.flush()

    def stop(self, tray_poly):
        if not self.dir: return None
        for p in self.procs:
            try: p.send_signal(signal.SIGINT); p.wait(timeout=10)
            except Exception: p.kill()
        self.procs = []
        # truth-app files: one state per count update while recording
        json.dump(dict(polygon=tray_poly), open(os.path.join(self.dir, "tray_polygon_live.json"), "w"))
        import csv
        with open(os.path.join(self.dir, "states.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["state_id", "rec", "start_wall", "end_wall", "n_frames", "rep_cam102", "rep_cam129", "app_mode", "app_n_updates", "ours_mode", "islands_ours"])
            for i, s in enumerate(self.states, 1):
                r = s["rec"]
                w.writerow([f"live_{i:03d}", "live", int(r["wall"]), int(r["wall"]), 1, os.path.relpath(s["frame"], self.dir), "", "", 0, r["total"],
                            json.dumps([dict(idx=k + 1, cx=isl["cx"], cy=isl["cy"], area_px=isl.get("area", 0), kept=True) for k, isl in enumerate(r["islands"])])])
        d = self.dir; self.dir = None; self.log.close()
        return d


# ----------------------------------------------------------------------------------------------------------------------------- app state
def summarise(d, frame_shape):
    """live_loop frame JSON → what the UI shows."""
    H, W = frame_shape[:2]
    orient = d.get("orientation") or []; lm = d.get("lm_islands") or []; hg = d.get("hinge_islands") or []; h74 = d.get("h74_islands") or []; nmi = d.get("namer_islands") or []
    isl = []
    for i, o in enumerate(orient):
        cx, cy = (o.get("centre") or [0, 0])
        e = dict(cx=round(cx / W, 4), cy=round(cy / H, 4), count=round(float(o.get("count_f", o.get("count", 0))), 2), state=o.get("state"),
                 rings=o.get("rings"), heads=o.get("heads"), peaks=o.get("peaks"), reason=o.get("reason"), flag=bool(o.get("flag")))
        j = int(o.get("label", i + 1)) - 1   # gate label = 1-based index into the kept-island list the heads were run on
        if 0 <= j < len(lm): e.update(lm_median=lm[j].get("med"), refit=lm[j].get("refit"), lm_boxes=lm[j].get("boxes", []),
                                      cls=lm[j].get("cls"), classify=lm[j].get("classify"), orient=lm[j].get("orient"))
        if 0 <= j < len(hg): e.update(hinge=hg[j].get("n"), hinge_boxes=hg[j].get("boxes", []), hinge_secs=hg[j].get("secs"), hinge_skipped=hg[j].get("n") is None and bool(hg[j].get("skipped")))
        if 0 <= j < len(nmi) and nmi[j] and nmi[j].get("cls"): e.update(nm=nmi[j], nm_other=nmi[j]["cls"] != "forceps")   # 0.5.0 in-loop namer (namer first)
        if 0 <= j < len(h74) and h74[j].get("p") is not None: e.update(h74_p=h74[j]["p"], other_doubt=bool(h74[j].get("doubt")))
        e["other"] = e.get("cls") not in (None, "forceps"); e["j"] = j
        srcs = [v for v in (e["count"], e.get("lm_median"), e.get("hinge")) if v is not None]
        e["check"] = (not e["other"]) and bool(srcs) and (max(srcs) - min(srcs) > 1)
        isl.append(e)
    gate_sum = int(round(sum(o.get("count_f", o.get("count", 0)) for o in orient))) if orient else 0
    flag = d.get("orient_flag") or ""
    return dict(total=int(d.get("final", 0)), gate=gate_sum, lm_median=d.get("lm_median"), hinge_total=d.get("hinge_total"), state=d.get("state"), count_source=d.get("count_source", "gate"), timing_s=d.get("timing_s"),
                flags=(flag if flag != "ok" else ""), check=any(e["check"] for e in isl) or "CHECK" in flag, islands=isl, off_tray=d.get("off_tray") or [])


class App:
    def __init__(self, a):
        self.a = a; self.run_dir = os.path.abspath(a.out); os.makedirs(self.run_dir, exist_ok=True)
        self.cap = Capture(a.source, a.fps, a.start, a.duration, not a.fast, "cam102"); self.cap.rate = a.replay_rate; self.cap.start()
        self.cap2 = Capture(a.cam2, 2 if not a.cross_view else a.fps, (a.start + a.cam2_offset) if not a.cam2.startswith("rtsp") else 0, a.duration, not a.fast, "cam129") if a.cam2 else None
        if self.cap2: self.cap2.rate = a.replay_rate
        self.lane2 = None; self.H = None
        if self.cap2: self.cap2.start()
        self.lock = threading.Lock(); self.view = None; self.result = None; self.history = []; self.events = collections.deque(maxlen=40)
        self.timing = dict(capture_fps=0.0, count_secs=None, still_to_count=None, counts=0)
        self.rec = Recorder(self.run_dir, a); self.tray = None; self.still = None; self.lane = None
        self.status = "starting"; self.job = None; self.snap_req = None; self.manual = False; self.resume_auto = False; self.skin = 0.0; self.hand = False; self.hand_tag = False; self.blob = None; self.operator = None; self.unsure_period = None; self.reported = None; self.last_reads = None; self.cam2_q = []
        self.tips = TipLane(self.run_dir, a.tip_thr, a.tip_timeout, a.tip_device, a.tip_threads, self.log) if a.tip_head else None
        self.namer = NamerLane(self.run_dir, a.tip_timeout, a.tip_threads, self.log) if (a.namer and a.namer_mode == "lane") else None   # 0.4.3 lane (DINOv3 subprocess on the saved crops); 0.5.0 default = in-loop (live_loop --namer-npz)
        self.hx = TipLane(self.run_dir, a.new_hinge_thr, a.tip_timeout, a.tip_device, a.tip_threads, self.log, label="new hinge", key="hx", delta=HINGE_DELTA, prompt=HINGE_PROMPT, jsonl="hinge_new.jsonl", jpg_suffix="_hx", raw_count=True) if a.hx_lane and a.size_rule in ("x", "hinge") else None   # 0.5.0: off by default, the in-loop hinge read is the same model on the same crop (283/283 identical, 11-06)
        self.check_hist = []   # 0.5.1: every re-check on THIS tray (kept across fresh counts; cleared when the tray moves or on the Refresh button)
        self.resolve = None   # 0.5.1 re-check state (CHECK islands being read again)
        self.streamed = None   # 0.5.1: islands finalised early on the last read in flight (cleared by the full final)
        self.shown = None   # 0.5.0 display rule: the last FINAL (3-frame vote) per island + total; persists until the next final; new/unmatched islands blank

    def log(self, msg):
        line = time.strftime("%H:%M:%S ") + msg; self.events.appendleft(line)
        try:
            with open(os.path.join(self.run_dir, "events.log"), "a") as fh: fh.write(line + "\n")
        except Exception: pass

    def init_tray(self):
        frames = []
        t_end = time.time() + 30
        while len(frames) < self.a.tray_frames and time.time() < t_end:
            f, t, n = self.cap.latest()
            if f is not None and (not frames or n != frames[-1][1]): frames.append((f, n))
            time.sleep(0.3)
        if not frames: raise SystemExit(f"no frames from {self.a.source}: {self.cap.err}")
        if self.a.tray_polygon == "auto":
            d = TP.derive([f for f, _ in frames]); self.tray = d["polygon"]
            good = os.path.join(HERE, "runs", "last_good_tray_polygon_cam102.json")   # 11-06 guard: tools on the drape split it -> tiny hull (45 % vs 78 %)
            if d.get("area_frac", 0) >= 0.60: json.dump(d, open(good, "w"), indent=1, default=float)   # fallback file = demo-mount (42 in) outlines only
            if d.get("area_frac", 0) >= self.a.tray_min_frac: pass
            elif os.path.exists(good) and d.get("area_frac", 0) < self.a.tray_min_frac:
                small = d.get("area_frac", 0); d = json.load(open(good)); self.tray = d["polygon"]
                self.log(f"tray polygon from the drape covered only {small * 100:.0f} % of frame (tools on the drape?): using the last good polygon")
        else:
            self.tray = TP.load(self.a.tray_polygon); d = dict(polygon=self.tray)
        tp = os.path.join(self.run_dir, "tray_polygon.json"); json.dump(d, open(tp, "w"), indent=1, default=float)
        self.still = Stillness(self.tray, (frames[0][0].shape[1], frames[0][0].shape[0]), self.a.motion_thr, self.a.still_s)
        self.log(f"tray polygon: {len(self.tray)} points, {d.get('area_frac', 0) * 100:.0f} % of frame")
        return tp

    def reset_tray(self):
        """0.5.1 Reset tray (Sean 11-07): re-derive the drape polygon from the live camera now and hand it to the count loop (live_loop re-reads
        the file before its next frame, no model reload). Refuses (keeps the current polygon) if the drape reads under --tray-min-frac of the frame,
        e.g. tools, hands or a cart in the way - the same guard as at startup."""
        if getattr(self, "_tray_busy", False): return dict(ok=False, msg="already resetting")
        self._tray_busy = True
        try:
            frames = []; t_end = time.time() + 10
            while len(frames) < self.a.tray_frames and time.time() < t_end:
                f, t, n = self.cap.latest()
                if f is not None and (not frames or n != frames[-1][1]): frames.append((f, n))
                time.sleep(0.3)
            if not frames: return dict(ok=False, msg="no camera frames")
            d = TP.derive([f for f, _ in frames]); af = d.get("area_frac", 0)
            if af < self.a.tray_min_frac:
                self.log(f"reset tray refused: the drape read as {af * 100:.0f} % of frame (tools, hands or something on or over it?) - kept the current outline")
                return dict(ok=False, msg=f"Drape read as only {af * 100:.0f}% of the frame. Clear the drape (hands, tools) and press again.", area=af)
            tp = os.path.join(self.run_dir, "tray_polygon.json"); tmp = tp + ".tmp"; json.dump(d, open(tmp, "w"), indent=1, default=float); os.replace(tmp, tp)
            if af >= 0.60: json.dump(d, open(os.path.join(HERE, "runs", "last_good_tray_polygon_cam102.json"), "w"), indent=1, default=float)   # the fallback stays a 42 in (demo mount) outline
            with self.lock:
                self.tray = d["polygon"]; self.still = Stillness(self.tray, (frames[0][0].shape[1], frames[0][0].shape[0]), self.a.motion_thr, self.a.still_s)
            self.log(f"tray reset: {len(self.tray)} points, {af * 100:.0f} % of frame (count loop picks it up on its next frame)")
            return dict(ok=True, msg=f"Tray outline reset ({af * 100:.0f}% of frame).", area=af)
        finally: self._tray_busy = False

    def pts(self, n):   # source seconds of decoded frame n (files only; for scoring replays)
        return None if self.a.source.startswith(("rtsp", "dir:")) else round(self.a.start + (n - 1) / self.a.fps, 2)

    def cam2_for(self, job, t):
        """queue the zoom view's newest frame for this job (one per job; skipped when the zoom lane is still busy with an older one)"""
        if self.lane2 is None or not self.lane2.alive(): return
        f2, _, _ = self.cap2.latest()
        if f2 is None: return
        if self.lane2.busy is not None or self.cam2_q: self.log("cross-view: zoom lane busy, this count has no zoom read"); return
        self.cam2_q.append((job, f2, f"live_{int(t * 1000)}_cam129"))

    def cross_late(self, job):
        """the zoom read arrived after the wide count was final: annotate the shown result (and its history entry) now"""
        with self.lock:
            r = self.result
            if r is None or r.get("wall") is None or job.get("emitted_wall") != r.get("wall"): return
            cross_view(r, job["cam2"], self.H, hinge_max=self.a.hinge_max_views, rule_mode=self.a.gate_rule)
            for h in reversed(self.history):
                if h.get("wall") == r["wall"]:
                    h.update(cross=r.get("cross"), cross_late_s=round(job["cam2"]["t_done"] - h.get("wide_done", job["cam2"]["t_done"]), 2), total=r["total"]); break
            json.dump(self.history, open(os.path.join(self.run_dir, "history.json"), "w"), indent=1)
        self.log(f"cross-view: {r['cross']['disagree']} of {r['cross']['wide']} island(s) disagree (zoom read {job['cam2']['secs']} s)")

    def dev_state(self):
        """Dev page: per read, each island crop with hinge and tip boxes, from the heads' logs (last 600 lines)."""
        r = self.result or {}; frames = [x["frame"][:-4] for x in r.get("reads") or []]; out = {}
        for name, key in (("hinge_new.jsonl", "hinge"), ("tips.jsonl", "tips")):
            p = os.path.join(self.run_dir, name)
            if not os.path.exists(p): continue
            for l in open(p).readlines()[-600:]:
                j = json.loads(l)
                if j["frame"] in frames: out.setdefault(f"{j['frame']}|{j['island']}", dict(frame=j["frame"], island=j["island"], read=frames.index(j["frame"]) + 1))[key] = dict(n=j.get("tips"), boxes=j.get("boxes"))
        for v in out.values():
            for suf in ("_hx.jpg", ".jpg"):
                if os.path.exists(os.path.join(self.run_dir, "count_crops", f"{v['frame']}_i{v['island']}{suf}")): v["crop"] = f"{v['frame']}_i{v['island']}{suf}"; break
        return dict(items=sorted(out.values(), key=lambda v: (v["read"], v["island"])), frames=frames)

    def operator_truth(self, d):
        """listen sidecar (_eval/listen): "truth is N". Held for the current tray until the motion gate next goes still -> moving;
        shown beside the machine count, flagged when they differ, logged with the machine's sources (--operator-truth)."""
        n = int(d["n"]); r = self.result or {}
        rec = dict(kind="operator_truth", operator_n=n, t=d.get("t", time.time()), text=d.get("text", ""), wall=time.time(), frame=r.get("frame"),
                   machine_total=r.get("total"), sources=dict(gate=r.get("gate"), landmarks=r.get("lm_median"), hinge=r.get("hinge_total"), tips=r.get("tips_total"), hinge_new=r.get("hinge_new_total"), today=r.get("count_today")))
        with self.lock: self.operator = dict(n=n, t=rec["t"], text=rec["text"], since=time.time())
        if r and not r.get("provisional") and r.get("total") is not None and int(r["total"]) != n and self.last_reads and self.reported != (r.get("wall"), n):
            self.reported = (r.get("wall"), n); failrep.write(self.run_dir, r, n, self.last_reads, self.log)
        self.rec.note(rec)
        with open(os.path.join(self.run_dir, "operator_truth.jsonl"), "a") as fh: fh.write(json.dumps(rec) + "\n")
        self.log(f"operator truth {n}" + (f" (machine {r.get('total')})" if r else "")); return rec

    def count_now(self):
        """COUNT NOW button / space (0.4.2g, Sean 11-05): first press = count now AND hold (manual mode: movement, light changes and the
        stillness gate are ignored, no automatic recount replaces this count, operator truth is kept); second press = back to automatic
        (the next still period after a movement is counted as before)."""
        with self.lock:
            self.manual = not self.manual
            if not self.manual: self.resume_auto = True
        if self.manual: self.log("count now: manual hold ON (movement ignored until Count now is pressed again)"); return self.snapshot()
        self.log("count now: back to automatic"); return True

    def refresh_button(self):
        """The page's ↻ button: also clears this tray's check history (an operator decision)."""
        with self.lock: self.check_hist = []
        return self.refresh()

    def refresh(self):
        """0.5.1 refresh (Sean 11-07, button in the total card): clear the shown total + island numbers and go back to automatic; the tray as it
        stands is counted again as soon as it is still (no movement needed)."""
        with self.lock:
            self.shown = None; self.streamed = None; self.manual = False; self.refresh_req = True
        self.log("refresh: total cleared, back to automatic, recounting the tray as it stands"); return True

    def snapshot(self):
        """SNAPSHOT (button / space): count the tray NOW, ignoring the stillness gate — burst of --snap-frames frames --snap-gap s apart."""
        with self.lock:
            if self.snap_req is None and not (self.job and self.job["kind"] == "snapshot"): self.snap_req = time.time()
        self.log("snapshot requested"); return True

    def tips_ask(self, job, s1):
        """H155: queue the tip head for this read's islands at est >= --tip-min-est. Never raises into the count loop.
        0.5.0: also copies the read's own hinge + namer results into the job (the in-loop heads replace the lanes); runs with every lane off."""
        if self.tips is None and self.hx is None and self.namer is None and self.a.size_rule == "off" and not self.a.namer: return
        try:
            real = [e for e in s1["islands"] if not e.get("other")]; ri = len(job["reads"]) - 1; stem = os.path.splitext(os.path.basename(s1["frame"]))[0]
            for e in real:
                est = int(s1["total"]) if len(real) == 1 else island_read(e)
                if self.hx is None and self.a.size_rule in ("x", "hinge") and e.get("hinge") is not None:   # 0.5.0: the in-loop hinge read IS the "new hinge" read (same model, same crop) - no second pass
                    job.setdefault("tip_asked", set()).add((ri, e["j"])); job.setdefault("hx_res", {})[(ri, e["j"])] = dict(n=int(e["hinge"]), err=None, secs=e.get("hinge_secs")); job["hx_secs"] = round(job.get("hx_secs", 0.0) + float(e.get("hinge_secs") or 0.0), 2)
                if est >= self.a.tip_min_est:
                    job.setdefault("tip_asked", set()).add((ri, e["j"]))
                    for lane in (self.tips, self.hx):
                        if lane: lane.submit(job, ri, stem, e["j"], e.get("lm_boxes"), os.path.join(self.run_dir, "count_crops"))
            if self.namer:   # H215: every island, any size
                for e in real: self.namer.submit(job, ri, stem, e["j"], None, os.path.join(self.run_dir, "count_crops"))
            elif self.a.namer:   # 0.5.0 in-loop namer: the read carries each island's call
                for e in real:
                    if e.get("nm"): job.setdefault("nm_res", {})[(ri, e["j"])] = dict(cls=e["nm"].get("cls"), p=e["nm"].get("p_forceps"), model=e["nm"].get("model"), sim=e["nm"].get("sim"), err=None); job["nm_secs"] = round(job.get("nm_secs", 0.0) + float(e["nm"].get("secs") or 0.0), 2)
        except Exception as ex: self.log(f"tip request failed: {ex}")

    def tips_wait(self, job):
        """True while this job's final should hold for tip reads still out. Bounded by --tip-timeout from the moment the count itself was ready."""
        if job.get("void") or not any(l and job.get(f"{l.key}_pending", 0) > 0 and l.state == "ready" for l in (self.tips, self.hx, self.namer)): return False
        job.setdefault("tip_deadline", time.time() + self.a.tip_timeout)
        if time.time() < job["tip_deadline"]: return True
        self.log(f"tip head late: {job.get('tip_pending', 0) + job.get('hx_pending', 0)} crop(s) still out after {self.a.tip_timeout:g} s, count stands without them"); return False

    def shown_island(self, e):
        """One island as the page shows it after a final (0.5.0 display rule); 0.5.1 also uses it for an island that finalised early."""
        return dict(cx=e["cx"], cy=e["cy"], count=(1 if e.get("nm_other") else (e.get("count_shown") if e.get("count_shown") is not None else int(round(e["count"])))), other=bool(e.get("other")),
                    flag=bool(e.get("read_disagree") or e.get("namer_check") or (e.get("check_shown") and self.tips is not None)), reads=e.get("hinge_new_reads"), tool=e.get("tool"), tool_model=e.get("tool_model"), namer_check=e.get("namer_check"),
                    disagree=bool(e.get("read_disagree")))

    def recheck_info(self, m):
        """0.5.1 page: for a shown island being re-checked, its reads so far and the run of equal answers at the end (0-3) - the tile's 3 bubbles."""
        if not (m and self.resolve): return dict(rechecking=False)
        for it in self.resolve["islands"].values():
            if it["done"] is None and abs(it["cx"] - m["cx"]) < 1e-6 and abs(it["cy"] - m["cy"]) < 1e-6:
                q = it["seq"]; run = 0
                for v in reversed(q):
                    if v != q[-1]: break
                    run += 1
                return dict(rechecking=True, streak=min(3, run), seq=list(q))
        return dict(rechecking=False)

    def start_resolve(self, job):
        """0.5.1 re-check (Sean 11-07): an island whose 3 reads disagreed (CHECK) keeps being read on new frames while the tray stays still,
        until it gives the SAME answer 3 times in a row (its last final reads count toward the run). Resolved -> that value, the CHECK stays
        but greyed ('resolved'). Not resolved within --resolve-cap extra reads, or the tray moves / a hand comes in -> stays an orange CHECK."""
        if not self.a.resolve_checks or job.get("void"): return
        with self.lock:
            isl = [(i, e) for i, e in enumerate((self.shown or {}).get("islands") or []) if e.get("disagree") and not e.get("other")]
            if not isl: self.resolve = None; return
            self.resolve = dict(period=job.get("period"), kind=job["kind"], extra=0, last=0.0, t0=time.time(),
                                islands={i: dict(cx=e["cx"], cy=e["cy"], seq=list(e.get("reads") or []), done=None) for i, e in isl})
        self.log(f"re-check: {len(isl)} CHECK island(s) - reading again until 3 in a row (cap {self.a.resolve_cap})")

    def resolve_read(self, s1):
        """One re-check read (a single-frame count): append each CHECK island's value (one-to-one nearest island) and finish when every island
        has 3 equal values in a row, or at the cap."""
        rv = self.resolve
        if rv is None: return
        rv["extra"] += 1; src = s1.get("islands") or []; used = set()
        n_final = len((self.shown or {}).get("islands") or [])
        if n_final and len(src) != n_final:   # 0.5.1 (11-07): SAM 3 split / merged an island on this read - skip it; two such reads in a row = the tray really changed
            rv["odd"] = rv.get("odd", 0) + 1
            if rv["odd"] < 2:
                self.log(f"re-check: read {rv['extra']} saw {len(src)} islands (final had {n_final}) - skipped"); return
            self.finish_resolve(f"islands changed ({n_final} -> {len(src)}) on 2 reads in a row: fresh count")
            self._hist_keep = True   # the fresh count is the SAME tray: keep its check history
            if self.manual: self.snapshot()   # Count now hold: a fresh 3-read snapshot, stay in hold
            else: self.refresh()              # automatic: clear and recount the tray as it stands
            return
        for i, it in sorted(rv["islands"].items()):
            if it["done"] is not None: continue
            c = sorted((max(abs(x["cx"] - it["cx"]), abs(x["cy"] - it["cy"])), j) for j, x in enumerate(src) if j not in used); c = [q for q in c if q[0] < 0.08]
            if not c: continue
            j = c[0][1]; used.add(j); x = src[j]
            v = 1 if x.get("nm_other") else max(1, int(x.get("hinge") if x.get("hinge") is not None else round(x.get("count") or 0)))
            it["seq"].append(v)
            if len(it["seq"]) >= 3 and len(set(it["seq"][-3:])) == 1: it["done"] = v
        rv["odd"] = 0
        left = [i for i, it in rv["islands"].items() if it["done"] is None]
        if not left or rv["extra"] >= self.a.resolve_cap: self.finish_resolve("resolved" if not left else "cap")

    def finish_resolve(self, why):
        rv = self.resolve; self.resolve = None
        if rv is None: return
        with self.lock:
            sh = self.shown
            if sh is not None:
                for i, it in rv["islands"].items():
                    if it["done"] is None or i >= len(sh["islands"]): continue
                    e = sh["islands"][i]; old = e["count"]
                    e.update(count=it["done"], resolved=True, flag=False, reads=it["seq"]); sh["total"] = int(sh["total"] - old + it["done"])
        res = {i: (it["done"], it["seq"]) for i, it in rv["islands"].items()}
        with self.lock:
            for i, (d_, q_) in res.items():
                it = rv["islands"][i]; self.check_hist.append(dict(cx=it["cx"], cy=it["cy"], reads=list(q_), final=d_, why=why, wall=time.time()))
        self.log(f"re-check {why} after {rv['extra']} extra read(s), {time.time() - rv['t0']:.1f} s: " + "; ".join(f"island {i + 1}: {'-> ' + str(d) if d is not None else 'UNRESOLVED'} (reads {'/'.join(map(str, q))})" for i, (d, q) in res.items()))
        self.history.append(dict(kind="recheck", wall=time.time(), why=why, extra_reads=rv["extra"], secs=round(time.time() - rv["t0"], 2), islands=[dict(i=i, final=d, reads=q) for i, (d, q) in res.items()], total=(self.shown or {}).get("total"), version=VERSION))
        json.dump(self.history, open(os.path.join(self.run_dir, "history.json"), "w"), indent=1)

    def emit_partial(self, job, pp, shape):
        """0.5.1 islands one at a time (Sean 11-07): while the job's LAST read is in flight, each island that read has finished gets its final
        now - the same vote + tips + namer steps as emit() over the earlier reads plus this read's finished islands. Only islands the partial
        read contains are updated; the rest keep their last final (or stay blank) and the tray total waits for the full final, which replaces
        everything. Any failure just leaves the 0.5.0 behaviour."""
        try:
            done_ = pp.get("done") or []
            d = dict(final=int(sum(e["count"] for e in done_)), count_source="hinge", hinge_islands=[e["hinge"] for e in done_], namer_islands=[e["namer"] for e in done_],
                     orientation=[dict(state=e["state"], count=e["count"], count_f=float(e["count"]), flag=False, reason="", label=e["label"], centre=e["centre"]) for e in done_])
            s1 = summarise(d, shape); reads = job["reads"] + [s1]; s = gate_rule(vote(reads, self.a.vote), self.a.gate_rule)
            if self.a.size_rule != "off":
                for e in s.get("islands", []):
                    calls = [r_["islands"][k_].get("nm_other") for r_ in reads for k_ in range(len(r_["islands"])) if max(abs(r_["islands"][k_]["cx"] - e["cx"]), abs(r_["islands"][k_]["cy"] - e["cy"])) < 0.08 and r_["islands"][k_].get("nm")]
                    e["nm_other"] = bool(calls) and sum(bool(c_) for c_ in calls) > len(calls) / 2
                apply_tips(s, reads, dict(job.get("tip_res") or {}), self.a.size_rule, self.a.tip_min_est, dict(job.get("hx_res") or {}), set(job.get("tip_asked") or ()), final=True, band=self.a.hinge_band)
            if self.a.namer: apply_namer(s, reads, dict(job.get("nm_res") or {}))
            new = []
            for p in s1["islands"]:
                c = [q for q in ((max(abs(x["cx"] - p["cx"]), abs(x["cy"] - p["cy"])), x) for x in s.get("islands") or []) if q[0] < 0.08]
                if c: new.append(dict(self.shown_island(min(c, key=lambda q: q[0])[1]), early=True))
            with self.lock: self.streamed = dict(job=id(job), islands=new, n_done=len(done_), n_islands=pp.get("n_islands"), wall=time.time())
        except Exception as ex:
            self.log(f"stream fallback: {type(ex).__name__}: {ex}"[:160])

    def emit(self, job, done):
        """Show the vote over this job's reads so far; on done, also log it (history, recording, timings)."""
        if not job["reads"] or job.get("void"): return
        if done and self.tips_wait(job): done = False; job["await_tips"] = True; job.setdefault("tip_wait_t0", time.time())   # shown now, final when tips are in
        s1 = job["reads"][-1]; s = gate_rule(vote(job["reads"], self.a.vote), self.a.gate_rule); el = round(time.time() - job["still_since"], 2)
        if job.get("cam2") and self.H is not None: cross_view(s, job["cam2"], self.H, hinge_max=self.a.hinge_max_views, rule_mode=self.a.gate_rule)
        s["lean"] = None
        if self.a.lean_rule == "ratchet":   # H95b R1 (R2 with the zoom hinge when cross-view has it), on the last read's islands
            li = s1["islands"]; zh = {}
            for i, e in enumerate(li):   # zoom hinge of the shown island nearest to this read's island (cross-view annotates the shown ones)
                near = min(s.get("islands") or [], key=lambda x: (x["cx"] - e["cx"]) ** 2 + (x["cy"] - e["cy"]) ** 2, default=None)
                if near is not None and near.get("zoom_hinge") is not None: zh[i] = near["zoom_hinge"]
            fired = lean_ratchet(li, zh or None, shown=s["total"]); lift = sum(n - e for _, e, n, _ in fired)
            for i, est, new, r in fired:
                near = min(s.get("islands") or [], key=lambda x: (x["cx"] - li[i]["cx"]) ** 2 + (x["cy"] - li[i]["cy"]) ** 2, default=None)
                if near is not None: near["lean_ratchet"] = dict(est=est, new=new, r=r)
            if fired: s["lean"] = dict(fired=[dict(est=e, new=n, r=r) for _, e, n, r in fired], before=s["total"], lift=lift); s["total"] = int(s["total"] + lift)
        if self.a.size_rule != "off":   # H155 tips + CHECK + size rule, last step; any failure leaves today's count (0.5.0: runs without the tip lane - the hinge reads come from the count loop)
            try:
                for e in s.get("islands", []):   # 0.5.0 namer-first: an island whose reads the namer called non-forceps by majority counts 1 before any rule
                    calls = [r_["islands"][k_].get("nm_other") for r_ in job["reads"] for k_ in range(len(r_["islands"])) if max(abs(r_["islands"][k_]["cx"] - e["cx"]), abs(r_["islands"][k_]["cy"] - e["cy"])) < 0.08 and r_["islands"][k_].get("nm")]
                    e["nm_other"] = bool(calls) and sum(bool(c_) for c_ in calls) > len(calls) / 2
                apply_tips(s, job["reads"], dict(job.get("tip_res") or {}), self.a.size_rule, self.a.tip_min_est, dict(job.get("hx_res") or {}), set(job.get("tip_asked") or ()), final=done, band=self.a.hinge_band)
                if done and s.get("tips_missing"): self.log(f"tip fallback: {s['tips_missing']} island(s) at est >= {self.a.tip_min_est} have no usable head read, count {s['total']} stays on today's rule")
            except Exception as ex:
                s["tips_error"] = f"{type(ex).__name__}: {ex}"[:120]; self.log(f"tip fallback: {s['tips_error']}, count {s['total']} is today's rule")
        if self.a.namer:   # H215 island namer, LAST step: other tool = 1 + named; any failure leaves the count as it stands (0.5.0: calls come from the loop or the lane)
            try:
                apply_namer(s, job["reads"], dict(job.get("nm_res") or {}))
                if done and s.get("namer"): self.log(f"namer: {s['namer']['other']} other-tool island(s), total {s['namer']['before']} -> {s['namer']['after']}")
            except Exception as ex:
                s["namer_error"] = f"{type(ex).__name__}: {ex}"[:120]; self.log(f"namer fallback: {s['namer_error']}")
        s.update(kind=job["kind"], provisional=not done, n_reads=len(job["reads"]), planned=job["sent"] if done else job["planned"],
                 wall=time.time(), src_pts=job["reads"][0].get("src_pts"), count_secs=s1["secs"], still_to_count=el, period=job.get("period"),
                 reads=[dict(total=x["total"], secs=x["secs"], frame=os.path.basename(x["frame"]), skin=x.get("skin"), hand_tag=x.get("hand_tag")) for x in job["reads"]])
        job["emitted_wall"] = s["wall"]
        with self.lock:
            self.result = s; self.timing.update(count_secs=s1["secs"])
            if done:
                job["finished"] = True
                self.history.append(dict(kind=job["kind"], wall=s["wall"], src_pts=s["src_pts"], total=s["total"], first=job["reads"][0]["total"],
                                         mode_frames=s["vote"]["mode_frames"], frame_totals=s["vote"]["frame_totals"], n_reads=len(job["reads"]),
                                         no_rule=(s["rule"]["before"] if s.get("rule") else s.get("count_today", s["total"])), rule=bool(s.get("rule")), gate=s.get("gate"), lm=s.get("lm_median"), hinge=s.get("hinge_total"),
                                         skin=[x.get("skin") for x in job["reads"]], hand_tag=[x.get("hand_tag") for x in job["reads"]], first_frame=os.path.basename(job["reads"][0]["frame"]),
                                         today=s.get("count_today", s["total"]), tips=s.get("tips_total"), hinge_new=s.get("hinge_new_total"), tips_missing=s.get("tips_missing"), size_rule=s.get("size_rule"), tip_check=s.get("check_shown"), old_check=s.get("check"), tip_secs=job.get("tip_secs"), hx_secs=job.get("hx_secs"), tip_wait=(round(time.time() - job["tip_wait_t0"], 2) if job.get("tip_wait_t0") else 0.0),
                                         islands=[dict(est=e.get("est_today"), tips=e.get("tips"), tip_reads=e.get("tip_reads"), hinge_new=e.get("hinge_new"), hinge_new_reads=e.get("hinge_new_reads"), heads_failed=e.get("heads_failed"), shown=e.get("count_shown"), hinge=e.get("hinge"), read=e.get("count"), flag=e.get("tip_flag"), flag_apart=e.get("flag_apart"), flag_tips_over=e.get("flag_tips_over"), flag_today=e.get("tip_flag_today"), disagree=e.get("read_disagree"), nm_other=e.get("nm_other")) for e in s["islands"] if not e.get("other")],
                                         cross=s.get("cross"), wide_done=time.time(), lean=s.get("lean"), tools=s.get("tools"), namer=s.get("namer"), nm_secs=job.get("nm_secs"), island_tools=[dict(tool=e.get("tool"), model=e.get("tool_model"), p=e.get("tool_p"), calls=e.get("tool_calls"), before=e.get("count_before_namer"), check=e.get("namer_check")) for e in s.get("islands", [])],
                                         period=s["period"], secs=s1["secs"], still_to_count=el, job_secs=round(time.time() - job["t0"], 2), stages=[x.get("timing_s") for x in job["reads"]], n_islands=len(s["islands"]), version=VERSION, count_source=s1.get("count_source")))
                json.dump(self.history, open(os.path.join(self.run_dir, "history.json"), "w"), indent=1)
                self.timing.update(still_to_count=el, counts=self.timing["counts"] + 1)
                self.timing["snapshot_secs" if job["kind"] == "snapshot" else "auto_job_secs"] = round(time.time() - job["t0"], 2)
                if self.job is job: self.job = None
        if done:   # 0.5.0 display rule (Sean): what the page shows = the last FINAL per island; it stays until the next final replaces it
            with self.lock:
                self.shown = dict(total=int(s["total"]), wall=s["wall"], period=s.get("period"), frame=s.get("frame"), n_reads=len(job["reads"]), tools=s.get("tools"),
                                  islands=[self.shown_island(e) for e in s["islands"]]); self.streamed = None
        if done: self.rec.add(dict(s, lm=None, operator_n=(self.operator or {}).get("n")))
        if done: self.start_resolve(job)   # 0.5.1: CHECK islands keep being read until 3 in a row
        if done:   # 0.4.2d: an unsure island (hinge reads 2+ apart) gets one automatic recount (0.5.0: only with --unsure-recount); a final that differs from the operator gets a report
            if self.a.unsure_recount and s.get("unsure") and job.get("period") != self.unsure_period: self.unsure_period = job.get("period"); self.log("unsure island: hinge reads disagree, recounting once"); self.snapshot()
            op = self.operator
            if op and int(op["n"]) != int(s["total"]) and self.reported != (s["wall"], op["n"]): self.reported = (s["wall"], op["n"]); failrep.write(self.run_dir, s, int(op["n"]), job["reads"], self.log)
            self.last_reads = job["reads"]
        self.log(f"{job['kind']} {'final' if done else 'read'} {len(job['reads'])}/{s['planned']}: {s['total']} (this frame {s1['total']}, {s1['secs']} s; {el} s since {'still' if job['kind'] == 'auto' else 'press'})")

    def loop(self):
        tp = self.init_tray()
        self.lane = CountLane(self.a, self.run_dir, tp); self.log("count lane started (models loading)")
        if self.tips: self.tips.start()
        if self.hx: self.hx.start()
        if self.namer: self.namer.start()
        if self.a.cross_view and self.cap2:   # H87 cross-view doubt: the zoom view's frame of the same still period, its own lane and outline
            try:
                self.H = json.load(open(self.a.cross_view_h))["live"]
                fr2 = []; t_end = time.time() + 30
                while len(fr2) < self.a.tray_frames and time.time() < t_end:
                    f2, _, n2 = self.cap2.latest()
                    if f2 is not None and (not fr2 or n2 != fr2[-1][1]): fr2.append((f2, n2))
                    time.sleep(0.3)
                d2 = TP.derive([f for f, _ in fr2]); tp2 = os.path.join(self.run_dir, "tray_polygon_cam2.json"); json.dump(d2, open(tp2, "w"), indent=1, default=float)
                self.lane2 = CountLane(self.a, self.run_dir, tp2, tag="_cam2"); self.log(f"cross-view lane started (zoom outline {d2.get('area_frac', 0) * 100:.0f} % of frame)")
            except Exception as e: self.log(f"cross-view lane NOT started: {e}")
        last_n = -1; fps_t = time.time(); fps_n = 0; submitted_period = 0; still = False   # 0.5.1: read by the re-check block before the first decoded frame
        queue = collections.deque()   # frames waiting for the lane: (job, frame, stem, src_pts); one frame in flight at a time
        snap = None                   # snapshot burst being grabbed: dict(t0, grabbed=[...])
        auto = None                   # auto job still collecting frames from its still period
        while True:
            f, t, n = self.cap.latest()
            if f is not None and n != last_n:
                last_n = n; fps_n += 1
                was_moving = self.still.moving; still = self.still.update(f, t)
                if self.operator is not None and self.still.moving and not was_moving and not self.manual:
                    with self.lock: self.operator = None
                    self.log("operator truth released (tray moved)")
                if self.a.hand_gate > 0:   # hand gate: skin pixels in the central tray area (hand.py); a still hand passes the motion gate
                    self.skin = skin_fraction(f)
                    if self.a.hand_detector == "blob":   # H144 arm geometry: tags frames and logs; suspends only with --hand-action suspend
                        self.blob = hand_blob(f, self.tray if self.a.hand_in_tray else None); tag = self.blob["hand"]; hand = tag and self.a.hand_action == "suspend"
                        if tag != self.hand_tag:   # edges only: the intervals to pull or drop for training
                            self.log(f"hand {'tagged' if tag else 'gone'} (blob {self.blob['area']} px, radius {self.blob['radius']}, skin {self.skin * 100:.1f} %)" + (": counting suspended" if hand else ""))
                            with open(os.path.join(self.run_dir, "hand_tags.jsonl"), "a") as fh: fh.write(json.dumps(dict(hand=tag, wall=t, src_pts=self.pts(n), **{k: self.blob[k] for k in ("area", "radius")}, skin=round(self.skin, 4))) + "\n")
                        self.hand_tag = tag
                    else:   # the skin gate as before: always suspends
                        hand = self.skin >= self.a.hand_gate
                        if hand and not self.hand: self.log(f"hand in tray (skin {self.skin * 100:.1f} %): counting suspended, recording continues")
                    self.hand = hand
                with self.lock: self.view = f
                # automatic: one job per still period; first frame at once, then up to --auto-frames, one per --auto-gap s while still
                if self.resume_auto: self.resume_auto = False; submitted_period = self.still.period   # back to automatic: wait for the next still period
                if getattr(self, "refresh_req", False): self.refresh_req = False; self.resume_auto = False; submitted_period = -1   # 0.5.1 refresh: count this still period again
                if still and not self.manual and not self.hand and auto is None and self.still.period != submitted_period and self.lane.alive() and not queue and self.lane.busy is None and self.job is None:
                    submitted_period = self.still.period
                    auto = dict(kind="auto", period=submitted_period, still_since=self.still.still_since, t0=time.time(), planned=self.a.auto_frames, sent=0, reads=[], last_grab=0.0, closed=False)
                    self.job = auto; self.log(f"counting still period {submitted_period}")
                    if self.check_hist and getattr(self, "_hist_period", None) not in (None, submitted_period) and not getattr(self, "_hist_keep", False):
                        with self.lock: self.check_hist = []   # the tray moved since those checks: a new tray
                    self._hist_period = submitted_period; self._hist_keep = False
                    if self.resolve is not None: self.finish_resolve("stopped: new count")
                if self.hand:   # any frame of a vote with a hand in it voids that vote (still-collecting jobs only; finished ones stand)
                    for jb in [j for j in (auto, snap) if j is not None and not j.get("void") and not j.get("finished") and (not j["closed"] or j is snap) and not (j is snap and self.a.count_now_overrides_hand)]:   # 0.5.1 (Sean 11-07): Count now overrides the hand check
                        jb["void"] = True; jb["closed"] = True; n0 = len(queue)
                        kept = [q for q in queue if q[0] is not jb]; queue.clear(); queue.extend(kept); jb["sent"] = max(0, jb["sent"] - (n0 - len(kept)))
                        self.log(f"{jb['kind']} vote void: hand in tray ({n0 - len(kept)} queued frame(s) dropped)")
                    if snap is not None and snap.get("void"): snap = None
                if auto is not None and not auto["closed"]:
                    if self.still.period != auto["period"] or self.still.moving or snap is not None or self.snap_req is not None:
                        auto["closed"] = True   # tray moved (or a snapshot was asked for): vote over what was taken
                        if self.a.drop_short_counts and auto["sent"] < auto["planned"]:   # 0.5.1 (Sean 11-07): a count cut short never shows a 1- or 2-read "final" (one read cannot raise a CHECK)
                            auto["void"] = True; n0 = len(queue); kept = [q for q in queue if q[0] is not auto]; queue.clear(); queue.extend(kept); auto["sent"] = max(0, auto["sent"] - (n0 - len(kept)))
                            self.log(f"auto count cut short after {auto['sent']} of {auto['planned']} frame(s) ({'Count now' if (snap is not None or self.snap_req is not None) else 'tray moved'}): not shown")
                    elif auto["sent"] < auto["planned"] and time.time() - auto["last_grab"] >= self.a.auto_gap:   # frames FROM the still period, queued; the lane catches up
                        auto["sent"] += 1; auto["last_grab"] = time.time()
                        queue.append((auto, f, f"live_{int(t * 1000)}_cam102", self.pts(n), self.skin, self.hand_tag))
                        if auto["sent"] == 1: self.cam2_for(auto, t)
                        if auto["sent"] >= auto["planned"]: auto["closed"] = True
                # snapshot burst: grab frames --snap-gap apart from the moment of the request
                if self.snap_req is not None and snap is None and auto is not None:   # a snapshot supersedes queued (not yet counted) auto frames
                    kept = [q for q in queue if q[0] is not auto]; dropped = len(queue) - len(kept)
                    if dropped: queue.clear(); queue.extend(kept); auto["sent"] -= dropped; self.log(f"snapshot: {dropped} queued automatic frame(s) dropped")
                    auto["closed"] = True
                if self.snap_req is not None and snap is None:
                    snap = dict(kind="snapshot", period=self.still.period, t0=self.snap_req, still_since=self.snap_req, planned=self.a.snap_frames, sent=0, reads=[], grabbed=[], closed=False); self.snap_req = None
                if snap is not None and len(snap["grabbed"]) < snap["planned"] and time.time() >= snap["t0"] + len(snap["grabbed"]) * self.a.snap_gap:
                    snap["grabbed"].append((f, f"snap_{int(t * 1000)}_cam102", self.pts(n), self.skin, self.hand_tag))
                    if len(snap["grabbed"]) == 1: self.cam2_for(snap, t)
                    if len(snap["grabbed"]) == snap["planned"]:
                        for g in reversed(snap["grabbed"]): queue.appendleft((snap, *g))   # ahead of any auto frame
                        snap["sent"] = snap["planned"]; snap["closed"] = True; snap = None
            rv = self.resolve
            if rv is not None:   # 0.5.1 re-check: one new frame at a time, only while the same still period lasts and nothing else is counting
                if self.hand or self.still.moving or (rv["period"] is not None and self.still.period != rv["period"] and rv["kind"] == "auto"): self.finish_resolve("stopped: " + ("hand in tray" if self.hand else "tray moved"))
                elif f is not None and still and auto is None and snap is None and self.snap_req is None and not queue and self.lane.busy is None and self.lane.alive() and time.time() - rv["last"] >= self.a.auto_gap:
                    rv["last"] = time.time(); queue.append((dict(kind="resolve", reads=[], sent=1, planned=1, closed=True), f, f"chk_{int(t * 1000)}_cam102", self.pts(n), self.skin, self.hand_tag))
            if self.lane.busy is None and queue and self.lane.alive():
                job, fr, stem, sp, sk, ht = queue.popleft(); self.lane.submit(fr, stem); self.lane.busy.update(job=job, src_pts=sp, skin=sk, hand_tag=ht)
                if job["kind"] == "snapshot": self.job = job
            if self.lane2 is not None:
                r2 = self.lane2.poll()
                if r2 is not None:
                    jb = r2["job"]; jb["cam2"] = dict(summarise(r2["json"], (1080, 1920)), secs=round(r2["secs"], 2), t_done=time.time(), frame=r2["frame"])
                    if jb.get("finished"): self.cross_late(jb)
                if self.lane2.busy is None and self.cam2_q:
                    jb, fr2, stem2 = self.cam2_q.pop(0); self.lane2.submit(fr2, stem2); self.lane2.busy.update(job=jb)
            r = self.lane.poll()
            if r is not None:
                job = r["job"]; s1 = summarise(r["json"], f.shape if f is not None else (1080, 1920))
                if job.get("kind") == "resolve":   # 0.5.1 re-check read: feeds the CHECK islands only, never a vote / final
                    try: self.resolve_read(s1)
                    except Exception as ex: self.log(f"re-check failed: {type(ex).__name__}: {ex}"[:160]); self.resolve = None
                    pass
                else:
                    s1.update(frame=r["frame"], src_pts=r.get("src_pts"), secs=round(r["secs"], 2), skin=r.get("skin"), hand_tag=r.get("hand_tag")); job["reads"].append(s1); self.tips_ask(job, s1)
                    self.emit(job, job["closed"] and len(job["reads"]) >= job["sent"])
                    if (job.get("finished") or job.get("void")) and auto is job and len(job["reads"]) >= job["sent"]: auto = None
                    if job.get("void") and self.job is job and len(job["reads"]) >= job["sent"]: self.job = None
            if self.a.stream_islands and self.lane.busy and self.lane.busy.get("job") is not None:   # 0.5.1: the job's last read is in flight -> islands as they land
                jb = self.lane.busy["job"]
                if jb.get("kind") != "resolve" and jb.get("closed") and not jb.get("void") and jb["reads"] and len(jb["reads"]) == jb["sent"] - 1:
                    pp = self.lane.poll_partial()
                    if pp and len(pp.get("done") or []) != self.lane.busy.get("partial_n"):
                        self.lane.busy["partial_n"] = len(pp.get("done") or []); self.emit_partial(jb, pp, f.shape if f is not None else (1080, 1920))
            if auto is not None and not auto["closed"] and self.cap.eof and self.lane.busy is None and not queue: auto["closed"] = True   # source ended: vote over what was taken
            if auto is not None and auto["closed"] and not auto.get("finished") and not auto.get("await_tips") and len(auto["reads"]) >= auto["sent"]:
                if auto["sent"] == 0 or auto.get("void"):   # closed before its first frame (snapshot asked at the same moment)
                    if self.job is auto: self.job = None
                else: self.emit(auto, True)
                if not auto.get("await_tips"): auto = None
            for jb in (auto, self.job):   # H155: a final held for tips goes out when they are in, or at --tip-timeout
                if jb is not None and jb.get("await_tips") and not jb.get("finished") and not self.tips_wait(jb):
                    jb["await_tips"] = False; self.emit(jb, True)
                    if auto is jb: auto = None
            awaiting = any(jb is not None and jb.get("await_tips") for jb in (auto, self.job))
            if self.job is None and auto is not None: self.job = auto
            if time.time() - fps_t >= 2:
                self.timing["capture_fps"] = round(fps_n / (time.time() - fps_t), 1); fps_t = time.time(); fps_n = 0
            if not self.lane.alive():
                self.status = "count lane stopped (see count_lane.log)"
            elif self.cap.eof and self.lane.busy is None and not queue and not awaiting:
                self.status = "source ended"
            elif self.hand:
                self.status = "hand in tray"
            elif self.job is not None and self.job["kind"] == "snapshot" or snap is not None:
                self.status = "snapshot"
            elif self.manual:
                self.status = "counting" if (self.lane.busy or queue or awaiting) else "manual hold"
            else:
                self.status = "holding (motion in tray)" if self.still.moving else ("counting" if (self.lane.busy or queue or awaiting) else "still")
            time.sleep(0.02)

    # -------------------------------------------------------------------- views for the web page
    def jpeg(self, which="main", numbers=True, checks=True, outlines=True):   # numbers=False (operator page Numbers toggle, 11-03): outlines only, no island count circles
        with self.lock:
            f = self.view if which == "main" else None; r = self.result
        if which == "cam2":
            f2, _, _ = self.cap2.latest() if self.cap2 else (None, 0, 0)
            if f2 is None: return None
            return cv2.imencode(".jpg", cv2.resize(f2, (640, int(f2.shape[0] * 640 / f2.shape[1]))), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        if f is None: return None
        im = f.copy(); H, W = im.shape[:2]
        if self.tray: cv2.polylines(im, [np.array([[x * W, y * H] for x, y in self.tray], np.int32)], True, (90, 200, 255), 2)
        stale = bool(r) and self.still is not None and self.still.period != r.get("period")   # the tray moved since this count
        if r and outlines:   # island outlines from the counter masks (0.5.1: page Outlines toggle -> ?nooutline=1) of the counted frame (grey + labelled once the tray has moved since)
            qd = os.path.join(self.lane.out, "qq", os.path.splitext(os.path.basename(r["frame"]))[0])
            for mp in (glob.glob(os.path.join(qd, "f_*.png")) or glob.glob(os.path.join(qd, "m_*.png"))):   # 0.5.1: full SAM 3 masks when saved
                m = cv2.imread(mp, 0)
                if m is None: continue
                if m.shape[:2] != (H, W): m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)
                cs, _ = cv2.findContours((m > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(im, cs, -1, (140, 140, 140) if stale else (60, 230, 120), 3)
            for k, e in (enumerate(self.display_islands(r)["islands"], 1) if numbers else ()):
                if not checks: e = dict(e, flag=False)   # 0.5.1 Checks mode off (page toggle): no CHECK colour / text; flags still logged   # 0.5.0 display rule: a badge shows an island's last FINAL or stays blank
                c = (int(e["cx"] * W), int(e["cy"] * H)); col = (150, 150, 150) if (e.get("other") or stale) else (40, 160, 255) if e.get("flag") else (60, 230, 120)
                cv2.circle(im, c, 34, (20, 20, 20), -1); cv2.circle(im, c, 34, col if e.get("count") is not None else (90, 90, 90), 3)
                if e.get("count") is None: continue
                txt = "x" if e.get("other") else str(int(e["count"])); tw = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 1.3, 3)[0]
                cv2.putText(im, txt, (c[0] - tw[0] // 2, c[1] + tw[1] // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
                if e.get("flag"): cv2.putText(im, "CHECK", (c[0] - 42, c[1] + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 160, 255), 2, cv2.LINE_AA)
        if stale: cv2.putText(im, "outlines = LAST count, tray moved since", (40, H - 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (230, 230, 230), 3, cv2.LINE_AA)
        im = cv2.resize(im, (1280, int(H * 1280 / W)), interpolation=cv2.INTER_AREA)
        return cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes()

    def display_islands(self, r):
        """0.5.0 display rule (Sean, 11-06): outlines = the latest read's islands; each island's NUMBER = its last 3-frame FINAL (self.shown),
        matched by centre (vote.MATCH); an island with no matching final is blank; the total = the last final's total, until the next final.
        Provisional / per-read numbers are never shown. Call with the lock held or on a snapshot of self.result."""
        sh = self.shown; isl = []; stv = self.streamed; R = (r or {}).get("islands") or []
        def pair(src):   # 0.5.1 fix (11-07 replay): ONE-TO-ONE nearest match within vote.MATCH, so an island never borrows a close neighbour's number
            cand = sorted((max(abs(x["cx"] - e["cx"]), abs(x["cy"] - e["cy"])), i, j) for i, e in enumerate(R) for j, x in enumerate(src))
            out = {}; used = set()
            for d, i, j in cand:
                if d >= 0.08: break
                if i in out or j in used: continue
                out[i] = src[j]; used.add(j)
            return out
        ms = pair(stv["islands"]) if stv else {}   # an island that already finalised on the read in flight shows its new final at once
        mh = pair(sh["islands"]) if sh else {}     # else its last final (0.5.0 display rule)
        prov = bool(r and r.get("provisional")) and self.a.early_numbers   # 0.5.1 (Sean 11-07): a count is running - islands show their latest read
        planned = int((r or {}).get("planned") or 3)
        for i, e in enumerate(R):
            m = ms.get(i)   # finalised on the read in flight: solid at once
            if m is None and prov:   # early number: this island's latest read, faded, its reads as bubbles; a changed read = the reads disagree = CHECK
                rd = [int(v) for v in (e.get("hinge_new_reads") or []) if v is not None]
                oth = bool(e.get("nm_other") or e.get("other"))
                if oth or rd:
                    n_ = len(rd) if rd else int((r or {}).get("n_reads") or 1)
                    isl.append(dict(cx=e["cx"], cy=e["cy"], count=(1 if oth else max(1, rd[-1])), provisional=True, n_reads=min(n_, planned), planned=planned,
                                    flag=bool(rd and len(set(rd)) > 1), other=oth, tool=e.get("tool"), tool_model=e.get("tool_model"), reads=rd or None, namer_check=e.get("namer_check"),
                                    pending=False, resolved=False, rechecking=False))
                    continue
            m = m or mh.get(i)
            isl.append(dict(cx=e["cx"], cy=e["cy"], count=(m["count"] if m else None), flag=bool(m and m.get("flag")), other=bool(m and (m.get("other") or (m.get("tool") not in (None, "forceps") and not m.get("namer_check")))),
                            tool=(m or {}).get("tool"), tool_model=(m or {}).get("tool_model"), reads=(m or {}).get("reads"), namer_check=(m or {}).get("namer_check"), pending=m is None,
                            resolved=bool(m and m.get("resolved")), **self.recheck_info(m)))
        tp = int(sum(e["count"] for e in isl)) if (prov and isl and all(e.get("count") is not None for e in isl)) else None   # 0.5.1: provisional tray total (faded "≈" on the page)
        return dict(islands=isl, total_prov=tp, total=(sh["total"] if sh else None), tools=(sh or {}).get("tools"), final_wall=(sh or {}).get("wall"), n_reads=(sh or {}).get("n_reads"),
                    all_final=bool(isl) and all(not e["pending"] for e in isl), check_hist=[dict(h, when=time.strftime("%H:%M:%S", time.localtime(h["wall"]))) for h in self.check_hist[-12:]], recheck=(dict(extra=self.resolve["extra"], cap=self.a.resolve_cap, left=sum(1 for it in self.resolve["islands"].values() if it["done"] is None)) if self.resolve else None), streamed=(dict(n_done=stv["n_done"], n_islands=stv["n_islands"]) if stv else None), job_running=bool(r and r.get("provisional")) or bool(self.job and not self.job.get("finished")))

    def state(self):
        with self.lock:
            r = self.result; tm = dict(self.timing); hist = list(self.history[-30:]); disp = self.display_islands(r)
        st = self.still
        return dict(status=self.status, manual=self.manual, result=r, display=disp, version=VERSION, count_source=self.a.count_source, timing=tm, history=hist, events=list(self.events)[:15],
                    motion=round(st.energy, 2) if st else None, motion_thr=self.a.motion_thr, still_s=self.a.still_s,
                    recording=self.rec.dir, source=self.a.source, cam2=bool(self.cap2), median3=self.a.median3 or self.a.cascade != "off" or self.a.normalise != "off", cascade=self.a.cascade, normalise=self.a.normalise,
                    gate_rule=self.a.gate_rule, hand_gate=self.a.hand_gate, hand_detector=self.a.hand_detector, hand_action=self.a.hand_action, hand_tag=self.hand_tag, blob=self.blob, operator=self.operator, skin=round(self.skin, 4), hand=self.hand,
                    tip_head=(self.tips.state if self.tips else "off"), namer=(self.namer.state if self.namer else "off"), size_rule=self.a.size_rule if self.tips else "off", tip_secs=(self.tips.last_secs if self.tips else None), tip_failed=(self.tips.failed if self.tips else 0), hinge_new=(self.hx.state if self.hx else "off"), hinge_new_secs=(self.hx.last_secs if self.hx else None), hinge_new_failed=(self.hx.failed if self.hx else 0),
                    frames=self.cap.n, eof=self.cap.eof, lane=("alive" if self.lane and self.lane.alive() else "stopped"))


# ----------------------------------------------------------------------------------------------------------------------------- web
def serve(app, port, host="127.0.0.1"):
    page = lambda: open(os.path.join(HERE, "index.html"), "rb").read()   # fresh read per request (a bound .read served the page once, then blank)

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *x): pass

        def send(self, code, body, ctype):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def do_GET(self):
            p = urllib.parse.urlparse(self.path).path
            if p in ("/", "/index.html"): return self.send(200, page(), "text/html")
            if p == "/dev": return self.send(200, open(os.path.join(HERE, "dev.html"), "rb").read(), "text/html")   # dev mode: reads, labels, fast vs app count
            if p == "/api/dev": return self.send(200, json.dumps(app.dev_state(), default=float).encode(), "application/json")
            m_ = re.match(r"^/crop/([\w.-]+\.jpg)$", p)
            if m_ and os.path.exists(os.path.join(app.run_dir, "count_crops", m_.group(1))): return self.send(200, open(os.path.join(app.run_dir, "count_crops", m_.group(1)), "rb").read(), "image/jpeg")
            if p == "/api/state": return self.send(200, json.dumps(app.state(), default=float).encode(), "application/json")
            if p in ("/frame.jpg", "/cam2.jpg"):
                b = app.jpeg("main" if p == "/frame.jpg" else "cam2", numbers="nonum" not in urllib.parse.urlparse(self.path).query, checks="nocheck" not in urllib.parse.urlparse(self.path).query, outlines="nooutline" not in urllib.parse.urlparse(self.path).query)
                return self.send(200, b, "image/jpeg") if b else self.send(404, b"no frame", "text/plain")
            self.send(404, b"no", "text/plain")

        def do_POST(self):
            p = urllib.parse.urlparse(self.path).path
            if p == "/api/record/start": d = app.rec.start(); app.log(f"recording → {d}"); return self.send(200, json.dumps(dict(dir=d)).encode(), "application/json")
            if p == "/api/operator_truth":
                if not app.a.operator_truth: return self.send(404, b'{"error": "operator truth is off (start with --operator-truth)"}', "application/json")
                try: d = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)) or b"{}"); rec = app.operator_truth(d)
                except Exception as e: return self.send(400, json.dumps(dict(error=str(e))).encode(), "application/json")
                return self.send(200, json.dumps(rec, default=float).encode(), "application/json")
            if p == "/api/tray/reset": return self.send(200, json.dumps(app.reset_tray(), default=float).encode(), "application/json")   # 0.5.1
            if p == "/api/refresh": app.refresh_button(); return self.send(200, b'{"ok": true}', "application/json")   # 0.5.1
            if p == "/api/snapshot": app.count_now(); return self.send(200, b'{"ok": true}', "application/json")
            if p == "/api/record/stop": d = app.rec.stop(app.tray); app.log(f"recording saved: {d}"); return self.send(200, json.dumps(dict(dir=d)).encode(), "application/json")
            self.send(404, b"no", "text/plain")

    class S(socketserver.ThreadingMixIn, http.server.HTTPServer): daemon_threads = True; allow_reuse_address = True
    S((host, port), H).serve_forever()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, help="rtsp://..., a video file, or dir:FRAMES_FOLDER")
    ap.add_argument("--cam2", default="", help="second camera RTSP (picture-in-picture + recording only; never counted)")
    ap.add_argument("--out", default=os.path.join(HERE, "runs", time.strftime("%Y%m%d_%H%M%S")))
    ap.add_argument("--port", type=int, default=8780)
    ap.add_argument("--lean-rule", default="ratchet", choices=["ratchet", "off"], help="H95b R1 ratchet lean rule (default on; tray scenes): per island r = ratchet boxes (YOLO class 4) / max(est, 1); if 0.15 < r < 0.40 and est >= 4 -> max(est, hinge) (with --cross-view: also the zoom hinge). Held out: 10-24 -0.091, 10-29 -0.033, live -0.024, 10-27 0")
    ap.add_argument("--cross-view", action="store_true", help="H87 doubt flag (default off): count the zoom camera's frame of the same still period in a second lane, match islands through the tray-plane homography, show 'views disagree' per island. Never changes the count. Needs --cam2")
    ap.add_argument("--cross-view-h", default=os.path.join(H87_DIR, "H_live_cam129_to_cam102.json"), help="zoom -> wide homography JSON (key 'live'); default = the one H87 fitted on the 10-29 evening rig")
    ap.add_argument("--hinge-max-views", action="store_true", help="with --cross-view: hinge total = sum of max(wide, zoom) hinge per matched island inside median3 + gate-outlier (H87; default off, CHANGES the count)")
    ap.add_argument("--cam2-offset", type=float, default=0.0, help="file sources: seconds to add to --start for the --cam2 file (recordings start at slightly different times)")
    ap.add_argument("--operator-truth", action="store_true", help="accept POST /api/operator_truth {n, t, text} from the listen sidecar: hold the spoken count until the tray next moves, show it beside the machine count, flag a mismatch, log the pair (default off)")
    ap.add_argument("--lan", action="store_true", help="listen on all interfaces (0.0.0.0) so the iPad can open the page; default is this Mac only (127.0.0.1). Prints a warning")
    ap.add_argument("--fps", type=float, default=5.0, help="frames per second decoded for display + stillness")
    ap.add_argument("--start", type=float, default=0.0, help="file sources: start offset, s"); ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--fast", action="store_true", help="file sources: decode as fast as possible instead of real time")
    ap.add_argument("--min-area", type=int, default=3000, help="11-06 (H217): smallest island the count keeps, px AFTER the 4 px erode (live_loop --min-area). 3000 = as before; thin single tools on edge erode to 440-2940 px and were dropped although SAM 3 found them at 0.4-0.9. Raw islands under 1500 px are dropped earlier regardless");
    ap.add_argument("--tray-min-frac", type=float, default=0.60, help="0.5.1: smallest drape outline (fraction of frame) accepted at startup / Reset tray; below it the last good outline is kept. 0.60 suits the 42 in mount (drape ~78 %%); at 52 in the drape is ~50 %%, use 0.40");
    ap.add_argument("--tray-polygon", default="auto"); ap.add_argument("--tray-frames", type=int, default=5)
    ap.add_argument("--motion-thr", type=float, default=2.0, help="mean abs grey difference inside the tray above which the tray is moving")
    ap.add_argument("--still-s", type=float, default=1.0, help="seconds of stillness before counting")
    ap.add_argument("--sam3-device", default="auto", help="SAM 3 device: auto (0.5.0: cuda > mps > cpu), mps, cuda, cpu"); ap.add_argument("--counter-device", default="metal", help="delivered counter device (only with --count-source gate)")
    ap.add_argument("--count-source", default="hinge", choices=["hinge", "gate"], help="0.5.0 default hinge = hinge-led count (live_loop --count-source hinge): SAM 3 islands -> namer -> NoScale hinge boxes per island = the count; the delivered counter, orientation gate, blends and h74 are not run (H218 offline: never worse, 80.9 %% / 0.29 vs 78.9 %% / 0.33 on rig_cam102; 10-17 s per frame saved at 11-15 islands). gate = the 0.4.3 loop")
    ap.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=True, help="0.5.1 (default on): live_loop --overlap, the landmark detector (CPU) runs beside the namer + hinge (GPU); same outputs (checked on saved frames 11-07). --no-overlap = 0.5.0")
    ap.add_argument("--log-near", action=argparse.BooleanOptionalAction, default=True, help="0.5.1 (default on): live_loop --log-near, keeps landmark boxes scored 0.10-0.25 and hinge boxes 0.23-0.40 per island for the check-island inspector; counts unchanged (checked on saved frames 11-07)")
    ap.add_argument("--drop-short-counts", action=argparse.BooleanOptionalAction, default=True, help="0.5.1 (Sean 11-07): an auto count interrupted (Count now / tray moved) before its 3 frames is dropped, never shown as a final")
    ap.add_argument("--early-numbers", action=argparse.BooleanOptionalAction, default=True, help="0.5.1 (Sean 11-07): while a count runs, each island shows its latest read (faded, reads as bubbles) instead of blank; a read that differs = CHECK. Off = 0.5.0 'blank until final'")
    ap.add_argument("--resolve-checks", action=argparse.BooleanOptionalAction, default=True, help="0.5.1 (Sean 11-07): a CHECK island keeps being read on new frames until it gives the same answer 3 times in a row; then its CHECK turns grey (resolved). --no-resolve-checks = 0.5.0")
    ap.add_argument("--resolve-cap", type=int, default=9, help="0.5.1: most extra reads per re-check before the island stays an orange CHECK")
    ap.add_argument("--stream-islands", action=argparse.BooleanOptionalAction, default=True, help="0.5.1 (default on): on a job's last read, each island shows its final as soon as its hinge read lands (live_loop --partial); the total waits for the full final. --no-stream-islands = 0.5.0")
    ap.add_argument("--namer-mode", default="inloop", choices=["inloop", "lane"], help="0.5.0: inloop = namer runs inside live_loop BEFORE the hinge (one batched DINOv3 forward per frame; non-forceps islands skip the hinge). lane = the 0.4.3 subprocess lane on the saved crops (namer last)")
    ap.add_argument("--namer-npz", default="default", help="namer model for --namer-mode inloop ('default' = app/namer_model_h215.npz or NAMER_NPZ)"); ap.add_argument("--namer-device", default="auto"); ap.add_argument("--namer-guard", action="store_true", help="inloop: still run the hinge on non-forceps islands (0.4.3 guard: counter read >= 5 keeps the count + CHECK)")
    ap.add_argument("--hx-lane", action="store_true", help="0.5.0: run the separate 'new hinge' lane again (0.4.2c-0.4.3). Default off: the in-loop hinge read is the same model on the same crop (283/283 identical reads on 11-06), so the lane only doubled the runtime")
    ap.add_argument("--hinge-band", default="1,inf", help="0.5.0: island estimate band where the NoScale hinge read alone is the count, 'lo,hi' (hi exclusive). Default 1,inf = every size (H218). 3,13 = the 0.4.2f-0.4.3 rule (1-2 and 13+ keep the loop's estimate)")
    ap.add_argument("--unsure-recount", action="store_true", help="0.4.2d automatic snapshot recount when an island's hinge reads are 2+ apart (0.5.0 default off: the island is flagged CHECK instead; Sean's display rule)")
    ap.add_argument("--cascade", default="off", choices=["off", "zero-hinge", "h74", "none"], help="island classifier of the cascade: off (default, as run live 10-29), zero-hinge (H54: no hinge found -> other tool, shown not counted), h74 (H74 CLIP+DINOv2 probe: other if P(forceps) < 0.15 or no hinge; +~0.3 s per island on CPU), none (cascade path without a classifier)")
    ap.add_argument("--h74-check", action=argparse.BooleanOptionalAction, default=False, help="(0.5.0 default OFF: ~0.3 s per island, the namer replaces it; only on the --count-source gate path) H74 probe on every island as a doubt only: 'other tool?' when P(forceps) < 0.15; never changes the count (default on; ~0.3 s per island on CPU). --no-h74-check to skip")
    ap.add_argument("--vote", default="island", choices=["island", "last", "totals"], help="what a multi-frame count shows: island = per-island mode (default; with the gate-outlier rule it scores best: live 10-29 evening 0.61 vs last frame 0.63, CPU replay 0.93 vs 0.98), last = the last frame read (best WITHOUT the rule: 0.71 vs 0.73), totals = mode of the frame totals")
    ap.add_argument("--auto-frames", type=int, default=3, help="automatic mode: frames counted per still period (first at once, then one every --auto-gap s while the tray stays still, queued for the count lane); per-island mode")
    ap.add_argument("--auto-gap", type=float, default=1.0, help="seconds between the automatic mode's frames")
    ap.add_argument("--snap-frames", type=int, default=3, help="SNAPSHOT burst size"); ap.add_argument("--snap-gap", type=float, default=0.3, help="seconds between SNAPSHOT burst frames")
    ap.add_argument("--replay-rate", type=float, default=1.0, help="files only: play the recording at this speed (0.25 = a quarter); the count lane then behaves like a machine that much faster — used to score the CPU build as if it had GPU speed")
    ap.add_argument("--normalise", default="off", choices=["off", "detected"], help="tips-down step of the cascade. off (default; H70: the detected flip cost a tool on a 9-stack live) or detected (flip 180 deg when detected tips sit in the upper half)")
    ap.add_argument("--old-hinge", action="store_true", help="H162 switch: put e11 back inside the old count. Default = new hinge h152a s42, tips-down, every size; it fires on forks, foreign tools are handled elsewhere.")
    ap.add_argument("--median3", action=argparse.BooleanOptionalAction, default=True, help="hinge head + three-way median (default on: what Sean ran live on 10-29); --no-median3 = gate + ring blend")
    ap.add_argument("--gate-rule", default="hinge", choices=["hinge", "off"], help="H71 gate-outlier rule on the count's tray totals: gate <= both others by 2+ -> show the hinge total (default hinge; off = median3 as shown live on 10-29)")
    ap.add_argument("--hand-gate", type=float, default=0.03, help="skin-pixel fraction (central tray area) at or above which a hand is in the tray: no counting or voting, a vote with a hand frame is void; recording continues. 0 = off")
    ap.add_argument("--hand-detector", default="blob", choices=["skin", "blob"], help="skin (default, as before): --hand-gate fraction, always suspends. blob (H144): hand.hand_blob, arm geometry, ignores gold stacks; follows --hand-action. --hand-gate 0 turns both off")
    ap.add_argument("--hand-in-tray", action=argparse.BooleanOptionalAction, default=True, help="0.5.1: the blob hand check looks inside the tray outline only (entry = the outline's edge); --no-hand-in-tray = the old central-columns area (carpet above/below the drape read as a hand at 52 in)")
    ap.add_argument("--count-now-overrides-hand", action=argparse.BooleanOptionalAction, default=True, help="0.5.1 (Sean 11-07): a Count now snapshot is never voided by the hand check (the operator decided the tray is ready)")
    ap.add_argument("--hand-action", default="tag", choices=["tag", "suspend"], help="with --hand-detector blob: tag (default) = keep counting, log the interval to hand_tags.jsonl and mark the reads for training; suspend = no counting or voting, as the skin gate")
    ap.add_argument("--hinge-device", default="auto", help="hinge head device: auto (0.5.0: cuda > mps > cpu; H218 timing results/h218_speed/hinge_timing.json), cpu, mps, cuda"); ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--namer", action=argparse.BooleanOptionalAction, default=True, help="H215 (0.5.0 default ON, in-loop, namer first; --no-namer = off): island namer (DINOv3-L + LR) on every island crop; a non-forceps island counts 1 and is named in the tool list; islands the counter reads >= 5 are never collapsed (CHECK). Needs --tip-head (saved crops). --no-namer = 0.4.2g behaviour")
    ap.add_argument("--tip-head", action=argparse.BooleanOptionalAction, default=False, help="H155 (0.5.0 default OFF: H218 offline, Tip Live as counter or flag adds nothing - flag precision 0.30 on rig_cam102, median(NoScale, tips, est) +0.004 MAE; ~1.5 s per island saved. --tip-head restores it): H116 all-tips head s42 per island at est >= --tip-min-est, on a tips-down crop rotated for this head only (H149). Tips are logged per island; the page's CHECK becomes tips > count, the old CHECK conditions are still logged. Any head failure: today's count, logged. --no-tip-head = as before")
    ap.add_argument("--size-rule", default="hinge", choices=["hinge", "x", "tips", "off"], help="needs --tip-head. x (default, H157/H158): island est 5-12 -> median(new hinge, tips, today's estimate), below 5 and 13+ keep today's rule, a failed head leaves today's count; per stack <=12 0.390 -> 0.175 [delta -0.313, -0.124]. tips (H155): est 9-12 -> voted tips, no new hinge. off: tips and CHECK only")
    ap.add_argument("--tip-min-est", type=int, default=None, help="heads and CHECK run on islands with an estimate at or above this; default 5 with --size-rule x, else 6")
    ap.add_argument("--new-hinge-thr", type=float, default=0.40, help="H158: h152a s42 hinge threshold")
    ap.add_argument("--tip-thr", type=float, default=0.27); ap.add_argument("--tip-device", default="cpu"); ap.add_argument("--tip-threads", type=int, default=4)
    ap.add_argument("--tip-timeout", type=float, default=15.0, help="seconds a crop may take, and a count's final may wait for its tips; past it the count stands as today's and it is logged")
    a = ap.parse_args()
    if not a.tip_head and a.size_rule in ("x", "tips"): a.size_rule = "off"   # 0.5.0: size rule "hinge" no longer needs the tip lane (the hinge reads come from the loop)
    if a.tip_min_est is None: a.tip_min_est = 1 if a.size_rule == "hinge" else (5 if a.size_rule == "x" else 6)
    lo, hi = a.hinge_band.split(","); a.hinge_band = (int(lo), float("inf") if hi.strip() in ("inf", "") else int(hi))
    if a.count_source == "hinge" and not a.median3: raise SystemExit("--count-source hinge needs the hinge head (--median3)")
    if a.sam3_device == "auto":
        try:
            import torch; a.sam3_device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        except Exception: a.sam3_device = "cpu"
    if a.replay_rate != 1:   # slowed replay: stillness and frame gaps are meant in VIDEO seconds, so scale them to wall seconds
        if a.source.startswith(("rtsp", "dir:")): raise SystemExit("--replay-rate is for video files only")
        a.still_s /= a.replay_rate; a.auto_gap /= a.replay_rate; a.snap_gap /= a.replay_rate
        print(f"replay at {a.replay_rate}x: still {a.still_s:.1f} s, auto gap {a.auto_gap:.1f} s, snapshot gap {a.snap_gap:.1f} s (wall)", flush=True)
    def _quit(*_): raise KeyboardInterrupt   # SIGTERM / SIGINT (background shells ignore SIGINT by default) -> same clean shutdown
    signal.signal(signal.SIGTERM, _quit); signal.signal(signal.SIGINT, _quit)
    import socket
    host = "0.0.0.0" if a.lan else "127.0.0.1"
    try: socket.create_server((host, a.port)).close()   # fail fast: never run a counter nobody can see
    except OSError: raise SystemExit(f"port {a.port} is in use (another app.py running?): stop it or pass --port")
    app = App(a)
    if a.lan: print(f"WARNING --lan: the page is reachable by ANY device on this network at http://<this-mac>:{a.port}/ (no password). Use only when Sean chooses to show it.", flush=True)
    threading.Thread(target=serve, args=(app, a.port, host), daemon=True).start()
    print(f"TrayVision {VERSION}: http://127.0.0.1:{a.port}/   run dir {app.run_dir}", flush=True)
    try: app.loop()
    except KeyboardInterrupt: pass
    finally:
        if app.rec.dir: app.rec.stop(app.tray)
        if app.lane: app.lane.stop()
        if app.tips: app.tips.stop()
        if app.hx: app.hx.stop()
        if app.namer: app.namer.stop()
        if app.lane2: app.lane2.stop()   # the cross-view lane too (it was left running once, 2026-10-30)


if __name__ == "__main__":
    main()
