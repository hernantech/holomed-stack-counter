"""pipeline.py - source switching, the counting worker, overlay layers and the MJPEG publisher.

The worker is live_feed.main's loop (RF-DETR masks -> stack_components -> match -> gate -> lc.count -> Track.update ->
overlay) run on the newest frame of the current source, on its own thread; the video never waits for it. The overlay is
drawn by live_feed.overlay once per result onto a flat background (a "layer") and composited on every live frame.
"""
import argparse
import itertools
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

import overlay_draw as OD
import recorder as REC
import sources as S
from overlay_draw import BG, BOX_HI, BOX_LO, BOX_T, HEAT_ALPHA, HEAT_LO, PALETTE, QUENTIN, QUINN, RING_T  # noqa: F401  (drawing constants)

# the modules this one calls into must be the matching versions (an app started while files were being edited once crashed at
# its first update on a missing method): check what is used, at import, so a mix fails before any source starts
if getattr(REC, 'API', 0) != 2 or not all(hasattr(REC.Recorder, m) for m in ('start', 'stop', 'push', 'on_result', 'note', 'status')):
    raise ImportError(f'recorder.py does not match pipeline.py (API {getattr(REC, "API", None)}): restart from a consistent checkout')
if not hasattr(S._Base, 'ref_of') or not all(hasattr(S.FfmpegSource, m) for m in ('set_raw', 'ensure_probed')):
    raise ImportError('sources.py does not match pipeline.py: restart from a consistent checkout')

HERE = os.path.dirname(os.path.abspath(__file__))
MAC = os.path.dirname(HERE)
for _p in (HERE, MAC):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import macshim  # noqa: E402  (paths + the counter table; the heavy install() happens in the worker)
import modelzoo  # noqa: E402
OUT = os.path.join(macshim.OUT, 'gui')     # deployment/out/gui in a checkout; <data root>/out/gui in the packaged app


def clean(o):
    """NaN/inf -> None and numpy scalars -> python, so the output is strict JSON (browsers reject NaN)."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if hasattr(o, 'item') and not isinstance(o, (str, bytes)):
        o = o.item()
    if isinstance(o, float) and (o != o or o in (float('inf'), float('-inf'))):
        return None
    return o


def jdump(o):
    return json.dumps(clean(o), indent=1)


def put_segs(im, org, segs, scale=0.7):
    """Outlined text in several colours, left to right: segs = [(text, bgr), ...]."""
    x, y = org
    for txt, col in segs:
        cv2.putText(im, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(im, txt, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, col, 2, cv2.LINE_AA)
        x += cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]


def heat_patch(v):
    """viz density (96x96, sums to ~ the count) -> the blend patch over its ROI square (overlay_draw.heat_patch)."""
    return OD.heat_patch(v, S.W, S.H)


def summarize_viz(track, v):
    mean = lambda xs: round(float(np.mean(xs)), 2) if xs else None      # None: that family of heads is not in the selected counter
    return dict(track=track, boxes=len(v['boxes']), rings=sum(b[4] > RING_T for b in v['boxes']),
                set_quinn=mean([h['set'] for h in v['points'] if h['head'].startswith('quinn')]),
                set_quentin=mean([h['set'] for h in v['points'] if h['head'].startswith('quentin')]),
                dens_sum=round(float(np.sum(v['density'])), 2), roi=[round(x, 1) for x in v['roi']])


class Result:
    """One counter/mask update, tied to the source generation it was computed in."""
    _ids = itertools.count(1)

    def __init__(self, gen, line, recs, head, inst_c, src_label, frame_seq, viz):
        self.gen, self.line, self.recs, self.head, self.inst_c = gen, line, recs, head, inst_c
        self.uid = next(Result._ids)                                # the recorder's sidecar logs each new result once
        self.stack_tags = []                                        # clean overlay: [dict(x, y, text, kind, color)] in 0..1 coords
        self.src_label, self.frame_seq, self.t = src_label, frame_seq, time.monotonic()
        self.viz = viz                                              # [(track id, the counter's viz dict)]
        self.vsum = [summarize_viz(t, v) for t, v in viz]
        self.heat = [h for h in (heat_patch(v) for _, v in viz) if h]
        self.stack_cs = [cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] for _, m in recs]   # outlines, per stack
        self.src_ref, self.applied_ref = None, None                 # the source frame it was computed on / shown from (labels)
        self.layers, self.lock = {}, threading.Lock()               # toggle key -> (layer bgr, bool mask), built lazily


def add_args(ap):
    """Pipeline options shared by the web app (app.py) and the Qt app (qt_app.py)."""
    ap.add_argument('--source', default='cam102', help='cam102 | cam129 | file:<video or frames dir> | none')
    ap.add_argument('--no-counter', dest='counter', action='store_false', help='start with the counter off (masks only)')
    ap.add_argument('--classes', default='forcep,forcep_stack,fork,retractor,scalpel,suction,tweezer',
                    help='classes grouped into stacks for the 7-class default model (registry models group their own classes)')
    ap.add_argument('--mask-model', default=modelzoo.DEFAULT_ID, help='segmenter for the stack masks: an id from the registry (switchable at runtime)')
    ap.add_argument('--counter', dest='counter_heads', default=macshim.DEFAULT_COUNTER, choices=[c['id'] for c in macshim.COUNTERS],
                    help='which heads are averaged: pool_v1 (all six), quinn_x3, quentin_last_x3 or one head (switchable at runtime)')
    ap.add_argument('--device', default=None, choices=[d['id'] for d in macshim.DEVICES],
                    help="the counter's device (switchable at runtime): cpu, or metal = CoLSR's forward on the Apple GPU, the rest on "
                         "the CPU within --threads (falls back to cpu without a usable GPU). Default: $HOLOMED_DEVICE, else "
                         "macshim.APP_DEVICE (metal)")
    ap.add_argument('--overlap', dest='overlap', action='store_true', default=True,
                    help="while CoLSR runs for one frame, compute the next frame's masks (default on): the next update starts with its "
                         "masks ready. Metal: during the GPU forward, with the mask model's usual threads; cpu: during the CPU forward, "
                         "with a 1-thread copy of the mask model (the thread budget). The masks never overlap the heads")
    ap.add_argument('--no-overlap', dest='overlap', action='store_false', help='masks then count, one frame at a time (to compare)')
    ap.add_argument('--overlap-max-age', type=float, default=0.0,
                    help='seconds: prefetched masks whose frame is older than this when the next update starts are dropped. 0 = auto: '
                         '1.5 x the median time of the last counts, at least 3 s (a prefetched frame normally ages by the post-processing '
                         'and heads, about half an update; a pause, stall or warm-up makes it much older)')
    ap.add_argument('--registry', default=modelzoo.REGISTRY, help='mask-model registry json (see modelzoo.py)')
    ap.add_argument('--mask-cache', type=int, default=3, help='loaded mask models kept in memory (switching back to one is instant)')
    ap.add_argument('--min-rings', type=int, default=2)
    ap.add_argument('--min-area', type=int, default=4000)
    ap.add_argument('--n', type=int, default=9, help='causal median over the last N unoccluded updates (pre-registered 9)')
    ap.add_argument('--mask-period', type=float, default=2.0, help='min seconds between RF-DETR-only updates (counter off); keeps CPU low')
    ap.add_argument('--count-period', type=float, default=0.0, help='min seconds between counter updates (0 = back to back, freshest overlay)')
    ap.add_argument('--threads', type=int, default=None,
                    help=f'compute threads: torch / OpenMP for the counter (also OpenBLAS), the mask model\'s ONNX Runtime pool (at most 4) and '
                         f'cv2 (at most 3). Default: $OMP_NUM_THREADS if set, else {DEFAULT_THREADS} = floor({BUDGET_FRACTION} x {NCPU} cores) - '
                         f'{RESERVE}; values above {BUDGET} are clamped (the app stays under {BUDGET_FRACTION:.0%} of the machine)')
    ap.add_argument('--torch-threads', dest='threads', type=int, help=argparse.SUPPRESS)       # the old name of --threads
    ap.add_argument('--cv-threads', type=int, default=None, help=argparse.SUPPRESS)              # default: min(3, threads)
    ap.add_argument('--no-record-raw', dest='record_raw', action='store_false',
                    help='do not copy the camera stream (raw.mp4) while recording; labels are always written')
    ap.add_argument('--record-video', action='store_true', help='also burn the overlay into labelled.mp4 while recording')
    ap.add_argument('--record-res', default=REC.DEFAULT_RES, choices=list(REC.RES), help='resolution of the labelled video')
    ap.add_argument('--record-fps', default=REC.DEFAULT_FPS, choices=list(REC.FPS_MODES),
                    help="frame rate of the labelled video: the source's own (camera 20, a file's fps), or 24 / 30 (frames repeated)")
    ap.add_argument('--record-backend', default='auto', choices=list(REC.BACKENDS),
                    help='labelled-video encoder: ffmpeg (h264_videotoolbox, fragmented mp4) or cv2 (AVFoundation); auto = ffmpeg if found')
    ap.add_argument('--start-paused', action='store_true', help='models loaded but no inference until Run is pressed (the power switch)')
    ap.add_argument('--start-off', action='store_true', help='no model loaded until Run is pressed (the power switch)')
    ap.set_defaults(clean_overlay=False)       # the Qt app sets it: outlines only on the video, labels drawn by Qt


POWER_STATES = ('running', 'paused', 'off')
# The CPU rule: the whole app (python + its ffmpeg children) never takes more than 80 % of the machine, as a peak over 1 s
# samples, so the rest of the Mac keeps 20 %. The counter's torch threads are the one big knob: budget = floor(0.8 * cores);
# RESERVE cores of that are left for what runs beside the torch threads during an update (the counter's orientation-field
# thread, the decoder, the publisher, a recording's encoder, the UI: measured about 1.5 cores in the README's peak table).
NCPU = os.cpu_count() or 8
BUDGET_FRACTION = 0.8
RESERVE = 2
BUDGET = max(1, int(BUDGET_FRACTION * NCPU))                   # 8 of 10 cores on an M1 Max
DEFAULT_THREADS = max(1, min(NCPU - 1, BUDGET - RESERVE))       # 6 on an M1 Max, 4 on an 8-core Mac, 10 on a 16-core
_THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def _ema(old, new, k=0.3):
    return new if old is None else (1 - k) * old + k * new


def thread_budget(a, log=None):
    """Resolve --threads into (torch, ort, cv2) counts and put them in the environment, BEFORE torch is imported (OpenMP and
    OpenBLAS read their variables at load). --threads wins over the environment; without it $OMP_NUM_THREADS (heavy.sh,
    a shell) wins over DEFAULT_THREADS. Anything above BUDGET is clamped (the rule), above DEFAULT_THREADS warned about.
    KMP_BLOCKTIME (how long an idle OpenMP thread spins before it sleeps; libomp's default is 200 ms) defaults to 0: with
    CoLSR's thousands of small kernels per forward the spinning doubled the counter's CPU seconds for no speed (README).
    ort_pf_cpu: ORT threads for the overlap's mask prefetch on the cpu device, which runs beside the torch threads of the CoLSR
    forward and the orientation-field thread: what the budget leaves, at least 1 and at most ort.
    Returns dict(torch, ort, ort_pf_cpu, cv2, budget, ncpu, note)."""
    n, note = a.threads, None
    if n is None:
        try:
            n = int(os.environ.get('OMP_NUM_THREADS') or 0) or DEFAULT_THREADS
        except ValueError:
            n = DEFAULT_THREADS
    n = max(1, n)
    if n > BUDGET:
        note = f'--threads {n} clamped to {BUDGET}: the app must stay under {BUDGET_FRACTION:.0%} of {NCPU} cores'
        n = BUDGET
    elif n > DEFAULT_THREADS:
        note = f'--threads {n}: above the default {DEFAULT_THREADS}, the app can peak over {BUDGET_FRACTION:.0%} of {NCPU} cores while recording'
    if note and log:
        log(note)
    for k in _THREAD_ENV:
        os.environ[k] = str(n)
    os.environ.setdefault('KMP_BLOCKTIME', '0')
    cv = a.cv_threads if a.cv_threads is not None else min(3, n)
    ort = min(4, n)
    return dict(torch=n, ort=ort, ort_pf_cpu=max(1, min(ort, BUDGET - n - 1)), cv2=max(1, cv), budget=BUDGET, ncpu=NCPU, note=note)


class Pipeline:
    def __init__(self, a, frame_cb=None):
        """frame_cb(bgr): receive every composed frame (a.stream_w wide) instead of encoding the MJPEG stream (Qt app)."""
        self.a, self.frame_cb = a, frame_cb
        self.classes = tuple(c for c in a.classes.split(',') if c)
        self.src, self.src_kind = None, None
        self.gen, self.result = 0, None
        self.counter_on, self.masks_on, self.overlay_on, self.inst_on = a.counter, True, True, True
        self.boxes_on, self.points_on, self.heat_on, self.minp = True, True, False, 0.2
        self.threads = thread_budget(a, log=S.log)                   # env set here, before the worker imports torch
        self.rt = dict(masker='loading', counter='off' if not a.counter else 'pending', device=None, error=None, load_s={},
                       threads=f"counter {self.threads['torch']}, masks {self.threads['ort']}, cv2 {self.threads['cv2']} "
                               f"(cap {self.threads['budget']} of {self.threads['ncpu']} cores)")
        self.counter_sel = a.counter_heads                           # which heads are averaged (macshim.COUNTERS id)
        self.device_sel = (a.device or macshim.app_device_name()).strip().lower()   # the counter's device (cpu | metal)
        self.dev_opts = [dict(d, available=None, reason='') for d in macshim.DEVICES]   # availability is known once torch loads
        self._dev_req = False                                        # set_device asked for a counter reload on device_sel
        self._trim_req = False                                       # Pause asked for the GPU cache to be emptied
        # the overlap (--overlap): while CoLSR runs for frame N, a thread computes frame N+1's masks; update N+1 takes them
        self.overlap = bool(getattr(a, 'overlap', True))
        self._pf = None                     # the stored prefetch: frame, seq, capture time, masks + what it is valid for
        self._pf_arm = None                 # set by _update for the forward hook: the prefetch to start (one per update)
        self._pf_epoch = 0                  # bumped by power and recording changes: a stored prefetch from before is dropped
        self._pf_masker = None              # cpu device: (mask_id, 1-thread masker) for the prefetch beside the CPU forward
        self._fwd_s, self._pf_masks_s = None, dict(cpu=None, gpu=None)   # running averages for the just-in-time start
        self.pf_stats = dict(prefetched=0, sequential=0, dropped={}, skipped={}, wait_s=[])
        self.res_t, self.lat_s = [], []     # result times (monotonic) and frame capture -> result seconds, last 30
        self.entries, reg_problem = modelzoo.load_registry(a.registry, self.classes)
        if reg_problem:
            self.rt['error'] = reg_problem
            S.log(reg_problem)
        bad = [e for e in self.entries if e['id'] == a.mask_model and not e['enabled']]
        if a.mask_model not in {e['id'] for e in self.entries} or bad:
            raise SystemExit(f"--mask-model {a.mask_model}: " + (bad[0]['reason'] if bad else
                             'unknown; options: ' + ', '.join(e['id'] + ('' if e['enabled'] else ' (disabled)') for e in self.entries)))
        # one piece of model compute at a time: an update (masks + counter), a counter load, a mask model's build + warm-up. The
        # old model used to keep counting while a new one warmed up; that stacked ORT's 4 threads on torch's 6 and broke the
        # 80 % rule, so a load now waits for the update in flight and the next update waits for the load (the video plays on).
        self.compute = threading.Lock()
        self.mm = modelzoo.MaskerManager(self.entries, threads=self.threads['ort'], cache=a.mask_cache, on_activate=self._mask_activated, log=S.log,
                                         lock=self.compute)
        # the power switch: running (inference), paused (models in RAM, worker blocked), off (models unloaded, worker blocked)
        self.power = 'off' if a.start_off else 'paused' if a.start_paused else 'running'
        self.run_ev = threading.Event()                              # set = the worker may run updates
        if self.power == 'running':
            self.run_ev.set()
        self._unload_req, self._power_t0 = False, None
        self.power_info = dict(state=self.power, since=time.time(), pending=None, first_update_s=None, unload_s=None,
                               rss_before_gb=None, rss_after_gb=None, load_s=None)
        if self.power == 'off':
            self.rt['masker'] = 'unloaded'
        else:
            self.mm.select(a.mask_model)                             # starts loading once macshim is installed (the loader waits on mm.gate)
        self.switch, self._sw_t0 = None, 0.0                         # the last selector change: what, how long it took
        self._raw, self._tl = None, threading.RLock()                # the last counter result before the selection; guards self.tracks
        self.tracks, self.track_gen = [], None
        self.rate, self.n_updates = [], 0
        self.stop = threading.Event()
        self._sw_lock, self._sw_token = threading.Lock(), 0
        self.jpeg, self.jpeg_id, self.cv = None, 0, threading.Condition()
        self.stream_ts = []
        self.last_snapshot = None
        self.LF = self.LM = self.lc = None
        os.makedirs(OUT, exist_ok=True)
        self.rec = REC.Recorder(os.path.join(macshim.OUT, 'recordings'), ffmpeg=S.FFMPEG, backend=a.record_backend, log=S.log, jsonable=clean)
        self.rec.configure(res=a.record_res, fps=a.record_fps, raw=a.record_raw, video=a.record_video)
        self.n_pub, self.t_pub0, self.upd_ms = 0, None, []      # run totals for the exit summary: frames shown, update times
        self.marks = []                     # [t_start, t_end | None, counter?] of each update, in resmon time (s since monitor start)
        self.mon = None
        try:
            import resmon
            self.mon = resmon.ResourceMonitor(interval=1.0, csv_path=f"{OUT}/resources_{time.strftime('%Y%m%d_%H%M%S')}.csv").start()
        except Exception as e:                # no psutil etc.: the GUI works without the monitor
            S.log(f'resource monitor unavailable: {e!r}')
        threading.Thread(target=self._publisher, daemon=True).start()
        threading.Thread(target=self._worker, daemon=True).start()

    # ------------------------------------------------------------------ control
    def bump(self):
        self.gen += 1
        self.result = None

    def set_source(self, kind, path=None):
        self._sw_token += 1
        token = self._sw_token
        self.bump()
        threading.Thread(target=self._switch, args=(kind, path, token), daemon=True).start()

    def _switch(self, kind, path, token):
        with self._sw_lock:
            if token != self._sw_token:
                return                                    # superseded by a newer click
            old, self.src, self.src_kind = self.src, None, kind
            if old:
                old.close()
            self.bump()
            try:
                if kind in S.CAMS:
                    new = S.FfmpegSource(kind)
                elif kind == 'file':
                    new = S.FileSource(path)
                elif kind == 'none':
                    self.rec.stop('no source')
                    return
                else:
                    raise ValueError(kind)
                new.on_frame = self.rec.push                  # every decoded frame goes to the recorder (a queue append)
                self.src = new.start()
            except Exception as e:
                S.log(f'switch to {kind} {path or ""} failed: {e!r}')
                self.rt['error'] = f'source {kind}: {e}'
                self.rec.stop(f'source {kind} failed')
                return
            self.rt['error'] = None
            S.log(f'source -> {new.label}')
            if self.rec.on:                                   # a recording follows the source: a new file per source
                self.rec.stop('source switched')
                try:
                    self._rec_start()
                except REC.RecordError as e:
                    S.log(f'recording not restarted on the new source: {e}')

    # ------------------------------------------------------------------ recording
    def _current_result(self):
        r = self.result
        return r if r is not None and r.gen == self.gen else None

    def _rec_start(self):
        self._pf_epoch += 1                                         # any recording start (incl. a source switch) drops a prefetch
        self._pf = None
        src = self.src
        if src is None:
            raise REC.RecordError('no source to record')
        self.rec.start(src, kind=self.src_kind, compose=self.compose, tags=self.tags, result=self._current_result,
                       meta=dict(models=self.models_meta(), toggles=dict(counter=self.counter_on, masks=self.masks_on, overlay=self.overlay_on,
                                 instances=self.inst_on, boxes=self.boxes_on, points=self.points_on, heat=self.heat_on, minp=self.minp)))
        r = self._current_result()
        if r is not None:
            self.rec.on_result(r)                             # the result already on screen is the recording's first label

    def record(self, on):
        """Start / stop recording the current source. Raises RecordError (a message for the UI) when it cannot start."""
        if on and not self.rec.on:
            self._pf_epoch += 1                                     # the recording's first update uses a frame taken after it began
            self._pf = None
            self._rec_start()
        elif not on and self.rec.on:
            self._pf_epoch += 1
            self._pf = None
            self.rec.stop('stopped')
        return self.rec.status()

    def record_config(self, res=None, fps=None, raw=None, video=None):
        """Settings for the next recording (a running one keeps its own). Raises ValueError on a bad value."""
        self.rec.configure(res=res, fps=fps, raw=raw, video=video)

    # ------------------------------------------------------------------ the power switch
    def set_power(self, state):
        """running: inference; paused: the models stay in RAM, the worker blocks (resume is instant: the next frame starts an
        update); off: the counter and the mask models are unloaded too (reloading takes a few seconds, shown as loading).
        The video keeps playing and a recording keeps recording in every state; the last result stays on screen."""
        if state not in POWER_STATES:
            raise ValueError(f'power {state!r}: one of {", ".join(POWER_STATES)}')
        prev = self.power
        if state == prev:
            return
        self.power = state
        self._pf_epoch += 1                                         # a prefetch from before is not used after a power change
        self._pf = None
        now = time.time()
        info = dict(state=state, since=now, previous=prev, pending=None, first_update_s=None, unload_s=self.power_info.get('unload_s'),
                    rss_before_gb=self.power_info.get('rss_before_gb'), rss_after_gb=self.power_info.get('rss_after_gb'), load_s=None)
        if state == 'off':
            info.update(unload_s=None, rss_before_gb=None, rss_after_gb=None)   # filled by _unload, which runs after the update in flight
        if state == 'running':
            self._power_t0 = time.monotonic()
            info['pending'] = 'reload' if prev == 'off' else 'resume'
            if prev == 'off':                                       # bring the models back: masker in the loader thread, counter lazily
                self._unload_req = False                            # (Off then Run before the worker got to it: nothing was dropped)
                if self.mm.masker is None:
                    self.rt['masker'] = 'loading'
                if self.lc is None and self.rt['counter'] != 'failed':
                    self.rt['counter'] = 'pending' if self.counter_on else 'off'
                self.mm.select(self.mm.desired or self.a.mask_model)
            self.power_info = info
            self.run_ev.set()
            self.rec.note(dict(type='resumed', previous=prev))
        else:
            self.run_ev.clear()                                     # the worker blocks after the update in flight (if any)
            if state == 'off':
                self._unload_req = True
            else:
                self._trim_req = True                               # paused: the GPU's cached buffers go back (weights stay)
            self.power_info = info
            self.rec.note(dict(type='paused' if state == 'paused' else 'unloading'))
        S.log(f'power: {prev} -> {state}')

    def _unload(self):
        """Worker thread, Off: drop the counter and every loaded mask model and give the memory back; measures the RSS change."""
        self._unload_req = False
        import gc
        rss = lambda: None
        try:
            import psutil
            p = psutil.Process()
            rss = lambda: round(p.memory_info().rss / 2 ** 30, 2)
        except Exception:
            pass
        before, t0 = rss(), time.monotonic()
        had = self.mm.unload()
        self._pf, self._pf_masker = None, None                      # the prefetch and its 1-thread mask model copy go too
        lc, self.lc, self._raw = self.lc, None, None
        pool = getattr(lc, 'pool', None)                            # the counter's orientation-field thread
        if pool is not None:
            pool.shutdown(wait=False)
        on_gpu = lc is not None and lc.load_report.get('device') == 'metal'
        del lc
        gc.collect()
        if on_gpu:                                                  # metal: hand the GPU's cached buffers back too
            import torch
            torch.mps.empty_cache()
        time.sleep(0.5)                                             # let the allocator return the pages before measuring
        after = rss()
        self.rt['counter'] = 'off' if not self.counter_on else 'unloaded'
        self.rt['masker'] = 'unloaded'
        self.rt['load_s'] = {}
        self.power_info.update(unload_s=round(time.monotonic() - t0, 2), rss_before_gb=before, rss_after_gb=after)
        S.log(f"models unloaded ({', '.join(had) or 'no masker'} + counter) in {self.power_info['unload_s']} s: RSS {before} -> {after} GB")
        self.rec.note(dict(type='unloaded', rss_before_gb=before, rss_after_gb=after, unload_s=self.power_info['unload_s']))

    def toggle(self, counter=None, masks=None, overlay=None, instances=None, boxes=None, points=None, heat=None, minp=None):
        if counter is not None and bool(counter) != self.counter_on:
            self.counter_on = bool(counter)
            if self.counter_on:
                self.masks_on = True          # the counter needs the masks
            self.bump()
        if masks is not None and bool(masks) != self.masks_on:
            self.masks_on = bool(masks)
            if not self.masks_on:
                self.counter_on = False
            self.bump()
        if overlay is not None:
            self.overlay_on = bool(overlay)
        if instances is not None:
            self.inst_on = bool(instances)
        if boxes is not None:
            self.boxes_on = bool(boxes)
        if points is not None:
            self.points_on = bool(points)
        if heat is not None:
            self.heat_on = bool(heat)
        if minp is not None:
            self.minp = round(min(1.0, max(0.0, float(minp))), 2)

    def set_mask_model(self, mid):
        """Switch the segmenter. A cached model is active at once; otherwise it loads in the background while the old one keeps
        running (see modelzoo.MaskerManager). Raises ValueError for an unknown / disabled id."""
        prev, self._sw_t0 = self.switch, time.perf_counter()
        self.switch = dict(kind='mask', id=mid, call_ms=None, active_ms=None, t=time.time())   # _mask_activated fills active_ms
        try:
            self.mm.select(mid)
        except ValueError:
            self.switch = prev
            raise
        self.switch['call_ms'] = round((time.perf_counter() - self._sw_t0) * 1000, 1)

    def _mask_activated(self, mid):
        """The manager made `mid` the running segmenter: its counts must not mix with the old model's."""
        e = self.mm.entries[mid]
        inf = self.mm.info[mid]
        self.rt['masker'] = 'ready (' + ','.join(p.replace('ExecutionProvider', '') for p in getattr(self.mm.masker, 'providers', [])) + ')'
        self.rt['load_s']['masker'] = inf['load_s']
        sw = self.switch
        if sw and sw['kind'] == 'mask' and sw['id'] == mid and sw['active_ms'] is None:
            sw['active_ms'] = round((time.perf_counter() - self._sw_t0) * 1000, 1)
        self._raw = None
        self.bump()                                   # tracks and median history reset; the in-flight update is dropped
        S.log(f"mask model -> {mid} ({e['res']} px, {','.join(e['classes'])}, tau {e['tau']})")
        rec = getattr(self, 'rec', None)              # a recording logs the switch (the labels after it carry the new mask_model)
        if rec is not None:
            rec.note(dict(type='mask_model', id=mid, label=e['label'], res=e['res'], classes=list(e['classes']), tau=e['tau'],
                          device=self.lc.load_report.get('device') if self.lc is not None else self.device_sel,
                          load_s=inf['load_s'], warm_s=inf['warm_s']))

    def set_counter(self, cid):
        """Switch which heads are averaged. All six always run, so this is a re-read: the last counter result is re-derived
        for the new selection at once, with fresh tracks and median history (the in-flight update is dropped)."""
        if cid not in macshim.COUNTER_BY_ID:
            raise ValueError(f'unknown counter {cid!r}; options: ' + ', '.join(macshim.COUNTER_BY_ID))
        t0 = time.perf_counter()
        if cid != self.counter_sel:
            self.counter_sel = cid
            if self.counter_on and self.lc is not None:         # counter off / not loaded yet: nothing to re-read, nothing to reset
                self.gen += 1
                self.result = None
                try:
                    self._rederive()
                except Exception as e:
                    S.log(f'counter re-derive failed: {e!r}')
            ms = round((time.perf_counter() - t0) * 1000, 1)
            self.switch = dict(kind='counter', id=cid, call_ms=ms, active_ms=ms, t=time.time())
            self.rec.note(dict(type='counter_heads', id=cid, heads=list(macshim.COUNTER_BY_ID[cid]['heads']), rederived=self.lc is not None))

    def set_device(self, dev):
        """Move the counter to another device (cpu | metal). The counter reloads on it in the worker, about 3-6 s with the
        GPU warm-up, while the video plays on; tracks and the median history start fresh. Counts at a rounding edge can differ
        between devices (mac/README.md "Device"). metal without a usable GPU falls back to cpu (load_report device_note)."""
        dev = str(dev).strip().lower()
        if dev not in {d['id'] for d in macshim.DEVICES}:
            raise ValueError(f'unknown device {dev!r}; options: ' + ', '.join(d['id'] for d in macshim.DEVICES))
        bad = next((d for d in self.dev_opts if d['id'] == dev and d['available'] is False), None)
        if bad:
            raise ValueError(f"{bad['label']} is not available here: {bad['reason']}")
        if dev == self.device_sel:
            return
        self._sw_t0 = time.perf_counter()
        self.device_sel = dev
        self.switch = dict(kind='device', id=dev, call_ms=0.0, active_ms=None, t=time.time())   # _load_counter fills active_ms
        if self.lc is not None:
            self._dev_req = True
            self.rt['counter'] = 'pending'
            self.bump()                                   # the in-flight update is dropped; tracks reset
        elif self.rt['counter'] == 'failed':
            self.rt['counter'] = 'pending'                # a failed load may work on the other device
        self.rec.note(dict(type='device', id=dev))

    def _trim_gpu(self):
        """Worker thread, Pause: hand the GPU allocator's cached buffers back to the system. The counter's weights stay loaded,
        so Run resumes at once; Off (_unload) releases everything."""
        self._trim_req = False
        if self.lc is None or self.lc.load_report.get('device') != 'metal':
            return
        import torch
        before = torch.mps.driver_allocated_memory()
        torch.mps.empty_cache()
        after = torch.mps.driver_allocated_memory()
        S.log(f'paused: GPU memory {before / 2 ** 30:.2f} -> {after / 2 ** 30:.2f} GB (cache emptied, counter kept)')
        self.rec.note(dict(type='gpu_trimmed', before_gb=round(before / 2 ** 30, 2), after_gb=round(after / 2 ** 30, 2)))

    # ------------------------------------------------------------------ the overlap (--overlap)
    def _hook_forward(self, lc):
        """Wrap the counter's CoLSR forward: an armed update (_update sets _pf_arm) starts the next frame's masks when the forward
        starts and waits for them before it returns, so they never run beside the post-processing or the heads."""
        ex = lc.ex
        orig = ex.forward

        def forward(t):
            t0 = time.perf_counter()
            job = self._pf_begin()
            try:
                return orig(t)
            finally:
                self._fwd_s = _ema(self._fwd_s, time.perf_counter() - t0)
                self._pf_end(job)
        ex.forward = forward

    def _pf_begin(self):
        """Worker thread, at the start of the CoLSR forward: start the next frame's masks on a thread. Just in time: the thread
        waits about (expected forward - expected masks - 0.1 s), then takes the newest frame, so the frame is as fresh as it can
        be while the masks still end with the forward; if the forward ends sooner, it starts at once (_pf_end sets `go`)."""
        arm, self._pf_arm = self._pf_arm, None
        if arm is None:
            return None
        src = arm['src']
        key = 'cpu' if arm['cpu_forward'] else 'gpu'
        delay = max(0.0, self._fwd_s - self._pf_masks_s[key] - 0.1) if self._fwd_s and self._pf_masks_s[key] else 0.0
        job = dict(arm, frame=None, seq=None, t=None, ep=None, inst=None, err=None, skip=None, delay_s=delay, go=threading.Event())

        def run():
            try:
                if delay:
                    job['go'].wait(delay)
                frame, seq, t = src.latest()
                if frame is None or seq == arm['seq'] or src is not self.src:
                    job['skip'] = 'no newer frame' if frame is not None and seq == arm['seq'] else 'no frame'
                    return
                job.update(frame=frame, seq=seq, t=t, ep=getattr(src, 'epoch', 0))
                m = self._cpu_pf_masker(arm['mask_id']) if arm['cpu_forward'] else arm['masker']
                t0 = time.perf_counter()
                job['inst'], job['trf'] = m(frame)
                job['masks_s'] = time.perf_counter() - t0
                self._pf_masks_s[key] = _ema(self._pf_masks_s[key], job['masks_s'])
            except Exception as e:                       # the next update then computes its masks itself
                job['err'] = repr(e)
        job['th'] = threading.Thread(target=run, name='mask-prefetch', daemon=True)
        job['th'].start()
        return job

    def _pf_end(self, job):
        """Worker thread, at the end of the CoLSR forward: wait for the prefetch (the 80 % rule), keep it for the next update."""
        if job is None:
            return
        t0 = time.perf_counter()
        job['go'].set()                                  # the forward is over: a still-waiting prefetch starts now
        job['th'].join()
        job['wait_s'] = time.perf_counter() - t0
        self.pf_stats['wait_s'] = (self.pf_stats['wait_s'] + [job['wait_s']])[-30:]
        if job['skip']:
            self._pf_note('skipped', job['skip'])
            return
        if job['err'] or job['inst'] is None:
            self._pf_note('dropped', 'error')
            S.log(f"mask prefetch failed: {job['err']}")
            return
        del job['th'], job['masker'], job['go']
        self._pf = job

    def _pf_take(self, src, gen):
        """The stored prefetch if it is still this update's to use, else None (and why it was dropped)."""
        pf, self._pf = self._pf, None
        if pf is None:
            return None
        if not self.overlap:
            why = 'overlap off'
        elif pf['src'] is not src:                         # (a folder loop / camera reconnect is not a switch: the frame keeps its
            why = 'source changed'                           #  own epoch, so the tracks reset at the first frame of the new one)
        elif pf['gen'] != gen:
            why = 'switch (model, device, source or toggle)'
        elif pf['mask_id'] != self.mm.active:
            why = 'mask model changed'
        elif pf['device'] != self.device_sel:
            why = 'device changed'
        elif pf['epoch'] != self._pf_epoch:
            why = 'power or recording changed'
        elif time.monotonic() - pf['t'] > self._pf_max_age():
            why = 'too old'
        else:
            return pf
        self._pf_note('dropped', why)
        return None

    def _pf_max_age(self):
        """--overlap-max-age, or auto: 1.5 x the median of the last counts' update time, at least 3 s."""
        if self.a.overlap_max_age > 0:
            return self.a.overlap_max_age
        u = [x / 1000 for x in self.upd_ms[-10:]]
        return max(3.0, 1.5 * float(np.median(u))) if u else 3.0

    def _pf_note(self, kind, why):
        d = self.pf_stats[kind]
        d[why] = d.get(why, 0) + 1

    def _cpu_pf_masker(self, mask_id):
        """cpu device: the prefetch runs beside the CoLSR forward's torch threads, so it gets its own copy of the mask model with
        ort_pf_cpu threads (1 on a 10-core Mac): torch + field + this stays within the budget. ORT gives the same masks at any
        thread count (checked on 5 real_v2 frames: 0 differing pixels). Built once per mask model, on the prefetch thread."""
        have = self._pf_masker
        if have is None or have[0] != mask_id:
            m = modelzoo.build_masker(self.mm.entries[mask_id], self.threads['ort_pf_cpu'])
            self._pf_masker = have = (mask_id, m)
            S.log(f"overlap: {mask_id} prefetch copy with {self.threads['ort_pf_cpu']} ORT thread(s) for the cpu device")
        return have[1]

    def overlap_state(self):
        """For the UIs: on/off, how updates got their masks, the update period and the result latency (last 30 counts)."""
        st, rt = self.pf_stats, self.res_t
        per = float(np.median(np.diff(rt))) if len(rt) > 2 else None
        lat = sorted(self.lat_s)
        lr = self.lc.load_report.get('device') if self.lc is not None else self.device_sel
        return dict(on=self.overlap, where=('the GPU forward' if lr == 'metal' else
                                            f"the CPU forward ({self.threads['ort_pf_cpu']} ORT thread)") if self.overlap else None,
                    prefetched=st['prefetched'], sequential=st['sequential'], dropped=dict(st['dropped']), skipped=dict(st['skipped']),
                    wait_s=round(float(np.median(st['wait_s'])), 3) if st['wait_s'] else None,
                    forward_s=round(self._fwd_s, 2) if self._fwd_s else None,
                    masks_s={k: round(v, 2) for k, v in self._pf_masks_s.items() if v},
                    period_s=round(per, 2) if per else None, latency_s=round(lat[len(lat) // 2], 2) if lat else None,
                    latency_max_s=round(lat[-1], 2) if lat else None, max_age_s=round(self._pf_max_age(), 2))

    def _drop_counter(self):
        """Worker thread, under the compute lock: release the counter (and its GPU memory) so the next update reloads it."""
        import gc
        self._dev_req = False
        lc, self.lc, self._raw = self.lc, None, None
        pool = getattr(lc, 'pool', None)                  # the counter's orientation-field thread
        if pool is not None:
            pool.shutdown(wait=False)
        was = (lc.load_report.get('device') if lc is not None else None)
        del lc
        gc.collect()
        if was == 'metal':
            import torch
            torch.mps.empty_cache()
        self.rt['counter'] = 'pending' if self.counter_on else 'off'
        self.rt['device'] = f'{self.device_sel} (counter not loaded yet)'
        S.log(f'counter dropped ({was}); next update loads it on {self.device_sel}')

    def shutdown(self):
        """Stop everything (the source first, so a raw file gets its trailer, then the recording); returns the resource summary."""
        self.stop.set()
        if self.src:
            self.src.close()
        self.rec.stop('app closed')
        if self.t_pub0 is not None and self.n_pub > 1:
            S.log(f'run: {self.n_pub} frames shown in {time.monotonic() - self.t_pub0:.0f} s = {self.n_pub / (time.monotonic() - self.t_pub0):.1f} fps; '
                  f'{len(self.upd_ms)} updates, mean {np.mean(self.upd_ms) if self.upd_ms else 0:.0f} ms'
                  + (f'; source {self.src.fps:.1f} fps at exit' if self.src else ''))
        ov = self.overlap_state()
        S.log(f"overlap {'on (' + ov['where'] + ')' if ov['on'] else 'off'}: {ov['prefetched']} counts with prefetched masks, "
              f"{ov['sequential']} sequential, dropped {ov['dropped'] or 0}, skipped {ov['skipped'] or 0}; period {ov['period_s']} s, "
              f"latency median {ov['latency_s']} s (max {ov['latency_max_s']} s), prefetch wait {ov['wait_s']} s")
        return self.mon.stop() if self.mon else None

    # ------------------------------------------------------------------ models
    def _load_models(self):
        t0 = time.time()
        import macshim
        LC, dev = macshim.install(self.device_sel)   # BEFORE importing live_feed / live_masks
        import torch
        torch.set_num_threads(self.threads['torch'])  # the env was set in __init__; this also covers a torch imported before it
        cv2.setNumThreads(self.threads['cv2'])
        import live_feed as LF
        import live_masks as LM
        self.LC, self.LF, self.LM = LC, LF, LM
        self.dev_opts = macshim.devices()
        self.rt['device'] = f'{self.device_sel} (counter not loaded yet)'
        self.mm.gate.set()                            # macshim is installed: the loader may now build maskers (the default one included)
        S.log(f"torch device {dev}, imports {time.time() - t0:.1f} s; threads: {self.rt['threads']} (OMP {os.environ.get('OMP_NUM_THREADS')}, "
              f"KMP_BLOCKTIME {os.environ.get('KMP_BLOCKTIME', 'default')}); mask model {self.mm.desired or 'none (off)'}"
              + ('' if self.power == 'off' else ' loading'))

    def _load_counter(self):
        self.rt['counter'] = 'loading'
        t0 = time.time()
        try:
            self.lc = macshim.load_counter(self.device_sel, warm_up=True)   # metal: the warm-up compiles the GPU kernels here
            self._hook_forward(self.lc)
            rep = self.lc.load_report
            self.rt['counter'] = 'ready'
            self.rt['device'] = rep['device'] + (f" (CoLSR on the GPU, {rep.get('torch', '')})" if rep['device'] == 'metal' else '')
            self.rt['device_note'] = rep.get('device_note')
            self.rt['load_s']['counter'] = round(time.time() - t0, 1)
            sw = self.switch
            if sw and sw['kind'] == 'device' and sw['active_ms'] is None:
                sw['active_ms'] = round((time.perf_counter() - self._sw_t0) * 1000, 1)
            self.rec.note(dict(type='counter_loaded', device=rep['device'], device_requested=self.device_sel,
                               device_note=rep.get('device_note'), torch=rep.get('torch'), load_s=self.rt['load_s']['counter'],
                               warm_up_s=rep.get('warm_up_s')))
            S.log(f'counter loaded in {time.time() - t0:.1f} s: {rep}')
        except Exception as e:
            self.rt['counter'], self.counter_on = 'failed', False
            self.rt['error'] = f'counter load failed: {e!r}'[:300]
            S.log(f'counter load failed: {e!r}')

    # ------------------------------------------------------------------ worker
    def _worker(self):
        try:
            self._load_models()
        except Exception as e:
            self.rt['masker'] = 'failed'
            self.rt['error'] = f'model load failed: {e!r}'[:300]
            S.log(f'model load failed: {e!r}')
            return
        last = None
        while not self.stop.is_set():
            if not self.run_ev.is_set():                             # paused / off: block here (no polling), unload first if asked
                if self._unload_req:
                    self._unload()
                elif self._trim_req:
                    self._trim_gpu()
                self.run_ev.wait(1.0)
                continue
            src, gen = self.src, self.gen
            if src is None or not self.masks_on or self.mm.masker is None:
                self._pf = None
                time.sleep(0.1); continue
            pf = self._pf_take(src, gen)
            if pf is not None:                                       # the overlap: this frame's masks were made during the last count
                frame, seq, t_frame = pf['frame'], pf['seq'], pf['t']
            else:
                frame, seq, t_frame = src.latest()
                if frame is None or last == (id(src), seq):
                    time.sleep(0.02); continue
            last = (id(src), seq)
            if self._dev_req:                                        # set_device: drop the counter; it reloads on the new device
                with self.compute:
                    self._drop_counter()
            if self.counter_on and self.lc is None and self.rt['counter'] != 'failed':
                with self.compute:
                    self._load_counter()
            counting = self.counter_on and self.lc is not None
            mark = [round(time.time() - self.mon.t0, 2) if self.mon else 0.0, None, counting]
            self.marks = (self.marks + [mark])[-300:]
            t_upd = time.monotonic()
            try:
                with self.compute:                                   # not while a mask model builds / warms up (the 80 % rule)
                    self._update(src, gen, frame, seq, t_frame, pf)
                mark[1] = round(time.time() - self.mon.t0, 2) if self.mon else 0.0
            except Exception as e:
                import traceback
                self.rt['error'] = f'update failed: {e!r}'[:300]
                S.log('update failed:\n' + traceback.format_exc())
                mark[1] = round(time.time() - self.mon.t0, 2) if self.mon else 0.0
                time.sleep(1.0)
            # pace the loop: masks-only would otherwise run RF-DETR flat out (about 4 cores); --count-period leaves gaps between counts
            rest = (self.a.count_period if counting else self.a.mask_period) - (time.monotonic() - t_upd)
            while rest > 0 and not self.stop.is_set() and gen == self.gen:
                time.sleep(min(rest, 0.1)); rest -= 0.1

    def _reset_tracks(self, gen, ep):
        self.tracks, self.track_gen, self.rate = [], (gen, ep), []   # camera switched / counter toggled / file looped / selector changed
        self.LF.Track.nid = 0

    def _update(self, src, gen, bgr, seq, t_frame=None, pf=None):
        """One update on frame `seq` (captured at t_frame, monotonic). pf: that frame's masks, already computed during the
        previous update's CoLSR forward (the overlap); else they are computed here first."""
        LF, LM, a = self.LF, self.LM, self.a
        T0 = time.perf_counter()
        masker, mask_id = self.mm.masker, self.mm.active          # fixed for this update: a switch mid-update drops it (gen changes)
        counter = self.counter_on and self.lc is not None
        ep = pf['ep'] if pf is not None else getattr(src, 'epoch', 0)     # a prefetched frame keeps the epoch it was taken in
        tm = {}
        if pf is not None:
            inst = pf['inst']
            tm.update({f'pf_{k}': v for k, v in pf['trf'].items()}, pf_wait=pf['wait_s'])
        else:
            inst, trf = masker(bgr)
            tm.update(trf)
        t = time.perf_counter()
        comps = LM.stack_components(inst, tuple(self.mm.entries[mask_id]['group']), a.min_area)
        tm['group'] = time.perf_counter() - t
        res = trs = gates = None
        if counter and comps:
            t = time.perf_counter()
            with self._tl:
                if (gen, ep) != self.track_gen:
                    self._reset_tracks(gen, ep)
                trs = LF.match(self.tracks, comps)
                gates = [tr.gate(bgr, c) for tr, c in zip(trs, comps)]
            tm['gate'] = time.perf_counter() - t
            if self.overlap:                                         # the forward hook starts the next frame's masks (_pf_begin)
                self._pf_arm = dict(src=src, gen=gen, seq=seq, masker=masker, mask_id=mask_id, device=self.device_sel,
                                    cpu_forward=self.lc.load_report.get('device') != 'metal', epoch=self._pf_epoch)
            try:
                raw = self.lc.count(bgr, comps, a.min_rings)        # all six heads, always
            finally:
                self._pf_arm = None
            tm.update({f'cnt_{k}': v for k, v in raw['t'].items()})
            if gen != self.gen:
                return                                       # source / toggle / selector changed while this update ran: drop it
            res = self.lc.reselect(raw, macshim.COUNTER_BY_ID[self.counter_sel]['heads'])
            tm_raw = dict(tm, total=time.perf_counter() - T0)
            self._raw = dict(src=src, ep=ep, bgr=bgr, seq=seq, inst=inst, comps=comps, raw=raw, tm=tm_raw, T0=T0, mask_id=mask_id)
        else:
            with self._tl:
                if (gen, ep) != self.track_gen:
                    self._reset_tracks(gen, ep)
        ctx = dict(src_label=src.label, seq=seq, bgr=bgr, inst=inst, comps=comps, tm=tm, T0=T0, mask_id=mask_id, t_frame=t_frame,
                   overlap=('prefetched' if pf is not None else 'sequential') if self.overlap else 'off')
        self._finish(ctx, gen, counter, res, trs, gates)

    def _rederive(self):
        """Counter selector, instant path: rebuild the result from the last counter output (all six heads) for the new selection.
        Fresh tracks (so the median history starts over); no model runs. Does nothing if there is no usable last result."""
        r = self._raw
        src = self.src
        if (r is None or src is None or r['src'] is not src or r['mask_id'] != self.mm.active
                or not (self.counter_on and self.masks_on and self.lc is not None)):
            return
        gen, ep = self.gen, getattr(src, 'epoch', 0)
        with self._tl:
            self._reset_tracks(gen, ep)
            trs = self.LF.match(self.tracks, r['comps'])
            gates = [tr.gate(r['bgr'], c) for tr, c in zip(trs, r['comps'])]
            res = self.lc.reselect(r['raw'], macshim.COUNTER_BY_ID[self.counter_sel]['heads'])
            ctx = dict(src_label=src.label, seq=r['seq'], bgr=r['bgr'], inst=r['inst'], comps=r['comps'], tm=dict(r['tm']), T0=r['T0'],
                       mask_id=r['mask_id'], total=r['tm'].get('total'))
            self._finish(ctx, gen, True, res, trs, gates, count_rate=False)

    def _finish(self, ctx, gen, counter, res, trs, gates, count_rate=True):
        """Tracks + occlusion gate + median -> the Result shown on the video and in the panels."""
        a, tm, comps, inst, bgr = self.a, ctx['tm'], ctx['comps'], ctx['inst'], ctx['bgr']
        mask_id, seq, src_label = ctx['mask_id'], ctx['seq'], ctx['src_label']
        sel = macshim.COUNTER_BY_ID[self.counter_sel]
        recs, vizs = [], []
        if res is not None:
            with self._tl:
                for tr, c, (g, crop), s in zip(trs, comps, gates, res['stacks']):
                    if s and s.get('skipped'):
                        recs.append((dict(track=tr.id, skipped=True, rings=s['rings'], roi=s['roi'], area=s['area'], pool=float('nan'),
                                          shown=None, occluded=False), c))
                        continue
                    pool = s['pool'] if s else float('nan')
                    shown = tr.update(pool, g, crop, c, a.n) if s else tr.shown
                    recs.append((dict(track=tr.id, pool=round(pool, 3), count_raw=s['count'] if s else None, shown=shown,
                                      rings=s.get('rings') if s else None, n_hist=len(tr.hist), roi=s['roi'] if s else [0, 0, 0, 0],
                                      area=int(c.sum()), **g, heads=[round(h['e'], 3) for h in s['heads']] if s else None,
                                      heads_used=s.get('heads_used') or [h['head'] for h in s['heads']] if s else None), c))
                    if s and s.get('viz') is not None:
                        vizs.append((tr.id, s['viz']))
        else:
            recs = [(dict(track=0, skipped=True, rings=None, roi=[0, 0, 0, 0], area=int(c.sum()), pool=float('nan'),
                          shown=None, occluded=False), c) for c in comps]
        tm['total'] = ctx['total'] if ctx.get('total') is not None else time.perf_counter() - ctx['T0']
        now = time.time()
        if count_rate:
            self.rate = (self.rate + [now])[-20:]
        hz = (len(self.rate) - 1) / (self.rate[-1] - self.rate[0]) if len(self.rate) > 1 else 0.0
        names = sorted({d['name'] for d in inst})
        tag = f'{src_label.split()[0]}#{seq}'
        lat = time.monotonic() - ctx['t_frame'] if ctx.get('t_frame') else None   # frame capture -> this result
        line = dict(ts=round(now, 3), source=src_label, seq=seq, frame=tag, counter=counter, n_inst=len(inst),
                    latency_ms=round(lat * 1000, 1) if lat is not None else None, overlap=ctx.get('overlap'),
                    mask_model=mask_id, counter_heads=self.counter_sel,
                    classes={c: sum(d['name'] == c for d in inst) for c in names}, stacks=[r for r, _ in recs],
                    t_ms={k: round(v * 1000, 1) for k, v in tm.items()}, rate_hz=round(hz, 3))
        tail = '' if mask_id == modelzoo.DEFAULT_ID else f' | mask {mask_id}'
        if counter:
            head = [f"{sel['name']} fp32 {self.rt['device']} | {src_label}{tail}",
                    f"{tag} | {sum(not r.get('skipped') for r, _ in recs)} stacks | {tm['total'] * 1000:.0f} ms/update | "
                    f"{hz:.2f} Hz | median of last {a.n} unoccluded"]
        else:
            head = [f"RF-DETR seg-medium masks only (counter off) | {src_label}{tail}",
                    f"{tag} | {len(inst)} instances, {len(comps)} stack-like comps | {tm['total'] * 1000:.0f} ms/update | {hz:.2f} Hz"]
        inst_c = []
        for d in inst:
            if d['mask'] is None:
                continue
            cs, _ = cv2.findContours(d['mask'].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            inst_c.append((d['name'], d['score'], d['class_id'], d['xyxy'], cs))
        r = Result(gen, line, recs, head, inst_c, src_label, seq, vizs)
        for rec, c in recs:                                  # a count tag per counted stack (drawn by the Qt front end)
            if not rec.get('skipped') and counter:
                r.stack_tags.append(OD.count_tag(rec['shown'], rec['occluded'], cv2.boundingRect(c), S.W, S.H))
        self.layer_for(r, self.layer_key())                  # pre-build the layer the page is showing
        if gen != self.gen:
            return                                       # source/toggle changed while this update ran: drop it
        src = self.src
        if src is not None:
            r.src_ref, r.applied_ref = src.ref_of(seq), src.ref_of(src.seq)
        self.result = r
        if self.rec.on:
            self.rec.on_result(r)                        # one labels record per update (serialised on the recorder's thread)
        pend = self.power_info.get('pending')
        if pend and self._power_t0 is not None:          # the first result after Run: how long resume / reload took
            dt = round(time.monotonic() - self._power_t0, 2)
            self.power_info.update(pending=None, first_update_s=dt, load_s=dt if pend == 'reload' else None)
            S.log(f"power: first update {dt} s after {'reload' if pend == 'reload' else 'resume'}"
                  + (f" (counter load {self.rt['load_s'].get('counter')} s, masker {self.rt['load_s'].get('masker')} s)" if pend == 'reload' else ''))
            self.rec.note(dict(type='loaded' if pend == 'reload' else 'first_update_after_resume', seconds=dt,
                               load_s=dict(self.rt['load_s']) if pend == 'reload' else None))
        if count_rate:
            self.n_updates += 1
            self.upd_ms.append(tm['total'] * 1000)
            if counter:
                self.res_t = (self.res_t + [time.monotonic()])[-30:]
                if lat is not None:
                    self.lat_s = (self.lat_s + [lat])[-30:]
                if ctx.get('overlap') in ('prefetched', 'sequential'):
                    self.pf_stats[ctx['overlap']] += 1
            if self.n_updates <= 3 or self.n_updates % 10 == 0:
                S.log(f"update {self.n_updates} {tag} {len(inst)} inst, " +
                      ' | '.join(f"#{x['track']} {x['pool']:.2f}->{x['shown']}{' OCC' if x['occluded'] else ''}"
                                 for x, _ in recs if not x.get('skipped')) + f" | {tm['total'] * 1000:.0f} ms {hz:.2f} Hz")

    def layer_key(self):
        return (self.inst_on, self.boxes_on, self.points_on, self.minp)

    def layer_for(self, r, key):
        with r.lock:
            if key not in r.layers:
                r.layers[key] = self._build_layer(r, *key)
            return r.layers[key]

    def _build_layer(self, r, inst, boxes, points, minp):
        """Everything drawn with 'copy where not BG' (overlay_draw, shared with render_labels.py): instance outlines, CoLSR
        boxes, instance points, then the stack outlines (clean overlay, Qt) or live_feed.overlay with its text (web)."""
        base = OD.new_layer(S.W, S.H)
        clean = self.a.clean_overlay
        if inst:
            OD.draw_instances(base, [(cid, cs) for _name, _score, cid, _xyxy, cs in r.inst_c])
            if not clean:
                for name, score, cid, (x0, y0, x1, y1), cs in r.inst_c:
                    lab = f'{name} {score:.2f}'
                    org = (max(2, x0), max(14, y0 - 4))
                    cv2.putText(base, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
                    cv2.putText(base, lab, org, cv2.FONT_HERSHEY_SIMPLEX, 0.5, PALETTE[cid % len(PALETTE)], 1, cv2.LINE_AA)
        if boxes:
            OD.draw_boxes(base, r.viz)
            if not clean:
                for _, v in r.viz:
                    for x0, y0, x1, y1, sc in sorted(v['boxes'], key=lambda b: b[4]):
                        hi = sc > RING_T
                        put_segs(base, (int(round(x0)), max(12, int(round(y0)) - 4)), [(f'{sc:.2f}', BOX_HI if hi else BOX_LO)], 0.4)
        if points:
            OD.draw_points(base, r.viz, minp)
            for (tr, v), sm in zip(r.viz, r.vsum) if not clean else ():
                x0, y0, x1, y1 = v['roi']
                org = (int(min(max(5, x0), S.W - 620)), int(max(60, y0 - 10)) + 78)   # right under the stack's label (live_feed.overlay)
                fam = [(f'{n} {sm[k]:.1f}', c) for n, k, c in (('quinn', 'set_quinn', QUINN), ('quentin', 'set_quentin', QUENTIN)) if sm[k] is not None]
                segs = [(f'#{tr} sum p: ', (255, 255, 255))]
                for i, f_ in enumerate(fam):
                    segs += ([(' / ', (255, 255, 255))] if i else []) + [f_]
                put_segs(base, org, segs + [(f"   dens {sm['dens_sum']:.1f}", (255, 255, 255))])
        if clean:                                                       # outlines only; text is drawn by the Qt front end
            OD.draw_stacks(base, [('skipped' if rec.get('skipped') else 'occluded' if rec['occluded'] else 'ok', cs)
                                  for (rec, _m), cs in zip(r.recs, r.stack_cs)])
            layer = base
        else:
            layer = self.LF.overlay(base, r.recs, r.head)
        return layer, OD.layer_mask(layer)

    # ------------------------------------------------------------------ compositing / publishing
    def compose(self, frame):
        """frame + the current result: density heatmap (alpha blend), then the copy-where layer, then the result-age badge."""
        r = self.result
        if frame is None or r is None or r.gen != self.gen or not self.overlay_on or not self.masks_on:
            return frame, r
        out = frame.copy()
        if self.heat_on:
            OD.blend_heat(out, r.heat)
        layer, m = self.layer_for(r, self.layer_key())
        OD.apply_layer(out, layer, m)
        if self.a.clean_overlay:                                       # the age is shown by the front end
            return out, r
        age = time.monotonic() - r.t
        col = (0, 220, 0) if age < 12 else ((0, 180, 255) if age < 30 else (0, 0, 255))
        txt = f"{'counter' if r.line['counter'] else 'mask'} update {age:.0f} s old ({r.line['t_ms']['total'] / 1000:.1f} s/update)"
        put_segs(out, (S.W - 12 - cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0], 32), [(txt, col)], 0.8)
        return out, r

    def tags(self):
        """Labels for the front end to draw over the frame (clean overlay only): [dict(x, y, text, kind, color)], x / y in 0..1."""
        r = self.result
        if not self.a.clean_overlay or r is None or r.gen != self.gen or not self.overlay_on or not self.masks_on:
            return []
        out = []
        if self.inst_on:                                     # instrument names, kept clear of the count tags
            out = OD.instance_tags([(name, xyxy) for name, _score, _cid, xyxy, _cs in r.inst_c], r.stack_tags, S.W, S.H)
        return out + r.stack_tags

    def _placeholder(self, text):
        im = np.full((720, 1280, 3), 24, np.uint8)
        cv2.putText(im, text, (40, 360), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (200, 200, 200), 2, cv2.LINE_AA)
        return im

    def _publisher(self):
        last, period = None, 1.0 / self.a.stream_fps
        while not self.stop.is_set():
            t0 = time.monotonic()
            src = self.src
            frame, seq, _ = src.latest() if src else (None, 0, 0)
            r = self.result
            if frame is None:
                msg = 'no source selected' if src is None else f'{src.label}: {src.status}...' + (f' {src.error[:80]}' if src.error else '')
                key = (msg,)
            else:
                key = (id(src), seq, id(r), self.gen, self.overlay_on, self.masks_on, self.heat_on, self.layer_key())
            if key == last:
                time.sleep(0.005 if frame is not None else 0.2); continue
            last = key
            tags = ()
            if frame is None:
                im = self._placeholder(msg)
            else:
                im, _ = self.compose(frame)
                tags = self.tags()
                if self.t_pub0 is None:
                    self.t_pub0 = time.monotonic()
                self.n_pub += 1
                if im.shape[1] != self.a.stream_w:
                    im = cv2.resize(im, (self.a.stream_w, self.a.stream_w * S.H // S.W), interpolation=cv2.INTER_AREA)
            if self.frame_cb is not None:
                self.frame_cb(im, tags)
                ok = True
            else:
                ok, buf = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with self.cv:
                        self.jpeg, self.jpeg_id = buf.tobytes(), self.jpeg_id + 1
                        self.cv.notify_all()
            if ok:
                self.stream_ts = (self.stream_ts + [time.monotonic()])[-30:]
            time.sleep(max(0.0, period - (time.monotonic() - t0)))

    def mjpeg(self):
        last = -1
        while not self.stop.is_set():
            with self.cv:
                if not self.cv.wait_for(lambda: self.jpeg_id != last, timeout=2.0):
                    continue
                last, jpg = self.jpeg_id, self.jpeg
            yield b'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ' + str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n'

    # ------------------------------------------------------------------ state / snapshot
    def state(self):
        src, r = self.src, self.result
        ts = self.stream_ts
        sfps = (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0.0
        st = dict(source=dict(kind=self.src_kind, label=src.label if src else None, status=src.status if src else 'none',
                              fps=round(src.fps, 1) if src else 0, frame_age_s=round(src.age(), 2) if src and src.t else None,
                              error=src.error if src else None, nominal_fps=src.nominal_fps if src else None,
                              decode_fps=getattr(src, 'decode_fps', None), decode_errors=getattr(src, 'decode_errors', None),
                              decode_errors_total=getattr(src, 'decode_errors_total', None), restarts=getattr(src, 'restarts', None),
                              hw_scale=getattr(src, 'hw_scale', None)),
                  toggles=dict(counter=self.counter_on, masks=self.masks_on, overlay=self.overlay_on, instances=self.inst_on,
                               boxes=self.boxes_on, points=self.points_on, heat=self.heat_on, minp=self.minp),
                  runtime=self.rt, stream_fps=round(sfps, 1), updates=self.n_updates, result=None, overlap=self.overlap_state(),
                  models=self.models_state(), last_snapshot=self.last_snapshot,
                  recording=dict(self.rec.status(), raw_possible=self.src_kind in S.CAMS,
                                 src_fps=(src.nominal_fps or src.fps) if src else None,
                                 restart_gap_s=getattr(src, 'restart_gap_s', None) if src else None),
                  power=dict(self.power_info, state=self.power, since_s=round(time.time() - self.power_info['since'], 1),
                             loading=self.power == 'running' and self.power_info.get('pending') == 'reload'))
        if r is not None and r.gen == self.gen:
            L = r.line
            st['result'] = dict(age_s=round(time.monotonic() - r.t, 1), frame=L['frame'], counter=L['counter'], n_inst=L['n_inst'],
                                classes=L['classes'], t_ms=L['t_ms'], rate_hz=L['rate_hz'], stacks=L['stacks'], viz=r.vsum,
                                mask_model=L['mask_model'], counter_heads=L['counter_heads'])
        st['resources'] = self.resources()
        return clean(st)

    def models_state(self):
        """Both selectors: the options (with enabled / reason / load state), what is selected, what is running."""
        m = self.mm.snapshot()
        cs = macshim.COUNTER_BY_ID[self.counter_sel]
        sw = self.switch
        lr = self.lc.load_report if self.lc is not None else {}
        return dict(mask=m, counter=dict(selected=self.counter_sel, label=cs['label'], heads=list(cs['heads']),
                                         options=[dict(id=c['id'], label=c['label'], short=c['short'], heads=list(c['heads'])) for c in macshim.COUNTERS]),
                    device=dict(selected=self.device_sel, running=lr.get('device'), note=lr.get('device_note'),
                                warm_up_s=lr.get('warm_up_s'), options=self.dev_opts),
                    last_switch=dict(sw, ago_s=round(time.time() - sw['t'], 1)) if sw else None)

    def models_meta(self):
        """The active models as data for the snapshot json."""
        m = self.mm.snapshot()
        act = next((o for o in m['options'] if o['id'] == m['active']), None)
        cs = macshim.COUNTER_BY_ID[self.counter_sel]
        return dict(mask=dict(id=m['active'], label=act and act['label'], res=act and act['res'], classes=act and act['classes'],
                              tau=act and act['tau'], path=act and act['path'], sha256=act and act['sha256'], load_s=act and act['load_s'],
                              selected=m['selected'], loading=m['loading'], error=m['error']),
                    counter=dict(id=cs['id'], label=cs['label'], heads=list(cs['heads']),
                                 device=self.lc.load_report.get('device') if self.lc is not None else None,
                                 device_requested=self.device_sel,
                                 device_note=self.lc.load_report.get('device_note') if self.lc is not None else None))

    def resources(self, n=120):
        """Latest resmon sample + the last n samples as columns + the update marks inside that window."""
        if not self.mon:
            return None
        h = self.mon.history(n)
        cols = ('t', 'proc_cpu_pct', 'proc_rss_gb', 'sys_cpu_pct', 'gpu_util_pct')
        t_lo = h[0]['t'] if h else 0
        return dict(latest=self.mon.latest(), history={k: [x.get(k) for x in h] for k in cols},
                    marks=[m for m in self.marks if m[1] is None or m[1] >= t_lo])

    def snapshot(self):
        src = self.src
        frame = src.latest()[0] if src else None
        if frame is None:
            raise RuntimeError('no frame yet')
        im, r = self.compose(frame)
        stamp = time.strftime('%Y%m%d_%H%M%S')
        name = f"{stamp}_{(src.label.split()[0] if src else 'x').replace(':', '-')}"
        cv2.imwrite(f'{OUT}/{name}_raw.png', frame)
        cv2.imwrite(f'{OUT}/{name}_overlay.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 92])
        meta = dict(snapshot=name, source=src.label, source_status=src.status, fps=round(src.fps, 1),
                    overlay_shown=im is not frame, result_age_s=round(time.monotonic() - r.t, 2) if r else None,
                    toggles=dict(counter=self.counter_on, instances=self.inst_on, boxes=self.boxes_on, points=self.points_on,
                                 heat=self.heat_on, minp=self.minp),
                    models=self.models_meta(),
                    resources=dict(summary=self.mon.summary(), latest=self.mon.latest()) if self.mon else None,
                    update=r.line if r and r.gen == self.gen else None,
                    viz=[dict(track=t, roi=v['roi'], boxes=v['boxes'], points=v['points'],
                              density=np.round(v['density'], 4).tolist()) for t, v in r.viz] if r and r.gen == self.gen else None)
        with open(f'{OUT}/{name}.json', 'w') as fh:
            fh.write(jdump(meta))
        self.last_snapshot = f'{OUT}/{name}_overlay.jpg'
        S.log(f'snapshot {name}')
        return dict(name=name, dir=OUT, files=[f'{name}_raw.png', f'{name}_overlay.jpg', f'{name}.json'])
