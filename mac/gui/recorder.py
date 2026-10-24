"""recorder.py - in-app recording: the camera stream as it arrives (raw), the counter's results as data (labels) and,
optionally, the overlay burnt into a video (labelled). One recording = one folder <data root>/out/recordings/<stamp>_<source>/
with raw.mp4, labels.jsonl and labelled.mp4.

Raw (cameras, on by default). The source's own ffmpeg copies the stream unchanged (-c copy: no decode, no encode, about 1 %
CPU) into a fragmented MP4 next to decoding it for the app (sources.FfmpegSource.set_raw): one RTSP session, so decoded
frame i of that ffmpeg is frame i of the raw file, and every label refers to a frame that exists in it. Starting or stopping
restarts that ffmpeg (a short hitch, logged). For a file or folder source the input itself is the raw: nothing is copied.

Labels (always on while recording). One JSON line per counter / mask update, built on the recorder's thread from the
pipeline's Result: the source frame it was computed on (`ref`: index in the raw file / the input, part, seq, wall time) and
the frame being shown when it was applied (`applied`); per stack the outline as polygons (cv2.findContours + approxPolyDP,
1.5 px), count, raw pool, rings, occluded / warm-up flags, track id, the CoLSR boxes, the heads' points with p and slot,
and the density map downsampled to 32x32 (sum preserved); every instance's class, score, box and polygons; and which mask
model and counter heads were active. render_labels.py turns raw + labels back into a labelled video at any resolution,
rate or layer set.

Labelled video (off by default). The source's decoder thread hands every decoded frame to push(); the recorder's thread
composites the latest overlay layer (pipeline.compose: the result changes only when the counter finishes an update), burns
the labels in, resizes to 1080p / 720p / 540p and writes it to the encoder at a constant rate: the source's own (the
cameras send 20 fps), 24 or 30 (frames repeated). A frame's arrival time picks its slot (sequential while the source keeps
its rate, so no judder; a stall holds the last frame up to MAX_GAP_S, longer stalls are cut and noted); if the encoder ever
falls behind, the queue (3 frames) drops the oldest. Nothing depends on the window's display rate or on the counter.
Encoder: the system ffmpeg with Apple's hardware H.264 (h264_videotoolbox, fed yuv420p down a pipe) into a fragmented MP4,
so the file is playable even if the app is killed mid-recording (ffmpeg sees EOF and finalizes); without ffmpeg, cv2's
AVFoundation writer (also hardware; finalized only by a clean stop).
"""
import collections
import json
import os
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

import overlay_draw as OD

API = 2                     # pipeline.py checks this at import: a stale module mix (an app started mid-edit) fails at start-up, not mid-run
RES = collections.OrderedDict([('1080p', (1920, 1080)), ('720p', (1280, 720)), ('540p', (960, 540))])
BITRATE = {'1080p': '8M', '720p': '4M', '540p': '2500k'}
DEFAULT_RES = '1080p'
FPS_MODES = ('source', '24', '30')
DEFAULT_FPS = 'source'
LINUX = sys.platform.startswith('linux')   # the Jetson: the labelled video on NVENC through GStreamer (sources_linux.GstWriter)
BACKENDS = ('auto', 'ffmpeg', 'cv2') + (('gst',) if LINUX else ())
QUEUE = 3                   # frames waiting for the recorder thread; the oldest is dropped beyond that
MAX_GAP_S = 5.0             # a longer stall is cut from the video (sidecar "gap" line) instead of frozen
SLOT_TOL = 0.75             # slots: a frame within this of its expected slot keeps the sequence (no judder)
MIN_FREE_START_MB = 500     # refuse to start under this much free disk
MIN_FREE_STOP_MB = 150      # stop a running recording under this
DENSITY_N = 32              # the density map is stored at this size (from 96x96)
FRAG_MP4 = '+frag_keyframe+empty_moov+default_base_moof'


class RecordError(Exception):
    pass


def find_ffmpeg(ffmpeg=None):
    """(ffmpeg path | None, ffprobe path | None): the given / PATH ffmpeg and the ffprobe next to it (or on the PATH)."""
    ff = ffmpeg if ffmpeg and os.path.isfile(ffmpeg) else shutil.which('ffmpeg')
    probe = None
    if ff:
        cand = os.path.join(os.path.dirname(ff), 'ffprobe')
        probe = cand if os.path.isfile(cand) else shutil.which('ffprobe')
    return ff, probe or shutil.which('ffprobe')


_ENC_CACHE = {}


def has_videotoolbox(ffmpeg):
    """Does this ffmpeg have the h264_videotoolbox encoder? (checked once per path)"""
    if ffmpeg not in _ENC_CACHE:
        try:
            out = subprocess.run([ffmpeg, '-hide_banner', '-encoders'], capture_output=True, text=True, timeout=20).stdout
            _ENC_CACHE[ffmpeg] = ' h264_videotoolbox ' in out
        except Exception:
            _ENC_CACHE[ffmpeg] = False
    return _ENC_CACHE[ffmpeg]


draw_tags = OD.draw_tags


# ---------------------------------------------------------------------- writers
class _FfmpegWriter:
    """yuv420p frames down a pipe -> h264_videotoolbox -> fragmented MP4. ffmpeg finalizes the file on EOF, so an app that
    dies mid-recording still leaves a playable file."""
    name = 'ffmpeg h264_videotoolbox'

    def __init__(self, ffmpeg, path, w, h, fps, bitrate):
        self.path, self.err = path, collections.deque(maxlen=8)
        cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostats',
               '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{w}x{h}', '-framerate', str(fps), '-i', '-',
               '-an', '-c:v', 'h264_videotoolbox', '-b:v', bitrate, '-g', str(2 * fps), '-movflags', FRAG_MP4, '-f', 'mp4', '-y', path]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        threading.Thread(target=self._drain, daemon=True).start()
        time.sleep(0.15)                                  # a bad option or path fails at once: report it from start()
        if self.p.poll() is not None:
            raise RecordError(self.error() or f'ffmpeg exited with {self.p.returncode}')

    def _drain(self):
        for line in iter(self.p.stderr.readline, b''):
            self.err.append(line.decode(errors='replace').strip())

    def write(self, bgr):
        self.p.stdin.write(memoryview(cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)))   # planar yuv420p, contiguous: no copy

    def alive(self):
        return self.p.poll() is None

    def error(self):
        return ' | '.join(l for l in self.err if l)[-300:]

    def close(self):
        try:
            self.p.stdin.close()
        except Exception:
            pass
        try:
            self.p.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait(timeout=5)
        return None if self.p.returncode == 0 else (self.error() or f'ffmpeg exited with {self.p.returncode}')


class _Cv2Writer:
    """cv2.VideoWriter on AVFoundation (hardware H.264 through AVAssetWriter). Fallback without ffmpeg: constant bitrate
    chosen by macOS, and the file is only finalized by release()."""
    name = 'cv2 AVFoundation avc1'

    def __init__(self, path, w, h, fps):
        self.path = path
        self.w = cv2.VideoWriter(path, cv2.CAP_AVFOUNDATION, cv2.VideoWriter_fourcc(*'avc1'), float(fps), (w, h))
        if not self.w.isOpened():
            raise RecordError('cv2 AVFoundation writer could not open ' + path)

    def write(self, bgr):
        self.w.write(bgr)

    def alive(self):
        return True

    def error(self):
        return ''

    def close(self):
        self.w.release()
        return None


_GST_OK = []


def gst_writer_available():
    """Linux: GStreamer with NVENC H.264 and mp4mux (the 'gst' backend)? Checked once."""
    if not _GST_OK:
        try:
            import sources_linux
            _GST_OK.append(sources_linux.available('appsrc', 'nvvidconv', 'nvv4l2h264enc', 'h264parse', 'mp4mux', 'filesink'))
        except Exception:
            _GST_OK.append(False)
    return _GST_OK[0]


def open_writer(backend, ffmpeg, path, res, fps):
    """A video writer for `res` (a RES key) at `fps`: 'ffmpeg' (needs the ffmpeg path), 'cv2', or on Linux 'gst' (NVENC). Also
    used by render_labels.py."""
    w, h = RES[res]
    if backend == 'gst':
        import sources_linux
        try:
            return sources_linux.GstWriter(path, w, h, fps, BITRATE[res])
        except Exception as e:
            raise RecordError(f'GStreamer NVENC writer: {e}'[:300])
    if backend == 'ffmpeg':
        return _FfmpegWriter(ffmpeg, path, w, h, fps, BITRATE[res])
    return _Cv2Writer(path, w, h, fps)


# ---------------------------------------------------------------------- labels
def label_record(r, density_n=DENSITY_N):
    """A pipeline Result -> the labels record (plain Python; pass it through pipeline.clean for strict JSON)."""
    L = r.line
    viz_by = {t: v for t, v in r.viz}
    stacks = []
    for (rec, _m), cs in zip(r.recs, r.stack_cs):
        d = dict(rec)
        d['polys'] = OD.polys_of(cs)
        v = viz_by.get(rec.get('track'))
        if v is not None:
            dens = np.asarray(v['density'], np.float32)
            small = cv2.resize(dens, (density_n, density_n), interpolation=cv2.INTER_AREA)
            s, s_small = float(dens.sum()), float(small.sum())
            if s_small > 0:
                small *= s / s_small                                  # keep "sums to about the count"
            d['viz'] = dict(roi=[round(float(x), 1) for x in v['roi']],
                            boxes=[[round(float(b[0]), 1), round(float(b[1]), 1), round(float(b[2]), 1), round(float(b[3]), 1), round(float(b[4]), 3)]
                                   for b in v['boxes']],
                            points=[dict(head=h['head'], set=round(float(h['set']), 3),
                                         pts=[[round(float(x), 1), round(float(y), 1), round(float(p), 3), int(slot)] for x, y, p, slot in h['pts']])
                                    for h in v['points']],
                            density=np.round(small, 4).tolist(), density_n=density_n)
        stacks.append(d)
    inst = [dict(name=name, score=round(float(score), 3), class_id=int(cid), xyxy=[int(x) for x in xyxy], polys=OD.polys_of(cs))
            for name, score, cid, xyxy, cs in r.inst_c]
    return dict(type='update', uid=r.uid, seq=r.frame_seq, ref=r.src_ref, applied=r.applied_ref, wall=L['ts'], source=L['source'],
                counter=L['counter'], mask_model=L['mask_model'], counter_heads=L['counter_heads'], n_inst=L['n_inst'],
                classes=L['classes'], t_ms=L['t_ms'], rate_hz=L['rate_hz'], stacks=stacks, instances=inst)


# ---------------------------------------------------------------------- the recorder
class Recorder:
    """One recording at a time. Settings (raw, video, res, fps) apply at the next start(); start() / stop() / push() /
    on_result() / status() are thread-safe. `jsonable(obj)` makes a record strict JSON (pipeline.clean)."""

    def __init__(self, out_dir, ffmpeg=None, backend='auto', log=print, jsonable=None):
        self.dir, self.log, self.jsonable = out_dir, log, jsonable or (lambda o: o)
        self.ffmpeg, self.ffprobe = find_ffmpeg(ffmpeg)
        if backend not in BACKENDS:
            raise ValueError(f'backend {backend!r}: one of {BACKENDS}')
        self.backend = backend
        self.res, self.fps_mode, self.want_raw, self.want_video = DEFAULT_RES, DEFAULT_FPS, True, False
        self.lock = threading.Lock()
        self.s = None                                     # the running _Session
        self.last, self.error = None, None                # the last finished session's summary; the last problem

    # ---------------------------------------------------------------- settings
    def configure(self, res=None, fps=None, raw=None, video=None):
        if res is not None:
            if res not in RES:
                raise ValueError(f'resolution {res!r}: one of {", ".join(RES)}')
            self.res = res
        if fps is not None:
            if str(fps) not in FPS_MODES:
                raise ValueError(f'frame rate {fps!r}: one of {", ".join(FPS_MODES)}')
            self.fps_mode = str(fps)
        if raw is not None:
            self.want_raw = bool(raw)
        if video is not None:
            self.want_video = bool(video)

    def backend_name(self):
        """Which encoder a labelled video would use now."""
        if LINUX:                                     # no VideoToolbox / AVFoundation: NVENC through GStreamer, or nothing
            return 'gst' if self.backend in ('auto', 'gst') and gst_writer_available() else None
        if self.backend in ('auto', 'ffmpeg') and self.ffmpeg and has_videotoolbox(self.ffmpeg):
            return 'ffmpeg'
        if self.backend == 'ffmpeg':
            return None
        return 'cv2'

    @property
    def on(self):
        return self.s is not None

    # ---------------------------------------------------------------- start / stop
    def start(self, src, label=None, kind=None, meta=None, compose=None, tags=None, result=None, stamp=None):
        """Begin a recording of `src` (a sources.* object; a camera gets the raw copy, a file is its own raw). compose(frame)
        -> (frame with the latest overlay, result) and tags() feed the labelled video; result() the sidecar's polling.
        Raises RecordError with a message for the UI."""
        with self.lock:
            if self.s is not None:
                raise RecordError('already recording')
            if src is None:
                raise RecordError('no source to record')
            label = label or src.label
            video = self.want_video
            raw = self.want_raw and hasattr(src, 'set_raw')
            be = self.backend_name() if video else None
            if video and be is None:
                raise RecordError('the labelled video needs GStreamer with nvv4l2h264enc' if LINUX else
                                  'the labelled video needs ffmpeg with h264_videotoolbox (brew install ffmpeg)')
            os.makedirs(self.dir, exist_ok=True)
            free = shutil.disk_usage(self.dir).free / 2 ** 20
            if free < MIN_FREE_START_MB:
                raise RecordError(f'only {free:.0f} MB free on disk')
            sdir = os.path.join(self.dir, f"{stamp or time.strftime('%Y%m%d_%H%M%S')}_{_safe(label)}")
            fps = float(src.nominal_fps or src.fps or 20.0) if self.fps_mode == 'source' else float(self.fps_mode)
            fps = int(round(min(60.0, max(1.0, fps))))
            try:
                s = _Session(self, sdir, src, label, kind, fps, self.res if video else None, be, raw, meta or {},
                             compose or (lambda f: (f, None)), tags or (lambda: ()), result or (lambda: None))
            except RecordError as e:
                self.error = str(e)
                raise
            except Exception as e:
                self.error = f'{e!r}'[:200]
                raise RecordError(self.error)
            self.s, self.error = s, None
            self.log(f"recording -> {os.path.basename(sdir)}/ ({', '.join(s.what())})")
            return s.summary()

    def stop(self, reason=None):
        """Finish the recording (the files are finalized before this returns). Returns the summary, or None if not recording."""
        with self.lock:
            s, self.s = self.s, None
        if s is None:
            return None
        s.close(reason)
        self.last = s.summary()
        if s.error:
            self.error = s.error
        self.log(f"recording stopped: {s.n_labels} labels" + (f", video {s.frames} frames, {s.dup} repeated, {s.skipped} skipped, "
                 f"{s.dropped} dropped" if s.writer else '') + f", {s.elapsed():.1f} s, {s.size() / 2 ** 20:.1f} MB"
                 + (f'; {s.error}' if s.error else ''))
        return self.last

    def push(self, frame, t=None, src=None):
        """From the source's decoder thread, for every decoded frame (the labelled video): never blocks."""
        s = self.s
        if s is not None:
            s.push(frame, t if t is not None else time.monotonic(), src)

    def on_result(self, r):
        """From the counting worker: a new result -> one labels record, serialised on the recorder's thread."""
        s = self.s
        if s is not None:
            s.on_result(r)

    def note(self, d):
        """An event line in the sidecar (paused / resumed / unloaded / loaded ...), from any thread. d has 'type'."""
        s = self.s
        if s is not None:
            s._line(dict(d, wall=round(time.time(), 3), t=round(s.elapsed(), 3)))

    def status(self):
        s = self.s
        st = dict(on=s is not None, res=self.res, fps_mode=self.fps_mode, raw=self.want_raw, video=self.want_video, dir=self.dir,
                  backend=self.backend_name(), ffmpeg=bool(self.ffmpeg), error=self.error, last=self.last)
        if s is not None:
            st.update(s.summary())
        return st


def _safe(label):
    """'file:clip name.mp4' -> 'clip-name'; 'cam102 (192.168.1.102)' -> 'cam102'."""
    first = label.split()[0] if label.split() else 'x'
    base = first.split(':', 1)[-1] if ':' in first else first
    root, ext = os.path.splitext(base)
    if 1 <= len(ext) <= 5 and root:
        base = root
    return ''.join(c if c.isalnum() or c in '-_.' else '-' for c in base).strip('-.') or 'x'


class _Session:
    """One recording folder: labels.jsonl (always), raw*.mp4 (a camera, via the source) and labelled.mp4 (optional)."""

    def __init__(self, rec, sdir, src, label, kind, fps, res, backend, raw, meta, compose, tags, result):
        self.rec, self.dir, self.src, self.label, self.kind, self.fps, self.res = rec, sdir, src, label, kind, fps, res
        self.compose, self.tags, self.result = compose, tags, result
        self.t_start, self.wall_start = time.monotonic(), time.time()
        self.t0 = None                                    # monotonic time of the first video frame (video time 0)
        self.frames = self.dup = self.skipped = self.dropped = self.n_labels = 0
        self.gaps, self.error, self.stopped = [], None, None
        self.q, self.lq, self.cv, self.stop_ev = collections.deque(maxlen=QUEUE), collections.deque(), threading.Condition(), threading.Event()
        self.writer = self.jsonl = None
        self.files = {}
        self._size, self._size_t = {}, 0.0
        self.last_uid, self.cut = None, 0.0
        self.ms = collections.deque(maxlen=200)           # recorder-thread time per written video frame
        self.raw, self.raw_logged = raw, 0
        self.wlock = threading.Lock()                     # sidecar writes come from the recorder thread and note()
        os.makedirs(sdir, exist_ok=True)
        self.files['labels'] = os.path.join(sdir, 'labels.jsonl')
        self.jsonl = open(self.files['labels'], 'w')
        if res:
            self.files['video'] = os.path.join(sdir, 'labelled.mp4')
            self.writer = open_writer(backend, rec.ffmpeg, self.files['video'], res, fps)
        raw_input = getattr(src, 'path', None) if not raw else None
        self._line(dict(type='start', wall=round(self.wall_start, 3), iso=time.strftime('%Y-%m-%dT%H:%M:%S%z'), source=label, kind=kind,
                        source_fps=src.nominal_fps or src.fps or None, stream=getattr(src, 'stream', None) or None,
                        raw=('camera stream copy, see the raw lines' if raw else 'the input itself'), raw_input=raw_input,
                        video=dict(file='labelled.mp4', res=res, size=list(RES[res]), fps=fps, encoder=self.writer.name) if res else None,
                        labels=dict(polys='cv2.findContours + approxPolyDP 1.5 px, 1080p frame coordinates', density_n=DENSITY_N,
                                    ref='the source frame the update was computed on; applied = the frame shown when it took effect'),
                        meta=meta))
        self.thread = threading.Thread(target=self._run, name='recorder', daemon=True)
        self.thread.start()                               # the raw copy is started from that thread (the probe takes a second)

    def what(self):
        out = ['labels']
        if self.raw:
            out.insert(0, 'raw camera stream copy')
        if self.writer:
            out.append(f'labelled video {self.res} at {self.fps} fps ({self.rec.fps_mode}), {self.writer.name}')
        return out

    # ---------------------------------------------------------------- feeding (other threads)
    def push(self, frame, t, src):
        if self.writer is None or (src is not None and src is not self.src):
            return                                                   # no video, or a late frame from the source we just left
        with self.cv:
            if len(self.q) == self.q.maxlen:
                self.dropped += 1
            self.q.append((frame, t))
            self.cv.notify()

    def on_result(self, r):
        with self.cv:
            self.lq.append(r)
            self.cv.notify()

    # ---------------------------------------------------------------- the recorder thread
    def _prepare(self, frame):
        im, _ = self.compose(frame)                                  # frame + the latest overlay layer (a new array, or frame itself)
        w, h = RES[self.res]
        if im.shape[1] != w or im.shape[0] != h:
            out = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
        else:
            out = im.copy() if im is frame else im                   # never draw on the source's own buffer
        return OD.draw_tags(np.ascontiguousarray(out), self.tags())

    def _run(self):
        last_idx, last_out, t_check = -1, None, time.monotonic()
        max_gap = int(MAX_GAP_S * self.fps)
        try:
            if self.raw and not self.stop_ev.is_set():
                if hasattr(self.src, 'ensure_probed'):
                    self.src.ensure_probed()               # codec (hvc1 tag), size, rate: one short extra RTSP session
                self.src.set_raw(self.dir)                 # restarts the camera's ffmpeg with the -c copy output
            while True:
                with self.cv:
                    while not self.q and not self.lq and not self.stop_ev.is_set():
                        self.cv.wait(0.25)
                    if not self.q and not self.lq and self.stop_ev.is_set():
                        break
                    r = self.lq.popleft() if self.lq else None
                    item = self.q.popleft() if self.q and r is None else None
                if r is not None:
                    self._label(r)
                if item is None:
                    if time.monotonic() - t_check > 1.0:
                        t_check = time.monotonic()
                        self._housekeeping()
                    continue
                frame, t = item
                if self.t0 is None:                                  # video time 0 = the first frame
                    self.t0, n = t, 0
                else:
                    exp = last_idx + 1
                    pos = (t - self.t0 - self.cut) * self.fps
                    n = exp if abs(pos - exp) < SLOT_TOL else int(round(pos))
                if n <= last_idx:
                    self.skipped += 1
                    continue
                gap = n - last_idx - 1
                if last_out is not None and gap > max_gap:
                    cut = (gap - max_gap) / self.fps
                    self.cut += cut
                    n -= gap - max_gap
                    gap = max_gap
                    self.gaps.append(dict(t=round((last_idx + max_gap) / self.fps, 3), cut_s=round(cut, 2)))
                    self._line(dict(type='gap', t=self.gaps[-1]['t'], wall=round(time.time(), 3), cut_s=self.gaps[-1]['cut_s']))
                t_a = time.perf_counter()
                out = self._prepare(frame)
                for _ in range(gap):
                    self.writer.write(last_out)
                    self.dup += 1
                self.writer.write(out)
                self.ms.append((time.perf_counter() - t_a) * 1000)
                self.frames += 1
                last_idx, last_out = n, out
                if time.monotonic() - t_check > 1.0:
                    t_check = time.monotonic()
                    self._housekeeping()
        except (RecordError, BrokenPipeError, OSError) as e:
            self.error = (str(e) if isinstance(e, RecordError) else f'write failed: {e}')[:300]
            self.rec.log(f'recording stopped: {self.error}')
            if self.rec.s is self:                                   # end the session from the UI's point of view
                threading.Thread(target=self.rec.stop, args=(self.error,), daemon=True).start()
        except Exception as e:
            self.error = f'recorder failed: {e!r}'[:300]
            self.rec.log(self.error)
            if self.rec.s is self:
                threading.Thread(target=self.rec.stop, args=(self.error,), daemon=True).start()

    def _housekeeping(self):
        """Once a second: the encoder still runs, the disk has room, new raw parts get their sidecar line."""
        if self.writer is not None and not self.writer.alive():
            raise RecordError('encoder stopped: ' + (self.writer.error() or '?'))
        if shutil.disk_usage(self.rec.dir).free < MIN_FREE_STOP_MB * 2 ** 20:
            raise RecordError('disk nearly full')
        self._raw_lines()

    def _raw_lines(self):
        parts = getattr(self.src, 'raw_parts', None) if self.raw else None
        while parts and self.raw_logged < len(parts):
            p = parts[self.raw_logged]
            self.raw_logged += 1
            self._line(dict(type='raw', part=p['part'], file=os.path.basename(p['file']), wall=p['wall'], seq0=p['seq0'], proc=p['proc'],
                            restart_gap_s=getattr(self.src, 'restart_gap_s', None), stream=getattr(self.src, 'stream', None) or None))

    def _label(self, r):
        """One labels record for a new result (each result once)."""
        if r.uid == self.last_uid:
            return
        self.last_uid = r.uid
        self._raw_lines()
        d = label_record(r)
        if self.writer is not None:
            d['video'] = dict(t=round(self.elapsed(), 3), frame=self.frames)
        self._line(self.rec.jsonable(d))
        self.n_labels += 1

    def _line(self, d):
        fh = self.jsonl
        if fh is None:
            return
        with self.wlock:
            try:
                fh.write(json.dumps(d, allow_nan=False) + '\n')
                fh.flush()
            except (ValueError, TypeError) as e:                     # a NaN or a non-JSON value slipped through
                fh.write(json.dumps(dict(type=d.get('type'), wall=d.get('wall'), note=f'not serialisable: {e}'[:200])) + '\n')
                fh.flush()
            except (OSError, ValueError):
                pass

    # ---------------------------------------------------------------- closing / status
    def close(self, reason=None):
        if self.raw:
            try:
                self.src.set_raw(None)                               # restarts the camera's ffmpeg without the copy (finalizes raw.mp4)
            except Exception as e:
                self.rec.log(f'raw stop: {e!r}')
        self.stop_ev.set()
        with self.cv:
            self.cv.notify()
        self.thread.join(timeout=30)
        err = None
        if self.writer is not None:
            err = self.writer.close()
        if err and not self.error:
            self.error = err
        self.stopped = time.monotonic()
        self._raw_lines()
        self._line(dict(type='end', t=round(self.elapsed(), 3), wall=round(time.time(), 3), labels=self.n_labels,
                        video=dict(frames=self.frames, repeated=self.dup, skipped=self.skipped, dropped=self.dropped, gaps=self.gaps,
                                   ms_per_frame=round(float(np.mean(self.ms)), 2) if self.ms else None) if self.writer else None,
                        raw=dict(parts=len(getattr(self.src, 'raw_parts', []) or []), error=getattr(self.src, 'raw_error', None),
                                 frames=[p.get('frames') for p in getattr(self.src, 'raw_parts', []) or []]) if self.raw else None,
                        bytes=self.size(force=True), reason=reason, error=self.error))
        try:
            self.jsonl.close()
        except Exception:
            pass
        self.jsonl = None

    def elapsed(self):
        """Seconds recorded so far (video: slots written; else wall time since start)."""
        end = self.stopped or time.monotonic()
        if self.writer is not None:
            return 0.0 if self.t0 is None else max(0.0, end - self.t0 - self.cut)
        return end - self.t_start

    def _paths(self):
        d = dict(self.files)
        parts = getattr(self.src, 'raw_parts', None) if self.raw else None
        if parts:
            d['raw'] = [p['file'] for p in parts]
        return d

    def size(self, force=False):
        """{labels, video, raw} bytes (polled at most once a second) -> total; .sizes() has the parts."""
        now = time.monotonic()
        if force or now - self._size_t > 1.0:
            self._size_t = now
            out = {}
            for key, p in self._paths().items():
                tot = 0
                for f in (p if isinstance(p, list) else [p]):
                    try:
                        tot += os.path.getsize(f)
                    except OSError:
                        pass
                out[key] = tot
            self._size = out
        return sum(self._size.values())

    def sizes(self):
        self.size()
        return dict(self._size)

    def summary(self):
        src = self.src
        raw_on = bool(self.raw and getattr(src, 'raw_dir', None) == self.dir and not getattr(src, 'raw_error', None))
        files = self._paths()
        return dict(label=self.label, kind=self.kind, stem=self.dir, dir=self.dir, files={k: (v if isinstance(v, list) else v) for k, v in files.items()},
                    fps=self.fps, fps_mode=self.rec.fps_mode, res=self.res, encoder=self.writer.name if self.writer else None,
                    elapsed_s=round(self.elapsed(), 1), bytes=self.size(), sizes=self.sizes(), labels=self.n_labels,
                    frames=self.frames, repeated=self.dup, skipped=self.skipped, dropped=self.dropped, gaps=len(self.gaps),
                    ms_per_frame=round(float(np.mean(self.ms)), 2) if self.ms else None,
                    raw_wanted=self.raw, raw_on=raw_on, raw_parts=len(files.get('raw', [])), raw_error=getattr(src, 'raw_error', None) if self.raw else None,
                    restart_gap_s=getattr(src, 'restart_gap_s', None) if self.raw else None, stream=getattr(src, 'stream', None) or None,
                    error=self.error, wall_start=round(self.wall_start, 3))


# ---------------------------------------------------------------------- self-check (used by --selftest)
def verify(path, ffprobe=None):
    """(width, height, frames, duration_s) of a video file, by ffprobe if given, else cv2."""
    if ffprobe:
        r = subprocess.run([ffprobe, '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
                            'stream=width,height,nb_read_frames', '-show_entries', 'format=duration', '-of', 'json', path],
                           capture_output=True, text=True, timeout=60)
        j = json.loads(r.stdout or '{}')
        st = (j.get('streams') or [{}])[0]
        return int(st.get('width', 0)), int(st.get('height', 0)), int(st.get('nb_read_frames', 0)), float(j.get('format', {}).get('duration', 0))
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        return 0, 0, 0, 0.0
    w, h, fps = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), cap.get(cv2.CAP_PROP_FPS) or 0
    n = 0
    while cap.read()[0]:
        n += 1
    cap.release()
    return w, h, n, (n / fps if fps else 0.0)


class _FakeSource:
    """What the recorder needs from a source, for the self-check (a 'file' kind: its own raw)."""

    def __init__(self, fps):
        self.label, self.nominal_fps, self.fps, self.seq, self.path = 'selftest', fps, fps, 0, '/dev/null'
        self.stop = threading.Event()

    def ref_of(self, seq):
        return dict(index=seq - 1, epoch=0, seq=seq, wall=round(time.time(), 3))


class _FakeResult:
    """A Result look-alike: one round stack, one instance, a viz with boxes / points / density."""
    _n = 0

    def __init__(self, shown, seq):
        _FakeResult._n += 1
        self.uid, self.frame_seq = _FakeResult._n, seq
        m = np.zeros((1080, 1920), np.uint8)
        cv2.circle(m, (600, 500), 150, 1, -1)
        rec = dict(track=1, pool=shown + 0.2, count_raw=shown, shown=shown, rings=shown, n_hist=1, roi=[450, 350, 750, 650], area=int(m.sum()),
                   occluded=False, warmup=False, rebaseline=False, heads=[shown + 0.1] * 6, heads_used=['quinn_s0'])
        self.recs = [(rec, m)]
        self.stack_cs = [cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]
        self.inst_c = [('forcep_stack', 0.9, 1, (450, 350, 750, 650), self.stack_cs[0])]
        dens = np.zeros((96, 96), np.float32)
        dens[40:56, 40:56] = shown / 256.0
        self.viz = [(1, dict(roi=[450.0, 350.0, 750.0, 650.0], boxes=[[500, 400, 540, 440, 0.8], [560, 400, 600, 440, 0.3]],
                             points=[dict(head='quinn_s0', set=float(shown), pts=[[520.0, 420.0, 0.9, 0], [580.0, 420.0, 0.4, 1]])], density=dens))]
        self.stack_tags = [OD.count_tag(shown, False, cv2.boundingRect(m), 1920, 1080)]
        self.line = dict(ts=time.time(), source='selftest', seq=seq, frame=f'selftest#{seq}', counter=True, n_inst=1, mask_model='seg7_432',
                         counter_heads='pool_v1', classes={'forcep_stack': 1}, stacks=[rec], t_ms={'total': 7000.0}, rate_hz=0.14)
        self.src_ref, self.applied_ref = dict(index=seq - 1, epoch=0, seq=seq), dict(index=seq - 1, epoch=0, seq=seq)
        self.gen, self.t, self.heat = 0, time.monotonic(), []
        self.layers, self.lock = {}, threading.Lock()


def selfcheck(out_dir, ffmpeg=None, backend='auto', seconds=2.0, src_fps=15, fps_mode='source', res='540p'):
    """Record `seconds` of synthetic frames (with labels and a changing result) from a `src_fps` source at `fps_mode`, with
    the labelled video on, and verify the files. Returns a report string; raises on failure. Used by qt_app --selftest."""
    rec = Recorder(out_dir, ffmpeg=ffmpeg, backend=backend, log=lambda *a: None)
    be = rec.backend_name()
    if be is None:
        raise RecordError(f'no encoder for backend {backend!r}')
    rec.configure(res=res, fps=fps_mode, raw=True, video=True)
    w, h = RES[res]
    n_src = int(round(seconds * src_fps))
    src = _FakeSource(src_fps)
    cur = [_FakeResult(5, 0)]

    def compose(f):
        r = cur[0]
        out = f.copy()
        layer = OD.new_layer(1920, 1080)
        OD.draw_stacks(layer, [('ok', r.stack_cs[0])])
        OD.apply_layer(out, layer, OD.layer_mask(layer))
        return out, r
    rec.start(src, kind='file', meta=dict(selftest=True), compose=compose, tags=lambda: cur[0].stack_tags, result=lambda: cur[0],
              stamp=f'selftest_{be}_{fps_mode}')
    rec.on_result(cur[0])
    t0 = time.monotonic()
    for i in range(n_src):
        f = np.full((1080, 1920, 3), (20 + 2 * i) % 255, np.uint8)
        cv2.circle(f, (300 + 20 * i, 500), 80, (60, 180, 220), -1)
        src.seq = i + 1
        if i and i % 10 == 0:
            cur[0] = _FakeResult(5 + i // 10, i + 1)
            rec.on_result(cur[0])
        rec.push(f, time.monotonic(), src)
        time.sleep(max(0.0, t0 + (i + 1) / src_fps - time.monotonic()))
    s = rec.stop()
    if s['error']:
        raise RecordError(s['error'])
    path = s['files']['video']
    vw, vh, vn, vd = verify(path, rec.ffprobe)
    n_out = int(round(seconds * s['fps']))
    lines = [json.loads(l) for l in open(s['files']['labels'])]
    ups = [l for l in lines if l['type'] == 'update']
    ok = (vw, vh) == (w, h) and abs(vn - n_out) <= 2 and abs(vd - seconds) <= 0.2 and len(ups) == 1 + (n_src - 1) // 10 \
        and ups[0]['stacks'][0]['polys'] and ups[0]['stacks'][0]['viz']['density_n'] == DENSITY_N and lines[-1]['type'] == 'end'
    rep = (f"{s['encoder']} {fps_mode}->{s['fps']} fps: {os.path.basename(s['dir'])}/labelled.mp4 {vw}x{vh}, {vn} frames, {vd:.2f} s "
           f"({'ffprobe' if rec.ffprobe else 'cv2'}); {s['frames']} written, {s['repeated']} repeated, {s['skipped']} skipped, "
           f"{s['dropped']} dropped, {s['ms_per_frame']} ms/frame; labels.jsonl {len(lines)} lines, {len(ups)} updates "
           f"({len(ups[0]['stacks'][0]['polys'][0]) if ups and ups[0]['stacks'][0]['polys'] else 0}-point outline)")
    if not ok:
        raise RecordError('recording check failed: ' + rep)
    return rep
