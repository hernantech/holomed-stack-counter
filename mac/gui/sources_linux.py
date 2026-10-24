"""sources_linux.py - the Linux (Jetson AGX Orin) media layer of the app: GStreamer with NVDEC / NVENC where the Mac uses ffmpeg
and VideoToolbox. sources.py, recorder.py and tablet_link.py import it only on Linux; the Mac paths do not change.

GstCamSource, a camera (or a 4K clip standing in for one), has FfmpegSource's interface:
    rtspsrc (TCP, latency 200) ! rtph265depay ! h265parse config-interval=-1 ! byte-stream, alignment=au ! tee
      tee ! queue ! nvv4l2decoder ! nvvidconv ! BGRx ! appsink     the counter's frames: NVDEC, as quinn_quentin_pool_v1's rtsp_cam.py
      tee ! queue (leaky) ! appsink                                the camera's own access units: the tablets and raw.mp4
  - 4K BGRx -> 1080p: cv2 INTER_AREA on the mapped buffer, then BGRA -> BGR. That is bit-identical to the validated path
    (rtsp_cam's BGRx[..., :3] copy, then live_count's INTER_AREA 4K -> 1080p): 0 differing pixels on all 113 frames of a cam102
    4K clip, 4 ms per frame instead of 58.
  - A pad probe on the tee numbers the access units as they pass it; a decoded frame takes the number of its access unit (by
    PTS). A frame's seq is therefore the seq its access unit carries to the tablets, and its index in raw.mp4 is seq minus the
    part's first seq.
  - One RTSP session per camera: both branches share it, and close() tears it down before the next source opens.
  - View only: RTSP DESCRIBE / SETUP / PLAY. No PTZ, focus, zoom or settings. The login (sources._cam_auth) goes into rtspsrc's
    user-id / user-pw properties, never into a launch string or a log line (mask_url).
  - A clip (a file:// url or a path, e.g. $HOLOMED_CAM_URL_CAM102=file:///.../clip.mp4) plays at its own rate and loops: tests
    without a camera session.
RawMux writes raw.mp4 while recording, from the same access units: no restart, no second session, no re-encode (appsrc !
  h265parse ! mp4mux, 1 s fragments, so a kill keeps everything up to the last fragment). It starts at the last keyframe
  before the record start (a GOP cache), so no frame from there on is missing. Constant-rate timestamps: sample k at k / 20 s.
  A frame's ref (labels) is its sample index in the file: seq - the part's first seq, minus access units that never reached
  the file (a clip's loop flushes a few; a camera only if Python fell 12 s behind).
GstEncoder is the tablet link's encode mode (file sources) on NVENC, with tablet_link.Encoder's interface.
GstWriter is the recorder's labelled video on NVENC H.264, fragmented MP4.
"""
import collections
import os
import re
import sys
import threading
import time
import urllib.parse

import cv2
import numpy as np

if '/usr/lib/python3/dist-packages' not in sys.path:
    sys.path.append('/usr/lib/python3/dist-packages')   # the system gi, appended (the venv's numpy / cv2 keep precedence), as rtsp_cam

_GST = []


def gst():
    """The Gst module (PyGObject), initialised once. Raises ImportError / ValueError without GStreamer."""
    if not _GST:
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        Gst.init(None)
        _GST.append(Gst)
    return _GST[0]


def available(*elements):
    """Is GStreamer importable here, with these elements?"""
    try:
        Gst = gst()
    except Exception:
        return False
    return all(Gst.ElementFactory.find(e) is not None for e in elements)


def mask_url(url):
    """rtsp://user:pass@host/... -> rtsp://***@host/... (for logs and errors)."""
    return re.sub(r'(//)[^/@]*@', r'\1***@', str(url or ''))


def split_auth(url):
    """-> (url without the login, user, password); user / password unquoted, '' when there is none."""
    u = urllib.parse.urlsplit(url)
    if '@' not in u.netloc:
        return url, '', ''
    cred, host = u.netloc.rsplit('@', 1)
    user, _, pw = cred.partition(':')
    return u._replace(netloc=host).geturl(), urllib.parse.unquote(user), urllib.parse.unquote(pw)


def _bits(rate):
    """'4M' / '2500k' / 4000000 -> bits per second."""
    s = str(rate).strip().lower()
    mul = 1_000_000 if s.endswith('m') else 1000 if s.endswith('k') else 1
    return int(float(s.rstrip('mk')) * mul)


def _bus_errors(pipe, Gst):
    """Pending ERROR messages of a pipeline's bus -> text (empty if none)."""
    bus, out = pipe.get_bus(), []
    while True:
        m = bus.pop_filtered(Gst.MessageType.ERROR)
        if m is None:
            return ' | '.join(out)
        err, dbg = m.parse_error()
        out.append(mask_url(err.message))


def _finish(pipe, Gst, appsrc=None, timeout=5.0):
    """End a pipeline cleanly: EOS from its appsrc (so a muxer writes its index), wait for EOS / ERROR, then NULL. -> error or None."""
    err = None
    try:
        if appsrc is not None:
            appsrc.emit('end-of-stream')
            m = pipe.get_bus().timed_pop_filtered(int(timeout * 1e9), Gst.MessageType.EOS | Gst.MessageType.ERROR)
            if m is None:
                err = f'no EOS within {timeout:g} s'
            elif m.type == Gst.MessageType.ERROR:
                err = mask_url(m.parse_error()[0].message)
    finally:
        pipe.set_state(Gst.State.NULL)
    return err


# ---------------------------------------------------------------------- camera / clip source
CODECS = {'h265': ('rtph265depay', 'h265parse', 'video/x-h265', 'hevc'), 'h264': ('rtph264depay', 'h264parse', 'video/x-h264', 'h264')}


def _has_key(codec, au):
    import tablet_link as TL
    return TL.has_key(codec, au)


def make_camera_source(cam):
    """The camera source for sources.camera_source() on Linux."""
    return GstCamSource(cam)


def _base():
    import sources as S
    return S


class GstCamSource(_base()._Base):
    """A site camera through GStreamer (see the module docstring). FfmpegSource's interface: latest(), ref_of(seq), set_raw(dir),
    raw_parts, ensure_probed(), passthrough (a tablet_link.Relay, set before start()), decoder health in decode_fps /
    decode_errors / restarts. url: fixed for tests (rtsp://..., file:///..., or a path); default sources.rtsp_url(cam) at each
    (re)connect."""
    STALL_S = 10.0      # no decoded frame for this long after the first: reconnect
    OPEN_S = 20.0       # no first frame within this: reconnect (with backoff)
    LOG_S = 10.0
    GOP_MAX = 400       # access units kept since the last keyframe (the cameras key every 80 frames)
    passthrough = None

    def __init__(self, cam, url=None):
        S = _base()
        ip = S.CAMS[cam][0] if cam in S.CAMS else ''
        super().__init__(f'{cam} ({ip})' if ip else cam)
        self.S, self.cam, self._url, self.Gst = S, cam, url, gst()
        self._codec_env = os.environ.get(f'HOLOMED_CAM_CODEC_{cam.upper()}')
        self.codec = (self._codec_env or 'h265').strip().lower()
        if self.codec not in CODECS:
            raise ValueError(f'{cam}: codec {self.codec!r}, one of {", ".join(CODECS)}')
        self.passthrough_codec = CODECS[self.codec][3]
        self.nominal_fps, self.stream = S.CAM_FPS, {}
        self.raw_dir, self.raw_parts, self.raw_error, self.restart_gap_s = None, [], None, None
        self.proc_n, self.proc_seq = 0, 0               # pipelines started (FfmpegSource: ffmpeg processes); frames from the current one
        self.hw_scale = False                           # the 4K -> 1080p scale is cv2 INTER_AREA on the CPU (the validated path)
        self.decoder = 'NVDEC (nvv4l2decoder) + nvvidconv BGRx, cv2 INTER_AREA to 1080p'
        self.decode_fps, self.decode_errors, self.decode_errors_total, self.restarts = None, 0, 0, 0
        self.is_file, self.url_shown = False, ''
        self.au_n = 0                                   # access units numbered so far, all pipelines: an AU's seq is its number
        self.aus = self.keys = self.au_gaps = 0
        self.cost_ms = collections.deque(maxlen=100)    # decode thread: map + resize + convert per frame
        self._map, self._map_lock = collections.OrderedDict(), threading.Lock()   # buffer pts -> seq (the current pipeline)
        self._gop, self._gop_lock = [], threading.Lock()
        self._mux, self._mux_lock, self._part = None, threading.RLock(), None
        self._live_gen, self._pipe, self._seq0 = 0, None, 1
        self._last_au, self._pt_started, self._warned_pts = None, False, False

    # ---------------------------------------------------------------- the source thread
    def _run(self):
        Gst = self.Gst
        backoff = 1.0
        while not self.stop.is_set():
            url = self._url or self.S.rtsp_url(self.cam)
            self.url_shown = mask_url(url)
            self.status, self.error = ('reconnecting' if self.proc_n else 'connecting'), None
            try:
                pipe = self._build(Gst, url)
            except Exception as e:
                self.status, self.error = 'error', mask_url(repr(e))[:300]
                self.S.log(f'{self.label}: cannot build the pipeline for {self.url_shown}: {self.error}')
                self.stop.wait(min(backoff, 10)); backoff *= 2
                continue
            self.proc_n += 1
            gen = self._live_gen = self.proc_n
            if self.proc_n > 1:
                self.restarts += 1
            self.proc_seq, self.decode_errors, self._seq0 = 0, 0, self.au_n + 1
            with self._map_lock:
                self._map.clear()
            with self._gop_lock:
                self._gop = []
            self._last_au, self._pt_started = None, False
            ths = [threading.Thread(target=self._decode_loop, args=(pipe.get_by_name('sink'), gen), daemon=True),
                   threading.Thread(target=self._au_loop, args=(pipe.get_by_name('raw'), gen), daemon=True)]
            for th in ths:
                th.start()
            self._pipe = pipe
            pipe.set_state(Gst.State.PLAYING)
            why = self._watch(pipe, gen)
            self._live_gen = 0                          # the branch threads end
            pipe.set_state(Gst.State.NULL)              # RTSP TEARDOWN: the session is gone before the next one opens
            self._pipe = None
            for th in ths:
                th.join(timeout=2)
            got = self.proc_seq
            if self.raw_dir and not self.stop.is_set():
                with self._mux_lock:                    # an unplanned reconnect while recording: raw_2.mp4 from the next keyframe
                    self._close_part()
                    self.raw_error = f'reconnected after {got} frames: {why}'
                    self._open_part()
            if self.stop.is_set():
                break
            if not got and not self.is_file and self._codec_env is None and any(k in why for k in ('not-linked', 'not negotiated')):
                self._swap_codec(why)                     # the stream is the other codec (ONVIF says H264 for both cameras; they send HEVC)
            self.status, self.error, self.fps, self.decode_fps = 'reconnecting', why, 0.0, None
            backoff = 1.0 if got else backoff
            self.S.log(f'{self.label}: {why} after {got} frames, {self.decode_errors} decode errors; reconnecting in {min(backoff, 10):g} s')
            self.stop.wait(min(backoff, 10)); backoff *= 2

    def _swap_codec(self, why):
        """No frame and a linking error: the camera sends the other codec. Switch, and tell the tablets' relay."""
        self.codec = 'h264' if self.codec == 'h265' else 'h265'
        self.passthrough_codec = CODECS[self.codec][3]
        if self.passthrough is not None:
            self.passthrough.codec = self.passthrough_codec
        self.S.log(f'{self.label}: {why[:80]}: trying {self.codec} next')

    def _build(self, Gst, url):
        depay, parse, caps, _ = CODECS[self.codec]
        path = url[7:] if url.startswith('file://') else url if url.startswith('/') else None
        self.is_file = path is not None
        if self.is_file:
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            head = f'filesrc name=src ! qtdemux ! {parse}'
        elif url.startswith('rtsp://'):
            head = f'rtspsrc name=src latency=200 protocols=tcp ! {depay} ! {parse}'
        else:
            raise ValueError(f'not an rtsp:// url, a file:// url or a path: {mask_url(url)}')
        sync = 'true' if self.is_file else 'false'     # a clip plays at its own rate; a camera at the rate it arrives
        desc = (f'{head} config-interval=-1 ! {caps},stream-format=byte-stream,alignment=au ! tee name=t '
                f't. ! queue max-size-buffers=8 ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! '
                f'appsink name=sink drop=true max-buffers=2 sync={sync} '
                f't. ! queue leaky=downstream max-size-buffers=240 max-size-bytes=0 max-size-time=0 ! '
                f'appsink name=raw drop=true max-buffers=240 sync={sync}')
        pipe = Gst.parse_launch(desc)
        src = pipe.get_by_name('src')
        if self.is_file:
            src.set_property('location', path)
        else:
            loc, user, pw = split_auth(url)
            src.set_property('location', loc)           # properties, not the launch string: the login is never in a description
            if user:
                src.set_property('user-id', user)
                src.set_property('user-pw', pw)
            del pw
        pipe.get_by_name('t').get_static_pad('sink').add_probe(Gst.PadProbeType.BUFFER, self._probe, self.proc_n + 1)
        return pipe

    def _probe(self, pad, info, gen):
        """Streaming thread, every access unit entering the tee: give it the next seq (keyed by its PTS for both branches)."""
        buf = info.get_buffer()
        if buf is not None and gen == self._live_gen:
            with self._map_lock:
                self.au_n += 1
                if buf.pts != self.Gst.CLOCK_TIME_NONE:
                    self._map[buf.pts] = self.au_n
                    while len(self._map) > 600:
                        self._map.popitem(last=False)
        return self.Gst.PadProbeReturn.OK

    def _seq_of(self, pts):
        with self._map_lock:
            return self._map.get(pts)

    def _watch(self, pipe, gen):
        """Bus messages and the stall watchdog until this pipeline should end -> the reason."""
        Gst = self.Gst
        bus = pipe.get_bus()
        t_start, t_log, n_log, e_log = time.monotonic(), time.monotonic(), 0, 0
        kinds = Gst.MessageType.ERROR | Gst.MessageType.WARNING | Gst.MessageType.EOS
        while not self.stop.is_set():
            m = bus.timed_pop_filtered(250 * Gst.MSECOND, kinds)
            if m is not None:
                if m.type == Gst.MessageType.ERROR:
                    return 'GStreamer error: ' + mask_url(m.parse_error()[0].message)[:200]
                if m.type == Gst.MessageType.WARNING:
                    txt = mask_url(m.parse_warning()[0].message)
                    if self.proc_seq:                     # before the first frame: the join (mid-GOP), expected
                        self.decode_errors += 1
                        self.decode_errors_total += 1
                    if self.decode_errors in (1, 10, 100) or self.decode_errors % 1000 == 0:
                        self.S.log(f'{self.label}: GStreamer warning: {txt[:160]}')
                    continue
                if m.type == Gst.MessageType.EOS:
                    if not self.is_file:
                        return 'end of stream'
                    ok = pipe.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT, 0)
                    if not ok:
                        return 'clip ended (seek to the start failed)'
                    self.epoch += 1                       # a loop: the counter's tracks reset, as for a file source
                    continue
            now = time.monotonic()
            if self.proc_seq == 0 and now - t_start > self.OPEN_S:
                return f'no frame within {self.OPEN_S:g} s'
            if self.proc_seq and now - self.t > self.STALL_S:
                return f'no frame for {self.STALL_S:g} s'
            if now - t_log >= self.LOG_S and self.proc_seq:
                self.decode_fps = round((self.proc_seq - n_log) / (now - t_log), 1)
                errs = self.decode_errors - e_log
                if errs or self.decode_fps < 0.75 * self.nominal_fps:
                    self.S.log(f'{self.label}: decoder {self.decode_fps} fps ({self.nominal_fps:g} nominal), {errs} warnings in {now - t_log:.0f} s')
                t_log, n_log, e_log = now, self.proc_seq, self.decode_errors
        return 'closed'

    # ---------------------------------------------------------------- decode branch: the counter's frames
    def _decode_loop(self, sink, gen):
        Gst, W, H = self.Gst, self.S.W, self.S.H
        while not self.stop.is_set() and gen == self._live_gen:
            s = sink.emit('try-pull-sample', 500 * Gst.MSECOND)
            if s is None:
                continue
            t0 = time.perf_counter()
            buf = s.get_buffer()
            st = s.get_caps().get_structure(0)
            w, h = st.get_value('width'), st.get_value('height')
            ok, mi = buf.map(Gst.MapFlags.READ)
            if not ok:
                continue
            try:
                a = np.frombuffer(mi.data, np.uint8)
                stride = a.size // h
                v = a[:h * stride].reshape(h, stride)[:, :w * 4].reshape(h, w, 4)
                f4 = v if (w, h) == (W, H) else cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA)
                frame = cv2.cvtColor(f4, cv2.COLOR_BGRA2BGR)
            finally:
                buf.unmap(mi)
            self.cost_ms.append((time.perf_counter() - t0) * 1000)
            seq = self._seq_of(buf.pts)
            if seq is None or seq <= self.seq:
                if not self._warned_pts:
                    self._warned_pts = True
                    self.S.log(f'{self.label}: a decoded frame without a matching access unit (pts {buf.pts}); numbering it after the last')
                seq = self.seq + 1
            if self.proc_seq == 0:
                self.stream.update(codec_name=self.passthrough_codec, width=w, height=h, fps=self.nominal_fps)
                self.status = 'live'
                self.S.log(f'{self.label}: live, {self.url_shown}: {self.passthrough_codec} {w}x{h}; {self.decoder}'
                           + (f'; restart {self.restarts}' if self.restarts else ''))
            self.status = 'live'
            self.proc_seq += 1
            self._push_seq(frame, seq, dict(index=seq - self._seq0, part=None, proc=self.proc_n, errors=self.decode_errors,
                                            pts_ns=int(buf.pts) if buf.pts != Gst.CLOCK_TIME_NONE else None))

    def _push_seq(self, frame, seq, ref):
        """_Base._push with the frame's own seq (its access unit's number) instead of a running count."""
        now = time.monotonic()
        with self.lock:
            self.frame, self.seq, self.t = frame, seq, now
            ref['seq'], ref['wall'] = seq, round(time.time(), 3)
            self._refs[seq] = ref
            while len(self._refs) > 512:
                self._refs.popitem(last=False)
        self._ts.append(now)
        if len(self._ts) > 5:
            span = self._ts[-1] - self._ts[0]
            self.fps = (len(self._ts) - 1) / span if span > 0 else 0.0
        cb = self.on_frame
        if cb is not None:
            cb(frame, now, self)

    def ref_of(self, seq):
        """Where frame `seq` is: while a raw part holds it, its index in that file (seq - the part's first seq; pts_time =
        index / fps) and the part; else its index in this session (counted in access units). Plus proc, errors, seq, wall."""
        r = super().ref_of(seq)
        if r is None:
            return None
        for p in reversed(self.raw_parts):
            s0 = p.get('seq0')
            if s0 is not None and s0 <= seq and (p.get('seq_end') is None or seq <= p['seq_end']):
                missing = 0
                for at, cum in p.get('gap_marks') or ():     # access units that never reached the file, before this one
                    if at > seq:
                        break
                    missing = cum
                k = seq - s0 - missing
                r.update(index=k, part=p['part'], pts_time=round(k / (self.nominal_fps or 20.0), 3))
                break
        return r

    # ---------------------------------------------------------------- access-unit branch: tablets + raw.mp4
    def _au_loop(self, raw, gen):
        Gst = self.Gst
        while not self.stop.is_set() and gen == self._live_gen:
            s = raw.emit('try-pull-sample', 500 * Gst.MSECOND)
            if s is None:
                continue
            buf = s.get_buffer()
            ok, mi = buf.map(Gst.MapFlags.READ)
            if not ok:
                continue
            try:
                au = bytes(mi.data)                     # alignment=au: one buffer is one access unit
            finally:
                buf.unmap(mi)
            seq = self._seq_of(buf.pts)
            if seq is None:
                seq = (self._last_au or self._seq0 - 1) + 1
            self._au(seq, au)

    def _au(self, seq, au):
        key = _has_key(self.passthrough_codec, au)
        self.aus += 1
        self.keys += key
        if self._last_au is not None and seq != self._last_au + 1:
            self.au_gaps += max(0, seq - self._last_au - 1)  # the leaky queue dropped some (Python more than 12 s behind)
        self._last_au = seq
        with self._gop_lock:
            if key:
                self._gop = []
            if self._gop or key:
                self._gop.append((seq, key, au))
                if len(self._gop) > self.GOP_MAX:
                    self._gop = []
        with self._mux_lock:
            mux = self._mux
            if mux is not None:
                mux.push(seq, key, au)
                p = self._part
                if p is not None and p.get('seq0') is None and mux.seq0 is not None:
                    p['seq0'] = mux.seq0
        pt = self.passthrough
        if pt is not None:
            if not self._pt_started:
                self._pt_started = True
                pt.restart(seq)                          # a new pipeline: the tablets' GOP cache starts over
            if hasattr(pt, 'au'):
                pt.au(seq, au)
            else:                                        # a tablet_link without Relay.au: the same through its fields
                pt.seq0, pt.k = seq, 0
                pt._au(au)

    # ---------------------------------------------------------------- recording: raw.mp4 from the access units
    def set_raw(self, out_dir):
        """Start writing the camera's own stream to <out_dir>/raw.mp4 (raw_2.mp4 ... after a reconnect), or stop (None).
        No restart and no hitch: the file starts at the last keyframe before this call. Returns at once."""
        out_dir = out_dir or None
        if out_dir == self.raw_dir or self.stop.is_set():
            return
        with self._mux_lock:
            self._close_part()
            self.raw_dir = out_dir
            if out_dir:
                self.raw_error, self.raw_parts = None, []
                self._open_part()
        self.restart_gap_s = 0.0                         # FfmpegSource's restart hitch: none here

    def _open_part(self):
        part = len(self.raw_parts) + 1
        path = os.path.join(self.raw_dir, 'raw.mp4' if part == 1 else f'raw_{part}.mp4')
        try:
            mux = RawMux(path, self.passthrough_codec, self.nominal_fps or 20.0)
        except Exception as e:
            self.raw_error = f'raw.mp4: {e!r}'[:300]
            self.S.log(f'{self.label}: {self.raw_error}')
            return
        with self._gop_lock:
            gop = list(self._gop)
        for seq, key, au in gop:                          # from the last keyframe: the frames just before the start are in the file
            mux.push(seq, key, au)
        p = dict(part=part, file=path, wall=round(time.time(), 3), seq0=mux.seq0, proc=self.proc_n, gap_marks=mux.gap_marks)
        self.raw_parts.append(p)
        self._mux, self._part = mux, p

    def _close_part(self):
        mux, p, self._mux, self._part = self._mux, self._part, None, None
        if mux is None:
            return
        err = mux.close()
        if p is not None:
            p.update(frames=mux.n, seq_end=mux.last, gaps=mux.gaps)
            if p.get('seq0') is None:
                p['seq0'] = mux.seq0
        if err:
            self.raw_error = f'raw part {p and p["part"]}: {err}'
            self.S.log(f'{self.label}: {self.raw_error}')

    def raw_part(self):
        return self.raw_parts[-1] if self.raw_parts and self.raw_dir else None

    def ensure_probed(self):
        """FfmpegSource probes the stream with ffprobe for the recording; here the caps already say it (no extra session)."""

    def status_extra(self):
        c = list(self.cost_ms)
        return dict(decoder=self.decoder, aus=self.aus, keyframes=self.keys, au_gaps=self.au_gaps,
                    convert_ms=round(float(np.median(c)), 1) if c else None, url=self.url_shown)

    def close(self):
        self.stop.set()
        self.th.join(timeout=6)                          # the source thread sets the pipeline to NULL (RTSP teardown)
        p = self._pipe
        if p is not None and self.th.is_alive():
            p.set_state(self.Gst.State.NULL)
        with self._mux_lock:
            self._close_part()                           # raw.mp4 gets its index
        self.raw_dir = None


# ---------------------------------------------------------------------- raw.mp4
class RawMux:
    """Access units (Annex-B, one per frame) -> fragmented MP4 (hvc1 / avc1), from the first keyframe pushed. Sample k has pts
    k / fps. gap_marks: [(seq after a gap, access units missing so far)], so sample index = seq - seq0 - missing."""

    def __init__(self, path, codec, fps):
        Gst = self.Gst = gst()
        parse, caps = ('h265parse', 'video/x-h265') if codec == 'hevc' else ('h264parse', 'video/x-h264')
        fmt = 'hvc1' if codec == 'hevc' else 'avc'
        desc = (f'appsrc name=src format=time is-live=false block=false max-bytes=0 '
                f'caps="{caps},stream-format=byte-stream,alignment=au" ! {parse} ! {caps},stream-format={fmt},alignment=au ! '
                f'mp4mux fragment-duration=1000 ! filesink name=fs')
        self.pipe = Gst.parse_launch(desc)
        self.pipe.get_by_name('fs').set_property('location', path)
        self.src = self.pipe.get_by_name('src')
        self.dur = int(round(1e9 / fps))
        self.seq0 = self.last = None
        self.n = self.gaps = 0
        self.gap_marks = []
        self.path = path
        self.pipe.set_state(Gst.State.PLAYING)

    def push(self, seq, key, au):
        Gst = self.Gst
        if self.seq0 is None:
            if not key:
                return False                                 # a file starts at a keyframe
            self.seq0 = seq
        if seq <= (self.last if self.last is not None else seq - 1):
            return False
        if self.last is not None and seq != self.last + 1:
            self.gaps += seq - self.last - 1
            self.gap_marks.append((seq, self.gaps))
        self.last = seq
        buf = Gst.Buffer.new_wrapped(au)
        buf.pts = buf.dts = self.n * self.dur
        buf.duration = self.dur
        if not key:
            buf.set_flags(Gst.BufferFlags.DELTA_UNIT)
        self.src.emit('push-buffer', buf)
        self.n += 1
        return True

    def error(self):
        return _bus_errors(self.pipe, self.Gst)

    def close(self):
        return _finish(self.pipe, self.Gst, self.src)


# ---------------------------------------------------------------------- NVENC: the tablet link's encode mode
class GstEncoder:
    """tablet_link.Encoder on NVENC: BGR frames -> I420 (cv2, BT.601 limited: tablet_link.COLOR) -> nvvidconv -> nvv4l2h264enc /
    nvv4l2h265enc (no B-frames, AUD + parameter sets on every IDR, a keyframe a second) -> one Annex-B access unit per frame,
    tagged with the frame's seq / pts. The newest 2 frames wait; older ones are dropped."""

    def __init__(self, w, h, fps, codec, bitrate, on_au, log=print):
        Gst = self.Gst = gst()
        self.w, self.h, self.codec, self.on_au, self.log = w, h, codec, on_au, log
        enc, parse, caps = ('nvv4l2h264enc', 'h264parse', 'video/x-h264') if codec == 'h264' else ('nvv4l2h265enc', 'h265parse', 'video/x-h265')
        self.codec = 'h264' if codec == 'h264' else 'hevc'                       # tablet_link.CODECS keys
        self.encoder = enc
        gop = max(1, int(round(fps)))
        fr = max(1, int(round(fps)))
        desc = (f'appsrc name=src format=time is-live=true block=false max-bytes=0 '
                f'caps=video/x-raw,format=I420,width={w},height={h},framerate={fr}/1 ! nvvidconv ! '
                f'video/x-raw(memory:NVMM),format=NV12 ! {enc} bitrate={_bits(bitrate)} control-rate=1 iframeinterval={gop} '
                f'idrinterval={gop} insert-sps-pps=true insert-aud=true insert-vui=true maxperf-enable=true ! '
                f'{caps},stream-format=byte-stream,alignment=au ! appsink name=sink sync=false max-buffers=60 drop=false')
        # no parser after the encoder: it already sends one access unit per buffer, and h265parse would hold each one back
        # until the next arrives (a frame of latency)
        self.pipe = Gst.parse_launch(desc)
        self.src, self.sink = self.pipe.get_by_name('src'), self.pipe.get_by_name('sink')
        self.q, self.cv, self.stop_ev = collections.deque(maxlen=2), threading.Condition(), threading.Event()
        self.pending = {}                                    # input pts (ns) -> (seq, pts_us)
        self.err = collections.deque(maxlen=8)
        self.frames_in = self.frames_dropped = self.aus_out = 0
        self._t0 = None
        self.pipe.set_state(Gst.State.PLAYING)
        self._threads = [threading.Thread(target=fn, daemon=True) for fn in (self._feed, self._read)]
        for th in self._threads:
            th.start()

    def push(self, bgr, seq, pts_us):
        with self.cv:
            if len(self.q) == self.q.maxlen:
                self.frames_dropped += 1
            self.q.append((bgr, seq, pts_us))
            self.cv.notify()

    def _feed(self):
        Gst = self.Gst
        try:
            while not self.stop_ev.is_set():
                with self.cv:
                    while not self.q and not self.stop_ev.is_set():
                        self.cv.wait(0.5)
                    if self.stop_ev.is_set():
                        break
                    bgr, seq, pts_us = self.q.popleft()
                if bgr.shape[1] != self.w or bgr.shape[0] != self.h:
                    bgr = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
                yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
                if self._t0 is None:
                    self._t0 = pts_us
                pts = max(0, pts_us - self._t0) * 1000
                while pts in self.pending:
                    pts += 1
                self.pending[pts] = (seq, pts_us)
                if len(self.pending) > 120:
                    self.pending.pop(next(iter(self.pending)))
                buf = Gst.Buffer.new_wrapped(yuv.tobytes())
                buf.pts = buf.dts = pts
                if self.src.emit('push-buffer', buf) != Gst.FlowReturn.OK:
                    raise RuntimeError('encoder input refused')
                self.frames_in += 1
        except Exception as e:
            if not self.stop_ev.is_set():
                self.err.append(repr(e))
                self.log(f'tablet link: NVENC input ended: {e!r}')

    def _read(self):
        Gst = self.Gst
        while not self.stop_ev.is_set():
            s = self.sink.emit('try-pull-sample', 500 * Gst.MSECOND)
            if s is None:
                e = _bus_errors(self.pipe, Gst)
                if e:
                    self.err.append(e)
                    break
                continue
            buf = s.get_buffer()
            ok, mi = buf.map(Gst.MapFlags.READ)
            if not ok:
                continue
            try:
                au = bytes(mi.data)
            finally:
                buf.unmap(mi)
            seq, pts_us = self.pending.pop(buf.pts, (-1, 0))
            self.aus_out += 1
            self.on_au(seq, pts_us, _has_key(self.codec, au), au)

    def alive(self):
        return not self.stop_ev.is_set() and all(th.is_alive() for th in self._threads) and not self.err

    def close(self):
        self.stop_ev.set()
        with self.cv:
            self.cv.notify_all()
        for th in self._threads:
            th.join(timeout=3)
        self.pipe.set_state(self.Gst.State.NULL)


# ---------------------------------------------------------------------- NVENC: the recorder's labelled video
class GstWriter:
    """recorder.open_writer's 'gst' backend: BGR frames -> I420 -> nvvidconv -> nvv4l2h264enc -> fragmented MP4 (1 s fragments, so
    a kill keeps everything up to the last one; a clean close writes the index). Frame k at k / fps."""
    name = 'gstreamer nvv4l2h264enc'

    def __init__(self, path, w, h, fps, bitrate):
        Gst = self.Gst = gst()
        self.path, self.w, self.h = path, w, h
        fps = max(1, int(round(fps)))
        desc = (f'appsrc name=src format=time is-live=false block=true max-bytes={3 * w * h * 2} '
                f'caps=video/x-raw,format=I420,width={w},height={h},framerate={fps}/1 ! nvvidconv ! '
                f'video/x-raw(memory:NVMM),format=NV12 ! nvv4l2h264enc bitrate={_bits(bitrate)} control-rate=1 '
                f'iframeinterval={2 * fps} insert-sps-pps=true maxperf-enable=true ! h264parse ! '
                f'mp4mux fragment-duration=1000 ! filesink name=fs')
        self.pipe = Gst.parse_launch(desc)
        self.pipe.get_by_name('fs').set_property('location', path)
        self.src = self.pipe.get_by_name('src')
        self.dur, self.n, self._err = int(round(1e9 / fps)), 0, ''
        self.pipe.set_state(Gst.State.PLAYING)
        time.sleep(0.15)                                     # a bad element or path fails at once: report it from start()
        e = _bus_errors(self.pipe, Gst)
        if e:
            self.pipe.set_state(Gst.State.NULL)
            raise RuntimeError(e)

    def write(self, bgr):
        Gst = self.Gst
        yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        buf = Gst.Buffer.new_wrapped(yuv.tobytes())
        buf.pts = buf.dts = self.n * self.dur
        buf.duration = self.dur
        r = self.src.emit('push-buffer', buf)
        if r != Gst.FlowReturn.OK:
            raise OSError(f'encoder refused a frame ({r.value_nick}): {self.error()}')
        self.n += 1

    def alive(self):
        e = _bus_errors(self.pipe, self.Gst)
        if e:
            self._err = e
        return not self._err

    def error(self):
        return self._err or _bus_errors(self.pipe, self.Gst)

    def close(self):
        err = _finish(self.pipe, self.Gst, self.src, timeout=20)
        return err or (self._err or None)


# ---------------------------------------------------------------------- test helpers (tablet_link selftests, selftest_linux.py)
def decode_check(codec, path):
    """tablet_link._decode_check without ffmpeg: decode a saved Annex-B stream on NVDEC -> (dict(nb_read_frames, width, height),
    errors text)."""
    Gst = gst()
    parse = 'h264parse' if codec == 'h264' else 'h265parse'
    pipe = Gst.parse_launch(f'filesrc name=src ! {parse} ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! '
                            'appsink name=sink sync=false max-buffers=4')
    pipe.get_by_name('src').set_property('location', path)
    sink = pipe.get_by_name('sink')
    pipe.set_state(Gst.State.PLAYING)
    n, w, h = 0, None, None
    while True:
        s = sink.emit('try-pull-sample', 3 * Gst.SECOND)
        if s is None:
            break
        st = s.get_caps().get_structure(0)
        w, h = st.get_value('width'), st.get_value('height')
        n += 1
    err = _bus_errors(pipe, Gst)
    pipe.set_state(Gst.State.NULL)
    return dict(nb_read_frames=str(n), width=w, height=h), err


def decode_file(path, codec='hevc', every=1):
    """All frames of an MP4 (raw.mp4) through the live decode path (NVDEC -> BGRx -> INTER_AREA 1080p -> BGR), as a list."""
    Gst = gst()
    parse = 'h265parse' if codec == 'hevc' else 'h264parse'
    pipe = Gst.parse_launch(f'filesrc name=src ! qtdemux ! {parse} ! nvv4l2decoder ! nvvidconv ! video/x-raw,format=BGRx ! '
                            'appsink name=sink sync=false max-buffers=4')
    pipe.get_by_name('src').set_property('location', path)
    sink = pipe.get_by_name('sink')
    pipe.set_state(Gst.State.PLAYING)
    out = []
    while True:
        s = sink.emit('try-pull-sample', 3 * Gst.SECOND)
        if s is None:
            break
        buf, st = s.get_buffer(), s.get_caps().get_structure(0)
        w, h = st.get_value('width'), st.get_value('height')
        ok, mi = buf.map(Gst.MapFlags.READ)
        try:
            a = np.frombuffer(mi.data, np.uint8)
            stride = a.size // h
            v = a[:h * stride].reshape(h, stride)[:, :w * 4].reshape(h, w, 4)
            f4 = v if (w, h) == (1920, 1080) else cv2.resize(v, (1920, 1080), interpolation=cv2.INTER_AREA)
            out.append(cv2.cvtColor(f4, cv2.COLOR_BGRA2BGR) if len(out) % every == 0 else None)
        finally:
            buf.unmap(mi)
    pipe.set_state(Gst.State.NULL)
    return out


class ClipAUs:
    """A clip's access units at its own rate, as GstCamSource's raw branch gets them (tablet_link's passthrough selftest)."""

    def __init__(self, path, codec='hevc'):
        Gst = self.Gst = gst()
        parse, caps = ('h265parse', 'video/x-h265') if codec == 'hevc' else ('h264parse', 'video/x-h264')
        self.pipe = Gst.parse_launch(f'filesrc name=src ! qtdemux ! {parse} config-interval=-1 ! '
                                     f'{caps},stream-format=byte-stream,alignment=au ! appsink name=sink sync=true max-buffers=60')
        self.pipe.get_by_name('src').set_property('location', path)
        self.sink, self.dead = self.pipe.get_by_name('sink'), False
        self.pipe.set_state(Gst.State.PLAYING)

    def __iter__(self):
        Gst = self.Gst
        while not self.dead:
            s = self.sink.emit('try-pull-sample', 2 * Gst.SECOND)
            if s is None:
                break
            buf = s.get_buffer()
            ok, mi = buf.map(Gst.MapFlags.READ)
            try:
                au = bytes(mi.data)
            finally:
                buf.unmap(mi)
            yield au

    def kill(self):
        self.dead = True
        self.pipe.set_state(self.Gst.State.NULL)
