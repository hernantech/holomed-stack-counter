"""Bounded edge-only uplink encoding; source frame identity survives sampling."""
import collections
import threading
import time

from .policy import profile_settings


class BoundedGstEncoder:
    """Jetson NVENC: finite appsrc, one blocked feeder, latest-two capture queue.

    Teardown sets the pipeline to NULL *before* joining so a stalled native
    push-buffer is released. No source/camera thread writes to appsrc.
    """
    encoder = 'nvv4l2h264enc (bounded GStreamer NVENC)'

    def __init__(self, width, height, fps, on_au, bitrate=3000000, gst_module=None):
        if gst_module is None:
            from .edge import tablet_module
            tablet_module()
            import sources_linux
            gst_module = sources_linux.gst()
        self.Gst, self.width, self.height, self.fps = gst_module, width, height, fps
        self.on_au, self.error = on_au, None
        self.cv, self.map_lock = threading.Condition(), threading.Lock()
        self.q, self.pending = collections.deque(maxlen=2), {}
        self.stop_ev = threading.Event()
        # appsrc queues at most two I420 frames (+ its single in-flight push).
        native_bytes = width * height * 3
        desc = (f'appsrc name=src format=time is-live=true block=true max-bytes={native_bytes} '
                f'caps=video/x-raw,format=I420,width={width},height={height},framerate={fps}/1 ! '
                f'nvvidconv ! video/x-raw(memory:NVMM),format=NV12 ! '
                f'nvv4l2h264enc bitrate={bitrate} control-rate=1 iframeinterval={fps} idrinterval={fps} '
                f'insert-sps-pps=true insert-aud=true insert-vui=true maxperf-enable=true ! '
                f'video/x-h264,stream-format=byte-stream,alignment=au ! '
                f'appsink name=sink sync=false max-buffers=2 drop=false')
        self.pipe = self.Gst.parse_launch(desc)
        self.src, self.sink = self.pipe.get_by_name('src'), self.pipe.get_by_name('sink')
        state = self.pipe.set_state(self.Gst.State.PLAYING)
        if state == getattr(getattr(self.Gst, 'StateChangeReturn', None), 'FAILURE', object()):
            self.pipe.set_state(self.Gst.State.NULL)
            raise RuntimeError('native NVENC pipeline failed to start')
        self.threads = [threading.Thread(target=fn, daemon=True, name='uplink-nvenc') for fn in (self._feed, self._read)]
        for thread in self.threads: thread.start()

    def push(self, frame, seq, capture):
        with self.cv:
            if not self.stop_ev.is_set():
                self.q.append((frame, seq, capture))
                self.cv.notify()

    def _feed(self):
        import cv2
        try:
            while not self.stop_ev.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.q or self.stop_ev.is_set(), timeout=.2)
                    if self.stop_ev.is_set(): break
                    if not self.q: continue
                    frame, seq, capture = self.q.popleft()
                if frame.shape[:2] != (self.height, self.width):
                    frame = cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)
                yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV_I420)
                pts = seq * 1000000000 // self.fps
                with self.map_lock:
                    if len(self.pending) >= 128:
                        raise RuntimeError('native encoder pending frame bound exceeded')
                    self.pending[pts] = seq, capture
                buffer = self.Gst.Buffer.new_wrapped(yuv.tobytes())
                buffer.pts = buffer.dts = pts
                if self.src.emit('push-buffer', buffer) != self.Gst.FlowReturn.OK:
                    if not self.stop_ev.is_set(): raise RuntimeError('native encoder refused input')
                    break
        except Exception as exc:
            if not self.stop_ev.is_set(): self.error = str(exc)[:300]
            self.stop_ev.set()

    def _read(self):
        try:
            from .edge import tablet_module
            tl = tablet_module()
            while not self.stop_ev.is_set():
                sample = self.sink.emit('try-pull-sample', 100 * self.Gst.MSECOND)
                if sample is None:
                    if hasattr(self.pipe, 'get_bus'):
                        message = self.pipe.get_bus().timed_pop_filtered(0, self.Gst.MessageType.ERROR)
                        if message: raise RuntimeError('native encoder runtime error')
                    continue
                buffer = sample.get_buffer()
                ok, mapped = buffer.map(self.Gst.MapFlags.READ)
                if not ok: raise RuntimeError('cannot map native encoded buffer')
                try: au = bytes(mapped.data)
                finally: buffer.unmap(mapped)
                with self.map_lock:
                    identity = self.pending.pop(buffer.pts, None)
                if identity is None: raise RuntimeError('native encoder returned unmapped PTS')
                if not self.stop_ev.is_set():
                    self.on_au(*identity, tl.has_key('h264', au), au)
        except Exception as exc:
            if not self.stop_ev.is_set(): self.error = str(exc)[:300]
            self.stop_ev.set()

    def alive(self):
        return not self.stop_ev.is_set() and all(t.is_alive() for t in self.threads)

    def close(self):
        self.stop_ev.set()
        with self.cv:
            self.q.clear(); self.cv.notify_all()
        # Releases a feeder blocked inside push-buffer and the appsink pull.
        self.pipe.set_state(self.Gst.State.NULL)
        for thread in self.threads:
            if thread is not threading.current_thread(): thread.join(timeout=2)
        with self.map_lock: self.pending.clear()
        if any(t.is_alive() and t is not threading.current_thread() for t in self.threads):
            raise RuntimeError('native encoder teardown did not unblock feeder')


def make_encoder(width, height, fps, on_au, bitrate, mode='auto'):
    if mode not in ('auto', 'gst', 'software'): raise ValueError('unknown uplink encoder mode')
    fallback = None
    if mode != 'software':
        try:
            from .edge import tablet_module
            tablet_module()
            import sources_linux
            if not sources_linux.available('appsrc', 'nvvidconv', 'nvv4l2h264enc', 'appsink'):
                raise RuntimeError('Jetson NVENC plugins unavailable')
            return BoundedGstEncoder(width, height, fps, on_au, bitrate)
        except Exception as exc:
            if mode == 'gst': raise RuntimeError('bounded Jetson NVENC unavailable') from exc
            fallback = str(exc)[:200]
    from .realsense import SoftwareEncoder
    encoder = SoftwareEncoder(width, height, fps, on_au, bitrate=bitrate, force_on_gap=False)
    encoder.fallback_reason = fallback
    return encoder


class UplinkRendition:
    def __init__(self, profile, width, height, source_fps, on_au, mode='auto', encoder_factory=None):
        if profile == 'native': raise ValueError('native uses compressed passthrough, not an encoder')
        self.profile, self.settings = profile, profile_settings(profile, width, height)
        self.settings['fps'] = min(self.settings['fps'], max(1, int(source_fps)))
        self.on_au, self.decode_seq, self.next_due = on_au, 0, None
        self.ready, self.closed, self.error = False, False, None
        self.lock = threading.RLock()
        factory = encoder_factory or (lambda w, h, fps, cb, bitrate: make_encoder(w, h, fps, cb, bitrate, mode))
        self.encoder = factory(self.settings['width'], self.settings['height'], self.settings['fps'],
                               self._encoded, bitrate=self.settings['bitrate'])
        self.last_output, self.output_times = None, collections.deque(maxlen=40)

    def push(self, frame, seq, capture):
        with self.lock:
            if self.closed: return
            if not self.encoder.alive():
                self.error = str(getattr(self.encoder, 'error', None) or 'uplink encoder stopped')
                return
            if self.next_due is not None and capture < self.next_due: return
            period = 1000000 / self.settings['fps']
            self.next_due = capture + period if self.next_due is None or capture - self.next_due > period else self.next_due + period
            self.encoder.push(frame, seq, capture)

    def _encoded(self, seq, capture, key, au):
        with self.lock:
            if self.closed: return
            ordinal = self.decode_seq
            self.decode_seq += 1
            self.ready = True
            self.output_times.append(time.monotonic())
        self.on_au(seq, capture, key, au, ordinal)

    def status(self):
        with self.lock:
            if not self.closed and not self.encoder.alive():
                self.error = str(getattr(self.encoder, 'error', None) or 'uplink encoder stopped')
            observed = ((len(self.output_times) - 1) / (self.output_times[-1] - self.output_times[0])
                        if len(self.output_times) > 1 and self.output_times[-1] > self.output_times[0] else None)
            return dict(self.settings, profile=self.profile, codec='h264', encoder=self.encoder.encoder,
                        ready=self.ready and not self.closed and not self.error, error=self.error,
                        observed_fps=observed, fallback_reason=getattr(self.encoder, 'fallback_reason', None))

    def close(self):
        with self.lock: self.closed = True
        self.encoder.close()
