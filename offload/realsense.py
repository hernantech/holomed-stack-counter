"""Optional USB RealSense color capture. SDK, OpenCV and codecs are loaded on use.

realsense://SERIAL selects a device; realsense:// uses the SDK's default device.
Only BGR8 color is captured. Depth, alignment, IR and camera controls are unused.
"""
import collections
from fractions import Fraction
import re
import threading
import time
from urllib.parse import urlsplit


class SoftwareEncoder:
    """One explicit libx264 encoder, latest two native BGR frames, exact packet PTS."""
    encoder = 'libx264 (software/PyAV)'

    def __init__(self, width, height, fps, on_au):
        try:
            import av
            context = av.CodecContext.create('libx264', 'w')
            context.width, context.height, context.pix_fmt = width, height, 'yuv420p'
            context.time_base, context.framerate = Fraction(1, fps), Fraction(fps, 1)
            context.thread_count = 1
            context.options = {'preset': 'ultrafast', 'tune': 'zerolatency',
                               'x264-params': f'keyint={fps}:min-keyint={fps}:scenecut=0:bframes=0:repeat-headers=1:annexb=1:aud=1'}
            context.open()
        except Exception as exc:
            raise RuntimeError('RealSense software encoding requires PyAV with a working libx264 encoder') from exc
        self.av, self.context, self.on_au = av, context, on_au
        self.cv, self.q = threading.Condition(), collections.deque(maxlen=2)
        self.stop_ev, self.error = threading.Event(), None
        self.pending, self.last_seq = {}, None
        self.thread = threading.Thread(target=self._run, daemon=True, name='realsense-libx264')
        self.thread.start()

    def push(self, bgr, seq, pts):
        with self.cv:
            if self.stop_ev.is_set():
                return
            self.q.append((bgr, seq, pts))
            self.cv.notify()

    def _run(self):
        try:
            while not self.stop_ev.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.q or self.stop_ev.is_set(), timeout=.2)
                    if self.stop_ev.is_set():
                        break
                    if not self.q:
                        continue
                    bgr, seq, pts = self.q.popleft()
                frame = self.av.VideoFrame.from_ndarray(bgr, format='bgr24')
                frame.pts, frame.time_base = seq, self.context.time_base
                if self.last_seq is None or seq != self.last_seq + 1:
                    frame.pict_type = self.av.video.frame.PictureType.I
                self.last_seq = seq
                self.pending[seq] = pts
                if len(self.pending) > 128:
                    raise RuntimeError('encoder pending-frame bound exceeded')
                for packet in self.context.encode(frame):
                    identity = packet.pts
                    if identity not in self.pending:
                        raise RuntimeError('encoder returned an unmapped frame')
                    capture = self.pending.pop(identity)
                    if not self.stop_ev.is_set():
                        self.on_au(identity, capture, bool(packet.is_keyframe), bytes(packet))
        except Exception as exc:
            self.error = str(exc)[:300]
            self.stop_ev.set()
        finally:
            self.pending.clear()
            with self.cv:
                self.q.clear()
            self.context = None

    def alive(self):
        return self.thread.is_alive() and not self.stop_ev.is_set()

    def close(self):
        self.stop_ev.set()
        with self.cv:
            self.q.clear()
            self.cv.notify_all()
        if self.thread is not threading.current_thread():
            self.thread.join(timeout=3)
        if self.thread.is_alive():
            raise RuntimeError('RealSense software encoder did not stop')


def make_encoder(width, height, fps, on_au, mode='auto'):
    if mode not in ('auto', 'gst', 'software'):
        raise ValueError('RealSense encoder must be auto, gst or software')
    if mode in ('auto', 'gst'):
        from .edge import tablet_module
        tablet_module()
        try:
            import sources_linux
            if sources_linux.available('appsrc', 'nvvidconv', 'nvv4l2h264enc', 'appsink'):
                encoder = sources_linux.GstEncoder(width, height, fps, 'h264', '4M', on_au)
                if not encoder.alive():
                    encoder.close()
                    raise RuntimeError('GStreamer NVENC failed to start')
                return encoder
            if mode == 'gst':
                raise RuntimeError('RealSense gst encoder requires Jetson nvvidconv/nvv4l2h264enc plugins')
        except Exception:
            if mode == 'gst':
                raise
    return SoftwareEncoder(width, height, fps, on_au)


class RealSenseSource:
    passthrough_codec = 'h264'
    passthrough = None

    def __init__(self, uri='realsense://', width=1280, height=720, fps=30, encoder='auto',
                 sdk=None, encoder_factory=None):
        parsed = urlsplit(uri)
        if (parsed.scheme != 'realsense' or parsed.path not in ('', '/') or parsed.query or parsed.fragment
                or not re.fullmatch(r'[A-Za-z0-9_-]*', parsed.netloc)):
            raise ValueError('use realsense:// or realsense://SERIAL')
        if (type(width) is not int or type(height) is not int or width < 16 or height < 16
                or width > 4096 or height > 2160 or width % 2 or height % 2
                or type(fps) is not int or not 1 <= fps <= 120):
            raise ValueError('RealSense requires even width/height (16..4096 x 16..2160) and fps 1..120')
        self.serial, self.width, self.height, self.nominal_fps = parsed.netloc, width, height, fps
        self.sdk, self.encoder_factory, self.encoder_mode = sdk, encoder_factory, encoder
        self.stream = dict(width=width, height=height, fps=fps, codec_name='h264')
        self.label = 'RealSense color' + (' ' + self.serial if self.serial else '')
        self.status, self.error, self.fps = 'starting', None, 0
        self.seq, self.frame, self.t = 0, None, 0
        self.epoch, self.pipeline, self.encoder, self.thread = 0, None, None, None
        self.lock, self.stop_ev = threading.RLock(), threading.Event()
        self.refs, self.times = collections.OrderedDict(), collections.deque(maxlen=40)
        self.on_frame, self._last_encoded = None, -1

    def start(self):
        try:
            if self.sdk is None:
                try:
                    import pyrealsense2 as rs
                    self.sdk = rs
                except ImportError as exc:
                    raise RuntimeError('pyrealsense2 SDK unavailable; use an RTSP URL or provide the SDK for USB capture') from exc
            rs = self.sdk
            config = rs.config()
            if self.serial:
                config.enable_device(self.serial)
            config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.nominal_fps)
            self.pipeline = rs.pipeline()
            profile = self.pipeline.start(config).get_stream(rs.stream.color).as_video_stream_profile()
            if (profile.width(), profile.height(), profile.fps()) != (self.width, self.height, self.nominal_fps):
                raise RuntimeError('device selected a different color profile')
            factory = self.encoder_factory or (lambda w, h, fps, cb: make_encoder(w, h, fps, cb, self.encoder_mode))
            self.encoder = factory(self.width, self.height, self.nominal_fps, self._encoded)
            self.stream['encoder'] = self.encoder.encoder
            if self.passthrough is None:
                raise RuntimeError('source requires an AU fanout before start')
            self.passthrough.restart(1)
            self.status = 'running'
            self.thread = threading.Thread(target=self._run, daemon=True, name='realsense-color')
            self.thread.start()
            return self
        except Exception as exc:
            self.status = 'error'
            self.error = (f'RealSense {self.width}x{self.height}@{self.nominal_fps} color device unavailable: '
                          f'{exc}. Check device connection, USB permissions, serial and supported color profiles.')[:600]
            self.close()
            raise RuntimeError(self.error) from exc

    def _run(self):
        import cv2
        import numpy as np
        last_frame = time.monotonic()
        try:
            while not self.stop_ev.is_set():
                if not self.encoder.alive():
                    raise RuntimeError('color encoder stopped: ' + str(getattr(self.encoder, 'error', '') or 'check encoder runtime'))
                try:
                    frames = self.pipeline.wait_for_frames(timeout_ms=200)
                except RuntimeError:
                    if self.stop_ev.is_set():
                        break
                    if time.monotonic() - last_frame > 5:
                        raise RuntimeError('no RealSense color frame for 5 seconds; check USB connection/profile')
                    continue
                color = frames.get_color_frame()
                if not color:
                    continue
                native = np.asanyarray(color.get_data()).copy()
                if native.shape != (self.height, self.width, 3):
                    raise RuntimeError('RealSense returned unexpected color frame dimensions')
                normalized = cv2.resize(native, (1920, 1080), interpolation=cv2.INTER_AREA)
                now = last_frame = time.monotonic()
                with self.lock:
                    self.seq += 1
                    seq = self.seq
                    self.frame, self.t = normalized, now
                    self.refs[seq] = dict(seq=seq, sensor_frame=int(color.get_frame_number()),
                                          sensor_timestamp_ms=float(color.get_timestamp()), adapter='realsense-usb')
                    while len(self.refs) > 512:
                        self.refs.popitem(last=False)
                    self.times.append(now)
                    if len(self.times) > 1 and self.times[-1] > self.times[0]:
                        self.fps = (len(self.times) - 1) / (self.times[-1] - self.times[0])
                if self.on_frame:
                    self.on_frame(normalized, now, self)
                self.encoder.push(native, seq, int(now * 1e6))
        except Exception as exc:
            if not self.stop_ev.is_set():
                self.status, self.error = 'error', 'RealSense color capture: ' + str(exc)[:500]
                self.stop_ev.set()
        finally:
            self._stop_resources()

    def _encoded(self, seq, pts, key, au):
        with self.lock:
            if self.stop_ev.is_set():
                return
            if seq not in self.refs or seq <= self._last_encoded:
                self.status, self.error = 'error', 'RealSense encoder returned an unmapped/out-of-order frame'
                self.stop_ev.set()
                return
            self._last_encoded = seq
        self.passthrough.au(seq, au)

    def latest(self):
        with self.lock:
            return self.frame, self.seq, self.t

    def ref_of(self, seq):
        with self.lock:
            return dict(self.refs[seq]) if seq in self.refs else None

    def age(self):
        return time.monotonic() - self.t if self.t else float('inf')

    def _stop_resources(self):
        # Only the capture thread tears resources down after it has been started.
        encoder, self.encoder = self.encoder, None
        pipeline, self.pipeline = self.pipeline, None
        if pipeline:
            try:
                pipeline.stop()
            except RuntimeError:
                pass
        if encoder:
            encoder.close()

    def close(self):
        self.stop_ev.set()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=3)
            if self.thread.is_alive():
                raise RuntimeError('RealSense capture did not stop within 3 seconds')
        elif self.thread is None:
            self._stop_resources()
