"""rtsp_cam.py - site PTZ camera (RTSP) -> BGR numpy frames, NVDEC hardware decode. Copy of the ~/holomed_app/rtsp_source.py
RtspCapture pattern (rtspsrc ! depay ! parse ! nvv4l2decoder ! nvvidconv ! appsink), adapted:
  - GStreamer through PyGObject (system `gi`, appended to sys.path) because ~/colsr/venv's pip cv2 4.9 is built without
    GStreamer and swapping cv2 would change the counter's validated numerics;
  - codec from the camera's SDP (the .102 N803-HS5X sends H.265 although ONVIF GetProfiles says H264);
  - full-resolution BGRx out of nvvidconv (VIC does NV12 -> BGRx; no VIC scaling, its 4K -> 1080p filters are not
    INTER_AREA); read() returns the newest frame as BGR at source size, and the counter then does the validated
    cv2 INTER_AREA 4K -> 1080p (bit-exact vs the Mayo eval frames, measured on the Orin);
  - appsink drop=true max-buffers=1: one newest frame, nothing queues; rtspsrc over TCP (WiFi), latency 200 ms;
  - optional credentials from a 0600 file (`user:password` on one line), injected into the URL in memory only and never
    printed (the URL in logs / name is always the credential-free one). .102 needs none (DESCRIBE answers 200).
READ-ONLY: one RTSP session, no ONVIF / CGI / PTZ writes.
"""
import os, stat, sys, time, urllib.parse

if '/usr/lib/python3/dist-packages' not in sys.path:
    sys.path.append('/usr/lib/python3/dist-packages')  # appended: the venv's numpy / cv2 keep precedence


def _with_auth(url, auth_file):
    if not auth_file or not os.path.exists(auth_file):
        return url
    st = os.stat(auth_file)
    if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO):
        raise RuntimeError(f'{auth_file} must be mode 0600')
    user, pw = open(auth_file).read().strip().split(':', 1)
    u = urllib.parse.urlsplit(url)
    return u._replace(netloc=f'{urllib.parse.quote(user, safe="")}:{urllib.parse.quote(pw, safe="")}@{u.netloc}').geturl()


class RtspCam:
    def __init__(self, url, codec='h265', latency=200, auth_file=None, open_timeout=15.0):
        import gi
        gi.require_version('Gst', '1.0')
        from gi.repository import Gst
        Gst.init(None)
        self.Gst, self.name, self.codec = Gst, url, codec
        loc = _with_auth(url, auth_file)
        dep = {'h264': 'rtph264depay ! h264parse', 'h265': 'rtph265depay ! h265parse'}[codec]
        self.pipe = Gst.parse_launch(
            f'rtspsrc name=src latency={latency} protocols=tcp ! {dep} ! nvv4l2decoder ! nvvidconv ! '
            'video/x-raw,format=BGRx ! appsink name=sink drop=true max-buffers=1 sync=false')
        self.pipe.get_by_name('src').set_property('location', loc)  # property, not a launch string: never logged
        del loc
        self.sink = self.pipe.get_by_name('sink')
        self.pipe.set_state(Gst.State.PLAYING)
        self.n, self.wh = 0, None
        deadline = time.time() + open_timeout
        while time.time() < deadline:
            f = self._pull(0.5)
            if f is not None:
                self._first = f
                print(f'[rtsp] {url} ({codec}, NVDEC) -> {f.shape[1]}x{f.shape[0]}', flush=True)
                return
            self._check_bus()
        self.release()
        raise RuntimeError(f'RTSP produced no frame in {open_timeout:.0f} s: {url}')

    def _check_bus(self):
        msg = self.pipe.get_bus().pop_filtered(self.Gst.MessageType.ERROR)
        if msg is not None:
            err, _ = msg.parse_error()
            raise RuntimeError(f'GStreamer error: {err.message}')

    def _pull(self, timeout_s):
        import numpy as np
        s = self.sink.emit('try-pull-sample', int(timeout_s * 1e9))
        if s is None:
            return None
        caps = s.get_caps().get_structure(0)
        w, h = caps.get_value('width'), caps.get_value('height')
        buf = s.get_buffer()
        ok, mi = buf.map(self.Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            a = np.frombuffer(mi.data, np.uint8)
            stride = a.size // h
            f = a.reshape(h, stride)[:, :w * 4].reshape(h, w, 4)[..., :3].copy()  # BGRx -> BGR (copy before unmap)
        finally:
            buf.unmap(mi)
        self.n += 1; self.wh = (w, h)
        return f

    def read(self, timeout_s=3.0):
        """(ok, newest BGR frame at source resolution)."""
        if getattr(self, '_first', None) is not None:
            f, self._first = self._first, None
            return True, f
        f = self._pull(timeout_s)
        if f is None:
            self._check_bus()
            return False, None
        return True, f

    def release(self):
        try:
            self.pipe.set_state(self.Gst.State.NULL)
        except Exception:
            pass
