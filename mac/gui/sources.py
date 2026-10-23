"""sources.py - SSH-tunnel helper and newest-frame sources (RTSP via ffmpeg, local video file, frames folder).

Every source exposes: latest() -> (bgr 1080p | None, seq, t_monotonic), close(), .status, .fps, .epoch (bumps when a file
loops, so the counter's tracks can reset), .error. Frames are always 1920x1080 BGR (the counter's input size).

View only: nothing here sends PTZ / zoom / focus / settings commands; RTSP is DESCRIBE/SETUP/PLAY of the existing stream.
"""
import atexit
import collections
import glob
import os
import socket
import subprocess
import threading
import shutil
import time

import cv2
import numpy as np

W, H = 1920, 1080
FFMPEG = os.environ.get('GUI_FFMPEG') or shutil.which('ffmpeg') or os.path.expanduser('~/anaconda3/bin/ffmpeg')
SOCK = os.path.expanduser(os.environ.get('AGX_SOCK', '~/.ssh/agx-102.sock'))
HOST = 'user@agx'
# name -> (camera ip, local forward port, description). The GUI's own forwards, independent of 8554/8555.
CAMS = {
    'cam102': ('192.168.1.102', int(os.environ.get('GUI_PORT_102', 18554)), 'N803-HS5X wide tray view'),
    'cam129': ('192.168.1.129', int(os.environ.get('GUI_PORT_129', 18555)), 'N803-YDUPTZ-L-GW 25x zoom'),
}


def _cam_auth():
    """'user:password@' for the PTZ cams' RTSP, never in the repo: $HOLOMED_CAM_AUTH, else ~/.config/holomed/cam_auth
    (one line user:password, chmod 600), else no credentials."""
    a = os.environ.get('HOLOMED_CAM_AUTH', '').strip()
    f = os.path.expanduser('~/.config/holomed/cam_auth')
    if not a and os.path.exists(f):
        a = open(f).read().strip()
    return (a + '@') if a else ''


RTSP_PATH = _cam_auth() + '127.0.0.1:{port}/media/live/1/1'
_ADDED = []      # (ip, port) forwards this process added -> cancelled at exit
_TUN_LOCK = threading.Lock()


def log(*a):
    print('[gui]', *a, flush=True)


# ---------------------------------------------------------------------- tunnel
def _ssh(*args, timeout=20):
    return subprocess.run(['ssh', '-S', SOCK, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', *args],
                          capture_output=True, text=True, timeout=timeout)


def _listening(port):
    s = socket.socket()
    s.settimeout(1.0)
    try:
        s.connect(('127.0.0.1', port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def master_ok():
    try:
        return _ssh('-O', 'check', HOST, timeout=10).returncode == 0
    except Exception:
        return False


def ensure_tunnel(cam):
    """Make sure the ssh control master is up and the GUI's forward to this camera's RTSP port exists. Raises on failure."""
    ip, port, _ = CAMS[cam]
    with _TUN_LOCK:
        if not master_ok():
            log(f'ssh master {SOCK} is gone; restarting it')
            cmd = ['ssh', '-fN', '-M', '-S', SOCK, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                   '-o', 'ServerAliveInterval=30']
            for lp, tip in ((8443, '192.168.1.102'), (8444, '192.168.1.129')):  # the web-UI forwards, only if the port is free
                if not _listening(lp):
                    cmd += ['-L', f'127.0.0.1:{lp}:{tip}:443']
            r = subprocess.run(cmd + [HOST], capture_output=True, text=True, timeout=40)
            if r.returncode != 0 or not master_ok():
                raise RuntimeError(f'cannot start ssh master: {r.stderr.strip()[:200]}')
        if not _listening(port):
            r = _ssh('-O', 'forward', '-L', f'127.0.0.1:{port}:{ip}:554', HOST)
            if r.returncode != 0:
                raise RuntimeError(f'ssh forward {port}->{ip}:554 failed: {r.stderr.strip()[:200]}')
            _ADDED.append((ip, port))
            log(f'added forward 127.0.0.1:{port} -> {ip}:554')


def cancel_forwards():
    """Cancel only the forwards this process added. The shared master is never closed."""
    while _ADDED:
        ip, port = _ADDED.pop()
        try:
            r = _ssh('-O', 'cancel', '-L', f'127.0.0.1:{port}:{ip}:554', HOST, timeout=10)
            log(f'cancelled forward {port}->{ip}:554 rc={r.returncode}')
        except Exception as e:
            log(f'cancel forward {port} failed: {e!r}')


# ---------------------------------------------------------------------- base
class _Base:
    def __init__(self, label):
        self.label, self.status, self.error = label, 'starting', None
        self.fps, self.epoch = 0.0, 0
        self.seq, self.frame, self.t = 0, None, 0.0
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self._ts = collections.deque(maxlen=40)
        self.th = threading.Thread(target=self._guard, daemon=True)

    def start(self):
        self.th.start()
        return self

    def _guard(self):
        try:
            self._run()
        except Exception as e:  # keep the GUI alive, surface the reason
            self.status, self.error = 'error', repr(e)
            log(f'{self.label}: source thread died: {e!r}')

    def _push(self, frame):
        now = time.monotonic()
        with self.lock:
            self.frame, self.seq, self.t = frame, self.seq + 1, now
        self._ts.append(now)
        if len(self._ts) > 5:
            span = self._ts[-1] - self._ts[0]
            self.fps = (len(self._ts) - 1) / span if span > 0 else 0.0

    def latest(self):
        with self.lock:
            return self.frame, self.seq, self.t

    def age(self):
        return time.monotonic() - self.t if self.t else float('inf')

    def close(self):
        self.stop.set()


# ---------------------------------------------------------------------- RTSP via ffmpeg
class FfmpegSource(_Base):
    """4K HEVC RTSP (TCP) -> ffmpeg (VideoToolbox decode, area downscale to 1080p) -> raw bgr24 pipe -> newest frame."""
    STALL_S = 10.0

    def __init__(self, cam):
        ip, port, desc = CAMS[cam]
        super().__init__(f'{cam} ({ip})')
        self.cam, self.port, self.proc, self.stderr_tail = cam, port, None, collections.deque(maxlen=6)

    def _cmd(self):
        return [FFMPEG, '-hide_banner', '-loglevel', 'warning', '-nostdin', '-rtsp_transport', 'tcp',
                '-hwaccel', 'videotoolbox', '-fflags', 'nobuffer', '-flags', 'low_delay',
                '-i', 'rtsp://' + RTSP_PATH.format(port=self.port), '-an', '-sn',
                '-vf', f'scale={W}:{H}:flags=area', '-pix_fmt', 'bgr24', '-fps_mode', 'passthrough',
                '-filter_threads', '2', '-f', 'rawvideo', '-']

    def _drain_err(self, proc):
        for line in iter(proc.stderr.readline, b''):
            self.stderr_tail.append(line.decode(errors='replace').strip())

    def _kill(self):
        p = self.proc
        if p and p.poll() is None:
            p.kill()
            try:
                p.wait(timeout=3)
            except Exception:
                pass

    def _run(self):
        nbytes, backoff = W * H * 3, 1.0
        while not self.stop.is_set():
            self.status, self.error = 'connecting', None
            try:
                ensure_tunnel(self.cam)
            except Exception as e:
                self.status, self.error = 'tunnel down', str(e)
                log(f'{self.label}: {e}')
                self.stop.wait(min(backoff, 10)); backoff *= 2
                continue
            self.proc = proc = subprocess.Popen(self._cmd(), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
            threading.Thread(target=self._drain_err, args=(proc,), daemon=True).start()
            t_start, got = time.monotonic(), 0
            # watchdog: a stalled RTSP read blocks readinto forever, so kill ffmpeg from the side
            def watch(proc=proc, t_start=t_start):
                while proc.poll() is None and not self.stop.is_set():
                    last = self.t if self.t > t_start else t_start
                    if time.monotonic() - last > self.STALL_S:
                        log(f'{self.label}: no frame for {self.STALL_S:.0f} s, restarting ffmpeg')
                        proc.kill(); return
                    time.sleep(0.5)
            threading.Thread(target=watch, daemon=True).start()
            while not self.stop.is_set():
                buf = bytearray(nbytes)
                mv, pos = memoryview(buf), 0
                while pos < nbytes:
                    n = proc.stdout.readinto(mv[pos:])
                    if not n:
                        break
                    pos += n
                if pos < nbytes:
                    break
                got += 1
                if got == 1:
                    self.status, backoff = 'live', 1.0
                self.status = 'live'
                self._push(np.frombuffer(buf, np.uint8).reshape(H, W, 3))
            self._kill()
            if self.stop.is_set():
                break
            tail = ' | '.join(self.stderr_tail)
            self.status, self.error = 'reconnecting', tail[-300:] or 'ffmpeg exited'
            self.fps = 0.0
            log(f'{self.label}: ffmpeg ended after {got} frames: {tail[-200:]}')
            self.stop.wait(min(backoff, 10)); backoff *= 2

    def close(self):
        super().close()
        self._kill()


# ---------------------------------------------------------------------- local video file / frames folder
class FileSource(_Base):
    """A video file (paced at its native fps) or a folder of png/jpg (paced at `fps`, default 2), looping."""

    def __init__(self, path, fps=0.0):
        path = os.path.abspath(os.path.expanduser(path))
        super().__init__(('dir:' if os.path.isdir(path) else 'file:') + os.path.basename(path.rstrip('/')))
        self.path, self.pace = path, fps
        if not os.path.exists(path):
            raise FileNotFoundError(path)

    def _fit(self, f):
        return f if f.shape[:2] == (H, W) else cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)

    def _run(self):
        self.status = 'live'
        if os.path.isdir(self.path):
            files = sorted(glob.glob(self.path + '/*.png') + glob.glob(self.path + '/*.jpg'))
            if not files:
                raise RuntimeError(f'no png/jpg in {self.path}')
            dt, i = 1.0 / (self.pace or 2.0), 0
            while not self.stop.is_set():
                t0 = time.monotonic()
                f = cv2.imread(files[i % len(files)], cv2.IMREAD_COLOR)
                i += 1
                if i % len(files) == 0:
                    self.epoch += 1
                if f is not None:
                    self._push(self._fit(f))
                self.stop.wait(max(0.0, dt - (time.monotonic() - t0)))
        else:
            cap = cv2.VideoCapture(self.path)
            if not cap.isOpened():
                raise RuntimeError(f'cannot open {self.path}')
            fps = self.pace or cap.get(cv2.CAP_PROP_FPS) or 25.0
            dt = 1.0 / fps
            while not self.stop.is_set():
                t0 = time.monotonic()
                ok, f = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.epoch += 1
                    continue
                self._push(self._fit(f))
                self.stop.wait(max(0.0, dt - (time.monotonic() - t0)))
            cap.release()


atexit.register(cancel_forwards)
