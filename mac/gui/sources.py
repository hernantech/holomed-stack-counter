"""sources.py - SSH-tunnel helper and newest-frame sources (RTSP via ffmpeg, local video file, frames folder).

Every source exposes: latest() -> (bgr 1080p | None, seq, t_monotonic), close(), .status, .fps, .nominal_fps, .epoch (bumps
when a file loops, so the counter's tracks can reset), .error, ref_of(seq) -> where that frame is in the source (a camera:
the frame's index in the raw recording; a file: its frame index), and on_frame, a hook called with every decoded frame
(the recorder). Frames are always 1920x1080 BGR (the counter's input size).

A camera's single ffmpeg can also copy the stream as it comes (`-c copy`, no decode, no encode) to raw*.mp4 while it
decodes for the app (set_raw): one RTSP session, so every decoded frame is a frame of the raw file.

View only: nothing here sends PTZ / zoom / focus / settings commands; RTSP is DESCRIBE/SETUP/PLAY of the existing stream.
"""
import atexit
import collections
import glob
import json
import os
import re
import socket
import subprocess
import sys
import threading
import shutil
import time

import cv2
import numpy as np

W, H = 1920, 1080
CAM_FPS = 20.0   # the PTZ cameras' stream rate (what "source" means for a recording of a camera; ffprobe refines it)
# Linux (the Jetson AGX Orin): GStreamer with NVDEC / NVENC instead of ffmpeg (sources_linux.py), and the cameras are on the
# local LAN, so there is no SSH tunnel. Nothing below changes on a Mac.
LINUX = sys.platform.startswith('linux')
FFMPEG = os.environ.get('GUI_FFMPEG') or shutil.which('ffmpeg') or os.path.expanduser('~/anaconda3/bin/ffmpeg')
if LINUX and not os.path.isfile(FFMPEG):
    FFMPEG = None                                          # the Jetson has none: the recorder and the tablet link use GStreamer
FFPROBE = next((p for p in (os.path.join(os.path.dirname(FFMPEG or '/'), 'ffprobe'), shutil.which('ffprobe') or '') if p and os.path.isfile(p)), None)
FRAG_MP4 = '+frag_keyframe+empty_moov+default_base_moof'   # fragmented MP4: playable up to the last fragment even after kill -9
_HW_SCALE = {}


def hw_scale_available(ffmpeg=None):
    """Can this ffmpeg scale on the GPU (the scale_vt filter: VideoToolbox frames stay on the GPU until 1080p)? Probed once.
    GUI_HW_SCALE=0 forces the CPU path (A/B tests)."""
    ff = ffmpeg or FFMPEG
    if os.environ.get('GUI_HW_SCALE', '1') == '0':
        return False
    if ff not in _HW_SCALE:
        try:
            out = subprocess.run([ff, '-hide_banner', '-filters'], capture_output=True, text=True, timeout=20).stdout
            _HW_SCALE[ff] = ' scale_vt ' in out and ' hwdownload ' in out
        except Exception:
            _HW_SCALE[ff] = False
    return _HW_SCALE[ff]
SOCK = os.path.expanduser(os.environ.get('AGX_SOCK', '~/.ssh/agx-102.sock'))
AGX_KEY = 'HOLOMED_AGX'   # the Orin's ssh target (user@host) in the site config; $AGX overrides it. Read by agx_host().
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
URL_OVERRIDE = {}   # cam -> the url to read instead of the camera: the relay (pipeline.set_relay) or --camera-url


def cam_rtsp_url(cam, stream='/media/live/1/1'):
    """The camera itself through the GUI's forward, login included (never log it): the main stream, or the 704x576
    sub-stream '/media/live/1/2'. What the relay pulls from. On Linux (the Jetson, on the camera LAN) the camera directly."""
    if LINUX:
        return 'rtsp://' + _cam_auth() + f'{CAMS[cam][0]}:554' + stream
    return 'rtsp://' + _cam_auth() + f'127.0.0.1:{CAMS[cam][1]}' + stream


def rtsp_url(cam):
    """What this process reads for `cam`: URL_OVERRIDE[cam] (the relay, or --camera-url cam=rtsp://...), else
    $HOLOMED_CAM_URL_<CAM> (another process reading through this app's relay), else the camera through the forward."""
    url = URL_OVERRIDE.get(cam) or os.environ.get(f'HOLOMED_CAM_URL_{cam.upper()}', '').strip()
    return url or cam_rtsp_url(cam)


def camera_source(cam):
    """The source for a camera: FfmpegSource on a Mac, sources_linux.GstCamSource (GStreamer, NVDEC) on Linux."""
    if LINUX:
        import sources_linux
        return sources_linux.GstCamSource(cam)
    return FfmpegSource(cam)


def reads_camera_directly(cam):
    """False when `cam` is read through a relay or an override (the tunnel forward is then someone else's business)."""
    return not (URL_OVERRIDE.get(cam) or os.environ.get(f'HOLOMED_CAM_URL_{cam.upper()}', '').strip())


def probe_stream(url, timeout=20):
    """Codec, size and rate of a stream or file: dict(codec_name, width, height, avg_frame_rate, fps). {} if ffprobe is
    missing or the probe fails. For RTSP this is one short extra session (DESCRIBE/SETUP/PLAY, view only)."""
    if not FFPROBE:
        return {}
    try:
        cmd = [FFPROBE, '-v', 'error'] + (['-rtsp_transport', 'tcp'] if url.startswith('rtsp:') else []) + \
              ['-select_streams', 'v:0', '-show_entries', 'stream=codec_name,width,height,avg_frame_rate,nb_frames', '-of', 'json', url]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        st = (json.loads(r.stdout or '{}').get('streams') or [{}])[0]
        num, _, den = (st.get('avg_frame_rate') or '0/1').partition('/')
        st['fps'] = round(float(num) / float(den or 1), 3) if float(den or 1) else 0.0
        return st
    except Exception:
        return {}


def log(*a):
    print('[gui]', *a, flush=True)


# ---------------------------------------------------------------------- tunnel
def agx_host():
    """The ssh target of the Jetson AGX Orin the camera tunnels go through: $AGX, else HOLOMED_AGX from the site config
    (tools/site_config.py: the environment, ~/.config/holomed/site.env, the app's site.env), else the environment alone
    when tools/ is not importable. Looked up when a tunnel is needed, never at import. Raises RuntimeError naming the
    key when it is unset (the same path as an unreachable Orin: the source shows 'tunnel down' with the message)."""
    host = os.environ.get('AGX', '').strip()
    if host:
        return host
    try:
        site_config = _site_config()
    except ImportError:
        site_config = None
    if site_config is None:
        host = os.environ.get(AGX_KEY, '').strip()
        if host:
            return host
        raise RuntimeError(f'{AGX_KEY} is not set: export {AGX_KEY}=user@host (or set AGX); it is the ssh target of '
                           'the Jetson AGX Orin that the camera tunnels go through.')
    try:
        return site_config.require(AGX_KEY, 'the ssh target of the Jetson AGX Orin that the camera tunnels go through; '
                                            'or set AGX')
    except SystemExit as e:
        raise RuntimeError(str(e)) from None


def _site_config():
    """tools/site_config.py: from sys.path (the app puts tools/ there), else from the tools/ of this checkout or bundle."""
    try:
        import site_config
    except ImportError:
        tools = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'tools')
        if not os.path.isfile(os.path.join(tools, 'site_config.py')):
            raise
        sys.path.insert(0, tools)
        import site_config
    return site_config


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
        return _ssh('-O', 'check', agx_host(), timeout=10).returncode == 0
    except Exception:
        return False


def ensure_tunnel(cam):
    """Make sure the ssh control master is up and the GUI's forward to this camera's RTSP port exists. Raises on failure.
    Linux (the Jetson): the cameras are on its LAN, nothing to do."""
    if LINUX:
        return
    ip, port, _ = CAMS[cam]
    host = agx_host()      # raises with the site config key when the Orin's ssh target is not configured
    with _TUN_LOCK:
        if not master_ok():
            log(f'ssh master {SOCK} is gone; restarting it')
            cmd = ['ssh', '-fN', '-M', '-S', SOCK, '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
                   '-o', 'ServerAliveInterval=30']
            for lp, tip in ((8443, '192.168.1.102'), (8444, '192.168.1.129')):  # the web-UI forwards, only if the port is free
                if not _listening(lp):
                    cmd += ['-L', f'127.0.0.1:{lp}:{tip}:443']
            r = subprocess.run(cmd + [host], capture_output=True, text=True, timeout=40)
            if r.returncode != 0 or not master_ok():
                raise RuntimeError(f'cannot start ssh master: {r.stderr.strip()[:200]}')
        if not _listening(port):
            r = _ssh('-O', 'forward', '-L', f'127.0.0.1:{port}:{ip}:554', host)
            if r.returncode != 0:
                raise RuntimeError(f'ssh forward {port}->{ip}:554 failed: {r.stderr.strip()[:200]}')
            _ADDED.append((ip, port))
            log(f'added forward 127.0.0.1:{port} -> {ip}:554')


def cancel_forwards():
    """Cancel only the forwards this process added. The shared master is never closed."""
    while _ADDED:
        ip, port = _ADDED.pop()
        try:
            r = _ssh('-O', 'cancel', '-L', f'127.0.0.1:{port}:{ip}:554', agx_host(), timeout=10)
            log(f'cancelled forward {port}->{ip}:554 rc={r.returncode}')
        except Exception as e:
            log(f'cancel forward {port} failed: {e!r}')


# ---------------------------------------------------------------------- base
class _Base:
    def __init__(self, label):
        self.label, self.status, self.error = label, 'starting', None
        self.fps, self.epoch = 0.0, 0                     # fps: measured over the last 40 frames
        self.nominal_fps = 0.0                            # the source's own rate (camera 20, a file's fps, a folder's pace)
        self.seq, self.frame, self.t = 0, None, 0.0
        self.on_frame = None                              # on_frame(frame, t_monotonic, source): every decoded frame (the recorder)
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self._ts = collections.deque(maxlen=40)
        self._refs = collections.OrderedDict()            # seq -> where that frame is in the source (the last 512)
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

    def _push(self, frame, ref=None):
        now = time.monotonic()
        with self.lock:
            self.frame, self.seq, self.t = frame, self.seq + 1, now
            if ref is not None:
                ref['seq'], ref['wall'] = self.seq, round(time.time(), 3)
                self._refs[self.seq] = ref
                while len(self._refs) > 512:
                    self._refs.popitem(last=False)
        self._ts.append(now)
        if len(self._ts) > 5:
            span = self._ts[-1] - self._ts[0]
            self.fps = (len(self._ts) - 1) / span if span > 0 else 0.0
        cb = self.on_frame
        if cb is not None:
            cb(frame, now, self)

    def latest(self):
        with self.lock:
            return self.frame, self.seq, self.t

    def ref_of(self, seq):
        """Where frame `seq` is in the source: a camera -> dict(index in the raw file, part, proc); a file -> dict(index, epoch,
        file); plus seq and wall. None if unknown (too old, or no ref)."""
        with self.lock:
            r = self._refs.get(seq)
            return dict(r) if r else None

    def age(self):
        return time.monotonic() - self.t if self.t else float('inf')

    def close(self):
        self.stop.set()


# ---------------------------------------------------------------------- RTSP via ffmpeg
_DECODE_ERR = ('Could not find ref', 'Error constructing the frame RPS', 'Error submitting packet', 'undecodable NALU', 'Invalid NAL',
               'Error parsing', 'corrupt', 'missing reference', 'PPS id out of range', 'SPS id out of range',
               'No frame decoded', 'Decoding error')               # the last two: VideoToolbox refusing damaged slice data
# the showinfo filter at the end of the chain logs one line per output frame (n = output index, pts_time = its timestamp in the
# input's clock, the same clock raw.mp4 keeps): each frame ref gets pts_time, a cross-reference into the raw file by time
_SHOWINFO = re.compile(r'Parsed_showinfo.*?\bn:\s*(\d+)\s+pts:\s*-?\d+\s+pts_time:\s*(-?[\d.]+)')
_INFO_NOISE = ('Input #', 'Output #', 'Stream mapping', 'Guessed', 'Press [q]', '[out#', '[in#')   # -loglevel info banners, not errors
# an ffmpeg that has scale_vt but cannot run the GPU filter graph on this stream (software decode fallback, a VideoToolbox
# format it cannot download): no frame comes out and one of these is on stderr -> this source falls back to the CPU scaler
_HW_FAIL = ('Impossible to convert', 'scale_vt', 'hwdownload', 'videotoolbox_vld', 'Error reinitializing filters', 'Failed to inject frame',
            'Error while filtering', 'Function not implemented')


class FfmpegSource(_Base):
    """4K HEVC RTSP (TCP) -> ffmpeg (VideoToolbox decode, downscale to 1080p on the GPU with scale_vt when the ffmpeg has it,
    else swscale on the CPU) -> raw bgr24 pipe -> newest frame.
    While recording (set_raw), the same ffmpeg also writes the stream unchanged (-c copy) to <dir>/raw.mp4: one RTSP session,
    two outputs, so decoded frame i of the process is frame i of the raw file. ffmpeg cannot add an output while running,
    so set_raw restarts it (a short hitch, measured in restart_gap_s); an unplanned reconnect while recording starts
    raw_2.mp4 and so on (raw_parts).
    Health: the decoder's fps and its decode errors (broken GOPs: the camera drops data when the receiver falls behind real
    time) are counted from stderr and logged every LOG_S; with errors and no frame for ERR_STALL_S the process is restarted
    (it resyncs at the next keyframe, the cameras send one every 4 s), else after STALL_S. The errors of a join (an RTSP
    session starts mid-GOP: every frame before the first keyframe is undecodable) are not counted and do not shorten the
    stall limit. A frame that fails to decode after that is not output but its packet is in the raw file, so each frame's
    ref carries the error count so far (`errors`) and its `pts_time` (from ffmpeg's showinfo filter, the raw file's clock):
    `index` is the frame's position among the decoded frames, `pts_time` finds it in the raw file by time."""
    STALL_S = 10.0
    ERR_STALL_S = 5.0
    LOG_S = 10.0
    # Input options (before -i). Not `-fflags nobuffer`: it makes ffmpeg discard the packets read during stream analysis, and a
    # keyframe in that window is lost, so the first GOP (up to 4 s) is undecodable; measured 2026-10-23 on a 4K HEVC file
    # loop: first frame after 4.6 s and a 3.6-3.9 s record start/stop hitch with it, 0.7 s and 0.3-0.4 s without. Without it
    # the probe's packets are replayed (a short burst of frames at the start; the reader keeps only the newest anyway).
    INPUT_FLAGS = ('-flags', 'low_delay')

    def __init__(self, cam):
        ip, port, desc = CAMS[cam]
        super().__init__(f'{cam} ({ip})')
        self.cam, self.port, self.proc, self.stderr_tail = cam, port, None, collections.deque(maxlen=6)
        self.nominal_fps, self.stream = CAM_FPS, {}       # stream: ffprobe (codec, size, rate), filled when a recording needs it
        self.raw_dir, self.raw_parts = None, []           # raw_parts: [dict(part, file, wall, seq0, proc)] while / since recording
        self.proc_n, self.proc_seq = 0, 0                 # ffmpeg processes started; frames from the current one
        self._restart_t0, self.restart_gap_s, self.raw_error = None, None, None
        self.hw_scale = hw_scale_available()
        self.decode_fps, self.decode_errors, self.decode_errors_total, self._err_t = None, 0, 0, 0.0  # health (see _run / _drain_err)
        self.restarts = 0                                 # ffmpeg restarts that were not asked for (stall, exit)
        self._pts = {}                                    # proc_n -> {output frame index: pts_time} from showinfo (the last 3 processes)

    def ref_of(self, seq):
        r = super().ref_of(seq)
        if r is not None:
            t = (self._pts.get(r['proc']) or {}).get(r['index'])
            if t is not None:
                r['pts_time'] = t                         # in the stream's clock (shifted to start at 0 like raw.mp4's timestamps)
        return r

    # ---------------------------------------------------------------- the raw copy
    def set_raw(self, out_dir):
        """Start copying the stream to <out_dir>/raw.mp4 (then raw_2.mp4... on reconnects) or stop (None). Restarts ffmpeg
        with / without that output and returns at once; the first frame of the new process ends the hitch."""
        out_dir = out_dir or None
        if out_dir == self.raw_dir or self.stop.is_set():
            return
        closing = self.raw_parts[-1] if self.raw_dir and self.raw_parts else None
        self.raw_dir = out_dir
        if out_dir:
            self.raw_error = None
        self._restart_t0 = time.monotonic()
        self._stop_proc(graceful=True)                    # the read loop sees EOF and starts the next process
        t = time.monotonic()
        while closing is not None and 'frames' not in closing and time.monotonic() - t < 2.0:
            time.sleep(0.01)                              # the reader fills in the part's decoded-frame count at EOF (the end line)

    def raw_part(self):
        return self.raw_parts[-1] if self.raw_parts and self.raw_dir else None

    def ensure_probed(self):
        """The stream's codec / size / rate (ffprobe, one short extra RTSP session), only when a recording needs it for the
        hvc1 tag and the sidecar; never at start-up, to keep the camera's session count down. Call off the UI thread."""
        if self.stream or self.stop.is_set():
            return
        info = probe_stream(rtsp_url(self.cam))
        if info:
            self.stream = info
            if info.get('fps'):
                self.nominal_fps = info['fps']
            log(f"{self.label}: {info.get('codec_name')} {info.get('width')}x{info.get('height')} {info.get('fps')} fps")

    # passthrough: an object with restart(seq0) and chunk(bytes) (tablet_link.Relay) that gets the camera's own compressed
    # stream (-c copy, Annex-B with access-unit delimiters and parameter sets on keyframes) from the same ffmpeg, so the
    # tablet can show the full 4K without a second camera session. AU k of a process decodes to the frame with seq seq0 + k.
    passthrough = None
    passthrough_codec = 'hevc'                            # both site cameras' main streams (ONVIF says H264; it is HEVC)

    def _cmd(self, pt_fd=None):
        cmd = [FFMPEG, '-hide_banner', '-loglevel', 'info', '-nostats', '-nostdin', '-rtsp_transport', 'tcp', '-hwaccel', 'videotoolbox']
        if self.hw_scale:
            cmd += ['-hwaccel_output_format', 'videotoolbox_vld']    # decoded frames stay on the GPU for scale_vt
        cmd += [*self.INPUT_FLAGS, '-i', rtsp_url(self.cam)]
        if self.raw_dir:
            part = len(self.raw_parts) + 1
            path = os.path.join(self.raw_dir, 'raw.mp4' if part == 1 else f'raw_{part}.mp4')
            self.raw_parts.append(dict(part=part, file=path, wall=round(time.time(), 3), seq0=self.seq, proc=self.proc_n))
            tag = ['-tag:v', 'hvc1'] if self.stream.get('codec_name') == 'hevc' else []      # so QuickTime plays it
            cmd += ['-map', '0:v:0', '-an', '-sn', '-dn', '-c:v', 'copy', *tag, '-f', 'mp4', '-movflags', FRAG_MP4, '-y', path]
        if pt_fd is not None:
            c = self.stream.get('codec_name') or self.passthrough_codec
            self.passthrough_codec = c
            cmd += ['-map', '0:v:0', '-an', '-sn', '-dn', '-c:v', 'copy', '-bsf:v', f'{c}_mp4toannexb,dump_extra=freq=keyframe,{c}_metadata=aud=insert',
                    '-f', c, f'pipe:{pt_fd}']
        vf = (f'scale_vt=w={W}:h={H},hwdownload,format=nv12' if self.hw_scale else f'scale={W}:{H}:flags=area') + ',showinfo'
        cmd += ['-map', '0:v:0', '-an', '-sn', '-vf', vf, '-pix_fmt', 'bgr24', '-fps_mode', 'passthrough',
                '-filter_threads', '2', '-f', 'rawvideo', '-']
        return cmd

    @staticmethod
    def _pump_passthrough(pt, fd):
        try:
            with os.fdopen(fd, 'rb', buffering=0) as f:
                while True:
                    b = f.read(1 << 16)
                    if not b:
                        break
                    pt.chunk(b)
        except Exception as e:
            log(f'passthrough reader ended: {e!r}')

    def _drain_err(self, proc, pts):
        for line in iter(proc.stderr.readline, b''):
            s = line.decode(errors='replace').rstrip()
            m = _SHOWINFO.search(s)
            if m:
                pts[int(m.group(1))] = float(m.group(2))
                if len(pts) > 4096:
                    del pts[next(iter(pts))]
                continue
            if not s or s[0].isspace() or s.startswith(_INFO_NOISE) or 'Parsed_showinfo' in s or s.startswith(('frame=', 'video:')) or 'Lsize=' in s:
                continue                                              # showinfo's second line per frame, the end summary, banners
            if any(k in s for k in _DECODE_ERR):
                if self.proc_seq == 0:
                    continue                                          # the join: undecodable until the first keyframe, expected
                self.decode_errors += 1
                self.decode_errors_total += 1
                self._err_t = time.monotonic()
                if self.decode_errors in (1, 10, 100) or self.decode_errors % 1000 == 0:
                    self.stderr_tail.append(s)                        # a sample of them, not every line
            else:
                self.stderr_tail.append(s)

    def _stop_proc(self, graceful=False):
        """End the current ffmpeg: graceful = SIGTERM, so it writes the raw file's last fragment and trailer (then SIGKILL)."""
        p = self.proc
        if p and p.poll() is None:
            if graceful:
                p.terminate()
                try:
                    p.wait(timeout=3)
                    return
                except Exception:
                    pass
            p.kill()
            try:
                p.wait(timeout=3)
            except Exception:
                pass

    def _kill(self):
        self._stop_proc(graceful=False)

    def _run(self):
        nbytes, backoff = W * H * 3, 1.0
        while not self.stop.is_set():
            restarting = self._restart_t0 is not None
            self.status, self.error = 'restarting' if restarting else 'connecting', None
            try:
                if reads_camera_directly(self.cam):               # through a relay: the relay (this app's or another's) owns the forward
                    ensure_tunnel(self.cam)
            except Exception as e:
                self.status, self.error = 'tunnel down', str(e)
                log(f'{self.label}: {e}')
                self.stop.wait(min(backoff, 10)); backoff *= 2
                continue
            self.proc_n += 1
            self.proc_seq, self.decode_errors = 0, 0
            if self.proc_n > 1 and self._restart_t0 is None:
                self.restarts += 1
            pt, pt_r, pt_w = self.passthrough, None, None
            if pt is not None:
                pt_r, pt_w = os.pipe()
            self.proc = proc = subprocess.Popen(self._cmd(pt_w), stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0,
                                                pass_fds=(pt_w,) if pt_w is not None else ())
            if pt_w is not None:
                os.close(pt_w)
                pt.restart(self.seq + 1)                       # this process's first frame gets seq + 1
                threading.Thread(target=self._pump_passthrough, args=(pt, pt_r), daemon=True).start()
            self._pts[self.proc_n] = pts = {}
            for old in sorted(self._pts)[:-3]:
                del self._pts[old]
            threading.Thread(target=self._drain_err, args=(proc, pts), daemon=True).start()
            t_start, got = time.monotonic(), 0
            # watchdog: a stalled RTSP read blocks readinto forever, so end ffmpeg from the side. With decode errors (a broken
            # GOP) after the stream was live, a shorter stall is enough: a fresh process resyncs at the next keyframe.
            def watch(proc=proc, t_start=t_start):
                while proc.poll() is None and not self.stop.is_set():
                    now = time.monotonic()
                    last = self.t if self.t > t_start else t_start
                    limit = self.ERR_STALL_S if self.proc_seq > 0 and self._err_t > last else self.STALL_S
                    if now - last > limit:
                        log(f'{self.label}: no frame for {limit:.0f} s' + (f' with {self.decode_errors} decode errors' if self._err_t > last else '')
                            + ', restarting ffmpeg')
                        proc.kill(); return
                    time.sleep(0.5)
            threading.Thread(target=watch, daemon=True).start()
            t_log, n_log, e_log = time.monotonic(), 0, 0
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
                self.proc_seq += 1
                if got == 1:
                    self.status, backoff = 'live', 1.0
                    if self.proc_n == 1:
                        log(f"{self.label}: live; VideoToolbox decode, {W}x{H} scaled on the {'GPU (scale_vt)' if self.hw_scale else 'CPU (swscale area)'}"
                            f" by {FFMPEG}")
                    if self._restart_t0 is not None:
                        self.restart_gap_s = round(time.monotonic() - self._restart_t0, 2)
                        self._restart_t0 = None
                        log(f"{self.label}: ffmpeg restarted {'with' if self.raw_dir else 'without'} the raw copy: {self.restart_gap_s} s without frames")
                self.status = 'live'
                part = self.raw_parts[-1]['part'] if self.raw_dir and self.raw_parts else None
                self._push(np.frombuffer(buf, np.uint8).reshape(H, W, 3),
                           ref=dict(index=self.proc_seq - 1, part=part, proc=self.proc_n, errors=self.decode_errors))
                now = time.monotonic()
                if now - t_log >= self.LOG_S:                  # decoder health, every LOG_S
                    self.decode_fps = round((got - n_log) / (now - t_log), 1)
                    errs = self.decode_errors - e_log
                    if errs or self.decode_fps < 0.75 * self.nominal_fps:
                        log(f"{self.label}: decoder {self.decode_fps} fps ({self.nominal_fps:g} nominal), {errs} decode errors in {now - t_log:.0f} s"
                            + (f" (scale {'GPU' if self.hw_scale else 'CPU'})" if self.decode_fps < 0.75 * self.nominal_fps else ''))
                    t_log, n_log, e_log = now, got, self.decode_errors
            self._stop_proc(graceful=self._restart_t0 is not None)
            if self.raw_parts and self.raw_parts[-1]['proc'] == self.proc_n:
                self.raw_parts[-1]['frames'] = self.proc_seq   # every frame of that process was read (EOF): == its raw frame count
            if self.stop.is_set():
                break
            tail = ' | '.join(self.stderr_tail)
            if got == 0 and self.hw_scale and any(k in tail for k in _HW_FAIL):
                self.hw_scale = False                      # this ffmpeg lists scale_vt but cannot run the GPU graph here: CPU scaler from now on
                log(f'{self.label}: GPU scaling failed ({tail[-160:]}); using the CPU scaler')
            if self._restart_t0 is not None:               # a deliberate restart (set_raw): straight back, no backoff
                continue
            self.status, self.error = 'reconnecting', tail[-300:] or 'ffmpeg exited'
            self.fps, self.decode_fps = 0.0, None
            if self.raw_dir:
                self.raw_error = f'reconnected after {got} frames: {tail[-120:] or "ffmpeg exited"}'
            log(f'{self.label}: ffmpeg ended after {got} frames, {self.decode_errors} decode errors: {tail[-200:]}')
            self.stop.wait(min(backoff, 10)); backoff *= 2

    def close(self):
        super().close()
        self._stop_proc(graceful=True)                    # a raw file in progress gets its trailer
        if self.raw_parts and self.raw_parts[-1]['proc'] == self.proc_n:
            self.raw_parts[-1].setdefault('frames', self.proc_seq)   # at quit the reader may stop before EOF: approximate


# ---------------------------------------------------------------------- local video file / frames folder
class FileSource(_Base):
    """A video file (paced at its native fps) or a folder of png/jpg (paced at `fps`, default 2), looping."""

    def __init__(self, path, fps=0.0):
        path = os.path.abspath(os.path.expanduser(path))
        super().__init__(('dir:' if os.path.isdir(path) else 'file:') + os.path.basename(path.rstrip('/')))
        self.path, self.pace = path, fps
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        if os.path.isdir(path):
            self.nominal_fps = self.pace or 2.0
        else:
            cap = cv2.VideoCapture(path)                  # the file's own rate, known before the first frame (recordings)
            self.nominal_fps = self.pace or (cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0.0) or 25.0
            cap.release()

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
                k = i % len(files)
                f = cv2.imread(files[k], cv2.IMREAD_COLOR)
                i += 1
                if i % len(files) == 0:
                    self.epoch += 1
                if f is not None:
                    self._push(self._fit(f), ref=dict(index=k, epoch=self.epoch, file=os.path.basename(files[k])))
                self.stop.wait(max(0.0, dt - (time.monotonic() - t0)))
        else:
            cap = cv2.VideoCapture(self.path)
            if not cap.isOpened():
                raise RuntimeError(f'cannot open {self.path}')
            fps = self.pace or cap.get(cv2.CAP_PROP_FPS) or 25.0
            dt = 1.0 / fps
            while not self.stop.is_set():
                t0 = time.monotonic()
                k = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
                ok, f = cap.read()
                if not ok:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.epoch += 1
                    continue
                self._push(self._fit(f), ref=dict(index=k, epoch=self.epoch))
                self.stop.wait(max(0.0, dt - (time.monotonic() - t0)))
            cap.release()


atexit.register(cancel_forwards)
