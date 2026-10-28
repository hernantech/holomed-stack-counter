"""tablet_link.py - the offload server for the tablet app (tablet/DESIGN.md, "Offload link").

Off unless the app is started with --tablet [PORT]. A tablet connects over TLS (TCP; Wi-Fi, or USB via adb reverse /
a USB network), pairs once with a 6-digit code, and then gets:
  - video: the 1920x1080 frames the pipeline already has, H.264 (or HEVC) from VideoToolbox, one access unit per message,
    tagged with the source's frame seq, the same seq a labels record carries;
  - labels: recorder.label_record(r) for every update (the recording's labels.jsonl record);
  - state: a trimmed Pipeline.state() about once a second;
and can send commands (power, toggles, counter / mask model, record, snapshot, camera source).

Wire format: u32 length (type byte + payload, little-endian), u8 type, payload.
  0x01 JSON  both ways, one object with a "t" field
  0x02 VIDEO server -> tablet: <IqB3x header (seq, pts_us, flags: bit0 keyframe), then one Annex-B access unit

Only the Python standard library, numpy / cv2 (colour conversion) and the ffmpeg the app already uses. The encoder runs only
while a tablet wants video. Tokens are never logged; the pairing code is shown by the app and printed once per code.

A tablet may say in its pair / hello the largest picture it decodes per codec ("decode": {"hevc": [w, h], "h264": [w, h]}; the
Android app does). With camera passthrough, a tablet whose limits the camera's stream exceeds gets the encoded 1080p stream
instead, from the same encoder the file sources use; everyone else keeps the camera's own stream.

  python mac/gui/tablet_link.py selftest            # server + client in one process, synthetic frames, no camera, no models
  python mac/gui/tablet_link.py probe HOST:PORT --code 123456 [--seconds 10] [--save out.h264]
"""
import argparse
import collections
import datetime
import hashlib
import hmac
import json
import os
import secrets
import select
import shutil
import socket
import ssl
import struct
import subprocess
import sys
import threading
import time

import numpy as np

API = 1                                        # pipeline.py checks this at import (a stale module mix fails at start-up)
T_JSON, T_VIDEO = 0x01, 0x02
VHDR = struct.Struct('<IqB3x')                 # seq, pts_us, flags
FHDR = struct.Struct('<IB')                    # length (type + payload), type
MAX_IN = 256 * 1024                            # largest message a tablet may send
MAX_CLIENTS = 4
HELLO_TIMEOUT_S = 10.0
CODE_TRIES = 5                                 # wrong pairing codes before the code rotates
PROTO = 1
RES = {'1080p': (1920, 1080), '720p': (1280, 720)}
CODECS = {  # AUD bitstream filter, raw muxer, AUD NAL prefix after a start code, keyframe test on a NAL header byte
    'h264': dict(bsf='h264_metadata=aud=insert', fmt='h264', aud=b'\x00\x00\x01\x09', key=lambda b: (b & 0x1F) == 5),
    'hevc': dict(bsf='hevc_metadata=aud=insert', fmt='hevc', aud=b'\x00\x00\x01\x46\x01',
                 key=lambda b: 16 <= ((b >> 1) & 0x3F) <= 21),
}
# encoders in order of preference, with their low-latency options: VideoToolbox on a Mac, NVENC / V4L2 (Jetson) elsewhere,
# x264 / x265 on the CPU as the last resort. The first one this ffmpeg has is used (encoder_for).
ENCODERS = {
    'h264': [('h264_videotoolbox', ['-realtime', '1']), ('h264_nvenc', ['-preset', 'p1', '-tune', 'ull', '-zerolatency', '1']),
             ('h264_v4l2m2m', []), ('libx264', ['-preset', 'ultrafast', '-tune', 'zerolatency'])],
    'hevc': [('hevc_videotoolbox', ['-realtime', '1']), ('hevc_nvenc', ['-preset', 'p1', '-tune', 'ull', '-zerolatency', '1']),
             ('hevc_v4l2m2m', []), ('libx265', ['-preset', 'ultrafast', '-tune', 'zerolatency'])],
}
_ENC_CACHE = {}


def encoder_for(ffmpeg, codec):
    """(encoder name, its options) for this ffmpeg build, or (None, [])."""
    key = (ffmpeg, codec)
    if key not in _ENC_CACHE:
        try:
            out = subprocess.run([ffmpeg, '-hide_banner', '-encoders'], capture_output=True, text=True, timeout=20).stdout
        except Exception:
            out = ''
        have = {l.split()[1] for l in out.splitlines() if len(l.split()) > 1 and l.startswith(' V')}
        _ENC_CACHE[key] = next(((n, o) for n, o in ENCODERS[codec] if n in have), (None, []))
    return _ENC_CACHE[key]
STATE_DROP = ('resources',)
COLOR = dict(matrix='bt601', range='limited')    # cv2 COLOR_BGR2YUV_I420 (white -> Y 235, red -> Y 82); tagged in the VUI too                    # big series the tablet does not need


def add_args(ap):
    ap.add_argument('--tablet', type=int, nargs='?', const=8770, default=None, metavar='PORT',
                    help='serve the tablet app on this port (default 8770 when given without a number); off by default')
    ap.add_argument('--tablet-host', default='0.0.0.0', help='address to listen on (127.0.0.1 = USB via adb reverse only)')
    ap.add_argument('--tablet-res', default='1080p', choices=list(RES), help='video size sent to the tablet')
    ap.add_argument('--tablet-codec', default='h264', choices=list(CODECS), help='video codec sent to the tablet')
    ap.add_argument('--tablet-bitrate', default='4M', help='video bitrate when the link encodes (VideoToolbox / NVENC / x264)')
    ap.add_argument('--tablet-folder', default=None, metavar='DIR',
                    help='TLS certificate and paired tablets (0700; default <data root>/out/tablet_link)')
    ap.add_argument('--tablet-video', default='passthrough', choices=('passthrough', 'encode'),
                    help="camera video to the tablet: the camera's own stream (4K HEVC, no encode, same camera session) or the "
                         "pipeline's 1080p frames encoded here; files always use encode")


def decode_limits(value):
    """A client's "decode" field as {codec: [w, h]} for the codecs it names with two positive ints, else None (nothing stated:
    the client takes the native stream, as every client before the field existed)."""
    if not isinstance(value, dict):
        return None
    out = {}
    for codec in CODECS:
        wh = value.get(codec)
        if isinstance(wh, (list, tuple)) and len(wh) == 2 and all(type(x) is int and 0 < x <= 16384 for x in wh):
            out[codec] = [wh[0], wh[1]]
    return out or None


def decodes(limits, codec, w, h):
    """Whether a client with these decode limits takes a `codec` stream of w x h (either orientation). No limits: yes."""
    if not limits:
        return True
    if codec not in limits:
        return False
    lw, lh = limits[codec]
    return (w <= lw and h <= lh) or (w <= lh and h <= lw)


def _iso():
    return datetime.datetime.now().astimezone().isoformat(timespec='seconds')


def lan_addresses():
    """IPv4 addresses a tablet could use (best effort, no external traffic)."""
    out = []
    try:
        r = subprocess.run(['ifconfig'], capture_output=True, text=True, timeout=5).stdout
        for line in r.splitlines():
            line = line.strip()
            if line.startswith('inet ') and not line.startswith('inet 127.'):
                out.append(line.split()[1])
    except Exception:
        pass
    return out


# ---------------------------------------------------------------------- trust: certificate, pairing, tokens
class Trust:
    """Self-signed certificate (made once with the openssl CLI), the paired devices (token hashes only) and the pairing code."""

    def __init__(self, folder, log=print):
        self.dir, self.log = folder, log
        os.makedirs(folder, mode=0o700, exist_ok=True)
        self.cert, self.key = os.path.join(folder, 'link_cert.pem'), os.path.join(folder, 'link_key.pem')
        self.devices_path = os.path.join(folder, 'devices.json')
        self.lock = threading.Lock()
        if not (os.path.isfile(self.cert) and os.path.isfile(self.key)):
            self._make_cert()
        with open(self.cert) as f:
            der = ssl.PEM_cert_to_DER_cert(f.read())
        h = hashlib.sha256(der).hexdigest().upper()
        self.fingerprint = ':'.join(h[i:i + 2] for i in range(0, len(h), 2))
        self.devices = self._load()
        self.fails = 0
        self.code = None
        self.rotate('start')

    def _make_cert(self):
        openssl = shutil.which('openssl')
        if not openssl:
            raise RuntimeError('tablet link: openssl not found (needed once to make the TLS certificate)')
        old = os.umask(0o077)
        try:
            r = subprocess.run([openssl, 'req', '-x509', '-newkey', 'rsa:2048', '-nodes', '-keyout', self.key, '-out', self.cert,
                                '-days', '3650', '-subj', '/CN=holomed-tablet-link'], capture_output=True, text=True, timeout=60)
        finally:
            os.umask(old)
        if r.returncode != 0:
            raise RuntimeError(f'tablet link: openssl failed: {r.stderr.strip()[-300:]}')
        os.chmod(self.key, 0o600)
        self.log(f'tablet link: made a TLS certificate in {self.dir}')

    def _load(self):
        try:
            with open(self.devices_path) as f:
                return json.load(f).get('devices', [])
        except FileNotFoundError:
            return []
        except Exception as e:
            self.log(f'tablet link: {self.devices_path} unreadable ({e}); starting with no paired devices')
            return []

    def _save(self):
        tmp = self.devices_path + '.tmp'
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            json.dump(dict(devices=self.devices), f, indent=1)
        os.replace(tmp, self.devices_path)

    def rotate(self, why):
        with self.lock:
            self.code, self.fails = f'{secrets.randbelow(10 ** 6):06d}', 0
        self.log(f'tablet link: pairing code {self.code[:3]} {self.code[3:]} ({why}); certificate SHA-256 {self.fingerprint[:23]}...')

    def pair(self, code, device, name):
        """A new token for a correct code (the code then rotates), else None (5 wrong codes rotate it too)."""
        with self.lock:
            ok = isinstance(code, str) and hmac.compare_digest(code.replace(' ', ''), self.code)
            if not ok:
                self.fails += 1
                rot = self.fails >= CODE_TRIES
            else:
                token = secrets.token_urlsafe(32)
                self.devices.append(dict(id=secrets.token_hex(4), name=str(name)[:64], device=str(device)[:64],
                                         token_sha256=hashlib.sha256(token.encode()).hexdigest(), paired=_iso(), last_seen=_iso()))
                self._save()
        if not ok:
            if rot:
                self.rotate(f'{CODE_TRIES} wrong codes')
            return None
        self.rotate('used')
        return token

    def check(self, token):
        """The paired device for this token, or None."""
        if not isinstance(token, str) or not token:
            return None
        h = hashlib.sha256(token.encode()).hexdigest()
        with self.lock:
            for d in self.devices:
                if hmac.compare_digest(d['token_sha256'], h):
                    d['last_seen'] = _iso()
                    try:
                        self._save()
                    except OSError:
                        pass
                    return dict(d)
        return None

    def context(self):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(self.cert, self.key)
        return ctx


# ---------------------------------------------------------------------- framing
def send_msg(sock, typ, payload):
    sock.sendall(FHDR.pack(len(payload) + 1, typ) + payload)


def _recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError('closed')
        buf += chunk
    return bytes(buf)


def recv_msg(sock, max_len=MAX_IN):
    n, typ = FHDR.unpack(_recv_exact(sock, FHDR.size))
    if n < 1 or n - 1 > max_len:
        raise ConnectionError(f'bad length {n}')
    return typ, _recv_exact(sock, n - 1)


def jbytes(d):
    return json.dumps(d, allow_nan=False, separators=(',', ':')).encode()


# ---------------------------------------------------------------------- Annex-B access units
class AUSplitter:
    """An Annex-B byte stream with access-unit delimiters -> one callback per complete access unit. An AU is complete when the
    next one's delimiter arrives, so the output runs one frame behind."""

    def __init__(self, codec, on_au):
        self.aud, self.on_au = CODECS[codec]['aud'], on_au
        self.reset()

    def reset(self):
        self.buf, self.scan = bytearray(), 0

    def feed(self, chunk):
        buf, aud, n = self.buf, self.aud, len(self.aud)
        buf += chunk
        while True:
            i = buf.find(aud, max(self.scan, 1))         # the next delimiter after the one at the start of buf
            if i < 0:
                self.scan = max(1, len(buf) - n)
                return
            cut = i - 1 if buf[i - 1] == 0 else i         # include a 4-byte start code's leading zero
            if cut > 0:
                self.on_au(bytes(buf[:cut]))
            del buf[:cut]
            self.scan = n + 1

    def flush(self):
        if self.buf:
            self.on_au(bytes(self.buf))
        self.reset()


def has_key(codec, au):
    """Is there an IDR / IRAP NAL unit in this access unit?"""
    is_key, i = CODECS[codec]['key'], 0
    while True:
        i = au.find(b'\x00\x00\x01', i)
        if i < 0 or i + 3 >= len(au):
            return False
        if is_key(au[i + 3]):
            return True
        i += 3


class Relay:
    """The camera's own stream for the tablets (sources.FfmpegSource.passthrough): the source's ffmpeg copies it (-c copy) into
    a pipe; this splits it into access units and tags each with the seq of the frame it decodes to (AU k of a process -> seq0 + k).
    No decode, no encode, no second camera session."""

    GOP_BYTES = 16 * 1024 * 1024
    GOP_MAX = 200                                    # AUs kept since the last keyframe (the cameras key every 80 frames)

    def __init__(self, codec, on_au):
        self.codec, self.on_au = codec, on_au
        self.split = AUSplitter(codec, self._au)
        self.seq0, self.k, self.aus, self.keys = 0, 0, 0, 0
        self.gop, self.gop_lock = [], threading.Lock()   # the AUs since the last keyframe: a joining tablet starts at once

    def restart(self, seq0):
        self.split.reset()
        self.seq0, self.k = seq0, 0
        with self.gop_lock:
            self.gop = []

    def since_key(self):
        with self.gop_lock:
            return list(self.gop)

    def chunk(self, b):
        self.split.feed(b)

    def au(self, seq, au):
        """One access unit that is already split (GStreamer alignment=au: sources_linux on the Jetson), with the seq of the frame
        it decodes to."""
        self.seq0, self.k = seq, 0
        self._au(au)

    def _au(self, au):
        key = has_key(self.codec, au)
        seq = self.seq0 + self.k
        self.k += 1
        self.aus += 1
        self.keys += key
        item = (seq, int(time.monotonic() * 1e6), key, au)
        with self.gop_lock:
            if key:
                self.gop = []
            if self.gop or key:
                self.gop.append(item)
                if len(self.gop) > self.GOP_MAX or sum(len(x[3]) for x in self.gop) > self.GOP_BYTES:
                    self.gop = []
        self.on_au(*item)


# ---------------------------------------------------------------------- encoder
class Encoder:
    """BGR frames -> VideoToolbox -> Annex-B access units, each with the seq / pts of the frame it came from. One AU per input
    frame in order (no B-frames), split on the access-unit delimiters ffmpeg inserts. An AU is complete when the next one's
    delimiter arrives, so the stream runs one frame behind the encoder."""

    def __init__(self, ffmpeg, w, h, fps, codec, bitrate, on_au, log=print):
        c = CODECS[codec]
        self.w, self.h, self.codec, self.on_au, self.log, self.aud, self.is_key = w, h, codec, on_au, log, c['aud'], c['key']
        gop = max(1, int(round(fps)))
        self.encoder, opts = encoder_for(ffmpeg, codec)
        if self.encoder is None:
            raise RuntimeError(f'no {codec} encoder in {ffmpeg}')
        self.cmd = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostats',
                    '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', f'{w}x{h}', '-framerate', f'{fps:g}', '-i', '-',
                    '-an', '-c:v', self.encoder, *opts, '-b:v', bitrate, '-g', str(gop), '-bf', '0',
                    '-color_range', 'tv', '-colorspace', 'smpte170m', '-color_primaries', 'smpte170m', '-color_trc', 'smpte170m',
                    '-fps_mode', 'passthrough', '-bsf:v', c['bsf'], '-f', c['fmt'], '-']
        self.q = collections.deque(maxlen=2)             # frames waiting for the encoder (older ones are dropped)
        self.cv = threading.Condition()
        self.pending = collections.deque()               # (seq, pts_us) of frames written, waiting for their AU
        self.stop_ev = threading.Event()
        self.err = collections.deque(maxlen=8)
        self.frames_in = self.frames_dropped = self.aus_out = 0
        self.p = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
        for fn in (self._feed, self._read, self._drain):
            threading.Thread(target=fn, daemon=True).start()

    def push(self, bgr, seq, pts_us):
        with self.cv:
            if len(self.q) == self.q.maxlen:
                self.frames_dropped += 1
            self.q.append((bgr, seq, pts_us))
            self.cv.notify()

    def _feed(self):
        import cv2
        try:
            while not self.stop_ev.is_set():
                with self.cv:
                    while not self.q and not self.stop_ev.is_set():
                        self.cv.wait(0.5)
                    if self.stop_ev.is_set():
                        break
                    bgr, seq, pts = self.q.popleft()
                if bgr.shape[1] != self.w or bgr.shape[0] != self.h:
                    bgr = cv2.resize(bgr, (self.w, self.h), interpolation=cv2.INTER_AREA)
                yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
                self.pending.append((seq, pts))
                self.p.stdin.write(memoryview(yuv))
                self.frames_in += 1
        except (BrokenPipeError, OSError, ValueError) as e:
            if not self.stop_ev.is_set():
                self.log(f'tablet link: encoder input closed: {e!r}')
        finally:
            try:
                self.p.stdin.close()
            except Exception:
                pass

    def _read(self):
        split = AUSplitter(self.codec, self._emit)
        while True:
            chunk = self.p.stdout.read(65536)
            if not chunk:
                break
            split.feed(chunk)
        if not self.stop_ev.is_set():
            split.flush()

    def _emit(self, au):
        key = has_key(self.codec, au)
        seq, pts = self.pending.popleft() if self.pending else (-1, 0)
        self.aus_out += 1
        self.on_au(seq, pts, key, au)

    def _drain(self):
        for line in iter(self.p.stderr.readline, b''):
            s = line.decode(errors='replace').strip()
            if s:
                self.err.append(s)

    def alive(self):
        return self.p.poll() is None

    def close(self):
        self.stop_ev.set()
        with self.cv:
            self.cv.notify_all()
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait(timeout=5)


# ---------------------------------------------------------------------- one tablet
class Client:
    """One tablet. A single I/O thread owns the TLS socket (OpenSSL objects must not be read and written from two threads at
    once); producers queue messages and wake it through a socket pair."""

    def __init__(self, link, sock, addr):
        self.link, self.sock, self.addr = link, sock, addr
        self.device = None                       # the paired device record once authenticated
        self.decode = None                       # the largest picture it decodes per codec, if it said (decode_limits)
        self.want_video = True
        self.need_key = True
        self.ctl = collections.deque()
        self.ctl_max, self.ctl_bytes_max = 64, 4 * 1024 * 1024
        self.vid_bytes_max = 16 * 1024 * 1024
        self.vid = collections.deque()
        self.vid_max = 256                               # room for a cached GOP (passthrough start) plus live AUs
        self.lock = threading.Lock()
        self.wake_r, self.wake_w = socket.socketpair()
        self.wake_r.setblocking(False)
        self.wake_w.setblocking(False)
        self.closed = False
        self.since = time.time()
        self.sent_video = self.dropped_video = 0
        self.t_sent = collections.deque(maxlen=40)

    def start(self):
        threading.Thread(target=self._io, daemon=True).start()

    def _wake(self):
        try:
            self.wake_w.send(b'x')
        except (BlockingIOError, OSError):
            pass                                         # already pending, or closed

    # ---- outgoing (any thread)
    def send_json(self, d):
        b = jbytes(d)
        if self.closed:
            return
        overflow = False
        with self.lock:
            if d.get('t') in ('state', 'labels'):
                self.ctl = collections.deque(x for x in self.ctl if json.loads(x).get('t') != d['t'])
            overflow = len(self.ctl) >= self.ctl_max or sum(map(len, self.ctl)) + len(b) > self.ctl_bytes_max
            if not overflow:
                self.ctl.append(b)
        if overflow:
            self.close('control queue overflow')
        else:
            self._wake()

    def offer_video(self, seq, pts, key, au):
        if not self.device or not self.want_video:
            return
        with self.lock:
            if self.need_key and not key:
                self.dropped_video += 1
                return
            if len(self.vid) >= self.vid_max or sum(map(len, self.vid)) + len(au) + VHDR.size > self.vid_bytes_max:              # this tablet fell behind: drop to the next keyframe
                self.dropped_video += len(self.vid) + 1
                self.vid.clear()
                self.need_key = True
                return
            self.need_key = False
            self.vid.append(VHDR.pack(seq & 0xFFFFFFFF, pts, 1 if key else 0) + au)
        self._wake()

    def _next_out(self):
        with self.lock:
            if self.ctl:
                return T_JSON, self.ctl.popleft()
            if self.vid:
                return T_VIDEO, self.vid.popleft()
        return None, None

    # ---- the I/O thread
    def _io(self):
        why = 'closed'
        try:
            self.sock.settimeout(HELLO_TIMEOUT_S)
            typ, b = recv_msg(self.sock, 4096)
            if not self._auth(json.loads(b) if typ == T_JSON else {}):
                self._send_pending()
                return
            self.sock.settimeout(10.0)                   # bounds a blocked send / a half-sent message
            while not self.closed:
                self._send_pending()
                if self.sock.pending() == 0:
                    with self.lock:
                        busy = bool(self.ctl or self.vid)
                    if busy:
                        continue
                    r, _, _ = select.select([self.sock, self.wake_r], [], [], 1.0)
                    if self.wake_r in r:
                        try:
                            while self.wake_r.recv(4096):
                                pass
                        except (BlockingIOError, OSError):
                            pass
                    if self.sock not in r:
                        continue
                typ, b = recv_msg(self.sock)
                if typ == T_JSON:
                    self._handle(b)
        except (ConnectionError, OSError, ssl.SSLError, ValueError, socket.timeout) as e:
            why = f'{e!r}'[:120]
        finally:
            self.close(why)

    def _send_pending(self):
        while True:
            typ, b = self._next_out()
            if typ is None:
                return
            send_msg(self.sock, typ, b)
            if typ == T_VIDEO:
                self.sent_video += 1
                self.t_sent.append(time.monotonic())

    def _handle(self, b):
        try:
            m = json.loads(b)
        except ValueError:
            return
        if m.get('t') == 'cmd':
            self.send_json(self.link.command(self, m))
        elif m.get('t') == 'ping':
            self.send_json(dict(t='pong', at=m.get('at')))

    def _auth(self, m):
        t, tr = m.get('t'), self.link.trust
        if t == 'pair':
            token = tr.pair(m.get('code'), m.get('device', '?'), m.get('name', '?'))
            if token is None:
                self.send_json(dict(t='error', error='wrong pairing code'))
                return False
            self.device = tr.check(token)
            self.send_json(dict(t='paired', token=token, server=self.link.server_name, fingerprint=tr.fingerprint))
        elif t == 'hello':
            self.device = tr.check(m.get('token'))
            if self.device is None:
                self.send_json(dict(t='error', error='unknown device: pair again'))
                return False
        else:
            return False
        if m.get('v', PROTO) != PROTO:
            self.send_json(dict(t='error', error=f'protocol {m.get("v")} not supported (server speaks {PROTO})'))
        self.decode = decode_limits(m.get('decode'))
        limits = ', '.join(f'{k} {w}x{h}' for k, (w, h) in (self.decode or {}).items())
        self.link.log(f"tablet link: {self.device['name']} ({self.device['device']}) connected from {self.addr[0]}"
                      + (f' (decodes up to {limits})' if limits else ''))
        self.link.on_auth(self)
        return True

    def close(self, why=''):
        with self.lock:
            if self.closed:
                return
            self.closed = True
        self._wake()
        for s in (self.sock, self.wake_r, self.wake_w):
            try:
                s.close()
            except OSError:
                pass
        self.link.on_close(self, why)

    def video_fps(self):
        ts = self.t_sent
        return round((len(ts) - 1) / (ts[-1] - ts[0]), 1) if len(ts) > 2 and ts[-1] > ts[0] else 0.0

    def status(self):
        d = self.device or {}
        return dict(name=d.get('name'), device=d.get('device'), addr=self.addr[0], since_s=round(time.time() - self.since, 1),
                    video=self.want_video, video_fps=self.video_fps(), sent=self.sent_video, dropped=self.dropped_video,
                    decode=self.decode)


# ---------------------------------------------------------------------- the server
class TabletLink:
    """The tablet server. `pl` is the Pipeline (or a stand-in with state() and the command methods). push() and on_result()
    are the two hooks: every decoded frame and every update."""

    def __init__(self, pl, port=8770, host='0.0.0.0', res='1080p', codec='h264', bitrate='4M', folder=None, ffmpeg=None,
                 log=print, server_name=None, jsonable=None, video='encode', max_clients=MAX_CLIENTS):
        self.pl, self.port, self.host, self.log = pl, port, host, log
        if max_clients < 1:
            raise ValueError('max_clients must be positive')
        self.max_clients, self.pending_handshakes = max_clients, 0
        self.video_mode = video                          # 'passthrough' (a camera's own stream) or 'encode'
        self.relay, self.relay_src = None, None
        self.jsonable = jsonable or (lambda o: o)
        self.w, self.h = RES[res]
        self.codec, self.bitrate = codec, bitrate
        self.ffmpeg = ffmpeg or shutil.which('ffmpeg')
        # Linux without ffmpeg (the Jetson): the encode mode (file sources) runs on NVENC through GStreamer (sources_linux)
        self.gst_encode = not self.ffmpeg and sys.platform.startswith('linux') and _gst_encoder_ok(codec)
        self.server_name = server_name or os.environ.get('HOLOMED_SERVER_NAME', '').strip() or socket.gethostname().split('.')[0]
        self.trust = Trust(folder, log=log)
        self.clients, self.lock = [], threading.Lock()
        self.enc, self.enc_fps, self.enc_error = None, None, None
        self.labels_q = collections.deque(maxlen=4)
        self.last_r = None
        self.stream_generation = 0
        self.cv = threading.Condition()
        self.stop_ev = threading.Event()
        self.sock = None
        self._addr, self._addr_t = [], -1e9

    # ---- lifecycle
    def start(self):
        if not self.ffmpeg and not self.gst_encode and self.video_mode != 'passthrough':
            raise RuntimeError('tablet link: ffmpeg not found (needed to encode; a camera host can use passthrough)')
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((self.host, self.port))
        s.listen(8)
        self.sock, self.ctx = s, self.trust.context()
        self.port = s.getsockname()[1]
        threading.Thread(target=self._accept, daemon=True).start()
        threading.Thread(target=self._json_loop, daemon=True).start()
        where = ', '.join(f'{a}:{self.port}' for a in (lan_addresses() if self.host == '0.0.0.0' else [self.host]))
        self.log(f'tablet link: listening on {where or self.host} ({self.codec} {self.w}x{self.h} {self.bitrate})')
        return self

    def stop(self):
        self.stop_ev.set()
        try:
            self.sock.close()
        except Exception:
            pass
        for c in list(self.clients):
            c.close('server stopping')
        self._stop_encoder()
        with self.cv:
            self.cv.notify_all()

    def _accept(self):
        while not self.stop_ev.is_set():
            try:
                raw, addr = self.sock.accept()
            except OSError:
                break
            with self.lock:
                full = len(self.clients) + self.pending_handshakes >= self.max_clients
                if not full:
                    self.pending_handshakes += 1
            if full:
                raw.close()
                continue
            raw.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=self._handshake, args=(raw, addr), daemon=True).start()

    def _handshake(self, raw, addr):
        try:
            raw.settimeout(HELLO_TIMEOUT_S)
            tls = self.ctx.wrap_socket(raw, server_side=True)
        except (OSError, ssl.SSLError) as e:
            self.log(f'tablet link: TLS handshake from {addr[0]} failed: {e!r}'[:200])
            raw.close()
            with self.lock:
                self.pending_handshakes -= 1
            return
        c = Client(self, tls, addr)
        with self.lock:
            self.pending_handshakes -= 1
            self.clients.append(c)
        c.start()

    # ---- clients
    def reduced(self, c):
        """Whether c gets the encoded stream while the others get the camera's own: it stated decode limits that the camera's
        stream exceeds, and this host can encode."""
        if not self._relaying() or not (self.ffmpeg or self.gst_encode):
            return False
        st = getattr(self.relay_src, 'stream', None) or {}
        return not decodes(getattr(c, 'decode', None), self.relay.codec, st.get('width') or 3840, st.get('height') or 2160)

    def video_info(self, c=None):
        """What `c` gets (default: the stream most clients get)."""
        if self._relaying() and not (c is not None and self.reduced(c)):   # the camera's stream: its own size and colours
            st = getattr(self.relay_src, 'stream', None) or {}
            # the site cameras tag their range (tv) but not their matrix: untagged means BT.601 to ffmpeg, so to the Mac app's
            # view and to the counter's input; the tablet matches that
            matrix = 'bt709' if 'bt709' in str(st.get('color_space') or '') else 'bt601'
            rng = 'full' if str(st.get('color_range') or '') in ('pc', 'jpeg') else 'limited'
            return dict(codec=self.relay.codec, w=st.get('width') or 3840, h=st.get('height') or 2160, matrix=matrix,
                        range=rng, passthrough=True)
        return dict(codec=self.codec, w=self.w, h=self.h, matrix=COLOR['matrix'], range=COLOR['range'], passthrough=False)

    def on_auth(self, c):
        c.send_json(dict(t='welcome', v=PROTO, server=self.server_name, video=self.video_info(c), frame=dict(w=1920, h=1080)))
        st = self._state()
        if st is not None:
            c.send_json(dict(t='state', **st))
        with self.cv:
            if self.last_r is not None:                # serialize against reset_stream
                try:
                    c.send_json(self._labels(self.last_r))
                except Exception as e:
                    self.log(f'tablet link: labels record failed: {e!r}'[:200])
        self.start_video(c)
        self._encoder_need()

    def on_close(self, c, why):
        with self.lock:
            if c in self.clients:
                self.clients.remove(c)
        if c.device:
            self.log(f"tablet link: {c.device['name']} disconnected ({why})")
        self._encoder_need()

    def _authed(self):
        with self.lock:
            return [c for c in self.clients if c.device and not c.closed]

    # ---- video
    def relay_for(self, src):
        """A Relay for a camera source (set as src.passthrough before it starts), or None to encode instead."""
        if self.video_mode != 'passthrough' or not hasattr(src, 'passthrough_codec'):
            self.relay, self.relay_src = None, None
            return None
        self.relay, self.relay_src = Relay(src.passthrough_codec, self._on_au), src
        self.log(f'tablet link: video = the camera\'s own {src.passthrough_codec} stream (passthrough)')
        return self.relay

    def _relaying(self):
        src = getattr(self.pl, 'src', None)
        return self.relay is not None and src is not None and src is self.relay_src

    def push(self, frame, t=None, src=None):
        """From the source's decoder thread, every frame: never blocks, costs nothing without a tablet."""
        enc = self.enc
        if enc is None or frame is None:
            return
        seq = getattr(src, 'seq', 0) if src is not None else 0
        enc.push(frame, seq, int((t if t is not None else time.monotonic()) * 1e6))

    def start_video(self, c):
        """Replay only a GOP from the still-current stream generation."""
        with self.cv:
            if not self._relaying() or not c.want_video or self.reduced(c):
                return                                   # encoded video: the encoder's next keyframe, a GOP (about 1 s) away
            relay, generation = self.relay, self.stream_generation
        # Snapshot can run concurrently with source replacement; validate before
        # replay and serialize the whole replay against reset_stream below.
        gop = relay.since_key()
        with self.cv:
            if generation != self.stream_generation or relay is not self.relay or not self._relaying():
                return
            with c.lock:
                c.vid.clear()
                c.need_key = True
            for item in gop:
                c.offer_video(*item)

    def _encoder_need(self):
        if not self.ffmpeg and not self.gst_encode:      # a passthrough-only host: video comes from the relay
            return
        relaying = self._relaying()                      # with passthrough, only for the clients that cannot decode it
        want = (getattr(self.pl, 'src', None) is not None and not self.stop_ev.is_set()
                and any(c.want_video and (not relaying or self.reduced(c)) for c in self._authed()))
        if want and (self.enc is None or not self.enc.alive()):
            self._start_encoder()
        elif not want and self.enc is not None:
            self._stop_encoder()

    def _start_encoder(self):
        src = getattr(self.pl, 'src', None)
        fps = (getattr(src, 'nominal_fps', 0) or getattr(src, 'fps', 0) or 20.0) if src is not None else 20.0
        if self.enc is not None:
            self.enc.close()
        try:
            if self.ffmpeg:
                self.enc = Encoder(self.ffmpeg, self.w, self.h, fps, self.codec, self.bitrate, self._on_enc_au, log=self.log)
            else:                                        # Linux: NVENC through GStreamer, the same interface
                import sources_linux
                self.enc = sources_linux.GstEncoder(self.w, self.h, fps, self.codec, self.bitrate, self._on_enc_au, log=self.log)
            self.enc_fps, self.enc_error = fps, None
            self.log(f'tablet link: encoder on ({self.enc.encoder} {self.w}x{self.h} @ {fps:g} fps)')
        except Exception as e:
            self.enc, self.enc_error = None, repr(e)
            self.log(f'tablet link: encoder failed: {e!r}')

    def _stop_encoder(self):
        enc, self.enc = self.enc, None
        if enc is not None:
            enc.close()
            self.log(f'tablet link: encoder off ({enc.frames_in} frames in, {enc.aus_out} out, {enc.frames_dropped} dropped)')

    def _on_au(self, seq, pts, key, au):
        """The camera's own stream (a Relay): every client except those that get the encoded one instead."""
        for c in self._authed():
            if not self.reduced(c):
                c.offer_video(seq, pts, key, au)

    def _on_enc_au(self, seq, pts, key, au):
        """The encoder's stream: every client when this host encodes, else the clients that cannot decode the camera's."""
        relaying = self._relaying()
        for c in self._authed():
            if not relaying or self.reduced(c):
                c.offer_video(seq, pts, key, au)

    # ---- labels and state
    def on_result(self, r):
        """From the counting worker, every update (the record is built on the link's own thread)."""
        with self.cv:
            self.last_r = r
            if not self._authed():
                return
            self.labels_q.append(r)
            self.cv.notify()

    def reset_stream(self, empty_labels):
        """Invalidate queued overlays/video and tell v1 viewers to reset their decoder."""
        with self.cv:
            self.stream_generation += 1
            self.labels_q.clear()
            self.last_r = dict(empty_labels)
            for c in self._authed():
                with c.lock:
                    c.vid.clear()
                    c.need_key = True
                    c.ctl = collections.deque(x for x in c.ctl if json.loads(x).get('t') not in ('labels', 'welcome'))
                c.send_json(dict(t='welcome', v=PROTO, server=self.server_name, video=self.video_info(c), frame=dict(w=1920, h=1080)))
                c.send_json(self._labels(empty_labels))

    def _json_loop(self):
        t_state = 0.0
        while not self.stop_ev.is_set():
            with self.cv:
                if not self.labels_q:
                    self.cv.wait(0.25)
                r = self.labels_q.popleft() if self.labels_q else None
            clients = self._authed()
            if r is not None and clients:
                try:
                    d = self._labels(r)
                    with self.cv:
                        if r is self.last_r:
                            for c in clients:
                                c.send_json(d)
                except Exception as e:
                    self.log(f'tablet link: labels record failed: {e!r}'[:200])
            now = time.monotonic()
            if clients and now - t_state >= 1.0:
                t_state = now
                st = self._state()
                if st is not None:
                    for c in clients:
                        c.send_json(dict(t='state', **st))
            if self.enc is not None and not self.enc.alive():
                self.enc_error = ' | '.join(self.enc.err)[-300:] or 'encoder exited'
                self.log(f'tablet link: encoder stopped: {self.enc_error}; restarting')
                self.enc = None
                self._encoder_need()

    def _labels(self, r):
        if hasattr(r, 'recs'):                           # a Mac pipeline Result: the recording's labels record
            import recorder as REC
            d = self.jsonable(REC.label_record(r))
        else:                                            # already a record (the Jetson wrapper, tests)
            d = dict(r)
        d = dict(d)
        d['t'] = 'labels'
        return d

    def _state(self):
        try:
            st = self.pl.state()
        except Exception as e:
            return dict(error=f'state failed: {e!r}'[:200])
        st = {k: v for k, v in st.items() if k not in STATE_DROP}
        st.pop('tablet', None)                           # never echo the pairing code to a tablet
        st['link'] = self.status(public=True)
        return st

    def status(self, public=False):
        enc = self.enc
        vi = self.video_info()
        d = dict(on=True, port=self.port, host=self.host, codec=vi['codec'], size=[vi['w'], vi['h']], bitrate=self.bitrate,
                 video_mode='passthrough' if vi['passthrough'] else 'encode',
                 relay=dict(aus=self.relay.aus, keyframes=self.relay.keys) if self.relay is not None else None,
                 fingerprint=self.trust.fingerprint, paired=len(self.trust.devices), clients=[c.status() for c in self._authed()],
                 encoder=dict(on=enc is not None, fps=self.enc_fps, frames_in=enc.frames_in if enc else 0,
                              aus_out=enc.aus_out if enc else 0, dropped=enc.frames_dropped if enc else 0, error=self.enc_error))
        if not public:
            d['code'] = self.trust.code
            d['addresses'] = self._addresses()
        return d

    def _addresses(self):
        """The listening addresses, refreshed every 30 s (state() is polled twice a second)."""
        now = time.monotonic()
        if self.host != '0.0.0.0':
            return [self.host]
        if now - self._addr_t > 30:
            self._addr, self._addr_t = lan_addresses(), now
        return self._addr

    # ---- commands (mirror mac/gui/app.py /api/*)
    def command(self, c, m):
        cid, op, a = m.get('id'), m.get('op'), m.get('args') or {}
        pl = self.pl
        try:
            if op == 'power':
                pl.set_power(str(a.get('state')))
            elif op == 'toggle':
                pl.toggle(**{k: a[k] for k in ('counter', 'masks', 'overlay', 'instances', 'boxes', 'points', 'heat', 'minp') if k in a})
            elif op == 'counter':
                pl.set_counter(str(a.get('id')))
            elif op == 'mask_model':
                pl.set_mask_model(str(a.get('id')))
            elif op == 'sam3_prompt':
                if not hasattr(pl, 'set_sam3_prompt'):
                    raise ValueError('server does not support SAM 3.1 prompts')
                pl.set_sam3_prompt(a.get('text'))
            elif op == 'device':                         # the counter's device: cpu | metal (main 62ba2c4)
                pl.set_device(str(a.get('id')))
            elif op == 'record':
                pl.record_config(**{k: a[k] for k in ('res', 'fps', 'raw', 'video') if k in a})
                if 'on' in a:
                    pl.record(bool(a['on']))
                return dict(t='reply', id=cid, ok=True, recording=pl.rec.status())
            elif op == 'snapshot':
                return dict(t='reply', id=cid, ok=True, snapshot=pl.snapshot())
            elif op == 'source':
                kind = a.get('kind')
                if hasattr(pl, 'resolve_feed'):
                    pl.resolve_feed(kind)
                else:
                    import sources as S
                    if kind not in (*S.CAMS, 'none'):
                        raise ValueError(f'source {kind!r}: a camera ({", ".join(S.CAMS)}) or none')
                pl.set_source(kind)
            elif op == 'video':
                c.want_video = bool(a.get('on', True))
                c.need_key = True
                self.log(f"tablet link: {(c.device or {}).get('name', 'tablet')} video {'on' if c.want_video else 'off'} "
                         f"at {time.strftime('%H:%M:%S')}")          # the tablet went to the background / came back
                self.start_video(c)
                self._encoder_need()
            elif op == 'state':
                return dict(t='reply', id=cid, ok=True, state=self._state())
            else:
                raise ValueError(f'unknown op {op!r}')
        except Exception as e:
            return dict(t='reply', id=cid, ok=False, error=str(e)[:300])
        return dict(t='reply', id=cid, ok=True)


# ---------------------------------------------------------------------- probe client (tests, debugging)
class Probe:
    """A minimal tablet: TLS (pinned fingerprint if given), pair or hello, then collect messages."""

    def __init__(self, host, port, fingerprint=None):
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE                  # self-signed: trust = the pinned fingerprint below
        raw = socket.create_connection((host, port), timeout=10)
        self.sock = ctx.wrap_socket(raw)
        der = self.sock.getpeercert(binary_form=True)
        h = hashlib.sha256(der).hexdigest().upper()
        self.fingerprint = ':'.join(h[i:i + 2] for i in range(0, len(h), 2))
        if fingerprint and fingerprint != self.fingerprint:
            self.sock.close()
            raise ssl.SSLError(f'certificate fingerprint mismatch: {self.fingerprint[:23]}...')

    def send(self, d):
        send_msg(self.sock, T_JSON, jbytes(d))

    def recv(self, timeout=10.0):
        self.sock.settimeout(timeout)
        typ, b = recv_msg(self.sock, 64 * 2 ** 20)
        if typ == T_JSON:
            return 'json', json.loads(b)
        seq, pts, flags = VHDR.unpack_from(b)
        return 'video', dict(seq=seq, pts=pts, key=bool(flags & 1), au=b[VHDR.size:])

    def close(self):
        try:
            self.sock.close()
        except OSError:
            pass


def _gst_encoder_ok(codec):
    try:
        import sources_linux
        return sources_linux.available('appsrc', 'nvvidconv', 'nvv4l2h264enc' if codec == 'h264' else 'nvv4l2h265enc', 'appsink')
    except Exception:
        return False


def _decode_check(ffmpeg, codec, path):
    """Frames ffmpeg decodes from a saved Annex-B stream (and its stderr). Without ffmpeg (the Jetson): GStreamer NVDEC."""
    if not ffmpeg:
        import sources_linux
        return sources_linux.decode_check(codec, path)
    r = subprocess.run([ffmpeg, '-hide_banner', '-v', 'error', '-f', CODECS[codec]['fmt'], '-i', path, '-f', 'null', '-'],
                       capture_output=True, text=True, timeout=120)
    r2 = subprocess.run([shutil.which('ffprobe') or 'ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0',
                         '-show_entries', 'stream=nb_read_frames,width,height', '-of', 'json', '-f', CODECS[codec]['fmt'], path],
                        capture_output=True, text=True, timeout=120)
    try:
        s = json.loads(r2.stdout)['streams'][0]
    except Exception:
        s = {}
    return s, r.stderr.strip()


def selftest_passthrough(clip, seconds=4.0):
    """Passthrough: a recorded camera file copied (-c copy, the same output options as FfmpegSource) through Relay and the link
    to a probe: the tablet gets the camera's own stream, keyframe first, seq contiguous, and it decodes at full size."""
    import tempfile
    tmp = tempfile.mkdtemp(prefix='tablet_link_pt_')
    fails, logs = [], []

    def check(cond, what):
        print(('ok   ' if cond else 'FAIL ') + what)
        if not cond:
            fails.append(what)

    class CamSrc:
        seq, nominal_fps, passthrough_codec, stream = 0, 20.0, 'hevc', {}

    class Stub:
        src = CamSrc()

        def state(self):
            return dict(power=dict(state='running'))

    stub = Stub()
    port = 18770 + secrets.randbelow(500)
    link = TabletLink(stub, port=port, host='127.0.0.1', folder=os.path.join(tmp, 'tablet'), log=logs.append,
                      video='passthrough').start()
    relay = link.relay_for(stub.src)
    check(relay is not None and link.video_info()['passthrough'] and link.video_info()['codec'] == 'hevc', 'passthrough video info')
    p = Probe('127.0.0.1', port)
    p.send(dict(t='pair', code=link.trust.code, device='probe', name='selftest'))
    kind, m = p.recv()
    check(m.get('t') == 'paired', 'paired')
    token = m.get('token')
    kind, m = p.recv()
    check(m.get('t') == 'welcome' and m['video']['codec'] == 'hevc' and m['video']['w'] == 3840, f"welcome {m.get('video')}")
    ff = link.ffmpeg
    relay.restart(1)
    if ff:
        src = subprocess.Popen([ff, '-hide_banner', '-loglevel', 'error', '-re', '-i', clip, '-map', '0:v:0', '-an', '-c:v', 'copy',
                                '-bsf:v', 'hevc_mp4toannexb,dump_extra=freq=keyframe,hevc_metadata=aud=insert', '-f', 'hevc', 'pipe:1'],
                               stdout=subprocess.PIPE, bufsize=0)

        def pump():
            for b in iter(lambda: src.stdout.read(65536), b''):
                relay.chunk(b)
            relay.split.flush()
    else:                                                # the Jetson: the clip's access units from GStreamer, as GstCamSource sends them
        import sources_linux
        src = sources_linux.ClipAUs(clip, 'hevc')

        def pump():
            for k, au in enumerate(src):
                relay.au(1 + k, au)

    th = threading.Thread(target=pump, daemon=True)
    th.start()
    late = {}

    def late_joiner():                                   # joins mid-GOP: must start at once from the cached keyframe
        time.sleep(2.5)
        try:
            q = Probe('127.0.0.1', port)
            q.send(dict(t='hello', token=token, device='probe2', v=PROTO))
            t0 = time.monotonic()
            while time.monotonic() - t0 < 3:
                kind, m = q.recv(timeout=3)
                if kind == 'video':
                    late.update(dt=time.monotonic() - t0, key=m['key'], seq=m['seq'])
                    break
                late.setdefault('json', []).append(m.get('t'))
            q.close()
        except Exception as e:
            late['error'] = repr(e)

    threading.Thread(target=late_joiner, daemon=True).start()
    vids, aus = [], bytearray()
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        try:
            kind, m = p.recv(timeout=3)
        except socket.timeout:
            break
        if kind == 'video':
            vids.append(dict(seq=m['seq'], key=m['key'], n=len(m['au'])))
            aus += m['au']
    src.kill()
    p.close()
    link.stop()
    seqs = [v['seq'] for v in vids]
    keys = [v['seq'] for v in vids if v['key']]
    check(len(vids) >= int(0.7 * 20 * seconds), f'{len(vids)} AUs in {seconds:g} s')
    check(bool(vids) and vids[0]['key'], 'first AU is a keyframe')
    check(all(b - a == 1 for a, b in zip(seqs, seqs[1:])), f'seq contiguous {seqs[:2]}...{seqs[-1:]}')
    path = os.path.join(tmp, 'pt.hevc')
    open(path, 'wb').write(aus)
    info, err = _decode_check(ff, 'hevc', path)
    check(int(info.get('nb_read_frames') or 0) == len(vids) and info.get('width') == 3840 and not err,
          f"decodes: {info.get('nb_read_frames')} frames {info.get('width')}x{info.get('height')}{' | ' + err[:160] if err else ''}")
    check(late.get('key') is True and late.get('dt', 9) < 1.0,
          f"a tablet joining mid-GOP gets a keyframe at once ({late.get('dt', 0):.2f} s, seq {late.get('seq')}; "
          f"{late.get('error') or late.get('json')})")
    gop = (keys[1] - keys[0]) if len(keys) > 1 else None
    kb = sum(v['n'] for v in vids) * 8 / 1000 / seconds
    print(f'info {kb:.0f} kbit/s, keyframes at {keys[:4]} (GOP {gop} frames), key AU {max(v["n"] for v in vids) if vids else 0} B')
    shutil.rmtree(tmp, ignore_errors=True)
    print('SELFTEST PASSTHROUGH ' + ('PASSED' if not fails else f'FAILED ({len(fails)})'))
    return not fails


def selftest(seconds=6.0, codec='h264', fps=20.0):
    """Server + probe in one process: pairing (wrong code, right code, hello with the token), synthetic 1080p frames through
    VideoToolbox, AU count == frames in, seq contiguous, keyframe first, the stream decodes, a labels record and a command
    arrive. No camera, no models."""
    import tempfile
    tmp = tempfile.mkdtemp(prefix='tablet_link_')
    logs = []

    class Stub:
        src = None

        def __init__(self):
            self.calls = []

        def state(self):
            return dict(power=dict(state='running'), toggles=dict(counter=True), resources=list(range(1000)),
                        tablet=dict(code='SECRET'))

        def set_power(self, s):
            self.calls.append(('power', s))

        def toggle(self, **k):
            self.calls.append(('toggle', k))

    stub = Stub()
    port = 18770 + secrets.randbelow(500)
    link = TabletLink(stub, port=port, host='127.0.0.1', codec=codec, folder=os.path.join(tmp, 'tablet'), log=logs.append).start()
    fails = []

    def check(cond, what):
        print(('ok   ' if cond else 'FAIL ') + what)
        if not cond:
            fails.append(what)

    check(os.stat(link.trust.key).st_mode & 0o777 == 0o600, 'key file is 0600')
    # wrong code
    p = Probe('127.0.0.1', port)
    p.send(dict(t='pair', code='000000' if link.trust.code != '000000' else '111111', device='probe', name='selftest'))
    kind, m = p.recv()
    check(kind == 'json' and m.get('t') == 'error', 'wrong code refused')
    p.close()
    # right code -> token
    p = Probe('127.0.0.1', port, fingerprint=link.trust.fingerprint)
    code = link.trust.code
    p.send(dict(t='pair', code=code, device='probe', name='selftest'))
    kind, m = p.recv()
    check(kind == 'json' and m.get('t') == 'paired' and m.get('token'), 'paired, token issued')
    token = m.get('token')
    check(link.trust.code != code, 'code rotated after use')
    check(token not in open(link.trust.devices_path).read(), 'token not stored in clear')
    check(not any(token in l for l in logs), 'token not logged')
    p.close()
    # hello with the token: video + state + labels + a command
    p = Probe('127.0.0.1', port, fingerprint=link.trust.fingerprint)
    p.send(dict(t='hello', token=token, device='probe', v=PROTO))
    got = collections.defaultdict(list)
    t_end = time.monotonic() + 2.0
    while time.monotonic() < t_end and not got['welcome']:
        kind, m = p.recv()
        got[m['t'] if kind == 'json' else 'video'].append(m)
    check(bool(got['welcome']) and got['welcome'][0]['video']['codec'] == codec, 'welcome with the video format')

    class Src:
        seq, nominal_fps = 0, fps

    src = Src()
    stop = threading.Event()

    def frames():
        yy, xx = np.mgrid[0:1080, 0:1920]
        base = ((xx // 8 + yy // 8) % 256).astype(np.uint8)
        k = 0
        while not stop.is_set():
            k += 1
            src.seq = k
            img = np.dstack([base, np.roll(base, 7 * k, axis=1), np.full_like(base, (k * 5) % 256)])
            link.push(img, time.monotonic(), src)
            time.sleep(1.0 / fps)

    th = threading.Thread(target=frames, daemon=True)
    th.start()
    time.sleep(0.5)
    link.on_result(dict(type='update', seq=3, stacks=[dict(track=1, shown=7, polys=[[[10, 10], [100, 10], [100, 100]]])]))
    p.send(dict(t='cmd', id=1, op='power', args=dict(state='paused')))
    p.send(dict(t='cmd', id=2, op='nope'))
    aus = bytearray()
    t_end = time.monotonic() + seconds
    while time.monotonic() < t_end:
        kind, m = p.recv()
        if kind == 'video':
            got['video'].append(dict(seq=m['seq'], key=m['key'], n=len(m['au'])))
            aus += m['au']
        else:
            got[m['t']].append(m)
    stop.set()
    th.join(2)
    enc = link.enc
    st = link.status()
    p.close()
    time.sleep(0.3)
    link.stop()

    vids = got['video']
    seqs = [v['seq'] for v in vids]
    check(len(vids) >= int(0.8 * fps * seconds), f'video: {len(vids)} AUs in {seconds:g} s (>= 80 % of {fps:g} fps)')
    check(bool(vids) and vids[0]['key'], 'first AU is a keyframe')
    check(seqs == sorted(seqs) and len(set(seqs)) == len(seqs), 'seq strictly increasing')
    check(all(b - a == 1 for a, b in zip(seqs, seqs[1:])), f'seq contiguous (no drops), {seqs[:3]}...{seqs[-2:]}' if seqs else 'seq')
    keys = [v['seq'] for v in vids if v['key']]
    check(len(keys) >= max(1, int(seconds) - 1), f'keyframes about once a second ({len(keys)})')
    path = os.path.join(tmp, f'probe.{CODECS[codec]["fmt"]}')
    with open(path, 'wb') as f:
        f.write(aus)
    info, err = _decode_check(link.ffmpeg, codec, path)
    check(int(info.get('nb_read_frames') or 0) == len(vids) and not err,
          f"stream decodes: {info.get('nb_read_frames')} frames {info.get('width')}x{info.get('height')}{' | ' + err[:200] if err else ''}")
    check(bool(got['state']) and 'resources' not in got['state'][0] and 'tablet' not in got['state'][0]
          and 'code' not in got['state'][0].get('link', {}), 'state: trimmed, no pairing code')
    check(bool(got['labels']) and got['labels'][0]['stacks'][0]['shown'] == 7, 'labels record arrives')
    replies = {r['id']: r for r in got['reply']}
    check(replies.get(1, {}).get('ok') is True and ('power', 'paused') in stub.calls, 'command power -> pipeline')
    check(replies.get(2, {}).get('ok') is False, 'unknown command -> error reply')
    sizes = [v['n'] for v in vids]
    kbps = sum(sizes) * 8 / 1000 / seconds
    print(f'info encoder {st["encoder"]}, {kbps:.0f} kbit/s, key AU {max(sizes) if sizes else 0} B, delta AU median '
          f'{int(np.median([v["n"] for v in vids if not v["key"]])) if len(vids) > 2 else 0} B')
    shutil.rmtree(tmp, ignore_errors=True)
    print('SELFTEST ' + ('PASSED' if not fails else f'FAILED ({len(fails)})'))
    return not fails


def probe_main(a):
    host, port = a.target.rsplit(':', 1)
    p = Probe(host, int(port), fingerprint=a.fingerprint)
    print(f'certificate SHA-256 {p.fingerprint}')
    if a.code:
        p.send(dict(t='pair', code=a.code, device='probe', name=a.name))
    else:
        token = a.token or os.environ.get('HOLOMED_TABLET_TOKEN', '')
        if not token and a.token_file and os.path.isfile(a.token_file):
            token = open(a.token_file).read().strip()
        p.send(dict(t='hello', token=token, device='probe', v=PROTO))
    out = open(a.save, 'wb') if a.save else None
    dump = open(a.dump, 'w') if a.dump else None
    n, t0, counts = 0, time.monotonic(), collections.Counter()
    while time.monotonic() - t0 < a.seconds:
        kind, m = p.recv()
        if kind == 'video':
            n += 1
            if out:
                out.write(m['au'])
        else:
            counts[m['t']] += 1
            if dump and m['t'] != 'paired':
                dump.write(json.dumps(dict(m, rx=round(time.time(), 3))) + '\n')
            if m['t'] == 'paired':
                if a.token_file:
                    fd = os.open(a.token_file, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    with os.fdopen(fd, 'w') as f:
                        f.write(m['token'])
                print('paired' + (f'; token saved to {a.token_file} (0600)' if a.token_file else '; token not kept (no --token-file)'))
            elif m['t'] in ('error', 'welcome'):
                print(m)
    print(f'{n} video AUs ({n / a.seconds:.1f}/s), messages {dict(counts)}')
    p.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('selftest')
    s.add_argument('--seconds', type=float, default=6.0)
    s.add_argument('--codec', default='h264', choices=list(CODECS))
    s.add_argument('--passthrough', metavar='CLIP', help='test passthrough with a recorded camera file (HEVC) instead')
    s = sub.add_parser('probe')
    s.add_argument('target', help='HOST:PORT')
    s.add_argument('--code')
    s.add_argument('--token')
    s.add_argument('--token-file', help='where to keep the token after pairing (0600), and read it from for hello')
    s.add_argument('--fingerprint')
    s.add_argument('--name', default='probe')
    s.add_argument('--seconds', type=float, default=10.0)
    s.add_argument('--save', help='write the video access units to this file (Annex-B)')
    s.add_argument('--dump', help='write the JSON messages to this file (jsonl)')
    a = ap.parse_args()
    if a.cmd == 'selftest':
        sys.exit(0 if (selftest_passthrough(a.passthrough, min(a.seconds, 5.0)) if a.passthrough else selftest(a.seconds, a.codec)) else 1)
    probe_main(a)
