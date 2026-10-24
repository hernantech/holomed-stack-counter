"""relay.py - "Forward to clients": pull each camera once and serve it to any number of readers.

The Mac <-> AGX tunnel carries about 12 Mbit/s and one 4K camera stream is about 6.7, so two processes each opening cam102
(this app and the tablet server, say) saturate it. With the relay on, a bundled mediamtx (MIT, one Go binary, RTSP server)
pulls each camera through the app's own SSH forward *on demand* (only while someone reads, closed 10 s after the last reader
leaves) and serves it on

    rtsp://<user>:<password>@<bind host>:<port>/cam102        4K HEVC main stream (/media/live/1/1): what counting uses
    rtsp://<user>:<password>@<bind host>:<port>/cam102_sub    704x576 sub-stream (/media/live/1/2): small previews only
    ... cam129, cam129_sub

and the app reads its own camera through it too, so the tunnel carries one session per camera whatever the number of readers.
Clients (another app on this Mac, the tablet server, VLC, a machine on Tailscale) authenticate with a generated user /
password kept in ~/.config/holomed/relay_auth (chmod 600; never in the repo, never logged); the camera's own login stays in
the mediamtx config file (chmod 600) and is never given to clients. Bind: localhost (default), the Tailscale IP, or all
interfaces (a warning: anyone on the LAN who knows the password can read).

The binary: $GUI_MEDIAMTX, else Contents/Resources/bin/mediamtx in the packaged app (build_app.sh downloads the pinned release),
else `mediamtx` on the PATH or /opt/homebrew/bin. Robustness: a pid file, so a relay left behind by a kill -9 is stopped at
the next start; a busy port is reported (an explicit --relay-port) or skipped (the default scans ten ports); readers are
counted through mediamtx's API on localhost; a dropped camera or tunnel is re-pulled when a reader asks again (the app's
own reader restarts after a stall, which re-asks).
"""
import json
import os
import re
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DEPLOYMENT = os.path.dirname(os.path.dirname(HERE))                 # the code root (Contents/Resources/app in the bundle)
CONFIG_DIR = os.path.expanduser('~/.config/holomed/relay')
AUTH_FILE = os.path.expanduser('~/.config/holomed/relay_auth')
DEFAULT_PORT = 8560
BINDS = ('localhost', 'tailscale', 'all')
VERSION = '1.21.2'                                                  # the bundled mediamtx (mac/packaging/build_app.sh)
SUB = {'': '/media/live/1/1', '_sub': '/media/live/1/2'}            # path suffix -> the camera's stream
CLOSE_AFTER_S = 10


def find_binary():
    """The mediamtx to run, or None."""
    cands = [os.environ.get('GUI_MEDIAMTX', ''), os.path.join(os.path.dirname(DEPLOYMENT), 'bin', 'mediamtx'),
             shutil.which('mediamtx') or '', '/opt/homebrew/bin/mediamtx', '/usr/local/bin/mediamtx']
    for c in cands:
        if c and os.path.isfile(c) and os.access(c, os.X_OK):
            return c
    return None


def binary_version(path):
    try:
        return subprocess.run([path, '--version'], capture_output=True, text=True, timeout=10).stdout.strip() or '?'
    except Exception as e:
        return f'? ({e!r})'


def read_auth(create=True):
    """(user, password) for clients, from ~/.config/holomed/relay_auth (one line user:password). Created with a random
    password on first use (chmod 600)."""
    try:
        with open(AUTH_FILE) as fh:
            u, _, p = fh.read().strip().partition(':')
            if u and p:
                return u, p
    except OSError:
        pass
    if not create:
        return None, None
    u, p = 'holomed', secrets.token_urlsafe(18)
    os.makedirs(os.path.dirname(AUTH_FILE), mode=0o700, exist_ok=True)
    fd = os.open(AUTH_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as fh:
        fh.write(f'{u}:{p}\n')
    return u, p


def tailscale_ip():
    """This Mac's Tailscale IPv4 (100.64.0.0/10), from the tailscale CLI or the interfaces; None without one."""
    for exe in (shutil.which('tailscale'), '/Applications/Tailscale.app/Contents/MacOS/Tailscale'):
        if exe and os.path.isfile(exe):
            try:
                out = subprocess.run([exe, 'ip', '-4'], capture_output=True, text=True, timeout=5).stdout.strip().split()
                if out and _is_cgnat(out[0]):
                    return out[0]
            except Exception:
                pass
    try:
        out = subprocess.run(['ifconfig'], capture_output=True, text=True, timeout=5).stdout
        for ip in re.findall(r'inet (100\.\d+\.\d+\.\d+)', out):
            if _is_cgnat(ip):
                return ip
    except Exception:
        pass
    return None


def _is_cgnat(ip):
    try:
        a, b = (int(x) for x in ip.split('.')[:2])
        return a == 100 and 64 <= b <= 127
    except ValueError:
        return False


def lan_ip():
    """The address this Mac would use to reach the LAN (no packet is sent)."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('192.0.2.1', 9))                                 # TEST-NET: just picks the route
        return s.getsockname()[0]
    except OSError:
        return socket.gethostbyname(socket.gethostname())
    finally:
        s.close()


def port_free(host, port):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind((host if host != '0.0.0.0' else '', port))
        return True
    except OSError:
        return False
    finally:
        s.close()


def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (OSError, ValueError):
        return False


def _cmdline(pid):
    try:
        return subprocess.run(['ps', '-o', 'command=', '-p', str(pid)], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ''


class Relay:
    """One mediamtx child. start() / stop() block for a few seconds (call them off the UI thread); status() is cheap and
    polls the readers through the API at most every 2 s."""

    def __init__(self, cams, cam_url, bind='localhost', port=None, log=print, ensure_tunnel=None, binary=None, config_dir=CONFIG_DIR,
                 on_down=None):
        """cams: name -> (ip, forward port, description) (sources.CAMS). cam_url(cam, stream) -> the camera's RTSP url through
        the app's forward, credentials included (sources.cam_rtsp_url), kept out of this module's logs. on_down(error) is
        called (on its own thread) when a running mediamtx exits by itself."""
        self.cams, self.cam_url, self.log, self.ensure_tunnel, self.on_down = dict(cams), cam_url, log, ensure_tunnel, on_down
        self.bind, self.port_wanted = bind if bind in BINDS else 'localhost', port
        self.started_with = None                                    # (bind, port_wanted) the running instance was started with
        self.binary = binary or find_binary()
        self.dir = config_dir
        self.cfg = os.path.join(self.dir, 'mediamtx.yml')
        self.pid_file = os.path.join(self.dir, 'mediamtx.pid')
        self.log_file = os.path.join(self.dir, 'mediamtx.log')
        self.proc, self.on, self.pending, self.error, self.warning = None, False, None, None, None
        self.bind_ip, self.port, self.api_port, self.started_at = None, None, None, None
        self.user, self.password = None, None
        self._api_auth = None
        self._paths, self._poll_t, self._lock = {}, 0.0, threading.Lock()

    # ---------------------------------------------------------------- urls
    def paths(self):
        return [f'{cam}{suffix}' for cam in self.cams for suffix in SUB]

    def host_for_clients(self):
        if self.bind_ip in (None, '0.0.0.0'):
            return lan_ip()
        return self.bind_ip

    def local_host(self):
        """What a reader on this Mac (the app itself) connects to."""
        return '127.0.0.1' if self.bind_ip in (None, '0.0.0.0', '127.0.0.1') else self.bind_ip

    def client_url(self, path, host=None, auth=True):
        if not self.on or self.port is None:
            return None
        cred = f'{self.user}:{self.password}@' if auth and self.user else ''
        return f'rtsp://{cred}{host or self.host_for_clients()}:{self.port}/{path}'

    def local_url(self, cam, sub=False):
        """The url the app's own reader uses for `cam` while the relay is on (None when off)."""
        return self.client_url(cam + ('_sub' if sub else ''), host=self.local_host())

    # ---------------------------------------------------------------- config
    def _config(self):
        y = lambda s: json.dumps(str(s))                                 # a JSON string is valid YAML
        lines = ['# written by the stack counter app (mac/gui/relay.py); holds the camera login: keep it private',
                 'logLevel: info', 'logDestinations: [stdout]', 'readTimeout: 10s', 'writeTimeout: 10s', 'writeQueueSize: 1024',
                 'authMethod: internal', 'authInternalUsers:',
                 f'  - user: {y(self.user)}', f'    pass: {y(self.password)}', '    ips: []', '    permissions:', '      - action: read',
                 '        path: ~^cam',
                 f'  - user: {y(self._api_auth[0])}', f'    pass: {y(self._api_auth[1])}', "    ips: ['127.0.0.1', '::1']",
                 '    permissions:', '      - action: api',
                 'api: yes', f'apiAddress: 127.0.0.1:{self.api_port}', 'metrics: no', 'pprof: no', 'playback: no',
                 'rtsp: yes', 'rtspTransports: [tcp]', 'rtspEncryption: "no"', f'rtspAddress: {self.bind_ip}:{self.port}',
                 # nothing else listens: mediamtx 1.21 would otherwise open RTMP 1935, HLS 8888, WebRTC 8889, SRT 8890, MoQ 8892/8893
                 'rtmp: no', 'hls: no', 'webrtc: no', 'srt: no', 'moq: no',
                 'pathDefaults:', '  sourceOnDemand: yes', '  sourceOnDemandStartTimeout: 15s', f'  sourceOnDemandCloseAfter: {CLOSE_AFTER_S}s',
                 '  rtspTransport: tcp',
                 'paths:']
        for cam in self.cams:
            for suffix, stream in SUB.items():
                lines += [f'  {cam}{suffix}:', f'    source: {y(self.cam_url(cam, stream))}']
        return '\n'.join(lines) + '\n'

    # ---------------------------------------------------------------- lifecycle
    def _kill_stale(self):
        """A relay left behind (kill -9 of the app): stop it if it is ours (our config file on its command line)."""
        try:
            pid = int(open(self.pid_file).read().strip())
        except (OSError, ValueError):
            return
        if _pid_alive(pid) and self.cfg in _cmdline(pid):
            self.log(f'relay: stopping a relay left behind (pid {pid})')
            try:
                os.kill(pid, 15)
                for _ in range(30):
                    if not _pid_alive(pid):
                        break
                    time.sleep(0.1)
                else:
                    os.kill(pid, 9)
            except OSError:
                pass
        try:
            os.remove(self.pid_file)
        except OSError:
            pass

    def start(self, bind=None, port=None, keep_pending=False):
        """Start mediamtx (blocks up to ~15 s: tunnel check, process start, API up). Returns the status; error set on failure.
        keep_pending: the caller has more to do (the app re-points its camera at the relay) and clears `pending` itself, so a
        poll never sees "on" before the app actually reads through it."""
        with self._lock:
            if self.on:
                return self.status()
            self.pending, self.error, self.warning = 'starting', None, None
            try:
                self._start(bind, port)
            except Exception as e:
                self.error = str(e)[:300]
                self.log(f'relay: {self.error}')
                self._stop_proc()
            if not keep_pending:
                self.pending = None
            return self.status()

    def _start(self, bind, port):
        if bind is not None:
            if bind not in BINDS:
                raise ValueError(f'bind {bind!r}: one of {", ".join(BINDS)}')
            self.bind = bind
        if port is not None:
            self.port_wanted = int(port) or None
        if not self.binary:
            raise RuntimeError('mediamtx not found: brew install mediamtx, or use the packaged app (it bundles it)')
        os.makedirs(self.dir, mode=0o700, exist_ok=True)
        self._kill_stale()
        if self.bind == 'localhost':
            self.bind_ip = '127.0.0.1'
        elif self.bind == 'tailscale':
            self.bind_ip = tailscale_ip()
            if not self.bind_ip:
                raise RuntimeError('no Tailscale address on this Mac (is Tailscale running?)')
        else:
            self.bind_ip = '0.0.0.0'
            self.warning = 'listening on every interface: anyone on the network who knows the password can read the cameras'
        want = self.port_wanted or DEFAULT_PORT
        if self.port_wanted:                                            # an explicit port: busy is an error
            if not port_free(self.bind_ip, want):
                raise RuntimeError(f'port {want} is in use (another relay or app?); pick another --relay-port')
            self.port = want
        else:
            self.port = next((p for p in range(want, want + 10) if port_free(self.bind_ip, p)), None)
            if self.port is None:
                raise RuntimeError(f'no free port in {want}-{want + 9}')
            if self.port != want:
                self.warning = f'port {want} was busy, using {self.port}' + (f'; {self.warning}' if self.warning else '')
        self.api_port = next((p for p in range(self.port + 1000, self.port + 1010) if port_free('127.0.0.1', p)), None)
        if self.api_port is None:
            raise RuntimeError('no free port for the relay API')
        self.user, self.password = read_auth()
        self._api_auth = ('api', secrets.token_urlsafe(12))
        if self.ensure_tunnel:                                          # the forwards the sources will need, before a client asks
            for cam in self.cams:
                try:
                    self.ensure_tunnel(cam)
                except Exception as e:
                    self.log(f'relay: forward for {cam} not ready ({e}); it will be retried when the app opens that camera')
        fd = os.open(self.cfg, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as fh:
            fh.write(self._config())
        logfh = open(self.log_file, 'w')
        self.proc = subprocess.Popen([self.binary, self.cfg], stdout=logfh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=self.dir)
        logfh.close()
        with open(self.pid_file, 'w') as fh:
            fh.write(str(self.proc.pid))
        t0 = time.monotonic()
        while time.monotonic() - t0 < 8.0:
            if self.proc.poll() is not None:
                raise RuntimeError(f'mediamtx exited with {self.proc.returncode}: {self._log_tail()}')
            if self._api('paths/list') is not None:
                break
            time.sleep(0.2)
        else:
            raise RuntimeError(f'mediamtx did not answer on its API: {self._log_tail()}')
        self.on, self.started_at, self.started_with = True, time.time(), (self.bind, self.port_wanted)
        threading.Thread(target=self._poller, args=(self.proc,), daemon=True).start()
        self.log(f'relay: mediamtx {binary_version(self.binary)} on rtsp://{self.bind_ip}:{self.port}/ (paths {", ".join(self.paths())}; '
                 f'{len(self.cams)} camera sources on demand) in {time.monotonic() - t0:.1f} s' + (f'; {self.warning}' if self.warning else ''))

    def _poller(self, proc):
        """Background: the readers per path from the API every 2 s (status() must never block the UI thread)."""
        while self.on and self.proc is proc:
            self._refresh(proc)
            time.sleep(2.0)

    def _log_tail(self, n=3):
        try:
            lines = open(self.log_file, errors='replace').read().splitlines()
            return ' | '.join(l.split('] ', 1)[-1] for l in lines[-n:])[-300:]
        except OSError:
            return ''

    def _stop_proc(self):
        p = self.proc
        if p is not None and p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=3)
        self.proc = None
        try:
            os.remove(self.pid_file)
        except OSError:
            pass

    def stop(self, keep_pending=False):
        with self._lock:
            if not self.on and self.proc is None:
                return self.status()
            if not keep_pending:
                self.pending = 'stopping'
            self._stop_proc()
            self.on, self._paths, self.started_with = False, {}, None
            if not keep_pending:
                self.pending = None
            self.log('relay: stopped')
            return self.status()

    # ---------------------------------------------------------------- the API (localhost)
    def _api(self, what, timeout=1.5):
        if self.api_port is None or self._api_auth is None:
            return None
        try:
            req = urllib.request.Request(f'http://127.0.0.1:{self.api_port}/v3/{what}')
            import base64
            req.add_header('Authorization', 'Basic ' + base64.b64encode(f'{self._api_auth[0]}:{self._api_auth[1]}'.encode()).decode())
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception:
            return None

    def _refresh(self, proc):
        r = self._api('paths/list')
        if r is None:
            if proc.poll() is not None and self.proc is proc:
                self.on, self.error, self._paths = False, f'mediamtx exited with {proc.returncode}: {self._log_tail()}', {}
                self.log(f'relay: {self.error}')
                try:
                    os.remove(self.pid_file)
                except OSError:
                    pass
                if self.on_down:
                    threading.Thread(target=self.on_down, args=(self.error,), daemon=True).start()
            return
        self._paths = {p['name']: dict(readers=len(p.get('readers') or []), ready=bool(p.get('ready')),
                                      bytes_in=p.get('bytesReceived'), bytes_out=p.get('bytesSent'), source=(p.get('source') or {}).get('type'))
                       for p in r.get('items', [])}
        self._poll_t = time.monotonic()

    def poll(self):
        """Per path: readers connected, ready (pulling from the camera), bytes; what the poller thread saw last (<= 2 s old)."""
        return self._paths if self.on else {}

    def status(self):
        live = self.poll()
        host = self.host_for_clients() if self.on else None
        return dict(on=self.on, pending=self.pending, error=self.error, warning=self.warning, bind=self.bind, bind_ip=self.bind_ip,
                    port=self.port, host=host, binary=self.binary, available=bool(self.binary), user=self.user,
                    auth_file=AUTH_FILE, config=self.cfg, pid=self.proc.pid if self.proc else None,
                    since_s=round(time.time() - self.started_at, 1) if self.started_at and self.on else None,
                    paths=[dict(name=p, url=self.client_url(p), readers=live.get(p, {}).get('readers', 0), ready=live.get(p, {}).get('ready', False),
                                bytes_in=live.get(p, {}).get('bytes_in'), sub=p.endswith('_sub')) for p in self.paths()],
                    readers=sum(v.get('readers', 0) for v in live.values()))


def selfcheck(log=print, timeout=20):
    """Start a relay with no cameras on a free localhost port, check its API answers, stop it. For --selftest: returns a line."""
    b = find_binary()
    if not b:
        return 'relay: mediamtx not found (the option is unavailable; brew install mediamtx)'
    import tempfile
    d = tempfile.mkdtemp(prefix='holomed_relay_selftest_')
    r = Relay({}, lambda cam, stream: '', bind='localhost', port=None, log=log, config_dir=d)
    t0 = time.monotonic()
    st = r.start()
    ok = st['on'] and st['port'] and r._api('paths/list') is not None
    r.stop()
    shutil.rmtree(d, ignore_errors=True)
    return (f"relay: mediamtx {binary_version(b)} started on 127.0.0.1:{st['port']}, API ok, stopped, {time.monotonic() - t0:.1f} s" if ok
            else f"relay: FAILED: {st['error']}")
