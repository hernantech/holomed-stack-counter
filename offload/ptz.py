"""Circle mode, Thor side: ONVIF PTZ for the 20x camera with hard limits, and a simulated camera for development.

The H100's servo (offload.ptz_servo) closes the loop from the video and sends `ptz` commands over the worker link
({do: velocity|stop|back, pan, tilt, zoom, ttl_ms}). This module turns them into ONVIF SOAP calls, nothing else:

* The camera URL comes only from the portal flag `--ptz FEED=URL[,profile=TOKEN][,home_preset=N][,hold_s=N][,invert=...][,split=0|1][,zoom_min=F][,zoom_max=F]`,
  never from a message. Only feed ptz20x can be configured; a URL on the 5x camera's address is refused.
* No preset is ever written: `back` is a GotoPreset of the camera's own home preset (the full-tray view, preset 1).
* Auto return: when a move ends (Stop) while the camera is away from home, this module sends GotoPreset home itself
  after hold_s seconds (default 90, under the camera's own 120 s idle return). The camera has no position feedback, so
  our own timer firing first is what tells the H100 when the view changed and when counts may resume. A new move cancels
  the timer; the next Stop starts it again. While ptz.lock exists it waits (that is a move too).
* Kill switch: while `<state dir>/ptz.lock` exists every move is refused (stop is always allowed).
* Limits: pan and tilt capped at 0.3 and zoom at `zoom_max` (default 0.2: the camera's autofocus keeps up with a slow zoom and
  blurs badly with a fast one), at most 10 commands a second, a move session of at most 30 s and then a forced Stop. A non-zero
  zoom below `zoom_min` (default 0.1) is raised to `zoom_min`: the zoom motor does not start below a minimum, and a servo that
  asks for 0.03 should get a slow zoom, not a stall.
* `split=1` (the default): a ContinuousMove never carries PanTilt and Zoom together. The 20x camera takes one action per command
  and ignores Zoom when PanTilt is in the same one (probed), so the H100 servo works in phases (centre, then zoom) and this
  module enforces it: PanTilt-only or Zoom-only elements on the wire, and when a command asks for both, pan/tilt wins unless
  it is tiny (centre first, then zoom). `split=0` sends all three together, as an ONVIF-conformant camera would take them.
* Every move is a ContinuousMove with Timeout = ttl_ms (at most 2 s; the H100 servo asks for 1.2 s), so the camera stops itself
  if anything dies. The sender keeps the newest velocity and sends it to the camera when it changed meaningfully or half the
  ttl has passed (and at most twice a second: a motor call on this camera takes about 0.4 s); the H100 may send 4 a second.
  A watchdog sends a Stop in case the camera ignores Timeout, but only once the servo has gone silent AND the camera's own
  timeout has certainly run out, counted from when the last ContinuousMove was finished on the camera (not from when it
  arrived here, which a slow call or a busy link would make too early: a Stop in mid-move holds the camera for another 0.4 s).
  When the worker link drops, a Stop is sent at once.
* The camera connection is kept alive (one http.client connection, reopened on error) and every SOAP call is logged with its
  velocities and how long it took.
* `invert=pan+tilt+zoom` on the flag flips those axes on the wire, for a camera mounted or wired the other way round: the
  servo always speaks ONVIF signs (+pan right, +tilt up, +zoom in) and never needs to know.

`--ptz-dry-run` logs the exact SOAP and sends nothing. `--ptz-sim IMAGE` (SimPtzSource below) replaces the ptz20x camera by
frames cropped from a large still, moved by the same commands: always dry-run for SOAP, so no camera is ever contacted.
Standard library only, except the simulator (OpenCV, NumPy), imported when it is used.
"""
import collections
import http.client
import json
import math
import os
from pathlib import Path
import re
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET

from . import protocol as P

MAX_SPEED = .3
MAX_RATE_HZ = 10
MAX_SESSION_S = 30.
SOAP_TIMEOUT_S = 1.5
WATCHDOG_MARGIN_S = .3          # after the camera's own timeout (ttl) has run out, counted from the end of the last ContinuousMove
MIN_MOVE_INTERVAL_S = .5        # at most 2 ContinuousMoves a second to the camera: each is a motor call of about 0.4 s
RESEND_FRACTION = .5            # an unchanged velocity is sent again when this fraction of its ttl has passed
CHANGED_BY = .02                # a velocity differs "meaningfully" when an axis moved by this much (or went to or from zero)
HOME_RETRY_S = 10.
HOME_AGE_REPORT_S = 60.
DEFAULT_ZOOM_MIN, DEFAULT_ZOOM_MAX = .1, .2
SPLIT_PAN_TILT_MIN = .03        # split=1 and both asked for: pan/tilt wins unless it is below this (then zoom)
DEFAULT_HOME_PRESET = 1
DEFAULT_HOLD_S = 90
HOLD_RANGE_S = (3, 3600)
FORBIDDEN_HOSTS = ('192.168.1.102',)         # the 5x camera: never moved
AXES = ('pan', 'tilt', 'zoom')
TOKEN = re.compile(r'[A-Za-z0-9_.-]{1,64}')
NS = ('xmlns:s="http://www.w3.org/2003/05/soap-envelope" xmlns:tptz="http://www.onvif.org/ver20/ptz/wsdl" '
      'xmlns:tt="http://www.onvif.org/ver10/schema"')


def log(message):
    now = time.time()
    print(time.strftime('%H:%M:%S', time.localtime(now)) + ('%.3f' % (now % 1))[1:] + ' ptz ' + message, flush=True)


def parse_spec(text):
    """`FEED=URL[,profile=TOKEN][,home_preset=N][,hold_s=N][,invert=pan+tilt+zoom][,split=0|1][,zoom_min=F][,zoom_max=F]` ->
    dict(feed, url, profile, home_preset, hold_s, invert, split, zoom_min, zoom_max)."""
    feed, sep, rest = text.partition('=')
    if not sep or feed not in P.PTZ_FEEDS:
        raise ValueError('--ptz requires ptz20x=URL: only the 20x camera can be moved')
    parts = rest.split(',')
    url, options = parts[0], {}
    for part in parts[1:]:
        key, sep, value = part.partition('=')
        if not sep or key not in ('profile', 'home_preset', 'hold_s', 'invert', 'split', 'zoom_min', 'zoom_max') or key in options:
            raise ValueError('--ptz options are profile=TOKEN, home_preset=N, hold_s=N, invert=pan+tilt+zoom, split=0|1, zoom_min=F and zoom_max=F')
        options[key] = value
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != 'http' or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError('--ptz URL must be http://HOST[:PORT]/PATH without credentials')
    if parsed.hostname in FORBIDDEN_HOSTS:
        raise ValueError('--ptz: the 5x camera is never moved')
    profile = options.get('profile', '0001')
    if not TOKEN.fullmatch(profile):
        raise ValueError('--ptz profile must be a short token')
    preset = options.get('home_preset', str(DEFAULT_HOME_PRESET))
    if not preset.isdigit() or not 1 <= int(preset) <= 255:
        raise ValueError('--ptz home_preset must be 1 to 255')
    hold = options.get('hold_s', str(DEFAULT_HOLD_S))
    if not hold.isdigit() or not HOLD_RANGE_S[0] <= int(hold) <= HOLD_RANGE_S[1]:
        raise ValueError('--ptz hold_s must be %d to %d' % HOLD_RANGE_S)
    invert = tuple(a for a in options.get('invert', '').split('+') if a)
    if any(a not in AXES for a in invert):
        raise ValueError('--ptz invert is a list of pan, tilt, zoom joined with +')
    if options.get('split', '1') not in ('0', '1'):
        raise ValueError('--ptz split must be 0 or 1')
    try:
        zoom_min, zoom_max = float(options.get('zoom_min', DEFAULT_ZOOM_MIN)), float(options.get('zoom_max', DEFAULT_ZOOM_MAX))
    except ValueError:
        raise ValueError('--ptz zoom_min and zoom_max are numbers') from None
    if not 0 <= zoom_min <= zoom_max <= MAX_SPEED or zoom_max <= 0:
        raise ValueError('--ptz needs 0 <= zoom_min <= zoom_max <= %s' % MAX_SPEED)
    return dict(feed=feed, url=url, profile=profile, home_preset=str(int(preset)), hold_s=int(hold), invert=invert,
                split=options.get('split', '1') == '1', zoom_min=zoom_min, zoom_max=zoom_max)


def _fault(body):
    try:
        root = ET.fromstring(body)
    except ET.ParseError:
        return None
    for node in root.iter():
        if node.tag.split('}')[-1] == 'Fault':
            texts = [n.text for n in node.iter() if n.tag.split('}')[-1] in ('Text', 'faultstring') and n.text]
            return (texts[0] if texts else 'SOAP fault')[:200]
    return None


class OnvifBackend:
    """The three ONVIF PTZ calls this feature needs, as plain SOAP 1.2 over one kept-alive http.client connection (no dependency, no proxy)."""
    dry_run = False

    def __init__(self, url, profile, dry_run=False):
        self.url, self.profile, self.dry_run = url, profile, bool(dry_run)
        parsed = urllib.parse.urlsplit(url)
        self.host, self.port = parsed.hostname, parsed.port or 80
        self.path = (parsed.path or '/') + ('?' + parsed.query if parsed.query else '')
        self.conn = None                              # the open connection; only the controller's io_lock user touches it

    def _drop(self):
        conn, self.conn = self.conn, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    def _roundtrip(self, xml, operation):
        """POST on the open connection, opening one when there is none. A kept-alive connection the camera closed meanwhile is
        reopened and the call made once more (every call here is safe to repeat); any other failure drops the connection."""
        headers = {'Content-Type': 'application/soap+xml; charset=utf-8; action="http://www.onvif.org/ver20/ptz/wsdl/' + operation + '"',
                   'Connection': 'keep-alive'}
        for attempt in (0, 1):
            reused = self.conn is not None
            if self.conn is None:
                self.conn = http.client.HTTPConnection(self.host, self.port, timeout=SOAP_TIMEOUT_S)
            try:
                self.conn.request('POST', self.path, body=xml.encode(), headers=headers)
                response = self.conn.getresponse()
                body = response.read(65536)
                if response.will_close or not response.isclosed():
                    self._drop()
                return response.status, body
            except (http.client.HTTPException, OSError) as exc:
                self._drop()
                if reused and attempt == 0 and not isinstance(exc, TimeoutError) and (
                        isinstance(exc, (http.client.CannotSendRequest, http.client.BadStatusLine)) or isinstance(exc, OSError)):
                    continue                # a dead kept-alive connection (reset, broken pipe, closed): not a slow camera
                raise

    def _delay(self):
        """Hook: the simulator makes its calls slow here."""

    def _post(self, operation, inner, note=''):
        xml = ('<?xml version="1.0" encoding="utf-8"?><s:Envelope ' + NS + '><s:Body><tptz:' + operation + '>' + inner +
               '</tptz:' + operation + '></s:Body></s:Envelope>')
        started = time.monotonic()
        if self.dry_run:
            self._delay()
            log('DRY-RUN (not sent) ' + operation + ' ' + xml + (' [' + note + ']' if note else '') +
                ' (%.3f s)' % (time.monotonic() - started))
            return
        try:
            status, body = self._roundtrip(xml, operation)
        except (http.client.HTTPException, OSError) as exc:
            log('SOAP ' + operation + (' ' + note if note else '') + ' failed: ' + type(exc).__name__ + ' (%.3f s)' % (time.monotonic() - started))
            raise ValueError('the camera did not answer') from None
        fault = _fault(body)
        log('SOAP ' + operation + (' ' + note if note else '') + ' -> HTTP ' + str(status) + (' fault: ' + fault if fault else '') +
            ' (%.3f s)' % (time.monotonic() - started))
        if status != 200 or fault:
            raise ValueError('the camera refused ' + operation + (': ' + fault if fault else ' (HTTP ' + str(status) + ')'))

    def continuous_move(self, pan, tilt, zoom, timeout_s, split=False):
        """split: send only the elements that move (PanTilt unless pan and tilt are both 0, Zoom unless zoom is 0), never both."""
        if split and (pan or tilt) and zoom:
            raise ValueError('split: pan/tilt and zoom in one ContinuousMove')       # the controller never asks for it
        send_pt = not split or bool(pan or tilt) or not zoom
        send_zoom = not split or bool(zoom)
        velocity = (('<tt:PanTilt x="%.4f" y="%.4f"/>' % (pan, tilt)) if send_pt else '') + (('<tt:Zoom x="%.4f"/>' % zoom) if send_zoom else '')
        note = 'pan=%s tilt=%s zoom=%s timeout=%.2fs' % ('%.3f' % pan if send_pt else '-', '%.3f' % tilt if send_pt else '-',
                                                        '%.3f' % zoom if send_zoom else '-', timeout_s)
        self._post('ContinuousMove', '<tptz:ProfileToken>' + self.profile + '</tptz:ProfileToken><tptz:Velocity>' + velocity +
                   '</tptz:Velocity><tptz:Timeout>PT%.3fS</tptz:Timeout>' % timeout_s, note)

    def stop(self):
        self._post('Stop', '<tptz:ProfileToken>' + self.profile + '</tptz:ProfileToken>'
                   '<tptz:PanTilt>true</tptz:PanTilt><tptz:Zoom>true</tptz:Zoom>')

    def goto_preset(self, token):
        self._post('GotoPreset', '<tptz:ProfileToken>' + self.profile + '</tptz:ProfileToken><tptz:PresetToken>' + token +
                   '</tptz:PresetToken>', 'preset=' + token)

    def close(self):
        self._drop()


class PtzController:
    """One camera: the limits, the kill switch and the auto return around a backend. Safe to call from any thread."""

    def __init__(self, spec, backend, state_dir, mode='live'):
        self.feed, self.backend, self.mode = spec['feed'], backend, mode
        self.home = spec['home_preset']
        self.hold_s = spec['hold_s']
        self.invert = tuple(spec.get('invert', ()))
        self.split = bool(spec.get('split', True))
        self.zoom_min, self.zoom_max = float(spec.get('zoom_min', DEFAULT_ZOOM_MIN)), float(spec.get('zoom_max', DEFAULT_ZOOM_MAX))
        self.split_logged = 0.
        self.state_dir = Path(state_dir)
        self.lock = threading.RLock()
        self.io_lock = threading.Lock()               # one SOAP call at a time; stop waits for the one in flight
        self.cv = threading.Condition(self.lock)
        self.want, self.epoch = None, 0               # the servo's newest velocity (epoch, pan, tilt, zoom, ttl_s, received), dropped by a stop
        self.cam = None                               # the last ContinuousMove that reached the camera (pan, tilt, zoom, started)
        self.last_move = 0.                           # when the last ContinuousMove was started
        self.deadline = None                          # when that move's own timeout has certainly run out, plus the margin (None: not moving)
        self.session_start = None
        self.away = self._load_away()                 # the camera is (or may be) off its home view because of us
        self.return_at = time.monotonic() + self.hold_s if self.away else None    # a restart while away: home after hold_s
        self.home_sent = None                         # when the last GotoPreset went out
        self.error = None
        self.sent = collections.deque(maxlen=MAX_RATE_HZ)
        self.stopped = False
        self.notify = lambda: None                    # called (no lock held) when away / the return timer changes
        self.thread = threading.Thread(target=self._run, daemon=True, name='ptz-' + self.feed)
        self.thread.start()

    # ---- state
    @property
    def lock_path(self):
        return self.state_dir / 'ptz.lock'

    @property
    def away_path(self):
        return self.state_dir / ('ptz_%s.json' % self.feed)

    def locked(self):
        return self.lock_path.exists()

    def _load_away(self):
        try:
            return bool(json.loads(self.away_path.read_text()).get('away'))
        except (OSError, ValueError, AttributeError):
            return False

    def _store_away(self, away):
        try:
            if away:
                self.away_path.parent.mkdir(parents=True, exist_ok=True)
                self.away_path.write_text(json.dumps(dict(away=True, since=time.time())))
            else:
                self.away_path.unlink(missing_ok=True)
        except OSError as exc:
            log('cannot write ' + str(self.away_path) + ': ' + type(exc).__name__)

    def status(self):
        now = time.monotonic()
        with self.lock:
            status = dict(enabled=True, away=self.away, moving=self.want is not None or self.deadline is not None, locked=self.locked(),
                          error=self.error, mode=self.mode, home_preset=int(self.home), hold_s=self.hold_s,
                          split=self.split, zoom_min=self.zoom_min, zoom_max=self.zoom_max)
            if self.away and self.return_at is not None and self.deadline is None:
                status['return_in_s'] = max(0, int(self.return_at - now + .999))
            if self.home_sent is not None and now - self.home_sent < HOME_AGE_REPORT_S:
                status['home_age_s'] = round(now - self.home_sent, 1)
            return status

    # ---- commands (the worker link; offload.portal.PortalController.command)
    def command(self, args):
        P.validate_ptz_command(self.feed, args)
        do = args['do']
        if do == 'stop':
            self.stop('stop command')
            return dict(message='stopped')
        if self.locked():
            self.stop('locked')
            raise ValueError('PTZ is locked (ptz.lock)')
        self._rate_limit()
        if do == 'back':
            return self._back()
        return self._velocity(args)

    def _rate_limit(self):
        now = time.monotonic()
        with self.lock:
            if len(self.sent) == MAX_RATE_HZ and now - self.sent[0] < 1.:
                raise ValueError('too many PTZ commands (at most %d a second)' % MAX_RATE_HZ)
            self.sent.append(now)

    def _call(self, fn, *args):
        with self.io_lock:
            try:
                fn(*args)
            except ValueError as exc:
                with self.lock:
                    self.error = str(exc)[:200]
                raise
            else:
                with self.lock:
                    self.error = None

    def _go_home(self, why):
        """GotoPreset home: the one way back (the tablet's Back and the auto return). Ends the away state."""
        with self.lock:
            self.epoch += 1
            self.want = self.cam = self.deadline = self.session_start = None
        log('going home, preset %s (%s)' % (self.home, why))
        self._call(self.backend.goto_preset, self.home)
        with self.lock:
            self.away, self.return_at, self.home_sent = False, None, time.monotonic()
        self._store_away(False)
        self.notify()

    def _back(self):
        self._go_home('back')
        return dict(message='returning')

    def _velocity(self, args):
        now = time.monotonic()
        pan, tilt, zoom = (max(-MAX_SPEED, min(MAX_SPEED, float(args.get(k, 0)))) * (-1 if k in self.invert else 1)
                           for k in AXES)
        pan, tilt, zoom = self._shape(pan, tilt, zoom)
        with self.lock:
            if self.session_start is None:
                self.session_start = now
            expired = now - self.session_start > MAX_SESSION_S
        if expired:
            self.stop('session limit of %d s' % MAX_SESSION_S, keep_session=True)
            raise ValueError('PTZ session limit reached; stop first')
        if pan == tilt == zoom == 0:
            self.stop('zero velocity', keep_session=True)
            return dict(message='stopped')
        with self.cv:
            first = not self.away
            self.away, self.return_at = True, None    # a move: the camera leaves home, and no return is due until it ends
            self.want = (self.epoch, pan, tilt, zoom, args['ttl_ms'] / 1000., now)
            self.cv.notify_all()
        if first:
            self._store_away(True)
            self.notify()
        return dict(message='moving')

    def _shape(self, pan, tilt, zoom):
        """The zoom limits and the one-action rule, on the velocity as the camera will get it (invert already applied)."""
        if zoom:
            zoom = math.copysign(min(self.zoom_max, max(self.zoom_min, abs(zoom))), zoom)
        if self.split and zoom and (pan or tilt):
            keep_pan_tilt = max(abs(pan), abs(tilt)) >= SPLIT_PAN_TILT_MIN
            now = time.monotonic()
            if now - self.split_logged > 5.:
                self.split_logged = now
                log('split: pan/tilt and zoom asked for together; sending %s only' % ('pan/tilt' if keep_pan_tilt else 'zoom'))
            pan, tilt, zoom = (pan, tilt, 0.) if keep_pan_tilt else (0., 0., zoom)
        return pan, tilt, zoom

    def stop(self, why='stop', keep_session=False):
        """A Stop, always allowed: drops the pending velocity, then sends after any call in flight. If the camera is away
        from home the return timer starts: hold_s from now."""
        with self.cv:
            self.epoch += 1
            self.want = self.cam = self.deadline = None
            if not keep_session:
                self.session_start = None
            arm = self.away and not self.stopped
            if arm:
                self.return_at = time.monotonic() + self.hold_s
        log('stop (' + why + ')' + (', back home in %d s unless moved again' % self.hold_s if arm else ''))
        try:
            self._call(self.backend.stop)
        except ValueError:
            pass                                       # recorded in status; the camera's own Timeout still ends the move
        if arm:
            self.notify()

    # ---- sender, watchdog and the return timer
    @staticmethod
    def _changed(want, cam):
        return any(abs(a - b) >= CHANGED_BY or (a == 0) != (b == 0) for a, b in zip(want[1:4], cam))

    def _due(self, now):
        """What the sender thread does next (called with the lock held): a ContinuousMove, a Stop, the way home, or nothing."""
        want = self.want
        if want is not None and now > want[5] + want[4]:
            self.want = want = None                    # the servo has gone silent: its last command ran out
        if want is not None:
            # Refresh the camera when the velocity changed or half the ttl has passed, but never faster than the camera can take.
            if now - self.last_move >= MIN_MOVE_INTERVAL_S and (self.cam is None or self._changed(want, self.cam)
                                                                 or now - self.last_move >= want[4] * RESEND_FRACTION):
                return 'move', want
            return None
        if self.deadline is not None and now > self.deadline:
            return 'stop', 'no new command: the last one ran out'
        if self.session_start is not None and self.deadline is not None and now - self.session_start > MAX_SESSION_S:
            return 'stop', 'session limit of %d s' % MAX_SESSION_S
        if self.return_at is not None and self.deadline is None and now >= self.return_at:
            return 'home', None
        return None

    def _run(self):
        while True:
            with self.cv:
                if self.stopped:
                    return
                self.cv.wait(.05)
                if self.stopped:
                    return
                todo = self._due(time.monotonic())
            if todo is None:
                continue
            if todo[0] == 'move':
                epoch, pan, tilt, zoom, ttl, _ = todo[1]
                try:
                    with self.io_lock:
                        with self.lock:
                            current = epoch == self.epoch and self.want is not None
                            if current:
                                self.last_move = time.monotonic()
                        if current:
                            self.backend.continuous_move(pan, tilt, zoom, ttl, self.split)
                            with self.lock:
                                if epoch == self.epoch:    # a Stop that arrived during the call has cleared everything: it follows at once
                                    self.cam = (pan, tilt, zoom)
                                    self.deadline = time.monotonic() + ttl + WATCHDOG_MARGIN_S
                    with self.lock:
                        self.error = None
                except ValueError as exc:
                    with self.lock:
                        self.error = str(exc)[:200]
            elif todo[0] == 'stop':
                self.stop(todo[1], keep_session=True)
            elif not self.locked():
                try:
                    self._go_home('auto return after %d s' % self.hold_s)
                except ValueError:
                    with self.lock:
                        self.return_at = time.monotonic() + HOME_RETRY_S    # the camera did not take it: try again
                    self.notify()

    def close(self):
        with self.cv:
            self.stopped = True                        # no return timer from the final Stop
            self.cv.notify_all()
        self.stop('portal stopping')
        self.thread.join(timeout=2)
        self.backend.close()


# ---------------------------------------------------------------------------------------------- the simulated camera
class SimCamera:
    """A virtual PTZ camera over a large still: a crop (centre cx, cy and width fw, in still units) moved by ContinuousMove.

    ONVIF signs: +pan looks right, +tilt looks up, +zoom zooms in. Speed is an angular rate: pan kp still-widths per second
    per unit velocity at any zoom, zoom kz in ln(1/fw) per second per unit; a velocity is applied `latency` after its SOAP call
    finished, runs for its Timeout, and the real velocity follows the commanded one through a first-order lag. Every motor call
    (ContinuousMove, Stop, GotoPreset) takes `call` seconds, like the real 20x (about 0.4 s), and calls are serialized by the controller.
    `blur=S` emulates the autofocus: while the lens zooms, a defocus builds up (|zoom speed| x af seconds at steady state, decaying with
    time constant `af`, default 1.5 s, once it stops) and the frame is Gaussian-blurred by S pixels per unit of defocus (0: sharp always).
    `exclusive=1` emulates a camera that ignores Zoom when PanTilt is in the same ContinuousMove (the real 20x does). GotoPreset slews
    to the home pose. Truth for every frame is appended to `truth_path` (index, time, cx, cy, fw).
    """

    def __init__(self, image, out=(1280, 720), kp=.25, kz=1.1, latency=.3, lag=.15, call=.4, blur=0., exclusive=0., af=1.5, start=(.5, .5, .8),
                 truth_path=None):
        import cv2
        self.cv2 = cv2
        self.img = cv2.imread(str(image))
        if self.img is None:
            raise ValueError('--ptz-sim: cannot read the image')
        self.H, self.W = self.img.shape[:2]
        self.out = out
        self.kp, self.kz, self.latency, self.lag, self.call_s = kp, kz, latency, lag, call
        self.blur, self.exclusive, self.af_tau = blur, bool(exclusive), af
        self.defocus = 0.                             # autofocus error: grows with zoom speed, decays with the autofocus time constant
        self.fw_max = min(1., self.H * out[0] / (self.W * out[1]))
        self.fw_min = self.fw_max / 20
        self.lock = threading.Lock()
        self.events, self.now_t = [], time.monotonic()
        self.cx, self.cy, self.fw = start[0], start[1], min(start[2], self.fw_max)
        self.target = (0., 0., 0.)                    # commanded pan, tilt, zoom
        self.expire = 0.
        self.u = [0., 0., 0.]                         # actual velocity
        self.goto, self.presets = None, {}            # presets: token -> pose; set_home() makes the start pose the home preset
        self.truth = open(truth_path, 'w', buffering=1) if truth_path else None
        self.frames = 0

    def set_home(self, token):
        self.presets[str(token)] = (self.cx, self.cy, self.fw)

    def _crop_h(self, fw):                            # crop height in still-height units
        return fw * self.W * self.out[1] / (self.out[0] * self.H)

    def _clamp(self):
        self.fw = min(self.fw_max, max(self.fw_min, self.fw))
        self.cx = min(1 - self.fw / 2, max(self.fw / 2, self.cx))
        half = self._crop_h(self.fw) / 2
        self.cy = min(1 - half, max(half, self.cy))

    def _apply(self, t, kind, args):
        if kind == 'move':
            self.target, self.expire, self.goto = args[:3], t + args[3], None
        elif kind == 'stop':
            self.target, self.goto = (0., 0., 0.), None
        elif kind == 'goto' and args[0] in self.presets:
            self.goto, self.target = self.presets[args[0]], (0., 0., 0.)

    def _integrate(self, t0, t1):
        t = t0
        while t < t1 - 1e-9:
            dt = min(.02, t1 - t)
            t += dt
            target = self.target if t < self.expire else (0., 0., 0.)
            for i in range(3):
                self.u[i] += (target[i] - self.u[i]) * min(1., dt / self.lag)
            self.defocus += (abs(self.u[2]) - self.defocus / self.af_tau) * dt
            if self.goto:
                gx, gy, gf = self.goto
                step = lambda a, b, limit: a + max(-limit * dt, min(limit * dt, b - a))
                self.cx, self.cy = step(self.cx, gx, .3), step(self.cy, gy, .3)
                self.fw = step(self.fw, gf, .6 * self.fw)
                if abs(self.cx - gx) + abs(self.cy - gy) + abs(self.fw - gf) < 1e-4:
                    self.goto = None
            else:
                self.cx += self.kp * self.u[0] * dt
                self.cy -= self.kp * self.u[1] * dt * self.W / self.H
                self.fw *= 2.718281828 ** (-self.kz * self.u[2] * dt)
            self._clamp()

    def _advance(self, now):
        while self.events and self.events[0][0] <= now:
            t, kind, args = self.events.pop(0)
            self._integrate(self.now_t, max(t, self.now_t))
            self.now_t = max(t, self.now_t)
            self._apply(t, kind, args)
        self._integrate(self.now_t, max(now, self.now_t))
        self.now_t = max(now, self.now_t)

    def command(self, kind, *args):
        with self.lock:
            now = time.monotonic()
            self._advance(now)
            self.events.append((now + self.latency, kind, args))
            self.events.sort(key=lambda e: e[0])

    def pose(self, now=None):
        with self.lock:
            self._advance(time.monotonic() if now is None else now)
            return self.cx, self.cy, self.fw

    def frame(self):
        with self.lock:
            now = time.monotonic()
            self._advance(now)
            cx, cy, fw = self.cx, self.cy, self.fw
            defocus = self.defocus
            self.frames += 1
            if self.truth:
                self.truth.write(json.dumps(dict(i=self.frames, t=round(now, 4), cx=round(cx, 5), cy=round(cy, 5),
                                                 fw=round(fw, 5), u=[round(v, 4) for v in self.u], af=round(defocus * self.blur, 2))) + '\n')
        cw = fw * self.W
        ch = self._crop_h(fw) * self.H
        x0, y0 = int(round(cx * self.W - cw / 2)), int(round(cy * self.H - ch / 2))
        x0, y0 = max(0, min(self.W - int(cw), x0)), max(0, min(self.H - int(ch), y0))
        crop = self.img[y0:y0 + int(ch), x0:x0 + int(cw)]
        image = self.cv2.resize(crop, self.out, interpolation=self.cv2.INTER_AREA if cw > self.out[0] else self.cv2.INTER_LINEAR)
        sigma = defocus * self.blur
        return self.cv2.GaussianBlur(image, (0, 0), sigma) if sigma > .5 else image

    def close(self):
        if self.truth:
            self.truth.close()
            self.truth = None


class SimBackend(OnvifBackend):
    """Logs the exact SOAP like a dry run, then moves the simulated camera. Never opens a connection."""
    dry_run = True

    def __init__(self, url, profile, camera):
        super().__init__(url, profile, dry_run=True)
        self.camera = camera

    def _delay(self):
        time.sleep(self.camera.call_s)

    def continuous_move(self, pan, tilt, zoom, timeout_s, split=False):
        super().continuous_move(pan, tilt, zoom, timeout_s, split)
        if split:                                      # an omitted element: the new action replaces the old one, so it is 0
            pan, tilt, zoom = (pan, tilt, 0.) if (pan or tilt) else (0., 0., zoom)
        if self.camera.exclusive and (pan or tilt) and zoom:
            log('sim: this camera ignores Zoom when PanTilt is in the same ContinuousMove')
            zoom = 0.
        self.camera.command('move', pan, tilt, zoom, timeout_s)

    def stop(self):
        super().stop()
        self.camera.command('stop')

    def goto_preset(self, token):
        super().goto_preset(token)
        self.camera.command('goto', token)

    def close(self):
        self.camera.close()


class SimPtzSource:
    """The ptz20x source in --ptz-sim: frames of the simulated camera, H.264 by ffmpeg, shared like SyntheticSource."""
    passthrough_codec = 'h264'
    label = 'simulated 20x camera'
    status, error, seq = 'starting', None, 0
    passthrough = None

    def __init__(self, camera, fps=12):
        self.camera, self.nominal_fps = camera, fps
        self.stream = dict(width=camera.out[0], height=camera.out[1])
        self.on_frame = None
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.frame, self.frame_time, self.proc = None, 0, None
        self.thread = threading.Thread(target=self._run, daemon=True, name='ptz-sim-source')

    def start(self):
        self.thread.start()
        return self

    def latest(self):
        with self.lock:
            return self.frame, self.seq, self.frame_time

    def ref_of(self, seq):
        return dict(synthetic=True, index=seq)

    def _run(self):
        import shutil
        import subprocess
        from .edge import tablet_module
        try:
            def emit(au):
                self.seq += 1
                self.passthrough.au(self.seq, au)
            split = tablet_module().AUSplitter('h264', emit)
            self.passthrough.restart(1)
            w, h = self.camera.out
            cmd = [shutil.which('ffmpeg') or 'ffmpeg', '-hide_banner', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                   '-s', f'{w}x{h}', '-r', str(self.nominal_fps), '-i', '-', '-an', '-c:v', 'libx264', '-threads', '2',
                   '-preset', 'ultrafast', '-tune', 'zerolatency', '-g', str(self.nominal_fps), '-bf', '0',
                   '-bsf:v', 'h264_metadata=aud=insert', '-f', 'h264', '-']
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

            def reader():
                while not self.stop_ev.is_set():
                    data = os.read(self.proc.stdout.fileno(), 65536)
                    if not data:
                        break
                    split.feed(data)
            threading.Thread(target=reader, daemon=True, name='ptz-sim-reader').start()
            self.status = 'running'
            started, n = time.monotonic(), 0
            while not self.stop_ev.is_set():
                image = self.camera.frame()
                with self.lock:
                    self.frame, self.frame_time = image, time.monotonic()
                self.proc.stdin.write(image.tobytes())
                if self.on_frame:
                    self.on_frame(image, self.frame_time, self)
                n += 1
                self.stop_ev.wait(max(0., started + n / self.nominal_fps - time.monotonic()))
        except Exception as exc:
            if not self.stop_ev.is_set():
                self.status, self.error = 'error', str(exc)[:300]
        finally:
            if self.proc:
                try:
                    self.proc.stdin.close()
                except OSError:
                    pass
                if self.proc.poll() is None:
                    self.proc.kill()
                    self.proc.wait(timeout=3)
                if self.proc.stdout:
                    self.proc.stdout.close()

    def close(self):
        self.stop_ev.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=4)
