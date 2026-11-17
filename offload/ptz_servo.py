"""Circle mode, H100 side: a visual servo that centres a circled region and zooms in on it, then brings the camera back.

The tablet sends {op: ptz, args: {feed: ptz20x, do: circle, box, duration_s, seq}} (cloud_portal.CloudPortal.command hands it
here; it is never forwarded). The camera has no position feedback, so the loop closes on the video:

* A ring of about 3 s of small grayscale frames (480 px wide) is kept from the frames the worker already decodes, or from a
  light decoder of its own when the feed is not an inference feed. The box is located in the frame shown when the pen went
  down (`seq`), then carried to the newest frame; from then on it is tracked frame to frame (ORB features, RANSAC similarity
  fit: shift and scale) at 4 Hz.
* The planned box width grows smoothly from its size to the full frame over duration_s (ease in and out, slowed when the
  camera falls behind). Pan and tilt remove the centre error with a time constant of 1.5 s; zoom follows the plan plus a
  correction. Commands are `velocity` with a ttl_ms of about a second, so the camera stops itself if this process dies; the
  three gains are re-estimated from what the video shows, so a camera faster or slower than assumed still converges.
* Velocity commands never block the 4 Hz tick: each feed has a sender thread (_Lane) with at most one command in flight; while
  its reply is on the way the newest command waits and replaces older waiting ones. A slow link or a slow camera therefore
  makes the commands rarer, not the ticks. Stop and Back are reliable: they go out at once and the caller waits for the reply.
* The 20x camera zooms only when Zoom is sent alone, so with the Thor's `split=1` (the default) the servo works in phases and
  never asks for pan/tilt and zoom together: it centres the region (pan/tilt only) while it is off-centre, then zooms (zoom only),
  going back to centring when the region drifts, with a minimum time in each phase (a phase change costs the camera a 0.4 s
  call). Zoom speed stays within the Thor's `zoom_min`..`zoom_max` (default 0.1..0.2): fast zoom makes the autofocus hunt.
* The autofocus blurs the picture for a few seconds after a zoom and feature tracking collapses. A sharpness measure (variance of
  the Laplacian against the recent peak) and the match count tell blur from a lost region: while the picture is blurred, or the
  camera zoomed a moment ago, the servo keeps following the zoom plan open loop at low speed (no pan/tilt) for BLIND_ZOOM_S, then
  stands still while the autofocus catches up, and re-acquires the region against its last good frame as soon as the picture is
  sharp again; only after BLIND_HOLD_S does it say "lost the region". Without blur the old rule stands (a second without a match).
* Losing the region for a second, a wrong-way camera, a refused command or a dead link stops the camera where it is (state
  error). Home is the camera's own home preset (the full-tray view): `back` goes there, and the Thor sends the camera there
  by itself hold_s seconds after a move ends (state zoomed counts down `return_in_s`). The camera has no position feedback,
  so that timer firing first is what tells us the view changed: the servo follows the Thor's `away` / `home_age_s`.
* Counts stay paused from the first move until the camera is home (Back or the auto return) and has settled: results are
  dropped and the tablet is told power {state: paused, reason: camera moving}; afterwards the engine is reset and results
  from the first 1.5 s (autofocus) are dropped too (CloudPortal.ptz_set_hold).

States for the tablet: idle, moving, settling, zoomed, returning, error. See docs/display.md.
"""
import collections
import math
import threading
import time

from . import protocol as P

TICK_S = .25                    # 4 Hz
TTL_MS = 1200                   # the camera stops itself this long after the last command; a motor call on the camera takes ~0.4 s
RING_S = 3.5
SMALL_W = 480
MAX_FRAME_HZ = 15
VMAX = .3                       # the Thor caps velocity at the same value
TAU_S = 1.5                     # pan/tilt time constant
KZ = 1.                         # zoom correction, 1/s
LAG_FREE, LAG_RANGE = .1, .2    # the plan waits for the camera when the measured zoom is behind it by more than this (ln)
GP_NOM, GT_NOM, GZ_NOM = .25, .25, 1.   # image shift (start-frame widths) per second per unit velocity; ln zoom per second
ADAPT_RANGE = (.5, 4.)             # never more than twice the nominal loop gain
ADAPT_WINDOW_S = 2.5
PRED_DELAY_S = 1.               # pan/tilt already commanded within this time are still on their way: the loop aims past them
LINK_SHARE = .5                 # plus this share of the measured command round trip (the way there; the reply is not part of the delay)
LOST_S = 1.
MIN_INLIERS = 10
BACK_SETTLE_S = 5.
AUTOFOCUS_S = 1.5
CIRCLE_GAP_S = 1.
MAX_PLAN_S = 22.                # the Thor ends a move session after 30 s
CONVERGED_LN, CONVERGED_CENTRE, CONVERGED_S = .05, .03, .6
SETTLE_MAX_S = 4.
DIVERGE_AFTER_S = 2.5
VELOCITY_REPLY_S = 2.           # a velocity whose reply has not come by then counts as a failure (the camera ttl ends it anyway)
STOP_REPLY_S = 2.5              # Stop and Back are waited for
TIMEOUTS_FATAL = 3              # consecutive velocity replies that never came (a refusal counts after 2)
ZOOM_DEAD = .02                 # a zoom command below this is no command (the camera's zoom motor does not start there)
ZOOM_OUT_AT = -.12              # zoom out only when the box is this far (ln) beyond the plan
CENTRE_HI, CENTRE_LO = .07, .03     # split phases: centre while the box is farther than HI from the middle, zoom when it is within LO
CENTRE_MIN_S, CENTRE_MAX_S, ZOOM_MIN_S = 1., 4.5, 2.      # a phase lasts at least this long; centring gives way to zoom after MAX
BLUR_RATIO = .45                # sharpness below this share of the recent peak: blurred
BLUR_WINDOW_S = 2.5
BLUR_TRUST_INLIERS = 40         # a blurred frame's match is believed only with this many inliers
BLIND_HOLD_S = 4.5              # open-loop zoom, then standing still, for this long while blurred (then: lost the region)
AUTOFOCUS_AFTER_ZOOM_S = 2.5    # the picture may be blurred this long after the last zoom command
BLIND_ZOOM_MAX = .12            # open loop, at most this zoom speed
ZOOM_FACTOR_MIN = .5
BLIND_ZOOM_S = 1.5              # ... for this long, then hold still: the autofocus cannot settle while the lens moves
REACQUIRE_SCALE = (.4, 2.6)     # the box may have grown this much since the last good frame

IDLE, MOVING, SETTLING, ZOOMED, RETURNING, ERROR = 'idle', 'moving', 'settling', 'zoomed', 'returning', 'error'


def log(message):
    now = time.time()
    print(time.strftime('%H:%M:%S', time.localtime(now)) + ('%.3f' % (now % 1))[1:] + ' ptz-servo ' + message, flush=True)


def smoothstep(u):
    return u * u * (3 - 2 * u)


def smoothstep_rate(u):
    return 6 * u * (1 - u)


Limits = collections.namedtuple('Limits', 'split zoom_min zoom_max')


class Frame:
    __slots__ = ('seq', 't', 'gray', 'kp', 'des', 'sharp')

    def __init__(self, seq, t, gray, sharp=0.):
        self.seq, self.t, self.gray, self.kp, self.des, self.sharp = seq, t, gray, None, None, sharp


class Ring:
    def __init__(self):
        self.lock = threading.Lock()
        self.items = collections.deque()

    def add(self, frame):
        with self.lock:
            self.items.append(frame)
            while frame.t - self.items[0].t > RING_S:
                self.items.popleft()

    def clear(self):
        with self.lock:
            self.items.clear()

    def latest(self):
        with self.lock:
            return self.items[-1] if self.items else None

    def nearest(self, seq):
        """The frame with this seq, else the closest one that is newer, else the oldest or newest we have."""
        with self.lock:
            if not self.items:
                return None
            newer = [f for f in self.items if f.seq >= seq]
            return newer[0] if newer else self.items[-1]

    def since(self, seq):
        with self.lock:
            return [f for f in self.items if f.seq >= seq]

    def peak_sharp(self, now, window=BLUR_WINDOW_S):
        with self.lock:
            return max((f.sharp for f in self.items if now - f.t <= window), default=0.)


class Tracker:
    """Frame-to-frame motion by ORB features and a RANSAC similarity fit (OpenCV, imported on first use)."""

    def __init__(self):
        import cv2
        import numpy
        self.cv2, self.np = cv2, numpy
        self.orb = cv2.ORB_create(nfeatures=1000, scaleFactor=1.2, nlevels=8, edgeThreshold=15, fastThreshold=7)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.clahe = cv2.createCLAHE(clipLimit=3., tileGridSize=(4, 4))

    def prepare(self, gray):
        return self.clahe.apply(gray)

    def sharpness(self, gray):
        """Variance of the Laplacian of the small grayscale picture: falls sharply when the lens is out of focus."""
        return float(self.cv2.Laplacian(gray, self.cv2.CV_32F).var())

    def _features(self, frame):
        if frame.des is None:
            kps, des = self.orb.detectAndCompute(frame.gray, None)
            frame.kp = self.np.float32([k.pt for k in kps]) if kps else self.np.zeros((0, 2), self.np.float32)
            frame.des = des if des is not None else self.np.zeros((0, 32), self.np.uint8)
        return frame.kp, frame.des

    def match(self, a, b, scales=(.6, 1.7)):
        """Similarity a -> b as ((2x3 matrix), inliers), or None. scales: the scale change accepted."""
        pa, da = self._features(a)
        pb, db = self._features(b)
        if len(da) < MIN_INLIERS or len(db) < MIN_INLIERS:
            return None
        good = [m for m, n in (p for p in self.matcher.knnMatch(da, db, k=2) if len(p) == 2) if m.distance < .85 * n.distance]
        if len(good) < MIN_INLIERS:
            return None
        src = pa[[m.queryIdx for m in good]].reshape(-1, 1, 2)
        dst = pb[[m.trainIdx for m in good]].reshape(-1, 1, 2)
        matrix, inliers = self.cv2.estimateAffinePartial2D(src, dst, method=self.cv2.RANSAC, ransacReprojThreshold=3.,
                                                           maxIters=500, confidence=.99)
        if matrix is None or inliers is None:
            return None
        count = int(inliers.sum())
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        if count < MIN_INLIERS or count < .25 * len(good) or not scales[0] < scale < scales[1]:
            return None
        return matrix, count


class SmallDecoder:
    """A light H.264/HEVC decoder to small grayscale, for a PTZ feed the worker does not decode for inference."""

    def __init__(self, codec):
        self.codec, self.context, self.last, self.wait_key = codec, None, None, True

    def reset(self):
        self.context, self.last, self.wait_key = None, None, True

    def decode(self, meta, au, width, height):
        continuity = meta.get('decode_seq', meta['seq'])
        if self.last is not None and continuity != self.last + 1:
            self.reset()
        self.last = continuity
        if self.wait_key and not meta['keyframe']:
            return []
        self.wait_key = False
        import av
        from fractions import Fraction
        if self.context is None:
            self.context = av.CodecContext.create('h264' if self.codec == 'h264' else 'hevc', 'r')
        packet = av.Packet(au)
        packet.pts, packet.time_base = meta['seq'], Fraction(1, 1000000)
        try:
            return [(meta['seq'] if f.pts is None else f.pts, f.reformat(width=width, height=height, format='gray').to_ndarray())
                    for f in self.context.decode(packet)]
        except Exception:
            self.reset()
            raise


class Session:
    """One circle: the box in the newest frame we tracked, the plan, and the gain estimates."""

    def __init__(self, box, frame, duration):
        self.cx, self.cy, self.w = box
        self.ref = frame
        self.w0 = min(max(self.w, .03), 1.)
        self.T = min(float(duration), MAX_PLAN_S)
        self.t0 = self.last_tick = time.monotonic()
        self.u, self.fov = 0., 1.
        self.state, self.msg = MOVING, ''
        self.settle_t0 = self.good_since = self.lost_since = None
        self.err0 = None
        self.adapt = dict(pan=1., tilt=1., zoom=1.)
        self.commands = collections.deque()   # (time sent, pan, tilt, zoom) as sent, for the gain estimate
        self.obs = collections.deque()        # (time, pan, tilt, zoom) measured, in start-frame units
        self.stall_s = 0.
        self.send_failures = self.send_timeouts = 0
        self.applied = (0., 0., 0.)           # the velocity of the last command put on the link (what the camera runs, give or take delay)
        self.phase, self.phase_t0 = None, 0.  # split mode: 'centre' or 'zoom'
        self.zoom_t = 0.                      # when a zoom command last went out (the autofocus then needs a while)
        self.blind = False                    # tracking is lost and the blur explains it: waiting for the autofocus
        self.delay = PRED_DELAY_S             # measured command-to-effect delay (see PtzServo._delay)
        self.zoom_factor = 1.                 # shrinks after each blind spell: the zoom speed ceiling is zoom_max times this
        self.anchor = None                    # (frame, cx, cy, w, fov) the last sharp frame we tracked to, for re-acquiring after a blur


class _Feed:
    def __init__(self):
        self.ring = Ring()
        self.state, self.msg = IDLE, ''          # msg: the reason of an error; note: a remark that goes with `zoomed`
        self.note = ''
        self.session = None
        self.return_until = 0.
        self.last_circle = 0.
        self.decoder = None


class _Lane:
    """The velocity commands of one feed, off the tick loop: one sender thread, at most one command in flight, the newest waiting."""

    def __init__(self, servo, feed):
        self.servo, self.feed = servo, feed
        self.cv = threading.Condition()
        self.waiting = None                  # (session, args): the newest command that has not gone out
        self.closed = False
        self.sent = self.replaced = 0        # commands issued / waiting commands replaced by a newer one
        self.replies = collections.deque(maxlen=40)      # seconds from issue to reply, the latest ones
        self.thread = threading.Thread(target=self._run, daemon=True, name='ptz-send-' + feed)

    def post(self, session, args):
        with self.cv:
            if self.waiting is not None:
                self.replaced += 1
            self.waiting = (session, args)
            self.cv.notify()

    def drop(self):
        with self.cv:
            self.waiting = None

    def close(self):
        with self.cv:
            self.closed, self.waiting = True, None
            self.cv.notify_all()

    def _run(self):
        servo, feed = self.servo, self.feed
        while True:
            with self.cv:
                self.cv.wait_for(lambda: self.closed or self.waiting is not None)
                if self.closed:
                    return
                (session, args), self.waiting = self.waiting, None
            started = time.monotonic()
            with servo.issue_lock:                           # Stop and Back take it too: none of them can overtake a velocity
                if servo.feeds[feed].session is not session:
                    continue                                 # the move ended or was replaced while this waited
                try:
                    call = servo.submit(feed, args)
                except ValueError as exc:
                    call, error = None, exc
                else:
                    session.applied = (args['pan'], args['tilt'], args['zoom'])
                    self.sent += 1
            if call is not None:
                try:
                    call.wait(VELOCITY_REPLY_S)
                    session.send_failures = session.send_timeouts = 0
                    error = None
                except ValueError as exc:
                    error = exc
                took = time.monotonic() - started
                if error is not None and 'timed out' in str(error):
                    log('velocity reply did not come within %.1f s (%d sent)' % (took, self.sent))
                if error is None:
                    self.replies.append(took)
                    if self.sent % 20 == 0:
                        ordered = sorted(self.replies)
                        log('velocity replies: %d sent, %d replaced by a newer one; reply time median %.3f s, max %.3f s over the last %d' % (
                            self.sent, self.replaced, ordered[len(ordered) // 2], ordered[-1], len(ordered)))
            if error is not None:
                servo.velocity_failed(feed, session, error)


class PtzServo:
    def __init__(self, portal, submit):
        """portal: the CloudPortal. submit(feed, args): puts a worker-link `ptz` command on the link at once and returns an
        object whose wait(timeout) returns the result or raises ValueError (the worker's _Outbox.submit); it raises ValueError itself
        when the command cannot be queued."""
        self.portal, self.submit = portal, submit
        self.lock = threading.RLock()
        self.issue_lock = threading.Lock()                 # held only while a command is put on the link, never while waiting for a reply
        self.feeds = {fid: _Feed() for fid in P.PTZ_FEEDS}
        self.lanes = {fid: _Lane(self, fid) for fid in P.PTZ_FEEDS}
        self.enabled = set()
        self.tracker = None
        self.broken = None
        self.stop_ev = threading.Event()
        self.thread = threading.Thread(target=self._loop, daemon=True, name='ptz-servo')

    def start(self):
        self.thread.start()
        for lane in self.lanes.values():
            lane.thread.start()
        return self

    def close(self):
        self.stop_ev.set()
        for feed, state in self.feeds.items():
            self.lanes[feed].close()
            if state.session is not None:                    # a graceful exit stops the camera; a crash is left to the ttl
                try:
                    with self.issue_lock:
                        state.session = None
                        call = self.submit(feed, dict(do='stop'))
                    call.wait(1.)
                except Exception:
                    pass
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=2)

    # ---- frames (the worker's video path)
    def wants(self, feed):
        return feed in self.enabled and not self.broken

    def _small(self, feed):
        v = self.portal.feeds.get(feed)
        w, h = (v.stream['width'], v.stream['height']) if v else (16, 9)
        return SMALL_W, max(16, int(round(SMALL_W * h / w / 2)) * 2)

    def _tracker(self):
        if self.tracker is None:
            try:
                self.tracker = Tracker()
            except ImportError as exc:
                self.broken = 'circle mode needs OpenCV on the worker (%s)' % type(exc).__name__
                log(self.broken)
        return self.tracker

    def _add(self, feed, seq, gray):
        state = self.feeds[feed]
        now = time.monotonic()
        last = state.ring.latest()
        if last is not None and now - last.t < .9 / MAX_FRAME_HZ:
            return
        tracker = self._tracker()
        if tracker is not None:
            state.ring.add(Frame(seq, now, tracker.prepare(gray), tracker.sharpness(gray)))

    def on_frames(self, feed, frames):
        """Frames the worker decoded for inference: [(meta, bgr)]."""
        if not self.wants(feed) or not frames:
            return
        import cv2
        width, height = self._small(feed)
        for meta, bgr in frames[-1:]:
            self._add(feed, meta['seq'], cv2.cvtColor(cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY))

    def on_video(self, feed, meta, au, codec):
        """An access unit of a feed that is not decoded for inference: decode it small, here."""
        if not self.wants(feed):
            return
        state = self.feeds[feed]
        if state.decoder is None or state.decoder.codec != codec:
            state.decoder = SmallDecoder(codec)
        width, height = self._small(feed)
        try:
            for seq, gray in state.decoder.decode(meta, au, width, height):
                self._add(feed, seq, gray)
        except Exception as exc:
            log('decode failed: ' + type(exc).__name__)

    def stream_changed(self, feed):
        state = self.feeds.get(feed)
        if state is not None:
            state.decoder = None
            state.ring.clear()

    # ---- what the tablet and the portal read
    def _roster(self, feed):
        return self.portal.ptz_roster(feed) or {}

    def public_state(self, feed):
        """The feed's entry of the tablet's state `ptz` object, or None when this feed has no PTZ."""
        if feed not in self.feeds:
            return None
        row = self._roster(feed)
        if not row.get('enabled'):
            return None
        state, msg = self._effective(feed, row)
        enabled = True
        if self.broken:
            enabled, msg = False, self.broken
        elif not self.portal.connected:
            enabled, msg = False, 'the camera link is down'
        elif row.get('locked'):
            enabled, msg = False, 'PTZ is locked on the camera box'
        elif feed not in self.portal.streams:
            enabled, msg = False, 'this camera is not being forwarded'
        out = dict(enabled=enabled, state=state, back_saved=True,       # Back always has somewhere to go: the home preset
                   durations=list(P.PTZ_DURATIONS), msg=msg, home_preset=row.get('home_preset'))
        if state == ZOOMED and row.get('return_in_s') is not None:
            out['return_in_s'] = int(row['return_in_s'])
        return out

    def _effective(self, feed, row):
        """(state, msg) the tablet sees. Zoomed always says when the camera goes home by itself (the Thor's timer)."""
        st = self.feeds[feed]
        state, msg = st.state, st.msg
        if state == IDLE and row.get('away'):
            state = ZOOMED                           # a restart forgot the session, but the camera is still away from home
        if state == ZOOMED:
            n = row.get('return_in_s')
            msg = (st.note + '; ' if st.note else '') + ('Back to full tray in %d s' % n if n is not None else 'Back to full tray soon')
        return state, msg

    def holds(self, feed):
        """Counts are paused for this feed: moving, zoomed in, returning, or away from home after an error or a restart."""
        state = self.feeds.get(feed)
        if state is None or feed not in self.enabled:
            return False
        away = bool(self._roster(feed).get('away'))
        return state.state in (MOVING, SETTLING, ZOOMED, RETURNING) or (away and state.state in (IDLE, ERROR))

    # ---- the tablet's commands
    def handle(self, feed, args):
        do = args['do']
        row = self._roster(feed)
        if self.broken:
            raise ValueError(self.broken)
        if not row.get('enabled'):
            raise ValueError('PTZ is not enabled for this camera')
        if do == 'stop':                                         # always allowed, even under the kill switch
            return self._stop(feed)
        if row.get('locked'):
            raise ValueError('PTZ is locked on the camera box')
        if do == 'back':
            return self._back(feed)
        return self._circle(feed, args)

    def _circle(self, feed, args):
        now = time.monotonic()
        x0, y0, x1, y1 = args['box']
        state = self.feeds[feed]
        if now - state.last_circle < CIRCLE_GAP_S:
            raise ValueError('wait a second between circles')
        tracker = self._tracker()
        if tracker is None:
            raise ValueError(self.broken)
        latest = state.ring.latest()
        if latest is None or now - latest.t > LOST_S:
            raise ValueError('no video from the camera yet')
        start = state.ring.nearest(args.get('seq', latest.seq))
        box = ((x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, y1 - y0))
        located = self._carry(tracker, state.ring, start, latest, box)
        if located is None:
            raise ValueError('could not find that region in the video; circle it again')
        with self.issue_lock:
            state.last_circle = now
            session = Session(located, latest, args['duration_s'])
            old = state.session
            with self.lock:
                state.session, state.state, state.msg, state.note = session, MOVING, '', ''
        log('circle %s box=%s seq=%s duration=%s%s' % (feed, [round(v, 3) for v in args['box']], args.get('seq'),
                                                       args['duration_s'], ' (replaces the running one)' if old else ''))
        self._sync_hold(feed)
        return dict(message='Zooming in')

    def _carry(self, tracker, ring, start, latest, box):
        """The box in `start` carried to `latest`: one match, else a chain through the frames in between."""
        cx, cy, w = box
        if start.seq == latest.seq:
            return box
        chain = [start] + ring.since(start.seq + 1)
        steps = [chain[0]]
        for frame in chain[1:]:
            if frame.t - steps[-1].t >= .3:
                steps.append(frame)
        if steps[-1] is not latest:
            steps.append(latest)
        for path in ([start, latest], steps):
            x, y, size = cx, cy, w
            for a, b in zip(path, path[1:]):
                m = tracker.match(a, b)
                if m is None:
                    break
                x, y, size = self._move_box(m[0], (x, y, size), a)
            else:
                return x, y, size
        return None

    @staticmethod
    def _move_box(matrix, box, frame):
        h, w = frame.gray.shape
        x, y, size = box
        nx = matrix[0, 0] * x * w + matrix[0, 1] * y * h + matrix[0, 2]
        ny = matrix[1, 0] * x * w + matrix[1, 1] * y * h + matrix[1, 2]
        return float(nx / w), float(ny / h), float(size * math.hypot(matrix[0, 0], matrix[1, 0]))

    def _stop(self, feed):
        state = self.feeds[feed]
        with self.issue_lock:
            session = state.session
            with self.lock:
                state.session = None
            self.lanes[feed].drop()
            try:
                call = self.submit(feed, dict(do='stop'))        # the Thor starts its return timer: hold_s from now
            except ValueError as exc:
                raise ValueError('could not stop the camera: ' + str(exc)) from None
        try:
            call.wait(STOP_REPLY_S)
        except ValueError as exc:
            raise ValueError('could not stop the camera: ' + str(exc)) from None
        with self.lock:
            away = bool(self._roster(feed).get('away')) or session is not None
            state.state, state.msg, state.note = (ZOOMED if away else IDLE), '', ''
        log('stop %s' % feed)
        self._sync_hold(feed)
        return dict(message='Stopped' if session else 'Camera stopped')

    def _back(self, feed):
        state = self.feeds[feed]
        with self.issue_lock:
            with self.lock:
                state.session = None
            self.lanes[feed].drop()
            try:
                call = self.submit(feed, dict(do='back'))
            except ValueError as exc:
                call, error = None, exc
        try:
            if call is None:
                raise error
            call.wait(STOP_REPLY_S)
        except ValueError as exc:
            with self.lock:
                state.state, state.msg, state.note = ERROR, str(exc)[:120], ''
            raise ValueError(str(exc)) from None
        with self.lock:
            state.state, state.msg, state.note = RETURNING, '', ''
            state.return_until = time.monotonic() + BACK_SETTLE_S
        log('back %s' % feed)
        self._clear_ink(feed)
        self._sync_hold(feed)
        return dict(message='Returning')

    # ---- the loop
    def _loop(self):
        next_tick = time.monotonic()
        while not self.stop_ev.wait(max(0., next_tick - time.monotonic())):
            next_tick = max(next_tick + TICK_S, time.monotonic() - TICK_S)
            try:
                self._tick()
            except Exception as exc:
                log('tick failed: %s: %s' % (type(exc).__name__, str(exc)[:200]))

    def _tick(self):
        self.enabled = {fid for fid in self.feeds if self._roster(fid).get('enabled')}
        now = time.monotonic()
        for feed in self.feeds:
            state = self.feeds[feed]
            session = state.session
            if session is not None and state.state in (MOVING, SETTLING):
                try:
                    self._step(feed, state, session, now)
                except Exception as exc:
                    log('step failed: %s: %s' % (type(exc).__name__, str(exc)[:200]))
                    self._fail(feed, session, 'internal error')
            else:
                self._sync_home(feed, state, now)
            if feed in self.enabled:
                self._sync_hold(feed)

    def _sync_home(self, feed, state, now):
        """Follow the Thor's own return to the home preset (its timer, or a Back from elsewhere): zoomed -> returning -> idle."""
        row = self._roster(feed)
        away, age = bool(row.get('away')), row.get('home_age_s')
        if state.state in (ZOOMED, ERROR, IDLE) and not away and age is not None and age < BACK_SETTLE_S:
            if state.state != IDLE or state.return_until < now:
                with self.lock:
                    state.state, state.msg, state.note = RETURNING, '', ''
                    state.return_until = now + BACK_SETTLE_S - age
                log('returning %s (the camera went home by itself)' % feed)
                self._clear_ink(feed)
        elif state.state == ZOOMED and not away:
            with self.lock:
                state.state, state.msg, state.note = IDLE, '', ''   # the Thor no longer says the camera is away
        elif state.state == RETURNING and now >= state.return_until:
            with self.lock:
                state.state, state.msg, state.note = IDLE, '', ''
            log('home %s' % feed)

    def _clear_ink(self, feed):
        """Shared ink is pinned to the picture: it goes as soon as the camera starts back, not when counts resume."""
        notes = getattr(self.portal, 'notes', None)
        if notes is not None:
            notes.clear_ink(feed, 'camera move')

    def _sync_hold(self, feed):
        view = self.portal.feeds.get(feed)
        if view is None:
            return
        want = self.holds(feed)
        if want != view.ptz_hold:
            log('counts %s for %s' % ('paused' if want else 'resumed', feed))
            self.portal.ptz_set_hold(feed, want)

    def _fail(self, feed, session, message):
        """Stop the camera where it is; state error (and Back still works)."""
        state = self.feeds[feed]
        with self.issue_lock:
            if state.session is not session:
                return
            with self.lock:
                state.session = None
            self.lanes[feed].drop()
            try:
                call = self.submit(feed, dict(do='stop'))
            except ValueError:
                call = None
        if call is not None:
            try:
                call.wait(STOP_REPLY_S)
            except ValueError:
                pass
        with self.lock:
            state.state, state.msg, state.note = ERROR, message, ''
        log('error %s: %s' % (feed, message))
        self._sync_hold(feed)

    def _finish(self, feed, session, message=''):
        state = self.feeds[feed]
        with self.issue_lock:
            if state.session is not session:
                return
            with self.lock:
                state.session = None
            self.lanes[feed].drop()
            try:
                call = self.submit(feed, dict(do='stop'))
            except ValueError as exc:
                call, error = None, exc
        try:
            if call is None:
                raise error
            call.wait(STOP_REPLY_S)
        except ValueError as exc:
            message = message or 'could not stop the camera: ' + str(exc)
        with self.lock:
            state.state, state.msg, state.note = ZOOMED, '', message
        log('done %s (%.1f s) %s' % (feed, time.monotonic() - session.t0, message))

    def _step(self, feed, state, s, now):
        tracker = self._tracker()
        if tracker is None:
            return self._fail(feed, s, self.broken)
        dt = max(1e-3, now - s.last_tick)
        s.last_tick = now
        s.delay = self._delay(feed)
        limits = self._limits(feed)
        limits = limits._replace(zoom_max=max(limits.zoom_min, limits.zoom_max * s.zoom_factor))
        cur = state.ring.latest()
        fresh = cur is not None and now - cur.t <= LOST_S
        tracked = blurry = False
        if fresh:
            peak = state.ring.peak_sharp(now)
            blurry = peak > 0 and cur.sharp < BLUR_RATIO * peak
            if cur.seq == s.ref.seq:
                tracked = True                                   # no newer frame yet: keep the estimate
            else:
                lost = s.lost_since is not None
                found = tracker.match(s.ref, cur, REACQUIRE_SCALE if lost else (.6, 1.7))
                if found is None and lost and s.anchor is not None and s.anchor[0] is not s.ref and not blurry:
                    # the frame we carried may itself be a blurred one: try the last sharp one, and carry on from it
                    found = tracker.match(s.anchor[0], cur, REACQUIRE_SCALE)
                    if found is not None:
                        s.ref, s.cx, s.cy, s.w, s.fov = s.anchor
                if found is not None and (not blurry or found[1] >= BLUR_TRUST_INLIERS):    # a blurred frame needs a strong match
                    self._advance(s, found, cur)
                    tracked = True
                    if not blurry and cur.sharp >= .8 * peak:
                        s.anchor = (cur, s.cx, s.cy, s.w, s.fov)
        if tracked:
            if s.blind:                                          # a blind spell is over: zoom slower from now on, the autofocus keeps up better
                s.zoom_factor = max(ZOOM_FACTOR_MIN, s.zoom_factor * .75)
            s.lost_since, s.blind = None, False
        else:
            s.lost_since = s.lost_since or now
            # blur explains it (the picture is blurred, the lens zoomed a moment ago, or this already is a blind spell): wait for the autofocus
            s.blind = autofocus = fresh and (s.blind or blurry or now - s.zoom_t < AUTOFOCUS_AFTER_ZOOM_S)
            if now - s.lost_since > (BLIND_HOLD_S if autofocus else LOST_S):
                if autofocus and s.u >= 1.:                      # the zoom plan is done: the blur outlasted the tracking, the view is what we asked for
                    return self._finish(feed, s, 'zoomed in; the picture was blurred, the centring was not checked')
                return self._fail(feed, s, 'lost the region')
            if autofocus:
                return self._blind(feed, s, now, dt, limits, cur, blurry)
            return self._command(feed, s, now, 0., 0., 0.)       # hold still while the video catches up
        aspect = s.ref.gray.shape[0] / s.ref.gray.shape[1]
        ex, ey = s.cx - .5, (s.cy - .5) * aspect                 # box centre from the frame centre, in frame widths
        err = math.hypot(ex, ey)
        px, py = self._predict(s, now, ex, ey, s.delay)                   # the same after the pan/tilt already on its way has taken effect
        perr = math.hypot(px, py)
        if s.err0 is None:
            s.err0 = err
        if not -.15 < s.cx < 1.15 or not -.15 < s.cy < 1.15:
            if err > 1.5 * s.err0 + .12 and now - s.t0 > 1.:
                return self._fail(feed, s, 'the camera moved away from the region; check the pan and tilt direction (invert= on the Thor)')
            return self._fail(feed, s, 'lost the region')
        ln_w = math.log(max(s.w, 1e-3))
        if s.state == MOVING:
            lag = math.log(s.w0) * (1 - smoothstep(s.u)) - ln_w   # how far the measured width is behind the plan (ln)
            gov = min(1., max(0., 1 - (lag - LAG_FREE) / LAG_RANGE))
            s.u = min(1., s.u + dt / s.T * gov)
            ln_plan = math.log(s.w0) * (1 - smoothstep(s.u))
            feed_forward = -math.log(s.w0) * smoothstep_rate(s.u) / s.T * gov
            if s.u >= 1.:
                s.state, s.settle_t0 = SETTLING, now
                with self.lock:
                    state.state = SETTLING
        else:
            ln_plan, feed_forward = 0., 0.
        e_zoom = ln_plan - ln_w
        zoom_rate = feed_forward + KZ * e_zoom                   # ln width per second
        shift = max(.2, 1 / TAU_S + zoom_rate)                   # a point at the box centre drifts out as we zoom
        v_zoom = self._zoom_command(zoom_rate / (GZ_NOM * s.adapt['zoom']), e_zoom, limits)
        v_pan = px * shift * s.fov / (GP_NOM * s.adapt['pan'])
        v_tilt = -py * shift * s.fov / (GT_NOM * s.adapt['tilt'])
        if limits.split:
            v_pan, v_tilt, v_zoom = self._phase(s, now, perr, v_pan, v_tilt, v_zoom)
        elapsed = now - s.t0
        if elapsed > DIVERGE_AFTER_S and err > 1.5 * s.err0 + .12:
            return self._fail(feed, s, 'the camera did not follow the region; check the pan and tilt direction (invert= on the Thor)')
        if elapsed > DIVERGE_AFTER_S and s.state == MOVING and s.w < .7 * s.w0:
            return self._fail(feed, s, 'the camera zoomed the wrong way')
        if s.state == MOVING and v_zoom > .05 and self._zoom_observed(s, now) < .02:
            s.stall_s += dt                                      # commanded to zoom in, and the picture does not change
        else:
            s.stall_s = 0.
        if s.stall_s > 2.5:
            if self._roster(feed).get('mode') == 'dry-run':
                return self._finish(feed, s, 'dry run: the commands were logged; the camera did not move')
            if s.w < 1.1 * s.w0:                                 # the picture never zoomed: not a maximum, no response
                return self._fail(feed, s, 'the camera did not respond: no zoom seen')
            return self._finish(feed, s, 'the camera is at its maximum zoom')
        if elapsed > 2 * s.T + SETTLE_MAX_S:
            return self._finish(feed, s, 'stopped: the camera was too slow')
        if s.state == SETTLING:
            if abs(e_zoom) < CONVERGED_LN and err < CONVERGED_CENTRE:
                s.good_since = s.good_since or now
                if now - s.good_since >= CONVERGED_S:
                    return self._finish(feed, s)
            else:
                s.good_since = None
            if now - s.settle_t0 > SETTLE_MAX_S:
                return self._finish(feed, s)
        log('tick %s dt=%.2f u=%.2f w=%.3f c=(%.3f,%.3f) e=%.3f fov=%.3f v=(%.3f,%.3f,%.3f) adapt=(%.2f,%.2f,%.2f) ph=%s sharp=%.2f' % (
            feed, dt, s.u, s.w, s.cx, s.cy, err, s.fov, v_pan, v_tilt, v_zoom, s.adapt['pan'], s.adapt['tilt'], s.adapt['zoom'],
            s.phase or '-', cur.sharp / max(1e-6, state.ring.peak_sharp(now))))
        self._command(feed, s, now, v_pan, v_tilt, v_zoom, limits)

    def _delay(self, feed):
        """Seconds from a velocity command to its effect in the video: the camera side (queue, 0.4 s call, latency) plus the link."""
        replies = sorted(self.lanes[feed].replies)
        return PRED_DELAY_S + (LINK_SHARE * replies[len(replies) // 2] if replies else 0.)

    @staticmethod
    def _predict(s, now, ex, ey, delay=PRED_DELAY_S):
        """The box-centre error once the pan and tilt commanded in the last PRED_DELAY_S have taken effect (they are not in the video yet).
        Pan right moves the picture left; tilt up moves it down."""
        recent = [c for c in s.commands if now - c[0] < delay]
        shift_x = sum(c[1] for c in recent) * TICK_S * GP_NOM * s.adapt['pan'] / s.fov
        shift_y = sum(c[2] for c in recent) * TICK_S * GT_NOM * s.adapt['tilt'] / s.fov
        return ex - shift_x, ey + shift_y

    def _limits(self, feed):
        """What the Thor says about this camera: one action per command (split) and the zoom speed range."""
        row = self._roster(feed)
        return Limits(bool(row.get('split')), float(row.get('zoom_min') or 0.), float(row.get('zoom_max') or VMAX))

    @staticmethod
    def _zoom_command(v, e_zoom, limits):
        """The zoom velocity to ask for: within the camera's range, nothing below half its minimum (the motor would not start, and the
        Thor would raise it to the minimum), and zoom out only when well beyond the plan."""
        v = max(-limits.zoom_max, min(limits.zoom_max, v))
        if abs(v) < max(ZOOM_DEAD, .5 * limits.zoom_min) or (v < 0 and e_zoom > ZOOM_OUT_AT):
            return 0.
        return math.copysign(max(abs(v), limits.zoom_min), v)

    def _phase(self, s, now, err, v_pan, v_tilt, v_zoom):
        """split=1: centre first (pan/tilt only), then zoom (zoom only); back to centring when the box drifts out of the middle."""
        if s.phase is None:
            s.phase, s.phase_t0 = ('centre' if err > CENTRE_HI else 'zoom'), now
        held = now - s.phase_t0
        if s.phase == 'centre':
            if held >= CENTRE_MIN_S and v_zoom and (err <= CENTRE_LO or held >= CENTRE_MAX_S):
                s.phase, s.phase_t0 = 'zoom', now
        elif held >= ZOOM_MIN_S and err > CENTRE_LO and (err > CENTRE_HI or not v_zoom):
            s.phase, s.phase_t0 = 'centre', now
        return (v_pan, v_tilt, 0.) if s.phase == 'centre' else (0., 0., v_zoom)

    def _blind(self, feed, s, now, dt, limits, cur, blurry):
        """The picture is blurred (autofocus after a zoom): follow the zoom plan open loop, slowly, no pan/tilt, for BLIND_ZOOM_S, then
        stand still so the autofocus can catch up, until the picture is sharp again (or BLIND_HOLD_S is over)."""
        v_zoom = 0.
        if s.state == MOVING and now - s.lost_since < BLIND_ZOOM_S:
            s.u = min(1., s.u + dt / s.T)
            v = -math.log(s.w0) * smoothstep_rate(s.u) / s.T / (GZ_NOM * s.adapt['zoom'])
            v_zoom = self._zoom_command(min(BLIND_ZOOM_MAX, v), 1., limits)
        log('blind %s %.1fs u=%.2f sharp=%s v=(0,0,%.3f) (blurred: %s)' % (feed, now - s.lost_since, s.u, ('%.2f' % (
            cur.sharp / max(1e-6, self.feeds[feed].ring.peak_sharp(now)))) if cur is not None else '-', v_zoom, 'yes' if blurry else 'after a zoom'))
        self._command(feed, s, now, 0., 0., v_zoom, limits)

    def _advance(self, s, found, cur):
        matrix, inliers = found
        ref = s.ref
        h, w = ref.gray.shape
        scale = math.hypot(matrix[0, 0], matrix[1, 0])
        centre = (w / 2, h / 2)
        cx = matrix[0, 0] * centre[0] + matrix[0, 1] * centre[1] + matrix[0, 2]
        cy = matrix[1, 0] * centre[0] + matrix[1, 1] * centre[1] + matrix[1, 2]
        # what the camera did, in start-frame widths: pan right and tilt up move the picture left and down
        s.obs.append((cur.t, -(cx - centre[0]) / w * s.fov, (cy - centre[1]) / w * s.fov, math.log(scale)))
        s.cx, s.cy, s.w = (float(v) for v in self._move_box(matrix, (s.cx, s.cy, s.w), ref))
        s.fov /= scale
        s.ref = cur
        self._adapt(s, cur.t)

    @staticmethod
    def _zoom_observed(s, now):
        """The zoom the video showed over the last second, in ln units."""
        return sum(o[3] for o in s.obs if now - o[0] <= 1.)

    def _adapt(self, s, now):
        """Re-estimate each axis gain: what the video shows over the window against what was commanded a little earlier."""
        while s.obs and now - s.obs[0][0] > ADAPT_WINDOW_S:
            s.obs.popleft()
        while s.commands and now - s.commands[0][0] > ADAPT_WINDOW_S + s.delay + 1:
            s.commands.popleft()
        if len(s.obs) < 3:
            return
        lo, hi = s.obs[0][0] - s.delay, s.obs[-1][0] - s.delay
        sent = [c for c in s.commands if lo <= c[0] <= hi]
        for index, (name, nominal, floor) in enumerate((('pan', GP_NOM, .1), ('tilt', GT_NOM, .1), ('zoom', GZ_NOM, .06))):
            commanded = sum(c[index + 1] for c in sent) * TICK_S * nominal
            measured = sum(o[index + 1] for o in s.obs)
            if abs(commanded) > floor * nominal and commanded * measured > 0:
                ratio = min(ADAPT_RANGE[1], max(ADAPT_RANGE[0], measured / commanded))
                s.adapt[name] = .7 * s.adapt[name] + .3 * ratio

    def _command(self, feed, s, now, pan, tilt, zoom, limits=None):
        """Queue one velocity in ONVIF signs (+pan right, +tilt up, +zoom in) and return at once; an inverted camera is the Thor's
        invert= option. The feed's sender thread puts the newest queued command on the link when the one in flight has been answered."""
        pan, tilt = (max(-VMAX, min(VMAX, float(v))) if math.isfinite(v) else 0. for v in (pan, tilt))
        zmax = limits.zoom_max if limits else VMAX
        zoom = max(-zmax, min(zmax, float(zoom))) if math.isfinite(zoom) else 0.
        if zoom:
            s.zoom_t = now
        s.commands.append((now,) + s.applied)    # what the camera has been running up to now: the commands of the gain estimate
        self.lanes[feed].post(s, dict(do='velocity', ttl_ms=TTL_MS, pan=round(pan, 4), tilt=round(tilt, 4), zoom=round(zoom, 4)))

    def velocity_failed(self, feed, session, error):
        """A velocity the sender could not queue, or whose reply was a refusal or never came (called from the feed's sender thread)."""
        message = str(error)[:120]
        if 'timed out' in message:
            session.send_timeouts += 1
            fatal = session.send_timeouts >= TIMEOUTS_FATAL
        else:
            session.send_failures += 1
            fatal = session.send_failures >= 2 or 'locked' in message or 'limit' in message
        if fatal:
            self._fail(feed, session, message)
