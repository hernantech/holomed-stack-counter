"""Bounded worker framing and validation; intentionally standard-library only."""
import copy
import errno
import json
import math
import os
import re
import select
import socket
import ssl
import stat
import struct
import sys
import threading
import time
import uuid

MAX_JSON = 4 * 1024 * 1024
MAX_AU = 16 * 1024 * 1024
MAX_METADATA = 16 * 1024
MAX_AUS = 128
MAX_QUEUE_BYTES = 16 * 1024 * 1024
MAX_GOP_AUS = 200
MAX_GOP_BYTES = 16 * 1024 * 1024


def _json(obj, limit):
    try:
        data = json.dumps(obj, allow_nan=False, separators=(',', ':')).encode('utf-8')
    except (TypeError, ValueError, OverflowError, RecursionError) as e:
        raise ValueError('invalid JSON') from e
    if len(data) > limit: raise ValueError('JSON limit exceeded')
    return data


class SerializedTLS:
    """A TLS socket shared by a reader thread and a writer thread, made safe.

    OpenSSL forbids using one SSL object from two threads at once, and CPython releases the GIL inside
    SSL_read/SSL_write, so a blocking recv in one thread racing a sendall in another corrupts the
    connection (seen as bare EOFs / SSLEOFError on the worker link). Here the socket is non-blocking
    and every SSL call runs under one lock, while waiting for the network happens outside it, so a
    reader blocked on an idle link never holds up the writer. Timeouts keep the blocking-socket
    meaning: socket.timeout after `timeout` seconds without progress (per recv, per sent chunk).
    """

    def __init__(self, sock):
        self.sock = sock  # ssl.SSLSocket after the handshake
        self.lock = threading.Lock()
        self.timeout = sock.gettimeout()
        sock.setblocking(False)

    def settimeout(self, value):
        self.timeout = value

    def gettimeout(self):
        return self.timeout

    def fileno(self):
        return self.sock.fileno()

    def getpeercert(self, binary_form=False):
        return self.sock.getpeercert(binary_form)

    def _deadline(self):
        return None if self.timeout is None else time.monotonic() + self.timeout

    def _wait(self, writable, deadline):
        remaining = None if deadline is None else deadline - time.monotonic()
        if remaining is not None and remaining <= 0:
            raise socket.timeout('timed out')
        fd = self.sock.fileno()
        if fd < 0:
            raise OSError(errno.EBADF, 'socket closed')
        if hasattr(select, 'poll'):
            poller = select.poll()
            poller.register(fd, select.POLLOUT if writable else select.POLLIN)
            poller.poll(None if remaining is None else remaining * 1000)
        else:
            select.select([] if writable else [fd], [fd] if writable else [], [fd], remaining)
        # Readiness, an error, a hangup or the deadline: the next SSL attempt (or _wait) tells which.

    def recv(self, size):
        deadline = self._deadline()
        while True:
            with self.lock:
                try:
                    return self.sock.recv(size)
                except (ssl.SSLWantReadError, BlockingIOError):
                    writable = False
                except ssl.SSLWantWriteError:  # e.g. a TLS 1.3 key update reply
                    writable = True
            self._wait(writable, deadline)

    def sendall(self, data):
        view, sent = memoryview(data).cast('B'), 0
        deadline = self._deadline()
        while sent < len(view):
            with self.lock:
                try:
                    sent += self.sock.send(view[sent:])
                    deadline = self._deadline()
                    continue
                except (ssl.SSLWantWriteError, BlockingIOError):
                    writable = True
                except ssl.SSLWantReadError:
                    writable = False
            self._wait(writable, deadline)

    def shutdown(self, how):
        # The plain socket shutdown: wakes a waiting reader (EOF) and keeps the SSL object intact,
        # unlike SSLSocket.shutdown, which would let a concurrent recv read raw ciphertext.
        with self.lock:
            socket.socket.shutdown(self.sock, how)

    def close(self):
        with self.lock:
            self.sock.close()


# TCP_NOTSENT_LOWAT: the kernel accepts new data into a socket's send queue only while less than this much is still unsent. On
# the worker link the Thor sends 4K video and the replies to the H100's commands on one connection; without a limit the kernel
# queues hundreds of KB of video (it autotunes the send buffer to the path) and a reply, written after it, waits behind all of
# it. With the limit the unsent part stays short and a reply waits for at most the access unit being written plus this much.
# Linux only; elsewhere, or when the option is refused, nothing changes. HOLOMED_LINK_NOTSENT_LOWAT overrides it (0 = off).
NOTSENT_LOWAT_BYTES = 128 * 1024


def limit_unsent(sock):
    """Set TCP_NOTSENT_LOWAT on a worker-link socket (before or after the TLS wrap: same descriptor). Harmless when unsupported."""
    option = getattr(socket, 'TCP_NOTSENT_LOWAT', 25 if sys.platform.startswith('linux') else None)   # 25 on Linux
    try:
        size = int(os.environ.get('HOLOMED_LINK_NOTSENT_LOWAT', NOTSENT_LOWAT_BYTES))
    except ValueError:
        size = NOTSENT_LOWAT_BYTES
    if option is None or size <= 0:
        return False
    try:
        sock.setsockopt(socket.IPPROTO_TCP, option, size)
    except (OSError, AttributeError, ValueError):
        return False
    return True


def serialize_tls(sock):
    """Wrap a real TLS socket for reader/writer threads; plain sockets (tests, fixtures) pass through."""
    return SerializedTLS(sock) if isinstance(sock, ssl.SSLSocket) else sock


def _object(data):
    try:
        def pairs(items):
            d = {}
            for key, value in items:
                if key in d: raise ValueError('duplicate JSON key')
                d[key] = value
            return d
        obj = json.loads(data.decode('utf-8'), object_pairs_hook=pairs,
                         parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
        _json(obj, MAX_JSON)  # also rejects exponent overflow such as 1e999
    except (UnicodeError, ValueError, RecursionError) as e:
        raise ValueError('invalid JSON') from e
    if not isinstance(obj, dict): raise ValueError('expected JSON object')
    return obj


def _read(sock, size):
    data = bytearray()
    deadline = None
    while len(data) < size:
        started = time.monotonic()
        if deadline is not None and started >= deadline:
            raise socket.timeout('worker frame read timed out')
        try:
            part = sock.recv(size-len(data))
        except BlockingIOError as exc:
            # A concurrent TLS writer can leave recv temporarily unable to read.
            # Preserve partial framing; retry only would-block, never real errors.
            if exc.errno not in (errno.EAGAIN, errno.EWOULDBLOCK): raise
            timeout = sock.gettimeout()
            if timeout == 0: raise  # Preserve explicitly nonblocking semantics.
            if deadline is None and timeout is not None: deadline = started + timeout
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                raise socket.timeout('worker frame read timed out') from exc
            # Do not change the socket timeout: the writer shares this socket.
            # A short pause also bounds retry CPU when TLS keeps returning EAGAIN.
            time.sleep(.01 if remaining is None else min(.01, remaining))
            continue
        if not part: raise ConnectionError('truncated worker frame')
        data.extend(part)
        deadline = None  # As with recv, successful progress starts a fresh wait.
    return bytes(data)


def send_message(sock, message):
    if not isinstance(message, dict): raise ValueError('expected JSON object')
    data = _json(message, MAX_JSON)
    sock.sendall(struct.pack('!IB', len(data)+1, 1)+data)


def send_video(sock, meta, au):
    validate_meta(meta)
    if not isinstance(au, bytes) or not 0 < len(au) <= MAX_AU: raise ValueError('invalid AU size')
    data = _json(meta, MAX_METADATA)
    sock.sendall(struct.pack('!IBI', len(data)+len(au)+5, 2, len(data))+data+au)


def recv_message(sock):
    size, = struct.unpack('!I', _read(sock, 4))
    if size < 2 or size > MAX_AU + MAX_METADATA + 5: raise ValueError('invalid frame length')
    kind = _read(sock, 1)[0]
    if kind == 1:
        if size-1 > MAX_JSON: raise ValueError('JSON limit exceeded')
        return 'json', _object(_read(sock, size-1))
    if kind != 2 or size < 7: raise ValueError('invalid frame type')
    nh, = struct.unpack('!I', _read(sock, 4))
    na = size-5-nh
    if not 0 < nh <= MAX_METADATA or not 0 < na <= MAX_AU: raise ValueError('invalid AU lengths')
    meta = validate_meta(_object(_read(sock, nh)))
    return 'video', (meta, _read(sock, na))


def load_token(path):
    flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0)
    try:
        fd = os.open(path, flags)
        with os.fdopen(fd, 'r', encoding='utf-8') as f:
            st = os.fstat(f.fileno())
            if not stat.S_ISREG(st.st_mode) or stat.S_IMODE(st.st_mode) != 0o600:
                raise ValueError('worker token file must be a regular mode-0600 file')
            token = f.read(4097).strip()
    except (OSError, UnicodeError) as e:
        raise ValueError('cannot read worker token file') from e
    validate_token(token)
    return token


def validate_token(token):
    if not isinstance(token, str) or not 32 <= len(token.encode('utf-8')) <= 4096 or any(c.isspace() for c in token):
        raise ValueError('worker token requires at least 32 bytes and no whitespace')
    return token


def _int(d, k, minimum=0, maximum=2**63-1):
    v = d.get(k)
    if type(v) is not int or not minimum <= v <= maximum: raise ValueError('invalid '+k)


def _text(d, k):
    if not isinstance(d.get(k), str) or not 0 < len(d[k]) <= 256: raise ValueError('invalid '+k)


def identity(d):
    return d['stream_id'], d['session_id'], d['config_epoch']


def _identity(d):
    if not isinstance(d, dict): raise ValueError('expected object')
    _text(d, 'stream_id'); _text(d, 'session_id'); _int(d, 'config_epoch')
    try: uuid.UUID(d['session_id'])
    except ValueError as e: raise ValueError('invalid session_id') from e


def validate_meta(meta):
    _identity(meta); _int(meta, 'seq'); _int(meta, 'capture_monotonic_us')
    if 'decode_seq' in meta: _int(meta, 'decode_seq')
    if type(meta.get('keyframe')) is not bool: raise ValueError('invalid keyframe')
    _json(meta, MAX_METADATA)
    return meta


def validate_sam3_prompt(text):
    """Normalize the bounded text prompt shared by commands and stream settings."""
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 256:
        raise ValueError('sam3_prompt must be nonempty text of at most 256 characters')
    return text.strip()


def validate_stream(stream):
    _identity(stream)
    if type(stream.get('v')) is not int or stream['v'] != 1: raise ValueError('invalid version')
    if stream.get('codec') not in ('h264', 'hevc'): raise ValueError('invalid codec')
    _int(stream, 'width', 1, 16384); _int(stream, 'height', 1, 16384)
    fps = stream.get('fps')
    if type(fps) not in (int, float) or not math.isfinite(fps) or not 0 < fps <= 1000: raise ValueError('invalid fps')
    if stream.get('frame') != {'width':1920, 'height':1080}: raise ValueError('invalid inference dimensions')
    s = stream.get('settings')
    if not isinstance(s, dict): raise ValueError('invalid settings')
    if s.get('power') not in ('running', 'paused', 'off') or s.get('device') != 'cuda': raise ValueError('invalid power/device')
    _text(s, 'mask_model'); _text(s, 'counter_heads'); _int(s, 'min_rings', 0, 1000); _int(s, 'n', 1, 1000)
    for k in ('counter', 'masks'):
        if type(s.get(k)) is not bool: raise ValueError('invalid '+k)
    for k in ('count_period', 'mask_period'):
        v = s.get(k)
        if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 3600: raise ValueError('invalid '+k)
    if 'stale_after' in stream:
        value=stream['stale_after']
        if type(value) not in (int,float) or not math.isfinite(value) or value<=0:
            raise ValueError('invalid stale_after')
    if 'inference_enabled' in stream and type(stream['inference_enabled']) is not bool:
        raise ValueError('invalid inference_enabled')
    if 'forwarding' in stream and not isinstance(stream['forwarding'], dict): raise ValueError('invalid forwarding')
    _json(stream, MAX_JSON)
    checked = copy.deepcopy(stream)
    if 'sam3_prompt' in s:
        checked['settings']['sam3_prompt'] = validate_sam3_prompt(s['sam3_prompt'])
    return checked


def _finite_number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _coordinate(value):
    # The shared renderer converts polygons to OpenCV's signed int32 points.
    return _finite_number(value) and -(2**31) <= value <= 2**31-1


def validate_result_ack(ack):
    _identity(ack); _int(ack, 'seq'); _int(ack, 'capture_monotonic_us')
    uid=ack.get('uid')
    if not ((type(uid) is int and uid>=0) or (isinstance(uid,str) and 0<len(uid)<=256)):
        raise ValueError('invalid uid')
    if type(ack.get('accepted')) is not bool:raise ValueError('invalid result acceptance')
    remaining=ack.get('remaining_seconds')
    if not _finite_number(remaining) or remaining<0:raise ValueError('invalid result budget')
    _json(ack,MAX_METADATA)
    return ack


DISPLAY_STATES = ('ok', 'settling', 'check', 'held', 'unknown', 'alert')
DISPLAY_LEVELS = ('info', 'warn', 'alert')
ACTION_ID = re.compile(r'[a-z0-9][a-z0-9_.-]{0,63}')
LAYER_ID = re.compile(r'[a-z][a-z0-9_]{0,31}')
MAX_DISPLAY = 262144
MAX_STATE_DISPLAY = 16384
_DISPLAY_COLOR = re.compile(r'(?:c[0-7]|#[0-9a-fA-F]{6})')


def validate_display(display, scope='record'):
    """Check a bounded display without changing it; see docs/display.md."""
    def fail(reason):
        raise ValueError('display: ' + reason)

    def obj(value, path):
        if not isinstance(value, dict): fail(path + ' must be an object')

    def text(entry, key, low, high, path, pattern=None):
        value = entry.get(key)
        if not isinstance(value, str) or not low <= len(value) <= high:
            fail(path + ' ' + key + ' length/type')
        if pattern is not None and pattern.fullmatch(value) is None:
            fail(path + ' ' + key + ' format')

    def optional_text(entry, key, low, high, path):
        if key in entry: text(entry, key, low, high, path)

    def boolean(entry, key, path):
        if type(entry.get(key)) is not bool: fail(path + ' ' + key + ' must be boolean')

    def member(entry, key, values, path):
        if entry.get(key) not in values: fail(path + ' ' + key + ' invalid')

    def entries(value, maximum, path):
        if not isinstance(value, list) or len(value) > maximum:
            fail(path + ' list limit/type')
        for entry in value: obj(entry, path)
        return value

    def identified(name, maximum, pattern=None):
        rows = entries(display.get(name, []), maximum, name)
        seen = set()
        path = 'action' if name == 'actions' else name
        for row in rows:
            text(row, 'id', 1, 64 if name != 'layers' else 32, path, pattern)
            if row['id'] in seen: fail(name + ' ids must be unique')
            seen.add(row['id'])
        return rows

    def input_spec(spec):
        obj(spec, 'input')
        optional_text(spec, 'label', 1, 60, 'input')
        member(spec, 'kind', ('number', 'text', 'choice'), 'input')
        if spec['kind'] == 'number':
            for key in ('min', 'max', 'value'):
                if key in spec and not _finite_number(spec[key]): fail('input ' + key + ' must be finite')
            if 'min' in spec and 'max' in spec and spec['min'] > spec['max']:
                fail('input min above max')
            if 'integer' in spec: boolean(spec, 'integer', 'input')
        elif spec['kind'] == 'text':
            if 'max_len' in spec and (type(spec['max_len']) is not int or not 1 <= spec['max_len'] <= 120):
                fail('input max_len must be an integer in 1..120')
        else:
            choices = entries(spec.get('choices'), 12, 'input choices')
            if not choices: fail('input choices must not be empty')
            for choice in choices:
                text(choice, 'value', 1, 64, 'input choices')
                text(choice, 'label', 1, 40, 'input choices')

    if scope not in ('record', 'state'): fail('scope must be record or state')
    obj(display, 'display')
    if type(display.get('v')) is not int or display['v'] != 1: fail('version must be 1')
    if scope == 'state':
        for key in ('shapes', 'rows', 'layers'):
            if key in display: fail(key + ' not allowed in state scope')

    if 'headline' in display:
        headline = display['headline']
        obj(headline, 'headline')
        text(headline, 'label', 1, 40, 'headline')
        text(headline, 'value', 0, 12, 'headline')
        member(headline, 'state', DISPLAY_STATES, 'headline')
        optional_text(headline, 'note', 0, 120, 'headline')

    layers = identified('layers', 8, LAYER_ID)
    for layer in layers:
        text(layer, 'title', 1, 40, 'layers')
        boolean(layer, 'on', 'layers')
        optional_text(layer, 'note', 0, 100, 'layers')
    layer_ids = {layer['id'] for layer in layers}
    shapes = entries(display.get('shapes', []), 400, 'shapes')
    total_points = 0
    for shape in shapes:
        member(shape, 'kind', ('polygon', 'box', 'point'), 'shapes')
        pts = shape.get('pts')
        low, high = {'polygon': (3, 256), 'box': (2, 2), 'point': (1, 1)}[shape['kind']]
        if not isinstance(pts, list) or not low <= len(pts) <= high: fail('shapes points count/type')
        total_points += len(pts)
        if total_points > 12000: fail('shapes total points limit')
        for pair in pts:
            if (not isinstance(pair, list) or len(pair) != 2 or
                    any(not _finite_number(x) or not -8192 <= x <= 8192 for x in pair)):
                fail('shapes coordinate must be a finite pair in -8192..8192')
        color = shape.get('color')
        if not isinstance(color, str) or (color not in DISPLAY_STATES and _DISPLAY_COLOR.fullmatch(color) is None):
            fail('shapes color invalid')
        optional_text(shape, 'label', 1, 24, 'shapes')
        if 'label_state' in shape: member(shape, 'label_state', DISPLAY_STATES, 'shapes')
        if 'layer' in shape:
            text(shape, 'layer', 1, 32, 'shapes', LAYER_ID)
            if shape['layer'] not in layer_ids: fail('shapes layer must be declared')
        if 'dash' in shape: boolean(shape, 'dash', 'shapes')
        if 'row' in shape: text(shape, 'row', 1, 64, 'shapes')
        optional_text(shape, 'note', 1, 12, 'shapes')

    rows = identified('rows', 64)
    row_ids = {row['id'] for row in rows}
    for shape in shapes:
        if 'row' in shape and shape['row'] not in row_ids: fail('shapes row must name a row of this display')
    for row in rows:
        text(row, 'title', 1, 60, 'rows')
        text(row, 'value', 0, 12, 'rows')
        member(row, 'state', DISPLAY_STATES, 'rows')
        optional_text(row, 'note', 0, 160, 'rows')
        for detail in entries(row.get('details', []), 6, 'rows details'):
            text(detail, 'label', 1, 40, 'rows details')
            text(detail, 'text', 0, 120, 'rows details')

    for banner in identified('banners', 4):
        member(banner, 'level', DISPLAY_LEVELS, 'banners')
        text(banner, 'text', 1, 200, 'banners')
        if 'notify' in banner: boolean(banner, 'notify', 'banners')

    for action in identified('actions', 4 if scope == 'state' else 6, ACTION_ID):
        text(action, 'label', 1, 28, 'action')
        optional_text(action, 'confirm', 1, 160, 'action')
        if 'enabled' in action: boolean(action, 'enabled', 'action')
        if 'input' in action: input_spec(action['input'])

    try:
        _json(display, MAX_STATE_DISPLAY if scope == 'state' else MAX_DISPLAY)
    except ValueError as error:
        fail('size limit exceeded' if str(error) == 'JSON limit exceeded' else 'invalid JSON')
    return display


def validate_workers(workers):
    """Check the viewer's optional worker menu, preserving order and unknown keys."""
    def fail(reason):
        raise ValueError('workers: ' + reason)

    if not isinstance(workers, list) or len(workers) > 8: fail('list limit/type')
    seen = set()
    selected = 0
    for worker in workers:
        if not isinstance(worker, dict): fail('entry must be an object')
        for key, low, high in (('id', 1, 256), ('label', 1, 60), ('note', 0, 120)):
            if key == 'note' and key not in worker: continue
            value = worker.get(key)
            if not isinstance(value, str) or not low <= len(value) <= high: fail(key + ' length/type')
        if worker['id'] in seen: fail('ids must be unique')
        seen.add(worker['id'])
        if worker.get('state') not in ('active', 'idle', 'lost'): fail('state invalid')
        selected += worker['state'] != 'idle'
        if selected > 1: fail('at most one non-idle worker')
    return workers


_DISPLAY_DROPS = set()


def validate_result(result):
    _identity(result); _int(result, 'seq'); _int(result, 'capture_monotonic_us')
    if type(result.get('v')) is not int or result['v'] != 1: raise ValueError('invalid version')
    if result.get('frame') != {'width':1920, 'height':1080}: raise ValueError('invalid frame dimensions')
    _int(result, 'n_inst', 0, 100000)
    if type(result.get('counter')) is not bool: raise ValueError('invalid counter')
    for key in ('mask_model', 'counter_heads'): _text(result, key)
    uid = result.get('uid')
    if not ((type(uid) is int and uid >= 0) or (isinstance(uid, str) and 0 < len(uid) <= 256)):
        raise ValueError('invalid uid')
    for key in ('classes', 't_ms'):
        if not isinstance(result.get(key), dict): raise ValueError('invalid '+key)
    for key in ('stacks', 'instances'):
        rows = result.get(key)
        if not isinstance(rows, list) or len(rows) > 10000: raise ValueError('invalid '+key)
        for row in rows:
            if not isinstance(row, dict): raise ValueError('invalid '+key+' entry')
            if key == 'instances':
                _int(row, 'class_id', 0, 2**31-1)
                _text(row, 'name')
                if not _finite_number(row.get('score')): raise ValueError('invalid instance score')
                box = row.get('xyxy')
                if not isinstance(box, list) or len(box) != 4 or any(not _coordinate(x) for x in box):
                    raise ValueError('invalid instance xyxy')
            else:
                _int(row, 'track')
                for flag in ('skipped', 'occluded'):
                    if flag in row and type(row[flag]) is not bool: raise ValueError('invalid stack '+flag)
                if row.get('shown') is not None and not _finite_number(row['shown']):
                    raise ValueError('invalid stack shown')
            polys = row.get('polys')
            if not isinstance(polys, list) or len(polys) > 10000: raise ValueError('invalid polygons')
            for polygon in polys:
                if not isinstance(polygon, list) or len(polygon) > 100000: raise ValueError('invalid polygon')
                for pair in polygon:
                    if not isinstance(pair, list) or len(pair) != 2 or any(not _coordinate(x) for x in pair):
                        raise ValueError('invalid polygon coordinate')
    if 'display' in result:
        try:
            validate_display(result['display'])
        except ValueError as exc:
            import logging
            reason = str(exc)
            result.pop('display')
            if reason not in _DISPLAY_DROPS:
                _DISPLAY_DROPS.add(reason)
                logging.getLogger(__name__).warning('display dropped: %s', reason)
    _json(result, MAX_JSON)
    return result


def validate_state(state):
    _identity(state)
    if type(state.get('ready')) is not bool: raise ValueError('invalid readiness')
    for k in ('runtime', 'models', 'power', 'toggles'):
        if not isinstance(state.get(k), dict): raise ValueError('invalid state '+k)
    if state.get('error') is not None and not isinstance(state['error'], str): raise ValueError('invalid state error')
    _json(state, MAX_JSON)
    return state


def validate_streams(streams):
    if not isinstance(streams, dict) or len(streams) > 3: raise ValueError('at most three streams are allowed')
    result = {}
    for feed, stream in streams.items():
        checked = validate_stream(stream)
        if feed != checked['stream_id']: raise ValueError('stream key must equal stream_id')
        result[feed] = checked
    _json(result, MAX_JSON)
    return result


COMMAND_OPS = frozenset(('portal', 'configure_source', 'power', 'toggle', 'counter', 'mask_model', 'sam3_prompt', 'device', 'record',
                         'record_config', 'snapshot', 'video', 'state', 'action', 'ptz'))

# PTZ (circle mode). Only the 20x camera may ever be moved: the 5x camera and the RealSense are not in this list,
# and nothing else in the code names a camera that can move.
PTZ_FEEDS = ('ptz20x',)
PTZ_FEED_ALIASES = {'cam129': 'ptz20x'}
PTZ_DURATIONS = (4, 8, 15)
PTZ_DURATION_RANGE = (3, 30)
PTZ_MIN_BOX_WIDTH = .03
PTZ_MAX_TTL_MS = 2000


def validate_command(message):
    if not isinstance(message, dict): raise ValueError('invalid command')
    command_id = message.get('id')
    if not ((type(command_id) is int and 0 <= command_id < 2**63) or
            (isinstance(command_id, str) and 0 < len(command_id) <= 128)):
        raise ValueError('invalid command id')
    _text(message, 'feed_id')
    if not isinstance(message.get('op'), str) or message['op'] not in COMMAND_OPS: raise ValueError('unsupported command')
    if not isinstance(message.get('args'), dict): raise ValueError('invalid command args')
    _json(message, MAX_METADATA)
    checked = copy.deepcopy(message)
    if checked['op'] == 'action':
        validate_action_args(checked['args'])
    if checked['op'] == 'ptz':
        validate_ptz_command(checked['feed_id'], checked['args'])
    if checked['op'] == 'sam3_prompt':
        checked['args']['text'] = validate_sam3_prompt(checked['args'].get('text'))
    return checked


def validate_action_args(args):
    if not isinstance(args, dict):
        raise ValueError('invalid action args')
    aid = args.get('id')
    if not isinstance(aid, str) or ACTION_ID.fullmatch(aid) is None:
        raise ValueError('invalid action id')
    if 'feed' in args and args['feed'] is not None:
        if not isinstance(args['feed'], str) or not 1 <= len(args['feed']) <= 256:
            raise ValueError('invalid action feed')
    if 'value' in args:
        value = args['value']
        if not (_finite_number(value) or (isinstance(value, str) and len(value) <= 240)):
            raise ValueError('invalid action value')
    _json(args, MAX_METADATA)
    return args


NOTE_MAX = 999


def validate_annotate_args(args):
    """The args of the viewer command `annotate` (docs/display.md, notes). Returns a normalized copy:
    feed, island, value (int 0..NOTE_MAX, or None to clear) and seq (the labels seq the operator saw, or None)."""
    if not isinstance(args, dict):
        raise ValueError('invalid annotate args')
    for key in ('feed', 'island'):
        if not isinstance(args.get(key), str) or not 1 <= len(args[key]) <= (256 if key == 'feed' else 64):
            raise ValueError('invalid annotate ' + key)
    if 'value' not in args:
        raise ValueError('annotate needs a value (a number, or null to clear)')
    value = args['value']
    if value is not None and (type(value) is not int or not 0 <= value <= NOTE_MAX):
        raise ValueError(f'annotate value must be an integer 0..{NOTE_MAX} or null')
    seq = args.get('seq')
    if seq is not None and (type(seq) is not int or not 0 <= seq < 2**63):
        raise ValueError('invalid annotate seq')
    return dict(feed=args['feed'], island=args['island'], value=value, seq=seq)


INK_STROKES, INK_POINTS, INK_LIVE, INK_LIVE_POINTS = 8, 512, 64, 8192
INK_RAW_POINTS = 1024                  # accepted on the wire, then simplified to INK_POINTS; the link takes 256 KB a message


def validate_ink_args(args):
    """The args of the viewer command `ink` (docs/display.md, ink). Returns a normalized copy: feed, do (add|undo|clear),
    strokes (add only: 1..INK_STROKES lists of 2..INK_RAW_POINTS [x, y] in 0..1, clamped), color and seq (or None)."""
    if not isinstance(args, dict):
        raise ValueError('invalid ink args')
    if not isinstance(args.get('feed'), str) or not 1 <= len(args['feed']) <= 256:
        raise ValueError('invalid ink feed')
    if args.get('do') not in ('add', 'undo', 'clear'):
        raise ValueError('ink do must be add, undo or clear')
    color = args.get('color', 'accent')
    if not isinstance(color, str) or (color != 'accent' and color not in DISPLAY_STATES and _DISPLAY_COLOR.fullmatch(color) is None):
        raise ValueError('invalid ink color')
    seq = args.get('seq')
    if seq is not None and (type(seq) is not int or not 0 <= seq < 2**63):
        raise ValueError('invalid ink seq')
    strokes = []
    if args['do'] == 'add':
        raw = args.get('strokes')
        if not isinstance(raw, list) or not 1 <= len(raw) <= INK_STROKES:
            raise ValueError(f'ink add takes 1..{INK_STROKES} strokes')
        for stroke in raw:
            if not isinstance(stroke, list) or not 2 <= len(stroke) <= INK_RAW_POINTS:
                raise ValueError(f'an ink stroke takes 2..{INK_RAW_POINTS} points')
            points = []
            for pair in stroke:
                if (not isinstance(pair, list) or len(pair) != 2 or
                        any(not _finite_number(v) or not -1e-6 <= v <= 1 + 1e-6 for v in pair)):
                    raise ValueError('ink points must be [x, y] pairs within 0..1')
                points.append([min(1., max(0., float(v))) for v in pair])
            strokes.append(points)
    return dict(feed=args['feed'], do=args['do'], strokes=strokes, color=color, seq=seq)


def _unit(args, key):
    value = args.get(key, 0)
    if not _finite_number(value) or not -1 <= value <= 1:
        raise ValueError('invalid ptz ' + key + ': a number from -1 to 1')
    return value


def validate_ptz_command(feed_id, args):
    """The worker-link PTZ command: {do: velocity|stop|back, pan, tilt, zoom, ttl_ms}.

    Only the 20x feed is a PTZ feed. velocity needs ttl_ms (1..2000: the camera stops itself when it runs out) and
    takes pan, tilt, zoom in [-1, 1] (default 0); stop and back (go to the configured home preset) take nothing else.
    Unknown keys are refused. No command writes a preset on the camera.
    """
    if feed_id not in PTZ_FEEDS:
        raise ValueError('ptz: unknown or non-PTZ feed')
    if not isinstance(args, dict):
        raise ValueError('invalid ptz args')
    do = args.get('do')
    if do not in ('velocity', 'stop', 'back'):
        raise ValueError('invalid ptz do')
    allowed = {'do', 'pan', 'tilt', 'zoom', 'ttl_ms'} if do == 'velocity' else {'do'}
    if set(args) - allowed:
        raise ValueError('invalid ptz args for ' + do)
    if do == 'velocity':
        for key in ('pan', 'tilt', 'zoom'):
            _unit(args, key)
        _int(args, 'ttl_ms', 1, PTZ_MAX_TTL_MS)
    return args


def validate_ptz_tablet_args(args):
    """The tablet's PTZ command (op "ptz"): do circle (box, duration_s, seq), back or stop, for feed ptz20x.

    The box is [x0, y0, x1, y1] normalized to the source frame, inside [0, 1], at least 3 % of the width. Returns
    (canonical feed, args). The cloud portal answers the tablet itself and never forwards this message.
    """
    if not isinstance(args, dict):
        raise ValueError('invalid ptz args')
    feed = args.get('feed')
    feed = PTZ_FEED_ALIASES.get(feed, feed)
    if feed not in PTZ_FEEDS:
        raise ValueError('only the 20x camera can be moved')
    do = args.get('do')
    if do not in ('circle', 'back', 'stop'):
        raise ValueError('invalid ptz do')
    allowed = {'feed', 'do', 'box', 'duration_s', 'seq'} if do == 'circle' else {'feed', 'do'}
    if set(args) - allowed:
        raise ValueError('invalid ptz args for ' + do)
    if do == 'circle':
        box = args.get('box')
        if (not isinstance(box, list) or len(box) != 4 or any(not _finite_number(v) or not 0 <= v <= 1 for v in box)
                or box[2] <= box[0] or box[3] <= box[1]):
            raise ValueError('ptz box must be [x0, y0, x1, y1] inside the frame (0 to 1)')
        if box[2] - box[0] < PTZ_MIN_BOX_WIDTH:
            raise ValueError('the circled region is too small')
        duration = args.get('duration_s')
        if not _finite_number(duration) or not PTZ_DURATION_RANGE[0] <= duration <= PTZ_DURATION_RANGE[1]:
            raise ValueError('ptz duration_s must be 3 to 30')
        if 'seq' in args:
            _int(args, 'seq', 0)
    return feed, args


def validate_action(message):
    if not isinstance(message, dict) or message.get('type') != 'action':
        raise ValueError('invalid action message')
    _text(message, 'id')
    if len(message['id']) > 128:
        raise ValueError('invalid action request id')
    if 'feed_id' not in message:
        raise ValueError('invalid action feed')
    args = dict(id=message.get('action'), feed=message['feed_id'])
    if 'value' in message:
        args['value'] = message['value']
    validate_action_args(args)
    _json(message, MAX_METADATA)
    return message


def validate_action_reply(message):
    if not isinstance(message, dict) or message.get('type') != 'action_reply':
        raise ValueError('invalid action reply')
    _text(message, 'id')
    if len(message['id']) > 128:
        raise ValueError('invalid action request id')
    if type(message.get('ok')) is not bool:
        raise ValueError('invalid action reply ok')
    for key in ('message', 'error'):
        if key in message and (not isinstance(message[key], str) or len(message[key]) > 200):
            raise ValueError('invalid action reply ' + key)
    if not message['ok'] and not message.get('error'):
        raise ValueError('invalid action reply error')
    _json(message, MAX_METADATA)
    return message
