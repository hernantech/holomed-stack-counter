"""Loopback bridge to isolated inference engines (contract `holomed-engine/1`).

An engine is a separate local process (TrayVision, later the needle box, ...)
that takes one raw BGR frame per request and returns instances with optional
per-instance and image counts. This module owns the transport, the contract
checks, island tracks and the mapping into the worker's update record, where
each counted instance becomes a legacy-shaped `stacks[]` row so deployed
clients draw per-island counts unchanged. No torch imports belong here.
Contract and how to add an engine: docs/engines.md.
"""
import copy
import hashlib
import http.client
import json
import math
import logging
import os
import re
import time
import threading
import uuid
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter

from . import protocol as P
from .campaign import RetryableCampaignError
from .engine_vote import parse_polygon, parse_vote

SCHEMA = 'holomed-engine/1'
PREFIX = 'engine_'
NAME = re.compile(r'[a-z][a-z0-9]{0,31}')
MODEL = re.compile(r'[a-z0-9][a-z0-9_]{0,63}')
TASKS = ('segmentation', 'classification', 'count')
ALERT_LEVELS = ('info', 'warn', 'alert')
MAX_ALERTS = 8
GRID = (1920, 1080)  # every record's overlay grid (the worker's result frame)
MAX_ENGINES, MAX_MODELS, MAX_ACCEPTS, MAX_CLASSES = 8, 64, 8, 256
MAX_RESPONSE = 16 * 1024 * 1024
MAX_INSTANCES, MAX_POLYS, MAX_POINTS = 2000, 256, 4096
SOFT_RECORD, HARD_RECORD = 1024 * 1024, int(3.5 * 1024 * 1024)  # worker JSON limit is 4 MB
CATALOG_TTL, META_TIMEOUT, DEFAULT_TIMEOUT = 15., 2., 60.


def check_action_value(action, value):
    """Enforce the offered input again at the worker boundary."""
    if action.get('enabled', True) is False:
        raise ValueError('this action is disabled')
    spec = action.get('input')
    if not spec:
        if value is not None:
            raise ValueError('this action takes no value')
        return
    kind = spec['kind']
    if kind == 'number':
        if (not _finite(value) or (spec.get('integer') and value != int(value))
                or ('min' in spec and value < spec['min']) or ('max' in spec and value > spec['max'])):
            raise ValueError('invalid action number')
    elif kind == 'text':
        if not isinstance(value, str) or not value.strip() or len(value) > spec.get('max_len', 120):
            raise ValueError('invalid action text')
    elif kind == 'choice':
        if not isinstance(value, str) or value not in [c['value'] for c in spec['choices']]:
            raise ValueError('invalid action choice')


class CaseRegistry:
    """Process-wide feed identity, independent of engine/link sessions."""
    def __init__(self, idle_s=1800.0, clock=time.monotonic):
        if not math.isfinite(idle_s) or idle_s <= 0:
            raise ValueError('HOLOMED_CASE_IDLE_S must be positive and finite')
        self.idle_s, self.clock = idle_s, clock
        self.cases = {}
        self.lock = threading.Lock()

    def current(self, feed):
        with self.lock:
            now = self.clock()
            case, last = self.cases.get(feed, (None, now))
            if case is None or now - last > self.idle_s:
                case = uuid.uuid4().hex
            self.cases[feed] = (case, now)
            return case

    def new(self, feed):
        with self.lock:
            case = uuid.uuid4().hex
            self.cases[feed] = (case, self.clock())
            return case


CASES = CaseRegistry(float(os.environ.get('HOLOMED_CASE_IDLE_S', '1800')))


class RetryableEngineError(RetryableCampaignError):
    """No result was accepted; keep the feed alive and retry a newer frame."""
    def __init__(self, message, retry_after=None):
        super().__init__(message)
        if retry_after is not None:
            self.retry_after = retry_after


def is_engine(model_id):
    return isinstance(model_id, str) and model_id.startswith(PREFIX)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _count_value(value):
    return value is None or (type(value) is int and value >= 0)


def _reject_constant(token):
    raise ValueError(f'non-finite JSON token {token}')


def check_url(url):
    """Loopback plain-HTTP origin only: camera pixels must never leave the host."""
    u = urllib.parse.urlsplit(url)
    try:
        port = u.port
    except ValueError:
        port = None
    if (u.scheme != 'http' or u.hostname not in ('127.0.0.1', 'localhost', '::1') or not port
            or u.username or u.password or u.path or u.query or u.fragment):
        raise ValueError('engine endpoint must be a loopback http://host:port URL')
    return url


def parse_engines(spec):
    """`name=http://127.0.0.1:PORT[,name2=...]` -> {name: url}; empty spec = no engines."""
    engines = {}
    for entry in (spec or '').split(','):
        entry = entry.strip()
        if not entry:
            continue
        name, sep, url = entry.partition('=')
        name, url = name.strip(), url.strip().rstrip('/')
        if not sep or not NAME.fullmatch(name) or name == 'campaign':
            raise ValueError(f'HOLOMED_ENGINES: invalid engine name {name[:40]!r} (want [a-z][a-z0-9]{{0,31}}, not campaign)')
        if name in engines:
            raise ValueError(f'HOLOMED_ENGINES: duplicate engine name {name!r}')
        try:
            engines[name] = check_url(url)
        except ValueError as exc:
            raise ValueError(f'HOLOMED_ENGINES: {name}: {exc}') from None
    if len(engines) > MAX_ENGINES:
        raise ValueError(f'HOLOMED_ENGINES: at most {MAX_ENGINES} engines')
    return engines


def frame_identity(meta):
    """Same recipe as the campaign bridge: opaque, unique per decoded frame."""
    return 'holomed-' + hashlib.sha256(json.dumps(
        {k: meta[k] for k in ('stream_id', 'session_id', 'config_epoch', 'seq', 'capture_monotonic_us')},
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def _trim(value, depth=0):
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value[:500]
    if isinstance(value, (int, float)):
        return value if math.isfinite(value) else None
    if depth >= 4:
        return None
    if isinstance(value, list):
        return [_trim(v, depth + 1) for v in value[:32]]
    if isinstance(value, dict):
        return {str(k)[:64]: _trim(v, depth + 1) for k, v in list(value.items())[:64]}
    return None


def validate_health(raw):
    """§1.2: schema, ready and error are required; the rest is trimmed and passed through."""
    error = raw.get('error')
    if raw.get('schema') != SCHEMA or type(raw.get('ready')) is not bool or not (error is None or isinstance(error, str)):
        raise ValueError('invalid engine health')
    health = _trim({k: v for k, v in raw.items() if k != 'log_tail'})
    tail = raw.get('log_tail')
    if isinstance(tail, list):
        health['log_tail'] = [str(line)[:500] for line in tail[-4:]]
    return health


def validate_catalog(raw):
    """§1.1 -> dict(engine=dict(name, version, source), models=[normalized model dicts])."""
    if raw.get('schema') != SCHEMA:
        raise ValueError(f'unsupported engine schema {str(raw.get("schema"))[:40]!r}')
    engine = raw.get('engine')
    if not isinstance(engine, dict) or not isinstance(engine.get('name'), str) or not NAME.fullmatch(engine['name']):
        raise ValueError('invalid engine name')
    version = engine.get('version', '')
    if not isinstance(version, str) or len(version) > 64:
        raise ValueError('invalid engine version')
    models = raw.get('models')
    if not isinstance(models, list) or len(models) > MAX_MODELS:
        raise ValueError('invalid engine model list')
    seen, out = set(), []
    for m in models:
        mid = m.get('id') if isinstance(m, dict) else None
        if not isinstance(mid, str) or not MODEL.fullmatch(mid) or mid in seen:
            raise ValueError(f'invalid or duplicate model id {str(mid)[:70]!r}')
        seen.add(mid)

        def bad(field):
            return ValueError(f'model {mid}: invalid {field}')
        label = m.get('label', mid)
        if not isinstance(label, str) or not 0 < len(label) <= 240:
            raise bad('label')
        if m.get('task') not in TASKS:
            raise bad('task')
        spec = m.get('input')
        accepts = spec.get('accepts') if isinstance(spec, dict) else None
        if (not isinstance(accepts, list) or not 0 < len(accepts) <= MAX_ACCEPTS or spec.get('color') != 'bgr8'
                or any(not isinstance(a, list) or len(a) != 2 or any(type(v) is not int or not 0 < v <= 16384 for v in a)
                       for a in accepts)):
            raise bad('input')
        classes = m.get('classes')
        if (not isinstance(classes, list) or not 0 < len(classes) <= MAX_CLASSES or len(set(map(str, classes))) != len(classes)
                or any(not isinstance(c, str) or not 0 < len(c) <= 64 for c in classes)):
            raise bad('classes')
        counting = m.get('counting', {})
        if not isinstance(counting, dict) or any(type(counting.get(k, False)) is not bool for k in ('per_instance', 'image')):
            raise bad('counting')
        reason = m.get('reason', '')
        if type(m.get('enabled')) is not bool or not isinstance(reason, str) or len(reason) > 240:
            raise bad('enabled/reason')
        q = m.get('qualification', '')
        if not (isinstance(q, str) or (isinstance(q, dict) and isinstance(q.get('status'), str)
                                       and isinstance(q.get('reason', ''), str)
                                       and type(q.get('deployable', False)) is bool)):
            raise bad('qualification')
        # Optional additions (spec 6.1, 8.2). A bad vote or scene block disables only this model's row.
        problems, vote, polygon = [], None, None
        if counting.get('vote') is not None:
            try:
                vote = parse_vote(counting['vote'])
            except ValueError as exc:
                problems.append(f'invalid vote block: {exc}')
        try:
            polygon = parse_polygon(m.get('scene'))
        except ValueError as exc:
            problems.append(f'invalid scene block: {exc}')
        artifacts = m.get('artifacts')
        artifacts = {str(k)[:128]: str(v)[:128] for k, v in list(artifacts.items())[:64]} if isinstance(artifacts, dict) else None
        actions = m.get('actions', [])
        try:
            P.validate_display(dict(v=1, actions=actions))
            if len(actions) > 4 or any(len(a['id']) > 48 for a in actions):
                raise ValueError('at most 4 actions with ids at most 48 characters')
        except ValueError as exc:
            logging.getLogger(__name__).warning('engine %s: actions ignored: %s', engine['name'], exc)
            actions = []
        out.append(dict(id=mid, actions=copy.deepcopy(actions), label=label, task=m['task'], accepts=[list(a) for a in accepts], classes=list(classes),
                        counting=dict(per_instance=counting.get('per_instance', False), image=counting.get('image', False)),
                        enabled=m['enabled'], reason=reason, qualification=_trim(q),
                        vote=vote, scene_polygon=polygon, artifacts=artifacts, problems=problems))
    return dict(engine=dict(name=engine['name'], version=version, source=str(engine.get('source', ''))[:240]), models=out)


def validate_response(raw, model, model_id, identity, width, height):
    """§1.4. Any failure is a contract violation: nothing from the response is accepted."""
    def bad(why):
        return ValueError(f'engine contract violation: {why}')
    if raw.get('schema') != SCHEMA:
        raise bad('schema')
    if raw.get('model_id') != model_id:
        raise bad('model_id does not match the request')
    if raw.get('frame_identity') != identity:
        raise bad('frame_identity does not match the request')
    metadata = raw.get('metadata')
    if not isinstance(metadata, dict) or metadata.get('coordinate_space') != 'input_pixels':
        raise bad('metadata.coordinate_space must be input_pixels')
    if metadata.get('input_wh') != [width, height]:
        raise bad('metadata.input_wh does not match the sent frame')
    classes, counting = model['classes'], model['counting']
    instances = raw.get('instances')
    if not isinstance(instances, list) or len(instances) > MAX_INSTANCES:
        raise bad('instances')
    ids = set()
    for item in instances:
        if not isinstance(item, dict):
            raise bad('instance is not an object')
        iid = item.get('id')
        if type(iid) is not int or iid < 0 or iid in ids:
            raise bad('instance id must be a unique int >= 0')
        ids.add(iid)
        name = item.get('class_name')
        if not isinstance(name, str) or name not in classes:
            raise bad(f'class_name {str(name)[:64]!r} is not in the model classes')
        if 'class_id' in item and (type(item['class_id']) is not int or item['class_id'] != classes.index(name)):
            raise bad('class_id does not match class_name')
        score = item.get('score')
        if not _finite(score) or not 0 <= score <= 1:
            raise bad('score must be a finite number in [0, 1]')
        box = item.get('xyxy')
        if not isinstance(box, list) or len(box) != 4 or not all(_finite(v) for v in box):
            raise bad('xyxy')
        x0, y0, x1, y1 = box
        if not (-1 <= x0 <= x1 <= width + 1 and -1 <= y0 <= y1 <= height + 1):
            raise bad('xyxy outside the input frame')
        polys = item.get('polys')
        if not isinstance(polys, list) or len(polys) > MAX_POLYS:
            raise bad('polys')
        for poly in polys:
            if (not isinstance(poly, list) or not 3 <= len(poly) <= MAX_POINTS
                    or any(not isinstance(p, list) or len(p) != 2 or not _finite(p[0]) or not _finite(p[1]) for p in poly)):
                raise bad('polygon must have 3..4096 finite [x, y] points')
        centre, area = item.get('centre'), item.get('area')
        if centre is not None and (not isinstance(centre, list) or len(centre) != 2 or not all(_finite(v) for v in centre)):
            raise bad('centre')
        if area is not None and (not _finite(area) or area < 0):
            raise bad('area')
        if item.get('attrs') is not None and not isinstance(item['attrs'], dict):
            raise bad('attrs')
        # An instance with `count` is a counted region (a stack row); one without it is drawn only.
        if 'count' in item:
            count = item['count']
            if not counting['per_instance']:
                raise bad('instance count from a model without per-instance counting')
            if (not isinstance(count, dict) or 'value' not in count or not _count_value(count['value'])
                    or not isinstance(count.get('source', ''), str)):
                raise bad('instance count must be {"value": int >= 0 or null, "source": str}')
            for key in ('held', 'provisional'):
                if key in count and type(count[key]) is not bool:
                    raise bad(f'count.{key} must be bool')
    if 'alerts' in raw:
        alerts = raw['alerts']
        if not isinstance(alerts, list) or len(alerts) > MAX_ALERTS:
            raise bad('alerts must be a list of at most 8 entries')
        for alert in alerts:
            if (not isinstance(alert, dict) or alert.get('level') not in ALERT_LEVELS
                    or not isinstance(alert.get('text'), str) or not 1 <= len(alert['text']) <= 240
                    or ('id' in alert and (not isinstance(alert['id'], str) or not 1 <= len(alert['id']) <= 64))):
                raise bad('invalid alert')
    count = raw.get('count')
    if counting['image']:
        if (not isinstance(count, dict) or 'value' not in count or not _count_value(count['value'])
                or not isinstance(count.get('kind', ''), str)):
            raise bad('image count must be {"value": int >= 0 or null, "kind": str}')
    elif count is not None:
        raise bad('image count from a model without image counting')
    timings = raw.get('timings_ms', {})
    if not isinstance(timings, dict) or not all(_finite(v) for v in timings.values()):
        raise bad('timings_ms must be an object of finite numbers')
    echo = raw.get('engine')
    if echo is not None and (not isinstance(echo, dict) or not all(isinstance(echo.get(k, ''), str) for k in ('name', 'version'))
                             or echo.get('name', model.get('engine')) != model.get('engine')):
        raise bad('engine echo must be {"name": the engine name, "version": str}')
    try:  # also catches 1e999 overflow inside free-form metadata/attrs
        json.dumps(raw, allow_nan=False)
    except ValueError:
        raise bad('response is not JSON-finite') from None
    return raw


class EngineClient:
    """One engine process: bounded loopback HTTP, error mapping, contract checks."""
    def __init__(self, name, url, timeout=DEFAULT_TIMEOUT):
        self.name, self.url, self.timeout = name, check_url(url.rstrip('/')), timeout

    def _http_error(self, exc):
        text = exc.read(4096).decode('utf-8', errors='replace') if exc.fp else ''
        try:
            body = json.loads(text)
        except ValueError:
            body = None
        code = str(body.get('error', ''))[:64] if isinstance(body, dict) else ''
        detail = str(body.get('detail', '') if isinstance(body, dict) else text)[:240]
        what = f'HTTP {exc.code} {code}'.strip() + (f': {detail}' if detail else '')
        if exc.code >= 500:
            retry_after = None
            try:  # optional Retry-After seconds, clamped to 1..30
                retry_after = min(30., max(1., float(exc.headers.get('Retry-After'))))
            except (TypeError, ValueError):
                pass
            if exc.code == 503 and code == 'not_ready':
                message = f'engine {self.name} warming up (not_ready)'
            elif exc.code == 503 and code == 'inference_busy':
                message = f'engine {self.name} busy (inference_busy)'
            else:
                message = f'engine {self.name} error ({what})'
            return RetryableEngineError(message + '; retrying a newer frame', retry_after)
        return RuntimeError(f'engine {self.name} rejected the request ({what})')

    def _request(self, path, body=None, headers=None, timeout=META_TIMEOUT):
        request = urllib.request.Request(self.url + path, data=body, headers=headers or {})
        # Local only, and frames must never pass through a system proxy.
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            with opener.open(request, timeout=timeout) as response:
                data = response.read(MAX_RESPONSE + 1)
        except urllib.error.HTTPError as exc:
            raise self._http_error(exc) from exc
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            reason = str(getattr(exc, 'reason', '') or exc)[:160] or type(exc).__name__
            raise RetryableEngineError(f'engine {self.name} unavailable ({reason}); retrying a newer frame') from exc
        if len(data) > MAX_RESPONSE:
            raise ValueError(f'engine contract violation: {self.name} response exceeds 16 MB')
        try:
            result = json.loads(data, parse_constant=_reject_constant)
        except (ValueError, RecursionError) as exc:
            raise ValueError(f'engine contract violation: invalid JSON from {self.name} ({str(exc)[:120]})') from exc
        if not isinstance(result, dict):
            raise ValueError(f'engine contract violation: {self.name} response is not a JSON object')
        return result

    def models(self):
        return validate_catalog(self._request('/models'))

    def health(self):
        return validate_health(self._request('/health'))

    def action(self, model, action_id, value=None, case_id=None):
        body = dict(schema=SCHEMA, model_id=model['model_id'], action=action_id)
        if value is not None:
            body['value'] = value
        headers = {'Content-Type': 'application/json'}
        if case_id is not None:
            headers['X-Case-ID'] = case_id
        try:
            response = self._request('/action', json.dumps(body, allow_nan=False).encode(), headers, timeout=2.)
        except Exception as exc:
            if isinstance(exc.__cause__, urllib.error.HTTPError) and exc.__cause__.code == 404:
                raise ValueError(f'engine {self.name} does not accept actions') from exc
            raise ValueError(str(exc)) from exc
        if (response.get('schema') != SCHEMA or type(response.get('ok')) is not bool
                or ('message' in response and (not isinstance(response['message'], str) or len(response['message']) > 200))):
            raise ValueError('engine action contract violation')
        if not response['ok']:
            raise ValueError(response.get('message') or 'engine refused the action')
        return {'message': response['message']} if 'message' in response else {}

    def infer_raw(self, model, frame, identity, case_id=None):
        """POST one HxWx3 uint8 BGR frame; `model` is a catalog row (classes, counting)."""
        import numpy as np
        height, width = frame.shape[:2]
        raw = self._request('/infer', np.ascontiguousarray(frame).tobytes(),
                            {'Content-Type': 'application/octet-stream', 'X-Model-ID': model['model_id'],
                             'X-Frame-Identity': identity, 'X-Frame-Width': str(width), 'X-Frame-Height': str(height),
                             **({'X-Case-ID': case_id} if case_id is not None else {})},
                            timeout=self.timeout)
        return validate_response(raw, model, model['model_id'], identity, width, height)


def _iou(a, b):
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.


class IslandTracker:
    """Stable per-feed island ids across reads (reset on every configure).

    `epoch` names this tracker: ids never repeat within one, and a new tracker (every configure) renumbers from 1, so
    anything keyed by an island id (operator notes) must carry the epoch too. to_record stamps it on every record."""
    IOU, MAX_MISSED = .3, 5

    def __init__(self):
        self.tracks, self.next_id, self.update_index = {}, 1, 0
        self.epoch = uuid.uuid4().hex

    def assign(self, instances):
        self.update_index += 1
        boxes = [[float(v) for v in i['xyxy']] for i in instances]
        centres = [tuple(i['centre']) if i.get('centre') is not None else ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                   for i, b in zip(instances, boxes)]
        ids, free = [None] * len(instances), set(self.tracks)

        def match(candidates):  # greedy, best first, one-to-one
            for _, k, tid in sorted(candidates):
                if ids[k] is None and tid in free:
                    ids[k] = tid
                    free.discard(tid)
        # 1. overlap: IoU >= 0.3, best IoU wins
        match((-_iou(b, self.tracks[tid]['xyxy']), k, tid) for k, b in enumerate(boxes) for tid in free
              if _iou(b, self.tracks[tid]['xyxy']) >= self.IOU)
        # 2. nearest remaining track centre within half the island's longer side
        match((math.dist(centres[k], self.tracks[tid]['centre']), k, tid) for k, b in enumerate(boxes) if ids[k] is None
              for tid in free if math.dist(centres[k], self.tracks[tid]['centre']) <= .5 * max(b[2] - b[0], b[3] - b[1]))
        # 3. anything left is a new island
        for k, tid in enumerate(ids):
            if tid is None:
                ids[k], self.next_id = self.next_id, self.next_id + 1
            self.tracks[ids[k]] = dict(xyxy=boxes[k], centre=centres[k], last=self.update_index)
        for tid in [t for t, v in self.tracks.items() if self.update_index - v['last'] > self.MAX_MISSED]:
            del self.tracks[tid]
        return ids


def fit_frame(frame, accepts):
    """Pick the send size: exact match, else the largest same-aspect accepted size that is a downscale."""
    height, width = frame.shape[:2]
    if [width, height] in accepts:
        return frame, width, height
    fits = [(aw, ah) for aw, ah in accepts if aw <= width and ah <= height and aw * height == ah * width]
    if not fits:
        mw, mh = min(accepts, key=lambda a: a[0] * a[1])
        raise ValueError(f'This engine model needs at least {mw}×{mh} input; select the Native or 1080p forwarding profile.')
    aw, ah = max(fits, key=lambda a: a[0] * a[1])
    import cv2
    return cv2.resize(frame, (aw, ah), interpolation=cv2.INTER_AREA), aw, ah


def _encoded_size(record):
    try:
        return len(json.dumps(record, allow_nan=False, separators=(',', ':')).encode('utf-8'))
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError('engine contract violation: response is not JSON-finite') from exc


class EngineRegistry:
    """All engines configured for this worker, their mask-menu rows and the frame path."""
    def __init__(self, engines=None, timeout=DEFAULT_TIMEOUT):
        self.timeout = timeout
        self.clients = {name: EngineClient(name, url, timeout) for name, url in (engines or {}).items()}
        self.cache, self.known, self.specs, self.status = {}, {}, {}, {}

    @classmethod
    def from_env(cls, environ=None):
        env = os.environ if environ is None else environ
        raw = env.get('HOLOMED_ENGINE_TIMEOUT_S', '')
        try:
            timeout = float(raw) if raw.strip() else DEFAULT_TIMEOUT
        except ValueError:
            timeout = -1.
        if not (math.isfinite(timeout) and 0 < timeout <= 600):
            raise ValueError('HOLOMED_ENGINE_TIMEOUT_S must be a number of seconds in (0, 600]')
        return cls(parse_engines(env.get('HOLOMED_ENGINES', '')), timeout)

    @staticmethod
    def resolve(model_id):
        """`engine_<name>_<model>` -> (name, model); the engine name has no underscore."""
        name, sep, mid = model_id[len(PREFIX):].partition('_') if is_engine(model_id) else ('', '', '')
        if not sep or not NAME.fullmatch(name) or not MODEL.fullmatch(mid):
            raise ValueError(f'invalid engine model id {str(model_id)[:120]!r}')
        return name, mid

    @staticmethod
    def _row(name, version, m):
        counting = m['counting']
        supported = counting['per_instance'] or counting['image']
        q = m['qualification']
        width, height = m['accepts'][0]
        what = ('per-island counts' if counting['per_instance'] else 'image count') + ' from this engine' if supported \
            else 'no automatic counting'
        if supported and m.get('vote'):
            what += f" ({m['vote']['reads']}-read vote in the worker)"
        problems = m.get('problems', [])
        enabled = m['enabled'] and not problems
        reason = '; '.join(problems) if problems else m['reason'] or ('' if m['enabled'] else 'disabled by the engine')
        return dict(id=f'{PREFIX}{name}_{m["id"]}', model_id=m['id'], engine=name, engine_version=version,
                    label=m['label'], actions=copy.deepcopy(m.get('actions', [])),
                    kind='campaign',  # deployed clients pick the input/output/qualification note formatter on this
                    service='engine',
                    enabled=enabled, reason=reason,
                    qualification=copy.deepcopy(q), deployable=isinstance(q, dict) and q.get('deployable') is True,
                    input=dict(width=width, height=height), accepts=copy.deepcopy(m['accepts']),
                    output=dict(width=GRID[0], height=GRID[1]), classes=list(m['classes']), task=m['task'],
                    counter_supported=supported, counting=dict(counting),
                    count_source='engine' if supported else None, taxonomy=f'engine/{name}/{m["id"]}',
                    vote=copy.deepcopy(m.get('vote')), scene_polygon=copy.deepcopy(m.get('scene_polygon')),
                    artifacts=copy.deepcopy(m.get('artifacts')),
                    state='idle' if enabled else 'disabled', cached=False,
                    note=f'Isolated engine; {what}; legacy counter unused')

    def _refresh(self, name):
        client = self.clients[name]
        try:
            catalog = client.models()
        except Exception as exc:
            unreachable = isinstance(exc, RetryableCampaignError)
            reason = (f'engine unreachable: {exc}' if unreachable else f'invalid engine catalog: {exc}')[:240]
            self.status[name] = dict(reachable=not unreachable, reason=reason, health=self.status.get(name, {}).get('health'))
            if not unreachable:  # a schema we do not know: stop sending it frames
                for row in self.specs.values():
                    if row['engine'] == name:
                        row.update(enabled=False, reason=reason, state='disabled')
            if name in self.known:
                return [dict(r, enabled=False, reason=reason, state='disabled') for r in self.known[name]]
            return [dict(id=PREFIX + name, label=f'{name} engine (offline)', kind='campaign', service='engine', engine=name,
                         enabled=False, reason=reason, classes=[], input={}, output={}, counter_supported=False,
                         state='disabled', cached=False)]
        try:
            health = client.health()
        except Exception as exc:
            health = dict(ready=False, error=f'health unavailable: {exc}'[:500])
        reported = catalog['engine']['name']
        rows = [self._row(name, catalog['engine']['version'], m) for m in catalog['models']]
        if reported != name:  # guards against a port mix-up
            for row in rows:
                row.update(enabled=False, reason=f'engine name mismatch (configured {name!r}, engine reports {reported!r})',
                           state='disabled')
        self.status[name] = dict(reachable=True, reason='', health=health)
        self.known[name] = copy.deepcopy(rows)
        self.specs = {k: v for k, v in self.specs.items() if v['engine'] != name}
        self.specs.update({r['id']: copy.deepcopy(r) for r in rows})
        return rows

    def catalog(self, force=False):
        rows = []
        for name in self.clients:
            entry = self.cache.get(name)
            if force or entry is None or time.monotonic() - entry[0] >= CATALOG_TTL:
                entry = self.cache[name] = (time.monotonic(), self._refresh(name))
            rows += copy.deepcopy(entry[1])
        return rows

    def info(self, name):
        """Name, version and last /health of one engine, for runtime state."""
        version = next((r.get('engine_version') for r in self.known.get(name, [])), None)
        status = self.status.get(name, {})
        return dict(name=name, version=version, reachable=status.get('reachable', False),
                    reason=status.get('reason', ''), health=copy.deepcopy(status.get('health')))

    def missing_reason(self, full_id):
        """Why `full_id` has no catalog row: bad id, engine not configured, unreachable, or not advertised."""
        try:
            name, mid = self.resolve(full_id)
        except ValueError as exc:
            return str(exc)
        if name not in self.clients:
            return f'engine {name!r} is not configured on this worker (HOLOMED_ENGINES)'
        status = self.status.get(name, {})
        if not status.get('reachable'):
            return status.get('reason') or f'engine {name} unreachable'
        if status.get('reason'):
            return status['reason']
        served = ', '.join(r['model_id'] for r in self.known.get(name, []) if r.get('model_id'))
        # Names what the engine does serve: a saved selection of a replaced model shows what to pick instead.
        return f'engine {name} does not advertise model {mid!r}' + (f' (it serves {served})' if served else '')

    def unreachable(self, full_id):
        """The transport failure reason when this model's engine is down right now, else None."""
        try:
            name, _ = self.resolve(full_id)
        except ValueError:
            return None
        status = self.status.get(name, {})
        return None if name not in self.clients or status.get('reachable', True) else status.get('reason')

    def read(self, full_id, frame, meta):
        """One validated engine read, scaled to the 1920x1080 overlay grid; no tracks, no record."""
        import numpy as np
        started = time.monotonic()
        name, mid = self.resolve(full_id)
        client = self.clients.get(name)
        if client is None:
            raise ValueError(f'engine {name!r} is not configured on this worker')
        if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('engine input must be an HxWx3 uint8 BGR frame')
        row = self.specs.get(full_id)
        if row is None:
            self.catalog(force=True)
            row = self.specs.get(full_id)
        if row is None:
            if not self.status.get(name, {}).get('reachable'):
                raise RetryableEngineError(self.missing_reason(full_id))
            raise RuntimeError(self.missing_reason(full_id))
        if not row['enabled']:
            raise RuntimeError(row['reason'] or 'engine model disabled')
        send, sent_w, sent_h = fit_frame(frame, row['accepts'])
        identity = frame_identity(meta)
        case_id = CASES.current(meta['stream_id'])
        raw = client.infer_raw(row, send, identity, case_id=case_id)
        echo = raw.get('engine')
        swapped = isinstance(echo, dict) and echo.get('version', row['engine_version']) != row['engine_version']
        if swapped:  # another engine build answered: refresh the catalog on the next look
            self.cache.pop(name, None)
        sx, sy = GRID[0] / sent_w, GRID[1] / sent_h
        inst = []
        for item in raw['instances']:
            x0, y0, x1, y1 = item['xyxy']
            centre, area = item.get('centre'), item.get('area')
            inst.append(dict(item, xyxy=[round(x0 * sx, 2), round(y0 * sy, 2), round(x1 * sx, 2), round(y1 * sy, 2)],
                             polys=[[[round(x * sx, 1), round(y * sy, 1)] for x, y in poly] for poly in item['polys']],
                             centre=None if centre is None else [round(centre[0] * sx, 2), round(centre[1] * sy, 2)],
                             area=None if area is None else area * sx * sy))
        return dict(full_id=full_id, name=name, model_id=mid, row=row, identity=identity, sent_wh=[sent_w, sent_h],
                    raw=raw, case_id=case_id, instances=inst, elapsed_ms=(time.monotonic() - started) * 1000, engine_swapped=swapped)

    def blank_read(self, full_id):
        """A read-shaped context with no instances (for records before the first read), or None if the row is unknown."""
        row = self.specs.get(full_id)
        if row is None:
            return None
        name, mid = self.resolve(full_id)
        return dict(full_id=full_id, name=name, model_id=mid, row=row, identity=None, sent_wh=None,
                    raw=dict(metadata={}, timings_ms={}), instances=[], elapsed_ms=0., engine_swapped=False)

    def to_record(self, read, meta, counter=True, tracker=None, items=None, count=None, vote=None, assign=True):
        """Map a read (or the vote's islands, `items`) into the worker's update record.

        items: instance dicts (grid pixels); a dict `count` makes one a stack row and `vote` flags are merged into it.
        count: the image count to report instead of the engine's. vote: the session state for record.engine.vote.
        assign=False keeps the tracker untouched (heartbeats)."""
        row, name, full_id = read['row'], read['name'], read['full_id']
        inst = [dict(i) for i in (read['instances'] if items is None else items)]
        tracker = tracker or IslandTracker()
        before = copy.deepcopy(tracker.__dict__)
        if assign:
            for item, track in zip(inst, tracker.assign(inst)):
                item['track'] = track
        identity = frame_identity(meta)
        classes = row['classes']
        show_counts = bool(counter and row['counting']['per_instance'])
        heads = PREFIX + name + (f"_vote{row['vote']['reads']}" if vote is not None and row.get('vote') else '')
        raw, elapsed = read['raw'], read['elapsed_ms']
        stacks = []
        for item in inst if show_counts else []:
            c = item.get('count')
            if not isinstance(c, dict):
                continue
            stack = dict(track=item['track'], shown=c['value'],
                         pool=None if c['value'] is None else float(c['value']),
                         polys=item['polys'], roi=item['xyxy'], skipped=False, occluded=False,
                         name=item['class_name'], count_source=c.get('source'),
                         centre=item.get('centre'), area=item.get('area'), score=item['score'], attrs=item.get('attrs'))
            stack.update(item.get('vote', {}))
            if 'held' in c:
                stack.update(held=c['held'])
                if c['held']:
                    stack.update(occluded=True)
            if 'provisional' in c:
                stack.update(provisional=c['provisional'])
                if c['provisional']:
                    stack.update(warmup=True)
            stacks.append(stack)
        record = dict(
            type='update', uid=identity, seq=meta['seq'], wall=time.time(), source=meta['stream_id'],
            mask_model=full_id, counter=show_counts,
            counter_heads=heads if show_counts else 'none',
            counter_supported=row['counter_supported'],
            taxonomy=row['taxonomy'],  # never instrument_families_v1: that string hides stacks in clients
            n_inst=len(inst), classes=dict(Counter(i['class_name'] for i in inst)),
            instances=[dict(name=i['class_name'], class_id=classes.index(i['class_name']), score=i['score'],
                            xyxy=i['xyxy'], polys=i['polys'], track=i['track'], source_instance_id=i['id']) for i in inst],
            stacks=stacks,
            t_ms=dict(raw.get('timings_ms', {}), bridge_total=elapsed, total=elapsed),
            rate_hz=1000 / max(elapsed, 1e-6),
            engine=dict(name=name, version=row['engine_version'], model_id=read['model_id'], frame_identity=read['identity'],
                        metadata=raw['metadata'], sent_wh=read['sent_wh']))
        record['engine']['islands_epoch'] = tracker.epoch
        if read.get('case_id') is not None:
            record['engine']['case_id'] = read['case_id']
        if 'alerts' in raw:
            record['alerts'] = copy.deepcopy(raw['alerts'])
        if vote is not None:
            record['engine']['vote'] = vote
        if counter and count is not None:
            record['count'] = count
        elif counter and row['counting']['image'] and items is None:
            record['count'] = dict(value=raw['count']['value'], kind=raw['count'].get('kind'), source='engine')
        if _encoded_size(record) > SOFT_RECORD:
            for stack in record['stacks']:
                stack.pop('attrs', None)
            if _encoded_size(record) > HARD_RECORD:
                tracker.__dict__.update(before)  # nothing from this response is accepted
                raise ValueError('engine contract violation: result exceeds 3.5 MB even without attrs')
        return record

    def infer(self, full_id, frame, meta, counter=True, tracker=None):
        """Single read -> record (phase 1)."""
        read = self.read(full_id, frame, meta)
        started = time.monotonic()
        record = self.to_record(read, meta, counter, tracker)
        extra = (time.monotonic() - started) * 1000
        record['t_ms'].update(bridge_total=read['elapsed_ms'] + extra, total=read['elapsed_ms'] + extra)
        record['rate_hz'] = 1000 / max(record['t_ms']['total'], 1e-6)
        return record
