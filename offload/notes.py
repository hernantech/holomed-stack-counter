"""Operator notes on TrayVision islands: an in-memory book and an append-only JSONL log.

The operator taps an island on a tablet and enters a number, usually their own count. The number is shown on that
island for every viewer and every entry is logged. A note never changes the model's counts or the Tray total; it is
decorated onto the display next to the model's own values (docs/display.md (e) has the wire contract).

The same book holds the feed's shared freehand ink (docs/display.md (f)) and the stills logged with it.

Standard library only (plus offload.protocol; OpenCV only to draw a still). Notes are keyed by (feed, islands_epoch, track): island ids come from a
tracker that is rebuilt on every configure (engine.islands_epoch names it), so a note belongs to one numbering and ends
with it.
"""
import collections
import copy
import json
import logging
import logging.handlers
import math
import os
import re
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from . import protocol as P

LOG_NAME = 'notes.jsonl'
LOG_BYTES, LOG_FILES = 10 * 1024 * 1024, 20      # 10 MB x 20 files: notes.jsonl plus 19 rotated copies
RECENT = 10
MODEL_NOTE = 'model_note'                         # unknown row key: the model's own note, kept while a note decorates the row
ROW_NOTE_MAX = 160
_TRACK = re.compile(r't([0-9]{1,9})')
INK_DIR = 'ink'                                   # stills: <notes dir>/ink/<ts>_<feed>_<stroke id>.jpg
STILLS_MAX = 2 * 1024 ** 3                        # the stills folder is trimmed to this, oldest first
RING_MAX, RING_BYTES, RING_GAP_S = 8, 160 * 1024 ** 2, 0.2   # recent decoded frames kept per feed for the stills
INK_EPS = 0.0005                                  # simplification of a stroke: about one pixel of the frame
_COLORS = dict(accent=(255, 214, 10), ok=(0x3f, 0xb6, 0xa8), settling=(0xe0, 0xa8, 0x4a), check=(0xe0, 0xa8, 0x4a),
               held=(0xe5, 0x73, 0x6a), alert=(0xe5, 0x73, 0x6a), unknown=(0x9a, 0x9d, 0xa3))
_CLASS_COLORS = [(230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48), (145, 30, 180), (70, 240, 240), (240, 50, 230)]


def default_dir():
    """HOLOMED_NOTES_DIR; else <HOLOMED_ROOT>/notes (the cloud worker's persistent data volume: /data/notes in the
    container, $HOLOMED_DATA_DIR/notes on the host); else ~/.holomed/notes."""
    explicit = os.environ.get('HOLOMED_NOTES_DIR', '').strip()
    if explicit:
        return Path(explicit)
    root = os.environ.get('HOLOMED_ROOT', '').strip()
    return (Path(root) if root else Path.home() / '.holomed') / 'notes'


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def _cut(text, limit):
    return text if len(text) <= limit else text[:limit - 1] + '…'


def _model_value(value):
    """A row's value string as a number: '8' -> 8, '–' (unread) -> None."""
    return int(value) if isinstance(value, str) and value.isdigit() else None


def _rgb(color):
    if isinstance(color, str) and re.fullmatch(r'c[0-7]', color):
        return _CLASS_COLORS[int(color[1])]
    if isinstance(color, str) and re.fullmatch(r'#[0-9a-fA-F]{6}', color):
        return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    return _COLORS.get(color, _COLORS['accent'])


def _rdp(points, eps):
    """Ramer-Douglas-Peucker, iterative: the points that keep the line within eps of the original."""
    keep = [False] * len(points)
    keep[0] = keep[-1] = True
    todo = [(0, len(points) - 1)]
    while todo:
        a, b = todo.pop()
        (ax, ay), (bx, by) = points[a], points[b]
        dx, dy = bx - ax, by - ay
        norm = math.hypot(dx, dy)
        far, at = -1., -1
        for i in range(a + 1, b):
            px, py = points[i]
            d = abs(dy * (px - ax) - dx * (py - ay)) / norm if norm else math.hypot(px - ax, py - ay)
            if d > far:
                far, at = d, i
        if far > eps:
            keep[at] = True
            todo += [(a, at), (at, b)]
    return [p for p, k in zip(points, keep) if k]


def simplify(points, limit=P.INK_POINTS, eps=INK_EPS):
    """A stroke as at most `limit` points rounded to 4 decimals, first and last kept, never fewer than two."""
    points = [[round(x, 4), round(y, 4)] for x, y in points]
    points = [p for i, p in enumerate(points) if i == 0 or p != points[i - 1]] or [points[0]]
    if len(points) < 2:
        return [points[0], list(points[0])]
    while True:
        kept = _rdp(points, eps)
        if len(kept) <= limit:
            return kept
        eps *= 2


class _Handler(logging.handlers.RotatingFileHandler):
    """RotatingFileHandler that reports a failed write to its caller instead of printing it."""
    failure = None

    def handleError(self, record):
        self.failure = sys.exc_info()[1] or OSError('log write failed')


class NoteBook:
    def __init__(self, directory=None, canonical=None, log=print):
        self.lock = threading.RLock()
        self.canon = canonical or (lambda feed: feed)
        self.log = log
        self.notes = {}                                         # (feed, islands_epoch, track) -> entry
        self.current = {}                                        # feed -> the islands_epoch of the newest record seen
        self.recent = collections.defaultdict(lambda: collections.deque(maxlen=RECENT))   # feed -> newest first
        self.dropped = set()
        self.ink = {}                                           # feed -> dict(rev, next, strokes, ids): the shared ink
        self.on_ink = None                                      # called with the feed (no lock held) after its ink changed
        self.frame_lock = threading.Lock()
        self.frames = {}                                        # feed -> deque of (seq, bgr, monotonic) for the stills
        self.handler = None
        self.error = None
        self.dir = Path(directory) if directory else default_dir()
        try:
            self.dir.mkdir(parents=True, exist_ok=True, mode=0o750)
            self.handler = _Handler(self.dir / LOG_NAME, maxBytes=LOG_BYTES, backupCount=LOG_FILES - 1, encoding='utf-8')
        except OSError as exc:
            self.error = f'{type(exc).__name__}: {exc}'[:300]
            self.log(f'notes disabled: cannot open {self.dir / LOG_NAME}: {self.error}')
        else:
            self.log(f'notes log: {self.dir / LOG_NAME}')

    @property
    def enabled(self):
        return self.handler is not None

    def close(self):
        with self.lock:
            handler, self.handler = self.handler, None
        if handler is not None:
            handler.close()

    # ---- the log

    def _write(self, line):
        """Append one JSON line, flushed and fsynced. Raises ValueError when the line could not be written."""
        handler = self.handler
        if handler is None:
            raise ValueError('notes are not available')
        text = json.dumps(line, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        handler.failure = None
        handler.handle(logging.LogRecord('notes', logging.INFO, __file__, 0, text, None, None))
        if handler.failure is None:
            try:
                handler.flush()
                os.fsync(handler.stream.fileno())
            except (OSError, ValueError, AttributeError) as exc:
                handler.failure = exc
        if handler.failure is not None:
            raise ValueError(f'could not record the note: {type(handler.failure).__name__}')

    @staticmethod
    def ids_of(record):
        ids = {k: record[k] for k in ('stream_id', 'session_id', 'config_epoch') if k in record}
        engine = record.get('engine') or {}
        if 'islands_epoch' in engine:
            ids['islands_epoch'] = engine['islands_epoch']
        for key, field in (('engine', 'name'), ('engine_version', 'version')):
            if engine.get(field) is not None:
                ids[key] = engine[field]
        return ids

    def _expire(self, key, why):
        entry = self.notes.pop(key)
        line = dict(v=1, ts=_now(), op='expire', feed=key[0], **entry['ids'], island=entry['island'], track=key[2],
                    value=entry['value'])
        try:
            self._write(line)
        except ValueError as exc:                               # the note is gone either way; the log line is best effort
            self.log(f'notes: expire line for {entry["island"]} on {key[0]} not written ({why}): {exc}')

    def _observe(self, feed, epoch):
        """A record of `epoch` arrived for `feed`: notes of any other epoch of the feed ended."""
        if self.current.get(feed) == epoch:
            return
        self.current[feed] = epoch
        for key in [k for k in self.notes if k[0] == feed and k[1] != epoch]:
            self._expire(key, 'new islands epoch')

    def expire_feed(self, feed, why='feed reconfigured'):
        """The feed's islands are gone (reconfigured, powered off, link lost): every note of it expires."""
        feed = self.canon(feed)
        with self.lock:
            self.current.pop(feed, None)
            for key in [k for k in self.notes if k[0] == feed]:
                self._expire(key, why)
        with self.frame_lock:
            self.frames.pop(feed, None)
        self.clear_ink(feed, why)

    def expire_all(self, why='link lost'):
        with self.lock:
            self.current.clear()
            for key in list(self.notes):
                self._expire(key, why)
            feeds = list(self.ink)
        with self.frame_lock:
            self.frames.clear()
        for feed in feeds:
            self.clear_ink(feed, why)

    # ---- the display

    def decorate(self, result, observe=True):
        """Put the book's notes for this record's feed and islands epoch onto result['display'], in place.

        Idempotent: a decorated row keeps the model's own note under MODEL_NOTE, and a decoration is always rebuilt
        from that, so a note set or cleared later is applied by decorating the same record again. A decoration that
        does not validate is dropped and the record goes out as the model made it. observe=False leaves the feed's
        current epoch alone (a record that is older than the newest one)."""
        display = result.get('display')
        if not isinstance(display, dict) or not isinstance(display.get('rows'), list):
            return result
        epoch = (result.get('engine') or {}).get('islands_epoch')
        feed = self.canon(result.get('stream_id'))
        with self.lock:
            if observe and feed and epoch:
                self._observe(feed, epoch)
            notes = {k[2]: v for k, v in self.notes.items() if k[0] == feed and k[1] == epoch} if epoch else {}
        if not notes and not any(isinstance(row, dict) and MODEL_NOTE in row for row in display['rows']):
            return result                                       # nothing to put on, nothing to take off
        for attempt in (notes, {}):
            built = self._build(display, attempt)
            try:
                P.validate_display(built)
            except ValueError as exc:
                reason = f'note decoration dropped: {exc}'
                if reason not in self.dropped:
                    self.dropped.add(reason)
                    self.log(reason)
                continue
            result['display'] = built
            break
        return result

    @staticmethod
    def _build(display, notes):
        rows, noted = [], {}
        for row in display['rows']:
            row = dict(row)
            if MODEL_NOTE in row:                               # decorated before: back to the model's own note
                own = row.pop(MODEL_NOTE)
                if own:
                    row['note'] = own
                else:
                    row.pop('note', None)
            match = _TRACK.fullmatch(row.get('id', ''))
            note = notes.get(int(match.group(1))) if match else None
            if note is not None:
                own = row.get('note', '')
                text = f"Noted {note['value']} (model {row.get('value', '–')})" + (f' · {own}' if own else '')
                row[MODEL_NOTE] = own
                row['note'] = _cut(text, ROW_NOTE_MAX)
                noted[row['id']] = note['value']
            rows.append(row)
        shapes, first = [], set()
        for shape in display.get('shapes', []):
            if isinstance(shape, dict) and 'row' in shape:
                shape = dict(shape)
                shape.pop('note', None)
                if shape['row'] in noted and shape['row'] not in first:
                    first.add(shape['row'])                     # the row's first shape carries the note beside its pill
                    shape['note'] = str(noted[shape['row']])
            shapes.append(shape)
        out = dict(display, rows=rows)
        if 'shapes' in display:
            out['shapes'] = shapes
        return out

    # ---- entries

    def annotate(self, feed, labels, island, value, seq=None, device=None, cmd_id=None):
        """Record `value` (an int, or None to clear) as the note of `island` on the cached `labels` record of `feed`.
        Returns the reply message. Raises ValueError, changing nothing, when it cannot be recorded."""
        feed = self.canon(feed)
        display = labels.get('display') if isinstance(labels, dict) else None
        epoch = (labels.get('engine') or {}).get('islands_epoch') if isinstance(labels, dict) else None
        if not isinstance(display, dict) or not epoch:
            raise ValueError('this read has no islands to note')
        row = next((r for r in display.get('rows', []) if isinstance(r, dict) and r.get('id') == island), None)
        match = _TRACK.fullmatch(island)
        if (row is None or match is None
                or not any(isinstance(s, dict) and s.get('row') == island for s in display.get('shapes', []))):
            raise ValueError(f'{island} is not an island of the current read')
        track, ids = int(match.group(1)), self.ids_of(labels)
        with self.lock:
            if self.handler is None:
                raise ValueError('notes are not available')
            if self.current.get(feed, epoch) != epoch:
                raise ValueError('the islands were renumbered; note again on the next read')
            key = (feed, epoch, track)
            old = self.notes.get(key)
            prev = old['value'] if old else None
            model = dict(value=_model_value(row.get('value')), state=row.get('state'), title=row.get('title'),
                         seq=labels.get('seq'), uid=labels.get('uid'))
            line = dict(v=1, ts=_now(), op='clear' if value is None else 'set', feed=feed, **ids, island=island,
                        track=track, value=value, prev=prev, model={k: v for k, v in model.items() if v is not None
                                                                    or k == 'value'})
            if seq is not None:
                line['seen_seq'] = seq
            if device:
                line['device'] = {k: device[k] for k in ('id', 'name', 'kind') if device.get(k) is not None}
            if cmd_id is not None:
                line['cmd_id'] = cmd_id
            self._write(line)                                   # no log line, no note
            if value is None:
                self.notes.pop(key, None)
            else:
                self.notes[key] = dict(value=value, island=island, ids=ids)
            self.current.setdefault(feed, epoch)
            entry = dict(ts=line['ts'], island=island, title=row.get('title'), value=value, model=model['value'])
            if device and device.get('name'):
                entry['by'] = device['name']
            self.recent[feed].appendleft(entry)
        return 'Cleared' if value is None else f'Noted {value}'

    def state(self, feed):
        """The `notes` key of a viewer `state` message for `feed`, or None when notes are not available."""
        with self.lock:
            if self.handler is None:
                return None
            return dict(on=True, max=P.NOTE_MAX, recent=copy.deepcopy(list(self.recent.get(self.canon(feed), ()))))

    # ---- ink: freehand strokes shared by every viewer of a feed (docs/display.md (f))

    def remember(self, feed, seq, bgr):
        """Keep a recent decoded frame of `feed` (a reference; a few a second, a bounded few) for the stills of ink adds."""
        now, feed = time.monotonic(), self.canon(feed)
        with self.frame_lock:
            ring = self.frames.setdefault(feed, collections.deque())
            if ring and now - ring[-1][2] < RING_GAP_S:
                return
            ring.append((seq, bgr, now))
            limit = max(2, min(RING_MAX, RING_BYTES // max(1, getattr(bgr, 'nbytes', 1))))
            while len(ring) > limit:
                ring.popleft()

    def _slot(self, feed):
        return self.ink.setdefault(feed, dict(rev=0, next=1, strokes=[], ids={}))

    @staticmethod
    def _wire(stroke):
        return dict(id=stroke['id'], by=stroke['by'], ts=stroke['ts'], color=stroke['color'], points=stroke['points'])

    def _changed(self, feed):
        callback = self.on_ink
        if callback is not None:
            try:
                callback(feed)
            except Exception as exc:                            # the ink changed either way; viewers get it with the next state
                self.log(f'notes: ink change of {feed} not published: {type(exc).__name__}: {exc}')

    def _ink_line(self, op, feed, ids, seq, device, cmd_id, **fields):
        line = dict(v=1, ts=fields.pop('ts', None) or _now(), op=op, feed=feed, **(ids or {}), **fields)
        if seq is not None:
            line['seen_seq'] = seq
        if device:
            line['device'] = {k: device[k] for k in ('id', 'name', 'kind') if device.get(k) is not None}
        if cmd_id is not None:
            line['cmd_id'] = cmd_id
        return line

    def ink_state(self, feed):
        """The `ink` key of a viewer `state` message for `feed`, or None when ink is not available."""
        feed = self.canon(feed)
        with self.lock:
            if self.handler is None or not feed:
                return None
            slot = self.ink.get(feed)
            return dict(on=True, feed=feed, rev=slot['rev'] if slot else 0, max=P.INK_LIVE,
                        strokes=[self._wire(s) for s in slot['strokes']] if slot else [])

    def ink_add(self, feed, strokes, color='accent', seq=None, device=None, cmd_id=None, ids=None):
        """Add `strokes` (lists of [x, y] in 0..1) as live ink of `feed`; one log line with the full points and a still.
        Raises ValueError, changing nothing, when it cannot be recorded. Returns the reply message."""
        feed, device, ts = self.canon(feed), device or {}, _now()
        points = [simplify(stroke) for stroke in strokes]
        with self.lock:
            if self.handler is None:
                raise ValueError('ink is not available')
            slot = self._slot(feed)
            if (len(slot['strokes']) + len(points) > P.INK_LIVE or
                    sum(len(s['points']) for s in slot['strokes']) + sum(map(len, points)) > P.INK_LIVE_POINTS):
                raise ValueError(f'too much ink on this feed ({P.INK_LIVE} strokes): undo or clear first')
            group = slot['next']
            new = [dict(id=f's{slot["next"] + i}', by=device.get('name') or '', ts=ts, color=color, points=pts,
                        dev=device.get('id'), grp=group) for i, pts in enumerate(points)]
            still = self._still(feed, seq, slot['strokes'] + new, new[0]['id'], ts)
            line = self._ink_line('ink_add', feed, ids, seq, device, cmd_id, ts=ts,
                                  strokes=[dict(id=s['id'], color=color, n=len(s['points']), points=s['points']) for s in new],
                                  still=still)
            try:
                self._write(line)
            except ValueError:
                if still:
                    self._unlink(self.dir / still)
                raise
            slot['next'] += len(new)
            slot['strokes'] += new
            slot['rev'] += 1
            slot['ids'] = dict(ids or slot['ids'])
        self._changed(feed)
        return 'Drawn'

    def ink_undo(self, feed, device=None, cmd_id=None, seq=None, ids=None):
        """Remove the strokes of the sending device's last add that are still live."""
        feed, device = self.canon(feed), device or {}
        with self.lock:
            if self.handler is None:
                raise ValueError('ink is not available')
            slot = self._slot(feed)
            mine = [s for s in slot['strokes'] if s['dev'] is not None and s['dev'] == device.get('id')]
            if not mine:
                raise ValueError('nothing to undo')
            removed = [s for s in slot['strokes'] if s['grp'] == mine[-1]['grp']]
            self._write(self._ink_line('ink_undo', feed, ids or slot['ids'], seq, device, cmd_id,
                                       strokes=[dict(id=s['id'], n=len(s['points'])) for s in removed]))
            slot['strokes'] = [s for s in slot['strokes'] if s['grp'] != mine[-1]['grp']]
            slot['rev'] += 1
        self._changed(feed)
        return 'Undone'

    def clear_ink(self, feed, reason, device=None, cmd_id=None, seq=None, ids=None):
        """Remove all ink of `feed`, with one log line that names `reason` ('operator', 'camera move', 'stream changed', ...).
        Returns how many strokes went; with none there is nothing to remove and nothing is logged. Called with a device
        (an operator's clear) it fails, changing nothing, when the line cannot be written; without one it clears anyway."""
        feed = self.canon(feed)
        with self.lock:
            slot = self.ink.get(feed)
            if self.handler is None or not slot or not slot['strokes']:
                return 0
            removed = slot['strokes']
            try:
                self._write(self._ink_line('ink_clear', feed, ids or slot['ids'], seq, device, cmd_id, reason=reason,
                                           strokes=[dict(id=s['id'], n=len(s['points'])) for s in removed]))
            except ValueError as exc:
                if device:
                    raise
                self.log(f'notes: ink_clear line for {feed} not written ({reason}): {exc}')
            slot['strokes'] = []
            slot['rev'] += 1
        self._changed(feed)
        return len(removed)

    @staticmethod
    def _unlink(path):
        try:
            os.unlink(path)
        except OSError:
            pass

    def _still(self, feed, seq, strokes, stroke_id, ts):
        """Write a JPEG of the frame nearest `seq` (else the latest) with `strokes` drawn on it; its path under the notes
        directory, or None (no frame, no OpenCV, no room): a still is never a reason to refuse a drawing."""
        with self.frame_lock:
            ring = self.frames.get(feed)
            item = (min(ring, key=lambda f: abs(f[0] - seq)) if seq is not None else ring[-1]) if ring else None
        if item is None:
            return None
        try:
            import cv2
            import numpy as np
            image = np.array(item[1], copy=True)
            height, width = image.shape[:2]
            thick = max(2, round(width / 480))
            for stroke in strokes:
                r, g, b = _rgb(stroke['color'])
                pts = np.array([[x * width, y * height] for x, y in stroke['points']], np.int32)
                if len(pts) > 1 and (pts != pts[0]).any():
                    cv2.polylines(image, [pts.reshape(-1, 1, 2)], False, (b, g, r), thick, cv2.LINE_AA)
                else:
                    cv2.circle(image, (int(pts[0][0]), int(pts[0][1])), thick, (b, g, r), -1, cv2.LINE_AA)
            done, jpeg = cv2.imencode('.jpg', image, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not done:
                return None
            folder = self.dir / INK_DIR
            folder.mkdir(parents=True, exist_ok=True)
            name = re.sub(r'[^0-9A-Za-z._-]', '_', f"{re.sub(r'[-:.]', '', ts)}_{feed}_{stroke_id}") + '.jpg'
            tmp = folder / (name + '.tmp')
            tmp.write_bytes(jpeg.tobytes())
            os.replace(tmp, folder / name)
            self._trim_stills(folder)
            return f'{INK_DIR}/{name}'
        except Exception as exc:
            self.log(f'notes: still not written: {type(exc).__name__}: {exc}')
            return None

    @staticmethod
    def _trim_stills(folder):
        files = []
        for path in folder.glob('*.jpg'):
            try:
                st = path.stat()
            except OSError:
                continue
            files.append((st.st_mtime, path.name, st.st_size, path))
        total = sum(f[2] for f in files)
        for _, _, size, path in sorted(files):
            if total <= STILLS_MAX:
                break
            NoteBook._unlink(path)
            total -= size
