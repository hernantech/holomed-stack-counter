"""Operator notes on TrayVision islands: an in-memory book and an append-only JSONL log.

The operator taps an island on a tablet and enters a number, usually their own count. The number is shown on that
island for every viewer and every entry is logged. A note never changes the model's counts or the Tray total; it is
decorated onto the display next to the model's own values (docs/display.md (e) has the wire contract).

Standard library only (plus offload.protocol). Notes are keyed by (feed, islands_epoch, track): island ids come from a
tracker that is rebuilt on every configure (engine.islands_epoch names it), so a note belongs to one numbering and ends
with it.
"""
import collections
import copy
import json
import logging
import logging.handlers
import os
import re
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path

from . import protocol as P

LOG_NAME = 'notes.jsonl'
LOG_BYTES, LOG_FILES = 10 * 1024 * 1024, 20      # 10 MB x 20 files: notes.jsonl plus 19 rotated copies
RECENT = 10
MODEL_NOTE = 'model_note'                         # unknown row key: the model's own note, kept while a note decorates the row
ROW_NOTE_MAX = 160
_TRACK = re.compile(r't([0-9]{1,9})')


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
    def _ids(record):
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

    def expire_all(self, why='link lost'):
        with self.lock:
            self.current.clear()
            for key in list(self.notes):
                self._expire(key, why)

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
        track, ids = int(match.group(1)), self._ids(labels)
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
