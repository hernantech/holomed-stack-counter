"""Worker-owned display lists. The shared wire contract lives in docs/display.md."""
import functools
import hashlib
import json
from pathlib import Path
import logging
import math

from . import protocol as P

LOGGED = set()


def stack_state(stack):
    if stack.get('shown') is None:
        return 'unknown'
    if stack.get('held'):
        return 'held'
    if stack.get('check') in ('open', 'unresolved'):
        return 'check'
    if stack.get('warmup') or stack.get('provisional'):
        return 'settling'
    return 'ok'


def _value(value):
    return '–' if value is None else str(value)


def _text(value, limit):
    return value if len(value) <= limit else value[:limit - 1] + '…'


def _outlines(item, color, layer, label, state=None, row_id=None):
    shapes = [dict(kind='polygon', pts=poly, color=color, layer=layer) for poly in item.get('polys', [])]
    if not shapes:
        box = item.get('roi', item.get('xyxy'))
        if box:
            shapes = [dict(kind='box', pts=[box[:2], box[2:]], color=color, layer=layer)]
    if row_id is not None:
        for shape in shapes:
            shape['row'] = row_id       # the outline of that display row: what a tap on it means (docs/display.md (e))
    if shapes:
        shapes[0]['label'] = _text(label, 24)
        if state:
            shapes[0]['label_state'] = state
    if state == 'held':
        for shape in shapes:
            shape['dash'] = True
    return shapes


def _banners(record):
    alerts = sorted(record.get('alerts', []), key=lambda a: a['level'] != 'alert')[:4]
    banners = []
    for alert in alerts:
        key = '\n'.join((record['engine'].get('case_id', ''), alert['level'], alert['text']))
        banner = dict(id=alert.get('id') or 'a-' + hashlib.sha1(key.encode()).hexdigest()[:12],
                      level=alert['level'], text=_text(alert['text'], 200))
        if any(b['id'] == banner['id'] for b in banners):
            continue  # one banner per id: the contract needs unique ids, and a repeated alert is one alert
        if alert['level'] == 'alert':
            banner['notify'] = True
        banners.append(banner)
    return banners


def _finish(record, headline, rows, shapes, layers):
    if len(rows) > 64:
        raise ValueError('display has more than 64 rows')
    shapes = shapes[:400]
    for shape in shapes:
        if shape['kind'] == 'polygon' and len(shape['pts']) > 256:
            shape['pts'] = shape['pts'][::math.ceil(len(shape['pts']) / 256)]
    if sum(len(s['pts']) for s in shapes) > 12000:
        outlines = [s for s in shapes if s['kind'] == 'polygon']
        other_points = sum(len(s['pts']) for s in shapes if s['kind'] != 'polygon')
        cap = max(8, (12000 - other_points) // len(outlines))
        for shape in outlines:
            if len(shape['pts']) > cap:
                shape['pts'] = shape['pts'][::math.ceil(len(shape['pts']) / cap)]
    used = {s['layer'] for s in shapes}
    out = dict(v=1, headline=headline, rows=rows, shapes=shapes,
               layers=[dict(id=k, title=v, on=True) for k, v in layers if k in used])
    banners = _banners(record)
    if banners:
        out['banners'] = banners
    return out


def engine_display(record, row=None, total_label='Total'):
    stacks = record.get('stacks', [])
    states = [stack_state(s) for s in stacks]
    state = next((s for s in ('unknown', 'check', 'held', 'settling') if s in states), 'ok')
    vote = record['engine'].get('vote', {})
    count = record.get('count', {})
    if state == 'ok' and (count.get('kind') == 'provisional' or vote.get('state') in ('MOVING', 'READING')):
        state = 'settling'
    headline = dict(label=total_label, value=_value(count.get('value')), state=state)
    notes = {'MOVING': 'Waiting for a still scene', 'READING': f"Read {vote.get('read')} of {vote.get('of')}",
             'RECHECK': 'Re-reading islands that disagreed'}
    if vote.get('state') in notes:
        headline['note'] = notes[vote['state']]
    rows, shapes = [], []
    for stack, state in zip(stacks, states):
        value = _value(stack.get('shown'))
        title = stack.get('name', 'Count').replace('_', ' ')
        entry = dict(id=f"t{stack['track']}", title=_text(title[:1].upper()+title[1:], 60), value=value, state=state)
        reads = ', '.join(str(r) for r in stack.get('reads', []))
        note = {'unknown': 'Could not be read', 'held': 'Held: not seen in this frame', 'settling': 'Settling'}.get(state)
        if state == 'check':
            note = ('Check, not settled: reads ' if stack.get('check') == 'unresolved' else 'Check: reads ') + reads
        if note:
            entry['note'] = _text(note, 160)
        details = []
        if reads:
            details.append(dict(label='Reads', text=_text(reads, 120)))
        if stack.get('null_reads'):
            details.append(dict(label='Missing reads', text=str(stack['null_reads'])))
        if details:
            entry['details'] = details
        rows.append(entry)
        shapes.extend(_outlines(stack, state, 'counted', value, state, row_id=entry['id']))
    counted = {s['track'] for s in stacks}
    for inst in record.get('instances', []):
        if inst.get('track') not in counted:
            shapes.extend(_outlines(inst, f"c{inst['class_id'] % 8}", 'other', inst['name']))
    out = _finish(record, headline, rows, shapes, [('counted', 'Counted'), ('other', 'Not counted')])
    if 'vote' in record['engine']:
        out['actions'] = [dict(id='vote.recount', label='Count again')]
    return out


def needle_display(record, row=None):
    box = next((s for s in record.get('stacks', []) if s.get('name') == 'needle_box'), {})
    state, value = stack_state(box), _value(box.get('shown'))
    headline = dict(label='Needles', value=value, state=state)
    if state == 'held':
        headline['note'] = 'Held: box not seen, last count shown'
    elif box.get('provisional'):
        headline['note'] = 'Numbers provisional'
    entry = dict(id='needles', title='Needles', value=value, state=state)
    if 'note' in headline:
        entry['note'] = headline['note']
    rows = [entry]
    shapes = _outlines(box, state, 'box', value, state)
    counts = {'needle_removed': 0, 'check': 0}
    for inst in record.get('instances', []):
        name = inst.get('name')
        if name not in ('needle', 'needle_removed', 'check'):
            continue
        x0, y0, x1, y1 = inst['xyxy']
        shape = dict(kind='point', pts=[[(x0+x1)/2, (y0+y1)/2]],
                     color={'needle': 'ok', 'needle_removed': 'alert', 'check': 'check'}[name],
                     layer='cells' if name == 'needle' else 'flags')
        if name != 'needle':
            counts[name] += 1
            shape['label'] = str(inst['source_instance_id'])
        shapes.append(shape)
    for name, rid, title, state in [('needle_removed', 'removed', 'Removed', 'alert'), ('check', 'check', 'To check', 'check')]:
        if counts[name]:
            rows.append(dict(id=rid, title=title, value=str(counts[name]), state=state))
    out = _finish(record, headline, rows, shapes, [('box', 'Box outline'), ('cells', 'Counted needles'), ('flags', 'Removed and to check')])
    out['actions'] = [dict(id='case.new', label='New box',
                           confirm='Start a new box? The record of the current box is cleared.')]
    return out


# Shown with every v1.35 record. The id never changes, so a tablet notifies once per feed (docs/display.md) and
# not once per frame; a change of meaning in a later model needs a new id.
VISIBLE_COUNT_NOTICE = dict(id='needlebox-v135-visible-count', level='info', notify=True,
                            text='Needlebox v1.35 counts the needles visible in this frame. Hidden cells are not counted '
                                 'and no count is carried over.')


def needle_visible_display(record, row=None):
    """v1.35 counts the cells visible in this frame: no permanent record, no carried count, so no "New box"."""
    out = needle_display(record, row)
    out.pop('actions', None)
    needlebox = record['engine'].get('metadata', {}).get('needlebox')
    undetected = needlebox.get('cells_not_detected') if isinstance(needlebox, dict) else None
    note = None
    if out['headline']['state'] == 'unknown':
        note = 'Box not found in this frame'           # an unknown, never a zero
    elif type(undetected) is int and undetected > 0:
        # Lattice slots the detector returned nothing for. It does not say why, and a covered cell usually is not
        # one of them (it reads as class 0), so this is never worded as "hidden".
        note = f'{undetected} of 40 cells not detected'
    for entry, key in ((out['headline'], 'label'), (out['rows'][0], 'title')):
        entry[key] = 'Visible needles'
        entry.pop('note', None)
        if note:
            entry['note'] = note
    others = [b for b in out.get('banners', []) if b['id'] != VISIBLE_COUNT_NOTICE['id']]
    out['banners'] = ([dict(VISIBLE_COUNT_NOTICE)] + others)[:4]
    return out


BUILDERS = {'trayvision': functools.partial(engine_display, total_label='Tray total'), 'needlebox': needle_display}


def build(record, row=None):
    if not record.get('engine') or not record.get('counter'):
        return None
    if record['engine'].get('name') == 'needlebox' and record['engine'].get('model_id') == 'needle_count_v135':
        return needle_visible_display(record, row=row)
    name = record['engine']['name']
    if name.startswith('trayvision'):       # every TrayVision instance (trayvision, trayvision1117, ...) reads "Tray total"
        name = 'trayvision'
    return BUILDERS.get(name, engine_display)(record, row=row)


def attach(record, row=None, log=None):
    record.pop('display', None)
    try:
        display = build(record, row)
        if display is not None:
            actions = display.get('actions', [])
            if row and row.get('actions'):
                display['actions'] = (actions + [dict(a, id='engine.' + a['id']) for a in row['actions']])[:6]
            record['display'] = P.validate_display(display)
    except Exception as exc:
        line = f"display dropped ({record.get('mask_model')}): {exc}"
        if line not in LOGGED:
            LOGGED.add(line)
            (log or logging.getLogger(__name__).warning)(line)
    return record


class GlobalDisplay:
    """Optional worker-local source until the rule layer supplies global displays."""
    def __init__(self, path=None):
        self.path = Path(path) if path else None
        self.last_error = None

    def get(self):
        if self.path is None:
            return None
        try:
            display = json.loads(self.path.read_text())
            P.validate_display(display, scope='state')
        except FileNotFoundError:
            self.last_error = None
            return None
        except (OSError, ValueError, RecursionError) as exc:
            reason = str(exc)
            if reason != self.last_error:
                logging.getLogger(__name__).warning('global display dropped: %s', reason)
                self.last_error = reason
            return None
        self.last_error = None
        return display
