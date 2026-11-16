"""Frozen display wire examples and executable bounds for both consumers."""
import copy
import json
from pathlib import Path
import unittest

import pytest

from offload import protocol as P


def collect_keys(value, keys):
    if isinstance(value, dict):
        keys.update(value)
        for child in value.values():
            collect_keys(child, keys)
    elif isinstance(value, list):
        for child in value:
            collect_keys(child, keys)


def collect_all(value):
    keys = set(); collect_keys(value, keys)
    return keys


ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / 'tests' / 'fixtures' / 'display'
def load(name): return json.loads((FIX / name).read_text())
def record(name): return {k: v for k, v in load(name).items() if k not in ('t', 'feed_id')}
KEYS = {'v', 'headline', 'shapes', 'rows', 'banners', 'layers', 'actions', 'label', 'value', 'state', 'note', 'kind', 'pts',
        'color', 'label_state', 'layer', 'dash', 'id', 'title', 'details', 'text', 'level', 'notify', 'on', 'confirm',
        'enabled', 'input', 'min', 'max', 'integer', 'max_len', 'choices'}
BAD = [  # (change to a copy of the tv_final display, word the reason must contain); one entry per limit of table (a)
    (lambda d: d.update(v=2), 'version'),
    (lambda d: d['headline'].update(state='fresh'), 'state'),
    (lambda d: d['headline'].update(value='x' * 13), 'value'),
    (lambda d: d.update(shapes=[d['shapes'][0]] * 401), 'shapes'),
    (lambda d: d['shapes'][0].update(pts=[[i, 0] for i in range(257)]), 'points'),
    (lambda d: d.update(shapes=[dict(kind='polygon', color='ok', pts=[[i, 0] for i in range(256)])] * 47), 'points'),
    (lambda d: d['shapes'][0].update(pts=[[float('nan'), 0], [1, 1], [2, 2]]), 'coordinate'),
    (lambda d: d['shapes'][0].update(pts=[[8193, 0], [1, 1], [2, 2]]), 'coordinate'),
    (lambda d: d['shapes'][0].update(color='red'), 'color'),
    (lambda d: d['shapes'][0].update(layer='nowhere'), 'layer'),
    (lambda d: d.update(rows=[dict(d['rows'][0], id=f'r{i}') for i in range(65)]), 'rows'),
    (lambda d: d.update(rows=d['rows'][:1] * 2), 'unique'),
    (lambda d: d.update(banners=[dict(id='b', level='error', text='x')]), 'level'),
    (lambda d: d.update(actions=[dict(id='Bad Id', label='x')]), 'action id'),
    (lambda d: d.update(actions=[dict(id='a', label='x', input=dict(kind='number', min=5, max=1))]), 'input'),
    (lambda d: d.update(junk='x' * P.MAX_DISPLAY), 'size'),
    (lambda d: d['shapes'][0].update(pts=[[0, 0], [1, 1]]), 'points'),
    (lambda d: d['shapes'][0].update(label='x' * 25), 'label'),
    (lambda d: d.update(banners=[dict(id=str(i), level='info', text='x') for i in range(5)]), 'banners'),
    (lambda d: d.update(layers=[dict(id=f'l{i}', title='x', on=True) for i in range(9)]), 'layers'),
    (lambda d: d.update(actions=[dict(id=f'a{i}', label='x') for i in range(7)]), 'actions'),
    (lambda d: d.update(actions=[dict(id='a', label='x', input=dict(kind='date'))]), 'input'),
    (lambda d: d.update(actions=[dict(id='a', label='x', input=dict(kind='choice', choices=[dict(value=str(i), label='x') for i in range(13)]))]), 'choices'),
]

class ValidatorTests(unittest.TestCase):
    def test_every_limit_rejects_one_step_past_it(self):
        for change, word in BAD:
            d = copy.deepcopy(record('tv_final.labels.json')['display']); change(d)
            with self.assertRaisesRegex(ValueError, 'display: .*' + word): P.validate_display(d)
    def test_state_scope_is_narrower(self):
        g = load('global.state.json')['display']
        self.assertIs(P.validate_display(g, scope='state'), g)
        for extra in (dict(shapes=[]), dict(rows=[]), dict(layers=[]),
                      dict(actions=[dict(id=f'a{i}', label='x') for i in range(5)]), dict(junk='x' * P.MAX_STATE_DISPLAY)):
            with self.assertRaises(ValueError): P.validate_display(dict(g, **extra), scope='state')
    def test_unknown_keys_and_absent_parts_are_fine(self):
        P.validate_display(dict(v=1)); P.validate_display(dict(v=1, future=dict(a=1), rows=[]))
    def test_worker_list(self):
        w = load('workers.state.json')['portal']['workers']
        self.assertEqual([x['state'] for x in P.validate_workers(w)], ['active', 'idle'])
        for bad in (w * 5, [dict(w[0]), dict(w[0])], [dict(w[0], state='busy')], [dict(w[0]), dict(w[1], state='lost')]):
            with self.assertRaises(ValueError): P.validate_workers(bad)

class FixtureTests(unittest.TestCase):
    def test_label_fixtures_are_valid_records_with_valid_displays(self):
        for name in ('tv_final', 'tv_provisional', 'needle', 'needle_v135'):
            r = record(name + '.labels.json'); P.validate_result(r); P.validate_display(r['display'])
        self.assertNotIn('display', P.validate_result(record('legacy.labels.json')))
    def test_fixtures_pin_the_spec_cases(self):
        d = record('tv_final.labels.json')['display']
        self.assertEqual([d['headline'][k] for k in ('label', 'value', 'state')], ['Tray total', '–', 'unknown'])
        self.assertEqual([(r['value'], r['state']) for r in d['rows']], [('4', 'ok'), ('8', 'ok'), ('9', 'check'), ('–', 'unknown')])
        self.assertEqual(d['rows'][2]['note'], 'Check: reads 9, 10, 9')
        self.assertEqual([(s['label'], s['label_state']) for s in d['shapes']], [(r['value'], r['state']) for r in d['rows']])
        p = record('tv_provisional.labels.json')['display']
        self.assertEqual((p['headline']['state'], p['headline']['note'], {r['state'] for r in p['rows']}), ('settling', 'Read 1 of 3', {'settling'}))
        n = record('needle.labels.json')
        self.assertEqual([n['display']['headline'][k] for k in ('label', 'value', 'state')], ['Needles', '34', 'held'])
        self.assertEqual((n['stacks'][0]['occluded'], n['stacks'][0]['held']), (True, True))
        self.assertEqual([(b['level'], b.get('notify', False)) for b in n['display']['banners']], [('alert', True), ('warn', False)])
        self.assertEqual([(s['kind'], s['color'], s.get('label')) for s in n['display']['shapes']],
                         [('box', 'held', '34'), ('point', 'ok', None), ('point', 'alert', '7'), ('point', 'check', '12')])
        g = load('global.state.json')['display']
        self.assertEqual([a.get('input', {}).get('kind') for a in g['actions']], ['number', 'text', 'choice'])
        self.assertTrue(g['banners'][0]['notify'])
    def test_v135_needle_fixture_is_the_visible_count_with_its_notice(self):
        from offload import display as D
        v = record('needle_v135.labels.json')
        self.assertEqual((v['mask_model'], v['engine']['model_id'], v['engine']['version'], v['count']['kind']),
                         ('engine_needlebox_needle_count_v135', 'needle_count_v135', 'v1.35', 'visible'))
        d = v['display']
        self.assertEqual(d['headline'], dict(label='Visible needles', value='2', state='ok', note='6 of 40 cells hidden, not counted'))
        self.assertEqual([(b['id'], b['level'], b['notify']) for b in d['banners']], [('needlebox-v135-visible-count', 'info', True)])
        self.assertNotIn('actions', d)
        self.assertFalse(v['stacks'][0]['held'] or v['stacks'][0]['occluded'] or v['stacks'][0]['provisional'])
        self.assertEqual(d, D.build({k: x for k, x in v.items() if k != 'display'}))      # the fixture is what the worker builds
        self.assertLessEqual(set(collect_all(d)), KEYS)                                    # no key outside the version 1 contract
    def test_fixtures_use_every_contract_key(self):
        used = set()                       # collect_keys adds the keys of every dict nested in a display
        for name in ('tv_final.labels.json', 'tv_provisional.labels.json', 'needle.labels.json', 'global.state.json'):
            collect_keys(load(name)['display'], used)
        self.assertEqual(used, KEYS)
    def test_document_names_every_key_and_limit(self):
        doc = (ROOT / 'docs/display.md').read_text()
        for word in sorted(KEYS) + ['262144', '16384', '12000', '400', 'feed', 'workers', 'caps', 'action_reply']:
            self.assertIn(word, doc)


def part(name, **entry):
    return {'v': 1, name: entry if name == 'headline' else [entry]}


# These cases catch missing type checks, off-by-one bounds, and invalid references
# independently of the fixtures (which are also consumed by the other workers).
ENTRIES = {
    'headline': dict(label='Total', value='', state='unknown'),
    'shapes': dict(kind='point', pts=[[0, 0]], color='ok'),
    'rows': dict(id='r', title='Row', value='', state='ok'),
    'banners': dict(id='b', level='info', text='Info'),
    'layers': dict(id='layer', title='Layer', on=True),
    'actions': dict(id='action', label='Action'),
}
TEXT_BOUNDS = [
    ('headline', 'label', 1, 40), ('headline', 'value', 0, 12), ('headline', 'note', 0, 120),
    ('shapes', 'label', 1, 24), ('rows', 'id', 1, 64), ('rows', 'title', 1, 60),
    ('rows', 'value', 0, 12), ('rows', 'note', 0, 160), ('banners', 'id', 1, 64),
    ('banners', 'text', 1, 200), ('layers', 'title', 1, 40), ('layers', 'note', 0, 100),
    ('actions', 'label', 1, 28), ('actions', 'confirm', 1, 160),
]


@pytest.mark.parametrize('name,key,low,high', TEXT_BOUNDS)
def test_text_bounds_and_code_points(name, key, low, high):
    for length in (low, high):
        d = part(name, **dict(ENTRIES[name], **{key: '🩺' * length}))
        assert P.validate_display(d) is d
    for value in ([None, True, 42, [], {}, 'x' * (high + 1)] + ([''] if low else [])):
        with pytest.raises(ValueError, match='^display: .*' + key):
            P.validate_display(part(name, **dict(ENTRIES[name], **{key: value})))


@pytest.mark.parametrize('name,key', [('shapes', 'dash'), ('banners', 'notify'),
                                    ('layers', 'on'), ('actions', 'enabled')])
def test_boolean_fields(name, key):
    for value in (True, False):
        P.validate_display(part(name, **dict(ENTRIES[name], **{key: value})))
    for value in (0, 1, None, 'true', []):
        with pytest.raises(ValueError, match='^display: .*' + key):
            P.validate_display(part(name, **dict(ENTRIES[name], **{key: value})))


@pytest.mark.parametrize('bad', [None, [], 1, {}, {'v': True}, {'v': 1.0}, {'v': '1'}])
def test_display_object_and_integer_version(bad):
    with pytest.raises(ValueError, match='^display:'):
        P.validate_display(bad)


@pytest.mark.parametrize('name', list(ENTRIES))
def test_sections_and_entries_are_correct_types(name):
    for value in (None, True, 3, 'text', {} if name != 'headline' else []):
        with pytest.raises(ValueError, match='^display:'):
            P.validate_display({'v': 1, name: value})
    if name != 'headline':
        for value in (None, [], 'text', 3):
            with pytest.raises(ValueError, match='^display:'):
                P.validate_display({'v': 1, name: [value]})
    for key in ENTRIES[name]:
        entry = dict(ENTRIES[name])
        del entry[key]
        with pytest.raises(ValueError, match='^display:'):
            P.validate_display(part(name, **entry))


@pytest.mark.parametrize('name,key', [('headline', 'state'), ('rows', 'state'), ('shapes', 'label_state')])
def test_every_state_and_invalid_state_types(name, key):
    for state in ('ok', 'settling', 'check', 'held', 'unknown', 'alert'):
        P.validate_display(part(name, **dict(ENTRIES[name], **{key: state})))
    for state in ('fresh', None, [], {}, 1):
        with pytest.raises(ValueError, match='^display: .*state'):
            P.validate_display(part(name, **dict(ENTRIES[name], **{key: state})))


@pytest.mark.parametrize('kind,count', [('polygon', 3), ('polygon', 256), ('box', 2), ('point', 1)])
def test_geometry_limits(kind, count):
    P.validate_display(part('shapes', kind=kind, pts=[[-8192, 8192]] * count, color='#a0b1c2'))
    for pts in (None, {}, [[0]], [[0, 1, 2]], [(0, 1)], [[True, 0]],
                [[float('inf'), 0]], [[0, -8193]], [[0, 8193]], [[0, '1']]):
        with pytest.raises(ValueError, match='^display: .*(points|coordinate)'):
            P.validate_display(part('shapes', kind=kind, pts=pts, color='ok'))


@pytest.mark.parametrize('kind,pts', [('polygon', []), ('box', [[0, 0]]),
                                    ('point', [[0, 0], [1, 1]]), ('circle', [[0, 0]])])
def test_invalid_shape_kinds_and_point_counts(kind, pts):
    with pytest.raises(ValueError, match='^display:'):
        P.validate_display(part('shapes', kind=kind, pts=pts, color='ok'))


def test_colors_and_declared_layers():
    for color in ('ok', 'settling', 'check', 'held', 'unknown', 'alert', *[f'c{i}' for i in range(8)], '#012abc', '#A1b2C3'):
        P.validate_display(part('shapes', **dict(ENTRIES['shapes'], color=color)))
    for color in ('red', 'c8', '#fff', '#gggggg', [], None):
        with pytest.raises(ValueError, match='^display: .*color'):
            P.validate_display(part('shapes', **dict(ENTRIES['shapes'], color=color)))
    d = part('shapes', **dict(ENTRIES['shapes'], layer='a'))
    d['layers'] = [dict(id='a', title='A', on=False)]
    P.validate_display(d)
    d['shapes'][0]['layer'] = 'b'
    with pytest.raises(ValueError, match='^display: .*layer'):
        P.validate_display(d)


@pytest.mark.parametrize('name,maximum', [('shapes', 400), ('rows', 64), ('banners', 4), ('layers', 8), ('actions', 6)])
def test_list_caps_and_unique_ids(name, maximum):
    entries = [dict(ENTRIES[name], **({'id': f'a{i}'} if name != 'shapes' else {})) for i in range(maximum)]
    P.validate_display({'v': 1, name: entries})
    with pytest.raises(ValueError, match='^display: .*' + name):
        P.validate_display({'v': 1, name: entries + [entries[0]]})
    if name != 'shapes':
        with pytest.raises(ValueError, match='^display: .*unique'):
            P.validate_display({'v': 1, name: [entries[0], entries[0]]})


def test_total_points_exact_boundary():
    shape = dict(kind='polygon', color='ok', pts=[[0, 0]] * 250)
    d = {'v': 1, 'shapes': [copy.deepcopy(shape) for _ in range(48)]}
    P.validate_display(d)
    d['shapes'][0]['pts'].append([0, 0])
    with pytest.raises(ValueError, match='^display: .*points'):
        P.validate_display(d)


@pytest.mark.parametrize('name,good,bad', [
    ('actions', ['a', '0', 'a.b-c_d', 'a' * 64], ['', 'A', '.a', 'a\n', 'a b', 'a' * 65, None, []]),
    ('layers', ['a', 'a0_b', 'a' * 32], ['', '0', 'A', 'a.b', 'a\n', 'a' * 33, None, []]),
])
def test_identifier_patterns(name, good, bad):
    for value in good:
        P.validate_display(part(name, **dict(ENTRIES[name], id=value)))
    for value in bad:
        with pytest.raises(ValueError, match='^display: .*id'):
            P.validate_display(part(name, **dict(ENTRIES[name], id=value)))


def test_details_bounds():
    row = dict(ENTRIES['rows'], details=[dict(label='l' * 40, text='t' * 120)] * 6)
    P.validate_display(part('rows', **row))
    for details in (None, {}, [None], [{}], [dict(label='', text='')], [dict(label='l' * 41, text='')],
                    [dict(label='l', text='t' * 121)], [dict(label='l', text=None)], row['details'] * 2):
        with pytest.raises(ValueError, match='^display: .*details'):
            P.validate_display(part('rows', **dict(row, details=details)))


def input_display(spec):
    return part('actions', id='a', label='A', input=spec)


def test_input_variants_and_optional_defaults():
    for spec in (dict(kind='number'), dict(kind='number', min=2, max=2, value=2, integer=True),
                 dict(kind='number', min=-1.5, value=3.5, integer=False), dict(kind='text'),
                 dict(kind='text', max_len=120), dict(kind='choice', choices=[dict(value='a', label='A')])):
        P.validate_display(input_display(spec))
    # Only finiteness is required of the prefill; the submitted value is checked by consumers.
    P.validate_display(input_display(dict(kind='number', min=0, max=1, integer=True, value=2.5)))
    for spec in (None, [], {}, dict(kind='date'), dict(kind=[]), dict(kind='text', label=''),
                 dict(kind='text', label='l' * 61), dict(kind='number', min=2, max=1)):
        with pytest.raises(ValueError, match='^display: .*input'):
            P.validate_display(input_display(spec))


@pytest.mark.parametrize('key', ['min', 'max', 'value'])
@pytest.mark.parametrize('value', [True, None, '1', float('nan'), float('inf'), -float('inf'), []])
def test_number_input_requires_finite_non_bool_numbers(key, value):
    with pytest.raises(ValueError, match='^display: .*input'):
        P.validate_display(input_display(dict(kind='number', **{key: value})))


def test_text_input_integer_and_choice_bounds():
    for value in (0, 121, 1.5, True, None, '80'):
        with pytest.raises(ValueError, match='^display: .*input'):
            P.validate_display(input_display(dict(kind='text', max_len=value)))
    for value in (0, 1, None, 'true'):
        with pytest.raises(ValueError, match='^display: .*input'):
            P.validate_display(input_display(dict(kind='number', integer=value)))
    choices = [dict(value='v' * 64, label='l' * 40)] * 12
    P.validate_display(input_display(dict(kind='choice', label='l' * 60, choices=choices)))
    for value in (None, [], {}, choices + choices[:1], [None], [{}], [dict(value='', label='L')],
                  [dict(value='v' * 65, label='L')], [dict(value='v', label='')], [dict(value='v', label='l' * 41)]):
        with pytest.raises(ValueError, match='^display: .*input'):
            P.validate_display(input_display(dict(kind='choice', choices=value)))


@pytest.mark.parametrize('scope,limit', [('record', 262144), ('state', 16384)])
def test_encoded_size_and_unknown_json_values(scope, limit):
    d = dict(v=1, future='')
    overhead = len(json.dumps(d, separators=(',', ':')).encode('utf-8'))
    d['future'] = 'x' * (limit - overhead)
    assert P.validate_display(d, scope=scope) is d
    d['future'] += 'x'
    with pytest.raises(ValueError, match='^display: .*size'):
        P.validate_display(d, scope=scope)
    for value in (float('nan'), object(), {1, 2}):
        with pytest.raises(ValueError, match='^display: .*JSON'):
            P.validate_display(dict(v=1, future=value), scope=scope)
    d = dict(v=1, future='🩺' * (limit // 12))
    with pytest.raises(ValueError, match='^display: .*size'):
        P.validate_display(d, scope=scope)


def test_invalid_scope_and_state_action_boundary():
    with pytest.raises(ValueError, match='^display: .*scope'):
        P.validate_display(dict(v=1), scope='feed')
    P.validate_display(dict(v=1, actions=[dict(id=f'a{i}', label='A') for i in range(4)]), scope='state')


def test_workers_complete_validation_and_identity():
    workers = [dict(id=str(i), label='Worker', state='idle') for i in range(8)]
    workers[0].update(id='w' * 256, label='l' * 60, note='n' * 120, state='lost')
    assert P.validate_workers(workers) is workers
    assert P.validate_workers([]) == []
    for key, value in [('id', ''), ('id', 'w' * 257), ('id', None), ('label', ''), ('label', 'l' * 61),
                       ('note', 'n' * 121), ('note', None), ('state', []), ('state', 'busy')]:
        with pytest.raises(ValueError, match='^workers:'):
            P.validate_workers([dict(workers[0], **{key: value})])
    for key in ('id', 'label', 'state'):
        w = dict(workers[0]); del w[key]
        with pytest.raises(ValueError, match='^workers:'):
            P.validate_workers([w])
    for bad in (None, {}, 'workers', [None], [[]], [workers[0]] * 2,
                [dict(id='a', label='A', state='lost'), dict(id='b', label='B', state='lost')]):
        with pytest.raises(ValueError, match='^workers:'):
            P.validate_workers(bad)
