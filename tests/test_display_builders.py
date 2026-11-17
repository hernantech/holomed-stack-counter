import copy
import json
import math
import unittest
from unittest.mock import patch
from offload import display as D, protocol as P
from test_engine_bridge import EngineTestCase, wire, make_engine, engine_stream, MID, meta, FAKE_MODELZOO


def needle_record(shown=34, held=False, provisional=False, cells=(), alerts=(), case_id='c1'):
    roi = [600, 300, 1300, 800]
    stack = dict(track=1, name='needle_box', shown=shown, roi=roi, polys=[], held=held, provisional=provisional)
    instances = [dict(track=1, name='needle_box', xyxy=roi, polys=[], class_id=0)]
    for k, (name, number) in enumerate(cells):
        instances.append(dict(track=k+2, name=name, source_instance_id=number, xyxy=[700+k*200, 490, 720+k*200, 510], polys=[], class_id=k+1))
    return dict(engine=dict(name='needlebox', case_id=case_id), counter=True, stacks=[stack], instances=instances, alerts=list(alerts))


def dense_record(stacks=60, points=1024):
    poly = [[round(900 + 200*math.cos(k*2*math.pi/points), 1), round(500 + 200*math.sin(k*2*math.pi/points), 1)] for k in range(points)]
    return dict(engine=dict(name='reference'), counter=True, mask_model=MID, uid=1, counter_heads='engine_reference', n_inst=stacks,
                classes={'forceps_stack': stacks}, t_ms={}, instances=[],
                stacks=[dict(track=i, shown=4, name='forceps_stack', polys=[copy.deepcopy(poly)], roi=[600,300,1300,800]) for i in range(stacks)])

from test_engine_vote import FakeEngine, SessionTests, frame_meta

def vote_records(script, frames=40):
    session, out = FakeEngine(script).session(), []
    for k in range(frames):
        record = session.step(SessionTests.still, frame_meta(k))
        if record is not None: out.append(record)
    return out
def reads(records): return [r for r in records if not r['engine']['vote']['heartbeat']]
def tray(record):
    r = copy.deepcopy(record); r['engine']['name'] = 'trayvision'; d = D.build(r); P.validate_display(d); return d
CHECK = [[4, 8, 9, 8], [4, 8, 10, 8]] + [[4, 8, 9, 8]] * 3

class TrayTests(unittest.TestCase):
    def test_final_with_a_check_island_is_never_settled(self):
        d = tray(reads(vote_records(CHECK))[2])
        self.assertEqual(d['headline'], dict(label='Tray total', value='29', state='check', note='Re-reading islands that disagreed'))
        self.assertEqual([(r['title'], r['value'], r['state']) for r in d['rows']],
                         [('Forceps stack', '4', 'ok'), ('Forceps stack', '8', 'ok'), ('Forceps stack', '9', 'check'), ('Forceps stack', '8', 'ok')])
        self.assertEqual(d['rows'][2]['note'], 'Check: reads 9, 10, 9')
        self.assertEqual([(s['label'], s['label_state']) for s in d['shapes']], [('4', 'ok'), ('8', 'ok'), ('9', 'check'), ('8', 'ok')])
        self.assertEqual(tray(reads(vote_records(CHECK))[-1])['headline'], dict(label='Tray total', value='29', state='ok'))
    def test_missing_read_is_unknown_never_one(self):
        final = [r for r in vote_records([[4, 'null']] * 3, 16) if r.get('count', {}).get('kind') == 'vote'][0]
        d = tray(final)
        self.assertEqual((d['headline']['value'], d['headline']['state']), ('–', 'unknown'))
        self.assertEqual([d['rows'][1][k] for k in ('value', 'state', 'note')], ['–', 'unknown', 'Could not be read'])
        self.assertNotIn('1', [r['value'] for r in d['rows']] + [s.get('label') for s in d['shapes']])
    def test_provisional_reads_are_settling(self):
        d = tray(reads(vote_records([[4, 8, 9, 8]] * 3))[0])
        self.assertEqual(d['headline'], dict(label='Tray total', value='29', state='settling', note='Read 1 of 3'))
        self.assertEqual({r['state'] for r in d['rows']}, {'settling'})
    def test_moving_scene_has_a_blank_headline(self):
        d = tray(vote_records([[4, 8]] * 3, 1)[0])
        self.assertEqual(d['headline'], dict(label='Tray total', value='–', state='settling', note='Waiting for a still scene'))
        self.assertEqual(d.get('rows', []), [])
    def test_no_range_note_for_counts_outside_5_to_13(self):
        self.assertNotIn('range', json.dumps(tray(reads(vote_records(CHECK))[-1])).lower())


class TrayVisionInstanceTests(unittest.TestCase):
    def test_a_second_trayvision_instance_gets_the_tray_wording(self):
        stack = dict(track=1, shown=8, name='forceps_stack', polys=[[[10, 10], [60, 10], [60, 90], [10, 90]]], roi=[10, 10, 60, 90])
        labels = {}
        for engine in ('trayvision', 'trayvision1117', 'reference'):
            record = dict(engine=dict(name=engine), counter=True, stacks=[dict(stack)], instances=[], count=dict(value=8, kind='single_read_sum'))
            labels[engine] = P.validate_display(D.build(record))['headline']['label']
        self.assertEqual(labels, dict(trayvision='Tray total', trayvision1117='Tray total', reference='Total'))

class NeedleTests(unittest.TestCase):
    def test_held_count_removed_and_to_check_cells(self):
        alerts = [dict(level='alert', text='Needle removed from cell 7'), dict(level='warn', text='Detector and cross-check disagree on 1 cell')]
        d = D.build(needle_record(held=True, cells=[('needle', 3), ('needle_removed', 7), ('check', 12)], alerts=alerts))
        P.validate_display(d)
        self.assertEqual(d['headline'], dict(label='Needles', value='34', state='held', note='Held: box not seen, last count shown'))
        box = d['shapes'][0]
        self.assertEqual([box[k] for k in ('kind', 'dash', 'label', 'label_state', 'layer')], ['box', True, '34', 'held', 'box'])
        self.assertEqual([(s['kind'], s['color'], s.get('label'), s['layer']) for s in d['shapes'][1:]],
                         [('point', 'ok', None, 'cells'), ('point', 'alert', '7', 'flags'), ('point', 'check', '12', 'flags')])
        self.assertEqual([(r['id'], r['value'], r['state']) for r in d['rows']], [('needles', '34', 'held'), ('removed', '1', 'alert'), ('check', '1', 'check')])
        self.assertEqual([(b['level'], b['text'], b.get('notify', False)) for b in d['banners']],
                         [('alert', alerts[0]['text'], True), ('warn', alerts[1]['text'], False)])
    def test_provisional_numbers_carry_the_note(self):
        h = D.build(needle_record(provisional=True))['headline']
        self.assertEqual((h['state'], h['note']), ('settling', 'Numbers provisional'))
    def test_banner_ids_are_stable_and_change_with_the_case(self):
        alert = [dict(level='alert', text='Needle removed from cell 7')]
        ids = [D.build(needle_record(alerts=alert, case_id=c))['banners'][0]['id'] for c in ('c1', 'c1', 'c2')]
        self.assertEqual(ids[0], ids[1]); self.assertNotEqual(ids[0], ids[2])


def visible_record(undetected=0, **kw):
    """A v1.35 record: the same shape as needle_record, served by model needle_count_v135."""
    record = needle_record(**kw)
    record['engine'].update(model_id='needle_count_v135', version='v1.35',
                            metadata=dict(needlebox=dict(count_mode='framewise_visible', cells_not_detected=undetected)))
    return record

class VisibleNeedleTests(unittest.TestCase):
    NOTICE = dict(id='needlebox-v135-visible-count', level='info', notify=True,
                  text='Needlebox v1.35 counts the needles visible in this frame. Hidden cells are not counted and no count is carried over.')
    def test_v135_says_visible_and_offers_no_new_box(self):
        d = P.validate_display(D.build(visible_record(shown=11, cells=[('needle', 3)])))
        self.assertEqual(d['headline'], dict(label='Visible needles', value='11', state='ok'))
        self.assertEqual([(r['id'], r['title'], r['value']) for r in d['rows']], [('needles', 'Visible needles', '11')])
        self.assertNotIn('actions', d)
        self.assertEqual(d['banners'], [self.NOTICE])
    def test_notice_id_is_the_same_for_every_case_and_frame(self):      # unlike alert banners, whose ids follow the case
        ids = {D.build(visible_record(shown=n, case_id=c))['banners'][0]['id'] for n, c in ((1, 'c1'), (2, 'c1'), (3, 'c2'), (None, 'c3'))}
        self.assertEqual(ids, {'needlebox-v135-visible-count'})
    def test_notice_comes_first_and_engine_alerts_keep_their_place_within_four(self):
        alerts = [dict(level='warn', text=f'alert {k}') for k in range(4)] + [dict(level='info', text='dup', id='needlebox-v135-visible-count')]
        banners = P.validate_display(D.build(visible_record(alerts=alerts)))['banners']
        self.assertEqual(banners[0], self.NOTICE)
        self.assertEqual([b['text'] for b in banners[1:]], ['alert 0', 'alert 1', 'alert 2'])
    def test_undetected_lattice_slots_and_a_lost_box_are_noted(self):
        self.assertEqual(D.build(visible_record(shown=4, undetected=12))['headline']['note'], '12 of 40 cells not detected')
        self.assertNotIn('hidden', json.dumps(D.build(visible_record(shown=4, undetected=12))['headline']))   # no occlusion claim
        lost = visible_record()
        lost.update(stacks=[], instances=[])
        d = P.validate_display(D.build(lost))
        self.assertEqual(d['headline'], dict(label='Visible needles', value='–', state='unknown', note='Box not found in this frame'))
        self.assertEqual(d['rows'][0]['note'], 'Box not found in this frame')
    def test_odd_or_missing_engine_metadata_never_costs_the_notice(self):
        for metadata in ({}, dict(needlebox=None), dict(needlebox='x'), dict(needlebox=dict(cells_not_detected='3')), dict(needlebox=dict(cells_not_visible=3))):
            record = visible_record(shown=5); record['engine']['metadata'] = metadata
            d = P.validate_display(D.build(record))
            self.assertEqual((d['banners'], d['headline']), ([self.NOTICE], dict(label='Visible needles', value='5', state='ok')))
    def test_a_held_flag_from_another_engine_build_is_never_shown_as_a_carried_count(self):
        d = D.build(visible_record(shown=9, held=True))     # v1.35 never holds; the old "last count shown" note must not appear
        self.assertNotIn('last count', json.dumps(d))
    def test_older_needle_models_keep_their_record_display_and_get_no_notice(self):
        for engine in (dict(name='needlebox', case_id='c1'), dict(name='needlebox', case_id='c1', model_id='needle_count', version='v1.4')):
            record = needle_record(); record['engine'] = engine
            d = D.build(record)
            self.assertEqual(d['headline']['label'], 'Needles')
            self.assertEqual([a['id'] for a in d['actions']], ['case.new'])
            self.assertNotIn('banners', d)

class AttachTests(EngineTestCase):          # EngineTestCase, wire, make_engine, engine_stream, MID from test_engine_bridge;
    def setUp(self):
        super().setUp()
        p = patch.dict('sys.modules', modelzoo=FAKE_MODELZOO)
        p.start()
        self.addCleanup(p.stop)

    def test_dense_outlines_are_thinned_not_dropped(self):      # setUp patches modelzoo as RoutingTests.setUp does
        record = dense_record(stacks=60, points=1024)      # engine `reference`, counter on, one outline of 1024 points per stack
        out = D.attach(record)
        self.assertEqual(len([s for s in out['display']['shapes'] if 'label' in s]), 60)
        self.assertLessEqual(sum(len(s['pts']) for s in out['display']['shapes']), 12000)
        self.assertLessEqual(len(json.dumps(P.validate_result(wire(out)))), P.MAX_JSON)
    def test_builder_failure_drops_only_the_display(self):
        lines, record = [], self.registry.infer(MID, self.frame, meta()); D.LOGGED.clear()
        with patch.dict(D.BUILDERS, reference=lambda record, row=None: 1 / 0):
            out = D.attach(record, log=lines.append); D.attach(record, log=lines.append)
        self.assertNotIn('display', out); self.assertEqual([s['shown'] for s in out['stacks']], [5, 8, 1])
        self.assertEqual(len(lines), 1); self.assertTrue(lines[0].startswith('display dropped (engine_reference_ref_islands): '))
    def test_camera_side_drops_an_invalid_display_and_keeps_the_record(self):
        out = wire(dict(self.registry.infer(MID, self.frame, meta()), display=dict(v=2)))     # wire() runs P.validate_result
        self.assertNotIn('display', out); self.assertEqual([s['shown'] for s in out['stacks']], [5, 8, 1])
    def test_engine_records_carry_a_display_and_the_legacy_keys_are_unchanged(self):
        engine = make_engine(self.engine.url); engine.configure(engine_stream(counter=True))
        record, plain = engine.infer(self.frame, meta()), self.registry.infer(MID, self.frame, meta())
        self.assertEqual(record['display']['headline'], dict(label='Total', value='14', state='ok'))
        for key in ('stacks', 'instances', 'count', 'n_inst', 'classes', 'taxonomy', 'counter_heads'):
            self.assertEqual(record[key], plain[key])
    def test_counter_off_and_non_engine_records_have_no_display(self):
        engine = make_engine(self.engine.url); engine.configure(engine_stream(counter=False))
        self.assertNotIn('display', engine.infer(self.frame, meta()))
        self.assertIsNone(D.build(dict(mask_model='seg7_432', counter=True, stacks=[], instances=[])))

class ProbeTests(EngineTestCase):
    def test_probe_prints_the_attached_display(self):
        import contextlib
        import io
        import os
        from tools import engine_probe
        from offload.engines import EngineClient
        output = io.StringIO()
        with patch.dict(os.environ, HOLOMED_ENGINES=f'reference={self.engine.url}'), \
             patch('cv2.imread', return_value=self.frame), \
             patch.object(EngineClient, 'infer_raw', EngineClient.infer_raw), \
             contextlib.redirect_stdout(output):
            self.assertEqual(engine_probe.main(['--frame', 'unused.png']), 0)
        self.assertIn('display: Total 14 (ok), 3 rows, 3 shapes, 0 banners', output.getvalue())

class ReviewRegressionTests(unittest.TestCase):
    def test_valid_engine_text_fits_the_display_without_losing_the_record(self):
        record = dense_record(stacks=1, points=4)
        record['stacks'][0]['name'] = 'a' * 64
        record['alerts'] = [dict(level='alert', text='b' * 240)]
        record['instances'] = [dict(track=999, name='c' * 64, class_id=2, polys=[[[0,0],[1,0],[1,1]]])]
        D.attach(record)
        self.assertIn('display', record)
        display = P.validate_display(record['display'])
        self.assertEqual(len(display['rows'][0]['title']), 60)
        self.assertEqual(len(display['shapes'][-1]['label']), 24)
        self.assertEqual(len(display['banners'][0]['text']), 200)
        self.assertTrue(display['banners'][0]['notify'])
        self.assertEqual(record['alerts'][0]['text'], 'b' * 240)
        self.assertEqual(record['instances'][0]['name'], 'c' * 64)
    def test_vote_preserves_engine_freshness_flags(self):
        engine = FakeEngine([[4, 8]] * 3)
        real = engine.read
        def read(frame, meta):
            result = real(frame, meta)
            result['instances'][0]['count']['held'] = True
            result['instances'][1]['count']['provisional'] = True
            return result
        engine.read = read
        session = engine.session()
        records = [session.step(SessionTests.still, frame_meta(k)) for k in range(24)]
        final = [r for r in records if r and r.get('count', {}).get('kind') == 'vote'][-1]
        self.assertTrue(final['stacks'][0].get('held'))
        self.assertTrue(final['stacks'][0]['occluded'])
        self.assertTrue(final['stacks'][1].get('provisional'))
        self.assertTrue(final['stacks'][1]['warmup'])
        self.assertEqual([r['state'] for r in D.build(final)['rows']], ['held', 'settling'])
    def test_vote_keeps_flags_from_contributing_reads(self):
        engine = FakeEngine([[4, 8]] * 3)
        real = engine.read
        def read(frame, meta):
            result = real(frame, meta)
            if engine.calls < 3:
                result['instances'][0]['count']['held'] = True
                result['instances'][1]['count']['provisional'] = True
            return result
        engine.read = read
        session = engine.session()
        records = [session.step(SessionTests.still, frame_meta(k)) for k in range(24)]
        final = [r for r in records if r and r.get('count', {}).get('kind') == 'vote'][-1]
        self.assertEqual([r['state'] for r in D.build(final)['rows']], ['held', 'settling'])

    def test_recheck_cannot_erase_a_held_read(self):
        engine = FakeEngine(CHECK)
        real = engine.read
        def read(frame, meta):
            result = real(frame, meta)
            if engine.calls == 4:
                result['instances'][2]['count']['held'] = True
            return result
        engine.read = read
        session = engine.session()
        records = [session.step(SessionTests.still, frame_meta(k)) for k in range(40)]
        final = [r for r in records if r and r.get('count', {}).get('kind') == 'vote'][-1]
        self.assertEqual(D.build(final)['rows'][2]['state'], 'held')
    def test_recount_drops_alerts_from_the_previous_read(self):
        engine = FakeEngine([[4, 8]] * 3)
        real = engine.read
        def read(frame, meta):
            result = real(frame, meta)
            result['raw']['alerts'] = [dict(level='alert', text='Old box alert')]
            return result
        engine.read = read
        session = engine.session()
        for k in range(24):
            session.step(SessionTests.still, frame_meta(k))
        session.request_recount()
        empty = session.step(SessionTests.still, frame_meta(24))
        self.assertEqual(empty['stacks'], [])
        self.assertNotIn('alerts', empty)
    def test_a_read_without_a_value_does_not_flag_the_island(self):
        engine = FakeEngine([[4, 8], [4, 8], [4, 'null']])
        real = engine.read
        def read(frame, meta):
            result = real(frame, meta)
            if engine.calls == 3:
                result['instances'][1]['count']['held'] = True   # the read that gave no value for this island
            return result
        engine.read = read
        session = engine.session()
        records = [session.step(SessionTests.still, frame_meta(k)) for k in range(24)]
        final = [r for r in records if r and r.get('count', {}).get('kind') == 'vote'][-1]
        rows = D.build(final)['rows']
        self.assertEqual([(r['value'], r['state']) for r in rows], [('4', 'ok'), ('8', 'ok')])
    def test_many_reads_fit_the_row_note_and_detail(self):
        record = dense_record(stacks=1, points=4)
        record['stacks'][0].update(check='unresolved', reads=[123456] * 30)
        D.attach(record)
        self.assertIn('display', record)
        row = P.validate_display(record['display'])['rows'][0]
        self.assertEqual((len(row['note']), len(row['details'][0]['text'])), (160, 120))
        self.assertEqual(record['stacks'][0]['reads'], [123456] * 30)

    def test_repeated_alerts_make_one_banner(self):
        same = dict(level='warn', text='Detector and cross-check disagree on 1 cell')
        record = dense_record(stacks=1, points=4)
        record['alerts'] = [same, dict(same), dict(level='alert', text='one', id='x'), dict(level='alert', text='two', id='x')]
        D.attach(record)
        self.assertIn('display', record)
        banners = P.validate_display(record['display'])['banners']
        self.assertEqual([(b['level'], b['text']) for b in banners], [('alert', 'one'), ('warn', same['text'])])
