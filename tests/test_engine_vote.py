"""Engine multi-read vote (spec §6.9): history parity, traced count, matching, values, re-check, gate, session."""
import copy
import json
import unittest
from pathlib import Path

import numpy as np

from engines.reference.server import SCENE, VOTE, catalog
from offload import protocol as P
from offload.engine_vote import (Recheck, SceneGate, VoteSession, cluster, island_value, mode_or_median, parse_polygon,
                                 parse_vote, settled, vote)
from offload.engines import EngineRegistry, IslandTracker, RetryableEngineError, validate_catalog
from test_offload_protocol import meta

FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'tv_vote_history_20261109.json'
CFG = parse_vote(VOTE)  # reads 3, interval 1 s, match 0.08, floor 1, fixed_sources ['fixed_other'], equal 3, cap 9


def isl(cx, value, cy=.5, fixed=False):
    return dict(cx=cx, cy=cy, value=value, fixed=fixed, inst=dict(id=0))


def read(*values, xs=(.2, .4, .6, .8), total=None):
    """One read: islands at fixed x positions; None = island absent, 'null' = present with a null engine count."""
    islands = [isl(x, None if v == 'null' else v) for x, v in zip(xs, values) if v is not None]
    return dict(islands=islands, total=total)


class HistoryParityTests(unittest.TestCase):
    """Sean's 11-09 live run: every island final, tray total and re-check outcome."""
    @classmethod
    def setUpClass(cls):
        cls.fixture = json.loads(FIXTURE.read_text())

    def test_island_finals_and_totals(self):
        islands = totals = 0
        for final in self.fixture['finals']:
            total = 0
            for e in final['islands']:
                if e['fixed']:
                    members = [dict(fixed=True, value=1)] * final['n_reads']
                else:  # measured reads; any read without a measured value enters as an uncounted member
                    members = [dict(fixed=False, value=v) for v in e['h']]
                    members += [dict(fixed=False, value=None)] * (final['n_reads'] - len(e['h']))
                count, check, _, _ = island_value(members, CFG)
                self.assertEqual((count, check), (e['shown'], e['check']), e)
                islands += 1
                total += count
            self.assertEqual(total, final['total'])
            totals += 1
        self.assertEqual((islands, totals), (458, 88))

    def test_recheck_outcomes(self):
        n = 0
        for r in self.fixture['rechecks']:
            for e in r['islands']:
                seq, done = e['reads'], None
                for k in range(3, len(seq) + 1):  # the sequence rule
                    done = settled(seq[:k], 3)
                    if done is not None:
                        break
                self.assertEqual(done, e['final'], e)
                n += 1
            # the same through Recheck: the final's three reads, then one extra read per remaining value
            final = dict(islands=[dict(cx=.1 + .2 * i, cy=.5, count=e['reads'][0], check=True, reads=e['reads'][:3], n_seen=3)
                                  for i, e in enumerate(r['islands'])], total=0)
            rc = Recheck(final, dict(CFG, recheck=dict(equal=3, cap=50)))
            longest = max(len(e['reads']) for e in r['islands'])
            for k in range(3, longest):
                values = [e['reads'][min(k, len(e['reads']) - 1)] for e in r['islands']]
                if rc.add(dict(islands=[isl(.1 + .2 * i, v) for i, v in enumerate(values)]), k) == 'resolved':
                    break
            got = [i['count'] if i['check'] == 'resolved' else None for i in final['islands']]
            self.assertEqual(got, [e['final'] for e in r['islands']], r)
        self.assertEqual(n, 74)


class TracedCountTests(unittest.TestCase):
    def test_traced_count_then_two_rechecks(self):
        final = vote([read(4, 8, 9, 8, total=29), read(4, 8, 10, 8, total=30), read(4, 8, 9, 8, total=29)], CFG)
        self.assertEqual([i['count'] for i in final['islands']], [4, 8, 9, 8])
        self.assertEqual(final['total'], 29)
        self.assertEqual([i['check'] for i in final['islands']], [False, False, True, False])
        self.assertEqual(final['islands'][2]['reads'], [9, 10, 9])
        self.assertEqual(final['frame_totals'], [29, 30, 29])
        rc = Recheck(final, CFG)
        self.assertEqual(rc.add(read(4, 8, 9, 8), 1.), 'continue')
        self.assertEqual(rc.add(read(4, 8, 9, 8), 2.), 'resolved')
        self.assertEqual(final['islands'][2]['check'], 'resolved')
        self.assertEqual(final['islands'][2]['reads'], [9, 10, 9, 9, 9])
        self.assertEqual(final['total'], 29)


class MatchingTests(unittest.TestCase):
    def test_jitter_below_match_is_one_cluster(self):
        reads = [[isl(.50, 5)], [isl(.55, 5, cy=.53)], [isl(.47, 5, cy=.46)]]
        self.assertEqual(len(cluster(reads, .08)), 1)

    def test_island_missing_from_one_of_three_is_kept_from_two_dropped(self):
        final = vote([read(4, 8, 9), read(4, None, 9), read(4, 8, 9)], CFG)
        self.assertEqual([i['count'] for i in final['islands']], [4, 8, 9])
        self.assertEqual(final['islands'][1]['n_seen'], 2)
        final = vote([read(4, 8, 9), read(4, None, 9), read(4, None, 9)], CFG)
        self.assertEqual([i['count'] for i in final['islands']], [4, 9])

    def test_split_island_in_one_read_is_merged_back(self):
        split = dict(islands=[isl(.2, 4), isl(.47, 3), isl(.53, 5), isl(.8, 9)], total=21)
        final = vote([read(4, 8, 9, xs=(.2, .5, .8)), split, read(4, 8, 9, xs=(.2, .5, .8))], CFG)
        self.assertEqual(len(final['islands']), 3)
        self.assertEqual([i['count'] for i in final['islands']], [4, 8, 9])

    def test_drifting_island_clusters_are_merged(self):
        reads = [[isl(.50, 6)], [isl(.60, 6)], [isl(.55, 6)]]  # read 2 is too far from read 1's island
        clusters = cluster(reads, .08)
        self.assertEqual(len(clusters), 1)
        self.assertEqual(sorted(m[0] for m in clusters[0]), [0, 1, 2])

    def test_empty_read_does_not_outvote(self):
        final = vote([read(4, 8), dict(islands=[], total=0), read(4, 8)], CFG)
        self.assertEqual([i['count'] for i in final['islands']], [4, 8])

    def test_geometry_from_latest_read_and_sorted_by_position(self):
        a = [dict(isl(.8, 5, cy=.2), inst=dict(id=1)), dict(isl(.2, 3, cy=.7), inst=dict(id=2))]
        b = [dict(isl(.8, 5, cy=.2), inst=dict(id=11)), dict(isl(.2, 3, cy=.7), inst=dict(id=12))]
        final = vote([dict(islands=a, total=8), dict(islands=b, total=8)], CFG)
        self.assertEqual([i['inst']['id'] for i in final['islands']], [11, 12])  # (cy, cx) order, latest member


class ValueTests(unittest.TestCase):
    def value(self, *vals):
        members = [dict(fixed=v == 'fixed', value=1 if v == 'fixed' else v) for v in vals]
        return island_value(members, CFG)

    def test_mode_or_median(self):
        for vals, want in (([4, 4, 5], 4), ([8, 8, 7], 8), ([5, 6, 7], 6), ([5, 6], 6), ([3, 4, 5, 6], 5)):
            self.assertEqual(mode_or_median(vals), want, vals)

    def test_island_values(self):
        self.assertEqual(self.value(4, 4, 5)[:2], (4, True))
        self.assertEqual(self.value(8, 8, 7)[0], 8)
        self.assertEqual(self.value(5, 6, 7)[0], 6)
        self.assertEqual(self.value(0, 0, 0)[:2], (1, False))  # floor 1
        self.assertEqual(self.value(5, 6)[0], 6)  # round half up
        self.assertEqual(self.value('fixed', 'fixed', 7)[:2], (1, False))  # fixed majority: the label, never CHECK
        self.assertEqual(self.value(5, 'fixed', 6)[:2], (5, True))  # split namer call: the odd read enters as 0
        self.assertEqual(self.value('fixed', 7)[0], 4)  # a tie goes to measured: [7, 0] -> 4
        self.assertEqual(island_value([dict(fixed=False, value=0)] * 3, dict(CFG, floor=0))[0], 0)  # needles: floor 0


class NullCountTests(unittest.TestCase):
    """An engine count of null is a missing read for that island: never a value, never the floor."""
    def members(self, *vals):
        return [dict(fixed=v == 'fixed', value=1 if v == 'fixed' else v) for v in vals]

    def test_null_read_drops_out_of_the_island_vote(self):
        self.assertEqual(island_value(self.members(9, None, 10), CFG), (10, True, [9, 10], 1))
        self.assertEqual(island_value(self.members(8, None, 8), CFG), (8, False, [8, 8], 1))
        self.assertEqual(island_value(self.members('fixed', None, None), CFG), (1, False, [], 2))

    def test_all_null_island_stays_unknown_not_one(self):
        self.assertEqual(island_value(self.members(None, None, None), CFG), (None, False, [], 3))
        final = vote([read(4, 'null', 9), read(4, 'null', 9), read(4, 'null', 9)], CFG)
        self.assertEqual([i['count'] for i in final['islands']], [4, None, 9])
        self.assertEqual([i['null_reads'] for i in final['islands']], [0, 3, 0])
        self.assertIsNone(final['total'])  # never 4 + 1 + 9

    def test_recheck_skips_null_reads(self):
        final = vote([read(4, 9), read(4, 10), read(4, 9)], CFG)
        rc = Recheck(final, CFG)
        self.assertEqual(rc.add(read(4, 'null'), 1), 'continue')
        self.assertEqual(final['islands'][1]['reads'], [9, 10, 9])
        self.assertEqual(final['islands'][1]['null_reads'], 1)
        self.assertEqual(rc.add(read(4, 9), 2), 'continue')
        self.assertEqual(rc.add(read(4, 9), 3), 'resolved')
        self.assertEqual(final['total'], 13)


class ConfigTests(unittest.TestCase):
    def test_parse_vote_and_polygon(self):
        self.assertEqual(parse_vote({})['reads'], 3)
        for bad in (dict(reads=0), dict(match=0), dict(match=-1), dict(reads=2.0), dict(interval_s=float('nan')),
                    dict(floor=-1), dict(fixed_sources='x'), dict(recheck=dict(equal=0)), dict(recheck=dict(cap=-1)), []):
            with self.assertRaises(ValueError, msg=bad):
                parse_vote(bad)
        self.assertEqual(parse_polygon(SCENE), SCENE['polygon'])
        self.assertIsNone(parse_polygon(None))
        for bad in (dict(polygon=[[0, 0], [1, 1]]), dict(polygon=[[0, 0], [1, 2], [0, 1]]), dict(polygon='x'), 'x'):
            with self.assertRaises(ValueError):
                parse_polygon(bad)

    def row(self, vote=VOTE, scene=SCENE, **model):
        cat = catalog('reference', vote=vote, scene=scene)
        cat['models'][0].update(model)
        m = validate_catalog(cat)['models'][0]
        return EngineRegistry._row('reference', 'ref_1', m)

    def test_catalog_rows_carry_vote_scene_and_artifacts(self):
        row = self.row(artifacts={'sam3.pt': 'sha256:abc'})
        self.assertTrue(row['enabled'])
        self.assertEqual(row['vote'], CFG)
        self.assertEqual(row['scene_polygon'], SCENE['polygon'])
        self.assertEqual(row['artifacts'], {'sam3.pt': 'sha256:abc'})
        self.assertIn('3-read vote', row['note'])
        self.assertIsNone(self.row(vote=None, scene=None)['vote'])

    def test_bad_vote_or_scene_disables_only_that_row(self):
        for vote, scene, why in ((dict(VOTE, reads=0), SCENE, 'invalid vote block'), (dict(VOTE, match=0), SCENE, 'invalid vote block'),
                                 (VOTE, dict(polygon=[[0, 0]]), 'invalid scene block')):
            row = self.row(vote=vote, scene=scene)
            self.assertFalse(row['enabled'])
            self.assertEqual(row['state'], 'disabled')
            self.assertIn(why, row['reason'])


class GateTests(unittest.TestCase):
    def frames(self):
        still = np.full((1080, 1920, 3), 90, np.uint8)
        still[200:900:40] = 160  # some texture
        inside = still.copy(); inside[500:620, 900:1100] = 255   # patch inside the polygon
        outside = still.copy(); outside[100:1000, 0:80] = 255  # patch outside it (left margin, x < 0.04)
        return still, inside, outside

    def test_still_frames_start_one_period_after_one_second(self):
        still, _, _ = self.frames()
        gate = SceneGate(SCENE['polygon'])
        self.assertTrue(gate.update(still, 0.))  # first frame counts as moved
        moved = [gate.update(still, t / 4) for t in range(1, 12)]
        self.assertFalse(any(moved))
        self.assertFalse(gate.moving)
        self.assertEqual(gate.period, 1)

    def test_brightness_step_alone_is_not_movement(self):
        still, inside, _ = self.frames()
        gate = SceneGate(SCENE['polygon'])
        for t in range(8):
            gate.update(still, t / 4)
        for step in (3, 8, -6):  # sun / exposure drift across a blocking read: same tray, brighter or darker
            lit = np.clip(still.astype(np.int16) + step, 0, 255).astype(np.uint8)
            self.assertFalse(gate.update(lit, 2.5), step)
            self.assertLess(gate.energy, .5)
            gate.update(still, 2.75)
        moved_and_lit = np.clip(inside.astype(np.int16) + 4, 0, 255).astype(np.uint8)
        self.assertTrue(gate.update(moved_and_lit, 3.))  # a real change still trips it, lit or not
        self.assertGreater(gate.energy, 2.)

    def test_change_inside_polygon_moves_outside_does_not(self):
        still, inside, outside = self.frames()
        gate = SceneGate(SCENE['polygon'])
        for t in range(8):
            gate.update(still, t / 4)
        self.assertFalse(gate.update(outside, 2.25))
        self.assertTrue(gate.update(inside, 2.5))
        self.assertTrue(gate.moving)
        whole = SceneGate(None)
        whole.update(still, 0.)
        self.assertTrue(whole.update(outside, .25))  # no polygon: the whole frame is watched


class FakeEngine:
    """read_fn for VoteSession: scripted per-read island values at fixed positions, plus the real record mapping."""
    def __init__(self, script, vote=VOTE):
        cat = catalog('reference', vote=vote, scene=SCENE)
        self.row = EngineRegistry._row('reference', 'ref_1', validate_catalog(cat)['models'][0])
        self.registry = EngineRegistry({})
        self.tracker = IslandTracker()
        self.script, self.calls, self.fail = list(script), 0, set()

    def read(self, frame, m):
        self.calls += 1
        if self.calls in self.fail:
            raise RetryableEngineError('engine reference busy (inference_busy); retrying a newer frame')
        values = self.script.pop(0)
        inst = []
        for k, v in enumerate(values):
            if v is None:
                continue  # island absent from this read; 'null' = present but the engine could not count it
            x = 200 + 400 * k
            inst.append(dict(id=k, class_name='forceps_stack', score=.9, xyxy=[x, 300., x + 200, 700.],
                             polys=[[[x, 300.], [x + 200, 300.], [x + 200, 700.]]], centre=[x + 100, 500.], area=8e4,
                             count=dict(value=None if v == 'null' else v, source='hinge')))
        raw = dict(metadata=dict(coordinate_space='input_pixels', input_wh=[1920, 1080]), instances=inst,
                   count=dict(value=sum(v for v in values if type(v) is int), kind='single_read_sum'), timings_ms=dict(engine_wall=3900.))
        return dict(full_id='engine_reference_ref_islands', name='reference', model_id='ref_islands', row=self.row,
                    identity='holomed-x', sent_wh=[1920, 1080], raw=raw, instances=inst, elapsed_ms=3900., engine_swapped=False)

    def to_record(self, rd, m, items, count, vote_info, assign=True):
        return self.registry.to_record(rd, m, True, self.tracker, items=items, count=count, vote=vote_info, assign=assign)

    def session(self, log=None):
        blank = dict(full_id='engine_reference_ref_islands', name='reference', model_id='ref_islands', row=self.row,
                     identity=None, sent_wh=None, raw=dict(metadata={}, timings_ms={}), instances=[], elapsed_ms=0.,
                     engine_swapped=False)
        return VoteSession(self.read, self.to_record, CFG, SceneGate(SCENE['polygon']), log=log or (lambda line: None),
                           blank_read=blank)


def frame_meta(k, dt=.25):
    m = meta(k)
    m['capture_monotonic_us'] = int(k * dt * 1e6)
    return m


class SessionTests(unittest.TestCase):
    still = np.full((1080, 1920, 3), 90, np.uint8)
    moved = still.copy()
    moved[400:700, 800:1200] = 250

    def run_frames(self, session, frames, start=0):
        out = []
        for k, frame in enumerate(frames, start):
            m = frame_meta(k)
            record = session.step(frame, m)
            if record is not None:
                wire = dict(record, v=1, frame=dict(width=1920, height=1080),
                            **{key: m[key] for key in ('stream_id', 'session_id', 'config_epoch', 'seq', 'capture_monotonic_us')})
                P.validate_result(wire)
                out.append((k, record))
        return out

    def test_moving_reading_hold(self):
        engine = FakeEngine([[4, 8, 9, 8]] * 3)
        session = engine.session()
        out = self.run_frames(session, [self.still] * 32)  # 8 s of still frames, 4 per second
        kinds = [(r['count']['kind'] if 'count' in r else 'empty', r['engine'].get('vote', {}).get('heartbeat')) for _, r in out]
        self.assertEqual(kinds[0], ('empty', True))  # first frame: moved -> empty record clears the edge
        reads = [r for _, r in out if not r['engine']['vote']['heartbeat']]
        self.assertEqual([r['count']['kind'] for r in reads], ['provisional', 'provisional', 'vote'])
        self.assertEqual([[s['shown'] for s in r['stacks']] for r in reads], [[4, 8, 9, 8]] * 3)
        self.assertTrue(all(s.get('warmup') for r in reads[:2] for s in r['stacks']))
        self.assertTrue(all('warmup' not in s and 'confirmed' not in s for s in reads[2]['stacks']))
        self.assertEqual(reads[2]['count'], dict(value=29, kind='vote', source='harness_vote', frame_totals=[29, 29, 29], period=1))
        self.assertEqual(reads[2]['counter_heads'], 'engine_reference_vote3')
        self.assertEqual(engine.calls, 3)
        held = [(k, r) for k, r in out if r['engine']['vote']['heartbeat'] and 'count' in r]
        self.assertGreaterEqual(len(held), 3)
        times = [k * .25 for k, _ in out]
        beats = [b - a for (a, b), (_, r) in zip(zip(times, times[1:]), out[1:]) if r['engine']['vote']['heartbeat']]
        self.assertTrue(beats and all(gap >= .999 for gap in beats))  # no heartbeat sooner than 1 s after the last emission
        seqs = [r['seq'] for _, r in out]
        self.assertEqual(seqs, sorted(set(seqs)))
        self.assertTrue(all(r['t_ms']['total'] >= 1000 and r['t_ms']['held'] == 1 for _, r in held))
        self.assertEqual([s['track'] for s in held[-1][1]['stacks']], [s['track'] for s in reads[2]['stacks']])
        self.assertEqual(session.state, 'HOLD')

    def test_hold_never_reads_and_movement_restarts(self):
        engine = FakeEngine([[5, 7]] * 6)
        session = engine.session()
        self.run_frames(session, [self.still] * 24)
        self.assertEqual((engine.calls, session.state), (3, 'HOLD'))
        self.run_frames(session, [self.still] * 20, start=24)
        self.assertEqual(engine.calls, 3)  # HOLD: no engine calls
        out = self.run_frames(session, [self.moved] + [self.moved] * 4, start=44)
        self.assertEqual(session.state, 'MOVING')
        self.assertTrue(all(r['stacks'] == [] and r['instances'] == [] for _, r in out))
        self.run_frames(session, [self.moved] * 24, start=49)
        self.assertEqual((engine.calls, session.state), (6, 'HOLD'))
        self.assertEqual(session.gate.period, 2)

    def test_movement_mid_job_voids_it(self):
        engine = FakeEngine([[5, 7]] * 5)
        session = engine.session()
        out = self.run_frames(session, [self.still] * 10)  # reads 1 (t=1.25) and 2 (t=2.25)
        self.assertEqual(engine.calls, 2)
        out += self.run_frames(session, [self.moved] * 3, start=10)
        self.assertEqual(session.state, 'MOVING')
        self.assertFalse(any(r.get('count', {}).get('kind') == 'vote' for _, r in out))
        self.assertEqual(session.stats['voided'], 1)

    def test_retryable_error_keeps_the_reads(self):
        engine = FakeEngine([[5, 7]] * 3)
        engine.fail = {2}
        session = engine.session()
        with self.assertRaises(RetryableEngineError):
            self.run_frames(session, [self.still] * 12)
        self.assertEqual(len(session.job['reads']), 1)
        out = self.run_frames(session, [self.still] * 16, start=12)
        self.assertEqual([r['count']['kind'] for _, r in out if not r['engine']['vote']['heartbeat']], ['provisional', 'vote'])
        self.assertEqual(engine.calls, 4)

    def test_check_island_turns_amber_then_resolves(self):
        lines = []
        engine = FakeEngine([[4, 8, 9, 8], [4, 8, 10, 8], [4, 8, 9, 8], [4, 8, 9, 8], [4, 8, 9, 8]])
        session = engine.session(lines.append)
        out = self.run_frames(session, [self.still] * 40)
        reads = [r for _, r in out if not r['engine']['vote']['heartbeat']]
        final = reads[2]
        self.assertEqual([s.get('confirmed') for s in final['stacks']], [None, None, False, None])
        self.assertEqual(final['stacks'][2]['check'], 'open')
        self.assertEqual(final['stacks'][2]['reads'], [9, 10, 9])
        resolved = reads[-1]
        self.assertEqual((resolved['engine']['vote']['state'], resolved['engine']['vote']['extra']), ('HOLD', 2))
        self.assertEqual(resolved['stacks'][2]['check'], 'resolved')
        self.assertNotIn('confirmed', resolved['stacks'][2])
        self.assertEqual(resolved['stacks'][2]['shown'], 9)
        self.assertEqual(resolved['count']['value'], 29)
        self.assertEqual((engine.calls, session.state), (5, 'HOLD'))
        self.assertEqual(session.stats, dict(finals=1, checks=1, resolved=1, unresolved=0, restarts=0, voided=0))
        self.assertTrue(lines[0].startswith('engine vote final feed=cam102 period=1 total=29 islands=4,8,9,8 check=[3]'))
        self.assertIn('recheck resolved after 2 extra read(s)', lines[1])

    def test_recheck_cap_and_restart(self):
        rc = Recheck(vote([read(4, 9), read(4, 10), read(4, 9)], CFG), dict(CFG, recheck=dict(equal=3, cap=3)))
        self.assertEqual([rc.add(read(4, v), t) for t, v in enumerate((10, 9, 10))], ['continue', 'continue', 'cap'])
        self.assertEqual(rc.final['islands'][1]['check'], 'unresolved')
        rc = Recheck(vote([read(4, 9), read(4, 10), read(4, 9)], CFG), CFG)
        self.assertEqual(rc.add(read(4, 9, 3), 1), 'skip')
        self.assertEqual(rc.add(read(4, 9), 2), 'continue')
        self.assertEqual(rc.add(read(4, 9, 3), 3), 'skip')
        self.assertEqual(rc.add(read(4, 9, 3), 4), 'restart')

    def test_unresolved_island_stays_amber_in_records(self):
        engine = FakeEngine([[4, 9], [4, 10], [4, 9]] + [[4, 10], [4, 9]] * 5)
        session = engine.session()
        out = self.run_frames(session, [self.still] * 70)
        last = [r for _, r in out if not r['engine']['vote']['heartbeat']][-1]
        self.assertEqual((last['stacks'][1]['check'], last['stacks'][1]['confirmed']), ('unresolved', False))
        self.assertEqual((engine.calls, session.state), (12, 'HOLD'))  # 3 reads + cap 9

    def test_null_counts_are_flagged_and_never_inflate_the_total(self):
        engine = FakeEngine([[4, 8], [4, 'null'], [4, 8]])
        out = self.run_frames(engine.session(), [self.still] * 16)
        final = [r for _, r in out if r.get('count', {}).get('kind') == 'vote'][0]
        self.assertEqual([s['shown'] for s in final['stacks']], [4, 8])
        self.assertEqual((final['stacks'][1]['null_reads'], final['stacks'][1]['reads']), (1, [8, 8]))
        self.assertNotIn('null_reads', final['stacks'][0])
        self.assertEqual((final['count']['value'], final['count']['null_reads'], final['count']['unknown_islands']), (12, 1, 0))
        engine = FakeEngine([[4, 'null']] * 3)
        out = self.run_frames(engine.session(), [self.still] * 16)
        final = [r for _, r in out if r.get('count', {}).get('kind') == 'vote'][0]
        self.assertEqual([s['shown'] for s in final['stacks']], [4, None])  # clients show "-", never 1
        self.assertEqual([s['pool'] for s in final['stacks']], [4., None])
        self.assertEqual((final['count']['value'], final['count']['unknown_islands'], final['count']['null_reads']), (None, 1, 3))

    def test_engine_swap_restarts_the_count(self):
        engine = FakeEngine([[5, 7]] * 5)
        session = engine.session()
        real = engine.read
        swapped = {2}

        def read(frame, m):
            rd = real(frame, m)
            rd['engine_swapped'] = engine.calls in swapped
            return rd
        engine.read = read
        session.read_fn = read
        self.run_frames(session, [self.still] * 28)
        self.assertEqual(session.stats['restarts'], 1)
        self.assertEqual((engine.calls, session.state), (5, 'HOLD'))  # read 1, swap voids the job, then 3 fresh reads


if __name__ == '__main__':
    unittest.main()
