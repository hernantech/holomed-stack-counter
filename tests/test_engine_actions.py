import unittest
import uuid
from unittest.mock import patch
from offload import display as D
from offload.engines import CASES, CaseRegistry, EngineRegistry
from offload.worker import MultiWorkerRuntime
from test_engine_bridge import EngineTestCase, make_engine, engine_stream, MID, meta, FAKE_MODELZOO
from test_engine_vote import FakeEngine, SessionTests, frame_meta
from test_display_builders import needle_record

def case_header(server): return {k.lower(): v for k, v in server.received[-1]['headers'].items()}['x-case-id']

class CaseTests(EngineTestCase):
    def test_case_id_survives_configure_and_session_change(self):
        self.registry.infer(MID, self.frame, meta(1)); first = case_header(self.engine.server)
        self.assertRegex(first, r'^[0-9a-f]{32}$')
        other = dict(meta(2), session_id=str(uuid.uuid4()), config_epoch=5)
        record = EngineRegistry({'reference': self.engine.url}).infer(MID, self.frame, other)
        self.assertEqual((case_header(self.engine.server), record['engine']['case_id']), (first, first))
    def test_new_box_replaces_it_for_that_feed_only(self):
        a, b = CASES.current('cam102'), CASES.current('ptz20x')
        self.assertNotEqual(CASES.new('cam102'), a); self.assertEqual(CASES.current('ptz20x'), b)
    def test_long_idle_gap_starts_a_new_case(self):
        now = [0.0]; cases = CaseRegistry(idle_s=1800, clock=lambda: now[0]); first = cases.current('f')
        now[0] = 1799; self.assertEqual(cases.current('f'), first)
        now[0] += 1801; self.assertNotEqual(cases.current('f'), first)

class RecountTests(unittest.TestCase):       # FakeEngine, SessionTests, frame_meta from test_engine_vote
    def run_frames(self, session, n, start): return [session.step(SessionTests.still, frame_meta(k)) for k in range(start, start + n)]
    def test_count_again_voids_and_recounts(self):
        engine = FakeEngine([[5, 7]] * 6); session = engine.session()
        self.run_frames(session, 24, 0); self.assertEqual((engine.calls, session.state), (3, 'HOLD'))
        session.request_recount()
        out = [r for r in self.run_frames(session, 24, 24) if r is not None]
        self.assertEqual(out[0]['stacks'], [])
        self.assertEqual((engine.calls, session.state, session.stats['restarts']), (6, 'HOLD', 1))
    def test_recount_during_a_read_discards_that_read(self):
        engine = FakeEngine([[5, 7]] * 6); session = engine.session(); real = engine.read
        def read(frame, m):
            if engine.calls == 2: session.request_recount()      # pressed while read 3 is in flight
            return real(frame, m)
        session.read_fn = read
        out = [r for r in self.run_frames(session, 14, 0) if r is not None]            # read 3 happens on frame 13
        self.assertFalse(any(r.get('count', {}).get('kind') == 'vote' for r in out))
        self.assertEqual(out[-1]['stacks'], [])
        later = [r for r in self.run_frames(session, 12, 14) if r is not None and not r['engine']['vote']['heartbeat']]
        self.assertEqual(later[-1]['count']['kind'], 'vote')

class ActionTests(EngineTestCase):
    def setUp(self):
        super().setUp()
        p = patch.dict('sys.modules', modelzoo=FAKE_MODELZOO)
        p.start()
        self.addCleanup(p.stop)

    def test_vote_model_accepts_recount(self):
        from engines.reference.server import VOTE, SCENE
        self.engine.server.vote, self.engine.server.scene = VOTE, SCENE
        try:
            engine = make_engine(self.engine.url)
            engine.configure(engine_stream(counter=True))
            engine.infer(self.frame, meta())
            self.assertEqual(engine.action('vote.recount'), {'message': 'Counting again'})
        finally:
            self.engine.server.vote = self.engine.server.scene = None

    def test_action_the_model_does_not_offer_is_refused(self):
        engine = make_engine(self.engine.url); engine.configure(engine_stream(counter=True))   # the reference model has no vote
        for bad in ('vote.recount', 'nope'):
            with self.assertRaisesRegex(ValueError, 'no action'): engine.action(bad)
    def test_new_box_action_replaces_the_case(self):
        engine = make_engine(self.engine.url); engine.configure(engine_stream(counter=True))
        before = CASES.current('cam102')
        self.assertEqual(engine.action('case.new'), {'message': 'New box started'})
        self.assertNotEqual(CASES.current('cam102'), before)
    def test_runtime_needs_a_running_feed(self):
        runtime = MultiWorkerRuntime(lambda feed: make_engine(self.engine.url), lambda message: None)
        try:
            with self.assertRaisesRegex(ValueError, 'no model is running'): runtime.action('nofeed', 'case.new')
            with self.assertRaisesRegex(ValueError, 'no handler'): runtime.action(None, 'rule.x')
        finally: runtime.close()
    def test_displays_offer_the_actions(self):
        vote = FakeEngine([[4, 8]] * 3).session(); record = [r for r in (vote.step(SessionTests.still, frame_meta(k)) for k in range(8)) if r][-1]
        self.assertEqual(D.build(record)['actions'], [dict(id='vote.recount', label='Count again')])
        self.assertNotIn('actions', D.build(self.registry.infer(MID, self.frame, meta())))
        self.assertEqual(D.build(needle_record())['actions'],        # needle_record from test_display_builders
                         [dict(id='case.new', label='New box', confirm='Start a new box? The record of the current box is cleared.')])
