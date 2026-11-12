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


ACTIONS = [dict(id='zero', label='Zero the scale', confirm='Zero now?'),
           dict(id='set_n', label='Set N', input=dict(kind='number', min=0, max=60, integer=True))]

class EngineActionTests(unittest.TestCase):   # setUp: self.server = a reference server made with actions=ACTIONS, served on a
    def setUp(self):
        import threading
        import numpy as np
        from engines.reference.server import make_server
        p = patch.dict('sys.modules', modelzoo=FAKE_MODELZOO)
        p.start()
        self.addCleanup(p.stop)
        self.servers = []
        self.addCleanup(self.close_servers)
        def start(actions):
            server = make_server(actions=actions)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            self.servers.append((server, thread))
            return server, f'http://127.0.0.1:{server.server_port}'
        self.server, url = start(ACTIONS)
        _, self.bad_url = start([dict(id='Bad Id', label='x')])
        self.engine = make_engine(url)
        self.engine.configure(engine_stream(counter=True))
        self.frame = np.zeros((1080,1920,3), dtype=np.uint8)

    def close_servers(self):
        for server, thread in self.servers:
            server.shutdown()
            server.server_close()
            thread.join()

    def test_inputs_are_checked_before_posting(self):
        for value in (-1, 61, 1.5, True, '12', None):
            with self.assertRaises(ValueError):
                self.engine.action('engine.set_n', value)
        self.assertEqual(self.server.actions_received, [])

    def test_disabled_action_is_not_posted(self):
        self.engine.engines.specs[MID]['actions'][0]['enabled'] = False
        with self.assertRaises(ValueError): self.engine.action('engine.zero')
        self.assertEqual(self.server.actions_received, [])

    def test_catalog_actions_reach_the_display_with_a_prefix(self):   # thread; self.engine = an InferenceEngine configured on it
        ids = [a['id'] for a in self.engine.infer(self.frame, meta())['display']['actions']]      # FRAME: a 1080p uint8 frame
        self.assertEqual(ids, ['engine.zero', 'engine.set_n'])
    def test_action_is_posted_with_model_value_and_case(self):
        self.assertEqual(self.engine.action('engine.set_n', 12), {'message': 'done'})
        sent = self.server.actions_received[-1]
        self.assertEqual(sent['body'], dict(schema='holomed-engine/1', model_id='ref_islands', action='set_n', value=12))
        self.assertEqual({k.lower(): v for k, v in sent['headers'].items()}['x-case-id'], CASES.current('cam102'))
    def test_refusal_is_the_engines_message(self):
        self.server.behaviour['action_reply'] = dict(schema='holomed-engine/1', ok=False, message='not while counting')
        with self.assertRaisesRegex(ValueError, 'not while counting'): self.engine.action('engine.zero')
    def test_unlisted_action_is_never_posted(self):
        with self.assertRaisesRegex(ValueError, 'no action'): self.engine.action('engine.other')
        self.assertEqual(self.server.actions_received, [])
    def test_bad_actions_block_is_ignored_and_the_model_still_runs(self):
        rows = EngineRegistry({'reference': self.bad_url}).catalog()   # a second server made with actions=[dict(id='Bad Id', label='x')]
        self.assertEqual((rows[0]['enabled'], rows[0]['actions']), (True, []))

class CaseRaceTests(EngineTestCase):
    def setUp(self):
        super().setUp()
        p = patch.dict('sys.modules', modelzoo=FAKE_MODELZOO)
        p.start()
        self.addCleanup(p.stop)

    def test_new_box_during_a_read_discards_the_old_case(self):
        engine = make_engine(self.engine.url)
        engine.configure(engine_stream(counter=True))
        first = CASES.current('cam102')
        real = engine.engines.infer
        def infer(*args, **kwargs):
            record = real(*args, **kwargs)
            engine.action('case.new')
            return record
        with patch.object(engine.engines, 'infer', side_effect=infer):
            self.assertIsNone(engine.infer(self.frame, meta()))
        fresh = engine.infer(self.frame, meta(2))
        self.assertNotEqual(fresh['engine']['case_id'], first)
        self.assertEqual(fresh['engine']['case_id'], CASES.current('cam102'))

    def test_new_box_counts_again_when_the_model_votes(self):
        from engines.reference.server import VOTE, SCENE
        self.engine.server.vote, self.engine.server.scene = VOTE, SCENE
        try:
            engine = make_engine(self.engine.url)
            engine.configure(engine_stream(counter=True))
            engine.infer(self.frame, meta())
            self.assertIsNotNone(engine.vote_session)
            engine.action('case.new')
            self.assertTrue(engine.vote_session.recount_pending)      # the reads so far belong to the old box
        finally:
            self.engine.server.vote = self.engine.server.scene = None

    def test_new_box_before_the_vote_session_exists_still_restarts_the_count(self):
        from engines.reference.server import VOTE, SCENE
        self.engine.server.vote, self.engine.server.scene = VOTE, SCENE
        try:
            engine = make_engine(self.engine.url)
            engine.configure(engine_stream(counter=True))
            real, pressed = engine._vote_session, []
            def vote_session():
                if not pressed:
                    pressed.append(engine.action('case.new'))      # the button lands before the first session is created
                return real()
            engine._vote_session = vote_session
            self.assertIsNone(engine.infer(self.frame, meta()))    # a read begun before the new box is dropped
            self.assertTrue(engine.vote_session.recount_pending)   # and so is whatever the new session took from it
        finally:
            self.engine.server.vote = self.engine.server.scene = None

    def test_runtime_drops_a_result_finished_after_an_action(self):
        import threading
        from test_engine_bridge import until
        entered, release = threading.Event(), threading.Event()
        engine = make_engine(self.engine.url)
        real = engine.infer
        def infer(*args):
            record = real(*args)
            entered.set()
            release.wait(2)
            return record
        engine.infer = infer
        emitted = []
        runtime = MultiWorkerRuntime(lambda feed:engine, emitted.append)
        self.addCleanup(runtime.close)
        self.addCleanup(release.set)
        runtime.set_streams({'cam102':engine_stream(counter=True)})
        until(self, lambda:runtime.states()['cam102']['ready'])
        runtime.submit(meta(), self.frame)
        self.assertTrue(entered.wait(2))
        runtime.action('cam102', 'case.new')
        release.set()
        runtime.submit(meta(2), self.frame)
        until(self, lambda:any(m['type']=='result' and m['result']['seq']==2 for m in emitted))
        self.assertEqual([m['result']['seq'] for m in emitted if m['type']=='result'], [2])

    def test_a_refused_action_keeps_the_read_in_flight(self):
        import threading
        from test_engine_bridge import until
        entered, release = threading.Event(), threading.Event()
        engine = make_engine(self.engine.url)
        real = engine.infer
        def infer(*args):
            record = real(*args)
            entered.set()
            release.wait(2)
            return record
        engine.infer = infer
        emitted = []
        runtime = MultiWorkerRuntime(lambda feed:engine, emitted.append)
        self.addCleanup(runtime.close)
        self.addCleanup(release.set)
        runtime.set_streams({'cam102':engine_stream(counter=True)})
        until(self, lambda:runtime.states()['cam102']['ready'])
        runtime.submit(meta(), self.frame)
        self.assertTrue(entered.wait(2))
        with self.assertRaisesRegex(ValueError, 'no action'):
            runtime.action('cam102', 'no.such.action')       # a stale button: nothing changed, so nothing is discarded
        release.set()
        until(self, lambda:any(m['type']=='result' for m in emitted))
        self.assertEqual([m['result']['seq'] for m in emitted if m['type']=='result'], [0])

    def test_no_read_starts_while_an_action_is_running(self):
        import threading
        import time
        from test_engine_bridge import until
        in_action, finish = threading.Event(), threading.Event()
        engine = make_engine(self.engine.url)
        real_action, real_infer, reads = engine.action, engine.infer, []
        def action(*args):
            in_action.set()
            finish.wait(2)
            return real_action(*args)
        def infer(*args):
            reads.append(1)
            return real_infer(*args)
        engine.action, engine.infer = action, infer
        runtime = MultiWorkerRuntime(lambda feed:engine, lambda message:None)
        self.addCleanup(runtime.close)
        self.addCleanup(finish.set)
        runtime.set_streams({'cam102':engine_stream(counter=True)})
        until(self, lambda:runtime.states()['cam102']['ready'])
        acting = threading.Thread(target=runtime.action, args=('cam102', 'case.new'), daemon=True)
        acting.start()
        self.assertTrue(in_action.wait(2))
        runtime.submit(meta(), self.frame)
        time.sleep(.3)                                   # six scheduler ticks
        self.assertEqual(reads, [])
        finish.set()
        acting.join(2)
        until(self, lambda:reads == [1])

    def test_a_read_that_fails_after_an_action_leaves_the_feed_state_alone(self):
        import threading
        import time
        from offload.campaign import RetryableCampaignError
        from test_engine_bridge import until
        for error in (RuntimeError('boom'), RetryableCampaignError('later')):
            with self.subTest(error=type(error).__name__):
                entered, release = threading.Event(), threading.Event()
                engine = make_engine(self.engine.url)
                def infer(*args):
                    entered.set()
                    release.wait(2)
                    raise error
                engine.infer = infer
                runtime = MultiWorkerRuntime(lambda feed:engine, lambda message:None)
                self.addCleanup(runtime.close)
                self.addCleanup(release.set)
                runtime.set_streams({'cam102':engine_stream(counter=True)})
                until(self, lambda:runtime.states()['cam102']['ready'])
                runtime.submit(meta(), self.frame)
                self.assertTrue(entered.wait(2))
                runtime.action('cam102', 'case.new')
                release.set()
                time.sleep(.3)
                state = runtime.states()['cam102']
                self.assertEqual((state['ready'], state['error']), (True, None))


class ActionHookTests(EngineTestCase):
    def setUp(self):
        super().setUp()
        p = patch.dict('sys.modules', modelzoo=FAKE_MODELZOO)
        p.start()
        self.addCleanup(p.stop)

    def runtime(self):
        from test_engine_bridge import until
        runtime = MultiWorkerRuntime(lambda feed: make_engine(self.engine.url), lambda message: None)
        self.addCleanup(runtime.close)
        runtime.set_streams({'cam102': engine_stream(counter=True)})
        until(self, lambda: runtime.states()['cam102']['ready'])
        return runtime

    def test_on_action_runs_after_the_action_with_no_lock_held(self):
        import threading
        runtime, seen = self.runtime(), []
        def hook(feed):
            def probe():
                got = runtime.cv.acquire(timeout=1)
                if got: runtime.cv.release()
                seen.append((feed, got))
            thread = threading.Thread(target=probe)
            thread.start(); thread.join(2)
        runtime.on_action = hook
        self.assertEqual(runtime.action('cam102', 'case.new'), {'message': 'New box started'})
        self.assertEqual(seen, [('cam102', True)])

    def test_a_failing_cleanup_does_not_fail_the_action(self):
        runtime = self.runtime()
        runtime.on_action = lambda feed: 1 / 0
        self.assertEqual(runtime.action('cam102', 'case.new'), {'message': 'New box started'})
