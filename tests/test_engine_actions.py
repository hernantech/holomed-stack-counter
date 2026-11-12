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

