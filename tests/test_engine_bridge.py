"""holomed-engine/1 bridge: registry, catalog, native bytes, record mapping, contract checks,
error mapping, InferenceEngine routing and worker recovery (spec §3)."""
import json
import os
import socket
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from engines.reference.server import make_server
from offload import protocol as P
from offload.campaign import PREFIX as CAMPAIGN, RetryableCampaignError, TAXONOMY, CampaignClient
from offload.engines import (EngineClient, EngineRegistry, IslandTracker, RetryableEngineError, frame_identity,
                             is_engine, parse_engines)
from offload.inference import InferenceEngine
from offload.worker import MultiWorkerRuntime, WorkerRuntime, inference_period
from test_offload_protocol import meta, stream

MID = 'engine_reference_ref_islands'
FAKE_MODELZOO = SimpleNamespace(load_registry=lambda **kw: ([dict(id='seg7_432', label='legacy', enabled=True)], None),
                                macshim=SimpleNamespace(COUNTERS=[dict(id='pool_v1', label='Pool v1')]))


def dead_url():
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        return f'http://127.0.0.1:{s.getsockname()[1]}'


class Engine:
    """A reference engine on a free loopback port, in a background thread."""
    def __init__(self, name='reference', behaviour=None):
        self.server = make_server(0, name, behaviour)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f'http://127.0.0.1:{self.server.server_port}'

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def wire(record, m=None):
    m = m or meta()
    return P.validate_result(dict(record, v=1, frame=dict(width=1920, height=1080),
                                  **{k: m[k] for k in ('stream_id', 'session_id', 'config_epoch', 'seq', 'capture_monotonic_us')}))


def until(test, predicate, timeout=5.):
    end = time.monotonic() + timeout
    while not predicate() and time.monotonic() < end:
        time.sleep(.005)
    test.assertTrue(predicate())


class EngineTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.frame = np.random.default_rng(0).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def setUp(self):
        self.engine.server.behaviour.clear()
        self.registry = EngineRegistry({'reference': self.engine.url})


class RegistryTests(EngineTestCase):
    def test_parsing_good_spec(self):
        self.assertEqual(parse_engines(' trayvision=http://127.0.0.1:8781, needle=http://localhost:8782/ '),
                         {'trayvision': 'http://127.0.0.1:8781', 'needle': 'http://localhost:8782'})
        self.assertEqual(parse_engines('v6=http://[::1]:9000'), {'v6': 'http://[::1]:9000'})
        self.assertEqual(parse_engines(''), {})
        self.assertEqual(EngineRegistry.from_env({}).catalog(), [])
        self.assertEqual(EngineRegistry.from_env({'HOLOMED_ENGINE_TIMEOUT_S': '5'}).timeout, 5.)
        self.assertEqual(EngineRegistry.from_env({}).timeout, 60.)

    def test_parsing_rejects_off_host_and_bad_names(self):
        for spec in ('a=http://10.0.0.1:8781', 'a=http://example.com:8781', 'a=https://127.0.0.1:8781',
                     'a=http://127.0.0.1:8781/path', 'a=http://127.0.0.1:8781?x=1', 'a=http://u@127.0.0.1:8781',
                     'a=http://u:p@localhost:8781', 'a=http://127.0.0.1', 'a=http://127.0.0.1:1,a=http://127.0.0.1:2',
                     'Bad=http://127.0.0.1:1', 'my_engine=http://127.0.0.1:1', '1abc=http://127.0.0.1:1',
                     'campaign=http://127.0.0.1:1', 'noequals', 'x' * 33 + '=http://127.0.0.1:1',
                     ','.join(f'e{i}=http://127.0.0.1:{9000 + i}' for i in range(9))):
            with self.assertRaises(ValueError, msg=spec):
                parse_engines(spec)
        for timeout in ('abc', '0', '-1', 'nan', 'inf', '601'):
            with self.assertRaises(ValueError):
                EngineRegistry.from_env({'HOLOMED_ENGINE_TIMEOUT_S': timeout})
        with self.assertRaises(ValueError):
            EngineRegistry.from_env({'HOLOMED_ENGINES': 'tv=http://192.168.1.5:8781'})

    def test_model_id_resolution(self):
        self.assertTrue(is_engine('engine_trayvision_tv_h229a'))
        self.assertFalse(is_engine(CAMPAIGN + 'y7_tile') or is_engine('seg7_432') or is_engine(None))
        self.assertEqual(EngineRegistry.resolve('engine_trayvision_tv_h229a'), ('trayvision', 'tv_h229a'))
        for bad in ('engine_trayvision', 'engine__x', 'engine_Tv_x', 'campaign_y7_tile', 'engine_tv_', 'engine_tv_X'):
            with self.assertRaises(ValueError, msg=bad):
                EngineRegistry.resolve(bad)


class CatalogTests(EngineTestCase):
    def test_rows_render_in_deployed_clients(self):
        rows = self.registry.catalog()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row['id'], MID)
        self.assertEqual((row['kind'], row['service'], row['engine'], row['model_id']), ('campaign', 'engine', 'reference', 'ref_islands'))
        self.assertEqual(row['input'], dict(width=1920, height=1080))
        self.assertEqual(row['output'], dict(width=1920, height=1080))
        self.assertEqual(row['accepts'], [[1920, 1080]])
        self.assertTrue(row['counter_supported'] and row['enabled'])
        self.assertEqual(row['counting'], dict(per_instance=True, image=True))
        self.assertEqual((row['count_source'], row['state'], row['task']), ('engine', 'idle', 'count'))
        self.assertEqual(row['taxonomy'], 'engine/reference/ref_islands')
        self.assertEqual(row['classes'], ['forceps_stack', 'other'])
        self.assertFalse(row['deployable'])
        self.assertEqual(self.registry.info('reference')['health']['device'], 'cpu')
        json.dumps(rows, allow_nan=False)

    def test_catalog_is_cached_for_15_seconds(self):
        client = self.registry.clients['reference']
        with patch.object(client, 'models', wraps=client.models) as models:
            self.registry.catalog(); self.registry.catalog()
            self.assertEqual(models.call_count, 1)
            self.registry.catalog(force=True)
            self.assertEqual(models.call_count, 2)

    def test_engine_never_seen_gives_disabled_placeholder(self):
        rows = EngineRegistry({'down': dead_url()}).catalog()
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual((row['id'], row['kind'], row['service'], row['state']), ('engine_down', 'campaign', 'engine', 'disabled'))
        self.assertFalse(row['enabled'] or row['counter_supported'])
        self.assertTrue(row['reason'].startswith('engine unreachable'))
        self.assertEqual((row['classes'], row['input'], row['output']), ([], {}, {}))

    def test_engine_down_after_seen_keeps_last_rows_disabled(self):
        engine = Engine()
        try:
            registry = EngineRegistry({'reference': engine.url})
            self.assertTrue(registry.catalog()[0]['enabled'])
        finally:
            engine.close()
        rows = registry.catalog(force=True)
        self.assertEqual([r['id'] for r in rows], [MID])
        self.assertFalse(rows[0]['enabled'])
        self.assertEqual(rows[0]['state'], 'disabled')
        self.assertTrue(rows[0]['reason'].startswith('engine unreachable'))
        self.assertEqual(rows[0]['input'], dict(width=1920, height=1080))

    def test_name_mismatch_disables_rows(self):
        before = self.engine.server.frames
        rows = EngineRegistry({'other': self.engine.url}).catalog()
        self.assertEqual(rows[0]['id'], 'engine_other_ref_islands')
        self.assertFalse(rows[0]['enabled'])
        self.assertIn('engine name mismatch', rows[0]['reason'])
        with self.assertRaisesRegex(RuntimeError, 'name mismatch'):
            EngineRegistry({'other': self.engine.url}).infer('engine_other_ref_islands', self.frame, meta())
        self.assertEqual(self.engine.server.frames, before)

    def test_unknown_schema_and_engine_disabled_model(self):
        client = self.registry.clients['reference']
        from engines.reference.server import catalog
        future = dict(catalog('reference'), schema='holomed-engine/2')
        with patch.object(client, '_request', return_value=future):
            row = self.registry.catalog(force=True)[0]
        self.assertFalse(row['enabled'])
        self.assertIn('unsupported engine schema', row['reason'])
        off = catalog('reference')
        off['models'][0].update(enabled=False, reason='weights missing')
        with patch.object(client, '_request', side_effect=lambda path: off if path == '/models' else
                          dict(schema='holomed-engine/1', ready=False, error='warming')):
            row = self.registry.catalog(force=True)[0]
        self.assertEqual((row['enabled'], row['reason'], row['state']), (False, 'weights missing', 'disabled'))


class FrameTests(EngineTestCase):
    def test_native_1080p_bytes_headers_and_identity(self):
        record = self.registry.infer(MID, self.frame, meta(3))
        sent = self.engine.server.received[-1]
        identity = frame_identity(meta(3))
        self.assertEqual(sent['body'], self.frame.tobytes())
        headers = {k.lower(): v for k, v in sent['headers'].items()}
        self.assertEqual(headers['content-type'], 'application/octet-stream')
        self.assertEqual(headers['content-length'], str(1920 * 1080 * 3))
        self.assertEqual((headers['x-model-id'], headers['x-frame-identity']), ('ref_islands', identity))
        self.assertEqual((headers['x-frame-width'], headers['x-frame-height']), ('1920', '1080'))
        self.assertEqual(record['uid'], identity)
        self.assertEqual(record['engine']['frame_identity'], identity)
        self.assertEqual(record['engine']['sent_wh'], [1920, 1080])
        self.assertTrue(identity.startswith('holomed-') and len(identity) == 8 + 64)

    def test_4k_is_area_downscaled_to_1080p(self):
        frame = cv2.resize(self.frame, (3840, 2160), interpolation=cv2.INTER_NEAREST)
        record = self.registry.infer(MID, frame, meta())
        body = self.engine.server.received[-1]['body']
        self.assertEqual(len(body), 1920 * 1080 * 3)
        self.assertEqual(body, cv2.resize(frame, (1920, 1080), interpolation=cv2.INTER_AREA).tobytes())
        self.assertEqual(record['engine']['sent_wh'], [1920, 1080])

    def test_720p_and_bad_dtype_are_refused_before_any_request(self):
        self.registry.catalog()
        before = self.engine.server.frames
        with self.assertRaisesRegex(ValueError, r'needs at least 1920×1080'):
            self.registry.infer(MID, self.frame[:720, :1280], meta())
        for frame in (self.frame.astype(np.float32), self.frame[..., 0]):
            with self.assertRaises(ValueError):
                self.registry.infer(MID, frame, meta())
        self.assertEqual(self.engine.server.frames, before)

    def test_downscale_rescales_coordinates_to_overlay_grid(self):
        # An engine that accepts only 960x540: coordinates come back in 960x540 pixels.
        from engines.reference.server import catalog, islands
        half = catalog('reference')
        half['models'][0]['input']['accepts'] = [[960, 540]]
        client = self.registry.clients['reference']

        def request(path, body=None, headers=None, timeout=2.):
            if path == '/models': return half
            if path == '/health': return dict(schema='holomed-engine/1', ready=True, error=None)
            self.assertEqual(len(body), 960 * 540 * 3)
            inst = islands(960, 540)
            return dict(schema='holomed-engine/1', model_id='ref_islands', frame_identity=headers['X-Frame-Identity'],
                        metadata=dict(coordinate_space='input_pixels', input_wh=[960, 540]), instances=inst,
                        count=dict(value=14, kind='single_read_sum'), timings_ms={})
        with patch.object(client, '_request', side_effect=request):
            record = self.registry.infer(MID, self.frame, meta())
        self.assertEqual(record['engine']['sent_wh'], [960, 540])
        self.assertEqual(record['instances'][0]['xyxy'], [300., 300., 600., 700.])
        self.assertEqual(record['stacks'][0]['polys'][0][0], [375., 300.])
        self.assertEqual(record['stacks'][0]['centre'], [450., 500.])
        self.assertAlmostEqual(record['stacks'][0]['area'], 105000.)


class RecordTests(EngineTestCase):
    def test_counted_islands_become_legacy_stacks(self):
        tracker = IslandTracker()
        record = self.registry.infer(MID, self.frame, meta(1), counter=True, tracker=tracker)
        stacks = record['stacks']
        self.assertEqual([s['shown'] for s in stacks], [5, 8, 1])
        self.assertEqual([s['pool'] for s in stacks], [5., 8., 1.])
        self.assertTrue(all(type(s['pool']) is float and type(s['track']) is int for s in stacks))
        self.assertEqual([s['track'] for s in stacks], [1, 2, 3])
        self.assertEqual([s['name'] for s in stacks], ['forceps_stack', 'forceps_stack', 'other'])
        self.assertEqual(stacks[0]['roi'], [300., 300., 600., 700.])
        self.assertEqual(stacks[0]['count_source'], 'fixed')
        self.assertEqual(stacks[0]['attrs'], dict(fixture=True))
        self.assertTrue(all(s['skipped'] is False and s['occluded'] is False for s in stacks))
        self.assertNotIn('rings', stacks[0])
        self.assertNotIn('confirmed', stacks[0])
        self.assertEqual(record['count'], dict(value=14, kind='single_read_sum', source='engine'))
        self.assertEqual((record['counter'], record['counter_heads']), (True, 'engine_reference'))
        self.assertTrue(record['counter_supported'])
        self.assertEqual(record['taxonomy'], 'engine/reference/ref_islands')
        self.assertNotEqual(record['taxonomy'], TAXONOMY)
        self.assertEqual((record['mask_model'], record['n_inst']), (MID, 3))
        self.assertEqual(record['classes'], {'forceps_stack': 2, 'other': 1})
        self.assertEqual([i['class_id'] for i in record['instances']], [0, 0, 1])
        self.assertEqual([i['source_instance_id'] for i in record['instances']], [0, 1, 2])
        self.assertIn('total', record['t_ms'])
        self.assertIn('engine_wall', record['t_ms'])
        self.assertGreater(record['rate_hz'], 0)
        wire(record, meta(1))
        again = self.registry.infer(MID, self.frame, meta(2), counter=True, tracker=tracker)
        self.assertEqual([s['track'] for s in again['stacks']], [1, 2, 3])

    def test_null_island_count_shows_dash(self):
        def mutate(r, h):
            r['instances'][1]['count']['value'] = None
            r['count']['value'] = None
        self.engine.server.behaviour['mutate'] = mutate
        record = self.registry.infer(MID, self.frame, meta())
        self.assertEqual([s['shown'] for s in record['stacks']], [5, None, 1])
        self.assertEqual(record['stacks'][1]['pool'], None)
        self.assertIsNone(record['count']['value'])
        wire(record)

    def test_counter_off_keeps_instances_only(self):
        record = self.registry.infer(MID, self.frame, meta(), counter=False)
        self.assertEqual(record['stacks'], [])
        self.assertFalse(record['counter'])
        self.assertEqual(record['counter_heads'], 'none')
        self.assertNotIn('count', record)
        self.assertEqual(len(record['instances']), 3)
        self.assertEqual([i['track'] for i in record['instances']], [1, 2, 3])
        wire(record)

    def test_oversized_record_drops_attrs_first(self):
        def mutate(r, h):
            for item in r['instances']:
                item['attrs'] = dict(blob='x' * 400_000)
        self.engine.server.behaviour['mutate'] = mutate
        record = self.registry.infer(MID, self.frame, meta())
        self.assertTrue(all('attrs' not in s for s in record['stacks']))
        wire(record)


class ContractTests(EngineTestCase):
    def check_rejected(self, mutate):
        self.engine.server.behaviour['mutate'] = mutate
        tracker = IslandTracker()
        with self.assertRaises(ValueError):
            self.registry.infer(MID, self.frame, meta(), tracker=tracker)
        self.assertEqual(tracker.update_index, 0)  # nothing was accepted

    def test_malformed_responses_are_rejected(self):
        def inst(**kw):
            return lambda r, h: r['instances'][0].update(kw)
        cases = dict(
            schema=lambda r, h: r.update(schema='holomed-engine/2'),
            model_id=lambda r, h: r.update(model_id='other'),
            frame_identity=lambda r, h: r.update(frame_identity='holomed-old'),
            coordinate_space=lambda r, h: r['metadata'].update(coordinate_space='eval_pixels_1920x1080'),
            input_wh=lambda r, h: r['metadata'].update(input_wh=[1280, 720]),
            score_null=inst(score=None),
            score_nan_token=inst(score=float('nan')),
            score_above_one=inst(score=1.5),
            unknown_class=inst(class_name='forcep_stack'),
            class_id_mismatch=inst(class_id=1),
            xyxy_len3=inst(xyxy=[1, 2, 3]),
            xyxy_outside=inst(xyxy=[0, 0, 4000, 10]),
            polygon_two_points=inst(polys=[[[1, 2], [3, 4]]]),
            count_missing=lambda r, h: r['instances'][0].pop('count') and None,
            count_float=inst(count=dict(value=5.0, source='hinge')),
            count_negative=inst(count=dict(value=-1, source='hinge')),
            count_bool=inst(count=dict(value=True, source='hinge')),
            image_count_missing=lambda r, h: r.pop('count') and None,
            duplicate_ids=lambda r, h: r['instances'][1].update(id=0),
            timing_infinity_token=lambda r, h: r['timings_ms'].update(x=float('inf')),
            timing_overflow=lambda r, h: json.dumps(r).replace('"engine_wall": 1.0', '"engine_wall": 1e999').encode(),
            attrs_overflow=lambda r, h: json.dumps(r).replace('"fixture": true', '"fixture": 1e999').encode(),
            non_object=lambda r, h: b'[]',
            invalid_json=lambda r, h: b'{"schema":',
            too_large=lambda r, h: b'{"pad":"' + b'x' * (16 * 1024 * 1024) + b'"}',
        )
        for name, mutate in cases.items():
            with self.subTest(name):
                self.check_rejected(mutate)

    def test_counts_on_a_model_that_does_not_count_are_rejected(self):
        from engines.reference.server import catalog
        plain = catalog('reference')
        plain['models'][0]['counting'] = dict(per_instance=False, image=False)
        client = self.registry.clients['reference']
        real = client._request
        with patch.object(client, '_request', side_effect=lambda path, *a, **kw: plain if path == '/models' else real(path, *a, **kw)):
            self.assertFalse(self.registry.catalog(force=True)[0]['counter_supported'])
            self.check_rejected(None)  # the reference engine always sends counts

        def strip(r, h):
            r.pop('count')
            for item in r['instances']:
                item.pop('count')
        self.engine.server.behaviour['mutate'] = strip
        with patch.object(client, '_request', side_effect=lambda path, *a, **kw: plain if path == '/models' else real(path, *a, **kw)):
            record = self.registry.infer(MID, self.frame, meta(), counter=True)
        self.assertEqual((record['stacks'], record['counter'], record['counter_supported']), ([], False, False))
        self.assertNotIn('count', record)


class ErrorTests(EngineTestCase):
    def raised(self, **behaviour):
        self.engine.server.behaviour.update(behaviour)
        with self.assertRaises(Exception) as caught:
            self.registry.infer(MID, self.frame, meta())
        return caught.exception

    def test_retryable_http_errors(self):
        for status, code, text in ((503, 'inference_busy', 'busy'), (503, 'not_ready', 'warming up'),
                                   (500, 'engine_error', 'engine_error'), (502, 'bad_gateway', 'HTTP 502')):
            with self.subTest(code):
                exc = self.raised(status=status, error=code)
                self.assertIsInstance(exc, RetryableEngineError)
                self.assertIsInstance(exc, RetryableCampaignError)
                self.assertIn(text, str(exc))
                self.assertEqual(exc.retry_after, 2.)

    def test_retry_after_header_overrides_default(self):
        exc = self.raised(status=503, error='not_ready', retry_after=5)
        self.assertEqual(exc.retry_after, 5)
        self.assertEqual(RetryableEngineError('x').retry_after, RetryableCampaignError.retry_after)
        self.engine.server.behaviour['retry_after'] = 600
        self.assertEqual(self.raised().retry_after, 30)

    def test_connection_refused_is_retryable(self):
        self.registry.catalog()
        self.registry.clients['reference'].url = dead_url()
        with self.assertRaises(RetryableEngineError) as caught:
            self.registry.infer(MID, self.frame, meta())
        self.assertIn('unavailable', str(caught.exception))
        with self.assertRaises(RetryableEngineError):
            EngineRegistry({'reference': dead_url()}).infer(MID, self.frame, meta())

    def test_timeout_is_retryable(self):
        registry = EngineRegistry({'reference': self.engine.url}, timeout=.2)
        registry.catalog()
        self.engine.server.behaviour['delay'] = .6
        with self.assertRaises(RetryableEngineError):
            registry.infer(MID, self.frame, meta())
        time.sleep(.5)  # let the slow request finish before the next test

    def test_client_errors_are_hard(self):
        for status, code in ((400, 'unknown_model'), (400, 'bad_frame_size'), (404, 'not_found')):
            with self.subTest(code):
                exc = self.raised(status=status, error=code)
                self.assertIsInstance(exc, RuntimeError)
                self.assertNotIsInstance(exc, RetryableCampaignError)
                self.assertIn(code, str(exc))
        self.engine.server.behaviour.clear()
        client = EngineClient('reference', self.engine.url)
        row = dict(self.registry.catalog()[0], model_id='nope')
        with self.assertRaisesRegex(RuntimeError, 'unknown_model') as caught:
            client.infer_raw(row, self.frame, 'holomed-x')
        self.assertNotIsInstance(caught.exception, RetryableCampaignError)

    def test_concurrent_request_gets_busy(self):
        self.registry.catalog()
        self.engine.server.behaviour['delay'] = .4
        errors = []

        def run():
            try:
                EngineRegistry({'reference': self.engine.url}).infer(MID, self.frame, meta())
            except Exception as exc:
                errors.append(exc)
        first = threading.Thread(target=run)
        first.start()
        until(self, lambda: self.engine.server.busy.locked())
        with self.assertRaises(RetryableEngineError) as caught:
            self.registry.infer(MID, self.frame, meta())
        self.assertIn('busy', str(caught.exception))
        first.join()
        self.assertEqual(errors, [])


if __name__ == '__main__':
    unittest.main()
