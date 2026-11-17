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

    def test_only_instances_with_count_become_stacks(self):
        def mutate(r, h):
            r['instances'][2].pop('count')  # drawn, not counted (e.g. needles inside a counted box)
        self.engine.server.behaviour['mutate'] = mutate
        record = self.registry.infer(MID, self.frame, meta())
        self.assertEqual(len(record['instances']), 3)
        self.assertEqual([s['shown'] for s in record['stacks']], [5, 8])
        self.assertEqual([s['track'] for s in record['stacks']], [i['track'] for i in record['instances'][:2]])
        wire(record)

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



def env(**values):
    """HOLOMED_ENGINES etc. for one InferenceEngine construction; unset keys are removed."""
    patched = patch.dict(os.environ, {k: v for k, v in values.items() if v is not None})
    patched.start()
    for key in ('HOLOMED_ENGINES', 'HOLOMED_ENGINE_TIMEOUT_S'):
        if values.get(key) is None:
            os.environ.pop(key, None)
    return patched


def make_engine(url=None):
    patched = env(HOLOMED_ENGINES=f'reference={url}' if url else None)
    try:
        return InferenceEngine()
    finally:
        patched.stop()


def engine_stream(**settings):
    s = stream()
    s['settings'].update(dict(mask_model=MID), **settings)
    return s


def identity(m):
    return {k: m[k] for k in ('stream_id', 'session_id', 'config_epoch')}


class RoutingTests(EngineTestCase):
    def setUp(self):
        super().setUp()
        self.modelzoo = patch.dict('sys.modules', modelzoo=FAKE_MODELZOO)
        self.modelzoo.start()
        self.addCleanup(self.modelzoo.stop)

    def test_engine_model_bypasses_legacy_and_campaign(self):
        engine = make_engine(self.engine.url)
        s = engine_stream(counter=True)
        with patch.object(engine, '_configure_production', side_effect=AssertionError('legacy path called')), \
             patch.object(engine.campaign_client, 'infer', side_effect=AssertionError('campaign path called')):
            engine.configure(s)
            self.assertTrue(engine.ready)
            self.assertIsNone(engine.error)
            self.assertIsNone(engine.pipeline)
            state = engine.state()
            P.validate_state(dict(state, **identity(s)))
            models = state['models']
            self.assertTrue(models['counter']['supported'] and models['counter']['enabled'])
            self.assertTrue(state['toggles']['counter'])
            self.assertIsNone(models['counter']['active'])
            self.assertTrue(all(not c['enabled'] for c in models['counter']['options']))
            options = models['mask']['options']
            self.assertEqual(options[0]['id'], 'seg7_432')
            self.assertTrue(all(o['id'].startswith(CAMPAIGN) for o in options[1:-1]))
            self.assertEqual((options[-1]['id'], options[-1]['state']), (MID, 'idle'))
            self.assertEqual(models['mask']['taxonomy'], 'engine/reference/ref_islands')
            self.assertEqual(state['runtime']['masker'], 'waiting for the engine')

            record = engine.infer(self.frame, meta())
            self.assertEqual([x['shown'] for x in record['stacks']], [5, 8, 1])
            self.assertEqual(engine.engine_active, MID)
            state = engine.state()
            P.validate_state(dict(state, **identity(s)))
            self.assertEqual(state['models']['mask']['active'], MID)
            self.assertEqual(state['models']['mask']['options'][-1]['state'], 'ready')
            self.assertEqual(state['models']['counter']['active'], 'engine_reference')
            self.assertEqual(state['runtime']['masker'], 'ready (engine reference ref_1)')
            self.assertEqual(state['runtime']['counter'], 'engine per-island count')
            self.assertEqual(state['runtime']['backend'], 'engine_http')
            self.assertEqual(state['runtime']['engine']['health']['device'], 'cpu')
            self.assertEqual(state['models']['device']['options'][0]['label'], 'Engine reference (cpu)')
        self.assertEqual(inference_period(s['settings']), s['settings']['count_period'])
        engine.close()
        self.assertIsNone(engine.engine_active)

    def test_counter_toggle_follows_setting(self):
        engine = make_engine(self.engine.url)
        s = engine_stream(counter=False)
        engine.configure(s)
        state = engine.state()
        self.assertTrue(state['models']['counter']['supported'])
        self.assertFalse(state['toggles']['counter'])
        self.assertEqual(state['runtime']['counter'], 'off')
        record = engine.infer(self.frame, meta())
        self.assertEqual((record['stacks'], record['counter']), ([], False))
        self.assertNotIn('count', record)
        self.assertEqual(inference_period(s['settings']), s['settings']['mask_period'])

    def test_pause_off_and_masks_off_send_nothing(self):
        engine = make_engine(self.engine.url)
        for settings in (dict(power='paused'), dict(power='off'), dict(masks=False)):
            with self.subTest(**settings):
                before = self.engine.server.frames
                engine.configure(engine_stream(**settings))
                self.assertIsNone(engine.infer(self.frame, meta()))
                self.assertEqual(self.engine.server.frames, before)
                self.assertEqual(engine.ready, settings.get('power') != 'off')
                if 'power' in settings:
                    self.assertIn('engine process keeps running', engine.state()['runtime']['note'])

    def test_configure_resets_island_tracks(self):
        engine = make_engine(self.engine.url)
        engine.configure(engine_stream())
        engine.infer(self.frame, meta())
        engine.engine_tracker.next_id = 50
        engine.configure(engine_stream())
        self.assertEqual([x['track'] for x in engine.infer(self.frame, meta())['stacks']], [1, 2, 3])

    def test_unknown_or_disabled_engine_model_fails_configure(self):
        for engine, mid, reason in ((make_engine(self.engine.url), 'engine_reference_nope', "does not advertise model 'nope'"),
                                    (make_engine(self.engine.url), 'engine_other_ref_islands', "engine 'other' is not configured"),
                                    (make_engine(self.engine.url), 'engine_Bad', 'invalid engine model id'),
                                    (make_engine(), MID, "engine 'reference' is not configured")):
            with self.subTest(mid=mid, reason=reason):
                engine.configure(engine_stream(mask_model=mid))
                self.assertFalse(engine.ready)
                self.assertIn(reason, engine.error)
                state = engine.state()
                P.validate_state(dict(state, **identity(stream())))
                self.assertEqual(state['models']['mask']['selected'], mid)
                self.assertEqual(state['error'], engine.error)
                self.assertIsNone(engine.infer(self.frame, meta()))

    def test_a_missing_model_error_names_the_models_the_engine_serves(self):
        engine = make_engine(self.engine.url)
        engine.configure(engine_stream(mask_model='engine_reference_nope'))
        served = [r['model_id'] for r in engine.engines.catalog()]
        self.assertEqual(engine.error, f"RuntimeError: engine reference does not advertise model 'nope' (it serves {', '.join(served)})")

    def test_engine_down_at_configure_keeps_feed_alive_until_it_starts(self):
        url = dead_url()
        engine = make_engine(url)
        engine.configure(engine_stream())
        self.assertTrue(engine.ready)  # start order is free: no hard failure
        self.assertIn('engine unreachable', engine.error)
        self.assertIn('engine unreachable', engine.state()['error'])
        with self.assertRaises(RetryableEngineError):
            engine.infer(self.frame, meta())
        late = make_server(int(url.rsplit(':', 1)[1]), 'reference')
        thread = threading.Thread(target=late.serve_forever, daemon=True)
        thread.start()
        try:
            record = engine.infer(self.frame, meta(1))
            self.assertEqual([x['shown'] for x in record['stacks']], [5, 8, 1])
            self.assertIsNone(engine.error)
        finally:
            late.shutdown(); late.server_close(); thread.join()

    def test_campaign_and_legacy_routes_are_unchanged(self):
        engine = make_engine(self.engine.url)
        rows = CampaignClient('').catalog()
        rows[5]['enabled'] = True
        s = stream()
        s['settings'].update(mask_model=rows[5]['id'], counter=True)
        with patch.object(engine.campaign_client, 'catalog', return_value=rows), \
             patch.object(engine, '_configure_production', side_effect=AssertionError('legacy path called')):
            engine.configure(s)
            self.assertTrue(engine.ready)
            self.assertIsNone(engine.engine_model)
            with patch.object(engine.campaign_client, 'infer', return_value={'counter': False}) as run:
                engine.infer(self.frame, meta())
                run.assert_called_once()
            options = engine.state()['models']['mask']['options']
            self.assertEqual(options[-1]['id'], MID)  # engine rows follow campaign rows
        with patch.object(engine, '_configure_production') as legacy:
            engine.configure(stream())
            legacy.assert_called_once()
        self.assertIsNone(engine.engine_model)
        self.assertIsNone(engine.campaign_model)
        self.assertEqual(engine.state()['models']['mask']['options'][-1]['id'], MID)

    def test_no_engines_configured_means_no_engine_rows(self):
        engine = make_engine()
        self.assertEqual(engine.engines.catalog(), [])
        rows = CampaignClient('').catalog()
        s = stream()
        s['settings'].update(mask_model=rows[0]['id'])
        engine.configure(s)
        self.assertFalse(any(o.get('service') == 'engine' for o in engine.state()['models']['mask']['options']))

    def test_compose_passes_engines_through_with_empty_default(self):
        import yaml
        from pathlib import Path
        compose = yaml.safe_load((Path(__file__).resolve().parents[1] / 'deploy/cloud/compose.yaml').read_text())
        worker_env = compose['services']['worker']['environment']
        self.assertEqual(worker_env['HOLOMED_ENGINES'], '${HOLOMED_ENGINES:-}')
        self.assertEqual(EngineRegistry.from_env({'HOLOMED_ENGINES': '', 'HOLOMED_ENGINE_TIMEOUT_S': ''}).catalog(), [])

    def test_edge_default_mask_model_env(self):
        import tempfile
        from offload.edge import EdgeGateway

        class Link:
            def __init__(self): self.streams = []
            def set_stream(self, s): self.streams.append(s)
            def publish(self, m, au): pass
            def status(self): return {'connected': False}
        source = SimpleNamespace(passthrough_codec='h264', stream={'width': 1920, 'height': 1080}, nominal_fps=10, label='t',
                                 status='running', error=None, close=lambda: None, ref_of=lambda n: {'index': n})
        for value, want in ((MID, MID), ('', 'seg7_432'), (None, 'seg7_432')):
            with self.subTest(value=value), tempfile.TemporaryDirectory() as folder:
                patched = env()
                if value is not None:
                    os.environ['HOLOMED_DEFAULT_MASK_MODEL'] = value
                else:
                    os.environ.pop('HOLOMED_DEFAULT_MASK_MODEL', None)
                try:
                    link = Link()
                    edge = EdgeGateway(link, None, folder)
                finally:
                    os.environ.pop('HOLOMED_DEFAULT_MASK_MODEL', None)
                    patched.stop()
                try:
                    edge.attach_source('cam102', source)
                    self.assertEqual(link.streams[-1]['settings']['mask_model'], want)
                finally:
                    edge.stop()

    def test_bad_engine_env_fails_worker_start(self):
        patched = env(HOLOMED_ENGINES='tv=http://10.1.2.3:8781')
        try:
            with self.assertRaises(ValueError):
                InferenceEngine()
        finally:
            patched.stop()


class FakeEngine:
    engine_model = MID

    def __init__(self, calls):
        self.calls = calls

    def configure(self, s): pass
    def close(self): pass

    def state(self):
        return dict(ready=True, runtime={}, models={}, power={}, toggles={}, error=None)

    def infer(self, frame, m):
        self.calls.append(m['seq'])
        if len(self.calls) == 1:
            raise RetryableEngineError('engine reference warming up (not_ready)')
        return dict(uid='ok', stacks=[], instances=[], classes={}, t_ms={}, n_inst=0, counter=False,
                    mask_model=self.engine_model, counter_heads='none')


class WorkerRecoveryTests(unittest.TestCase):
    def test_multiworker_warmup_recovers_with_newer_frame(self):
        emitted, calls = [], []
        runtime = MultiWorkerRuntime(lambda _: FakeEngine(calls), emitted.append)
        s = engine_stream()
        s['stream_id'] = 'ptz5x'
        try:
            with patch.object(RetryableCampaignError, 'retry_after', .01):
                runtime.set_streams({'ptz5x': s})
                until(self, lambda: runtime.states()['ptz5x']['ready'])
                runtime.submit(dict(meta(1), stream_id='ptz5x'), None)
                until(self, lambda: len(calls) == 1)
                until(self, lambda: runtime.states()['ptz5x']['error'] is not None)
                self.assertTrue(runtime.states()['ptz5x']['ready'])
                self.assertIn('warming up', runtime.states()['ptz5x']['error'])
                runtime.submit(dict(meta(2), stream_id='ptz5x'), None)
                until(self, lambda: any(e['type'] == 'result' for e in emitted))
                self.assertEqual(calls, [1, 2])
                self.assertIsNone(runtime.states()['ptz5x']['error'])
                result = next(i for i, e in enumerate(emitted) if e['type'] == 'result')
                self.assertEqual(emitted[result - 1]['type'], 'state')  # state re-emitted with the result
        finally:
            runtime.close()

    def test_singleworker_warmup_recovers_without_reconfiguration(self):
        emitted, calls = [], []
        runtime = WorkerRuntime(FakeEngine(calls), emitted.append)
        try:
            with patch.object(RetryableCampaignError, 'retry_after', .01):
                runtime.set_stream(engine_stream())
                until(self, lambda: runtime.last_state is not None and runtime.last_state['ready'])
                runtime.submit(meta(1), None)
                until(self, lambda: len(calls) == 1)
                until(self, lambda: (runtime.last_state.get('error') or '').endswith('(not_ready)'))
                self.assertTrue(runtime.last_state['ready'])
                runtime.submit(meta(2), None)
                until(self, lambda: any(e['type'] == 'result' for e in emitted))
                self.assertEqual(calls, [1, 2])
                self.assertIsNone(runtime.last_state['error'])
                result = next(i for i, e in enumerate(emitted) if e['type'] == 'result')
                self.assertEqual(emitted[result - 1]['type'], 'state')
        finally:
            runtime.close()


class EndToEndTests(EngineTestCase):
    """Real reference engine + InferenceEngine + worker runtimes, no GPU."""
    def setUp(self):
        super().setUp()
        self.modelzoo = patch.dict('sys.modules', modelzoo=FAKE_MODELZOO)
        self.modelzoo.start()
        self.addCleanup(self.modelzoo.stop)

    def results(self, emitted):
        return [e['result'] for e in emitted if e['type'] == 'result']

    def test_worker_runtime_two_frames_stable_tracks(self):
        emitted = []
        runtime = WorkerRuntime(make_engine(self.engine.url), emitted.append)
        try:
            runtime.set_stream(engine_stream())
            until(self, lambda: runtime.last_state is not None and runtime.last_state['ready'])
            for seq in (1, 2):
                runtime.submit(meta(seq), self.frame)
                until(self, lambda: len(self.results(emitted)) == seq)
            results = self.results(emitted)
            for result in results:
                P.validate_result(result)
            self.assertEqual([[x['track'] for x in r['stacks']] for r in results], [[1, 2, 3], [1, 2, 3]])
            self.assertEqual([[x['shown'] for x in r['stacks']] for r in results], [[5, 8, 1], [5, 8, 1]])
            self.assertEqual([r['count']['value'] for r in results], [14, 14])
            self.assertEqual([r['seq'] for r in results], [1, 2])
            self.assertEqual(runtime.last_state['models']['mask']['active'], MID)
            P.validate_state(runtime.last_state)
        finally:
            runtime.close()

    def test_multiworker_runtime_two_frames_stable_tracks(self):
        emitted = []
        url = self.engine.url
        runtime = MultiWorkerRuntime(lambda _: make_engine(url), emitted.append)
        s = engine_stream()
        try:
            runtime.set_streams({s['stream_id']: s})
            until(self, lambda: runtime.states()[s['stream_id']]['ready'])
            for seq in (1, 2):
                runtime.submit(meta(seq), self.frame)
                until(self, lambda: len(self.results(emitted)) == seq)
            tracks = [[x['track'] for x in r['stacks']] for r in self.results(emitted)]
            self.assertEqual(tracks, [[1, 2, 3], [1, 2, 3]])
            self.assertEqual(runtime.states()[s['stream_id']]['models']['counter']['active'], 'engine_reference')
        finally:
            runtime.close()



def box_engine(url, default=MID):
    """An InferenceEngine as the box builds it (engine-only mode)."""
    patched = patch.dict(os.environ, {'HOLOMED_WORKER_MODE': 'engines', 'HOLOMED_ENGINES': f'reference={url}',
                                      'HOLOMED_ENGINE_DEFAULT_MODEL': default or ''})
    patched.start()
    try:
        return InferenceEngine()
    finally:
        patched.stop()


class EngineOnlyTests(EngineTestCase):
    def setUp(self):
        super().setUp()
        # Nothing heavy or legacy may be imported in the box.
        self.blocked = patch.dict('sys.modules', modelzoo=None, torch=None, onnxruntime=None, pipeline=None)
        self.blocked.start()
        self.addCleanup(self.blocked.stop)

    def test_menu_is_engine_rows_only_and_no_legacy_imports(self):
        engine = box_engine(self.engine.url)
        with patch.object(engine.campaign_client, 'catalog', side_effect=AssertionError('campaign catalog fetched')), \
             patch.object(engine, '_configure_production', side_effect=AssertionError('legacy path called')):
            engine.configure(engine_stream())
            state = engine.state()
        P.validate_state(dict(state, **identity(stream())))
        self.assertEqual([o['id'] for o in state['models']['mask']['options']], [MID])
        self.assertEqual(state['models']['counter']['options'], [])
        self.assertTrue(engine.ready)
        self.assertNotIn('note', state['runtime'])  # asked for the engine id itself

    def test_legacy_model_asked_serves_the_default_engine_model(self):
        engine = box_engine(self.engine.url)
        s = stream()  # the edge's default: seg7_432
        with patch.object(engine.campaign_client, 'catalog', side_effect=AssertionError('campaign catalog fetched')):
            engine.configure(s)
            self.assertTrue(engine.ready)
            self.assertIsNone(engine.error)
            record = engine.infer(self.frame, meta())
            state = engine.state()
        self.assertEqual(record['mask_model'], MID)
        self.assertEqual([x['shown'] for x in record['stacks']], [5, 8, 1])
        wire(record)
        self.assertEqual(state['models']['mask']['selected'], 'seg7_432')
        self.assertEqual(state['models']['mask']['active'], MID)
        self.assertEqual(state['runtime']['note'], 'Edge asked for seg7_432; this box serves Reference islands (fixed 5/8/1)')
        P.validate_state(dict(state, **identity(s)))

    def test_without_default_a_legacy_model_is_refused_with_engine_rows_listed(self):
        engine = box_engine(self.engine.url, default=None)
        for asked in ('seg7_432', CAMPAIGN + 'y7_tile'):
            with self.subTest(asked):
                s = stream()
                s['settings']['mask_model'] = asked
                engine.configure(s)
                self.assertFalse(engine.ready)
                self.assertIn('This worker serves engine models only', engine.error)
                state = engine.state()
                P.validate_state(dict(state, **identity(s)))
                self.assertEqual([o['id'] for o in state['models']['mask']['options']], [MID])
                self.assertIsNone(engine.infer(self.frame, meta()))

    def test_default_engine_down_at_start_is_served_once_up(self):
        url = dead_url()
        engine = box_engine(url)
        engine.configure(stream())
        self.assertTrue(engine.ready)
        self.assertIn('engine unreachable', engine.error)
        self.assertEqual(engine.engine_model, MID)
        options = engine.state()['models']['mask']['options']
        self.assertEqual([(o['id'], o['enabled']) for o in options], [('engine_reference', False)])  # offline row

    def test_bad_mode_or_default_fails_worker_start(self):
        for values in (dict(HOLOMED_WORKER_MODE='box'), dict(HOLOMED_ENGINE_DEFAULT_MODEL='seg7_432')):
            with self.subTest(**values), patch.dict(os.environ, values), self.assertRaises(ValueError):
                InferenceEngine()


class BoxSmokeTests(EngineTestCase):
    """Frames in, accepted results out: engine-only worker + reference engine + a real edge."""
    def test_edge_accepts_box_results_and_shows_island_counts(self):
        import tempfile
        from offload.edge import EdgeGateway

        class Worker:  # the edge's view of its worker link
            def __init__(self):
                self.streams, self.aus = [], []
            def set_stream(self, s): self.streams.append(s)
            def publish(self, m, au): self.aus.append((m, au))
            def status(self): return {'connected': True}
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        link = Worker()
        edge = EdgeGateway(link, None, folder.name, stale_after=10)
        self.addCleanup(edge.stop)
        edge.attach_source('cam102', SimpleNamespace(
            passthrough_codec='h264', stream={'width': 1920, 'height': 1080}, nominal_fps=10, label='test',
            status='running', error=None, close=lambda: None, ref_of=lambda n: {'index': n}))
        descriptor = link.streams[-1]
        self.assertEqual(descriptor['settings']['mask_model'], 'seg7_432')  # unmodified edge default

        emitted, url = [], self.engine.url
        with patch.dict('sys.modules', modelzoo=None, torch=None):
            runtime = MultiWorkerRuntime(lambda feed: box_engine(url), emitted.append)
            try:
                runtime.set_streams({descriptor['stream_id']: descriptor})
                until(self, lambda: runtime.states()[descriptor['stream_id']]['ready'])
                for n in (1, 2):
                    edge.fanout.au(n, b'\x00\x00\x01\x65test')
                    runtime.submit(link.aus[-1][0], self.frame)
                    until(self, lambda: sum(e['type'] == 'result' for e in emitted) == n)
                    result = [e['result'] for e in emitted if e['type'] == 'result'][-1]
                    self.assertTrue(edge.on_result(result))
                state = runtime.states()[descriptor['stream_id']]
            finally:
                runtime.close()
        shown = edge.state()['result']['stacks']
        self.assertEqual([x['shown'] for x in shown], [5, 8, 1])
        self.assertEqual([x['track'] for x in shown], [1, 2, 3])
        self.assertEqual(edge.state()['result']['mask_model'], MID)
        self.assertEqual(state['models']['mask']['active'], MID)
        P.validate_state(state)



class VoteContractTests(unittest.TestCase):
    """Task 14: vote/scene/artifacts in the catalog, optional engine echo in /infer."""
    @classmethod
    def setUpClass(cls):
        from engines.reference.server import SCENE, VOTE
        cls.engine = Engine(behaviour={})
        cls.engine.server.vote, cls.engine.server.scene = VOTE, SCENE
        cls.frame = np.zeros((1080, 1920, 3), np.uint8)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def setUp(self):
        self.engine.server.behaviour.clear()
        self.engine.server.version = 'ref_1'
        self.registry = EngineRegistry({'reference': self.engine.url})

    def test_reference_engine_advertises_vote(self):
        row = self.registry.catalog()[0]
        self.assertTrue(row['enabled'])
        self.assertEqual((row['vote']['reads'], row['vote']['match'], row['vote']['recheck']), (3, .08, dict(equal=3, cap=9)))
        self.assertEqual(len(row['scene_polygon']), 4)

    def test_engine_echo_is_checked_and_a_new_version_is_flagged(self):
        rd = self.registry.read(MID, self.frame, meta())
        self.assertFalse(rd['engine_swapped'])
        self.engine.server.version = 'ref_2'  # the engine was swapped under us
        rd = self.registry.read(MID, self.frame, meta(1))
        self.assertTrue(rd['engine_swapped'])
        self.assertNotIn('reference', self.registry.cache)  # catalog refresh forced
        self.assertEqual(self.registry.catalog()[0]['engine_version'], 'ref_2')
        self.engine.server.behaviour['mutate'] = lambda r, h: r.update(engine=dict(name='other', version='ref_2'))
        with self.assertRaisesRegex(ValueError, 'engine echo'):
            self.registry.read(MID, self.frame, meta(2))


class VoteRoutingTests(unittest.TestCase):
    """Task 18: vote model + counter on -> VoteSession; counter off or HOLOMED_ENGINE_VOTE=off -> single read."""
    @classmethod
    def setUpClass(cls):
        from engines.reference.server import SCENE, VOTE
        cls.engine = Engine()
        cls.engine.server.vote, cls.engine.server.scene = VOTE, SCENE
        cls.frame = np.random.default_rng(1).integers(0, 256, (1080, 1920, 3), dtype=np.uint8)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def setUp(self):
        self.modelzoo = patch.dict('sys.modules', modelzoo=FAKE_MODELZOO)
        self.modelzoo.start()
        self.addCleanup(self.modelzoo.stop)

    def make(self, **extra):
        patched = patch.dict(os.environ, dict(HOLOMED_ENGINES=f'reference={self.engine.url}', **extra))
        patched.start()
        try:
            return InferenceEngine()
        finally:
            patched.stop()

    @staticmethod
    def timed(k, dt=.25):
        m = meta(k)
        m['capture_monotonic_us'] = int(k * dt * 1e6)
        return m

    def test_vote_model_with_counter_runs_the_session(self):
        engine = self.make()
        engine.configure(engine_stream(counter=True))
        before = self.engine.server.frames
        records = [engine.infer(self.frame, self.timed(k)) for k in range(24)]
        self.assertIsNotNone(engine.vote_session)
        emitted = [r for r in records if r is not None]
        reads = [r for r in emitted if not r['engine']['vote']['heartbeat']]
        self.assertEqual([r['count']['kind'] for r in reads], ['provisional', 'provisional', 'vote'])
        self.assertEqual([[x['shown'] for x in r['stacks']] for r in reads], [[5, 8, 1]] * 3)
        self.assertEqual(reads[-1]['counter_heads'], 'engine_reference_vote3')
        self.assertEqual(self.engine.server.frames - before, 3)  # then HOLD: no more engine calls
        for k, r in zip(range(24), records):
            if r is not None:
                wire(r, self.timed(k))
        state = engine.state()
        self.assertEqual(state['runtime']['engine']['vote']['finals'], 1)
        self.assertEqual(state['runtime']['engine']['vote']['state'], 'HOLD')
        self.assertEqual(state['models']['counter']['active'], 'engine_reference_vote3')
        self.assertEqual(state['runtime']['counter'], 'engine per-island count (3-read vote)')
        P.validate_state(dict(state, **identity(stream())))

    def test_counter_off_or_vote_off_is_single_read(self):
        for engine, settings in ((self.make(), dict(counter=False)), (self.make(HOLOMED_ENGINE_VOTE='off'), dict(counter=True))):
            with self.subTest(**settings):
                engine.configure(engine_stream(**settings))
                record = engine.infer(self.frame, self.timed(0))
                self.assertIsNone(engine.vote_session)
                self.assertNotIn('vote', record['engine'])
                self.assertEqual(record['counter_heads'], 'engine_reference' if settings['counter'] else 'none')

    def test_bad_vote_env_fails_worker_start(self):
        for values in (dict(HOLOMED_ENGINE_VOTE='maybe'), dict(HOLOMED_VOTE_STILL_ENERGY='0'), dict(HOLOMED_VOTE_STILL_S='-1')):
            with self.subTest(**values), self.assertRaises(ValueError):
                self.make(**values)

    def test_worker_runtime_vote_end_to_end(self):
        emitted = []
        runtime = WorkerRuntime(self.make(), emitted.append)
        try:
            runtime.set_stream(engine_stream())
            until(self, lambda: runtime.last_state is not None and runtime.last_state['ready'])
            for k in range(24):
                runtime.submit(self.timed(k), self.frame)
                until(self, lambda: runtime.pending_count == 0)
                time.sleep(.03)
            until(self, lambda: any(e['type'] == 'result' and e['result'].get('count', {}).get('kind') == 'vote' for e in emitted))
        finally:
            runtime.close()
        results = [e['result'] for e in emitted if e['type'] == 'result']
        reads = [r for r in results if not r['engine']['vote']['heartbeat']]
        self.assertEqual([r['count']['kind'] for r in reads], ['provisional', 'provisional', 'vote'])
        self.assertEqual({tuple(x['track'] for x in r['stacks']) for r in reads}, {(1, 2, 3)})
        seqs = [r['seq'] for r in results]
        self.assertEqual(seqs, sorted(set(seqs)))


if __name__ == '__main__':
    unittest.main()


class OptionalFieldTests(EngineTestCase):
    def infer(self, edit):
        self.engine.server.behaviour['mutate'] = lambda response, headers: edit(response)
        return self.registry.infer(MID, self.frame, meta())
    def test_held_and_provisional_reach_the_record_as_old_clients_read_them(self):
        def edit(r): r['instances'][0]['count']['held'] = True; r['instances'][1]['count']['provisional'] = True
        stacks = self.infer(edit)['stacks']
        self.assertEqual([(s.get('held'), s['occluded'], s.get('provisional'), s.get('warmup')) for s in stacks],
                         [(True, True, None, None), (None, False, True, True), (None, False, None, None)])
        self.assertEqual([s['shown'] for s in stacks], [5, 8, 1])
    def test_alerts_reach_the_record(self):
        alerts = [dict(level='alert', text='Needle removed from cell 7'), dict(level='warn', text='x', id='flag')]
        self.assertEqual(self.infer(lambda r: r.update(alerts=alerts))['alerts'], alerts)
        self.assertNotIn('alerts', self.infer(lambda r: None))
    def test_bad_optional_fields_are_contract_violations(self):
        for edit in (lambda r: r['instances'][0]['count'].update(held='yes'),
                     lambda r: r['instances'][0]['count'].update(provisional=1),
                     lambda r: r.update(alerts={}), lambda r: r.update(alerts=[dict(level='red', text='x')]),
                     lambda r: r.update(alerts=[dict(level='warn', text='')]),
                     lambda r: r.update(alerts=[dict(level='warn', text='x' * 241)]),
                     lambda r: r.update(alerts=[dict(level='info', text='x')] * 9)):
            with self.assertRaisesRegex(ValueError, 'contract violation'): self.infer(edit)
    def test_vote_records_carry_the_alerts_of_the_last_read(self):
        read = self.registry.read(MID, self.frame, meta()); read['raw']['alerts'] = [dict(level='warn', text='x')]
        record = self.registry.to_record(read, meta(), items=read['instances'], vote={},
                                         count=dict(value=14, kind='vote', source='harness_vote'))
        self.assertEqual(record['alerts'], [dict(level='warn', text='x')])
