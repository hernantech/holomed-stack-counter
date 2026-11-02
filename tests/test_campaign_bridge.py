"""Quick native-byte, catalog, identity, taxonomy and retry boundary tests."""
import copy
import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from offload import protocol as P
from offload.campaign import COUNTERS, CampaignClient, FAMILIES, MODEL_IDS, PREFIX, RetryableCampaignError, TAXONOMY
from offload.inference import InferenceEngine
from offload.worker import MultiWorkerRuntime, WorkerRuntime, inference_period
from test_offload_protocol import stream, meta


def raw_result(model='k1_native_pca', identity='frame'):
    rows = [dict(class_id=i, class_name=name, query_id=10+i, score=.876543219,
                 xyxy=[1, 2, 3, 4], polys=[[[1, 2], [3, 2], [3, 4]]], mask={'unused': True})
            for i, name in enumerate(FAMILIES)]
    rows += [dict(rows[0], class_id=None, class_name='instrument'),
             dict(rows[0], class_id=None, class_name='unknown_family')]
    return dict(model_id=model, frame_identity=identity, instances=rows,
                all_instances=['must not cross worker protocol'], branches={'also': 'excluded'},
                metadata=dict(coordinate_space='eval_pixels_1920x1080', output_mask_hw=[1080, 1920], input_native_wh=[3840, 2160],
                              fold='L2', parent_seed=42, head_seed=42),
                timings_ms={'total': 3.125}, service={'variant_qualified': False, 'experimental_mode': True})


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = np.zeros((2160, 3840, 3), np.uint8)
        cls.frame[0, 0] = [1, 2, 253]

    def test_fallback_keeps_all_campaign_recipes_visible_but_disabled(self):
        rows = CampaignClient('').catalog()
        self.assertEqual(len(rows), 12)
        self.assertFalse(any(r['enabled'] for r in rows))
        self.assertTrue(all(r['input'] == {'width': 3840, 'height': 2160} for r in rows))

    def test_live_catalog_separates_experimental_execution_from_parity(self):
        response = {'schema_version': 1, 'models': [dict(id=m, enabled=True, reason='experimental_enabled_unqualified',
                    qualification={'h100_cuda_parity': 'failed_dense3_source_replay'},
                    execution={'default_variant_qualified': False}) for m in MODEL_IDS]}
        client = CampaignClient('http://127.0.0.1:8091')
        with patch.object(client, '_request', return_value=response): rows=client.catalog()
        self.assertTrue(all(r['enabled'] and not r['deployable'] and 'failed' in r['qualification'] for r in rows))
        self.assertTrue(all(r['counter_supported'] is (r['recipe_id'] in COUNTERS) for r in rows))

    def test_endpoint_cannot_forward_camera_pixels_off_host(self):
        for url in ('https://127.0.0.1:8091', 'http://example.com', 'http://user@localhost', 'http://localhost/path'):
            with self.assertRaises(ValueError): CampaignClient(url)

    def test_native_bytes_frame_identity_and_lossless_result_fields(self):
        captured=[]
        def request(path, body, headers, timeout):
            captured.append((path, body, headers, timeout))
            return raw_result(headers['X-Model-ID'], headers['X-Frame-Identity'])
        client=CampaignClient('http://127.0.0.1:8091')
        with patch.object(client, '_request', side_effect=request): record=client.infer(PREFIX+'k1_native_pca', self.frame, meta())
        self.assertEqual(captured[0][1], self.frame.tobytes())
        self.assertEqual(captured[0][2]['Content-Type'], 'application/octet-stream')
        self.assertEqual(captured[0][3], 180)
        self.assertFalse(record['counter']);self.assertEqual(record['stacks'], [])
        self.assertEqual(record['taxonomy'], TAXONOMY)
        self.assertEqual([i['class_id'] for i in record['instances']], list(range(9)))
        self.assertEqual([i['source_class_id'] for i in record['instances']], list(range(7))+[None, None])
        self.assertEqual(record['instances'][0]['score'], .876543219)
        self.assertEqual(record['instances'][0]['source_query_id'], 10)
        self.assertNotIn('mask', record['instances'][0]);self.assertNotIn('all_instances', record)
        wire=dict(record, v=1, frame={'width':1920,'height':1080}, **{k:meta()[k] for k in ('stream_id','session_id','config_epoch','capture_monotonic_us')})
        P.validate_result(wire)

    def test_lower_resolution_and_wrong_dtype_never_call_service(self):
        client=CampaignClient('http://127.0.0.1:8091')
        with patch.object(client, '_request') as request:
            for frame in (self.frame[::2, ::2], self.frame.astype(np.float32)):
                with self.assertRaisesRegex(ValueError, 'native 3840'): client.infer(PREFIX+'k1_native_pca', frame, meta())
            request.assert_not_called()

    def test_wrong_model_frame_coordinate_and_family_are_rejected(self):
        client=CampaignClient('http://127.0.0.1:8091')
        for mutation in ('model', 'frame', 'coords', 'class', 'variant', 'null_class'):
            def response(path, body, headers, timeout):
                r=raw_result(headers['X-Model-ID'],headers['X-Frame-Identity'])
                if mutation=='model':r['model_id']='y7_tile'
                if mutation=='frame':r['frame_identity']='old'
                if mutation=='coords':r['metadata']['output_mask_hw']=[2160,3840]
                if mutation=='class':r['instances'][0]['class_name']='forcep_stack'
                if mutation=='variant':r['metadata']['parent_seed']=43
                if mutation=='null_class':r['instances'][7]['class_name']='forceps_scissors'
                return r
            with patch.object(client, '_request', side_effect=response), self.assertRaises(ValueError):
                client.infer(PREFIX+'k1_native_pca', self.frame, meta())

    def test_engine_bypasses_legacy_and_never_counts(self):
        engine=InferenceEngine(); s=stream();s['settings'].update(mask_model=PREFIX+'k1_native_pca',counter=True)
        rows=CampaignClient('').catalog();rows[5]['enabled']=True
        fake=SimpleNamespace(load_registry=lambda **kw:([],None), macshim=SimpleNamespace(COUNTERS=[]))
        with patch.object(engine.campaign_client,'catalog',return_value=rows), \
             patch.object(engine,'_configure_production',side_effect=AssertionError('legacy path called')), \
             patch.dict('sys.modules',modelzoo=fake):
            engine.configure(s)
            self.assertTrue(engine.ready)
            state=engine.state()
            self.assertFalse(state['toggles']['counter']);self.assertFalse(state['models']['counter']['supported'])
            with patch.object(engine.campaign_client,'infer',return_value={'counter':False}) as run:
                self.assertFalse(engine.infer(self.frame,meta())['counter'])
                self.assertIs(run.call_args.args[1],self.frame)
            self.assertEqual(engine.campaign_active,PREFIX+'k1_native_pca')
        self.assertIsNone(engine.pipeline)
        self.assertEqual(inference_period(s['settings']),s['settings']['mask_period'])

    def test_real_http_busy_is_retryable(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_GET(self):
                data=b'{"error":"inference_busy"}'
                self.send_response(503);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
        server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            with self.assertRaises(RetryableCampaignError):CampaignClient(f'http://127.0.0.1:{server.server_port}')._request('/models')
        finally:server.shutdown();server.server_close();thread.join()

    def test_multiworker_busy_recovers_with_newer_frame(self):
        emitted=[];calls=[]
        class Engine:
            campaign_model=PREFIX+'k1_native_pca'
            def configure(self,s):pass
            def close(self):pass
            def state(self):return dict(ready=True,runtime={},models={},power={},toggles={},error=None)
            def infer(self,frame,m):
                calls.append(m['seq'])
                if len(calls)==1:raise RetryableCampaignError('busy')
                return dict(uid='ok',stacks=[],instances=[],classes={},t_ms={},n_inst=0,counter=False,mask_model=self.campaign_model,counter_heads='none')
        runtime=MultiWorkerRuntime(lambda _:Engine(),emitted.append)
        s=stream();s['stream_id']='ptz5x';s['settings']['mask_model']=Engine.campaign_model
        def until(predicate):
            end=time.monotonic()+2
            while not predicate() and time.monotonic()<end:time.sleep(.005)
            self.assertTrue(predicate())
        try:
            with patch.object(RetryableCampaignError,'retry_after',.01):
                runtime.set_streams({'ptz5x':s});until(lambda:runtime.states()['ptz5x']['ready'])
                runtime.submit(dict(meta(1),stream_id='ptz5x'),None);until(lambda:len(calls)==1)
                self.assertTrue(runtime.states()['ptz5x']['ready'])
                runtime.submit(dict(meta(2),stream_id='ptz5x'),None)
                until(lambda:any(e['type']=='result' for e in emitted))
                self.assertEqual(calls,[1,2]);self.assertIsNone(runtime.states()['ptz5x']['error'])
        finally:runtime.close()

    def test_singleworker_busy_recovers_without_reconfiguration(self):
        emitted=[];calls=[]
        class Engine:
            campaign_model=PREFIX+'y7_tile'
            def configure(self,s):pass
            def close(self):pass
            def state(self):return dict(ready=True,runtime={},models={},power={},toggles={},error=None)
            def infer(self,frame,m):
                calls.append(m['seq'])
                if len(calls)==1:raise RetryableCampaignError('busy')
                return dict(uid='ok',stacks=[],instances=[],classes={},t_ms={},n_inst=0,counter=False,mask_model=self.campaign_model,counter_heads='none')
        runtime=WorkerRuntime(Engine(),emitted.append)
        s=stream();s['settings']['mask_model']=Engine.campaign_model
        def until(predicate):
            end=time.monotonic()+2
            while not predicate() and time.monotonic()<end:time.sleep(.005)
            self.assertTrue(predicate())
        try:
            with patch.object(RetryableCampaignError,'retry_after',.01):
                runtime.set_stream(s);until(lambda:runtime.last_state is not None and runtime.last_state['ready'])
                runtime.submit(meta(1),None);until(lambda:len(calls)==1)
                until(lambda:runtime.last_state.get('error')=='busy')
                self.assertTrue(runtime.last_state['ready'])
                runtime.submit(meta(2),None);until(lambda:any(e['type']=='result' for e in emitted))
                self.assertEqual(calls,[1,2]);self.assertIsNone(runtime.last_state['error'])
        finally:runtime.close()


if __name__=='__main__':unittest.main()
