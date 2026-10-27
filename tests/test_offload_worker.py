import hashlib
import threading
import time
import unittest
from unittest.mock import patch

from test_offload_protocol import stream, meta
from offload.media import AccessUnitDecoder
from offload.worker import WorkerRuntime, pinned_connect, normalize_fingerprint
from offload.inference import InferenceEngine


def until(predicate):
    end=time.monotonic()+2
    while not predicate() and time.monotonic()<end: time.sleep(.005)
    assert predicate(), 'timed out'


class WorkerTests(unittest.TestCase):
    def test_pin_mismatch_precedes_any_credential(self):
        class Sock:
            sent=[]
            def settimeout(self, t): pass
            def getpeercert(self, binary_form=False): return b'certificate'
            def close(self): pass
            def sendall(self, x): self.sent.append(x)
        class Context:
            check_hostname=False
            verify_mode=0
            def wrap_socket(self, s, **kw): return s
        sock=Sock()
        with patch('offload.worker.socket.create_connection', return_value=sock), patch('offload.worker.ssl.SSLContext', return_value=Context()):
            with self.assertRaises(ValueError): pinned_connect('host', 1, '0'*64)
            self.assertEqual(sock.sent, [])
            good=hashlib.sha256(b'certificate').hexdigest()
            self.assertIs(pinned_connect('host', 1, good), sock)
        self.assertEqual(normalize_fingerprint(':'.join(['AB']*32)), 'ab'*32)
        with self.assertRaises(ValueError): normalize_fingerprint('bad')

    def test_decoder_gap_keyframe_and_pts_identity(self):
        class Frame:
            pts=0
            def to_ndarray(self, format): return 'bgr'
        class Codec:
            def decode(self, packet):
                f=Frame(); f.pts=packet.pts; return [f]
        d=AccessUnitDecoder('h264', codec_factory=lambda _: Codec())
        self.assertEqual(d.decode(dict(meta(1), keyframe=False), b'x'), [])
        self.assertEqual(d.decode(meta(0), b'x'), [(meta(0), 'bgr')])
        self.assertEqual(d.decode(meta(1), b'x'), [(meta(1), 'bgr')])
        self.assertEqual(d.decode(meta(3), b'x'), [])
        self.assertEqual(d.decode(dict(meta(4), keyframe=True), b'x')[0][0]['seq'], 4)

    def test_latest_only_and_obsolete_inflight_discard(self):
        entered=threading.Event(); release=threading.Event(); out=[]
        class Engine:
            def configure(self, s): self.s=s
            def state(self): return dict(ready=True, runtime={}, models={}, power={}, toggles={}, error=None)
            def infer(self, frame, m):
                entered.set(); release.wait(2); return dict(stacks=[], instances=[],classes={},t_ms={},n_inst=0,counter=False,mask_model='synthetic',counter_heads='synthetic',uid=1)
            def close(self): pass
        r=WorkerRuntime(Engine(), out.append)
        try:
            r.set_stream(stream()); r.submit(meta(), 'frame')
            self.assertTrue(entered.wait(2))
            r.submit(meta(1), 'frame'); r.submit(meta(2), 'frame')
            self.assertEqual(r.pending_count, 1)
            r.set_stream(stream(1)); release.set()
            time.sleep(.05)
            self.assertFalse(any(x['type']=='result' for x in out))
            r.submit(dict(meta(3),config_epoch=1), 'new')
            until(lambda: any(x['type']=='result' for x in out))
            result=next(x['result'] for x in out if x['type']=='result')
            self.assertEqual((result['seq'],result['config_epoch']), (3,1))
        finally: release.set(); r.close()

    def test_synthetic_engine_is_explicit_and_empty(self):
        engine=InferenceEngine(synthetic=True)
        engine.configure(stream())
        self.assertTrue(engine.state()['ready'])
        self.assertTrue(engine.infer(None, meta())['synthetic'])
        self.assertEqual(engine.infer(None, meta())['stacks'], [])
        engine.close()

class AdapterTests(unittest.TestCase):
    def test_status_file_atomic_private_and_link_readiness(self):
        import json
        import os
        import tempfile
        from offload.worker import write_status
        with tempfile.TemporaryDirectory() as folder:
            path=folder+'/status.json'
            with patch.dict(os.environ, HOLOMED_STATUS_FILE=path):
                write_status(True, dict(ready=True, power=dict(state='running')))
                with open(path) as f: state=json.load(f)
                self.assertTrue(state['connected'] and state['ready'])
                self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
                write_status(False, dict(ready=True))
                with open(path) as f: self.assertFalse(json.load(f)['ready'])

    def test_disconnect_discards_inflight_and_resets_adapter(self):
        entered=threading.Event(); release=threading.Event(); out=[]; configured=[]
        class Engine:
            def configure(self,s): configured.append(s['config_epoch'])
            def state(self): return dict(ready=True,runtime={},models={},power={},toggles={},error=None)
            def infer(self,frame,m): entered.set(); release.wait(2); return dict(stacks=[],instances=[],classes={},t_ms={},n_inst=0,counter=False,mask_model='synthetic',counter_heads='synthetic',uid=1)
            def close(self): pass
        r=WorkerRuntime(Engine(),out.append)
        try:
            r.set_stream(stream()); r.submit(meta(),None); self.assertTrue(entered.wait(2))
            r.set_stream(None); r.set_stream(stream()); release.set()
            until(lambda: len(configured)==2)
            self.assertFalse(any(x['type']=='result' for x in out))
        finally: release.set(); r.close()

    def test_production_cuda_failure_is_visible(self):
        import torch
        engine=InferenceEngine()
        with patch.object(torch.cuda, 'is_available', return_value=False): engine.configure(stream())
        self.assertFalse(engine.state()['ready'])
        self.assertIn('CUDA unavailable', engine.state()['error'])
        engine.close()

    def test_adapter_reuses_update_and_normalizes_input(self):
        import sys
        from types import SimpleNamespace
        import numpy as np
        calls=[]
        fake=SimpleNamespace(gen=8, compute=threading.Lock(), result='result')
        def update(source,gen,bgr,seq):
            calls.append((gen,bgr.shape,seq)); fake.result='result'
        fake._update=update
        engine=InferenceEngine(); engine.pipeline=fake; engine.stream=stream(); engine.ready=True
        recorder=SimpleNamespace(label_record=lambda r: dict(type='update',stacks=[],instances=[]))
        pipeline=SimpleNamespace(clean=lambda r:r)
        with patch.dict(sys.modules, recorder=recorder,pipeline=pipeline):
            record=engine.infer(np.zeros((48,64,3),np.uint8),meta(7))
        self.assertEqual(calls,[(8,(1080,1920,3),7)])
        self.assertEqual(record['stacks'],[])

class PowerTests(unittest.TestCase):
    def test_off_unloaded_worker_is_not_ready(self):
        s=stream(); s['settings']['power']='off'
        engine=InferenceEngine(synthetic=True); engine.configure(s)
        self.assertFalse(engine.state()['ready'])
        self.assertEqual(engine.state()['power']['state'],'off')
        engine.close()

class LocalTransportTests(unittest.TestCase):
    def test_real_pinned_tls_and_tiny_h264_synthetic_results(self):
        import argparse
        import io
        import os
        import shutil
        import socket
        import ssl
        import subprocess
        import tempfile
        import av
        from offload.transport import WorkerServer
        from offload.worker import run
        if not shutil.which('ffmpeg') or not shutil.which('openssl'): self.skipTest('requires local ffmpeg and openssl')
        video=subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-f','lavfi','-i',
            'color=c=blue:s=64x48:r=5','-frames:v','6','-c:v','libx264','-threads','1','-tune','zerolatency',
            '-g','2','-f','h264','pipe:1'],capture_output=True,check=True,timeout=5).stdout
        results=[]; states=[]
        with tempfile.TemporaryDirectory() as folder:
            cert,key=folder+'/cert.pem',folder+'/key.pem'
            subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-keyout',key,'-out',cert,
                '-days','1','-subj','/CN=localhost'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
            context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER); context.load_cert_chain(cert,key)
            with open(cert) as f: pin=hashlib.sha256(ssl.PEM_cert_to_DER_cert(f.read())).hexdigest()
            token=folder+'/token'
            with open(token,'w') as f: f.write('a'*64)
            os.chmod(token,0o600)
            server=WorkerServer('127.0.0.1',0,context,'a'*64,results.append,states.append).start()
            server.set_stream(stream())
            args=argparse.Namespace(edge=f'127.0.0.1:{server.port}',fingerprint=pin,token_file=token,
                worker_id='local-test',synthetic=True,threads=1,duration=2.)
            stop=threading.Event()
            worker=threading.Thread(target=run,args=(args,),kwargs=dict(stop=stop)); worker.start()
            try:
                until(lambda: server.status()['connected'])
                container=av.open(io.BytesIO(video),format='h264')
                seq=0
                for packet in container.demux(video=0):
                    if not packet.size: continue
                    server.publish(dict(meta(seq),keyframe=packet.is_keyframe),bytes(packet)); seq+=1
                    time.sleep(.03)
                until(lambda: bool(results))
                self.assertTrue(results[0]['synthetic'])
                self.assertEqual(results[0]['capture_monotonic_us'],1000+results[0]['seq'])
                self.assertEqual(results[0]['session_id'],stream()['session_id'])
                self.assertTrue(any(s.get('ready') for s in states))
            finally:
                stop.set(); worker.join(3); server.stop()
                self.assertFalse(worker.is_alive())

class ProductionAdapterStructureTests(unittest.TestCase):
    def test_manual_pipeline_shared_update_activation_and_unload(self):
        import os
        import sys
        from types import SimpleNamespace
        import numpy as np
        import torch
        root=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for folder in ('mac','mac/gui'):
            path=os.path.join(root,folder)
            if path not in sys.path: sys.path.insert(0,path)
        import pipeline
        entry=dict(id='seg7_432',label='fixture',res=432,classes=['forcep'],tau=.385,group=['forcep'])
        class Masker:
            providers=['CUDAExecutionProvider']
            def __call__(self,bgr): return [],{}
        class Manager:
            def __init__(self,entries,on_activate=None,**kw):
                self.entries={entry['id']:entry}; self.info={entry['id']:dict(load_s=0,warm_s=0)}
                self.active=self.masker=None; self.gate=threading.Event(); self.callback=on_activate
            def select(self,mid):
                self.active=mid; self.masker=Masker(); self.callback(mid)
            def unload(self): self.active=self.masker=None
            def snapshot(self): return dict(selected=self.active,active=self.active,options=[],loading=None,error=None)
        class Track: nid=0
        def load_models(p):
            p.LF=SimpleNamespace(Track=Track); p.LM=SimpleNamespace(stack_components=lambda *a:[])
            p.mm.gate.set(); p.rt['device']='cuda'
        def load_counter(p):
            p.lc=SimpleNamespace(load_report=dict(device='cuda')); p.rt['counter']='ready'
        engine=InferenceEngine(threads=1)
        with patch.object(torch.cuda,'is_available',return_value=True), patch.object(torch.cuda,'empty_cache'), \
             patch.object(pipeline.modelzoo,'load_registry',return_value=([entry],None)), \
             patch.object(pipeline.modelzoo,'MaskerManager',Manager), \
             patch.object(pipeline.Pipeline,'_load_models',load_models), \
             patch.object(pipeline.Pipeline,'_load_counter',load_counter):
            engine.configure(stream())
            self.assertTrue(engine.state()['ready'],engine.state()['error'])
            self.assertEqual(engine.pipeline.a.min_rings,4)
            result=engine.infer(np.zeros((48,64,3),np.uint8),meta(4))
            self.assertEqual(result['seq'],4)
            self.assertEqual(result['mask_model'],'seg7_432')
            self.assertEqual(result['stacks'],[])
            s=stream(1); s['settings']['power']='off'; engine.configure(s)
            self.assertFalse(engine.state()['ready'])
            self.assertIsNone(engine.pipeline.lc)
            self.assertIsNone(engine.pipeline.mm.masker)
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
            self.assertFalse(torch.backends.cudnn.allow_tf32)
            engine.close()
            attempts=[]
            def flaky_load(p):
                attempts.append(True)
                if len(attempts)==1: raise RuntimeError('fixture import failure')
                load_models(p)
            retry=InferenceEngine(threads=1)
            with patch.object(pipeline.Pipeline,'_load_models',flaky_load):
                retry.configure(stream())
                self.assertFalse(retry.state()['ready'])
                retry.configure(stream(1))
                self.assertTrue(retry.state()['ready'],retry.state()['error'])
                self.assertEqual(len(attempts),2)
                retry.close()

class LoadingStateTests(unittest.TestCase):
    def test_slow_configuration_reports_loading_before_ready(self):
        started=threading.Event(); release=threading.Event(); out=[]
        class Engine:
            def configure(self,s): started.set(); release.wait(2)
            def state(self): return dict(ready=True,runtime={},models={},power={},toggles={},error=None)
            def close(self): pass
        runtime=WorkerRuntime(Engine(),out.append)
        try:
            runtime.set_stream(stream()); self.assertTrue(started.wait(2))
            self.assertTrue(out)
            self.assertFalse(out[0]['state']['ready'])
            release.set(); until(lambda: any(x['state']['ready'] for x in out))
        finally: release.set(); runtime.close()
