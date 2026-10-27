"""Quick multiplex transport/scheduler tests; no model files or GPU required."""
import copy
import socket
import threading
import time
import unittest
from unittest.mock import patch

from test_offload_protocol import stream, meta
from offload import protocol as P
from offload.transport import WorkerServer, _Connection
from offload.media import AccessUnitDecoder

FEEDS=('realsense','ptz5x','ptz20x')


def descriptors(infer=('ptz5x',)):
    return {feed:dict(stream(),stream_id=feed,inference_enabled=feed in infer) for feed in FEEDS}


def au_meta(feed,seq=0,decode_seq=None):
    m=dict(meta(seq),stream_id=feed,keyframe=seq==0)
    if decode_seq is not None:m['decode_seq']=decode_seq
    return m


def labels():
    return dict(uid=1,stacks=[],instances=[],classes={},t_ms={},n_inst=0,counter=False,
                mask_model='fixture',counter_heads='fixture')


def confirmed_result(portal,message):
    if not portal.on_message(message):return False
    record=message['result']
    ack={k:record[k] for k in ('stream_id','session_id','config_epoch','seq','capture_monotonic_us','uid')}
    return portal.on_result_ack(dict(ack,accepted=True,remaining_seconds=10.))


def until(predicate):
    end=time.monotonic()+3
    while not predicate() and time.monotonic()<end:time.sleep(.005)
    assert predicate(),'timed out'


class MultiplexTransportTests(unittest.TestCase):
    def test_stream_validation_and_decode_sampling(self):
        streams=P.validate_streams(descriptors())
        self.assertEqual(len(streams),3)
        with self.assertRaises(ValueError):P.validate_streams(dict(streams,extra=dict(stream(),stream_id='extra')))
        with self.assertRaises(ValueError):P.validate_stream(dict(stream(),inference_enabled='true'))
        with self.assertRaises(ValueError):P.validate_meta(dict(meta(),decode_seq=True))
        class Codec:
            def decode(self,p):
                return [type('Frame',(),dict(pts=p.pts,to_ndarray=lambda self,format:'bgr'))()]
        decoder=AccessUnitDecoder('h264',codec_factory=lambda _:Codec())
        first=au_meta('ptz5x',0,0); second=au_meta('ptz5x',3,1)
        self.assertEqual(decoder.decode(first,b'x')[0][0]['seq'],0)
        resets=decoder.reset_count
        self.assertEqual(decoder.decode(second,b'x')[0][0]['seq'],3)
        self.assertEqual(decoder.reset_count,resets)
        self.assertEqual(decoder.decode(au_meta('ptz5x',8,3),b'x'),[])
        self.assertGreater(decoder.reset_count,resets)

    def test_atomic_set_preserves_unchanged_feed_backlog_and_gop(self):
        class Context:
            def wrap_socket(self,sock,**kw):return sock
        server=WorkerServer('127.0.0.1',0,Context(),'a'*64,lambda _:None)
        streams=descriptors(); server.set_streams(streams,{'revision':1})
        a,b=socket.socketpair(); conn=_Connection(a,'fixture');server.conn=conn
        try:
            for f in FEEDS:server.publish(au_meta(f),b'x')
            changed=copy.deepcopy(streams);changed['ptz5x']['config_epoch']=1
            server.set_streams(changed,{'revision':2})
            self.assertEqual({m['stream_id'] for m,_ in conn.video},{'realsense','ptz20x'})
            self.assertEqual(set(server.gops),set(FEEDS))
            self.assertFalse(server.gops['ptz5x'])
            self.assertTrue(server.gops['realsense'])
            server.set_portal_state({'pending':True,'feeds':[]})
            server.set_portal_state({'pending':False,'feeds':[]})
            self.assertEqual(sum(x['type']=='portal' for x in conn.control),1)
            self.assertEqual(len(conn.video),2)
        finally:a.close();b.close()

    def test_authenticated_command_proxy_and_portal_replay(self):
        class Context:
            def wrap_socket(self,sock,**kw):return sock
        calls=[]
        def command(feed,op,args):calls.append((feed,op,args));return {'pending':True}
        server=WorkerServer('127.0.0.1',0,Context(),'a'*64,lambda _:None,on_command=command).start()
        server.set_streams(descriptors(),{'revision':1});server.set_portal_state({'pending':False,'feeds':[]})
        sock=socket.create_connection(('127.0.0.1',server.port));sock.settimeout(2)
        try:
            P.send_message(sock,dict(type='hello',v=1,worker_id='fixture',token='a'*64))
            self.assertEqual([P.recv_message(sock)[1]['type'] for _ in range(3)],['welcome','streams','portal'])
            P.send_message(sock,dict(type='command',id='one',feed_id='ptz5x',op='portal',args={'mode':'all'}))
            reply=P.recv_message(sock)[1]
            self.assertEqual(reply,dict(type='reply',id='one',ok=True,result={'pending':True}))
            self.assertEqual(calls,[('ptz5x','portal',{'mode':'all'})])
        finally:sock.close();server.stop()

class MultiplexRuntimeTests(unittest.TestCase):
    def test_fair_serialized_latest_only_contexts_and_preview_skip(self):
        from offload.worker import MultiWorkerRuntime
        calls=[];configured=[];out=[];active=[0];overlap=[]
        gate=threading.Event();entered=threading.Event()
        class Engine:
            def __init__(self,feed):self.feed=feed;self.count=0
            def configure(self,s):configured.append(self.feed)
            def state(self):return dict(ready=True,runtime={},models={},power={},toggles={},error=None)
            def infer(self,frame,m):
                active[0]+=1;overlap.append(active[0]);self.count+=1
                calls.append((self.feed,m['seq'],self.count));entered.set();gate.wait(2)
                active[0]-=1;return labels()
            def close(self):pass
        runtime=MultiWorkerRuntime(Engine,out.append)
        try:
            runtime.set_streams(descriptors(infer=FEEDS))
            until(lambda: len(configured)==3)
            runtime.submit(au_meta('realsense'),None);self.assertTrue(entered.wait(2))
            for f in FEEDS:
                runtime.submit(au_meta(f,1),None);runtime.submit(au_meta(f,2),None)
            self.assertEqual(runtime.pending_count,3)
            gate.set();until(lambda: len(calls)>=4)
            self.assertEqual(max(overlap),1)
            self.assertEqual([c[0] for c in calls[:4]],['realsense','ptz5x','ptz20x','realsense'])
            runtime.set_streams(descriptors(infer=('ptz5x',)))
            until(lambda: all(not s.get('inference_enabled') or s.get('ready') for s in runtime.states().values()))
            before=len(calls);runtime.submit(au_meta('realsense',3),None);time.sleep(.03)
            self.assertEqual(len(calls),before)
        finally:gate.set();runtime.close()

    def test_changed_feed_invalidates_late_result_without_resetting_other_history(self):
        from offload.worker import MultiWorkerRuntime
        gate=threading.Event();entered=threading.Event();out=[];configured=[]
        class Engine:
            def __init__(self,feed):self.feed=feed
            def configure(self,s):configured.append((self.feed,s['config_epoch']))
            def state(self):return dict(ready=True,runtime={},models={},power={},toggles={},error=None)
            def infer(self,frame,m):entered.set();gate.wait(2);return labels()
            def close(self):pass
        runtime=MultiWorkerRuntime(Engine,out.append)
        try:
            streams=descriptors(infer=FEEDS);runtime.set_streams(streams);until(lambda:len(configured)==3)
            runtime.submit(au_meta('ptz5x'),None);self.assertTrue(entered.wait(2))
            changed=copy.deepcopy(streams);changed['ptz5x']['config_epoch']=1
            runtime.set_streams(changed);gate.set();until(lambda:len(configured)==4)
            self.assertEqual(configured.count(('realsense',0)),1)
            self.assertFalse(any(x['type']=='result' for x in out))
            self.assertTrue(runtime.health(True)['ready'])
            with runtime.cv:runtime.contexts['ptz20x']['state']['error']='fixture failure'
            self.assertFalse(runtime.health(True)['ready'])
        finally:gate.set();runtime.close()

class CloudRelayTests(unittest.TestCase):
    def test_preview_bytes_full_portal_state_and_disconnect_overlay_clear(self):
        from offload.cloud_portal import CloudPortal
        portal=CloudPortal(lambda feed,op,args:dict(pending=True));portal.set_connected(True)
        streams=descriptors(infer=());portal.set_streams(streams,dict(inference_feeds=[]))
        portal.set_portal_state(dict(policy=dict(mode='priority'),requested=dict(mode='all'),pending=True,error=None,
                                    feeds=[dict(id='realsense',source=dict(width=1280,height=720),status='live')]))
        portal.publish_video(au_meta('realsense'),b'encoded-preview')
        view=portal.feeds['realsense']
        self.assertEqual(view.since_key(),[(0,1000,True,b'encoded-preview')])
        self.assertEqual(view.video_info()['w'],64)
        self.assertEqual(view.state()['source']['width'],1280)
        self.assertTrue(portal.portal_state()['pending'])
        full=portal.portal_state();full['feeds'][0].update(toggles=dict(overlay=False,points=False),
            recording=dict(on=True),last_snapshot='edge-snapshot')
        portal.set_portal_state(full)
        self.assertFalse(view.state()['toggles']['overlay'])
        self.assertTrue(view.state()['recording']['on'])
        self.assertEqual(view.state()['last_snapshot'],'edge-snapshot')
        self.assertEqual(portal.command('realsense','portal',{}),dict(pending=True))
        record=dict(labels(),**au_meta('realsense'),v=1,frame=dict(width=1920,height=1080))
        confirmed_result(portal,dict(type='result',result=record));self.assertIsNotNone(view.latest_labels())
        portal.set_connected(False);self.assertIsNone(view.latest_labels());self.assertEqual(view.since_key(),[])
        self.assertFalse(view.state()['runtime']['connected'])
        portal.set_connected(True);portal.set_streams(streams,dict(inference_feeds=[]))
        self.assertTrue(view.forwarded)

    def test_outbox_coalesces_each_feed_and_proxies_without_reader_blocking(self):
        from offload.worker import _Outbox
        outbox=_Outbox();outbox.connected=True;outbox.set_streams(descriptors())
        for fid in FEEDS:
            for seq in range(4):
                state=dict(stream_id=fid,session_id=stream()['session_id'],config_epoch=0,ready=True)
                outbox.emit(dict(type='state',state=state))
        self.assertEqual(len(outbox.items),3)
        result=[]
        caller=threading.Thread(target=lambda:result.append(outbox.request('ptz5x','portal',{'mode':'all'})))
        caller.start();until(lambda:len(outbox.pending)==1)
        command_id=next(iter(outbox.pending))
        outbox.reply(dict(type='reply',id=command_id,ok=True,result=dict(pending=True)))
        caller.join(1);self.assertEqual(result,[dict(pending=True)])
        with self.assertRaises(ValueError):outbox.request('ptz5x','portal',{},timeout=.001)
        self.assertFalse(outbox.pending)

    def test_health_preserves_failure_in_any_feed_and_missing_requested_stream(self):
        from offload.worker import MultiWorkerRuntime
        from offload.cloud_portal import CloudPortal
        runtime=MultiWorkerRuntime(lambda _:None,lambda _:None)
        portal=CloudPortal(lambda *a:{})
        try:
            streams=descriptors(infer=());runtime.set_streams(streams)
            portal.set_streams(streams,dict(inference_feeds=[]))
            self.assertTrue(portal.health(runtime.health(True))['ready'])
            portal.set_portal_state(dict(feeds=[dict(id='realsense',error='USB unavailable')]))
            self.assertFalse(portal.health(runtime.health(True))['ready'])
            portal.set_portal_state(dict(feeds=[]))
            portal.set_streams({},dict(inference_feeds=['ptz5x']))
            self.assertFalse(portal.health(runtime.health(True))['ready'])
        finally:runtime.close()

class GlobalHookTests(unittest.TestCase):
    def test_track_allocator_is_restored_and_isolated_per_engine(self):
        import sys
        from types import SimpleNamespace
        import numpy as np
        from offload.inference import InferenceEngine
        class Track:nid=900
        engines=[]
        for _ in range(2):
            engine=InferenceEngine();engine.ready=True;engine.stream=stream()
            p=SimpleNamespace(gen=1,LF=SimpleNamespace(Track=Track),compute=threading.Lock(),result=None)
            def update(source,gen,bgr,seq,p=p):Track.nid+=1;p.result=Track.nid
            p._update=update;engine.pipeline=p;engines.append(engine)
        rec=SimpleNamespace(label_record=lambda r:dict(labels(),uid=r))
        module=SimpleNamespace(clean=lambda r:r)
        with patch.dict(sys.modules,recorder=rec,pipeline=module):
            ids=[engines[i].infer(np.zeros((4,4,3),np.uint8),meta())['uid'] for i in (0,1,0)]
        self.assertEqual(ids,[1,1,2]);self.assertEqual(Track.nid,900)

class DecodeHealthTests(unittest.TestCase):
    def test_decoder_failure_survives_model_configuration_until_recovery(self):
        from offload.worker import MultiWorkerRuntime
        gate=threading.Event();entered=threading.Event()
        class Engine:
            def configure(self,s):entered.set();gate.wait(2)
            def state(self):return dict(ready=True,runtime={},models={},power={},toggles={},error=None)
            def close(self):pass
        runtime=MultiWorkerRuntime(lambda _:Engine(),lambda _:None)
        try:
            runtime.set_streams({'ptz5x':descriptors()['ptz5x']});self.assertTrue(entered.wait(2))
            runtime.set_error('ptz5x','decode failed: fixture');gate.set();time.sleep(.03)
            self.assertFalse(runtime.health(True)['ready'])
            self.assertIn('decode failed',runtime.states()['ptz5x']['error'])
            runtime.reset_feed('ptz5x');until(lambda:runtime.health(True)['ready'])
        finally:gate.set();runtime.close()

class RealMultiplexTLS(unittest.TestCase):
    def exercise(self,with_viewers=False):
        import argparse
        import io
        import os
        import shutil
        import subprocess
        import sys
        import tempfile
        import av
        from offload.cloud_portal import CloudPortal
        from offload.inference import InferenceEngine
        from offload.media import AccessUnitDecoder as RealDecoder
        from offload.worker import run
        if not shutil.which('ffmpeg') or not shutil.which('openssl'):self.skipTest('requires local media tools')
        if with_viewers:
            try:import offload.viewer_portal
            except ImportError:self.skipTest('viewer router is integrated on client branch')
        gui=os.path.join(os.path.dirname(os.path.dirname(__file__)),'mac','gui')
        if gui not in sys.path:sys.path.insert(0,gui)
        import tablet_link as TL
        video=subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-f','lavfi','-i','color=c=blue:s=64x48:r=5',
            '-frames:v','6','-c:v','libx264','-threads','1','-tune','zerolatency','-g','2','-f','h264','pipe:1'],
            capture_output=True,check=True,timeout=5).stdout
        packets=[(p.is_keyframe,bytes(p)) for p in av.open(io.BytesIO(video),format='h264').demux(video=0) if p.size]
        configured=[];portals=[];results=[];commands=[];decoder_calls=[]
        capture_base=int(time.monotonic()*1e6)
        def live_meta(feed,seq=0,decode_seq=None):
            return dict(au_meta(feed,seq,decode_seq),capture_monotonic_us=capture_base+seq)
        class Engine(InferenceEngine):
            def __init__(self,feed):super().__init__(synthetic=True);self.feed=feed
            def configure(self,s):configured.append(self.feed);super().configure(s)
        def create_portal(*args):
            p=CloudPortal(*args);portals.append(p);return p
        def decoder(*args):
            decoder_calls.append(args);return RealDecoder(*args)
        def command(feed,op,args):commands.append((feed,op,args));return dict(pending=True)
        with tempfile.TemporaryDirectory() as folder:
            trust=TL.Trust(folder+'/edge',log=lambda _:None)
            token=folder+'/token'
            with open(token,'w') as f:f.write('a'*64)
            os.chmod(token,0o600)
            server=WorkerServer('127.0.0.1',0,trust.context(),'a'*64,lambda r: (results.append(r) or True),on_command=command).start()
            policy=dict(revision=1,mode='priority',priority_feed='ptz5x',inference_feeds=['ptz5x'])
            streams=descriptors();server.set_streams(streams,policy)
            server.set_portal_state(dict(policy=policy,requested=policy,pending=False,error=None,revision=1,
                feeds=[dict(id=f,configured=True,forwarded=True,inference=f=='ptz5x',status='live',source=dict(width=1280,height=720,fps=20)) for f in FEEDS]))
            viewer_port=0
            if with_viewers:
                probe=socket.socket();probe.bind(('127.0.0.1',0));viewer_port=probe.getsockname()[1];probe.close()
            args=argparse.Namespace(edge=f'127.0.0.1:{server.port}',fingerprint=trust.fingerprint,token_file=token,
                worker_id='multi-fixture',synthetic=True,threads=1,duration=4.,viewers=viewer_port,
                viewer_host='127.0.0.1',viewer_folder=folder+'/viewers',max_viewers=8)
            stop=threading.Event();probes=[]
            with patch('offload.cloud_portal.CloudPortal',side_effect=create_portal), \
                 patch('offload.media.AccessUnitDecoder',side_effect=decoder):
                worker=threading.Thread(target=run,args=(args,),kwargs=dict(stop=stop,engine_factory=Engine));worker.start()
                try:
                    until(lambda:server.status()['connected'] and portals and len(portals[0].streams)==3)
                    for index,(key,au) in enumerate(packets):
                        for feed in FEEDS:
                            server.publish(dict(live_meta(feed,index*3,index),keyframe=key),au)
                        time.sleep(.025)
                    until(lambda:bool(results))
                    self.assertEqual(configured,['ptz5x'])
                    self.assertEqual(len(decoder_calls),1)
                    self.assertEqual({r['stream_id'] for r in results},{'ptz5x'})
                    self.assertTrue(all(r['seq']%3==0 and r['capture_monotonic_us']==capture_base+r['seq'] for r in results))
                    self.assertTrue(all(portals[0].feeds[f].since_key() for f in FEEDS))
                    unaffected={f:portals[0].feeds[f].since_key() for f in ('realsense','ptz20x')}
                    # A real AU loss resets only its inference/overlay history,
                    # then the next keyframe admits results with source seq intact.
                    server.publish(dict(live_meta('ptz5x',21,7),keyframe=False),packets[1][1])
                    until(lambda:portals[0].feeds['ptz5x'].latest_labels() is None)
                    until(lambda:configured.count('ptz5x')==2)
                    self.assertEqual(portals[0].feeds['ptz5x'].since_key(),[])
                    self.assertEqual({f:portals[0].feeds[f].since_key() for f in unaffected},unaffected)
                    server.publish(dict(live_meta('ptz5x',24,8),keyframe=True),packets[0][1])
                    until(lambda:any(r['seq']==24 for r in results))
                    until(lambda:(portals[0].feeds['ptz5x'].latest_labels() or {}).get('seq')==24)
                    if with_viewers:
                        link=portals[0].link;viewer_token=link.trust.pair(link.trust.code,'fixture','fixture')
                        def receive_until(probe,predicate):
                            for _ in range(30):
                                kind,message=probe.recv(timeout=2)
                                if predicate(kind,message):return message
                            self.fail('viewer message missing')
                        for _ in range(2):
                            probe=TL.Probe('127.0.0.1',link.port,link.trust.fingerprint);probes.append(probe)
                            probe.send(dict(t='hello',token=viewer_token))
                            receive_until(probe,lambda kind,m:kind=='video')
                        for probe,feed in zip(probes,('realsense','ptz20x')):
                            probe.send(dict(t='cmd',id=10,op='source',args=dict(kind=feed)))
                            welcome=receive_until(probe,lambda kind,m:kind=='json' and m.get('t')=='welcome')
                            self.assertEqual(welcome['feed_id'],feed)
                            receive_until(probe,lambda kind,m:kind=='video')
                        self.assertEqual(commands,[])
                        self.assertEqual({c['feed_id'] for c in link.status()['clients']},{'realsense','ptz20x'})
                        probes[0].send(dict(t='cmd',id=11,op='portal',args=dict(mode='all')))
                        reply=receive_until(probes[0],lambda kind,m:kind=='json' and m.get('id')==11)
                        self.assertTrue(reply['ok'] and reply['pending'])
                        self.assertEqual(commands,[('realsense','portal',dict(mode='all'))])
                finally:
                    for probe in probes:probe.close()
                    stop.set();worker.join(3);server.stop();self.assertFalse(worker.is_alive())

    def test_three_real_tls_streams_sampled_identity_and_preview_passthrough(self):self.exercise()

    def test_two_remote_viewers_focus_and_global_command_proxy(self):self.exercise(with_viewers=True)

class OverlayResetRegressionTests(unittest.TestCase):
    def record(self,feed,uid,seq=0,epoch=0):
        record=dict(labels(),**au_meta(feed,seq))
        record.update(v=1,frame=dict(width=1920,height=1080),uid=uid,config_epoch=epoch)
        return record

    def test_gap_invalidates_cached_join_refocus_labels_and_only_that_outbox_feed(self):
        from offload.cloud_portal import CloudPortal
        from offload.worker import _Outbox
        portal=CloudPortal(lambda *a:{})
        outbox=_Outbox();outbox.connected=True
        streams=descriptors(infer=FEEDS);outbox.set_streams(streams);portal.set_streams(streams,{})
        portal.on_reset=outbox.invalidate_feed
        for feed in ('ptz5x','ptz20x'):
            portal.publish_video(au_meta(feed,0,0),b'key')
            message=dict(type='result',result=self.record(feed,'before-gap-'+feed))
            confirmed_result(portal,message);outbox.emit(message)
        resets=[]
        class Link:
            def reset_feed(self,feed):resets.append(feed)
            def publish_video(self,*a):pass
            def publish_labels(self,*a):pass
        portal.link=Link()
        # The same latest_labels provider is consumed on both viewer join and refocus.
        portal.publish_video(au_meta('ptz5x',6,2),b'after-loss-interframe')
        self.assertIsNone(portal.feeds['ptz5x'].latest_labels())
        self.assertIsNone(portal.feeds['ptz5x'].latest_labels())
        self.assertEqual(portal.feeds['ptz5x'].since_key(),[])
        self.assertEqual(portal.feeds['ptz20x'].latest_labels()['uid'],'before-gap-ptz20x')
        self.assertNotIn(('result','ptz5x'),outbox.items)
        self.assertIn(('result','ptz20x'),outbox.items)
        self.assertEqual(resets,['ptz5x'])
        # A result already completing from the previous history cannot repopulate it.
        confirmed_result(portal,dict(type='result',result=self.record('ptz5x','late-pre-gap',seq=3)))
        self.assertIsNone(portal.feeds['ptz5x'].latest_labels())
        portal.publish_video(dict(au_meta('ptz5x',9,3),keyframe=True),b'recovery-key')
        confirmed_result(portal,dict(type='result',result=self.record('ptz5x','recovered',seq=9)))
        self.assertEqual(portal.feeds['ptz5x'].latest_labels()['uid'],'recovered')
        confirmed_result(portal,dict(type='result',result=self.record('ptz5x','late-after-recovery',seq=3)))
        self.assertEqual(portal.feeds['ptz5x'].latest_labels()['uid'],'recovered')

    def test_gap_invalidates_result_already_taken_by_socket_writer(self):
        from offload.worker import _Outbox
        outbox=_Outbox();outbox.connected=True;outbox.set_streams(descriptors(infer=FEEDS))
        # Block a preceding control write after the writer takes the whole batch.
        outbox.emit(dict(type='pong'))
        for feed in ('ptz5x','ptz20x'):
            outbox.emit(dict(type='result',result=self.record(feed,'queued-'+feed)))
        blocked=threading.Event();release=threading.Event();stop=threading.Event();sent=[]
        def send(sock,message):
            if message['type']=='pong':blocked.set();release.wait(2)
            sent.append(message)
            if message.get('result',{}).get('stream_id')=='ptz20x':stop.set()
        with patch('offload.worker.P.send_message',side_effect=send),patch('offload.worker.write_status'):
            writer=threading.Thread(target=outbox.write,args=(None,stop));writer.start()
            try:
                self.assertTrue(blocked.wait(1))
                outbox.invalidate_feed('ptz5x')
            finally:
                release.set();stop.set()
                with outbox.cv:outbox.cv.notify_all()
                writer.join(1)
        self.assertEqual([m['result']['stream_id'] for m in sent if m['type']=='result'],['ptz20x'])

    def test_gap_invalidation_cannot_complete_between_result_check_and_publication(self):
        from offload.worker import _Outbox
        outbox=_Outbox();outbox.connected=True;outbox.set_streams(descriptors())
        outbox.emit(dict(type='result',result=self.record('ptz5x','checked',seq=9)))
        entered=threading.Event();release=threading.Event();invalidating=threading.Event()
        invalidated=threading.Event();stop=threading.Event();order=[]
        def send(sock,message):
            # Version/identity checks have finished, but no bytes are published yet.
            entered.set();release.wait(2);order.append('published');stop.set()
        def invalidate():
            invalidating.set();outbox.invalidate_feed('ptz5x')
            order.append('invalidated');invalidated.set()
        with patch('offload.worker.P.send_message',side_effect=send),patch('offload.worker.write_status'):
            writer=threading.Thread(target=outbox.write,args=(None,stop));writer.start()
            reset=threading.Thread(target=invalidate)
            try:
                self.assertTrue(entered.wait(1));reset.start();self.assertTrue(invalidating.wait(1))
                self.assertFalse(invalidated.wait(.05),'invalidation completed before a checked result began publication')
            finally:
                release.set();stop.set();writer.join(1)
                if reset.ident is not None:reset.join(1)
        self.assertEqual(order,['published','invalidated'])

    def test_recovery_floor_keeps_valid_inference_across_later_contiguous_keyframe(self):
        from offload.cloud_portal import CloudPortal
        portal=CloudPortal(lambda *a:{});portal.set_streams(descriptors(),{})
        portal.publish_video(au_meta('ptz5x',0,0),b'initial-key')
        portal.publish_video(au_meta('ptz5x',6,2),b'gap-interframe')
        portal.publish_video(dict(au_meta('ptz5x',9,3),keyframe=True),b'recovery-key')
        portal.publish_video(dict(au_meta('ptz5x',12,4),keyframe=True),b'next-contiguous-key')
        accepted=confirmed_result(portal,dict(type='result',result=self.record('ptz5x','slow-recovered',seq=9)))
        self.assertTrue(accepted)
        self.assertEqual(portal.feeds['ptz5x'].latest_labels()['uid'],'slow-recovered')
        self.assertFalse(confirmed_result(portal,dict(type='result',result=self.record('ptz5x','pre-gap',seq=3))))
        self.assertEqual(portal.feeds['ptz5x'].latest_labels()['uid'],'slow-recovered')

    def test_stale_clear_cannot_publish_after_new_config_result(self):
        from offload.cloud_portal import CloudPortal
        portal=CloudPortal(lambda *a:{})
        streams=descriptors();portal.set_streams(streams,{})
        portal.publish_video(au_meta('ptz5x'),b'key')
        confirmed_result(portal,dict(type='result',result=self.record('ptz5x','old')))
        portal.feeds['ptz5x'].labels_deadline=time.monotonic()-1
        blocked=threading.Event();release=threading.Event();configured=threading.Event();wire=[]
        class Link:
            def reset_feed(self,feed):pass
            def publish_video(self,*args):pass
            def publish_labels(self,feed,record):
                if str(record['uid']).startswith('stale-'):blocked.set();release.wait(2)
                wire.append(record['uid'])
        portal.link=Link()
        stale=threading.Thread(target=portal.tick);stale.start();self.assertTrue(blocked.wait(1))
        def configure_and_publish():
            changed=copy.deepcopy(streams);changed['ptz5x']['config_epoch']=1
            portal.set_streams(changed,{})
            portal.publish_video(dict(au_meta('ptz5x',1),config_epoch=1,keyframe=True),b'key')
            confirmed_result(portal,dict(type='result',result=self.record('ptz5x','fresh-config',seq=1,epoch=1)))
            configured.set()
        fresh=threading.Thread(target=configure_and_publish);fresh.start()
        try:self.assertFalse(configured.wait(.05),'new config published while stale clear remained in flight')
        finally:release.set();stale.join(1);fresh.join(1)
        self.assertEqual(wire[-1],'fresh-config')
        self.assertEqual(portal.feeds['ptz5x'].latest_labels()['uid'],'fresh-config')
