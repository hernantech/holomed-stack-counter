"""Display/action relay contracts, exercised over local worker links."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from unittest.mock import patch

from offload import protocol as P
from offload.transport import WorkerServer
from offload.worker import ActionHandler, _Outbox, run
from offload.inference import InferenceEngine
from offload.cloud_portal import CloudPortal
from offload.viewer_portal import MultiViewerLink
from test_engine_bridge import until
from test_offload_protocol import stream
import test_offload_portal as portal_fixtures
import test_offload_viewer_portal as viewer_fixtures

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / 'tests/fixtures/display'


class Context:
    def wrap_socket(self, sock, **kw):
        return sock


class ProtocolActionTests(unittest.TestCase):
    def test_values_feed_and_ids_are_validated(self):
        for args in ({'id': 'x'}, {'id':'x', 'feed':None}, {'id':'x', 'value':12}, {'id':'x','value':'hello'}):
            self.assertEqual(P.validate_action_args(args), args)
        for args, why in [({'id':'Bad Id'}, 'action id'), ({'id':'x', 'feed':False}, 'feed'),
                          ({'id':'x', 'value':True}, 'value'), ({'id':'x', 'value':float('nan')}, 'value'),
                          ({'id':'x', 'value':None}, 'value')]:
            with self.assertRaisesRegex(ValueError, why): P.validate_action_args(args)
        with self.assertRaises(ValueError): P.validate_action_reply(dict(type='action_reply', id='x', ok=1))


class ActionRelayTests(unittest.TestCase):
    def setUp(self):
        self.server = WorkerServer('127.0.0.1', 0, Context(), 'a'*64, lambda _:None).start()
        self.server.set_stream(stream())
        self.addCleanup(self.server.stop)

    def connect(self, caps=('display',)):
        sock = socket.create_connection(('127.0.0.1', self.server.port), timeout=2)
        self.addCleanup(sock.close)
        P.send_message(sock, dict(type='hello', v=1, worker_id='test', token='a'*64, caps=list(caps)))
        self.assertEqual(P.recv_message(sock)[1]['type'], 'welcome')
        self.assertEqual(P.recv_message(sock)[1]['type'], 'stream')
        return sock

    def ask(self, *args, **kwargs):
        future = Future()
        def call():
            try: future.set_result(self.server.request_action(*args, **kwargs))
            except Exception as exc: future.set_exception(exc)
        thread = threading.Thread(target=call, daemon=True)
        thread.start()
        self.addCleanup(lambda: thread.join(3))
        return future

    def test_action_reaches_the_worker_and_the_reply_comes_back(self):
        sock = self.connect(); pending = self.ask('ptz5x', 'vote.recount'); got = P.recv_message(sock)[1]
        self.assertEqual({k:v for k,v in got.items() if k != 'id'}, dict(type='action', feed_id='ptz5x', action='vote.recount'))
        P.send_message(sock, dict(type='action_reply', id=got['id'], ok=True, message='Counting again'))
        self.assertEqual(pending.result(2), {'message':'Counting again'})

    def test_value_null_feed_and_refusal(self):
        sock=self.connect(); pending=self.ask(None,'rule.set_expected',12); got=P.recv_message(sock)[1]
        self.assertEqual((got['feed_id'],got['value']),(None,12))
        P.send_message(sock,dict(type='action_reply',id=got['id'],ok=False,error='no handler for this action'))
        with self.assertRaisesRegex(ValueError,'no handler for this action'):pending.result(2)

    def test_action_without_worker_or_with_an_old_worker_fails_fast(self):
        started=time.monotonic()
        with self.assertRaisesRegex(ValueError,'no worker is connected'):self.server.request_action('ptz5x','x')
        sock=self.connect(caps=())
        with self.assertRaisesRegex(ValueError,'does not support actions'):self.server.request_action('ptz5x','x')
        self.assertLess(time.monotonic()-started,1)
        sock.settimeout(.3)
        with self.assertRaises(TimeoutError):P.recv_message(sock)

    def test_action_times_out_and_frees_the_slot(self):
        self.connect()
        for _ in range(10):
            with self.assertRaisesRegex(ValueError,'did not answer'):self.server.request_action('ptz5x','x',timeout=.05)

    def test_disconnect_fails_waiters(self):
        sock=self.connect(); pending=self.ask('ptz5x','x'); P.recv_message(sock)
        sock.close()
        with self.assertRaisesRegex(ValueError,'disconnected'):pending.result(1)

    def test_worker_runs_actions_off_the_reader_thread(self):
        gate,sent=threading.Event(),[]
        self.addCleanup(gate.set)
        handler=ActionHandler(lambda feed,action,value:gate.wait(2) and {'message':'ok'},sent.append)
        started=time.monotonic()
        for n in range(5):handler.handle(dict(type='action',id=f'a{n}',feed_id='cam102',action='x'))
        self.assertLess(time.monotonic()-started,.2)
        self.assertEqual(sent,[dict(type='action_reply',id='a4',ok=False,error='the worker is busy')])
        gate.set();until(self,lambda:len(sent)==5)
        self.assertEqual({m['id'] for m in sent if m['ok']},{'a0','a1','a2','a3'})

    def test_outbox_keeps_two_replies(self):
        outbox=_Outbox();outbox.connected=True
        for n in (1,2):outbox.emit(dict(type='action_reply',id=f'a{n}',ok=True))
        self.assertEqual(len(outbox.items),2)

    @unittest.skipUnless(shutil.which('openssl'),'requires openssl')
    def test_real_link_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            cert,key=folder+'/cert.pem',folder+'/key.pem'
            subprocess.run(['openssl','req','-x509','-newkey','rsa:2048','-nodes','-keyout',key,'-out',cert,
                            '-days','1','-subj','/CN=localhost'],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=5)
            context=ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER);context.load_cert_chain(cert,key)
            pin=hashlib.sha256(ssl.PEM_cert_to_DER_cert(Path(cert).read_text())).hexdigest()
            token=folder+'/token';Path(token).write_text('a'*64);os.chmod(token,0o600)
            states=[]
            server=WorkerServer('127.0.0.1',0,context,'a'*64,lambda _:None,states.append).start()
            server.set_stream(stream())
            args=argparse.Namespace(edge=f'127.0.0.1:{server.port}',fingerprint=pin,token_file=token,
                                    worker_id='test',synthetic=True,threads=1,duration=None)
            class Engine(InferenceEngine):
                def action(self,*args):return {'message':'ok'}
            stop=threading.Event()
            worker=threading.Thread(target=run,args=(args,),kwargs=dict(stop=stop,engine_factory=lambda f:Engine(synthetic=True)),daemon=True)
            worker.start()
            try:
                until(self,lambda:any(s.get('ready') for s in states))
                self.assertEqual(server.request_action('cam102','case.new'),{'message':'ok'})
            finally:
                stop.set();worker.join(3);server.stop()
                self.assertFalse(worker.is_alive())


class PortalActionTests(unittest.TestCase):
    wait_policy=portal_fixtures.PortalTests.wait_policy

    def setUp(self):
        portal_fixtures.PortalTests.setUp(self)
        self.worker.actions=[]
        def request(feed,action,value):
            self.worker.actions.append((feed,action,value))
            return {'message':'ok'}
        self.worker.request_action=request

    def test_portal_routes_without_reading_the_action_id(self):
        self.portal.command('ptz20x','action',{'id':'anything.at-all','feed':'ptz5x','value':3})
        self.portal.command('ptz5x','action',{'id':'rule.x','feed':None})
        self.portal.command('ptz5x','action',{'id':'y'})
        self.assertEqual(self.worker.actions,[('ptz5x','anything.at-all',3),(None,'rule.x',None),('ptz5x','y',None)])
        for args,why in (({'id':'x','feed':'nope'},'unknown feed'),({'id':'x','feed':'realsense'},'not currently forwarded'),
                         ({'id':'Bad Id'},'action id'),({'id':'x','value':[1]},'value'),({'id':'x','value':True},'value')):
            with self.assertRaisesRegex(ValueError,why):self.portal.command('ptz5x','action',args)
        self.assertEqual(len(self.worker.actions),3)

    def test_camera_side_files_name_no_model_or_action(self):
        for name in ('portal.py','edge.py','viewer_portal.py','transport.py'):
            text=(ROOT/'offload'/name).read_text().lower()
            for word in ('trayvision','needle','vote.recount','case.new','tray total'):self.assertNotIn(word,text)

    def test_viewer_link_and_cloud_proxy_carry_it(self):
        P.validate_command(dict(type='command',id='c',feed_id='ptz5x',op='action',args={'id':'case.new','feed':'ptz5x'}))
        viewer_fixtures.RouterTests.setUp(self)
        self.controller.command=self.portal.command
        self.assertEqual(self.link.command(self.clients[0],{'id':5,'op':'action','args':{'id':'x'}}),
                         {'t':'reply','id':5,'ok':True,'message':'ok'})
        cloud=CloudPortal(self.portal.command);cloud.set_connected(True)
        self.assertEqual(cloud.command('ptz5x','action',{'id':'x'}),{'message':'ok'})

GLOBAL=json.loads((FIX/'global.state.json').read_text())['display']


class GlobalDisplayTests(unittest.TestCase):
    wait_policy=portal_fixtures.PortalTests.wait_policy
    connect=ActionRelayTests.connect

    def setUp(self):
        from offload.display import GlobalDisplay
        from offload.worker import GlobalPublisher
        self.Source, self.Publisher = GlobalDisplay, GlobalPublisher
        portal_fixtures.PortalTests.setUp(self)
        viewer_fixtures.RouterTests.setUp(self)
        self.link.controller=self.portal
        self.link.command(self.clients[1],{'op':'source','args':{'kind':'ptz20x'}})
        self.server=WorkerServer('127.0.0.1',0,Context(),'a'*64,lambda _:None,on_display=self.portal.on_display).start()
        self.server.set_stream(stream())
        self.addCleanup(self.server.stop)

    def test_worker_display_reaches_viewers_on_every_feed(self):
        sock=self.connect()
        P.send_message(sock,dict(type='display',display=GLOBAL))
        until(self,lambda:self.portal.global_display()==GLOBAL)
        self.assertEqual([self.link._state(c)['display'] for c in self.clients],[GLOBAL,GLOBAL])

    def test_invalid_display_is_dropped_and_the_link_stays_up(self):
        sock=self.connect()
        P.send_message(sock,dict(type='display',display=dict(GLOBAL,shapes=[])))
        P.send_message(sock,dict(type='ping'))
        self.assertEqual(P.recv_message(sock)[1]['type'],'pong')
        self.assertIsNone(self.portal.global_display())
        self.assertNotIn('display',self.link._state(self.clients[0]))

    def test_disconnect_clears_it(self):
        sock=self.connect()
        P.send_message(sock,dict(type='display',display=GLOBAL))
        until(self,lambda:self.portal.global_display()==GLOBAL)
        sock.close()
        until(self,lambda:self.portal.global_display() is None)
        self.assertNotIn('display',self.link._state(self.clients[0]))

    def test_old_camera_side_is_never_sent_the_message(self):
        sent=[];publisher=self.Publisher(lambda:GLOBAL,sent.append)
        publisher.connected(());publisher.tick();self.assertEqual(sent,[])
        publisher.connected(('display',));publisher.tick();publisher.tick()
        self.assertEqual(sent,[dict(type='display',display=GLOBAL)])
        publisher.connected(('display',));publisher.tick();self.assertEqual(len(sent),2)
        publisher.source=lambda:None
        publisher.tick();self.assertEqual(sent[-1],dict(type='display',display=None))

    def test_file_source(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'global.json'
            source=self.Source(path);self.assertIsNone(source.get())
            path.write_text(json.dumps(GLOBAL));self.assertEqual(source.get(),GLOBAL)
            path.write_text(json.dumps(dict(GLOBAL,rows=[])));self.assertIsNone(source.get())
            path.write_text('{');self.assertIsNone(source.get())
            self.assertIsNone(self.Source(None).get())

    def test_cloud_viewers_get_it_too(self):
        portal=CloudPortal(lambda *a:{})
        portal.set_global_display(GLOBAL)
        self.assertEqual(portal.global_display(),GLOBAL)
        self.link.controller=portal
        self.assertEqual(self.link._state(self.clients[0])['display'],GLOBAL)

    def test_state_without_a_global_display_is_unchanged(self):
        self.assertNotIn('display',self.link._state(self.clients[0]))
        self.link.controller=viewer_fixtures.Controller()
        self.assertNotIn('display',self.link._state(self.clients[0]))

class ReviewRelayRegressionTests(unittest.TestCase):
    def test_global_display_callback_does_not_hold_the_worker_lock(self):
        app_lock = threading.Lock()
        app_locked, callback_entered, update_done = (threading.Event() for _ in range(3))
        def callback(display):
            if display is None:
                return
            callback_entered.set()
            if app_lock.acquire(timeout=1):
                app_lock.release()
        server = WorkerServer('127.0.0.1',0,Context(),'a'*64,lambda _:None,on_display=callback).start()
        self.addCleanup(server.stop)
        server.set_stream(stream())
        sock = socket.create_connection(('127.0.0.1', server.port),timeout=2)
        self.addCleanup(sock.close)
        P.send_message(sock,dict(type='hello',v=1,worker_id='review',token='a'*64,caps=['display']))
        P.recv_message(sock);P.recv_message(sock)
        def update():
            with app_lock:
                app_locked.set()
                callback_entered.wait(1)
                server.set_stream(stream())
                update_done.set()
        thread = threading.Thread(target=update,daemon=True)
        thread.start()
        self.assertTrue(app_locked.wait(1))
        P.send_message(sock,dict(type='display',display=GLOBAL))
        self.assertTrue(callback_entered.wait(1))
        self.assertTrue(update_done.wait(.3), 'display callback deadlocks a portal update')
        thread.join(2)

    def test_disconnect_callback_does_not_hold_the_worker_lock(self):
        app_lock = threading.Lock()
        app_locked, callback_entered, update_done = (threading.Event() for _ in range(3))
        def callback(display):
            if display is not None:
                return
            callback_entered.set()
            if app_lock.acquire(timeout=1):
                app_lock.release()
        server = WorkerServer('127.0.0.1',0,Context(),'a'*64,lambda _:None,on_display=callback).start()
        self.addCleanup(server.stop)
        server.set_stream(stream())
        sock = socket.create_connection(('127.0.0.1', server.port),timeout=2)
        self.addCleanup(sock.close)
        P.send_message(sock,dict(type='hello',v=1,worker_id='review',token='a'*64,caps=['display']))
        P.recv_message(sock);P.recv_message(sock)
        def update():
            with app_lock:
                app_locked.set()
                callback_entered.wait(2)
                server.set_stream(stream())
                update_done.set()
        thread = threading.Thread(target=update,daemon=True)
        thread.start()
        self.assertTrue(app_locked.wait(1))
        sock.close()
        self.assertTrue(callback_entered.wait(2))
        self.assertTrue(update_done.wait(.3), 'the disconnect callback deadlocks a portal update')
        thread.join(2)

    def test_action_clears_cloud_candidates_and_queued_results(self):
        from test_offload_protocol import meta
        from test_engine_bridge import wire
        portal = CloudPortal(lambda *a:{})
        outbox = _Outbox();outbox.connected = True
        descriptor = stream()
        portal.set_streams({'cam102':descriptor},{})
        outbox.set_streams({'cam102':descriptor})
        portal.on_reset = outbox.invalidate_feed
        record = wire(dict(uid=1,counter=False,mask_model='fixture',counter_heads='none',
                           n_inst=0,classes={},t_ms={},instances=[],stacks=[]))
        portal.publish_video(meta(), b'video')
        self.assertTrue(portal.on_message(dict(type='result',result=record)))
        outbox.emit(dict(type='result',result=record))
        view = next(iter(portal.feeds.values()))
        view.labels = record
        portal.clear_results('cam102')
        self.assertIsNone(view.labels)
        self.assertEqual(view.pending_results,{})
        self.assertNotIn(('result','cam102'),outbox.items)

    def test_clearing_results_resets_viewer_labels_but_not_the_video(self):
        class Link:
            def __init__(self): self.calls = []
            def publish_labels(self, feed, record): self.calls.append(('labels', feed, record))
            def reset_feed(self, feed): self.calls.append(('reset', feed))
        portal = CloudPortal(lambda *a:{})
        portal.link = Link()
        portal.set_streams({'cam102':stream()},{})
        portal.link.calls.clear()
        portal.clear_results('cam102')
        self.assertEqual([c[:2] for c in portal.link.calls], [('labels', 'ptz5x')])
        empty = portal.link.calls[0][2]
        self.assertEqual((empty['stacks'], empty['instances']), ([], []))
