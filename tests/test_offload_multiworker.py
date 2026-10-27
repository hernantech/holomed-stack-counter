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
