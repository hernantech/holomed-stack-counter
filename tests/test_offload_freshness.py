"""Frame-age and authoritative edge-acceptance regressions; no models or media decode."""
import copy
import socket
import tempfile
import time
import unittest
from unittest.mock import patch

from offload import protocol as P
from offload.cloud_portal import CloudPortal
from offload.edge import EdgeGateway
from offload.transport import WorkerServer, _Connection
from offload.worker import pinned_connect
from test_offload_multiworker import descriptors, au_meta, labels, FEEDS


def record(meta,uid=1):
    return dict(labels(),**meta,v=1,uid=uid,frame=dict(width=1920,height=1080))


def ack_for(value,accepted=True,remaining=10.):
    ack={k:value[k] for k in ('stream_id','session_id','config_epoch','seq','capture_monotonic_us','uid')}
    return dict(ack,type='result_ack',accepted=accepted,remaining_seconds=remaining)


class FreshnessTests(unittest.TestCase):
    def setUp(self):
        self.portal=CloudPortal(lambda *a:{})
        self.streams=descriptors(infer=FEEDS)
        self.portal.set_streams(self.streams,{})
        self.clock=patch('offload.cloud_portal.time.monotonic',return_value=1000.)
        self.now=self.clock.start();self.addCleanup(self.clock.stop)

    def publish(self,feed='ptz5x',seq=0):
        meta=au_meta(feed,seq)
        self.portal.publish_video(dict(meta,keyframe=True),b'compressed')
        return record(meta)

    def test_slow_completion_rejected_at_frame_age_eleven(self):
        value=self.publish()
        self.now.return_value=1011.
        self.assertFalse(self.portal.on_message(dict(type='result',result=value)))
        self.assertFalse(self.portal.on_result_ack(ack_for(value)))
        self.assertIsNone(self.portal.feeds['ptz5x'].latest_labels())
        # The real edge independently rejects this exact old source timestamp.
        with tempfile.TemporaryDirectory() as folder:
            edge=EdgeGateway(None,folder=folder)
            edge.src_kind=value['stream_id'];edge.session_id=value['session_id']
            edge.provenance[value['seq']]=value['capture_monotonic_us']
            self.now.return_value=value['capture_monotonic_us']/1e6+11.
            self.assertFalse(edge.on_result(value));edge.stop()

    def test_no_ack_keeps_overlays_empty_without_interrupting_video(self):
        value=self.publish();self.portal.on_message(dict(type='result',result=value))
        self.now.return_value=1001.
        self.publish(seq=1)
        self.assertIsNone(self.portal.feeds['ptz5x'].latest_labels())
        self.assertTrue(self.portal.feeds['ptz5x'].since_key())
        self.now.return_value=1011.;self.portal.tick()
        self.assertFalse(self.portal.feeds['ptz5x'].pending_results)

    def test_expiry_is_frame_age_not_inference_completion(self):
        value=self.publish()
        self.now.return_value=1008.
        self.assertTrue(self.portal.on_message(dict(type='result',result=value)))
        self.assertIsNone(self.portal.feeds['ptz5x'].latest_labels())
        self.assertTrue(self.portal.on_result_ack(ack_for(value,remaining=2.)))
        self.now.return_value=1009.9;self.portal.tick()
        self.assertIsNotNone(self.portal.feeds['ptz5x'].latest_labels())
        self.now.return_value=1010.;self.portal.tick()
        self.assertIsNone(self.portal.feeds['ptz5x'].latest_labels())

    def test_configured_window_and_conservative_round_trip_charge(self):
        streams=copy.deepcopy(self.streams);streams['ptz5x']['stale_after']=2.5
        self.portal.set_streams(streams,{})
        value=self.publish();self.now.return_value=1001.
        self.assertTrue(self.portal.on_message(dict(type='result',result=value)))
        # Edge accepted with 1 second left; ACK spends .3 seconds in transit.
        self.now.return_value=1001.3
        self.assertTrue(self.portal.on_result_ack(ack_for(value,remaining=1.)))
        self.assertEqual(self.portal.feeds['ptz5x'].labels_deadline,1002.)
        self.now.return_value=1002.01;self.portal.tick()
        self.assertIsNone(self.portal.feeds['ptz5x'].latest_labels())
        value=self.publish(seq=1);self.now.return_value=1004.6
        self.assertFalse(self.portal.on_message(dict(type='result',result=value)))

    def test_edge_rejection_and_delayed_ack_never_display_candidate(self):
        value=self.publish();self.portal.on_message(dict(type='result',result=value))
        self.assertFalse(self.portal.on_result_ack(ack_for(value,accepted=False,remaining=0.)))
        self.assertIsNone(self.portal.feeds['ptz5x'].latest_labels())
        value=self.publish(seq=1);self.portal.on_message(dict(type='result',result=value))
        self.now.return_value=1001.
        self.assertFalse(self.portal.on_result_ack(ack_for(value,remaining=.5)))
        self.assertIsNone(self.portal.feeds['ptz5x'].latest_labels())

    def test_gap_and_epoch_clear_pending_only_on_affected_feed(self):
        values={feed:self.publish(feed) for feed in FEEDS}
        for value in values.values():self.portal.on_message(dict(type='result',result=value))
        self.portal.publish_video(dict(au_meta('ptz5x',2),keyframe=True),b'gap-key')
        self.assertFalse(self.portal.on_result_ack(ack_for(values['ptz5x'])))
        for feed in ('realsense','ptz20x'):
            self.assertTrue(self.portal.on_result_ack(ack_for(values[feed])))
        changed=copy.deepcopy(self.streams);changed['realsense']['config_epoch']=1
        self.portal.set_streams(changed,{})
        self.assertFalse(self.portal.on_result_ack(ack_for(values['realsense'])))
        self.assertIsNotNone(self.portal.feeds['ptz20x'].latest_labels())

    def test_bounded_provenance_missing_and_forged_capture_rejected(self):
        value=self.publish();self.portal.on_message(dict(type='result',result=value))
        for seq in range(1,1030):self.publish(seq=seq)
        self.assertEqual(len(self.portal.feeds['ptz5x'].provenance),1024)
        self.assertFalse(self.portal.on_result_ack(ack_for(value)))
        fresh=self.publish(seq=1030)
        self.assertFalse(self.portal.on_message(dict(type='result',result=dict(fresh,capture_monotonic_us=42))))
        self.assertFalse(self.portal.on_message(dict(type='result',result=record(au_meta('ptz5x',2000)))))

    def test_inflight_ack_survives_newer_completion_and_never_reverts_sequence(self):
        first=self.publish(seq=0);self.portal.on_message(dict(type='result',result=first))
        second=self.publish(seq=1);self.portal.on_message(dict(type='result',result=second))
        self.assertTrue(self.portal.on_result_ack(ack_for(first)))
        third=self.publish(seq=2);self.portal.on_message(dict(type='result',result=third))
        self.assertTrue(self.portal.on_result_ack(ack_for(third)))
        self.assertFalse(self.portal.on_result_ack(ack_for(second)))
        self.assertEqual(self.portal.feeds['ptz5x'].latest_labels()['seq'],2)

    def test_candidate_history_has_count_and_byte_bounds(self):
        for seq in range(140):
            value=self.publish(seq=seq)
            self.portal.on_message(dict(type='result',result=value))
        view=self.portal.feeds['ptz5x']
        self.assertEqual(len(view.pending_results),P.MAX_AUS)
        with patch('offload.cloud_portal.P.MAX_QUEUE_BYTES',1000):
            for seq in range(140,150):
                value=self.publish(seq=seq)
                self.portal.on_message(dict(type='result',result=value))
            self.assertLessEqual(view.pending_bytes,1000)
            self.assertEqual(view.pending_bytes,sum(value[3] for value in view.pending_results.values()))
        self.now.return_value=1011.;self.portal.tick()
        self.assertFalse(view.pending_results);self.assertEqual(view.pending_bytes,0)

    def test_ack_coalescing_preserves_other_feeds_and_validation(self):
        a,b=socket.socketpair();self.addCleanup(a.close);self.addCleanup(b.close)
        conn=_Connection(a,'fixture')
        for seq in range(20):
            for feed in FEEDS:conn.coalesce(ack_for(record(au_meta(feed,seq))))
        self.assertEqual(len(conn.control),3)
        self.assertEqual({m['stream_id'] for m in conn.control},set(FEEDS))
        for value in (-1,float('nan'),True):
            with self.assertRaises(ValueError):P.validate_result_ack(ack_for(record(au_meta('ptz5x')),remaining=value))
        for value in (0,-1,float('inf'),True):
            with self.assertRaises(ValueError):P.validate_stream(dict(self.streams['ptz5x'],stale_after=value))


class ActualTLSFreshnessTests(unittest.TestCase):
    def test_real_edge_accept_reject_and_legacy_no_ack(self):
        from offload.edge import tablet_module
        TL=tablet_module()
        with tempfile.TemporaryDirectory() as folder:
            trust=TL.Trust(folder+'/trust',log=lambda _:None)
            edge=EdgeGateway(None,folder=folder,stale_after=2.5)
            edge.src_kind='ptz5x';edge.fanout=object()
            server=WorkerServer('127.0.0.1',0,trust.context(),'a'*64,edge.on_result).start()
            edge.worker=server
            server.set_stream(edge.descriptor())
            portal=CloudPortal(lambda *a:{})
            def connect(negotiate):
                sock=pinned_connect('127.0.0.1',server.port,trust.fingerprint)
                P.send_message(sock,dict(type='hello',v=1,token='a'*64,worker_id='freshness',result_ack=negotiate))
                self.assertEqual(P.recv_message(sock)[1]['type'],'welcome')
                descriptor=P.recv_message(sock)[1]['stream']
                self.assertEqual(descriptor['stale_after'],2.5)
                portal.set_streams({descriptor['stream_id']:descriptor},{})
                return sock
            sock=connect(True)
            try:
                for seq,age,accepted in ((0,.1,True),(1,11.,False),(2,.1,True)):
                    edge.publish(edge.fanout,seq,int((time.monotonic()-age)*1e6),True,b'opaque-au')
                    kind,(meta,au)=P.recv_message(sock);self.assertEqual(kind,'video')
                    portal.publish_video(meta,au);value=record(meta,uid=seq)
                    self.assertTrue(portal.on_message(dict(type='result',result=value)))
                    # Fresh cloud ingress can still be eleven seconds old at edge.
                    before=portal.feeds['ptz5x'].latest_labels()
                    P.send_message(sock,dict(type='result',result=value))
                    ack=P.recv_message(sock)[1]
                    self.assertEqual(ack['type'],'result_ack');self.assertEqual(ack['accepted'],accepted)
                    self.assertEqual(portal.on_result_ack(ack),accepted)
                    if accepted:
                        self.assertEqual(portal.feeds['ptz5x'].latest_labels()['seq'],seq)
                        self.assertLessEqual(portal.feeds['ptz5x'].labels_deadline,time.monotonic()+2.5-age)
                    else:self.assertEqual(portal.feeds['ptz5x'].latest_labels(),before)
                # Duplicate sequence is also an authoritative rejection.
                self.assertFalse(portal.on_message(dict(type='result',result=value)))
                P.send_message(sock,dict(type='result',result=value))
                ack=P.recv_message(sock)[1];self.assertFalse(ack['accepted'])
                self.assertFalse(portal.on_result_ack(ack))
                sock.close()
                deadline=time.monotonic()+2
                while server.status()['connected'] and time.monotonic()<deadline:time.sleep(.005)
                sock=connect(False)
                self.assertEqual(P.recv_message(sock)[0],'video')  # cached GOP replay
                edge.publish(edge.fanout,3,int(time.monotonic()*1e6),True,b'opaque-au')
                _,(meta,au)=P.recv_message(sock)
                P.send_message(sock,dict(type='result',result=record(meta,uid=3)))
                P.send_message(sock,dict(type='ping'))
                self.assertEqual(P.recv_message(sock)[1]['type'],'pong')
                self.assertEqual(edge.last_seq,3)
            finally:sock.close();server.stop();edge.stop()
