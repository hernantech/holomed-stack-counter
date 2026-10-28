"""The cloud worker's reduced copy for viewers that cannot decode the relayed native video: CloudPortal + MultiViewerLink with
a fake decoder and encoder (no PyAV, no network)."""
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mac/gui'))
import tablet_link as TL
from offload import viewer_rendition as VR
from offload.cloud_portal import CloudPortal
from offload.viewer_portal import MultiViewerLink

ANDROID = {'hevc': [2560, 1440], 'h264': [2560, 1440]}


def stream(feed='ptz5x'):
    return dict(v=1, stream_id=feed, session_id='d07c3ea4-6cdc-47d7-9448-604118964128', config_epoch=0,
                codec='hevc', width=3840, height=2160, fps=20, frame=dict(width=1920, height=1080),
                settings=dict(power='running', mask_model='seg7_432', counter_heads='pool_v1', counter=True,
                              masks=True, min_rings=4, n=9, count_period=0., mask_period=2., device='cuda'),
                inference_enabled=False)


def meta(seq, feed='ptz5x'):
    return dict(stream_id=feed, session_id=stream()['session_id'], config_epoch=0, seq=seq,
                capture_monotonic_us=1000 + seq * 50000, keyframe=seq % 20 == 0)


class FakeDecoder:
    def __init__(self, codec, gate=None):
        self.gate = gate
    def decode(self, m, au):
        if self.gate:
            self.gate.wait(2)
        return [(m, object())]


class FakeEncoder:
    made = []
    encoder = 'fake libx264'
    def __init__(self, w, h, fps, callback, bitrate=None):
        self.size, self.callback, self.closed = (w, h), callback, False
        FakeEncoder.made.append(self)
    def push(self, frame, seq, capture):
        self.callback(seq, capture, seq % 20 == 0, b'reduced%d' % seq)
    def alive(self):
        return not self.closed
    def close(self):
        self.closed = True


def wait_for(cond, what, test):
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if cond():
            return
        time.sleep(.01)
    test.fail(what)


class CloudReducedTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        FakeEncoder.made.clear()
        for name, value in (('DECODER_FACTORY', FakeDecoder), ('ENCODER_FACTORY', FakeEncoder)):
            self.addCleanup(setattr, VR, name, getattr(VR, name))
            setattr(VR, name, value)
        self.portal = CloudPortal(lambda *a: {})
        self.link = MultiViewerLink(self.portal.feeds, self.portal, folder=tmp.name, log=lambda *a: None)
        self.addCleanup(self.link.stop)
        self.portal.link = self.link
        self.portal.set_streams({'ptz5x': stream()}, {})

    def viewer(self, decode=None):
        a, b = socket.socketpair()
        self.addCleanup(b.close)
        c = TL.Client(self.link, a, ('local', 0))
        c.device, c.decode = {'name': 'test'}, decode
        self.addCleanup(c.close)
        self.link.clients.append(c)
        self.link.on_auth(c)
        return c

    def welcome(self, c):
        with c.lock:
            return [json.loads(x) for x in c.ctl if json.loads(x).get('t') == 'welcome'][-1]

    def aus(self, c):
        with c.lock:
            return [bytes(x[TL.VHDR.size:]) for x in c.vid]

    def test_capped_viewer_gets_the_relay_copy_and_others_the_native_relay(self):
        ipad, tab = self.viewer(), self.viewer(ANDROID)
        self.assertEqual(self.welcome(ipad)['video']['codec'], 'hevc')
        self.assertEqual({k: self.welcome(tab)['video'][k] for k in ('codec', 'w', 'h', 'fps', 'passthrough')},
                         dict(codec='h264', w=1920, h=1080, fps=20, passthrough=False))
        for seq in range(3):
            self.portal.publish_video(meta(seq), b'native%d' % seq)
        wait_for(lambda: len(self.aus(tab)) == 3, 'no reduced video', self)
        self.assertEqual(self.aus(ipad), [b'native0', b'native1', b'native2'])
        self.assertEqual(self.aus(tab), [b'reduced0', b'reduced1', b'reduced2'])
        self.assertEqual(FakeEncoder.made[0].size, (1920, 1080))
        self.assertEqual(self.portal.feeds['ptz5x'].reduced_since_key()[0][3], b'reduced0')
        self.assertEqual(self.portal.feeds['ptz5x'].state()['reduced']['viewers'], 1)

    def test_copy_runs_only_while_a_capped_viewer_watches(self):
        self.viewer()
        self.portal.publish_video(meta(0), b'native0')
        self.assertIsNone(self.portal.feeds['ptz5x'].reduced)
        tab = self.viewer(ANDROID)
        self.portal.publish_video(meta(1), b'native1')                       # not a keyframe: no copy yet
        self.assertIsNone(self.portal.feeds['ptz5x'].reduced)
        self.portal.publish_video(meta(20), b'native20')
        self.assertIsNotNone(self.portal.feeds['ptz5x'].reduced)
        wait_for(lambda: self.aus(tab), 'no reduced video', self)
        tab.close('gone')
        self.assertIsNone(self.portal.feeds['ptz5x'].reduced)
        self.assertTrue(FakeEncoder.made[0].closed)

    def test_stream_change_closes_the_copy(self):
        self.viewer(ANDROID)
        self.portal.publish_video(meta(0), b'native0')
        first = self.portal.feeds['ptz5x'].reduced
        self.portal.set_streams({'ptz5x': dict(stream(), config_epoch=1)}, {})
        self.assertIsNone(self.portal.feeds['ptz5x'].reduced)
        self.assertFalse(first.alive())

    def test_failed_copy_moves_the_viewer_to_native(self):
        def failing(*args, **kwargs):
            raise RuntimeError('no libx264')
        VR.ENCODER_FACTORY = failing
        tab = self.viewer(ANDROID)
        self.portal.publish_video(meta(0), b'native0')
        self.assertIn('no libx264', self.portal.feeds['ptz5x'].reduced_error)
        self.link.refresh_variants()
        self.assertTrue(self.welcome(tab)['video']['passthrough'])

    def test_backlog_drops_to_the_next_keyframe(self):
        gate = threading.Event()
        VR.DECODER_FACTORY = lambda codec: FakeDecoder(codec, gate)
        out = []
        r = VR.RelayRendition('hevc', 3840, 2160, 20, lambda *a: out.append(a), max_queue=4)
        self.addCleanup(r.close)
        for seq in range(10):                                                 # key 0, then deltas while the decoder waits
            r.offer(meta(seq), b'au')
        self.assertGreaterEqual(r.dropped, 1)
        self.assertTrue(r.need_key)
        r.offer(meta(20), b'key')
        with r.cv:
            self.assertEqual([m['seq'] for m, _ in r.q], [20])
        gate.set()


if __name__ == '__main__':
    unittest.main()
