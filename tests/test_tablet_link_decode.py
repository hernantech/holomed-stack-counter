"""Per-client video in the tablet link: a tablet whose stated decode limits the camera's stream exceeds gets the encoded
1080p stream, everyone else keeps the camera's own. No camera, ffmpeg or network: a fake encoder and socket pairs."""
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'mac/gui'))
import tablet_link as TL

ANDROID = {'hevc': [2560, 1440], 'h264': [2560, 1440]}      # what the Lenovo Idea Tab Plus states


class Src:
    passthrough_codec = 'hevc'
    stream = {'width': 3840, 'height': 2160}
    nominal_fps = 20.0


class Pipeline:
    def __init__(self):
        self.src = None

    def state(self):
        return {}


class FakeEncoder:
    made = []

    def __init__(self, ffmpeg, w, h, fps, codec, bitrate, on_au, log=print):
        self.size, self.codec, self.on_au, self.closed = (w, h), codec, on_au, False
        self.encoder, self.err = 'fake', []
        self.frames_in = self.aus_out = self.frames_dropped = 0
        FakeEncoder.made.append(self)

    def push(self, *args):
        self.frames_in += 1

    def alive(self):
        return not self.closed

    def close(self):
        self.closed = True


class DecodeLimitTests(unittest.TestCase):
    def test_parse_keeps_only_known_codecs_with_two_positive_ints(self):
        self.assertEqual(TL.decode_limits({'hevc': [2560, 1440], 'h264': (1920, 1080), 'vp9': [1, 1]}),
                         {'hevc': [2560, 1440], 'h264': [1920, 1080]})
        for bad in (None, [], 'x', {}, {'hevc': [0, 1]}, {'hevc': [True, 1]}, {'hevc': [1.5, 2]}, {'hevc': [1, 2, 3]},
                    {'hevc': [99999, 1]}):
            self.assertIsNone(TL.decode_limits(bad), bad)

    def test_fit_either_orientation_and_no_limits_means_native(self):
        self.assertTrue(TL.decodes(None, 'hevc', 3840, 2160))
        self.assertFalse(TL.decodes(ANDROID, 'hevc', 3840, 2160))
        self.assertTrue(TL.decodes(ANDROID, 'h264', 1920, 1080))
        self.assertTrue(TL.decodes(ANDROID, 'hevc', 1440, 2560))
        self.assertFalse(TL.decodes({'h264': [1920, 1080]}, 'hevc', 1280, 720))   # no decoder named for the codec


class MixedStreamTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        FakeEncoder.made.clear()
        original = TL.Encoder
        TL.Encoder = FakeEncoder
        self.addCleanup(setattr, TL, 'Encoder', original)
        self.pl = Pipeline()
        self.link = TL.TabletLink(self.pl, port=0, host='127.0.0.1', folder=tmp.name, ffmpeg='ffmpeg',
                                  video='passthrough', log=lambda *a: None)
        self.src = Src()
        self.link.relay_for(self.src)
        self.pl.src = self.src

    def client(self, decode=None):
        a, b = socket.socketpair()
        self.addCleanup(b.close)
        c = TL.Client(self.link, a, ('local', 0))
        self.addCleanup(c.close)
        c.device, c.decode = {'name': 'tablet', 'device': 'test'}, decode
        self.link.clients.append(c)
        self.link.on_auth(c)
        return c

    def welcome(self, c):
        with c.lock:
            return [json.loads(x) for x in c.ctl if json.loads(x).get('t') == 'welcome'][-1]

    def payloads(self, c):
        with c.lock:
            return [bytes(x[TL.VHDR.size:]) for x in c.vid]

    def test_capped_client_gets_encoded_stream_and_others_keep_the_camera_stream(self):
        ipad, tab = self.client(), self.client(ANDROID)
        self.assertEqual({k: self.welcome(ipad)['video'][k] for k in ('codec', 'w', 'h', 'passthrough')},
                         dict(codec='hevc', w=3840, h=2160, passthrough=True))
        self.assertEqual({k: self.welcome(tab)['video'][k] for k in ('codec', 'w', 'h', 'passthrough')},
                         dict(codec='h264', w=1920, h=1080, passthrough=False))
        self.assertEqual(len(FakeEncoder.made), 1)
        self.assertEqual(FakeEncoder.made[0].size, (1920, 1080))
        self.link._on_au(1, 100, True, b'camera-key')
        FakeEncoder.made[0].on_au(1, 100, True, b'encoded-key')
        self.assertEqual(self.payloads(ipad), [b'camera-key'])
        self.assertEqual(self.payloads(tab), [b'encoded-key'])

    def test_encoder_runs_only_while_a_capped_client_wants_video(self):
        self.client()
        self.assertEqual(FakeEncoder.made, [])
        tab = self.client(ANDROID)
        first = FakeEncoder.made[0]
        self.link.command(tab, {'t': 'cmd', 'id': 1, 'op': 'video', 'args': {'on': False}})    # to the background
        self.assertTrue(first.closed)
        self.link.command(tab, {'t': 'cmd', 'id': 2, 'op': 'video', 'args': {'on': True}})     # back
        self.assertEqual(len(FakeEncoder.made), 2)
        tab.close('gone')
        self.assertTrue(FakeEncoder.made[1].closed)

    def test_reset_sends_each_client_its_own_welcome(self):
        ipad, tab = self.client(), self.client(ANDROID)
        self.link.reset_stream({'seq': 0, 'stacks': [], 'instances': []})
        self.assertTrue(self.welcome(ipad)['video']['passthrough'])
        self.assertFalse(self.welcome(tab)['video']['passthrough'])

    def test_host_without_an_encoder_keeps_the_camera_stream_for_everyone(self):
        self.link.ffmpeg, self.link.gst_encode = None, False
        tab = self.client(ANDROID)
        self.assertTrue(self.welcome(tab)['video']['passthrough'])
        self.link._on_au(1, 100, True, b'camera-key')
        self.assertEqual(self.payloads(tab), [b'camera-key'])
        self.assertEqual(FakeEncoder.made, [])

    def test_encode_mode_is_unchanged(self):
        self.link.relay, self.link.relay_src = None, None                              # a file source: everyone encoded
        ipad, tab = self.client(), self.client(ANDROID)
        FakeEncoder.made[0].on_au(1, 100, True, b'encoded-key')
        self.assertEqual(self.payloads(ipad), [b'encoded-key'])
        self.assertEqual(self.payloads(tab), [b'encoded-key'])


if __name__ == '__main__':
    unittest.main()
