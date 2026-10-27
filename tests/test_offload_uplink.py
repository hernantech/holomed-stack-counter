import threading
import time
import unittest
from types import SimpleNamespace
import numpy as np


class UplinkTests(unittest.TestCase):
    def test_sampling_preserves_source_identity_contiguous_decode_ordinals(self):
        from offload.uplink import UplinkRendition
        got, params = [], []
        class Encoder:
            encoder = 'fixture'
            def __init__(self, w, h, fps, callback, bitrate):
                params.append((w, h, fps, bitrate)); self.callback = callback
            def push(self, frame, seq, capture):
                self.callback(seq, capture, True, b'AU')
            def alive(self): return True
            def close(self): pass
        rendition = UplinkRendition('480p', 3840, 2160, 20, lambda *a: got.append(a), encoder_factory=Encoder)
        try:
            for seq in range(1, 41):
                rendition.push(np.zeros((4, 4, 3), np.uint8), seq, seq * 50000)
            self.assertEqual(params, [(852, 480, 8, 800000)])
            self.assertEqual(len(got), 16)
            self.assertTrue(any(b[0] - a[0] > 1 for a, b in zip(got, got[1:])))
            self.assertEqual([row[4] for row in got], list(range(16)))
            self.assertTrue(all(row[1] == row[0] * 50000 for row in got))
            self.assertTrue(rendition.status()['ready'])
        finally: rendition.close()

    def test_tiny_software_rendition_dimensions_and_bitrate(self):
        import av
        from offload.uplink import UplinkRendition
        got = []
        rendition = UplinkRendition('480p', 64, 48, 10, lambda *a: got.append(a), mode='software')
        try:
            for seq in (1, 3, 6):
                rendition.push(np.zeros((48, 64, 3), np.uint8), seq, seq * 100000)
                deadline = time.monotonic() + 2
                while not any(x[0] == seq for x in got) and time.monotonic() < deadline: time.sleep(.01)
            self.assertEqual([x[0] for x in got], [1, 3, 6])
            self.assertEqual([x[4] for x in got], [0, 1, 2])
            self.assertEqual(rendition.status()['bitrate'], 800000)
            decoder = av.CodecContext.create('h264', 'r')
            frames = [f for row in got for f in decoder.decode(av.Packet(row[3]))]
            self.assertEqual((frames[0].width, frames[0].height), (64, 48))
            self.assertFalse(got[1][2], 'intentional source sampling must not force every frame to IDR')
        finally: rendition.close()

    def test_native_feeder_backpressure_is_bounded_and_close_unblocks(self):
        from offload.uplink import BoundedGstEncoder
        blocked, released = threading.Event(), threading.Event()
        class Src:
            def emit(self, op, buffer):
                blocked.set(); released.wait(2); return 'ok'
        class Sink:
            def emit(self, *args): time.sleep(.01); return None
        class Pipe:
            def get_by_name(self, name): return Src() if name == 'src' else Sink()
            def set_state(self, state):
                if state == 'null': released.set()
        pipeline, descriptions = Pipe(), []
        def launch(desc): descriptions.append(desc); return pipeline
        gst = SimpleNamespace(parse_launch=launch, State=SimpleNamespace(PLAYING='playing', NULL='null'),
                              FlowReturn=SimpleNamespace(OK='ok'), MSECOND=1,
                              Buffer=SimpleNamespace(new_wrapped=lambda b: SimpleNamespace(pts=0, dts=0)))
        encoder = BoundedGstEncoder(64, 48, 10, lambda *a: None, bitrate=800000, gst_module=gst)
        try:
            encoder.push(np.zeros((48, 64, 3), np.uint8), 1, 100)
            self.assertTrue(blocked.wait(1))
            for seq in range(2, 100): encoder.push(np.zeros((48, 64, 3), np.uint8), seq, seq * 100)
            self.assertLessEqual(len(encoder.q), 2)
            self.assertIn('block=true', descriptions[0])
            self.assertIn('max-bytes=9216', descriptions[0])
            start = time.monotonic(); encoder.close()
            self.assertLess(time.monotonic() - start, 1)
            self.assertTrue(released.is_set())
            self.assertFalse(any(t.is_alive() for t in encoder.threads))
        finally: encoder.close()


if __name__ == '__main__': unittest.main()
