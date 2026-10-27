"""No device required; bounded RealSense lifecycle and CPU H264 smoke."""
import sys
import threading
import time
import unittest
from types import SimpleNamespace
import numpy as np


class FakeSDK:
    stream = SimpleNamespace(color='color')
    format = SimpleNamespace(bgr8='bgr8')

    def __init__(self, fail=False):
        self.fail, self.stopped = fail, False
        self.configured, self.serial = None, None
        self.delivered = 0

    def config(self):
        return SimpleNamespace(enable_device=lambda serial: setattr(self, 'serial', serial),
                               enable_stream=lambda *args: setattr(self, 'configured', args))

    def pipeline(self):
        return self

    def start(self, config):
        if self.fail:
            raise RuntimeError('No device connected')
        profile = SimpleNamespace(width=lambda: self.configured[1], height=lambda: self.configured[2],
                                  fps=lambda: self.configured[4])
        return SimpleNamespace(get_stream=lambda _: SimpleNamespace(as_video_stream_profile=lambda: profile))

    def wait_for_frames(self, timeout_ms):
        if self.delivered >= 3:
            time.sleep(.01)
            raise RuntimeError("Frame didn't arrive")
        self.delivered += 1
        count = self.delivered
        frame = SimpleNamespace(get_data=lambda: np.full((48, 64, 3), 20, np.uint8),
                                get_frame_number=lambda: count, get_timestamp=lambda: count * 100)
        return SimpleNamespace(get_color_frame=lambda: frame)

    def stop(self):
        self.stopped = True


class FakeEncoder:
    encoder = 'fake h264 encoder'
    def __init__(self, w, h, fps, on_au):
        self.args, self.callback, self.closed = (w, h, fps), on_au, False
    def push(self, bgr, seq, pts):
        self.callback(seq, pts, True, b'\x00\x00\x01\x65fake')
    def alive(self):
        return not self.closed
    def close(self):
        self.closed = True


class RealSenseTests(unittest.TestCase):
    def test_fake_color_device_profile_fanout_and_close(self):
        from offload.realsense import RealSenseSource
        sdk = FakeSDK()
        encoders, frames = [], []
        def factory(w, h, fps, on_au):
            encoder = FakeEncoder(w, h, fps, on_au)
            encoders.append(encoder)
            return encoder
        source = RealSenseSource('realsense://123', width=64, height=48, fps=10, sdk=sdk, encoder_factory=factory)
        source.passthrough = SimpleNamespace(restart=lambda n: None, au=lambda seq, au: frames.append((seq, au)))
        source.start()
        try:
            deadline = time.monotonic() + 2
            while len(frames) < 3 and time.monotonic() < deadline:
                time.sleep(.01)
            self.assertEqual([seq for seq, _ in frames], [1, 2, 3])
            self.assertEqual(sdk.serial, '123')
            self.assertEqual(sdk.configured, ('color', 64, 48, 'bgr8', 10))
            self.assertEqual(encoders[0].args, (64, 48, 10))
            self.assertEqual(source.stream['width'], 64)
            self.assertEqual(source.latest()[0].shape, (1080, 1920, 3))
            self.assertEqual(source.ref_of(3)['sensor_frame'], 3)
        finally:
            source.close()
        self.assertTrue(sdk.stopped)
        self.assertTrue(encoders[0].closed)
        self.assertFalse(source.thread.is_alive())

    def test_gateway_selects_configured_usb_adapter(self):
        from offload.edge import EdgeGateway
        from unittest.mock import patch
        worker = SimpleNamespace(set_stream=lambda s: None)
        source = SimpleNamespace(passthrough_codec='h264', stream={'width': 64, 'height': 48}, nominal_fps=10,
                                 start=lambda: None, close=lambda: None)
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            edge = EdgeGateway(worker, folder=folder)
            edge.feeds['realsense'].update(adapter='realsense', configured=True, url='realsense://abc',
                                           width=64, height=48, fps=10, encoder='software')
            with patch('offload.realsense.RealSenseSource', return_value=source) as factory:
                try:
                    edge.set_source('realsense')
                    factory.assert_called_once_with('realsense://abc', width=64, height=48, fps=10, encoder='software')
                    self.assertEqual(edge.descriptor()['width'], 64)
                    self.assertEqual(edge.descriptor()['height'], 48)
                    self.assertEqual(edge.descriptor()['frame'], {'width': 1920, 'height': 1080})
                finally:
                    edge.stop()

    def test_unavailable_device_has_actionable_error(self):
        from offload.realsense import RealSenseSource
        source = RealSenseSource('realsense://', sdk=FakeSDK(fail=True))
        source.passthrough = SimpleNamespace(restart=lambda n: None)
        with self.assertRaisesRegex(RuntimeError, 'RealSense.*1280x720.*device'):
            source.start()
        self.assertEqual(source.status, 'error')
        source.close()

    def test_invalid_uri_and_profiles_rejected_before_sdk_load(self):
        from offload.realsense import RealSenseSource
        for uri in ('rtsp://camera', 'realsense://user:pass@serial', 'realsense://serial/path'):
            with self.assertRaises(ValueError):
                RealSenseSource(uri)
        with self.assertRaises(ValueError):
            RealSenseSource('realsense://', width=63)

    def test_auto_uses_bounded_software_and_rejects_unbounded_native_mode(self):
        from offload.realsense import make_encoder
        from unittest.mock import patch
        native = SimpleNamespace(available=lambda *args: True,
                                 GstEncoder=lambda *args: self.fail('unbounded native appsrc must not be selected'))
        with patch.dict(sys.modules, {'sources_linux': native}):
            encoder = make_encoder(64, 48, 10, lambda *args: None, 'auto')
            try:
                self.assertIn('libx264', encoder.encoder)
            finally:
                encoder.close()
            with self.assertRaisesRegex(RuntimeError, 'bounded'):
                make_encoder(64, 48, 10, lambda *args: None, 'gst')

    def test_software_encoder_preserves_sequence_pts_and_decodes_native_size(self):
        import av
        from offload.realsense import SoftwareEncoder
        got = []
        encoder = SoftwareEncoder(64, 48, 10, lambda *args: got.append(args))
        try:
            for seq in (1, 2, 5):
                encoder.push(np.zeros((48, 64, 3), np.uint8), seq, seq * 1000)
                deadline = time.monotonic() + 2
                while not any(item[0] == seq for item in got) and time.monotonic() < deadline:
                    time.sleep(.01)
            self.assertEqual([x[:2] for x in got], [(1, 1000), (2, 2000), (5, 5000)])
            self.assertTrue(got[-1][2], 'sequence gap forces keyframe')
            decoder = av.CodecContext.create('h264', 'r')
            frames = [f for item in got for f in decoder.decode(av.Packet(item[3]))]
            self.assertEqual(len(frames), 3)
            self.assertEqual((frames[0].width, frames[0].height), (64, 48))
        finally:
            encoder.close()
        self.assertFalse(encoder.thread.is_alive())


if __name__ == '__main__':
    unittest.main()
