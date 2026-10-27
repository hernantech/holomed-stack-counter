"""Quick, model-free edge and viewer contract tests."""
import collections
import importlib
import json
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

GUI = Path(__file__).resolve().parents[1] / 'mac' / 'gui'
sys.path.insert(0, str(GUI))
import tablet_link as TL


class ViewerTests(unittest.TestCase):
    def client(self):
        link = SimpleNamespace(on_close=lambda *a: None, _encoder_need=lambda: None)
        a, b = socket.socketpair()
        c = TL.Client(link, a, ('local', 0))
        c.device = {'name': 'test'}
        self.addCleanup(b.close)
        self.addCleanup(c.close)
        return c

    def test_control_queue_coalesces_and_bounds(self):
        c = self.client()
        for i in range(1000):
            c.send_json({'t': 'state', 'i': i})
        self.assertEqual(len(c.ctl), 1)
        self.assertEqual(json.loads(c.ctl[0])['i'], 999)
        for i in range(1000):
            c.send_json({'t': 'reply', 'id': i})
        self.assertTrue(c.closed)
        self.assertLessEqual(len(c.ctl), c.ctl_max)

    def test_video_byte_bound(self):
        c = self.client()
        c.offer_video(1, 1, True, b'x' * (17 * 1024 * 1024))
        self.assertEqual(len(c.vid), 0)
        self.assertTrue(c.need_key)

    def test_reset_and_two_viewer_fanout(self):
        with tempfile.TemporaryDirectory() as d:
            link = TL.TabletLink(SimpleNamespace(src=None, state=lambda: {}), folder=d,
                                 max_clients=8, video='passthrough', log=lambda *a: None)
            clients = [self.client(), self.client()]
            link.clients = clients
            link._on_au(1, 2, True, b'data')
            self.assertTrue(all(len(c.vid) == 1 for c in clients))
            link.reset_stream({'seq': 0, 'stacks': [], 'instances': []})
            for c in clients:
                self.assertEqual(len(c.vid), 0)
                self.assertTrue(c.need_key)
                messages = [json.loads(b) for b in c.ctl]
                self.assertIn('welcome', [m['t'] for m in messages])
                self.assertEqual(next(m for m in messages if m['t'] == 'labels')['stacks'], [])
            self.assertEqual(link.max_clients, 8)

    def test_unknown_command_error(self):
        link = TL.TabletLink.__new__(TL.TabletLink)
        link.pl = object()
        self.assertFalse(link.command(None, {'op': 'bogus'})['ok'])


if __name__ == '__main__':
    unittest.main()
