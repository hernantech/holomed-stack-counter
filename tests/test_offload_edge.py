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

    def test_reset_drops_labels_already_being_serialized(self):
        import threading
        with tempfile.TemporaryDirectory() as d:
            link = TL.TabletLink(SimpleNamespace(src=None, state=lambda: {}), folder=d,
                                 video='passthrough', log=lambda *a: None)
            c = self.client()
            link.clients = [c]
            entered, release = threading.Event(), threading.Event()
            original = link._labels
            def blocked(r):
                if r.get('uid') == 'old':
                    entered.set()
                    release.wait(2)
                return original(r)
            link._labels = blocked
            link.on_result({'uid': 'old', 'seq': 5, 'stacks': [{'count': 7}]})
            thread = threading.Thread(target=link._json_loop, daemon=True)
            thread.start()
            self.assertTrue(entered.wait(2))
            link.reset_stream({'uid': 'reset', 'seq': 0, 'stacks': [], 'instances': []})
            release.set()
            time.sleep(.05)
            link.stop_ev.set()
            with link.cv:
                link.cv.notify_all()
            thread.join(2)
            labels = [json.loads(b) for b in c.ctl if json.loads(b).get('t') == 'labels']
            self.assertTrue(labels)
            self.assertEqual(labels[-1]['uid'], 'reset')

    def test_cached_gop_replay_cannot_cross_completed_reset(self):
        import threading
        with tempfile.TemporaryDirectory() as d:
            src = SimpleNamespace(passthrough_codec='h264')
            link = TL.TabletLink(SimpleNamespace(src=src), folder=d, video='passthrough', log=lambda *a: None)
            relay = link.relay_for(src)
            relay.au(1, b'\x00\x00\x01\x65OLD-SOURCE')
            entered, release = threading.Event(), threading.Event()
            original = relay.since_key
            def blocked():
                snapshot = original()
                entered.set()
                release.wait(2)
                return snapshot
            relay.since_key = blocked
            c = self.client()
            link.clients = [c]
            thread = threading.Thread(target=link.start_video, args=(c,), daemon=True)
            thread.start()
            self.assertTrue(entered.wait(2))
            link.reset_stream({'seq': 0, 'stacks': [], 'instances': []})
            release.set()
            thread.join(2)
            self.assertFalse(thread.is_alive())
            self.assertEqual(len(c.vid), 0)

    def test_no_encoder_without_source(self):
        with tempfile.TemporaryDirectory() as d:
            link = TL.TabletLink(SimpleNamespace(src=None, state=lambda: {}), folder=d,
                                 video='passthrough', log=lambda *a: None)
            link.clients = [self.client()]
            started = []
            link._start_encoder = lambda: started.append(True)
            link._encoder_need()
            self.assertEqual(started, [])

    def test_unknown_command_error(self):
        link = TL.TabletLink.__new__(TL.TabletLink)
        link.pl = object()
        self.assertFalse(link.command(None, {'op': 'bogus'})['ok'])



class EdgeTests(unittest.TestCase):
    def setUp(self):
        from offload.edge import EdgeGateway
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        class Worker:
            def __init__(self):
                self.streams, self.aus = [], []
            def set_stream(self, stream):
                self.streams.append(stream)
            def publish(self, meta, au):
                self.aus.append((meta, au))
            def status(self):
                return {'connected': False}
        class Viewer:
            def __init__(self):
                self.labels, self.video, self.resets = [], [], []
            def on_result(self, r):
                self.labels.append(r)
            def _on_au(self, *args):
                self.video.append(args)
            def reset_stream(self, r):
                self.resets.append(r)
        self.worker, self.viewer = Worker(), Viewer()
        self.edge = EdgeGateway(self.worker, self.viewer, self.tmp.name, stale_after=.5, result_validator=lambda r: r)
        self.addCleanup(self.edge.stop)
        self.source = SimpleNamespace(passthrough_codec='h264', stream={'width': 320, 'height': 240},
                                      nominal_fps=10, label='test', status='running', error=None,
                                      close=lambda: None, ref_of=lambda n: {'index': n})
        self.edge.attach_source('cam102', self.source)

    def publish(self, seq=1):
        self.edge.fanout.au(seq, b'\x00\x00\x01\x65test')
        return dict(self.worker.aus[-1][0], v=1, frame={'width': 1920, 'height': 1080}, stacks=[], instances=[])

    def test_accept_requires_published_identity_increasing_sequence(self):
        r = self.publish()
        self.assertFalse(self.edge.on_result(dict(r, capture_monotonic_us=r['capture_monotonic_us'] + 1)))
        self.assertTrue(self.edge.on_result(r))
        self.assertFalse(self.edge.on_result(r))
        newer = self.publish(3)
        older = self.publish(2)
        self.assertTrue(self.edge.on_result(newer))
        self.assertFalse(self.edge.on_result(older))
        self.assertEqual(self.edge.state()['result']['seq'], 3)

    def test_config_flush_rejects_old_results_and_waits_for_key(self):
        old = self.publish()
        self.edge.set_power('paused')
        self.assertFalse(self.edge.on_result(old))
        self.edge.fanout.au(2, b'\x00\x00\x01\x41inter')
        self.assertEqual(len(self.worker.aus), 1)
        current = self.publish(3)
        self.assertGreater(current['config_epoch'], old['config_epoch'])
        self.assertTrue(self.edge.on_result(current))

    def sam31_state(self):
        descriptor = self.edge.descriptor()
        self.edge.on_worker_state(dict(
            stream_id=descriptor['stream_id'], session_id=descriptor['session_id'],
            config_epoch=descriptor['config_epoch'], ready=True,
            models={'mask': {'selected': 'sam31', 'active': 'sam31', 'prompt_supported': True,
                             'prompt': self.edge.settings['sam3_prompt']}}))

    def test_tablet_prompt_command_flushes_old_results(self):
        self.edge.settings['mask_model'] = 'sam31'
        self.sam31_state()
        old = self.publish()
        self.assertTrue(self.edge.on_result(old))
        link = TL.TabletLink.__new__(TL.TabletLink)
        link.pl = self.edge
        response = link.command(None, dict(id=4, op='sam3_prompt', args={'text': '  forceps  '}))
        self.assertTrue(response['ok'], response)
        self.assertEqual(self.edge.settings['sam3_prompt'], 'forceps')
        self.assertEqual(self.edge.config_epoch, old['config_epoch'] + 1)
        self.assertIsNone(self.edge.state()['result'])
        self.assertFalse(self.edge.on_result(old))
        self.assertEqual(self.worker.streams[-1]['settings']['sam3_prompt'], 'forceps')
        self.sam31_state()
        self.assertEqual(self.edge.state()['models']['mask']['prompt'], 'forceps')
        before = self.edge.config_epoch
        self.edge.set_sam3_prompt(' forceps ')
        self.assertEqual(self.edge.config_epoch, before)
        self.assertTrue(self.edge.on_result(self.publish(2)))

    def test_prompt_invalid_or_unsupported_does_not_change_settings(self):
        before = self.edge.config_epoch
        with self.assertRaises(ValueError): self.edge.set_sam3_prompt('forceps')
        self.edge.settings['mask_model'] = 'sam31'
        with self.assertRaises(ValueError): self.edge.set_sam3_prompt('forceps')
        self.sam31_state()
        for value in ('', ' ', None, 1, 'x' * 257):
            with self.assertRaises(ValueError): self.edge.set_sam3_prompt(value)
        self.assertEqual(self.edge.config_epoch, before)
        self.assertEqual(self.edge.settings['sam3_prompt'], 'surgical instrument')
        link = TL.TabletLink.__new__(TL.TabletLink)
        link.pl = object()
        reply = link.command(None, dict(id=4, op='sam3_prompt', args={'text': 'forceps'}))
        self.assertFalse(reply['ok'])
        self.assertIn('does not support', reply['error'])

    def test_restart_rotates_session_and_clears_labels(self):
        old = self.publish()
        self.edge.on_result(old)
        self.edge.fanout.restart(2)
        self.assertFalse(self.edge.on_result(old))
        self.assertNotEqual(old['session_id'], self.edge.descriptor()['session_id'])
        self.assertIsNone(self.edge.state()['result'])
        self.assertEqual(self.viewer.resets[-1]['stacks'], [])

    def test_stale_and_disconnect_clear_labels_without_stopping_video(self):
        self.edge.on_result(self.publish())
        self.edge.check_stale(time.monotonic() + 1)
        self.assertIsNone(self.edge.state()['result'])
        self.assertIn('stale', self.edge.state()['runtime']['error'])
        self.edge.on_result(self.publish(2))
        self.edge.on_worker_state({'connected': False})
        self.assertIsNone(self.edge.state()['result'])
        self.publish(3)
        self.assertEqual(len(self.viewer.video), 3)

    def test_provenance_is_bounded_and_nonfinite_rejected(self):
        for seq in range(1030):
            r = self.publish(seq)
        self.assertEqual(len(self.edge.provenance), 1024)
        self.assertFalse(self.edge.on_result(dict(r, invalid=float('nan'))))

    def test_obsolete_worker_state_ignored_and_desired_not_active(self):
        st = self.edge.state()
        self.assertIsNone(st['models']['mask']['active'])
        d = self.edge.descriptor()
        w = dict(stream_id=d['stream_id'], session_id=d['session_id'], config_epoch=d['config_epoch'],
                 ready=False, runtime={}, models={'mask': {'active': 'seg7_432'}}, power={}, toggles={}, error='load failed')
        self.edge.on_worker_state(dict(w, session_id='obsolete'))
        self.assertIsNone(self.edge.state()['models']['mask']['active'])
        self.edge.on_worker_state(w)
        self.assertIn('load failed', self.edge.state()['runtime']['error'])

    def test_disconnect_invalidates_published_results(self):
        old = self.publish()
        self.edge.on_worker_state({'connected': False})
        self.assertFalse(self.edge.on_result(old))
        self.assertNotEqual(old['session_id'], self.edge.session_id)

    def test_config_discards_partial_au_and_cached_gop(self):
        self.publish()
        self.edge.set_power('off')
        self.assertEqual(self.edge.fanout.relay.since_key(), [])

    def test_chunk_invalidation_preserves_absolute_source_sequence(self):
        aud = b'\x00\x00\x01\x09\xf0'
        def frame(number):
            return aud + b'\x00\x00\x01\x65FRAME' + str(number).encode()
        self.edge.fanout.restart(1)
        self.edge.fanout.chunk(frame(1))
        self.edge.set_power('paused')
        self.edge.fanout.chunk(frame(2) + frame(3))
        self.assertEqual(len(self.worker.aus), 1)
        meta, au = self.worker.aus[-1]
        self.assertIn(b'FRAME2', au)
        self.assertEqual(meta['seq'], 2)
        r = dict(self.edge.empty_labels(), **meta)
        self.assertTrue(self.edge.on_result(r))
        self.assertEqual(self.edge.result['ref']['index'], 2)
        self.edge.on_worker_state({'connected': False})
        self.edge.fanout.chunk(frame(4) + frame(5))
        self.assertEqual(self.worker.aus[-1][0]['seq'], 4)
        self.assertIn(b'FRAME4', self.worker.aus[-1][1])

    def test_canonical_cloud_identity_projects_legacy_source_selection(self):
        self.edge.attach_source('ptz5x', self.source)
        self.assertEqual(self.edge.descriptor()['stream_id'], 'ptz5x')
        self.assertEqual(self.edge.state()['source']['kind'], 'cam102')
        self.assertEqual(self.edge.state()['source']['feed_id'], 'ptz5x')
        self.edge.attach_source('ptz20x', self.source)
        self.assertEqual(self.edge.state()['source']['kind'], 'cam129')

    def test_controls_reject_invalid_and_display_toggle_keeps_epoch(self):
        epoch = self.edge.config_epoch
        self.edge.toggle(points=True)
        self.assertEqual(epoch, self.edge.config_epoch)
        for method, value in ((self.edge.set_power, 'bogus'), (self.edge.set_mask_model, 'missing'),
                              (self.edge.set_counter, 'missing'), (self.edge.set_device, 'cpu')):
            with self.assertRaises(ValueError):
                method(value)
        with self.assertRaises(ValueError):
            self.edge.record_config(video=True)

    def test_feed_roster_aliases_and_missing_realsense_source(self):
        self.assertEqual(self.edge.resolve_feed('cam102'), 'ptz5x')
        self.assertEqual(self.edge.resolve_feed('cam129'), 'ptz20x')
        self.assertIn('realsense', self.edge.state()['feeds'])
        with self.assertRaisesRegex(ValueError, 'configure'):
            self.edge.set_source('realsense')

    def test_feed_credentials_not_exposed_in_viewer_state(self):
        self.edge.feeds['realsense'].update(configured=True, adapter='rtsp', url='rtsp://user:secret@camera/live')
        self.assertNotIn('secret', json.dumps(self.edge.state()))

    def test_snapshot_uses_local_frame_and_accepted_labels(self):
        import numpy as np
        self.source.latest = lambda: (np.zeros((1080, 1920, 3), dtype=np.uint8), 1, time.monotonic())
        self.edge.on_result(self.publish())
        snapshot = self.edge.snapshot()
        folder = Path(snapshot['dir'])
        self.assertTrue(all((folder / f).is_file() for f in snapshot['files']))
        meta = json.loads((folder / snapshot['files'][2]).read_text())
        self.assertEqual(meta['result']['seq'], 1)

    def test_recording_raw_and_jsonl_have_frame_identity(self):
        self.edge.record(True)
        r = self.publish()
        self.edge.on_result(r)
        path = Path(self.edge.rec.status()['dir'])
        self.edge.record(False)
        self.assertGreater((path / 'raw.h264').stat().st_size, 0)
        records = [json.loads(x) for x in (path / 'labels.jsonl').read_text().splitlines()]
        self.assertEqual(records[0]['seq'], r['seq'])
        self.assertEqual(records[0]['ref']['index'], r['seq'])
        self.assertTrue((path / 'video.jsonl').is_file())


class WireTests(unittest.TestCase):
    def test_synthetic_two_real_tls_viewers(self):
        from offload.edge import EdgeGateway, SyntheticSource
        class Worker:
            def set_stream(self, stream):
                pass
            def publish(self, meta, au):
                pass
        with tempfile.TemporaryDirectory() as d:
            edge = EdgeGateway(Worker(), folder=d)
            link = TL.TabletLink(edge, host='127.0.0.1', port=0, folder=d + '/viewers',
                                 max_clients=8, video='passthrough', log=lambda *a: None)
            edge.viewer = link
            source = SyntheticSource(1.5)
            edge.attach_source('cam102', source)
            link.start()
            self.addCleanup(link.stop)
            self.addCleanup(edge.stop)
            token = link.trust.pair(link.trust.code, 'test', 'test')
            clients = [TL.Probe('127.0.0.1', link.port, link.trust.fingerprint) for _ in range(2)]
            for client in clients:
                self.addCleanup(client.close)
                client.send({'t': 'hello', 'token': token})
                while True:
                    kind, msg = client.recv(3)
                    if kind == 'json' and msg.get('t') == 'welcome':
                        break
            source.start()
            for client in clients:
                for _ in range(30):
                    kind, msg = client.recv(4)
                    if kind == 'video':
                        self.assertTrue(msg['key'])
                        self.assertTrue(TL.has_key('h264', msg['au']))
                        break
                else:
                    self.fail('no synthetic video on real TLS viewer')
            source.thread.join(4)
            self.assertIsNone(source.error)
            self.assertIsNotNone(source.latest()[0])

if __name__ == '__main__':
    unittest.main()
