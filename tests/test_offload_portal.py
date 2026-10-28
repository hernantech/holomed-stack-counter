import copy
import tempfile
import time
import unittest
from types import SimpleNamespace
import numpy as np


class Worker:
    def __init__(self): self.streams, self.policies, self.published, self.telemetry = {}, [], [], []
    def set_streams(self, streams, policy):
        self.streams = copy.deepcopy(streams); self.policies.append(copy.deepcopy(policy))
    def set_portal_state(self, state): self.telemetry.append(copy.deepcopy(state))
    def publish(self, meta, au): self.published.append((copy.deepcopy(meta), au))


class Source:
    passthrough_codec = 'h264'
    nominal_fps, seq, label, status, error = 20, 0, 'fixture source', 'starting', None
    stream = dict(width=1280, height=720)
    on_frame = None
    def __init__(self): self.closed = False; self.frame = np.zeros((72, 128, 3), np.uint8)
    def start(self): self.status = 'running'; self.passthrough.restart(1); self.emit(); return self
    def emit(self):
        self.seq += 1; self.t = time.monotonic()
        self.passthrough.au(self.seq, b'\0\0\1\x65native')
        if self.on_frame: self.on_frame(self.frame, self.t, self)
    def latest(self): return self.frame, self.seq, self.t
    def ref_of(self, seq): return {'index': seq}
    def close(self): self.closed = True


class Encoder:
    encoder = 'fixture bounded encoder'
    def __init__(self, w, h, fps, callback, bitrate): self.callback = callback; self.closed = False
    def push(self, frame, seq, capture): self.callback(seq, capture, True, b'\0\0\1\x65reduced')
    def alive(self): return not self.closed
    def close(self): self.closed = True


class PortalTests(unittest.TestCase):
    def setUp(self):
        from offload.portal import PortalController
        self.folder = tempfile.TemporaryDirectory(); self.addCleanup(self.folder.cleanup)
        self.worker, self.sources = Worker(), {}
        def factory(feed, spec): self.sources[feed] = Source(); return self.sources[feed]
        config = {f: {'configured': True, 'label': f} for f in ('realsense', 'ptz5x', 'ptz20x')}
        self.portal = PortalController(config, self.worker, folder=self.folder.name,
                                       source_factory=factory, encoder_factory=Encoder)
        self.addCleanup(self.portal.stop)
        self.portal.start(); self.wait_policy('single')

    def wait_policy(self, mode):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            state = self.portal.portal_state()
            if not state['pending'] and state['policy']['mode'] == mode and not state['error']: return state
            for source in list(self.sources.values()):
                if not source.closed: source.emit()
            time.sleep(.01)
        self.fail(str(self.portal.portal_state()))

    def wait_settled(self):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            state = self.portal.portal_state()
            if not state['pending']: return state
            for source in list(self.sources.values()):
                if not source.closed: source.emit()
            time.sleep(.01)
        self.fail(str(self.portal.portal_state()))

    def assert_still_publishing(self, descriptors):
        start = len(self.worker.published)
        # Allow the reduced profile's sampler to accept a post-failure frame.
        time.sleep(.14)
        for fid in descriptors: self.sources[fid].emit()
        emitted = {meta['stream_id']: (meta, au) for meta, au in self.worker.published[start:]}
        self.assertEqual(set(emitted), set(descriptors))
        for fid, descriptor in descriptors.items():
            meta, au = emitted[fid]
            for key in ('session_id', 'config_epoch'): self.assertEqual(meta[key], descriptor[key])
            self.assertIn(b'native' if descriptor['forwarding']['profile'] == 'native' else b'reduced', au)

    def test_prompt_command_targets_only_selected_feed(self):
        feed_id = next(fid for fid, feed in self.portal.gateways.items() if feed.src is not None)
        feed = self.portal.gateways[feed_id]
        feed.settings['mask_model'] = 'sam31'
        feed.cloud = {'models': {'mask': {'prompt_supported': True}}}
        before = feed.config_epoch
        reply = self.portal.command(feed_id, 'sam3_prompt', {'text': '  scissors  '})
        self.assertTrue(reply['pending'])
        self.assertEqual(feed.config_epoch, before + 1)
        self.assertEqual(feed.settings['sam3_prompt'], 'scissors')
        for fid, other in self.portal.gateways.items():
            if fid != feed_id:
                self.assertEqual(other.settings['sam3_prompt'], 'surgical instrument')

    def test_inactive_source_setup_persists_without_changing_policy_or_focus(self):
        before = copy.deepcopy(self.worker.streams)
        policy = copy.deepcopy(self.portal.policy)
        ack = self.portal.command('ptz5x', 'configure_source', dict(feed_id='realsense', type='usb', serial='123', width=640, height=480, fps=15))
        self.assertTrue(ack['pending'])
        state = self.wait_settled()
        self.assertEqual(state['policy'], policy)
        self.assertEqual(self.worker.streams, before)
        self.assertNotIn('realsense', self.sources)
        row = next(row for row in state['feeds'] if row['id'] == 'realsense')
        self.assertEqual(row['source_config']['type'], 'usb')
        self.assertFalse(row['source_config']['pending'])
        self.assertIn('saved', row['source_config']['status'])
        from offload.portal import PortalController
        restarted = PortalController(worker=Worker(), folder=self.folder.name)
        self.addCleanup(restarted.stop)
        self.assertEqual(restarted.config['realsense']['url'], 'realsense://123')

    def test_active_source_reconfiguration_retires_old_identity_only(self):
        self.portal.command('ptz5x', 'portal', {'mode': 'all'})
        self.wait_policy('all')
        old, before = self.sources['realsense'], copy.deepcopy(self.worker.streams)
        created = []
        def factory(fid, spec):
            if fid == 'realsense': self.assertTrue(old.closed)
            source = Source(); self.sources[fid] = source; created.append(fid)
            return source
        self.portal.source_factory = factory
        self.portal.command('ptz5x', 'configure_source', dict(feed_id='realsense', type='rtsp', url='rtsp://user:secret@camera/live'))
        self.wait_policy('all')
        self.assertEqual(created, ['realsense'])
        self.assertNotEqual(before['realsense']['session_id'], self.worker.streams['realsense']['session_id'])
        self.assertEqual(before['ptz5x'], self.worker.streams['ptz5x'])
        self.assertEqual(before['ptz20x'], self.worker.streams['ptz20x'])
        self.assertFalse(self.portal.on_result(dict(stream_id='realsense', session_id=before['realsense']['session_id'], config_epoch=before['realsense']['config_epoch'])))

    def test_source_setup_failures_are_visible_without_credentials_or_false_readiness(self):
        self.portal.command('ptz5x', 'portal', {'mode': 'all'})
        self.wait_policy('all')
        before = copy.deepcopy(self.worker.streams)
        def broken(fid, spec):
            raise RuntimeError('failed ' + spec['url'] + ' secret user')
        self.portal.source_factory = broken
        self.portal.command('ptz5x', 'configure_source', dict(feed_id='realsense', type='rtsp', url='rtsp://user:secret@camera/private'))
        state = self.wait_settled()
        self.assertIn('failed', state['error'])
        import json
        text = json.dumps(state)
        for secret in ('secret', 'user:', '/private'): self.assertNotIn(secret, text)
        self.assertNotIn('realsense', self.worker.streams)
        self.assertEqual(before['ptz5x'], self.worker.streams['ptz5x'])
        row = next(row for row in state['feeds'] if row['id'] == 'realsense')
        self.assertEqual(row['source_config']['status'], 'error')
        self.assertFalse(row['forwarded'])
        with self.assertRaises(ValueError):
            self.portal.command('ptz5x', 'configure_source', dict(feed_id='ptz5x', type='usb'))

    def test_source_setup_close_failure_never_opens_duplicate_session(self):
        self.portal.command('ptz5x', 'portal', {'mode': 'all'})
        self.wait_policy('all')
        old = self.sources['realsense']
        def fail_close(): raise RuntimeError('old source did not stop')
        old.close = fail_close
        attempts = []
        def factory(fid, spec): attempts.append(fid); return Source()
        self.portal.source_factory = factory
        self.portal.command('ptz5x', 'configure_source', dict(type='usb'))
        state = self.wait_settled()
        self.assertIn('did not stop', state['error'])
        self.assertEqual(attempts, [])
        self.assertNotIn('realsense', self.worker.streams)
        old.close = lambda: setattr(old, 'closed', True)
        self.portal.command('ptz5x', 'configure_source', dict(type='usb', serial='replacement'))
        self.wait_policy('all')
        self.assertEqual(attempts, ['realsense'])
        self.assertEqual(self.portal.gateways['realsense'].spec['url'], 'realsense://replacement')

    def test_policy_retry_after_close_failure_opens_saved_replacement_source(self):
        self.portal.command('ptz5x', 'configure_source', dict(type='usb', serial='old'))
        self.wait_policy('single')
        self.portal.command('ptz5x', 'portal', {'mode': 'all'})
        self.wait_policy('all')
        old, before = self.sources['realsense'], copy.deepcopy(self.worker.streams)
        close_attempts, opened = [], []
        def close_once():
            close_attempts.append(True)
            if len(close_attempts) == 1: raise RuntimeError('old capture still stopping')
            old.closed = True
        old.close = close_once
        def factory(fid, spec):
            self.assertTrue(old.closed)
            opened.append(spec['url'])
            self.sources[fid] = Source()
            return self.sources[fid]
        self.portal.source_factory = factory
        self.portal.command('ptz5x', 'configure_source', dict(type='rtsp', url='rtsp://new-camera/live'))
        failed = self.wait_settled()
        self.assertIn('still stopping', failed['error'])
        self.assertEqual(opened, [])
        self.assertNotIn('realsense', self.worker.streams)
        self.portal.command('ptz5x', 'portal', {'mode': 'all'})
        state = self.wait_policy('all')
        self.assertEqual(opened, ['rtsp://new-camera/live'])
        self.assertEqual(len(close_attempts), 2)
        self.assertEqual(self.portal.gateways['realsense'].spec['url'], 'rtsp://new-camera/live')
        row = next(row for row in state['feeds'] if row['id'] == 'realsense')
        self.assertEqual(row['source_config']['type'], 'rtsp')
        self.assertEqual(row['source_config']['endpoint'], 'rtsp://new-camera')
        self.assertEqual(row['source_config']['status'], 'active')
        self.assertEqual(before['ptz5x'], self.worker.streams['ptz5x'])
        self.assertEqual(before['ptz20x'], self.worker.streams['ptz20x'])

    def test_cloud_proxy_setup_targets_inactive_realsense_without_view_switch(self):
        from offload.cloud_portal import CloudPortal
        proxy = CloudPortal(self.portal.command)
        proxy.set_connected(True)
        ack = proxy.command('ptz5x', 'configure_source', dict(feed_id='realsense', type='usb'))
        self.assertTrue(ack['pending'])
        self.wait_policy('single')
        self.assertEqual(set(self.worker.streams), {'ptz5x'})

    def test_three_modes_local_native_and_remote_profiles(self):
        ack = self.portal.command('ptz5x', 'portal', {'mode': 'priority'})
        self.assertTrue(ack['pending'])
        state = self.wait_policy('priority')
        self.assertEqual(set(self.worker.streams), {'realsense', 'ptz5x', 'ptz20x'})
        self.assertEqual(self.worker.streams['realsense']['width'], 852)
        self.assertEqual(self.worker.streams['realsense']['forwarding']['bitrate'], 800000)
        self.assertEqual(self.portal.feeds['realsense'].video_info()['w'], 1280)
        self.assertFalse(self.worker.streams['realsense']['inference_enabled'])
        self.assertTrue(self.worker.streams['ptz5x']['inference_enabled'])
        self.assertTrue(any(meta.get('decode_seq') == 0 and meta['stream_id'] == 'realsense'
                            for meta, _ in self.worker.published))
        self.portal.command('ptz5x', 'portal', {'mode': 'all', 'inference_feeds': []})
        self.wait_policy('all')
        self.assertTrue(all(not d['inference_enabled'] for d in self.worker.streams.values()))
        self.portal.command('ptz5x', 'portal', {'mode': 'single'})
        self.wait_policy('single')
        self.assertEqual(set(self.worker.streams), {'ptz5x'})
        self.assertTrue(self.sources['realsense'].closed)
        self.assertTrue(self.sources['ptz20x'].closed)

    def test_inference_change_only_invalidates_affected_feed(self):
        self.portal.command('ptz5x', 'portal', {'mode': 'priority'})
        self.wait_policy('priority')
        before = copy.deepcopy(self.worker.streams)
        self.portal.command('ptz5x', 'portal', {'inference_feeds': ['ptz5x', 'realsense']})
        self.wait_policy('priority')
        self.assertEqual(before['ptz5x'], self.worker.streams['ptz5x'])
        self.assertEqual(before['ptz20x'], self.worker.streams['ptz20x'])
        self.assertGreater(self.worker.streams['realsense']['config_epoch'], before['realsense']['config_epoch'])

    def test_encoder_failure_never_claims_requested_quality_applied(self):
        old_policy = copy.deepcopy(self.portal.policy)
        old_descriptors = copy.deepcopy(self.worker.streams)
        def broken(*args, **kwargs): raise RuntimeError('fixture encoder unavailable')
        self.portal.encoder_factory = broken
        self.portal.command('ptz5x', 'portal', {'primary_profile': '720p'})
        deadline = time.monotonic() + 2
        while self.portal.portal_state()['pending'] and time.monotonic() < deadline: time.sleep(.01)
        state = self.portal.portal_state()
        self.assertIn('encoder unavailable', state['error'])
        self.assertEqual(state['policy'], old_policy)
        self.assertEqual(state['requested']['primary_profile'], '720p')
        self.assertEqual(self.worker.streams['ptz5x']['forwarding']['profile'], 'native')
        self.assert_still_publishing(old_descriptors)

    def test_later_encoder_failure_preserves_all_previous_paths(self):
        self.portal.command('ptz5x', 'portal', {'mode': 'priority'})
        self.wait_policy('priority')
        old_descriptors = copy.deepcopy(self.worker.streams)
        old_encoders = {fid: self.portal.gateways[fid].rendition.encoder
                        for fid in ('realsense', 'ptz20x')}
        def factory(*args, **kwargs):
            if len(created) == 2: raise RuntimeError('last encoder unavailable')
            encoder = Encoder(*args, **kwargs); created.append(encoder); return encoder
        created = []
        self.portal.encoder_factory = factory
        self.portal.command('ptz5x', 'portal', {'primary_profile': '720p', 'preview_profile': '720p'})
        self.assertIn('last encoder unavailable', self.wait_settled()['error'])
        self.assertEqual(self.worker.streams, old_descriptors)
        self.assert_still_publishing(old_descriptors)
        self.assertTrue(all(not encoder.closed for encoder in old_encoders.values()))
        self.assertTrue(all(encoder.closed for encoder in created))

    def test_failed_addition_then_revert_closes_abandoned_source_and_encoder(self):
        created = []
        def encoder_factory(*args, **kwargs):
            encoder = Encoder(*args, **kwargs); created.append(encoder); return encoder
        def source_factory(fid, spec):
            if fid == 'ptz20x': raise RuntimeError('camera unavailable')
            self.sources[fid] = Source(); return self.sources[fid]
        self.portal.encoder_factory = encoder_factory
        self.portal.source_factory = source_factory
        self.portal.command('ptz5x', 'portal', {'mode': 'priority'})
        self.assertIn('camera unavailable', self.wait_settled()['error'])
        abandoned = self.sources['realsense']
        self.assertTrue(abandoned.closed)
        self.assertTrue(created)
        self.assertTrue(all(encoder.closed for encoder in created))
        self.portal.command('ptz5x', 'portal', {'mode': 'single'})
        self.wait_policy('single')
        self.assertIsNone(self.portal.gateways['realsense'].src)
        self.assertIsNone(self.portal.gateways['realsense'].rendition)
        self.assert_still_publishing(self.worker.streams)

    def test_superseded_preparation_closes_unused_sources_and_encoders(self):
        class WaitingEncoder(Encoder):
            def push(self, *args): pass
        created = []
        def factory(*args, **kwargs):
            encoder = WaitingEncoder(*args, **kwargs); created.append(encoder); return encoder
        self.portal.encoder_factory = factory
        self.portal.command('ptz5x', 'portal', {'mode': 'priority'})
        deadline = time.monotonic() + 2
        while len(created) < 2 and time.monotonic() < deadline: time.sleep(.01)
        self.assertEqual(len(created), 2)
        self.assertTrue(self.portal.portal_state()['pending'])
        self.assert_still_publishing(self.worker.streams)
        abandoned = [self.sources[fid] for fid in ('realsense', 'ptz20x')]
        self.portal.command('ptz5x', 'portal', {'mode': 'single'})
        self.wait_policy('single')
        self.assertTrue(all(source.closed for source in abandoned))
        self.assertTrue(all(encoder.closed for encoder in created))
        self.assertIsNone(self.portal.gateways['realsense'].src)
        self.assertIsNone(self.portal.gateways['ptz20x'].src)

    def test_local_native_video_is_separate_from_reduced_cloud(self):
        local = []
        self.portal.viewer = SimpleNamespace(publish_video=lambda f, *args: local.append((f, args)),
                                              publish_labels=lambda *args: None, reset_feed=lambda *args: None)
        self.portal.command('ptz5x', 'portal', {'mode': 'priority'})
        self.wait_policy('priority')
        time.sleep(.13)
        self.sources['realsense'].emit()
        self.assertTrue(any(f == 'realsense' and b'native' in args[-1] for f, args in local))
        self.assertTrue(any(m['stream_id'] == 'realsense' and b'reduced' in au for m, au in self.worker.published))

    def test_invalid_policy_is_rejected_and_source_failure_visible(self):
        with self.assertRaises(ValueError): self.portal.command('ptz5x', 'portal', {'mode': 'invalid'})
        with self.assertRaises(ValueError): self.portal.command('ptz5x', 'unsupported', {})
        self.sources['ptz5x'].status, self.sources['ptz5x'].error = 'error', 'camera disconnected'
        self.portal.refresh_health()
        state = self.portal.portal_state()
        self.assertIn('ptz5x', state['error'])
        self.assertIn('camera disconnected', state['error'])
        self.assertTrue(self.worker.telemetry)


    def wait_for(self, cond, what):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            if cond(): return
            time.sleep(.01)
        self.fail(what)

    def test_local_reduced_stream_for_capped_viewers_leaves_native_and_uplink(self):
        local = []
        self.portal.viewer = SimpleNamespace(publish_video=lambda f, *a: local.append(('native', f, a[-1])),
                                             publish_reduced_video=lambda f, *a: local.append(('reduced', f, a[-1])),
                                             publish_labels=lambda *a: None, reset_feed=lambda *a: None)
        source, feed = self.sources['ptz5x'], self.portal.feeds['ptz5x']
        source.stream = dict(width=3840, height=2160)
        self.assertEqual({k: feed.reduced_video_info()[k] for k in ('codec', 'w', 'h', 'fps', 'passthrough')},
                         dict(codec='h264', w=1920, h=1080, fps=20, passthrough=False))
        uplinked = len(self.worker.published)
        feed.set_reduced_viewers(1)
        gateway = self.portal.gateways['ptz5x']
        self.wait_for(lambda: gateway.viewer_rendition is not None, 'no local viewer encoder')
        source.emit()
        self.assertIn(('reduced', 'ptz5x', b'\0\0\1\x65reduced'), local)
        self.assertTrue(any(kind == 'native' and b'native' in au for kind, _, au in local))
        self.assertEqual(feed.reduced_since_key()[0][2], True)
        self.assertTrue(all(b'native' in au for _, au in self.worker.published[uplinked:]))   # the uplink stays native
        encoder = gateway.viewer_rendition.encoder
        feed.set_reduced_viewers(0)
        self.wait_for(lambda: gateway.viewer_rendition is None, 'local viewer encoder still running')
        self.assertTrue(encoder.closed)
        self.assertEqual(feed.reduced_since_key(), [])

    def test_local_reduced_encoder_failure_falls_back_to_native(self):
        def failing(*args, **kwargs): raise RuntimeError('no NVENC')
        self.portal.encoder_factory = failing
        self.sources['ptz5x'].stream = dict(width=3840, height=2160)
        feed = self.portal.feeds['ptz5x']
        feed.set_reduced_viewers(1)
        self.wait_for(lambda: self.portal.gateways['ptz5x'].viewer_error, 'encoder failure not recorded')
        self.assertIsNone(feed.reduced_video_info())
        row = next(r for r in self.portal.portal_state()['feeds'] if r['id'] == 'ptz5x')
        self.assertIn('no NVENC', row['local_reduced']['error'])

if __name__ == '__main__': unittest.main()
