"""Client source setup without cameras, SDK, Qt, or cloud model compute."""
import json
import os
from pathlib import Path
import tempfile
import unittest

from offload import protocol


class SourceConfigTests(unittest.TestCase):
    def test_private_atomic_store_round_trip_and_explicit_override(self):
        from offload.source_config import SourceConfigStore, normalize_source, apply_saved_sources
        with tempfile.TemporaryDirectory() as folder:
            store = SourceConfigStore(folder)
            spec = normalize_source(dict(type='rtsp', url='rtsp://alice:secret@camera.test:554/live?token=private'))
            store.save(spec)
            self.assertEqual(os.stat(store.path).st_mode & 0o777, 0o600)
            self.assertEqual(store.load()['url'], spec['url'])
            base = {'realsense': {'configured': False, 'label': 'RealSense'}}
            self.assertEqual(apply_saved_sources(base, folder)['realsense']['url'], spec['url'])
            self.assertFalse(apply_saved_sources(base, folder, {'realsense'})['realsense']['configured'])
            self.assertEqual(list(Path(folder).iterdir()), [store.path])

    def test_validation_rejects_non_camera_uris_unbounded_and_malformed_fields(self):
        from offload.source_config import normalize_source
        for args in [dict(type='file', url='/etc/passwd'), dict(type='rtsp', url='file:///etc/passwd'), dict(type='rtsp', url='RTSP://alice:secret@host/live'),
                     dict(type='rtsp', url='rtsp:///no-host'), dict(type='rtsp', url='rtsp://host:bad/live'),
                     dict(type='rtsp', url='rtsp://host/\nsecret'), dict(type='rtsp', url='rtsp://host/' + 'a'*4096),
                     dict(type='usb', serial='a/b'), dict(type='usb', serial='a'*129),
                     dict(type='usb', width=15), dict(type='usb', height=2162), dict(type='usb', fps=True),
                     dict(type='usb', fps=121), dict(type='usb', command='touch /tmp/no')]:
            with self.subTest(args=repr(args)[:120]), self.assertRaises(ValueError): normalize_source(args)
        self.assertEqual(normalize_source(dict(type='usb', serial='1234', width=640, height=480, fps=15))['url'], 'realsense://1234')

    def test_public_config_and_errors_never_include_credentials_or_url_path(self):
        from offload.source_config import normalize_source, public_source, sanitize_source
        spec = normalize_source(dict(type='rtsp', url='rtsp://alice:s%65cret@camera.test:554/private/live?token=hidden'))
        self.assertEqual(public_source(spec)['endpoint'], 'rtsp://camera.test:554')
        output = json.dumps(sanitize_source({'error': 'failed rtsp://alice:s%65cret@camera.test:554/private/live?token=hidden secret alice hidden', 'label': 'rtsp://other:pass@camera/live'}, spec))
        for secret in ('alice', 'secret', 's%65cret', 'private', 'hidden', 'other', 'pass@'): self.assertNotIn(secret, output)

    def test_credentials_matching_policy_values_do_not_corrupt_public_enums(self):
        from offload.source_config import normalize_source, sanitize_diagnostics
        spec = normalize_source(dict(type='rtsp', url='rtsp://all:realsense@camera/live'))
        state = dict(policy={'mode':'all', 'priority_feed':'realsense'}, error='all realsense login failed')
        sanitized = sanitize_diagnostics(state, spec)
        self.assertEqual(sanitized['policy'], {'mode':'all', 'priority_feed':'realsense'})
        self.assertNotIn('all', sanitized['error'])
        self.assertNotIn('realsense', sanitized['error'])

    def test_corrupt_configuration_fails_with_safe_error(self):
        from offload.source_config import SourceConfigStore
        with tempfile.TemporaryDirectory() as folder:
            store = SourceConfigStore(folder)
            store.path.write_text('{"secret-password": invalid}')
            with self.assertRaisesRegex(ValueError, '^saved source configuration is invalid$'): store.load()

    def test_rtsp_source_sanitizes_logs_and_releases_pipeline_on_thread_error(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from offload.source_config import private_rtsp_source, normalize_source
        messages, states = [], []
        spec = normalize_source(dict(type='rtsp', url='rtsp://alice:secret@camera/live?token=hidden'))
        class GstSource:
            def __init__(self, cam, url):
                self.S = SimpleNamespace(log=lambda *args: messages.extend(args))
                self._pipe = SimpleNamespace(set_state=states.append)
                self.Gst = SimpleNamespace(State=SimpleNamespace(NULL='NULL'))
            def _run(self):
                self.S.log('opening ' + spec['url'])
                raise RuntimeError('login failed: alice secret hidden ' + spec['url'])
        with patch.dict('sys.modules', {'sources_linux': SimpleNamespace(GstCamSource=GstSource)}):
            source = private_rtsp_source('realsense', spec)
            source._guard()
        self.assertEqual(states, ['NULL'])
        self.assertIsNone(source._pipe)
        self.assertEqual(source.status, 'error')
        for secret in ('alice', 'secret', 'hidden', '/live'):
            self.assertNotIn(secret, ' '.join(messages) + source.error)

    def test_worker_command_accepts_source_setup_for_inactive_feed(self):
        message = dict(type='command', id=3, feed_id='realsense', op='configure_source', args={'type':'usb'})
        self.assertEqual(protocol.validate_command(message), message)
