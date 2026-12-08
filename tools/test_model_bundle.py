"""Model bootstrap failures must never open the app with unverified weights."""
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_bundle as bundle

KEY = 'releases/test/models-test.tar.gz'
CRED_ENV = dict(AWS_ACCESS_KEY_ID='AKIDEXAMPLE', AWS_SECRET_ACCESS_KEY='test-secret')


class Response(io.BytesIO):
    """What s3lite.get returns: a readable HTTPS 200 response."""
    status = 200

    def geturl(self):
        return 'https://test-bucket.s3.us-west-2.amazonaws.com/' + KEY


def http_error(code):
    return urllib.error.HTTPError('https://test-bucket.s3.us-west-2.amazonaws.com/' + KEY, code, 'S3 error', {}, io.BytesIO())


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        # Never use the developer's own site config or AWS key. site_config and s3lite look at the environment first, so the
        # bucket and the key below settle it; the empty files also cover the worker subprocess and any lookup falling through.
        empty = self.root / 'empty'
        empty.write_text('')
        env = patch.dict(os.environ, HOLOMED_MODELS_BUCKET='test-bucket', HOLOMED_SITE_ENV=str(empty),
                         AWS_SHARED_CREDENTIALS_FILE=str(empty), AWS_PROFILE='holomed', **CRED_ENV)
        env.start()
        self.addCleanup(env.stop)
        self.dest = self.root / 'data'
        self.payload = {'models/mask.onnx': b'mask weights', 'counter/model.pth': b'counter weights'}
        self.archive = self.root / 'models.tar.gz'
        self.make_archive()
        self.m = dict(schema=1, version='test', key=KEY, region='us-west-2',
                      size=self.archive.stat().st_size, sha256=bundle.digest(self.archive),
                      files=[dict(path=p, size=len(b), sha256=hashlib.sha256(b).hexdigest()) for p, b in self.payload.items()])
        self.manifest = self.root / 'manifest.json'
        self.save_manifest()

    def save_manifest(self):
        self.manifest.write_text(json.dumps(self.m))

    def make_archive(self, extra=None):
        with tarfile.open(self.archive, 'w:gz') as tar:
            for path, body in self.payload.items():
                info = tarfile.TarInfo(path)
                info.size = len(body)
                tar.addfile(info, io.BytesIO(body))
            if extra is not None:
                tar.addfile(extra, io.BytesIO(b'x') if extra.isreg() else None)

    def fake_download(self, m, target, log):
        target.write_bytes(self.archive.read_bytes())

    def install(self):
        bundle.install(self.dest, self.manifest, log=lambda _: None)

    def assert_clean(self):
        self.assertEqual(list(self.dest.glob('.models-bundle-work-*')), [])

    def test_first_install_cleanup_and_offline_second_run(self):
        with patch.object(bundle, 'download', side_effect=self.fake_download) as download:
            self.install()
            self.assertEqual(download.call_count, 1)
            self.assertTrue(bundle.installed(self.dest, self.m))
            self.install()
            self.assertEqual(download.call_count, 1)
        for p, body in self.payload.items():
            self.assertEqual((self.dest / p).read_bytes(), body)
        self.assert_clean()

    def test_existing_models_adopted_without_download(self):
        for p, body in self.payload.items():
            target = self.dest / p
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(body)
        with patch.object(bundle, 'download', side_effect=AssertionError('unexpected network')):
            self.install()
        self.assertTrue(bundle.installed(self.dest, self.m))

    def test_receipt_is_written_after_cleanup(self):
        original = bundle.write_receipt
        def after_cleanup(dest, manifest):
            self.assertEqual(list(dest.glob('.models-bundle-work-*')), [])
            original(dest, manifest)
        with patch.object(bundle, 'download', side_effect=self.fake_download), \
             patch.object(bundle, 'write_receipt', side_effect=after_cleanup):
            self.install()
        # An interrupted worker's staging folder is cleared even if models are complete.
        abandoned = self.dest / '.models-bundle-work-interrupted'
        abandoned.mkdir()
        (abandoned / 'partial.tar.gz').write_bytes(b'partial')
        self.install()
        self.assert_clean()

    def test_partial_download_removed_and_retry_succeeds(self):
        def broken(m, target, log):
            target.write_bytes(b'partial')
            raise OSError('network disconnected')
        with patch.object(bundle, 'download', side_effect=broken):
            with self.assertRaises(OSError):
                self.install()
        self.assertFalse(bundle.installed(self.dest, self.m))
        self.assert_clean()
        with patch.object(bundle, 'download', side_effect=self.fake_download):
            self.install()
        self.assertTrue(bundle.installed(self.dest, self.m))

    def test_modified_weight_is_repaired(self):
        with patch.object(bundle, 'download', side_effect=self.fake_download):
            self.install()
            (self.dest / 'counter/model.pth').write_bytes(b'damaged')
            self.assertFalse(bundle.installed(self.dest, self.m))
            self.install()
        self.assertEqual((self.dest / 'counter/model.pth').read_bytes(), self.payload['counter/model.pth'])

    def test_model_checksum_failure_leaves_no_receipt(self):
        self.m['files'][0]['sha256'] = '0' * 64
        self.save_manifest()
        with patch.object(bundle, 'download', side_effect=self.fake_download):
            with self.assertRaisesRegex(ValueError, 'Model checksum'):
                self.install()
        self.assertFalse((self.dest / bundle.RECEIPT).exists())
        self.assert_clean()

    def test_unsafe_archive_members_rejected(self):
        for name, kind in [('../escape', tarfile.REGTYPE), ('/absolute', tarfile.REGTYPE),
                           ('models/link', tarfile.SYMTYPE), ('models/hardlink', tarfile.LNKTYPE),
                           ('models/mask.onnx', tarfile.REGTYPE), ('extra', tarfile.REGTYPE)]:
            with self.subTest(name=name):
                info = tarfile.TarInfo(name)
                info.type, info.size, info.linkname = kind, 1 if kind == tarfile.REGTYPE else 0, '/tmp/escape'
                self.make_archive(extra=info)
                self.m.update(size=self.archive.stat().st_size, sha256=bundle.digest(self.archive))
                self.save_manifest()
                with patch.object(bundle, 'download', side_effect=self.fake_download):
                    with self.assertRaisesRegex(ValueError, 'Unexpected model archive member'):
                        self.install()
                self.assert_clean()
        self.assertFalse((self.root / 'escape').exists())

    def test_missing_archive_member_rejected(self):
        self.payload.pop('counter/model.pth')
        self.make_archive()
        with self.assertRaisesRegex(ValueError, 'missing required files'):
            bundle.unpack(self.archive, self.root / 'stage', self.m, lambda _: None)

    def test_archive_download_checks_hash_and_size(self):
        for content in [b'truncated', self.archive.read_bytes() + b'oversized']:
            with patch.object(bundle.s3lite, 'get', return_value=Response(content)):
                with self.assertRaises(ValueError):
                    bundle.download(self.m, self.root / 'download', lambda _: None)
        self.m['sha256'] = '0' * 64
        with patch.object(bundle.s3lite, 'get', return_value=Response(self.archive.read_bytes())):
            with self.assertRaisesRegex(ValueError, 'checksum'):
                bundle.download(self.m, self.root / 'download', lambda _: None)

    def test_download_is_a_signed_get_of_the_manifest_key_in_the_configured_bucket(self):
        with patch.object(bundle.s3lite, 'get', return_value=Response(self.archive.read_bytes())) as get:
            bundle.download(self.m, self.root / 'download', lambda _: None)
        bucket, region, key, cred = get.call_args.args
        self.assertEqual((bucket, region, key), ('test-bucket', 'us-west-2', KEY))
        os.environ['HOLOMED_MODELS_BUCKET'] = 's3://test-bucket/'      # written like fetch_models' data bucket: same object
        with patch.object(bundle.s3lite, 'get', return_value=Response(self.archive.read_bytes())) as get:
            bundle.download(self.m, self.root / 'download', lambda _: None)
        self.assertEqual(get.call_args.args[0], 'test-bucket')
        self.assertEqual((cred['key'], cred['secret']), (CRED_ENV['AWS_ACCESS_KEY_ID'], CRED_ENV['AWS_SECRET_ACCESS_KEY']))
        self.assertEqual((self.root / 'download').read_bytes(), self.archive.read_bytes())

    def test_full_install_through_the_signed_download(self):
        with patch.object(bundle.s3lite, 'get', return_value=Response(self.archive.read_bytes())):
            self.install()
        self.assertTrue(bundle.installed(self.dest, self.m))
        self.assert_clean()

    def test_installed_or_adoptable_bundle_needs_no_bucket_or_key(self):
        # A prefilled data volume (the cloud worker: no AWS key, no HOLOMED_MODELS_BUCKET) must start without either.
        with patch.object(bundle, 'download', side_effect=self.fake_download):
            self.install()
        for name in ('HOLOMED_MODELS_BUCKET', *CRED_ENV):
            os.environ.pop(name)                  # setUp's patch.dict restores them
        guards = [patch.object(bundle.site_config, name, side_effect=AssertionError('bucket looked up'))
                  for name in ('get', 'require')]
        guards += [patch.object(bundle, 'credentials', side_effect=AssertionError('AWS key looked up')),
                   patch.object(bundle.s3lite, 'get', side_effect=AssertionError('unexpected network'))]
        for g in guards:
            g.start()
            self.addCleanup(g.stop)
        lines = []
        bundle.install(self.dest, self.manifest, log=lines.append)          # valid receipt: returns at once
        self.assertIn('All runtime models are already installed. No download needed.', lines)
        (self.dest / bundle.RECEIPT).unlink()                               # files verified again, no download
        lines = []
        bundle.install(self.dest, self.manifest, log=lines.append)
        self.assertIn('Existing runtime models verified. No download needed.', lines)
        self.assertTrue(bundle.installed(self.dest, self.m))

    def test_no_aws_key_asks_for_one_without_downloading(self):
        for name in CRED_ENV:
            os.environ.pop(name)                  # setUp's patch.dict restores them
        with patch.object(bundle.s3lite, 'get', side_effect=AssertionError('unexpected network')):
            with self.assertRaises(bundle.BundleAccessError) as caught:
                self.install()
        message = str(caught.exception)
        self.assertIsInstance(caught.exception, OSError)          # fetch_models --bundle catches OSError
        self.assertIn(bundle.ACCESS_HINT, message)
        self.assertIn('fetch_models.py --setup-s3', message)
        self.assertIn('fetch-models --setup-s3', message)
        self.assertFalse(bundle.installed(self.dest, self.m))
        self.assert_clean()

    def test_refused_key_is_an_access_error_and_other_failures_are_not(self):
        for code in (403, 404):
            with self.subTest(code=code), patch.object(bundle.s3lite, 'get', side_effect=http_error(code)):
                with self.assertRaises(bundle.BundleAccessError) as caught:
                    self.install()
                self.assertIn(bundle.ACCESS_HINT, str(caught.exception))
                self.assertIn(f'HTTP {code}', str(caught.exception))
                self.assert_clean()
        with patch.object(bundle.s3lite, 'get', side_effect=http_error(500)):
            with self.assertRaises(OSError) as caught:
                self.install()
            self.assertNotIsInstance(caught.exception, bundle.BundleAccessError)
        self.assertFalse(bundle.installed(self.dest, self.m))
        self.assert_clean()

    def test_manifest_names_an_s3_key_and_region_not_a_url(self):
        self.assertEqual(bundle.read_manifest(self.manifest)['key'], KEY)
        bundled = bundle.read_manifest()                           # the repository's models-bundle.json
        self.assertNotIn('url', bundled)
        self.assertTrue(bundled['key'].startswith('releases/') and bundled['region'])
        for change in [dict(key=None), dict(region=None), dict(key='/' + KEY), dict(key='releases/../x.tar.gz'),
                       dict(region='us-west-2.evil.example/x')]:
            with self.subTest(change=change):
                m = dict(self.m, **change)
                m = {k: v for k, v in m.items() if v is not None}
                self.manifest.write_text(json.dumps(m))
                with self.assertRaisesRegex(ValueError, 'S3 object key and region'):
                    bundle.read_manifest(self.manifest)
        old = {k: v for k, v in self.m.items() if k not in ('key', 'region')}
        self.manifest.write_text(json.dumps(dict(old, url='https://models.example/release.tar.gz')))
        with self.assertRaisesRegex(ValueError, 'S3 object key and region'):
            bundle.read_manifest(self.manifest)

    def test_cancel_cleans_up_and_releases_lock(self):
        # A real worker killed during a stalled download must release its lock and delete its partial archive.
        code = '''
import pathlib, signal, sys, time
sys.path.insert(0, sys.argv[1])
import model_bundle as b
signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
def download(m, target, log):
    target.write_bytes(b'partial')
    print('ready', flush=True)
    time.sleep(60)
b.download = download
b.install(sys.argv[2], sys.argv[3], log=lambda _: None)
'''
        proc = subprocess.Popen([sys.executable, '-u', '-c', code, str(Path(bundle.__file__).parent),
                                 str(self.dest), str(self.manifest)], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            self.assertEqual(proc.stdout.readline().strip(), b'ready')
            proc.terminate()
            proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 143)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.communicate()
        self.assert_clean()
        with patch.object(bundle, 'download', side_effect=self.fake_download):
            self.install()
        self.assertTrue(bundle.installed(self.dest, self.m))

    def test_low_disk_space_fails_before_download(self):
        with patch.object(bundle.shutil, 'disk_usage', return_value=type('Usage', (), {'free': 0})()), \
             patch.object(bundle, 'download', side_effect=AssertionError('unexpected network')):
            with self.assertRaisesRegex(OSError, 'free space'):
                self.install()


if __name__ == '__main__':
    unittest.main()
