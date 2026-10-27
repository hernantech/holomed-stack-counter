"""Model bootstrap failures must never open the app with unverified weights."""
import hashlib
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model_bundle as bundle


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dest = self.root / 'data'
        self.payload = {'models/mask.onnx': b'mask weights', 'counter/model.pth': b'counter weights'}
        self.archive = self.root / 'models.tar.gz'
        self.make_archive()
        self.m = dict(schema=1, version='test', url='https://models.example/release.tar.gz',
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
        class Response(io.BytesIO):
            status = 200
            def geturl(self):
                return 'https://models.example/release.tar.gz'
        for content in [b'truncated', self.archive.read_bytes() + b'oversized']:
            with patch.object(bundle.urllib.request, 'urlopen', return_value=Response(content)):
                with self.assertRaises(ValueError):
                    bundle.download(self.m, self.root / 'download', lambda _: None)
        self.m['sha256'] = '0' * 64
        with patch.object(bundle.urllib.request, 'urlopen', return_value=Response(self.archive.read_bytes())):
            with self.assertRaisesRegex(ValueError, 'checksum'):
                bundle.download(self.m, self.root / 'download', lambda _: None)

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
