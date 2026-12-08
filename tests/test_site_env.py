"""The site config outside tools/site_config.py: tools/site_env.sh (the shell side), tools/moved_files.sh, and the two
Python lookups that live elsewhere (mac/gui/sources.agx_host, engines/needlebox/fetch_model.archive_url).
No network and no ssh. HOLOMED_SITE_ENV always points into a temporary folder, so no developer's real
~/.config/holomed/site.env is read; addresses are placeholders."""
import importlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
BASH = shutil.which('bash')
KEYS = ('HOLOMED_THOR', 'HOLOMED_AGX', 'HOLOMED_H100', 'HOLOMED_DEV_REMOTE', 'HOLOMED_DATA_BUCKET',
        'HOLOMED_MODELS_BUCKET', 'HOLOMED_NEEDLE_ARCHIVE_URL', 'AGX')


def fresh_site_config():
    """tools/site_config.py, re-imported so that it reads HOLOMED_SITE_ENV as the test set it (it caches at import)."""
    tools = str(ROOT / 'tools')
    if tools not in sys.path:
        sys.path.insert(0, tools)
    import site_config
    return importlib.reload(site_config)


@unittest.skipUnless(BASH, 'bash is needed')
class SiteEnvShellTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        (self.tmp / 'tools').mkdir()
        shutil.copy(ROOT / 'tools' / 'site_env.sh', self.tmp / 'tools' / 'site_env.sh')
        self.user = self.tmp / 'user.env'
        self.env = {'PATH': os.environ.get('PATH', '/usr/bin:/bin'), 'HOME': str(self.tmp / 'home'),
                    'HOLOMED_SITE_ENV': str(self.user)}

    def bash(self, body, **env):
        script = 'set -euo pipefail\n. tools/site_env.sh\n' + body
        return subprocess.run([BASH, '-c', script], cwd=self.tmp, env=dict(self.env, **env), capture_output=True,
                              text=True)

    def values(self, **env):
        body = ''.join(f'printf "%s=%s\\n" {k} "${{{k}-<unset>}}"\n' for k in KEYS)
        r = self.bash(body, **env)
        self.assertEqual(r.returncode, 0, r.stderr)
        return dict(line.split('=', 1) for line in r.stdout.splitlines())

    def test_lookup_order_and_format(self):
        self.user.write_text('\n'.join([
            '# comment',
            '   # indented comment',
            '',
            'export HOLOMED_THOR=user@thor.example',
            'HOLOMED_AGX = "user@orin.example"',
            "HOLOMED_H100='user@h100.example'",
            'HOLOMED_DEV_REMOTE=$(touch pwned)',
            'not-a-name=x',
            'HOLOMED_DATA_BUCKET=',
            'HOLOMED_NEEDLE_ARCHIVE_URL=https://first.example/a.tar.gz',
            'HOLOMED_NEEDLE_ARCHIVE_URL=https://models.example/needlebox.tar.gz',
        ]) + '\n')
        (self.tmp / 'site.env').write_text('HOLOMED_DATA_BUCKET=root-bucket\nHOLOMED_THOR=user@root.example\n'
                                           'HOLOMED_MODELS_BUCKET=models-bucket')   # no final newline
        got = self.values(HOLOMED_H100='user@env.example')
        self.assertEqual(got['HOLOMED_THOR'], 'user@thor.example')          # user file before <root>/site.env
        self.assertEqual(got['HOLOMED_AGX'], 'user@orin.example')           # blanks and quotes stripped
        self.assertEqual(got['HOLOMED_H100'], 'user@env.example')           # the environment first
        self.assertEqual(got['HOLOMED_DEV_REMOTE'], '$(touch pwned)')       # taken literally, never executed
        self.assertFalse((self.tmp / 'pwned').exists())
        self.assertEqual(got['HOLOMED_DATA_BUCKET'], 'root-bucket')         # empty in the user file = unset
        self.assertEqual(got['HOLOMED_MODELS_BUCKET'], 'models-bucket')
        self.assertEqual(got['HOLOMED_NEEDLE_ARCHIVE_URL'], 'https://models.example/needlebox.tar.gz')   # last line wins
        self.assertEqual(got['AGX'], '<unset>')

    def test_empty_environment_value_is_filled_and_variables_are_exported(self):
        self.user.write_text('HOLOMED_THOR=user@thor.example\n')
        r = self.bash('bash -c \'printf "%s\\n" "$HOLOMED_THOR"\'\n', HOLOMED_THOR='')
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(r.stdout.strip(), 'user@thor.example')

    def test_no_files_set_nothing(self):
        got = self.values()
        self.assertTrue(all(v == '<unset>' for v in got.values()), got)

    def test_site_require(self):
        r = self.bash('site_require HOLOMED_AGX "the ssh target of the Jetson AGX Orin"\necho reached\n')
        self.assertEqual(r.returncode, 1)
        self.assertNotIn('reached', r.stdout)
        self.assertIn('HOLOMED_AGX is not set: add HOLOMED_AGX=user@host to ' + str(self.user), r.stderr)
        self.assertIn('the ssh target of the Jetson AGX Orin', r.stderr)
        self.user.write_text('HOLOMED_AGX=user@orin.example\n')
        r = self.bash('site_require HOLOMED_AGX "the Orin"\necho "reached $HOLOMED_AGX"\n')
        self.assertEqual((r.returncode, r.stdout.strip()), (0, 'reached user@orin.example'), r.stderr)


@unittest.skipUnless(BASH, 'bash is needed')
class MovedFilesTests(unittest.TestCase):
    def run_moved(self, root, *args):
        return subprocess.run([BASH, str(root / 'tools' / 'moved_files.sh'), *args], capture_output=True, text=True)

    def test_lists_match_models_json(self):
        r = self.run_moved(ROOT, 'pool', 'tv')
        self.assertEqual(r.returncode, 0, r.stderr)
        listed = r.stdout.split()
        items = json.loads((ROOT / 'models.json').read_text())['items']
        pool = sorted(i['path'] for i in items if i.get('group') == 'pool')
        tv = [i['path'] for i in items if i.get('id') == 'tv_namer_h219']
        self.assertEqual(len(pool), 17)
        self.assertEqual(sorted(listed[:-1]), pool)
        self.assertEqual(listed[-1:], tv)

    def test_check_names_the_fetch_command(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / 'tools').mkdir()
            shutil.copy(ROOT / 'tools' / 'moved_files.sh', root / 'tools' / 'moved_files.sh')
            r = self.run_moved(root, '--check', 'pool')
            self.assertEqual(r.returncode, 1)
            self.assertEqual(r.stdout, '')
            self.assertIn('python3 tools/fetch_models.py --group pool', r.stderr)
            self.assertNotIn('tv_namer_h219', r.stderr)
            for f in self.run_moved(root, 'pool').stdout.split():
                (root / f).parent.mkdir(parents=True, exist_ok=True)
                (root / f).write_text('{}')
            r = self.run_moved(root, '--check', 'pool')
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(len(r.stdout.split()), 17)
            r = self.run_moved(root, '--check', 'pool', 'tv')
            self.assertEqual(r.returncode, 1)
            self.assertIn('python3 tools/fetch_models.py --only tv_namer_h219', r.stderr)
            self.assertNotIn('--group pool', r.stderr)


class PythonLookupTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        self.user = self.tmp / 'site.env'
        self.addCleanup(fresh_site_config)       # runs after patcher.stop: site_config reads the real environment again
        patcher = mock.patch.dict(os.environ, {'HOLOMED_SITE_ENV': str(self.user)})
        patcher.start()
        self.addCleanup(patcher.stop)
        for key in KEYS:
            os.environ.pop(key, None)

    @unittest.skipUnless(importlib.util.find_spec('cv2') and importlib.util.find_spec('numpy'), 'cv2 and numpy')
    def test_agx_host(self):
        gui = str(ROOT / 'mac' / 'gui')
        if gui not in sys.path:
            sys.path.insert(0, gui)
        import sources
        fresh_site_config()
        with self.assertRaises(RuntimeError) as e:
            sources.agx_host()
        self.assertIn('HOLOMED_AGX is not set', str(e.exception))
        self.user.write_text('HOLOMED_AGX=user@orin.example\n')
        fresh_site_config()
        self.assertEqual(sources.agx_host(), 'user@orin.example')
        os.environ['AGX'] = 'user@other.example'
        self.assertEqual(sources.agx_host(), 'user@other.example')

    @unittest.skipUnless(importlib.util.find_spec('numpy'), 'numpy')
    def test_needle_archive_url(self):
        from engines.needlebox import fetch_model
        fresh_site_config()
        with self.assertRaises(SystemExit) as e:
            fetch_model.archive_url()
        self.assertIn('HOLOMED_NEEDLE_ARCHIVE_URL is not set', str(e.exception))
        self.assertNotIn('archive_url', json.loads((ROOT / 'engines' / 'needlebox' / 'model.json').read_text()))
        self.user.write_text('HOLOMED_NEEDLE_ARCHIVE_URL=https://models.example/needlebox.tar.gz\n')
        fresh_site_config()
        self.assertEqual(fetch_model.archive_url(), 'https://models.example/needlebox.tar.gz')
        os.environ['HOLOMED_NEEDLE_ARCHIVE_URL'] = 'https://other.example/n.tar.gz'
        self.assertEqual(fetch_model.archive_url(), 'https://other.example/n.tar.gz')


if __name__ == '__main__':
    unittest.main()
