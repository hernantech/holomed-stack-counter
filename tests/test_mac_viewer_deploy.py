"""Exercise the deployment script against a fake Qt SDK; no Mac build or network."""
import configparser
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

PACKAGING = Path(__file__).resolve().parents[1] / 'mac/packaging'


class ViewerDeployTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory(prefix='native deploy with spaces ')
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name)
        self.sdk = self.root / 'Qt SDK'
        self.source = self.root / 'built/HoloTablet.app'
        self.viewer = self.root / 'Outer.app/Contents/Helpers/HoloTablet.app'
        self.qml = self.root / 'qml source'
        self.qml.mkdir()
        self.bin = self.root / 'bin'
        self.bin.mkdir()
        ditto = self.bin / 'ditto'
        ditto.write_text('#!' + sys.executable + '\nimport pathlib, shutil, sys\na,b=map(pathlib.Path,sys.argv[1:])\nif a.is_dir(): shutil.copytree(a,b,dirs_exist_ok=True)\nelse: shutil.copy2(a,b)\n')
        ditto.chmod(0o755)
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.defpath)
        for relative in ('MacOS/HoloTablet', 'PlugIns/sqldrivers/libqsqlodbc.dylib'):
            path = self.source / 'Contents' / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('native fixture')
        for relative in ('platforms/libqcocoa.dylib', 'platforms/libqoffscreen.dylib',
                         'tls/libqsecuretransportbackend.dylib', 'sqldrivers/libqsqlpsql.dylib'):
            path = self.sdk / 'plugins' / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(relative)
        deploy = self.sdk / 'bin/macdeployqt'
        deploy.parent.mkdir(parents=True)
        deploy.write_text('#!' + sys.executable + '''
import json, pathlib, sys
app=pathlib.Path(sys.argv[1]); args=sys.argv[2:]
(app/'deploy-arguments.json').write_text(json.dumps(args))
if '-no-plugins' not in args:
    sql=app/'Contents/PlugIns/sqldrivers/libqsqlpsql.dylib'
    sql.parent.mkdir(parents=True,exist_ok=True); sql.write_text('missing external libpq')
for relative in ('QtQuick/qmldir', 'QtQuick/libqtquick2plugin.dylib', 'QtQuick/Controls/Basic/qmldir'):
    path=app/'Contents/Resources/qml'/relative
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text('qml import fixture')
''')
        deploy.chmod(0o755)

    def test_deploy_preserves_qml_and_needed_plugins_without_sql_or_stale_files(self):
        script = PACKAGING / 'deploy_viewer.sh'
        self.assertTrue(script.is_file(), 'native viewer deployment script is missing')
        stale = self.viewer / 'Contents/PlugIns/sqldrivers/libqsqlmimer.dylib'
        stale.parent.mkdir(parents=True)
        stale.write_text('stale deployment')
        for attempt in range(2):
            run = subprocess.run(['/bin/bash', str(script), str(self.sdk), str(self.source), str(self.viewer), str(self.qml)],
                                 env=self.env, text=True, capture_output=True, timeout=5)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertFalse((self.viewer / 'Contents/PlugIns/sqldrivers').exists())
            plugins = sorted(str(p.relative_to(self.viewer / 'Contents/PlugIns')) for p in (self.viewer / 'Contents/PlugIns').rglob('*.dylib'))
            self.assertEqual(plugins, ['platforms/libqcocoa.dylib', 'platforms/libqoffscreen.dylib', 'tls/libqsecuretransportbackend.dylib'])
            args = json.loads((self.viewer / 'deploy-arguments.json').read_text())
            self.assertIn('-no-plugins', args)
            self.assertIn('-qmldir=' + str(self.qml), args)
            for plugin in plugins:
                self.assertIn('-executable=' + str(self.viewer / 'Contents/PlugIns' / plugin), args)
            self.assertTrue((self.viewer / 'Contents/Resources/qml/QtQuick/libqtquick2plugin.dylib').is_file())
            config = configparser.ConfigParser()
            config.read(self.viewer / 'Contents/Resources/qt.conf')
            self.assertEqual(config['Paths']['Plugins'], 'PlugIns')
            self.assertEqual(config['Paths']['QmlImports'], 'Resources/qml')
            # A second deployment must delete new stale files, not merge them.
            stale.parent.mkdir(parents=True)
            stale.write_text('stale on rerun')

    def test_apple_tool_path_overrides_conda_without_losing_cmake_or_ninja(self):
        script = PACKAGING / 'apple_tools.sh'
        self.assertTrue(script.is_file(), 'Apple toolchain selection is missing')
        apple = self.root / 'Xcode toolchain/usr/bin'
        apple.mkdir(parents=True)
        (apple / 'otool').write_text('#!/bin/sh\necho apple-otool\n')
        (apple / 'otool').chmod(0o755)
        for tool in ('otool', 'cmake', 'ninja'):
            path = self.bin / tool
            path.write_text('#!/bin/sh\necho conda-or-homebrew-' + tool + '\n')
            path.chmod(0o755)
        xcrun = self.root / 'xcrun'
        xcrun.write_text('#!/bin/sh\nprintf "%s\\n" "$APPLE_OTOOL"\n')
        xcrun.chmod(0o755)
        env = dict(self.env, APPLE_OTOOL=str(apple / 'otool'))
        run = subprocess.run(['/bin/bash', '-c', 'source "$1"; use_apple_tools "$2"; otool; cmake; ninja',
                              'test', str(script), str(xcrun)], env=env, text=True, capture_output=True, timeout=5)
        self.assertEqual(run.returncode, 0, run.stderr)
        self.assertEqual(run.stdout.splitlines(), ['apple-otool', 'conda-or-homebrew-cmake', 'conda-or-homebrew-ninja'])

    def test_missing_apple_toolchain_stops_instead_of_using_conda_otool(self):
        script = PACKAGING / 'apple_tools.sh'
        self.assertTrue(script.is_file(), 'Apple toolchain selection is missing')
        conda = self.bin / 'otool'
        conda.write_text('#!/bin/sh\necho WRONG-CONDA-OTOOL\n')
        conda.chmod(0o755)
        run = subprocess.run(['/bin/bash', '-ec', 'source "$1"; use_apple_tools "$2"; otool',
                              'test', str(script), str(self.root / 'missing-xcrun')],
                             env=self.env, text=True, capture_output=True, timeout=5)
        self.assertNotEqual(run.returncode, 0)
        self.assertIn('Apple xcrun unavailable', run.stderr)
        self.assertNotIn('WRONG-CONDA', run.stdout)
