"""QUICK startup routing checks: no Qt, models, network or app build."""
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / 'mac/gui/launch.py'


def load_launcher():
    spec = importlib.util.spec_from_file_location('mac_launch', SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MacLauncherTests(unittest.TestCase):
    def setUp(self): self.launch = load_launcher()

    def test_import_never_loads_local_or_qt_runtime(self):
        code = '''import builtins, importlib.util, sys
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('qt_app','pipeline','macshim','PySide6','torch','numpy'):
        raise AssertionError('startup imported ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
spec = importlib.util.spec_from_file_location('launch', sys.argv[1])
spec.loader.exec_module(importlib.util.module_from_spec(spec))
'''
        result = subprocess.run([sys.executable, '-c', code, str(SCRIPT)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_routing_preserves_legacy_local_and_remote_arguments(self):
        for args, expected in [([], ('chooser', [])), (['--local'], ('local', [])),
                (['--selftest'], ('local', ['--selftest'])),
                (['--source','file:/a b.mov','--grab','/a b.png','--record'], ('local',['--source','file:/a b.mov','--grab','/a b.png','--record'])),
                (['--connect','host:8770'], ('remote',['--connect','host:8770'])),
                (['--connect=host:8770'], ('remote',['--connect=host:8770'])),
                (['--remote','--snapshot','/a b.png','--after','0.2'], ('remote',['--snapshot','/a b.png','--after','0.2']))]:
            with self.subTest(args=args): self.assertEqual(self.launch.route(args), expected)
        with self.assertRaises(ValueError): self.launch.route(['--local','--remote'])
        with patch.object(self.launch, 'show_chooser', return_value=0) as chooser:
            self.assertEqual(self.launch.main([]), 0)
            chooser.assert_called_once_with()

    def test_explicit_local_strips_dispatch_flag_and_uses_existing_main(self):
        seen = []
        with patch.dict(sys.modules, {'qt_app': SimpleNamespace(main=lambda: seen.append(sys.argv[:]))}), \
             patch.object(self.launch, 'show_chooser', side_effect=AssertionError('unexpected chooser')):
            self.launch.main(['--local','--source','cam102','--record'])
        self.assertEqual(seen[0][1:], ['--source','cam102','--record'])

    def test_remote_exec_resolves_relocated_bundle_and_sanitizes_environment(self):
        with tempfile.TemporaryDirectory(prefix='Mac bundle space ') as folder:
            contents = Path(folder) / 'Moved app.app/Contents'
            script = contents / 'Resources/app/mac/gui/launch.py'
            script.parent.mkdir(parents=True); script.touch()
            executable = contents / 'Helpers/HoloTablet.app/Contents/MacOS/HoloTablet'
            executable.parent.mkdir(parents=True); executable.touch(); executable.chmod(0o755)
            inherited = {'HOME':'/private/user','PATH':'/bin','QT_PLUGIN_PATH':'wrong', 'QT_QPA_PLATFORM_PLUGIN_PATH':'opencv',
                         'QML_IMPORT_PATH':'wrong','QML2_IMPORT_PATH':'wrong','DYLD_LIBRARY_PATH':'wrong',
                         'DYLD_INSERT_LIBRARIES':'wrong','LD_PRELOAD':'wrong','QT_QPA_PLATFORM':'offscreen'}
            with patch.object(self.launch, '__file__', str(script)), patch.dict(os.environ, inherited, clear=True), \
                 patch.object(self.launch.os, 'execve') as execute, \
                 patch.object(self.launch, 'show_chooser', side_effect=AssertionError('unexpected chooser')):
                self.launch.main(['--remote','--snapshot','/a b.png','--settings','/user only/settings'])
            command, args, env = execute.call_args.args
            self.assertEqual(command, str(executable))
            self.assertEqual(args, [str(executable),'--snapshot','/a b.png','--settings','/user only/settings'])
            self.assertEqual(env, {'HOME':'/private/user','PATH':'/bin','QT_QPA_PLATFORM':'offscreen'})

    def test_interactive_local_reentry_uses_real_launcher_or_source_script(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / 'A B.app/Contents/Resources/app/mac/gui/launch.py'
            script.parent.mkdir(parents=True); script.touch()
            with patch.object(self.launch, '__file__', str(script)):
                command = self.launch.local_command(['--source','cam102'])
            self.assertEqual(command, [str(Path(folder) / 'A B.app/Contents/MacOS/HolomedStackCounter'),'--local','--source','cam102'])
        command = self.launch.local_command([])
        self.assertEqual(command, [sys.executable, str(SCRIPT), '--local'])
        self.assertEqual(self.launch.remote_executable(), ROOT / 'build/tablet-mac/HoloTablet.app/Contents/MacOS/HoloTablet')

    def test_missing_or_failed_remote_stays_visible_without_local_fallback(self):
        with tempfile.TemporaryDirectory() as folder, \
             patch.object(self.launch, 'remote_executable', return_value=Path(folder) / 'absent'), \
             patch.object(self.launch.os, 'execve') as execute, \
             patch.object(self.launch, 'show_chooser', return_value=1) as chooser:
            self.assertEqual(self.launch.main(['--remote']), 1)
            self.assertIn('Remote viewer is missing', chooser.call_args.kwargs['error'])
            execute.assert_not_called()
        for error in (FileNotFoundError('viewer helper missing'), OSError('viewer could not start')):
            with self.subTest(error=error), patch.object(self.launch, 'exec_remote', side_effect=error), \
                 patch.object(self.launch, 'show_chooser', return_value=9) as chooser, \
                 patch.object(self.launch, 'run_local', side_effect=AssertionError('unexpected local startup')):
                self.assertEqual(self.launch.main(['--remote','--connect','host:8770']), 9)
                self.assertIn(str(error), chooser.call_args.kwargs['error'])
                self.assertEqual(chooser.call_args.kwargs['remote_args'], ['--connect','host:8770'])

    def test_chooser_qml_is_declarative_and_has_python_wired_buttons(self):
        qml = (ROOT / 'mac/gui/qml/ModeChooser.qml').read_text()
        code = SCRIPT.read_text()
        for name in ('connectRemote','runLocal'):
            self.assertIn('objectName: "' + name + '"', qml)
            self.assertIn("'" + name + "'", code)
        self.assertIn("QObject.connect(button, SIGNAL('clicked()'), callback)", code)
        self.assertIn('text: launcher.error', qml)
        self.assertNotRegex(qml, r'\bon[A-Z]\w*\s*:|\bfunction\s+|=>')
