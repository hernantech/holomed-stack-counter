"""Native bundle validation with Mach-O tool output fixtures; no macOS SDK required."""
import importlib.util
import os
from pathlib import Path
import plistlib
import tempfile
import subprocess
import unittest
from unittest.mock import patch

MODULE = Path(__file__).resolve().parents[1] / 'mac/packaging/viewer_bundle.py'


class ViewerBundleTests(unittest.TestCase):
    def setUp(self):
        self.assertTrue(MODULE.is_file(), 'native viewer bundle validator is missing')
        spec = importlib.util.spec_from_file_location('viewer_bundle', MODULE)
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        self.folder = tempfile.TemporaryDirectory(prefix='viewer with spaces ')
        self.addCleanup(self.folder.cleanup)
        self.app = Path(self.folder.name) / 'HoloTablet.app'
        self.contents = self.app / 'Contents'
        for relative in (
                'MacOS/HoloTablet', 'Resources/qt.conf',
                'Frameworks/QtCore.framework/Versions/A/QtCore',
                'Frameworks/QtQuick.framework/Versions/A/QtQuick',
                'Frameworks/QtNetwork.framework/Versions/A/QtNetwork',
                'PlugIns/platforms/libqcocoa.dylib', 'PlugIns/platforms/libqoffscreen.dylib',
                'PlugIns/tls/libqsecuretransportbackend.dylib', 'Resources/qml/QtQuick/qmldir',
                'Resources/qml/QtQuick/Controls/Basic/qmldir', 'Resources/qml/QtQuick/Layouts/qmldir',
                'Resources/qml/QtQuick/Shapes/qmldir'):
            path = self.contents / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fixture')
        self.binary = self.contents / 'MacOS/HoloTablet'
        self.binary.write_bytes(b'\xcf\xfa\xed\xfe' + bytes(100))
        self.binary.chmod(0o755)
        self.plist = self.contents / 'Info.plist'
        self.plist.write_bytes(plistlib.dumps({'LSMinimumSystemVersion':'13.0'}))

    def tool(self, args, **kwargs):
        if args[0] == 'lipo': return 'arm64\n'
        if args[1] == '-L':
            return str(args[-1]) + ':\n\t@rpath/QtCore.framework/Versions/A/QtCore (compatibility version 6.0.0, current version 6.11.0)\n\t/usr/lib/libSystem.B.dylib (compatibility version 1.0.0, current version 1.0.0)\n'
        return 'Load command 0\n cmd LC_BUILD_VERSION\n platform 1\n minos 14.0\n sdk 15.0\n ntools 1\n tool 3\n version 1115.7.3\nLoad command 1\n cmd LC_RPATH\n path @executable_path/../Frameworks (offset 12)\nLoad command 2\n cmd LC_SOURCE_VERSION\n version 9999.0\n'

    def test_prepare_raises_minimum_to_match_native_libraries_then_validates(self):
        with patch('subprocess.check_output', side_effect=self.tool):
            self.assertEqual(self.module.verify(self.app, prepare=True), '14.0')
            self.assertEqual(plistlib.loads(self.plist.read_bytes())['LSMinimumSystemVersion'], '14.0')
            self.assertEqual(self.module.verify(self.app), '14.0')
            with self.assertRaisesRegex(ValueError, 'outer.*minimum'):
                self.module.verify(self.app, outer_minimum='13.0')

    def test_missing_tls_and_unresolved_or_external_dependencies_are_rejected(self):
        with patch('subprocess.check_output', side_effect=self.tool):
            self.module.verify(self.app, prepare=True)
        tls = self.contents / 'PlugIns/tls/libqsecuretransportbackend.dylib'
        tls.unlink()
        with self.assertRaisesRegex(ValueError, 'libqsecuretransportbackend'):
            self.module.verify(self.app)
        tls.write_bytes(b'fixture')
        for dependency in ('/Users/builder/Qt/6.11.0/macos/lib/QtCore', '@rpath/Absent.framework/Absent'):
            def output(args, **kwargs):
                return str(args[-1]) + ':\n\t' + dependency + ' (compatibility version 6.0.0, current version 6.11.0)\n' if args[0] == 'otool' and args[1] == '-L' else self.tool(args)
            with self.subTest(dependency=dependency), patch('subprocess.check_output', side_effect=output):
                with self.assertRaisesRegex(ValueError, 'dependency'):
                    self.module.verify(self.app)

    def test_x86_only_and_framework_symlink_outside_bundle_are_rejected(self):
        def output(args, **kwargs):
            return 'x86_64\n' if args[0] == 'lipo' else self.tool(args)
        with patch('subprocess.check_output', side_effect=output):
            with self.assertRaisesRegex(ValueError, 'arm64'):
                self.module.verify(self.app, prepare=True)
        framework = self.contents / 'Frameworks/QtCore.framework/Versions/A/QtCore'
        framework.unlink()
        outside = Path(self.folder.name) / 'external-framework'
        outside.write_bytes(b'fixture')
        framework.symlink_to(outside)
        with patch('subprocess.check_output', side_effect=self.tool):
            with self.assertRaisesRegex(ValueError, 'outside.*bundle'):
                self.module.verify(self.app, prepare=True)


class PackagingPrerequisiteTests(unittest.TestCase):
    def test_full_build_rejects_missing_sdk_and_shader_tools_before_downloads(self):
        # Exercise the actual shell preflight on Linux; never run native tools.
        with tempfile.TemporaryDirectory(prefix='packaging preflight ') as folder:
            root = Path(folder)
            tools = root / 'tools'
            tools.mkdir()
            for name in ('clang', 'lipo', 'codesign', 'ditto', 'git', 'shasum', 'install_name_tool', 'otool', 'cmake', 'ninja', 'curl', 'tar'):
                path = tools / name
                path.write_text('#!/bin/sh\nexit 99\n')
                path.chmod(0o755)
            uname = tools / 'uname'
            uname.write_text('#!/bin/sh\ncase "$1" in -s) echo Darwin;; -m) echo arm64;; esac\n')
            uname.chmod(0o755)
            xcrun = tools / 'xcrun'
            xcrun.write_text('#!/bin/sh\nprintf "%s\\n" "$TEST_APPLE_OTOOL"\n')
            xcrun.chmod(0o755)
            sdk = root / 'Qt SDK'
            env = dict(os.environ, PATH=str(tools) + os.pathsep + os.defpath, QT_MACOS=str(sdk), XCRUN=str(xcrun), TEST_APPLE_OTOOL=str(tools / 'otool'),
                       BUILD_DIR=str(root / 'build'), CACHE_DIR=str(root / 'cache'), DIST_DIR=str(root / 'dist'))
            script = MODULE.parent / 'build_app.sh'
            result = subprocess.run(['/bin/bash', str(script)], env=env, capture_output=True, text=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('qt-cmake', result.stderr)
            (sdk / 'bin').mkdir(parents=True)
            for name in ('qt-cmake', 'qmake', 'macdeployqt'):
                path = sdk / 'bin' / name
                path.write_text('#!/bin/sh\necho 6.11.0\n')
                path.chmod(0o755)
            result = subprocess.run(['/bin/bash', str(script)], env=env, capture_output=True, text=True, timeout=5)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('ShaderTools missing', result.stderr)
            self.assertFalse((root / 'build').exists())
