#!/usr/bin/env python3
"""Mac app startup: choose remote viewing or the existing local counter.

This module stays stdlib-only until a mode is selected. Remote viewing never
imports the local pipeline or enters its model setup/download path.
"""
import importlib
import os
from pathlib import Path
import sys


_QT_PATH_OVERRIDES = frozenset(('QT_PLUGIN_PATH', 'QT_QPA_PLATFORM_PLUGIN_PATH', 'QT_QPA_FONTDIR',
                               'QML_IMPORT_PATH', 'QML2_IMPORT_PATH', 'QML_DISK_CACHE_PATH'))


def route(argv):
    args = [a for a in argv if not a.startswith('-psn_')]
    local, remote = '--local' in args, '--remote' in args
    if local and remote: raise ValueError('choose either --local or --remote')
    args = [a for a in args if a not in ('--local', '--remote')]
    if local: return 'local', args
    if remote or any(a == '--connect' or a.startswith('--connect=') for a in args): return 'remote', args
    return ('local', args) if args else ('chooser', [])


def bundle_contents():
    script = Path(__file__).resolve()
    for parent in script.parents:
        if parent.name == 'Contents' and parent.parent.suffix.lower() == '.app':
            try: script.relative_to(parent / 'Resources/app')
            except ValueError: continue
            return parent
    return None


def remote_executable():
    contents = bundle_contents()
    app = contents / 'Helpers/HoloTablet.app' if contents else Path(__file__).resolve().parents[2] / 'build/tablet-mac/HoloTablet.app'
    return app / 'Contents/MacOS/HoloTablet'


def local_command(args=()):
    contents = bundle_contents()
    prefix = [str(contents / 'MacOS/HolomedStackCounter')] if contents else [sys.executable, str(Path(__file__).resolve())]
    return prefix + ['--local'] + list(args)


def remote_environment():
    # Keep HOME/settings and deliberate offscreen selection; only path/injection
    # overrides can cross-wire the separately deployed native Qt runtime.
    return {k: v for k, v in os.environ.items() if k not in _QT_PATH_OVERRIDES and
            not k.startswith('DYLD_') and k not in ('LD_LIBRARY_PATH', 'LD_PRELOAD')}


def exec_remote(args=()):
    executable = remote_executable()
    if not executable.is_file() or not os.access(executable, os.X_OK):
        raise FileNotFoundError('Remote viewer is missing or not executable. Rebuild this app with the bundled viewer: ' + str(executable))
    os.execve(str(executable), [str(executable)] + list(args), remote_environment())


def run_local(args):
    # qt_app.main reads sys.argv; keep its existing parser/behavior unchanged.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    previous = sys.argv
    sys.argv = [str(Path(__file__).resolve().with_name('qt_app.py'))] + list(args)
    try: return importlib.import_module('qt_app').main()
    finally: sys.argv = previous


def show_chooser(error='', remote_args=()):
    # Imported only for the interactive start screen, never on successful remote
    # dispatch or before an explicit/legacy local launch.
    for name in _QT_PATH_OVERRIDES: os.environ.pop(name, None)
    from PySide6.QtCore import QObject, Property, QUrl, SIGNAL, Signal
    from PySide6.QtGui import QGuiApplication
    from PySide6.QtQml import QQmlApplicationEngine
    from PySide6.QtQuickControls2 import QQuickStyle

    class Choices(QObject):
        errorChanged = Signal()

        def __init__(self):
            super().__init__()
            self.message = error

        @Property(str, notify=errorChanged)
        def error(self): return self.message

        def failed(self, exc):
            self.message = 'Could not open the selected mode: ' + str(exc)
            self.errorChanged.emit()

        def remote(self):
            try: exec_remote(remote_args)
            except OSError as exc: self.failed(exc)

        def local(self):
            command = local_command()
            try: os.execv(command[0], command)
            except OSError as exc: self.failed(exc)

    app = QGuiApplication([sys.argv[0]])
    app.setApplicationName('Holomed Stack Counter')
    QQuickStyle.setStyle('Basic')
    choices = Choices()
    engine = QQmlApplicationEngine()
    engine.rootContext().setContextProperty('launcher', choices)
    engine.load(QUrl.fromLocalFile(str(Path(__file__).resolve().parent / 'qml/ModeChooser.qml')))
    if not engine.rootObjects():
        print('Could not open the startup screen.', file=sys.stderr)
        return 1
    root = engine.rootObjects()[0]
    for name, callback in (('connectRemote', choices.remote), ('runLocal', choices.local)):
        button = root.findChild(QObject, name)
        if button is None:
            print('Startup screen control is missing: ' + name, file=sys.stderr)
            return 1
        QObject.connect(button, SIGNAL('clicked()'), callback)
    return app.exec()


def main(argv=None):
    try: mode, args = route(sys.argv[1:] if argv is None else argv)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    if mode == 'local': return run_local(args)
    if mode == 'remote':
        try:
            exec_remote(args)
            return 0
        except OSError as exc:
            return show_chooser(error='Could not open the remote viewer: ' + str(exc), remote_args=args)
    return show_chooser()


if __name__ == '__main__': raise SystemExit(main())
