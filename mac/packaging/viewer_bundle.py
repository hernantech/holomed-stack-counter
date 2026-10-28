"""Verify the deployed native viewer, without loading Qt or connecting to a server."""
import argparse
import os
from pathlib import Path
import plistlib
import re
import subprocess

REQUIRED_FILES = (
    'MacOS/HoloTablet', 'Resources/qt.conf',
    'Frameworks/QtCore.framework/Versions/A/QtCore',
    'Frameworks/QtQuick.framework/Versions/A/QtQuick',
    'Frameworks/QtNetwork.framework/Versions/A/QtNetwork',
    'PlugIns/platforms/libqcocoa.dylib', 'PlugIns/platforms/libqoffscreen.dylib',
    'PlugIns/tls/libqsecuretransportbackend.dylib',
    'Resources/qml/QtQuick/qmldir', 'Resources/qml/QtQuick/Controls/Basic/qmldir',
    'Resources/qml/QtQuick/Layouts/qmldir', 'Resources/qml/QtQuick/Shapes/qmldir',
)
MACHO = {b'\xcf\xfa\xed\xfe', b'\xce\xfa\xed\xfe', b'\xfe\xed\xfa\xcf', b'\xfe\xed\xfa\xce',
         b'\xca\xfe\xba\xbe', b'\xbe\xba\xfe\xca', b'\xca\xfe\xba\xbf', b'\xbf\xba\xfe\xca'}


def version(value):
    if not re.fullmatch(r'\d+(?:\.\d+){0,2}', value):
        raise ValueError('invalid minimum macOS version: ' + value)
    return tuple(int(p) for p in value.split('.')) + (0,) * (3 - len(value.split('.')))


def output(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT)


def load_info(binary):
    commands = output('otool', '-l', str(binary))
    # Both current LC_BUILD_VERSION and older LC_VERSION_MIN_MACOSX.
    minima = []
    for command in re.split(r'Load command \d+', commands):
        if re.search(r'\bcmd LC_BUILD_VERSION\b', command): field = 'minos'
        elif re.search(r'\bcmd LC_VERSION_MIN_MACOSX\b', command): field = 'version'
        else: continue
        minima += re.findall(r'^\s*' + field + r' (\d+(?:\.\d+){0,2})\s*$', command, re.M)
    rpaths = re.findall(r'^\s*path (.*?) \(offset \d+\)\s*$', commands, re.M)
    return minima, rpaths


def verify(app, prepare=False, outer_minimum=None):
    app = Path(app).resolve()
    contents = app / 'Contents'
    executable = contents / 'MacOS/HoloTablet'
    for relative in REQUIRED_FILES:
        path = contents / relative
        if not path.is_file(): raise ValueError('viewer bundle missing ' + relative)
        if not path.resolve().is_relative_to(app):
            raise ValueError('viewer asset points outside its bundle: ' + relative)
    if not os.access(executable, os.X_OK): raise ValueError('native viewer is not executable')
    plist = contents / 'Info.plist'
    metadata = plistlib.loads(plist.read_bytes())
    minimum = metadata.get('LSMinimumSystemVersion', '0.0')
    version(minimum)
    _, executable_rpaths = load_info(executable)

    def expand(path, loader):
        return Path(path.replace('@executable_path', str(executable.parent)).replace('@loader_path', str(loader.parent)))

    binaries = []
    for path in contents.rglob('*'):
        if not path.is_file() or path.is_symlink(): continue
        with path.open('rb') as stream: magic = stream.read(4)
        if magic in MACHO: binaries.append(path)
    if executable not in binaries: raise ValueError('native viewer is not a Mach-O executable')
    for binary in binaries:
        if 'arm64' not in output('lipo', '-archs', str(binary)).split():
            raise ValueError('viewer binary lacks arm64: ' + str(binary))
        minima, rpaths = load_info(binary)
        if not minima: raise ValueError('missing macOS minimum in ' + str(binary))
        minimum = max([minimum] + minima, key=version)
        for line in output('otool', '-L', str(binary)).splitlines():
            if ' (compatibility version ' not in line: continue
            dependency = line.strip().split(' (compatibility version ', 1)[0]
            if dependency.startswith(('/usr/lib/', '/System/Library/')): continue
            if dependency.startswith('@rpath/'):
                candidates = [expand(p, binary) / dependency[len('@rpath/'):]
                              for p in rpaths]
                candidates += [expand(p, executable) / dependency[len('@rpath/'):]
                               for p in executable_rpaths]
            else:
                candidates = [expand(dependency, binary)]
            if not any(p.is_file() and p.resolve().is_relative_to(app) for p in candidates):
                raise ValueError('unbundled viewer dependency: ' + dependency + ' in ' + str(binary))
    if prepare:
        metadata['LSMinimumSystemVersion'] = minimum
        plist.write_bytes(plistlib.dumps(metadata))
    elif version(metadata.get('LSMinimumSystemVersion', '0.0')) < version(minimum):
        raise ValueError('viewer minimum macOS version is below its native libraries')
    if outer_minimum and version(outer_minimum) < version(minimum):
        raise ValueError('outer minimum macOS version is below its viewer')
    return minimum


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('app', type=Path)
    parser.add_argument('--prepare', action='store_true', help='Set helper minimum macOS version before signing.')
    parser.add_argument('--outer-minimum')
    args = parser.parse_args()
    try: print(verify(args.app, args.prepare, args.outer_minimum))
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, 'viewer bundle: ' + str(exc) + '\n')


if __name__ == '__main__': main()
