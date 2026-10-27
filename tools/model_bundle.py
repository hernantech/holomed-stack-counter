#!/usr/bin/env python3
"""Build and install the public runtime model bundle. Python stdlib only.

Build: python tools/model_bundle.py build --version 0.3.0 --url HTTPS_URL
Install: python tools/fetch_models.py --bundle [--dest DATA_ROOT]
Only phase1 + phase2 from models.json ship: no training checkpoints, data or secrets.
"""
import argparse
import contextlib
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import sys
import tarfile
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / 'models-bundle.json'
RECEIPT = '.models-bundle-installed.json'
CHUNK = 4 * 1024 * 1024


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(CHUNK), b''):
            h.update(b)
    return h.hexdigest()


def read_manifest(path=MANIFEST):
    with open(path) as f:
        m = json.load(f)
    if m.get('schema') != 1 or not m.get('files') or m.get('size', 0) <= 0:
        raise ValueError('Invalid model bundle manifest')
    if not m['url'].startswith('https://'):
        raise ValueError('The model bundle requires an HTTPS URL')
    seen = set()
    for entry in m['files']:
        name = entry['path']
        p = PurePosixPath(name)
        if p.is_absolute() or '..' in p.parts or str(p) != name or name in seen or '\\' in name:
            raise ValueError('Unsafe or duplicate model path: ' + name)
        if entry['size'] < 0 or len(entry['sha256']) != 64:
            raise ValueError('Invalid model metadata: ' + name)
        seen.add(name)
    if len(m['sha256']) != 64:
        raise ValueError('Invalid bundle checksum')
    return m


def installed(dest, m=None):
    """Fast startup check against a receipt written only after checksum verification.

    Changed/missing files cause a full verification on the next bootstrap.
    """
    m = m or read_manifest()
    dest = Path(dest)
    try:
        receipt = json.loads((dest / RECEIPT).read_text())
        if receipt['sha256'] != m['sha256']:
            return False
        for entry in m['files']:
            stat = (dest / entry['path']).stat()
            if [stat.st_size, stat.st_mtime_ns] != receipt['files'][entry['path']]:
                return False
        return True
    except (OSError, ValueError, KeyError, TypeError):
        return False


def matches(path, entry):
    return path.is_file() and path.stat().st_size == entry['size'] and digest(path) == entry['sha256']


def write_receipt(dest, m):
    stats = {}
    for entry in m['files']:
        st = (dest / entry['path']).stat()
        stats[entry['path']] = [st.st_size, st.st_mtime_ns]
    tmp = dest / (RECEIPT + '.part')
    tmp.write_text(json.dumps(dict(version=m['version'], sha256=m['sha256'], files=stats), indent=2) + '\n')
    os.replace(tmp, dest / RECEIPT)


@contextlib.contextmanager
def install_lock(dest, log):
    # flock is released even after a crash, so an interrupted first run never leaves a stale lock.
    with open(dest / '.models-bundle.lock', 'a') as f:
        waiting = False
        while True:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not waiting:
                    log('Waiting for another model installation…')
                    waiting = True
                time.sleep(0.5)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def download(m, target, log):
    log('Downloading models from ' + m['url'])
    request = urllib.request.Request(m['url'], headers={'User-Agent': 'HolomedStackCounter/0.3'})
    h, done, last = hashlib.sha256(), 0, 0.0
    with urllib.request.urlopen(request, timeout=60) as response, open(target, 'wb') as f:
        if response.status != 200 or not response.geturl().startswith('https://'):
            raise ValueError('Model download did not return an HTTPS 200 response')
        while True:
            b = response.read(CHUNK)
            if not b:
                break
            done += len(b)
            if done > m['size']:
                raise ValueError('Model download exceeds the expected size')
            f.write(b)
            h.update(b)
            now = time.monotonic()
            if now - last >= 1 or done == m['size']:
                log(f'Downloading: {done / m["size"]:.0%} ({done / 2**20:.0f} / {m["size"] / 2**20:.0f} MB)')
                last = now
    if done != m['size'] or h.hexdigest() != m['sha256']:
        raise ValueError('Model archive checksum or size mismatch; please retry')
    log('Archive checksum verified.')


def unpack(archive, stage, m, log):
    """Extract exactly the pinned regular files; no links, traversal or unexpected members."""
    expected = {e['path']: e for e in m['files']}
    seen = set()
    with tarfile.open(archive, 'r:gz') as tar:
        for member in tar:
            entry = expected.get(member.name)
            if entry is None or member.name in seen or not member.isfile() or member.size != entry['size']:
                raise ValueError('Unexpected model archive member: ' + member.name)
            out = stage / member.name
            out.parent.mkdir(parents=True, exist_ok=True)
            h = hashlib.sha256()
            with tar.extractfile(member) as source, open(out, 'wb') as target:
                for b in iter(lambda: source.read(CHUNK), b''):
                    target.write(b)
                    h.update(b)
            if h.hexdigest() != entry['sha256']:
                raise ValueError('Model checksum mismatch: ' + member.name)
            seen.add(member.name)
            log(f'Unpacking and verifying: {len(seen)}/{len(expected)} files')
    if seen != set(expected):
        raise ValueError('Model archive is missing required files')


def install(dest, manifest=MANIFEST, log=print):
    m = read_manifest(manifest)
    dest = Path(dest).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with install_lock(dest, log):
        # Clean up our own abandoned work after a kill -9, while holding the exclusive lock.
        for abandoned in dest.glob('.models-bundle-work-*'):
            if abandoned.is_dir() and not abandoned.is_symlink():
                shutil.rmtree(abandoned)
        if installed(dest, m):
            log('All runtime models are already installed. No download needed.')
            return
        log('Checking existing runtime models…')
        needed = [e for e in m['files'] if not matches(dest / e['path'], e)]
        if not needed:
            write_receipt(dest, m)
            log('Existing runtime models verified. No download needed.')
            return
        required_space = m['size'] + sum(e['size'] for e in m['files']) + 128 * 2**20
        if shutil.disk_usage(dest).free < required_space:
            raise OSError(f'Model setup needs {required_space / 2**30:.1f} GB of free space in {dest}')
        with tempfile.TemporaryDirectory(prefix='.models-bundle-work-', dir=dest) as td:
            work = Path(td)
            archive, stage = work / 'models.tar.gz', work / 'unpacked'
            stage.mkdir()
            download(m, archive, log)
            unpack(archive, stage, m, log)
            log('Installing verified models…')
            for entry in needed:
                target = dest / entry['path']
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(stage / entry['path'], target)
            log('Removing the downloaded archive and temporary files…')
        # Startup can skip setup only after cleanup has also completed.
        write_receipt(dest, m)
        log('Models ready. Opening the counter…')


def build(source, output, version, url, manifest):
    source, output = Path(source).resolve(), Path(output)
    registry = json.loads((ROOT / 'models.json').read_text())
    entries = []
    for item in registry['items']:
        if item['group'] not in ('phase1', 'phase2'):
            continue
        files = item.get('files') if item.get('kind') == 'dir' else {'': item['sha256']}
        for name, sha in files.items():
            rel = str(PurePosixPath(item['path']) / name)
            p = source / rel
            if digest(p) != sha:
                raise ValueError('Local model differs from models.json: ' + rel)
            entries.append(dict(path=rel, size=p.stat().st_size, sha256=sha))
    entries.sort(key=lambda e: e['path'])
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(output.name + '.part')
    try:
        with open(partial, 'wb') as raw, gzip.GzipFile(filename='', mode='wb', fileobj=raw, compresslevel=1, mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode='w|', format=tarfile.USTAR_FORMAT) as tar:
                for entry in entries:
                    print('Packing ' + entry['path'], flush=True)
                    info = tarfile.TarInfo(entry['path'])
                    info.size, info.mode = entry['size'], 0o644
                    with open(source / entry['path'], 'rb') as f:
                        tar.addfile(info, f)
        os.replace(partial, output)
    finally:
        partial.unlink(missing_ok=True)
    m = dict(schema=1, version=version, url=url, size=output.stat().st_size, sha256=digest(output), files=entries)
    Path(manifest).write_text(json.dumps(m, indent=2) + '\n')
    output.with_name(output.name + '.sha256').write_text(m['sha256'] + '  ' + output.name + '\n')
    print(f'Built {output}: {m["size"] / 2**30:.2f} GB, {len(entries)} files, sha256 {m["sha256"]}', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('command', choices=('build', 'install'))
    ap.add_argument('--source', default=str(ROOT))
    ap.add_argument('--output', default=str(ROOT / 'dist' / 'holomed-models-0.3.0.tar.gz'))
    ap.add_argument('--version', default='0.3.0')
    ap.add_argument('--url')
    ap.add_argument('--manifest', default=str(MANIFEST))
    ap.add_argument('--dest')
    a = ap.parse_args()
    # Quitting the GUI sends SIGTERM to this worker. Let finally remove downloads/staging.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if a.command == 'build':
        if not a.url:
            ap.error('build requires --url')
        build(a.source, a.output, a.version, a.url, a.manifest)
    else:
        if not a.dest:
            ap.error('install requires --dest')
        install(a.dest, a.manifest, log=lambda message: print(message, flush=True))


if __name__ == '__main__':
    main()
