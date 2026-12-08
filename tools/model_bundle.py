#!/usr/bin/env python3
"""Build and install the runtime model bundle. It is team-only: the archive lives in the team's private S3 bucket and
downloads with a team member's AWS key. Python stdlib only.

Install: python3 tools/fetch_models.py --bundle [--dest DATA_ROOT]
  Downloads s3://<HOLOMED_MODELS_BUCKET>/<key in models-bundle.json> with a signed request (tools/s3lite.py). The bucket
  name comes from the site config (tools/site_config.py: the environment, ~/.config/holomed/site.env, or the site.env the
  Mac app build writes). The key: AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, else profile $AWS_PROFILE (default holomed),
  else [default], in ~/.aws/credentials; python3 tools/fetch_models.py --setup-s3 stores one. Then checks the archive's
  sha256, unpacks and checks every model, installs them under DATA_ROOT and writes a receipt.
Build: python3 tools/model_bundle.py build --version 0.4.0 --key releases/0.4.0/ARCHIVE.tar.gz [--region us-west-2]
  Packs the models into dist/ARCHIVE.tar.gz (--output to change) and rewrites models-bundle.json (key, region, size,
  sha256, files). Uploading stays a manual step: upload with the aws CLI using the team key, to that key in the bucket:
    aws s3 cp dist/ARCHIVE.tar.gz "s3://$HOLOMED_MODELS_BUCKET/releases/0.4.0/ARCHIVE.tar.gz"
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
import re
import shutil
import signal
import sys
import tarfile
import tempfile
import time
import urllib.error

import s3lite          # tools/ is on sys.path in every caller (fetch_models.py, the Mac app, the tests, this script)
import site_config

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / 'models-bundle.json'
RECEIPT = '.models-bundle-installed.json'
CHUNK = 4 * 1024 * 1024
REGION = 'us-west-2'
# Every BundleAccessError message contains this sentence; the Mac app's setup screen looks for it to ask for a key.
ACCESS_HINT = 'The models are available to team members with an AWS key'


class BundleAccessError(OSError):
    """No AWS key, or S3 refused the key (HTTP 403 or 404). An OSError, so fetch_models --bundle reports it as a failed setup."""


def aws_profile():
    """The AWS profile the bundle download reads, like fetch_models --profile: $AWS_PROFILE, else holomed."""
    return os.environ.get('AWS_PROFILE') or 'holomed'


def credentials():
    """The AWS key the download would use (s3lite: environment first, then the profile, then [default]), or None."""
    return s3lite.credentials(aws_profile())


def access_error(problem):
    return BundleAccessError(
        f'{problem}. {ACCESS_HINT}: add yours with `python3 tools/fetch_models.py --setup-s3`, or in the packaged app '
        f'`HolomedStackCounter.app/Contents/MacOS/fetch-models --setup-s3` (it is stored as AWS profile [{aws_profile()}])')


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
    key, region = m.get('key'), m.get('region')
    if not isinstance(key, str) or not key or key.startswith('/') or '..' in key.split('/') \
            or not isinstance(region, str) or not re.fullmatch(r'[a-z0-9-]+', region):
        raise ValueError('The model bundle manifest needs an S3 object key and region')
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
    """Signed GET of the archive with the team member's AWS key into target, checking its size and sha256."""
    bucket = site_config.require('HOLOMED_MODELS_BUCKET', 'the S3 bucket of the runtime model bundle')
    bucket = bucket.replace('s3://', '').strip('/')                  # tolerated like fetch_models' HOLOMED_DATA_BUCKET
    cred = credentials()
    if not cred:
        raise access_error(f'No AWS key found (AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY, or profile [{aws_profile()}] '
                           'or [default] in ~/.aws/credentials)')
    log(f'Downloading models from s3://{bucket}/{m["key"]} with the AWS key from {cred["source"]}')
    try:
        response = s3lite.get(bucket, m['region'], m['key'], cred)
    except urllib.error.HTTPError as e:
        if e.code in (403, 404):       # S3 answers 403, not 404, for a missing object the key may not list
            raise access_error(f'S3 refused the AWS key from {cred["source"]} for s3://{bucket}/{m["key"]} '
                               f'(HTTP {e.code})') from None
        raise
    h, done, last = hashlib.sha256(), 0, 0.0
    with response, open(target, 'wb') as f:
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


def build(source, output, version, key, region, manifest):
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
    m = dict(schema=1, version=version, key=key, region=region, size=output.stat().st_size, sha256=digest(output), files=entries)
    Path(manifest).write_text(json.dumps(m, indent=2) + '\n')
    output.with_name(output.name + '.sha256').write_text(m['sha256'] + '  ' + output.name + '\n')
    print(f'Built {output}: {m["size"] / 2**30:.2f} GB, {len(entries)} files, sha256 {m["sha256"]}', flush=True)
    print(f'Upload it with the aws CLI using the team key: aws s3 cp {output} "s3://$HOLOMED_MODELS_BUCKET/{key}"', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('build', 'install'))
    ap.add_argument('--source', default=str(ROOT))
    ap.add_argument('--output', help='the archive to write (default dist/<last part of --key>)')
    ap.add_argument('--version', default='0.3.0')
    ap.add_argument('--key', help='build: the S3 object key the archive will be uploaded to, e.g. releases/0.4.0/ARCHIVE.tar.gz')
    ap.add_argument('--region', default=REGION, help='build: the bucket region (default %(default)s)')
    ap.add_argument('--manifest', default=str(MANIFEST))
    ap.add_argument('--dest')
    a = ap.parse_args()
    # Quitting the GUI sends SIGTERM to this worker. Let finally remove downloads/staging.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if a.command == 'build':
        key = (a.key or '').strip('/')
        if not key or '..' in key.split('/'):
            ap.error('build requires --key, the S3 object key of the archive (e.g. releases/0.4.0/ARCHIVE.tar.gz)')
        output = a.output or str(ROOT / 'dist' / PurePosixPath(key).name)
        build(a.source, output, a.version, key, a.region, a.manifest)
    else:
        if not a.dest:
            ap.error('install requires --dest')
        install(a.dest, a.manifest, log=lambda message: print(message, flush=True))


if __name__ == '__main__':
    main()
