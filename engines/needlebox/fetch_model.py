"""Install the immutable v1.35 product, from a local archive or the private mirror."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
import tempfile
import urllib.request

from .server import MANIFEST, ROOT, verify_product


def install(archive, dest):
    archive, dest = Path(archive), Path(dest)
    with archive.open('rb') as source:
        digest = hashlib.file_digest(source, 'sha256').hexdigest()
    if digest != MANIFEST['archive_sha256']:
        raise ValueError('v1.35 archive SHA256 mismatch')
    if dest.exists():
        verify_product(dest)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.needlebox-', dir=dest.parent) as staging:
        product = Path(staging) / 'product'
        product.mkdir()
        # Copy only the four pinned regular files; never extract paths or links supplied by the tar.
        prefix = 'needlebox-v1.35/product/'
        with tarfile.open(archive, 'r:gz') as bundle:
            for name, spec in MANIFEST['files'].items():
                members = [m for m in bundle.getmembers() if m.name == prefix + name]
                if len(members) != 1 or not members[0].isfile() or members[0].size != spec['size']:
                    raise ValueError(f'invalid v1.35 archive member: {name}')
                target = product / name
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(members[0]) as source, target.open('wb') as out:
                    shutil.copyfileobj(source, out)
        verify_product(product)
        product.rename(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, help='already downloaded needlebox-v1.35.tar.gz')
    parser.add_argument('--url', default=MANIFEST['archive_url'], help='private archive mirror; hash stays pinned')
    parser.add_argument('--dest', type=Path, default=ROOT / 'product')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only or args.dest.exists():
        verify_product(args.dest)
    elif args.archive:
        install(args.archive, args.dest)
    else:
        with tempfile.TemporaryDirectory(prefix='needlebox-download-') as tmp:
            archive = Path(tmp) / 'needlebox-v1.35.tar.gz'
            with urllib.request.urlopen(args.url, timeout=60) as source, archive.open('wb') as out:
                shutil.copyfileobj(source, out)
            install(archive, args.dest)
    print(f'v1.35 product verified: {args.dest.resolve()}')


if __name__ == '__main__':
    main()
