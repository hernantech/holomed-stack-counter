"""Install the immutable v1.35 product, from a local archive or the private mirror.

The mirror's URL is not in the repository: --url, else HOLOMED_NEEDLE_ARCHIVE_URL from the environment, else from the
site config (tools/site_config.py: ~/.config/holomed/site.env) when this runs from a checkout. The archive's SHA256
stays pinned in model.json whatever the URL."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import sys
import tarfile
import tempfile
import urllib.request

from .server import MANIFEST, ROOT, verify_product

URL_KEY = 'HOLOMED_NEEDLE_ARCHIVE_URL'
URL_PURPOSE = 'the URL of the needlebox v1.35 archive (or pass --archive FILE or --url URL)'


def archive_url():
    """The mirror's URL: the environment, else the site config when tools/ is next to this package (a checkout; the
    engine image has no tools/, so there only the environment counts). Exits naming the key when it is unset."""
    url = os.environ.get(URL_KEY, '').strip()
    if url:
        return url
    tools = ROOT.parents[1] / 'tools'
    if (tools / 'site_config.py').is_file():
        if str(tools) not in sys.path:
            sys.path.insert(0, str(tools))
        import site_config
        return site_config.require(URL_KEY, URL_PURPOSE)
    raise SystemExit(f'{URL_KEY} is not set: export {URL_KEY}=https://... (this copy has no tools/site_config.py, so no '
                     f'site.env file is read); it is {URL_PURPOSE}.')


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
    parser.add_argument('--url', help=f'private archive mirror (default: {URL_KEY} from the site config); hash stays pinned')
    parser.add_argument('--dest', type=Path, default=ROOT / 'product')
    parser.add_argument('--verify-only', action='store_true')
    args = parser.parse_args()
    if args.verify_only or args.dest.exists():
        verify_product(args.dest)
    elif args.archive:
        install(args.archive, args.dest)
    else:
        url = args.url or archive_url()
        with tempfile.TemporaryDirectory(prefix='needlebox-download-') as tmp:
            archive = Path(tmp) / 'needlebox-v1.35.tar.gz'
            with urllib.request.urlopen(url, timeout=60) as source, archive.open('wb') as out:
                shutil.copyfileobj(source, out)
            install(archive, args.dest)
    print(f'v1.35 product verified: {args.dest.resolve()}')


if __name__ == '__main__':
    main()
