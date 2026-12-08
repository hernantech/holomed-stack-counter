#!/usr/bin/env python3
"""site_config.py - the per-machine settings (ssh targets, bucket names, URLs) that are never committed.

A key is looked up in this order; the first non-empty value wins (empty values count as unset):
  1. the process environment;
  2. the user file: $HOLOMED_SITE_ENV if set, else ~/.config/holomed/site.env;
  3. <root>/site.env, <root> being the directory that holds tools/ (the checkout, or the packaged app's resource
     root). It is gitignored; only the Mac app build writes it, with the two bucket keys;
  4. the caller's default.
File format: one KEY=value per line. Blank lines and lines starting with # are ignored, an optional leading
`export ` is stripped, and so is one pair of single or double quotes around the value. Nothing else is
interpreted: no $var expansion, no command substitution.

Keys (see site.env.example):
  HOLOMED_DATA_BUCKET          S3 bucket (no s3://) of the models.json items (tools/fetch_models.py)
  HOLOMED_MODELS_BUCKET        S3 bucket of the runtime model bundle releases
  HOLOMED_DEV_REMOTE           ssh target (user@host) of the team workstation that mirrors the model files
  HOLOMED_THOR                 ssh target of the Jetson AGX Thor, the camera-side box
  HOLOMED_AGX                  ssh target of the Jetson AGX Orin
  HOLOMED_H100                 ssh target of the H100 cloud worker host
  HOLOMED_NEEDLE_ARCHIVE_URL   URL of the needle dataset archive

Python:  import site_config; site_config.get(KEY, default), site_config.require(KEY, purpose), site_config.SITE_ENV
Shell:   python3 tools/site_config.py KEY [KEY ...]   prints KEY=value per key; exits 1, naming the unset keys on
         stderr, if any is unset. (Shell scripts source tools/site_env.sh instead, which reads the same files.)
Python 3.9, stdlib only.
"""
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

_user = os.environ.get('HOLOMED_SITE_ENV', '').strip()
SITE_ENV = Path(_user).expanduser() if _user else Path.home() / '.config' / 'holomed' / 'site.env'
ROOT_SITE_ENV = Path(__file__).resolve().parent.parent / 'site.env'

# What to write after KEY= in the "is not set" message.
_EXAMPLE = {'HOLOMED_DATA_BUCKET': '<bucket name>', 'HOLOMED_MODELS_BUCKET': '<bucket name>',
            'HOLOMED_DEV_REMOTE': 'user@host', 'HOLOMED_THOR': 'user@host', 'HOLOMED_AGX': 'user@host',
            'HOLOMED_H100': 'user@host', 'HOLOMED_NEEDLE_ARCHIVE_URL': 'https://...'}

_files = None  # type: Optional[List[Dict[str, str]]]


def parse(path):
    # type: (Path) -> Dict[str, str]
    """KEY -> value from one site.env file; {} if the file is missing or unreadable."""
    out = {}  # type: Dict[str, str]
    try:
        text = Path(path).read_text(encoding='utf-8')
    except (OSError, UnicodeDecodeError):
        return out
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('export '):
            line = line[len('export '):].lstrip()
        key, sep, value = line.partition('=')
        key, value = key.strip(), value.strip()
        if not sep or not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in '"\'':
            value = value[1:-1]
        out[key] = value
    return out


def _load():
    # type: () -> List[Dict[str, str]]
    """The parsed user file and root file, in lookup order; read once per process."""
    global _files
    if _files is None:
        _files = [parse(SITE_ENV), parse(ROOT_SITE_ENV)]
    return _files


def get(key, default=None):
    # type: (str, Optional[str]) -> Optional[str]
    """The value of key: environment, then the user file, then <root>/site.env, then default."""
    value = os.environ.get(key, '').strip()      # checked on every call: callers may export keys at runtime
    if value:
        return value
    for values in _load():
        if values.get(key):
            return values[key]
    return default


def missing_message(key, purpose=''):
    # type: (str, str) -> str
    """One line naming the key, the user file and what the key is for."""
    msg = f'{key} is not set: add {key}={_EXAMPLE.get(key, "<value>")} to {SITE_ENV} (or export it)'
    return msg + (f'; it is {purpose}.' if purpose else '.')


def require(key, purpose):
    # type: (str, str) -> str
    """Like get(), but exits (SystemExit with a one-line message) when the key is unset."""
    value = get(key)
    if value is None:
        raise SystemExit(missing_message(key, purpose))
    return value


def main(argv):
    # type: (List[str]) -> int
    if not argv or argv[0] in ('-h', '--help'):
        print(__doc__)
        return 0 if argv else 2
    unset = [k for k in argv if get(k) is None]
    for k in argv:
        if k not in unset:
            print(f'{k}={get(k)}')
    if unset:
        print(f"not set: {', '.join(unset)}: add KEY=value lines to {SITE_ENV} (or export them)", file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
