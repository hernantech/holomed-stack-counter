#!/usr/bin/env python3
"""fetch_models.py - put every weight / model / eval file listed in models.json where the code expects it, and verify it.

Weights are not in git. Each models.json item has a repo-relative `path`, a `sha256` (files) and an ordered list of `sources`:
  {"local": "<abs path>"}       copy from a path on this machine (e.g. ~/work/holomed/rfdetr/...), if it exists
  {"mirror": "<rel path>"}       copy (APFS clone / hardlink when possible) from another checkout given with --mirror DIR
  {"workstation": "<rel path>"}  rsync over ssh from the team workstation (--remote, default HOLOMED_DEV_REMOTE); the path is
                                 relative to the remote login's home directory; a trailing / means a directory
  {"s3": "<key>"}                the data bucket (HOLOMED_DATA_BUCKET): the aws CLI if installed (handles SSO), else
                                 tools/s3lite.py (stdlib) with an org key from env vars or ~/.aws/credentials [--profile]
                                 (default $AWS_PROFILE, else holomed)
  {"s3-tar": "<key>", "member": "<dir in tar>"}   download a tar once, extract one directory
  {"s3-files": "<prefix/>"}      a directory item: download each name in the item's "files" {name: sha256} from the prefix
  {"hf": "<repo id>"}            Hugging Face save_pretrained (bert-base-uncased for CoLSR; needs transformers)
  {"export": "<item id>"}        build an ONNX from another item's .pth (top_model_serving/scripts/export_onnx.py, needs
                                 the segcls-serve env: --export-python)
Usage:
  python tools/fetch_models.py                       # groups phase1 + phase2 + pool (what the apps need), sources in auto order
  python tools/fetch_models.py --group eval          # the real_v2 eval frames, labels and reference scores, serving smoke results
  python tools/fetch_models.py --group pool          # the pool v1 counter's PCA, token metadata and head configs (small)
  python tools/fetch_models.py --only tv_namer_h219  # the TrayVision part namer (group engines);  --group all = everything
  python tools/fetch_models.py --only seg7_432,colsr_released
  python tools/fetch_models.py --list                # what is present / missing / wrong, no transfers
  python tools/fetch_models.py --source s3           # force one source kind (mirror | workstation | s3 | hf | export)
  python tools/fetch_models.py --dest DIR            # fetch into another root (default: $HOLOMED_ROOT, else this checkout)
  python tools/fetch_models.py --group app           # only what the Qt app needs: seg7_432 + phase2 + pool (~1.7 GB;
                                                     # the packaged app ships pool itself, so there app = seg7_432 + phase2)
  python tools/fetch_models.py --bundle              # all runtime models from the release bundle (needs a team AWS key; see --setup-s3)
S3 with your own org AWS key (no aws CLI or boto3 needed):
  python tools/fetch_models.py --setup-s3            # paste your access key once -> ~/.aws/credentials [holomed] (chmod 600)
  python tools/fetch_models.py --check-s3            # which S3 objects your key can read (HEAD only, nothing downloaded)
  python tools/fetch_models.py --source s3           # fetch only from S3 objects (bert-base-uncased: --source s3-files)
  python tools/fetch_models.py --print-iam-policy    # the read-only IAM policy an admin attaches to org users
Inside the packaged app (HolomedStackCounter.app/Contents/MacOS/fetch-models) the defaults are --bundle and
--dest ~/Library/Application Support/HolomedStackCounter (or $HOLOMED_ROOT), the app's data root.
Machine-specific values come from the site config (tools/site_config.py: the environment, then
~/.config/holomed/site.env, then <root>/site.env): HOLOMED_DATA_BUCKET for the S3 sources (needed only when one is
used) and HOLOMED_DEV_REMOTE for the workstation source (skipped when unset).
Stdlib only. Never overwrites a file whose sha256 already matches; a mismatching file is moved aside to <name>.bad.
"""
import argparse, configparser, getpass, hashlib, json, os, shutil, signal, subprocess, sys, tarfile, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s3lite  # noqa: E402
import model_bundle  # noqa: E402
import site_config  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST = os.path.join(ROOT, 'models.json')
ORDER = ('local', 'mirror', 'workstation', 's3', 's3-tar', 's3-files', 'hf', 'export')
BUNDLED = os.path.isfile(os.path.join(ROOT, 'BUNDLE.json'))   # running from inside the packaged app (mac/packaging)
APP_MASK = 'seg7_432'                                          # group "app" = the default mask model + phase2 + pool
# The packaged app ships the pool files in its code root, not the data root: its "app" set (also its default) leaves
# them out, so --list there does not report them missing.
APP_GROUPS = ('phase2',) if BUNDLED else ('phase2', 'pool')
DEFAULT_GROUPS = ['phase1', 'phase2', 'pool']                  # what the live apps need


def default_dest():
    """$HOLOMED_ROOT, else the packaged app's Application Support folder, else this checkout (== mac/macshim.data_root)."""
    r = os.environ.get('HOLOMED_ROOT', '').strip()
    if r:
        return os.path.abspath(os.path.expanduser(r))
    return os.path.expanduser('~/Library/Application Support/HolomedStackCounter') if BUNDLED else ROOT


def in_groups(it, groups):
    return ('all' in groups or it['group'] in groups
            or ('app' in groups and (it['group'] in APP_GROUPS or it['id'] == APP_MASK)))


def human(n):
    """A byte count for messages: MB for weights, KB or B for the small eval / pool / config files."""
    return f'{n / 2**20:.0f} MB' if n >= 2**20 else f'{n / 2**10:.0f} KB' if n >= 2**10 else f'{n} B'


def sha256(p, buf=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(buf), b''):
            h.update(b)
    return h.hexdigest()


def status(it, dest):
    p = os.path.join(dest, it['path'])
    if it.get('kind') == 'dir' and it.get('files'):           # per-file sha256 (e.g. bert-base-uncased)
        if os.path.isfile(os.path.join(p, '.from_hf')):         # Hugging Face fallback: same model, not byte-identical
            return 'ok', 'from Hugging Face (not sha256-checked)'
        have = [f for f in it['files'] if os.path.isfile(os.path.join(p, f))]
        if not have:
            return 'missing', ''
        bad = [f for f in have if sha256(os.path.join(p, f)) != it['files'][f]]
        if bad:
            return 'bad', f"sha256 mismatch: {', '.join(bad)}"
        return ('ok', f'{len(have)} files') if len(have) == len(it['files']) else ('partial', f"{len(have)}/{len(it['files'])} files")
    if it.get('kind') == 'dir':
        n = sum(len(fs) for _, _, fs in os.walk(p)) if os.path.isdir(p) else 0
        want = it.get('min_files', 1)
        return ('ok' if n >= want else 'missing' if n == 0 else 'partial'), f'{n} files'
    if not os.path.exists(p):
        return 'missing', ''
    if it.get('sha256') and sha256(p) != it['sha256']:
        if any('export' in s for s in it['sources']):
            return 'ok', 'regenerated by export (sha256 differs from the reference export)'
        return 'bad', 'sha256 mismatch'
    return 'ok', human(os.path.getsize(p))


def run(cmd, **kw):
    print('  $', ' '.join(cmd), flush=True)
    return subprocess.run(cmd, **kw).returncode == 0


def bucket_region(M):
    """The data bucket (HOLOMED_DATA_BUCKET in the site config) and the manifest's region.
    Called only when an S3 source is used; exits with a message naming the key when it is unset."""
    b = site_config.require('HOLOMED_DATA_BUCKET', 'the S3 bucket of the models.json items')
    return b.replace('s3://', '').strip('/'), M.get('region', 'us-west-2')


def s3_get(M, key, out, a):
    """aws CLI first (covers SSO / credential_process), then the stdlib signer with env / ~/.aws/credentials keys."""
    b, r = bucket_region(M)
    if shutil.which('aws'):
        env = dict(os.environ)
        if not env.get('AWS_ACCESS_KEY_ID'):
            env['AWS_PROFILE'] = a.profile
        if run(['aws', 's3', 'cp', '--only-show-errors', f's3://{b}/{key}', out], env=env):
            return True
        print('  (aws CLI failed; trying the built-in S3 client)')
    cred = s3lite.credentials(a.profile)
    if not cred:
        print(f'  (no AWS credentials: run with --setup-s3, or set AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY)')
        return False
    print(f'  s3lite GET s3://{b}/{key}  ({cred["source"]})', flush=True)
    return s3lite.download(b, r, key, out, cred)


def ssh_ok(a):
    """Whether the workstation source can be used; decided once per run, with one note when it cannot."""
    if a.no_ssh:
        return False
    if a._ssh is None:
        if not a.remote:
            a._ssh = False
            print(f'  (the workstation (HOLOMED_DEV_REMOTE) is not configured: set it in {site_config.SITE_ENV} '
                  'or pass --remote; skipping it for the rest of this run)')
            return False
        a._ssh = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=6', a.remote, 'true'],
                                capture_output=True).returncode == 0
        if not a._ssh:
            print(f'  (the workstation {a.remote} is not reachable: skipping it for the rest of this run)')
    return a._ssh


def try_source(kind, src, it, dest, a, M):
    p = os.path.join(dest, it['path'])
    os.makedirs(os.path.dirname(p.rstrip('/')) or '.', exist_ok=True)
    if kind in ('local', 'mirror'):
        if kind == 'mirror' and not a.mirror:
            return False
        s = os.path.expanduser(src) if kind == 'local' else os.path.join(os.path.abspath(os.path.expanduser(a.mirror)), src)
        if not os.path.exists(s) or os.path.abspath(s) == os.path.abspath(p):
            return False
        if os.path.isdir(s):
            return run(['rsync', '-a', s.rstrip('/') + '/', p.rstrip('/') + '/'])
        tmp = p + '.part'
        if not run(['cp', '-c', s, tmp]):          # APFS clone, falls back to a plain copy
            shutil.copyfile(s, tmp)
        os.replace(tmp, p)
        return True
    if kind == 'workstation':
        if not ssh_ok(a):
            return False
        # remote:<relative path> is resolved against the remote login's home directory by rsync / ssh.
        if src.endswith('/'):
            return run(['rsync', '-a', '--partial', f'{a.remote}:{src}', p.rstrip('/') + '/'])
        return run(['rsync', '-a', '--partial', f'{a.remote}:{src}', p])
    if kind == 's3':
        return s3_get(M, src, p, a)
    if kind == 's3-tar':
        with tempfile.TemporaryDirectory(dir=dest) as td:
            tar = os.path.join(td, 'x.tar')
            if not s3_get(M, src, tar, a):
                return False
            member = it['member'].rstrip('/')
            with tarfile.open(tar) as t:
                ms = [m for m in t.getmembers() if m.name.startswith(member + '/') and m.isfile()]
                os.makedirs(p, exist_ok=True)
                for m in ms:
                    m.name = os.path.basename(m.name)
                    t.extract(m, p)
            return bool(ms)
    if kind == 's3-files':
        os.makedirs(p, exist_ok=True)
        for f, sha in it['files'].items():
            q = os.path.join(p, f)
            if os.path.isfile(q) and sha256(q) == sha:
                continue
            if not s3_get(M, src.rstrip('/') + '/' + f, q, a):
                return False
        return True
    if kind == 'hf':
        code = ('import sys; from transformers import BertConfig, BertModel, AutoTokenizer as T; n, out = sys.argv[1:3]; '
                'c = BertConfig.from_pretrained(n); BertModel.from_pretrained(n, add_pooling_layer=False, config=c).save_pretrained(out); '
                'c.save_pretrained(out); T.from_pretrained(n).save_pretrained(out)')
        if not run([a.python or sys.executable, '-c', code, src, p]):
            return False
        if it.get('files'):
            open(os.path.join(p, '.from_hf'), 'w').write(src + '\n')
        return True
    if kind == 'export':
        if not a.export_python:
            print('  (export needs --export-python <segcls-serve env python>)')
            return False
        dep = next(x for x in M['items'] if x['id'] == src)
        if status(dep, dest)[0] != 'ok':
            fetch(dep, dest, a, M)
        return run([a.export_python, os.path.join(ROOT, 'top_model_serving', 'scripts', 'export_onnx.py'),
                    '--pth', os.path.join(dest, dep['path']), '--res', str(it['res']), '--out', p])
    return False


def fetch(it, dest, a, M):
    st, info = status(it, dest)
    if st == 'ok':
        print(f"ok       {it['id']:<26} {it['path']}  ({info})")
        return True
    p = os.path.join(dest, it['path'])
    if st == 'bad':
        os.replace(p, p + '.bad')
        print(f"         {it['id']}: existing file failed sha256, moved to {p}.bad")
    print(f"fetch    {it['id']:<26} {it['path']}")
    srcs = sorted(it['sources'], key=lambda s: ORDER.index(next(iter(s))))
    for s in srcs:
        kind = next(iter(s))
        if a.source != 'auto' and kind != a.source:
            continue
        if try_source(kind, s[kind], it, dest, a, M):
            st, info = status(it, dest)
            if st == 'ok':
                print(f"  -> ok via {kind} ({info})")
                return True
            print(f"  -> {kind} gave {st} {info}; trying next source")
    print(f"FAILED   {it['id']}: no source worked (sources: {', '.join(next(iter(s)) for s in srcs)})")
    return False


def s3_keys(items):
    out = []
    for it in items:
        for s in it['sources']:
            kind, v = next(iter(s.items()))
            if kind in ('s3', 's3-tar'):
                out.append((it, v))
            elif kind == 's3-files':
                out += [(it, v.rstrip('/') + '/' + f) for f in it['files']]
    return out


def check_s3(items, a, M):
    """HEAD every S3 object the selected items use. True if the key can read all of them."""
    cred = s3lite.credentials(a.profile)
    b, r = bucket_region(M)
    if not cred:
        print(f'No AWS key found (env vars, or [{a.profile}] / [default] in ~/.aws/credentials). Run with --setup-s3.')
        return False
    kid = cred['key']
    print(f"AWS key {kid[:4]}…{kid[-4:]} from {cred['source']}; bucket s3://{b} ({r})")
    ok = True
    for it, key in s3_keys(items):
        st, info = s3lite.head(b, r, key, cred)
        ok &= st == 'ok'
        print(f"  {st:<7} {it['id']:<26} {key}  " + (human(info) if st == 'ok' else info))
    nos3 = [it['id'] for it in items if not any(next(iter(s)) in ('s3', 's3-tar', 's3-files') for s in it['sources'])]
    if nos3:
        print(f"  (not on S3, fetched another way: {', '.join(nos3)})")
    if not ok:
        print('\nSome objects are not readable with this key: ask an admin to attach the policy from --print-iam-policy.')
    return ok


def setup_s3(a, M):
    """Store an org access key as profile a.profile in ~/.aws/credentials (chmod 600) + its region in ~/.aws/config.
    The data bucket (HOLOMED_DATA_BUCKET) is checked first, so a missing site config fails before the key prompt."""
    b, r = bucket_region(M)
    print(f'Store an AWS access key that can read s3://{b} as profile [{a.profile}] in ~/.aws/credentials.')
    print('(Ask an admin for an IAM user key with the policy from --print-iam-policy. The secret is not echoed.)')
    kid = input('AWS Access Key ID: ').strip()
    secret = getpass.getpass('AWS Secret Access Key: ').strip()
    if not kid or not secret:
        sys.exit('nothing stored')
    d = os.path.expanduser('~/.aws')
    os.makedirs(d, mode=0o700, exist_ok=True)
    cpath, gpath = os.path.join(d, 'credentials'), os.path.join(d, 'config')
    cp = configparser.RawConfigParser()
    cp.read(cpath)
    if cp.has_section(a.profile) and input(f'[{a.profile}] already exists in {cpath}; replace it? [y/N] ').strip().lower() != 'y':
        sys.exit('kept the existing profile')
    if not cp.has_section(a.profile):
        cp.add_section(a.profile)
    cp.set(a.profile, 'aws_access_key_id', kid)
    cp.set(a.profile, 'aws_secret_access_key', secret)
    fd = os.open(cpath, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, 'w') as f:
        cp.write(f)
    os.chmod(cpath, 0o600)
    gp = configparser.RawConfigParser()
    gp.read(gpath)
    sec = a.profile if a.profile == 'default' else f'profile {a.profile}'
    if not gp.has_section(sec):
        gp.add_section(sec)
    gp.set(sec, 'region', r)
    with open(gpath, 'w') as f:
        gp.write(f)
    print(f'saved [{a.profile}] in {cpath} (600), region {r} in {gpath}\n')


def iam_policy(items, M):
    b, _ = bucket_region(M)
    res = sorted({f'arn:aws:s3:::{b}/{key}' for _, key in s3_keys(items)})
    return dict(Version='2012-10-17', Statement=[dict(Sid='HolomedStackCounterModelsRead', Effect='Allow',
                                                       Action=['s3:GetObject'], Resource=res)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--group', action='append', help='phase1 | phase2 | pool | app (seg7_432 + phase2 + pool; no pool inside the packaged app) | eval | engines | '
                    'train | extra | all (default phase1 + phase2 + pool; the release bundle inside the packaged app)')
    ap.add_argument('--only', default='', help='comma list of item ids')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--bundle', action='store_true', help='install all runtime models from the release bundle (needs a team AWS key; see --setup-s3)')
    ap.add_argument('--source', default='auto', choices=('auto',) + ORDER)
    ap.add_argument('--mirror', default='', help='another checkout to copy from (same layout)')
    ap.add_argument('--remote', default=site_config.get('HOLOMED_DEV_REMOTE'),
                    help='ssh target (user@host) of the team workstation, for the workstation source '
                    '(default: HOLOMED_DEV_REMOTE from the site config; the source is skipped when neither is set)')
    ap.add_argument('--dest', default=default_dest(), help='data root to fetch into (default %(default)s)')
    ap.add_argument('--python', default='', help='python with transformers, for the hf source (default: this one)')
    ap.add_argument('--export-python', default='', help='segcls-serve env python, for the export source')
    ap.add_argument('--profile', default=os.environ.get('AWS_PROFILE') or 'holomed', help='AWS profile for S3 (default %(default)s)')
    ap.add_argument('--no-ssh', action='store_true', help='never try the workstation source (HOLOMED_DEV_REMOTE)')
    ap.add_argument('--setup-s3', action='store_true', help='store your org AWS key as --profile, then check access')
    ap.add_argument('--check-s3', action='store_true', help='check which S3 objects your key can read; nothing downloaded')
    ap.add_argument('--print-iam-policy', action='store_true', help='print the read-only IAM policy for the selected groups '
                    '(default: all groups)')
    a = ap.parse_args()
    a._ssh = None
    M = json.load(open(MANIFEST))
    groups = set(a.group or (['all'] if a.print_iam_policy else ['app'] if BUNDLED else DEFAULT_GROUPS))
    items = [it for it in M['items'] if in_groups(it, groups)]
    if a.only:
        ids = set(a.only.split(','))
        items = [it for it in M['items'] if it['id'] in ids]
    dest = os.path.abspath(os.path.expanduser(a.dest))
    if a.bundle or (BUNDLED and a.source == 'auto' and not any((a.group, a.only, a.list, a.setup_s3, a.check_s3, a.print_iam_policy))):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
        try:
            model_bundle.install(dest, log=lambda line: print(line, flush=True))
        except (OSError, ValueError, tarfile.TarError) as e:
            print(f'Model setup failed: {e}. Retry to download a fresh archive.', file=sys.stderr, flush=True)
            sys.exit(1)
        return
    if a.print_iam_policy:
        print(json.dumps(iam_policy(items, M), indent=2))
        return
    if a.setup_s3:
        setup_s3(a, M)
        sys.exit(0 if check_s3(items, a, M) else 1)
    if a.check_s3:
        sys.exit(0 if check_s3(items, a, M) else 1)
    if a.list:
        for it in items:
            st, info = status(it, dest)
            print(f"{st:<8} {it['group']:<7} {it['id']:<26} {it['path']}  {info}")
        return
    bad = [it['id'] for it in items if not fetch(it, dest, a, M)]
    print(f"\n{len(items) - len(bad)}/{len(items)} ok" + (f"; failed: {', '.join(bad)}" if bad else ''))
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
