"""s3lite.py - minimal S3 GET / HEAD for fetch_models.py and model_bundle.py, stdlib only, AWS Signature V4.

The packaged app ships no boto3 and no aws CLI, so this lets a teammate with an org AWS key pull the weights anyway.
Credentials, first found wins:
  AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY (+ AWS_SESSION_TOKEN)          environment
  [<profile>] then [default] in ~/.aws/credentials (or $AWS_SHARED_CREDENTIALS_FILE)
SSO / credential_process profiles are not handled here; fetch_models.py uses the aws CLI for those when it is installed.
"""
import configparser, datetime, hashlib, hmac, os, sys, time, urllib.error, urllib.parse, urllib.request


def credentials(profile=None):
    e = os.environ
    if e.get('AWS_ACCESS_KEY_ID') and e.get('AWS_SECRET_ACCESS_KEY'):
        return dict(key=e['AWS_ACCESS_KEY_ID'], secret=e['AWS_SECRET_ACCESS_KEY'], token=e.get('AWS_SESSION_TOKEN'),
                    source='environment variables')
    path = os.path.expanduser(e.get('AWS_SHARED_CREDENTIALS_FILE', '~/.aws/credentials'))
    cp = configparser.RawConfigParser()
    cp.read(path)
    for name in [n for n in (profile, 'default') if n]:
        if cp.has_section(name) and cp.has_option(name, 'aws_access_key_id') and cp.has_option(name, 'aws_secret_access_key'):
            s = cp[name]
            return dict(key=s['aws_access_key_id'].strip(), secret=s['aws_secret_access_key'].strip(),
                        token=(s.get('aws_session_token') or '').strip() or None, source=f'{path} [{name}]')
    return None


def _hmac(k, msg):
    return hmac.new(k, msg.encode(), hashlib.sha256).digest()


def _request(method, bucket, region, key, cred):
    host = f'{bucket}.s3.{region}.amazonaws.com'
    path = '/' + urllib.parse.quote(key, safe='/-_.~')
    now = datetime.datetime.now(datetime.timezone.utc)
    amz, day = now.strftime('%Y%m%dT%H%M%SZ'), now.strftime('%Y%m%d')
    h = {'host': host, 'x-amz-content-sha256': 'UNSIGNED-PAYLOAD', 'x-amz-date': amz}
    if cred.get('token'):
        h['x-amz-security-token'] = cred['token']
    signed = ';'.join(sorted(h))
    canonical = '\n'.join([method, path, '', ''.join(f'{k}:{h[k]}\n' for k in sorted(h)), signed, 'UNSIGNED-PAYLOAD'])
    scope = f'{day}/{region}/s3/aws4_request'
    to_sign = '\n'.join(['AWS4-HMAC-SHA256', amz, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    k = _hmac(_hmac(_hmac(_hmac(('AWS4' + cred['secret']).encode(), day), region), 's3'), 'aws4_request')
    sig = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    h['Authorization'] = f"AWS4-HMAC-SHA256 Credential={cred['key']}/{scope}, SignedHeaders={signed}, Signature={sig}"
    req = urllib.request.Request(f'https://{host}{path}', method=method, headers={k: v for k, v in h.items() if k != 'host'})
    return urllib.request.urlopen(req, timeout=60)


def head(bucket, region, key, cred):
    """-> ('ok', size) | ('denied' | 'missing' | 'error', detail)"""
    try:
        with _request('HEAD', bucket, region, key, cred) as r:
            return 'ok', int(r.headers.get('Content-Length', 0))
    except urllib.error.HTTPError as e:
        return {403: 'denied', 404: 'missing'}.get(e.code, 'error'), f'HTTP {e.code}'
    except Exception as e:                       # network, DNS, TLS
        return 'error', repr(e)


def get(bucket, region, key, cred):
    """Signed GET of s3://bucket/key -> the open HTTP response, for a caller that reads it in chunks itself (use it in a
    with block). Raises urllib.error.HTTPError (e.code 403 denied, 404 missing, ...) or another OSError for network, DNS or
    TLS failures, instead of printing them like download() does."""
    return _request('GET', bucket, region, key, cred)


def download(bucket, region, key, dest, cred, chunk=1 << 20):
    """Stream s3://bucket/key to dest (via dest.part). Returns True on success; prints progress every ~10%."""
    tmp = dest + '.part'
    try:
        with _request('GET', bucket, region, key, cred) as r, open(tmp, 'wb') as f:
            total, done, mark, t0 = int(r.headers.get('Content-Length', 0)), 0, 0.1, time.time()
            for b in iter(lambda: r.read(chunk), b''):
                f.write(b)
                done += len(b)
                if total and done / total >= mark:
                    print(f'  {done / 2**20:7.0f} / {total / 2**20:.0f} MB  ({done / 2**20 / max(time.time() - t0, 1e-3):.1f} MB/s)', flush=True)
                    mark += 0.1
        os.replace(tmp, dest)
        return True
    except urllib.error.HTTPError as e:
        print(f'  (S3 {key}: HTTP {e.code}{" - access denied for this key" if e.code == 403 else ""})', file=sys.stderr)
    except Exception as e:
        print(f'  (S3 {key}: {e!r})', file=sys.stderr)
    if os.path.exists(tmp):
        os.remove(tmp)
    return False
