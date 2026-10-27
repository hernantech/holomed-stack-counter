"""Private Jetson source settings; only bounded camera inputs cross the control API."""
import copy
import json
import os
from pathlib import Path
import re
import tempfile
from urllib.parse import parse_qsl, unquote, urlsplit


def normalize_source(args):
    if not isinstance(args, dict): raise ValueError('source configuration must be an object')
    kind = args.get('type')
    allowed = {'type', 'url'} if kind == 'rtsp' else {'type', 'serial', 'width', 'height', 'fps'}
    if kind not in ('usb', 'rtsp') or set(args) - allowed:
        raise ValueError('RealSense source requires USB or RTSP settings')
    spec = dict(label='RealSense', configured=True)
    if kind == 'rtsp':
        url = args.get('url')
        if not isinstance(url, str) or not 1 <= len(url) <= 4096 or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in url):
            raise ValueError('RTSP URL must contain 1..4096 characters without whitespace')
        try:
            parsed = urlsplit(url)
            host, port = parsed.hostname, parsed.port
            if (not url.startswith('rtsp://') or parsed.scheme != 'rtsp' or not host or parsed.fragment or
                    not re.fullmatch(r'[A-Za-z0-9._:%-]+', host) or port == 0): raise ValueError()
        except ValueError:
            raise ValueError('RTSP URL requires rtsp://host[:port]/path') from None
        return dict(spec, adapter='rtsp', url=url)
    serial = args.get('serial', '')
    if not isinstance(serial, str) or not re.fullmatch(r'[A-Za-z0-9_-]{0,128}', serial):
        raise ValueError('USB serial must contain at most 128 letters, digits, underscores or hyphens')
    width, height, fps = args.get('width', 1280), args.get('height', 720), args.get('fps', 30)
    if (type(width) is not int or not 16 <= width <= 4096 or width % 2 or
            type(height) is not int or not 16 <= height <= 2160 or height % 2 or
            type(fps) is not int or not 1 <= fps <= 120):
        raise ValueError('USB requires even width/height (16..4096 x 16..2160) and fps 1..120')
    return dict(spec, adapter='realsense', url='realsense://' + serial,
                width=width, height=height, fps=fps, encoder='software')


def source_request(spec):
    if spec.get('adapter') == 'realsense':
        return dict(type='usb', serial=urlsplit(spec['url']).netloc,
                    width=spec.get('width', 1280), height=spec.get('height', 720), fps=spec.get('fps', 30))
    return dict(type='rtsp', url=spec['url'])


def public_source(spec):
    if not spec.get('configured'): return dict(type=None, configured=False, endpoint=None)
    if spec.get('adapter') == 'realsense':
        return dict(source_request(spec), configured=True, endpoint='USB')
    if spec.get('adapter') == 'rtsp':
        parsed = urlsplit(spec['url'])
        host = parsed.hostname or ''
        if ':' in host: host = '[' + host + ']'
        return dict(type='rtsp', configured=True, endpoint='rtsp://' + host + (':' + str(parsed.port) if parsed.port else ''))
    return dict(type=None, configured=bool(spec.get('configured')), endpoint=None)


def sanitize_source(value, spec):
    """Strip URLs and their secrets even when SDK diagnostics emit decoded tokens."""
    if isinstance(value, dict): return {k: sanitize_source(v, spec) for k, v in value.items()}
    if isinstance(value, list): return [sanitize_source(v, spec) for v in value]
    if not isinstance(value, str): return value
    url = spec.get('url', '')
    if not url.startswith('rtsp://'): return value
    parsed = urlsplit(url)
    text = re.sub(r'rtsp[s]?://[^\s\'"<>]+', '[RTSP endpoint]', value, flags=re.IGNORECASE)
    secrets = [parsed.username, parsed.password]
    secrets.extend(v for _, v in parse_qsl(parsed.query))
    for secret in sorted({s for raw in secrets if raw for s in (raw, unquote(raw))}, key=len, reverse=True):
        text = text.replace(secret, '[redacted]')
    return text


def sanitize_diagnostics(value, spec):
    # Keep identity/policy enums intact even if a username equals a feed or mode.
    if isinstance(value, dict):
        return {k: sanitize_source(v, spec) if k in ('error', 'label', 'raw_error')
                else sanitize_diagnostics(v, spec) for k, v in value.items()}
    if isinstance(value, list): return [sanitize_diagnostics(v, spec) for v in value]
    return value


class SourceConfigStore:
    def __init__(self, folder): self.path = Path(folder) / 'sources.json'

    def load(self):
        try:
            with self.path.open() as stream: data = json.loads(stream.read(16385))
        except FileNotFoundError: return None
        except (OSError, ValueError): raise ValueError('saved source configuration is invalid') from None
        try:
            if set(data) != {'version', 'realsense'} or data['version'] != 1: raise ValueError()
            return normalize_source(data['realsense'])
        except (ValueError, TypeError): raise ValueError('saved source configuration is invalid') from None

    def save(self, spec):
        request = source_request(spec)
        normalize_source(request)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix='.sources-', dir=self.path.parent)
        try:
            with os.fdopen(fd, 'w') as stream:
                os.fchmod(stream.fileno(), 0o600)
                json.dump(dict(version=1, realsense=request), stream)
                stream.flush(); os.fsync(stream.fileno())
            os.replace(name, self.path)
            directory = os.open(self.path.parent, os.O_DIRECTORY)
            try: os.fsync(directory)
            finally: os.close(directory)
        finally:
            if os.path.exists(name): os.unlink(name)


def apply_saved_sources(config, folder, overrides=()):
    result = copy.deepcopy(config)
    if 'realsense' not in overrides:
        saved = SourceConfigStore(folder).load()
        if saved is not None: result['realsense'] = saved
    return result


def private_rtsp_source(feed_id, spec):
    """One existing GStreamer session, with diagnostics sanitized before logging."""
    import sources_linux

    class SafeSource(sources_linux.GstCamSource):
        def _guard(self):
            try: self._run()
            except Exception as exc:
                self.status, self.error = 'error', sanitize_source(str(exc), spec)
                self.S.log('RealSense RTSP source stopped: ' + self.error)
            finally:
                self._live_gen = 0
                pipe = getattr(self, '_pipe', None)
                if pipe is not None:
                    pipe.set_state(self.Gst.State.NULL)
                    self._pipe = None

        def close(self):
            super().close()
            if self.th.is_alive(): raise RuntimeError('RealSense RTSP capture did not stop; retry source setup')
            pipe = getattr(self, '_pipe', None)
            if pipe is not None:
                pipe.set_state(self.Gst.State.NULL)
                self._pipe = None

    source = SafeSource(feed_id, url=spec['url'])
    original = source.S

    class PrivateLog:
        def __getattr__(self, name): return getattr(original, name)
        def log(self, *args): original.log(*(sanitize_source(str(a), spec) for a in args))

    source.S = PrivateLog()
    return source
