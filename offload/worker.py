"""Outward-only cloud worker: pinned TLS, software decode, latest-frame inference."""
import argparse
import hashlib
import hmac
import json
import os
import re
import signal
import socket
import ssl
import tempfile
import threading
import time
import uuid

from . import protocol as P


def normalize_fingerprint(value):
    value = value.replace(':', '').lower()
    if not re.fullmatch('[0-9a-f]{64}', value): raise ValueError('fingerprint requires 64 SHA256 hex digits')
    return value


def pinned_connect(host, port, fingerprint):
    pin = normalize_fingerprint(fingerprint)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    # Trust is exclusively the required out-of-band certificate pin; there is
    # deliberately no hostname/CA bypass option on the command line.
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    raw = socket.create_connection((host, port), timeout=5.)
    sock = raw
    try:
        sock = context.wrap_socket(raw, server_hostname=host)
        actual = hashlib.sha256(sock.getpeercert(binary_form=True)).hexdigest()
        if not hmac.compare_digest(actual, pin): raise ValueError('edge certificate fingerprint mismatch')
        sock.settimeout(8.)
        return sock
    except Exception:
        sock.close()
        raise


class WorkerRuntime:
    """One serialized engine for all reconnects; one in-flight + one pending frame."""
    def __init__(self, engine, emit):
        self.engine, self.emit = engine, emit
        self.cv = threading.Condition()
        self.generation = 0
        self.stream = None
        self.pending = None
        self.stopped = False
        self.last_state = None
        self.thread = threading.Thread(target=self._run, daemon=True, name='cloud-inference')
        self.thread.start()

    @property
    def pending_count(self):
        with self.cv: return int(self.pending is not None)

    def set_stream(self, stream):
        stream = P.validate_stream(stream) if stream is not None else None
        with self.cv:
            self.generation += 1
            self.stream, self.pending, self.last_state = stream, None, None
            self.cv.notify_all()

    def submit(self, meta, bgr):
        with self.cv:
            if self.stream is None or P.identity(meta) != P.identity(self.stream): return
            self.pending = (self.generation, dict(meta), bgr)
            self.cv.notify_all()

    def _state(self, stream, error=None):
        state = dict(self.engine.state())
        state.update({k: stream[k] for k in ('stream_id', 'session_id', 'config_epoch')})
        if error: state.update(ready=False, error=error, runtime=dict(state['runtime'], error=error))
        return state

    def _run(self):
        configured = -1
        next_infer = 0.
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.stopped or self.generation != configured or self.pending is not None)
                    if self.stopped: return
                    gen, stream = self.generation, self.stream
                    configure = gen != configured
                    if not configure and time.monotonic() < next_infer:
                        self.cv.wait(min(next_infer-time.monotonic(), .2)); continue
                    pending, self.pending = self.pending, None
                if configure:
                    configured = gen
                    next_infer = 0.
                    if stream is None: continue
                    s = stream['settings']
                    loading = dict(stream_id=stream['stream_id'], session_id=stream['session_id'],
                        config_epoch=stream['config_epoch'], ready=False, error=None,
                        runtime=dict(masker='loading', counter='pending' if s['counter'] else 'off', decoder='software'),
                        models=dict(mask=dict(selected=s['mask_model'], active=None, options=[]),
                                    counter=dict(selected=s['counter_heads'], active=None, options=[]),
                                    device=dict(selected='cuda', running=None, options=[])),
                        power=dict(state=s['power']), toggles=dict(counter=s['counter'], masks=s['masks']))
                    with self.cv:
                        if gen != self.generation: continue
                        self.last_state = loading
                        self.emit(dict(type='state', state=loading))
                    try:
                        self.engine.configure(stream)
                        state = self._state(stream)
                    except Exception as e:
                        state = dict(stream_id=stream['stream_id'], session_id=stream['session_id'], config_epoch=stream['config_epoch'],
                                     ready=False, runtime={}, models={}, power={}, toggles={}, error=f'{type(e).__name__}: {e}'[:500])
                    with self.cv:
                        if gen != self.generation: continue
                        self.last_state = state
                        self.emit(dict(type='state', state=state))
                if pending is None: continue
                with self.cv:
                    if gen != self.generation or not self.last_state or not self.last_state['ready']: continue
                _, meta, bgr = pending
                start = time.monotonic()
                try:
                    record = self.engine.infer(bgr, meta)
                    if record is None: continue
                    record = dict(record, v=1, frame=dict(width=1920, height=1080))
                    record.update({k: meta[k] for k in ('stream_id','session_id','config_epoch','seq','capture_monotonic_us')})
                    P.validate_result(record)
                    with self.cv:
                        if gen == self.generation: self.emit(dict(type='result', result=record))
                except Exception as e:
                    with self.cv:
                        if gen == self.generation:
                            self.last_state = self._state(stream, f'inference failed: {type(e).__name__}: {e}'[:500])
                            self.emit(dict(type='state', state=self.last_state))
                s = stream['settings']
                next_infer = start+(s['count_period'] if s['counter'] else s['mask_period'])
        finally:
            self.engine.close()

    def close(self):
        with self.cv:
            self.stopped = True; self.generation += 1; self.pending = None; self.cv.notify_all()
        self.thread.join(timeout=1.)


class _Outbox:
    def __init__(self):
        self.cv = threading.Condition()
        self.connected = False
        self.closed = False
        self.items = {}
        self.latest_state = None

    def emit(self, message):
        with self.cv:
            if not self.connected: return
            self.items[message['type']] = message  # bounded/coalesced results and state
            if message['type'] == 'state': self.latest_state = message['state']
            self.cv.notify_all()

    def invalidate(self):
        with self.cv: self.items.clear(); self.latest_state = None

    def write(self, sock, stop):
        try:
            while not stop.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.items or stop.is_set(), 2.)
                    if stop.is_set(): return
                    messages = list(self.items.values()); self.items.clear()
                for message in messages: P.send_message(sock, message)
                if not messages: P.send_message(sock, dict(type='ping'))
                write_status(self.connected, self.latest_state)
        except (OSError, ValueError, ConnectionError):
            stop.set()
            try: sock.shutdown(socket.SHUT_RDWR)
            except OSError: pass


def write_status(connected, state=None):
    path = os.environ.get('HOLOMED_STATUS_FILE')
    if not path: return
    status = dict(state or {}, updated_monotonic=time.monotonic(), connected=bool(connected))
    status['ready'] = bool(connected and status.get('ready'))
    fd, tmp = tempfile.mkstemp(prefix='.worker-status-', dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(fd, 'w') as f: json.dump(status, f, allow_nan=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


def run(args, engine=None, stop=None):
    from .media import AccessUnitDecoder
    from .inference import InferenceEngine
    token = P.load_token(args.token_file)
    fingerprint = normalize_fingerprint(args.fingerprint)
    host, sep, port = args.edge.rpartition(':')
    if not sep or not host: raise ValueError('--edge must be HOST:PORT')
    port = int(port)
    stop = stop or threading.Event()
    deadline = time.monotonic()+args.duration if args.duration else None
    outbox = _Outbox()
    runtime = WorkerRuntime(engine or InferenceEngine(args.synthetic, args.threads), outbox.emit)
    if deadline:
        timer = threading.Timer(args.duration, stop.set); timer.daemon=True; timer.start()
    backoff = .25
    try:
        while not stop.is_set():
            sock = None
            session_stop = threading.Event()
            writer = None
            try:
                write_status(False)
                sock = pinned_connect(host, port, fingerprint)
                P.send_message(sock, dict(type='hello', v=1, token=token, worker_id=args.worker_id))
                kind, welcome = P.recv_message(sock)
                if kind != 'json' or welcome.get('type') != 'welcome' or welcome.get('v') != 1:
                    raise ValueError('edge rejected worker authentication')
                outbox.connected = True
                write_status(True)
                writer = threading.Thread(target=outbox.write, args=(sock, session_stop), daemon=True, name='cloud-writer'); writer.start()
                # Duration/stop can interrupt a blocked socket read immediately.
                def cancel_socket(watched_sock=sock, watched_stop=session_stop):
                    while not watched_stop.wait(.1):
                        if stop.is_set():
                            try: watched_sock.shutdown(socket.SHUT_RDWR)
                            except OSError: pass
                            return
                watcher = threading.Thread(target=cancel_socket, daemon=True); watcher.start()
                decoder, stream = None, None
                backoff = .25
                while not stop.is_set() and not session_stop.is_set():
                    kind, payload = P.recv_message(sock)
                    if kind == 'json':
                        typ = payload.get('type')
                        if typ == 'stream':
                            stream = P.validate_stream(payload['stream']) if payload.get('stream') is not None else None
                            outbox.invalidate(); runtime.set_stream(stream)
                            decoder = AccessUnitDecoder(stream['codec']) if stream else None
                        elif typ == 'ping': outbox.emit(dict(type='pong'))
                        elif typ != 'pong': raise ValueError('unexpected edge message')
                    else:
                        meta, au = payload
                        if decoder is None or P.identity(meta) != P.identity(stream): continue
                        previous_reset = decoder.reset_count
                        try:
                            frames = decoder.decode(meta, au)
                        except Exception as e:
                            outbox.emit(dict(type='state', state=dict(stream_id=stream['stream_id'], session_id=stream['session_id'],
                                config_epoch=stream['config_epoch'], ready=False, runtime=dict(decoder='software'), models={},
                                power={}, toggles={}, error=f'decode failed: {type(e).__name__}' )))
                            runtime.set_stream(stream)
                            continue
                        if decoder.reset_count != previous_reset:
                            outbox.invalidate(); runtime.set_stream(stream)
                        for metadata, bgr in frames: runtime.submit(metadata, bgr)
            except (OSError, ValueError, ConnectionError):
                # No credentials or endpoint URLs are logged.
                pass
            finally:
                outbox.connected = False
                runtime.set_stream(None); outbox.invalidate()
                session_stop.set()
                with outbox.cv: outbox.cv.notify_all()
                if sock:
                    try: sock.shutdown(socket.SHUT_RDWR)
                    except OSError: pass
                    sock.close()
                if writer: writer.join(timeout=1.)
                write_status(False)
            if deadline and time.monotonic() >= deadline: break
            stop.wait(backoff); backoff = min(backoff*2, 10.)
    finally:
        runtime.close()
        if deadline: timer.cancel()
        write_status(False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--edge', required=True, metavar='HOST:PORT')
    parser.add_argument('--fingerprint', required=True, metavar='SHA256')
    parser.add_argument('--token-file', required=True)
    parser.add_argument('--worker-id', default=str(uuid.uuid4()))
    parser.add_argument('--decode', choices=['software'], default='software')
    parser.add_argument('--threads', type=int)
    parser.add_argument('--synthetic', action='store_true', help='explicit empty synthetic inference; loads no models')
    parser.add_argument('--duration', type=float)
    args = parser.parse_args(argv)
    if args.threads is not None and args.threads < 1: parser.error('--threads must be positive')
    if args.duration is not None and args.duration <= 0: parser.error('--duration must be positive')
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, lambda *_: stop.set())
    try: run(args, stop=stop)
    except ValueError as e: parser.error(str(e))


if __name__ == '__main__': main()
