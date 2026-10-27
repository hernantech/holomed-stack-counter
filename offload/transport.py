"""Dedicated authenticated worker server. Camera callbacks only enqueue bounded data."""
import collections
import hmac
import socket
import threading
import time

from . import protocol as P


class _Connection:
    def __init__(self, sock, worker_id):
        self.sock, self.worker_id = sock, worker_id
        self.cv = threading.Condition()
        self.control = collections.deque()
        self.video = collections.deque()
        self.nbytes = 0
        self.closed = False

    def close(self):
        with self.cv:
            self.closed = True
            self.video.clear(); self.control.clear(); self.nbytes = 0
            self.cv.notify_all()
        try: self.sock.shutdown(socket.SHUT_RDWR)
        except OSError: pass
        self.sock.close()

    def stream(self, stream, replay=()):
        with self.cv:
            self.video.clear(); self.nbytes = 0
            self.control = collections.deque(x for x in self.control if x.get('type') != 'stream')
            self.control.append(dict(type='stream', stream=stream))
            for meta, au in replay:
                if len(self.video) >= P.MAX_AUS or self.nbytes+len(au) > P.MAX_QUEUE_BYTES:
                    self.video.clear(); self.nbytes = 0
                    break  # wait for the next keyframe rather than replay a partial GOP
                self.video.append((meta, au)); self.nbytes += len(au)
            self.cv.notify()

    def publish(self, meta, au):
        with self.cv:
            if self.closed: return False
            if len(self.video) >= P.MAX_AUS or self.nbytes+len(au) > P.MAX_QUEUE_BYTES: return False
            self.video.append((meta, au)); self.nbytes += len(au); self.cv.notify()
            return True

    def control_message(self, message):
        with self.cv:
            if len(self.control) >= 8: return False
            self.control.append(message); self.cv.notify()
            return True

    def write(self):
        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.closed or self.control or self.video, 2.)
                    if self.closed: return
                    if self.control: item = ('json', self.control.popleft())
                    elif self.video:
                        meta, au = self.video.popleft(); self.nbytes -= len(au)
                        item = ('video', (meta, au))
                    else: item = ('json', dict(type='ping'))
                if item[0] == 'json': P.send_message(self.sock, item[1])
                else: P.send_video(self.sock, *item[1])
        except (OSError, ValueError, ConnectionError):
            self.close()


class WorkerServer:
    def __init__(self, host, port, ssl_context, token, on_result, on_state=None, log=None):
        self.host, self.port, self.context = host, port, ssl_context
        self.token = P.validate_token(token)
        self.on_result, self.on_state, self.log = on_result, on_state or (lambda s: None), log or (lambda s: None)
        self.lock = threading.RLock()
        self.stop_event = threading.Event()
        self.conn, self.stream = None, None
        self.gop, self.gop_bytes, self.last_seq = collections.deque(), 0, None
        self.threads, self.pending = [], set()
        self.listener = None

    def start(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind((self.host, self.port)); self.listener.listen(4); self.listener.settimeout(.25)
        self.port = self.listener.getsockname()[1]
        t = threading.Thread(target=self._accept, daemon=True, name='worker-accept')
        self.threads.append(t); t.start()
        return self

    def stop(self):
        self.stop_event.set()
        if self.listener: self.listener.close()
        with self.lock:
            conn, pending = self.conn, tuple(self.pending)
        if conn: conn.close()
        for sock in pending:
            try: sock.close()
            except OSError: pass
        for t in tuple(self.threads):
            if t is not threading.current_thread(): t.join(timeout=1)

    def status(self):
        with self.lock:
            c = self.conn
            return dict(connected=bool(c and not c.closed), worker_id=c.worker_id if c and not c.closed else None)

    def set_stream(self, stream_or_none):
        stream = P.validate_stream(stream_or_none) if stream_or_none is not None else None
        with self.lock:
            self.stream = stream
            self.gop.clear(); self.gop_bytes = 0; self.last_seq = None
            if self.conn: self.conn.stream(stream)

    def publish(self, meta, au):
        P.validate_meta(meta)
        if not isinstance(au, bytes) or not 0 < len(au) <= P.MAX_AU: raise ValueError('invalid AU')
        meta = dict(meta)
        with self.lock:
            if not self.stream or P.identity(meta) != P.identity(self.stream): return
            if meta['keyframe'] or (self.last_seq is not None and meta['seq'] != self.last_seq+1):
                self.gop.clear(); self.gop_bytes = 0
            self.last_seq = meta['seq']
            if meta['keyframe'] or self.gop:
                if len(self.gop) >= P.MAX_GOP_AUS or self.gop_bytes+len(au) > P.MAX_GOP_BYTES:
                    self.gop.clear(); self.gop_bytes = 0
                else:
                    self.gop.append((meta, au)); self.gop_bytes += len(au)
            c = self.conn
            if c and not c.publish(meta, au): c.close()

    def _accept(self):
        while not self.stop_event.is_set():
            try: sock, _ = self.listener.accept()
            except socket.timeout: continue
            except OSError: break
            with self.lock:
                # Bound unauthenticated handshake threads as well as authenticated video memory.
                if len(self.pending) >= 4:
                    sock.close(); continue
                self.pending.add(sock)
            t = threading.Thread(target=self._serve, args=(sock,), daemon=True, name='worker-peer')
            self.threads = [x for x in self.threads if x.is_alive()]
            self.threads.append(t); t.start()

    def _serve(self, raw):
        sock, conn = raw, None
        try:
            raw.settimeout(5.)
            sock = self.context.wrap_socket(raw, server_side=True)
            sock.settimeout(8.)
            kind, hello = P.recv_message(sock)
            if kind != 'json' or hello.get('type') != 'hello' or type(hello.get('v')) is not int or hello['v'] != 1:
                raise ValueError('expected worker hello')
            worker_id = hello.get('worker_id')
            token = hello.get('token')
            if not isinstance(worker_id, str) or not 0 < len(worker_id) <= 256:
                raise ValueError('invalid worker identity')
            if not isinstance(token, str) or not hmac.compare_digest(token.encode(), self.token.encode()):
                raise ValueError('worker authentication failed')
            with self.lock:
                if self.conn is not None or self.stop_event.is_set(): raise ValueError('worker already connected')
                conn = _Connection(sock, worker_id)
                conn.control.append(dict(type='welcome', v=1))
                conn.stream(self.stream, tuple(self.gop))
                self.conn = conn
            self.on_state(dict(connected=True, worker_id=worker_id))
            writer = threading.Thread(target=conn.write, daemon=True, name='worker-writer'); writer.start()
            while not self.stop_event.is_set() and not conn.closed:
                kind, message = P.recv_message(sock)
                if kind != 'json': raise ValueError('workers cannot send video')
                typ = message.get('type')
                if typ == 'result':
                    result = P.validate_result(message.get('result'))
                    with self.lock: current = self.conn is conn and not conn.closed
                    if current: self.on_result(result)
                elif typ == 'state':
                    state = P.validate_state(message.get('state'))
                    with self.lock: current = self.conn is conn and not conn.closed
                    if current: self.on_state(state)
                elif typ == 'ping':
                    if not conn.control_message(dict(type='pong')): raise ValueError('control overflow')
                elif typ != 'pong': raise ValueError('unexpected worker message')
        except (OSError, ValueError, ConnectionError):
            if conn is None:
                try: P.send_message(sock, dict(type='error', error='worker authentication rejected'))
                except (OSError, ValueError): pass
        finally:
            if conn: conn.close()
            else: sock.close()
            with self.lock:
                self.pending.discard(raw)
                lost = conn is not None and self.conn is conn
                if lost: self.conn = None
            if lost: self.on_state(dict(connected=False))
