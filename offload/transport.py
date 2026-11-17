"""Dedicated authenticated worker server. Camera callbacks only enqueue bounded data."""
import collections
import copy
import queue
import hmac
import socket
import threading
import time
import uuid

from . import protocol as P

ACTION_TIMEOUT_S = 2.5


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

    def streams(self, streams, policy, changed, replay=()):
        with self.cv:
            self.video = collections.deque((m, au) for m, au in self.video if m['stream_id'] not in changed)
            self.nbytes = sum(len(au) for _, au in self.video)
            self.control = collections.deque(x for x in self.control if x.get('type') not in ('stream', 'streams'))
            self.control.append(dict(type='streams', streams=streams, policy=policy))
            groups = {}
            for meta, au in replay: groups.setdefault(meta['stream_id'], []).append((meta, au))
            for packets in groups.values():
                size = sum(len(au) for _, au in packets)
                # Replay each complete GOP or wait for that feed's next keyframe.
                if len(self.video)+len(packets) > P.MAX_AUS or self.nbytes+size > P.MAX_QUEUE_BYTES: continue
                self.video.extend(packets); self.nbytes += size
            self.cv.notify()

    def coalesce(self, message):
        with self.cv:
            self.control = collections.deque(x for x in self.control if (x.get('type'),x.get('stream_id')) != (message['type'],message.get('stream_id')))
            if len(self.control) >= 16: return False
            self.control.append(message); self.cv.notify()
            return True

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
        except (OSError, ValueError, ConnectionError) as exc:
            print(f'edge worker write failed: {type(exc).__name__}', flush=True)
            self.close()


class WorkerServer:
    def __init__(self, host, port, ssl_context, token, on_result, on_state=None, log=None, on_command=None, on_display=None):
        self.host, self.port, self.context = host, port, ssl_context
        self.token = P.validate_token(token)
        self.on_result, self.on_state, self.log = on_result, on_state or (lambda s: None), log or (lambda s: None)
        self.lock = threading.RLock()
        self.display_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.conn, self.stream = None, None
        self.gop, self.gop_bytes, self.last_seq = collections.deque(), 0, None
        self.threads, self.pending = [], set()
        self.listener = None
        self.on_command = on_command
        self.on_display = on_display or (lambda display: None)
        self.streams, self.policy, self.portal_state = {}, {}, None
        self.gops, self.gop_sizes, self.last_seqs = {}, {}, {}
        self.multiplex = False
        self.actions = {}
        self.commands = queue.Queue(maxsize=8)

    def request_action(self, feed_id, action_id, value=None, timeout=ACTION_TIMEOUT_S):
        message = dict(type='action', id=str(uuid.uuid4()), feed_id=feed_id, action=action_id)
        if value is not None:
            message['value'] = value
        P.validate_action(message)
        waiter = dict(event=threading.Event(), reply=None)
        with self.lock:
            conn = self.conn
            if conn is None or conn.closed:
                raise ValueError('no worker is connected')
            if 'display' not in getattr(conn, 'caps', ()):
                raise ValueError('this worker does not support actions')
            if len(self.actions) >= 8:
                raise ValueError('too many actions in flight')
            waiter['conn'] = conn
            self.actions[message['id']] = waiter
            if not conn.control_message(message):
                self.actions.pop(message['id'], None)
                raise ValueError('worker disconnected')
        try:
            if not waiter['event'].wait(timeout):
                raise ValueError('the worker did not answer')
            reply = waiter['reply']
            if not reply['ok']:
                raise ValueError(reply['error'])
            return {'message': reply['message']} if 'message' in reply else {}
        finally:
            with self.lock:
                self.actions.pop(message['id'], None)

    def start(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind((self.host, self.port)); self.listener.listen(4); self.listener.settimeout(.25)
        self.port = self.listener.getsockname()[1]
        t = threading.Thread(target=self._accept, daemon=True, name='worker-accept')
        self.threads.append(t); t.start()
        t = threading.Thread(target=self._commands, daemon=True, name='worker-commands')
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
            self.multiplex = False
            self.stream = stream
            self.streams = {stream['stream_id']: stream} if stream else {}
            self.gops = {feed: collections.deque() for feed in self.streams}
            self.gop_sizes = {feed: 0 for feed in self.streams}
            self.last_seqs.clear()
            if self.conn: self.conn.stream(stream)

    def set_streams(self, streams, policy):
        streams = P.validate_streams(streams)
        if not isinstance(policy, dict): raise ValueError('invalid policy')
        P._json(policy, P.MAX_METADATA)
        policy = copy.deepcopy(policy)
        with self.lock:
            changed = {feed for feed in self.streams.keys() | streams.keys()
                       if self.streams.get(feed) != streams.get(feed)}
            self.multiplex = True
            self.stream, self.streams, self.policy = None, streams, policy
            for feed in changed:
                self.gops.pop(feed, None); self.gop_sizes.pop(feed, None); self.last_seqs.pop(feed, None)
            for feed in streams:
                self.gops.setdefault(feed, collections.deque()); self.gop_sizes.setdefault(feed, 0)
            if self.conn: self.conn.streams(streams, policy, changed)

    def set_portal_state(self, state):
        if not isinstance(state, dict): raise ValueError('invalid portal state')
        P._json(state, P.MAX_JSON)
        with self.lock:
            self.portal_state = copy.deepcopy(state)
            if self.conn and not self.conn.coalesce(dict(type='portal', state=self.portal_state)): self.conn.close()

    def publish(self, meta, au):
        P.validate_meta(meta)
        if not isinstance(au, bytes) or not 0 < len(au) <= P.MAX_AU: raise ValueError('invalid AU')
        meta = dict(meta)
        with self.lock:
            feed = meta['stream_id']
            stream = self.streams.get(feed)
            if not stream or P.identity(meta) != P.identity(stream): return
            ordinal = meta.get('decode_seq', meta['seq'])
            gop = self.gops[feed]
            if meta['keyframe'] or (feed in self.last_seqs and ordinal != self.last_seqs[feed]+1):
                gop.clear(); self.gop_sizes[feed] = 0
            self.last_seqs[feed] = ordinal
            if meta['keyframe'] or gop:
                if len(gop) >= P.MAX_GOP_AUS or self.gop_sizes[feed]+len(au) > P.MAX_GOP_BYTES:
                    gop.clear(); self.gop_sizes[feed] = 0
                else:
                    gop.append((meta, au)); self.gop_sizes[feed] += len(au)
            c = self.conn
            if c and not c.publish(meta, au):
                if not c.closed:
                    print('edge worker disconnected: video queue overflow', flush=True)
                c.close()

    def _commands(self):
        while not self.stop_event.is_set():
            try: conn, message = self.commands.get(timeout=.2)
            except queue.Empty: continue
            with self.lock: current = self.conn is conn and not conn.closed
            if not current: continue
            reply = dict(type='reply', id=message['id'])
            try:
                if self.on_command is None: raise ValueError('edge commands unavailable')
                result = self.on_command(message['feed_id'], message['op'], message['args'])
                if not isinstance(result, dict): raise ValueError('invalid command response')
                P._json(result, P.MAX_METADATA)
                reply.update(ok=True, result=result)
            except Exception as e:
                reply.update(ok=False, error=str(e)[:500])
            if not conn.control_message(reply): conn.close()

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
            P.limit_unsent(raw)   # replies to the worker's commands must not queue behind a long video backlog in the kernel
            raw.settimeout(5.)
            sock = self.context.wrap_socket(raw, server_side=True)
            sock = P.serialize_tls(sock)  # reader here + worker-writer thread on one SSL socket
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
                result_ack = hello.get('result_ack') is True
                conn = _Connection(sock, worker_id)
                conn.caps = hello.get('caps', []) if isinstance(hello.get('caps', []), list) else []
                conn.control.append(dict(type='welcome', v=1, caps=['display']))
                if self.multiplex:
                    replay = [(m, au) for gop in self.gops.values() for m, au in gop]
                    conn.streams(self.streams, self.policy, set(self.streams), replay)
                else:
                    replay = tuple(next(iter(self.gops.values()), ()))
                    conn.stream(self.stream, replay)
                if self.portal_state is not None: conn.coalesce(dict(type='portal', state=self.portal_state))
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
                    if current:
                        accepted = self.on_result(result) is True
                        if result_ack:
                            # Capture timestamps and this clock both belong to the edge.
                            # Cloud charges the entire result round trip against this budget.
                            with self.lock: stream=self.streams.get(result['stream_id'])
                            window=(stream or {}).get('stale_after',10.)
                            remaining=max(0.,window-(time.monotonic()-result['capture_monotonic_us']/1e6))
                            ack={k:result[k] for k in ('stream_id','session_id','config_epoch','seq','capture_monotonic_us','uid')}
                            ack.update(type='result_ack',accepted=accepted,remaining_seconds=min(window,remaining) if accepted else 0.)
                            if not conn.coalesce(ack):raise ValueError('control overflow')
                elif typ == 'state':
                    state = P.validate_state(message.get('state'))
                    with self.lock: current = self.conn is conn and not conn.closed
                    if current: self.on_state(state)
                elif typ == 'display':
                    display = message.get('display')
                    try:
                        if display is not None:
                            P.validate_display(display, scope='state')
                    except ValueError as exc:
                        self.log(f'display dropped: {exc}')
                        display = None
                    with self.display_lock:
                        with self.lock:
                            current = self.conn is conn and not conn.closed
                        if current:
                            self.on_display(display)
                elif typ == 'action_reply':
                    P.validate_action_reply(message)
                    with self.lock:
                        waiter = self.actions.get(message['id'])
                        if waiter and waiter['conn'] is conn:
                            waiter['reply'] = message
                            waiter['event'].set()
                elif typ == 'command':
                    command = P.validate_command(message)
                    try: self.commands.put_nowait((conn, command))
                    except queue.Full:
                        if not conn.control_message(dict(type='reply', id=command['id'], ok=False, error='command queue full')):
                            raise ValueError('control overflow')
                elif typ == 'ping':
                    if not conn.control_message(dict(type='pong')): raise ValueError('control overflow')
                elif typ != 'pong': raise ValueError('unexpected worker message')
        except (OSError, ValueError, ConnectionError) as exc:
            print(f'edge worker read failed: {type(exc).__name__}', flush=True)
            if conn is None:
                try: P.send_message(sock, dict(type='error', error='worker authentication rejected'))
                except (OSError, ValueError): pass
        finally:
            if conn: conn.close()
            else: sock.close()
            with self.display_lock:
                with self.lock:
                    self.pending.discard(raw)
                    lost = conn is not None and self.conn is conn
                    if lost:
                        self.conn = None
                        for waiter in self.actions.values():
                            if waiter['conn'] is conn:
                                waiter['reply'] = dict(ok=False, error='worker disconnected')
                                waiter['event'].set()
                if lost:
                    self.on_display(None)
            if lost: self.on_state(dict(connected=False))
