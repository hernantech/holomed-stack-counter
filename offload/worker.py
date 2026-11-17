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
from .campaign import RetryableCampaignError, is_campaign


def inference_period(settings):
    counting = settings['counter'] and not is_campaign(settings['mask_model'])
    return settings['count_period'] if counting else settings['mask_period']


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
    P.limit_unsent(raw)
    sock = raw
    try:
        sock = context.wrap_socket(raw, server_hostname=host)
        actual = hashlib.sha256(sock.getpeercert(binary_form=True)).hexdigest()
        if not hmac.compare_digest(actual, pin): raise ValueError('edge certificate fingerprint mismatch')
        sock.settimeout(8.)
        # The link's reader and writer threads share this socket: serialize every SSL call.
        return P.serialize_tls(sock)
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
                        if gen == self.generation:
                            if getattr(self.engine, 'campaign_model', None) or getattr(self.engine, 'engine_model', None):
                                self.last_state = self._state(stream)
                                self.emit(dict(type='state', state=self.last_state))
                            self.emit(dict(type='result', result=record))
                except RetryableCampaignError as e:
                    with self.cv:
                        if gen == self.generation:
                            self.last_state = dict(self._state(stream), ready=True, error=str(e))
                            self.emit(dict(type='state', state=self.last_state))
                    next_infer = time.monotonic() + e.retry_after
                    continue
                except Exception as e:
                    with self.cv:
                        if gen == self.generation:
                            self.last_state = self._state(stream, f'inference failed: {type(e).__name__}: {e}'[:500])
                            self.emit(dict(type='state', state=self.last_state))
                s = stream['settings']
                next_infer = start+inference_period(s)
        finally:
            self.engine.close()

    def close(self):
        with self.cv:
            self.stopped = True; self.generation += 1; self.pending = None; self.cv.notify_all()
        self.thread.join(timeout=1.)


class MultiWorkerRuntime:
    """Fair latest-frame scheduler; all feed model operations run on one thread."""
    def __init__(self, engine_factory, emit):
        self.engine_factory, self.emit = engine_factory, emit
        self.cv = threading.Condition()
        self.contexts, self.retired = {}, []
        self.counter, self.cursor, self.stopped = 0, 0, False
        self.on_action = lambda feed: None   # called with no lock held, after an action finished on a feed
        self.thread = threading.Thread(target=self._run, daemon=True, name='multi-cloud-inference')
        self.thread.start()

    def action(self, feed, action_id, value=None):
        if feed is None:
            raise ValueError('no handler for this action')
        with self.cv:
            context = self.contexts.get(feed)
            engine = context.get('engine') if context else None
            if engine is None or not context['state'].get('ready'):
                raise ValueError('no model is running on this feed')
            context['actions_inflight'] = context.get('actions_inflight', 0) + 1   # no new read starts meanwhile
        try:
            result = engine.action(action_id, value)
            with self.cv:   # only an action that took effect makes a running read stale; a refused one changes nothing
                context['action_epoch'] = context.get('action_epoch', 0) + 1
            try:
                self.on_action(feed)
            except Exception as exc:   # the action itself worked; do not report it as failed
                print(f'worker action cleanup failed: {type(exc).__name__}', flush=True)
            return result
        finally:
            with self.cv:
                context['actions_inflight'] -= 1
                self.cv.notify_all()

    @staticmethod
    def initial_state(stream):
        s, enabled = stream['settings'], stream.get('inference_enabled', True)
        return dict(stream_id=stream['stream_id'], session_id=stream['session_id'], config_epoch=stream['config_epoch'],
            inference_enabled=enabled, ready=not enabled, error=None,
            runtime=dict(masker='loading' if enabled else 'unused', counter='pending' if enabled and s['counter'] else 'off',
                         decoder='software' if enabled else 'passthrough'),
            models=dict(mask=dict(selected=s['mask_model'],active=None,options=[]),
                        counter=dict(selected=s['counter_heads'],active=None,options=[]),
                        device=dict(selected='cuda',running=None,options=[])),
            power=dict(state=s['power']),toggles=dict(counter=enabled and s['counter'],masks=enabled and s['masks']))

    def set_streams(self, streams):
        streams = P.validate_streams(streams)
        with self.cv:
            for feed in list(self.contexts)+[f for f in streams if f not in self.contexts]:
                previous = self.contexts.get(feed)
                stream = streams.get(feed)
                if previous and previous['stream'] == stream: continue
                if previous and previous.get('engine'): self.retired.append(previous['engine'])
                if stream is None:
                    self.contexts.pop(feed,None); continue
                self.counter += 1
                state = self.initial_state(stream)
                self.contexts[feed] = dict(stream=stream,generation=self.counter,pending=None,engine=None,
                    configure=stream.get('inference_enabled',True),next_infer=0.,state=state)
                self.emit(dict(type='state',state=state))
            self.cv.notify_all()

    def set_error(self,feed,error):
        with self.cv:
            c=self.contexts.get(feed)
            if not c:return
            c['external_error']=error
            c['state']=dict(c['state'],ready=False,error=error)
            self.emit(dict(type='state',state=c['state']))

    def reset_feed(self, feed):
        with self.cv:
            if feed not in self.contexts: return
            streams = {f: c['stream'] for f,c in self.contexts.items()}
            context = self.contexts.pop(feed)
            if context.get('engine'): self.retired.append(context['engine'])
        self.set_streams(streams)

    @property
    def pending_count(self):
        with self.cv:return sum(c['pending'] is not None for c in self.contexts.values())

    def submit(self, meta, bgr):
        with self.cv:
            c = self.contexts.get(meta['stream_id'])
            if not c or not c['stream'].get('inference_enabled',True) or P.identity(meta)!=P.identity(c['stream']):return
            c['pending'] = (dict(meta),bgr)
            self.cv.notify_all()

    def states(self):
        import copy
        with self.cv:return {feed:copy.deepcopy(c['state']) for feed,c in self.contexts.items()}

    def health(self, connected):
        feeds = self.states()
        ready = connected and bool(feeds) and all(not s.get('error') and
            (not s.get('inference_enabled',True) or s['ready'] or s['power'].get('state') in ('paused','off'))
            for s in feeds.values())
        return dict(ready=bool(ready),feeds=feeds,power=dict(state='running'),
                    error=next((s['error'] for s in feeds.values() if s.get('error')),None))

    def _current(self, feed, context):
        return self.contexts.get(feed) is context and not self.stopped

    def _run(self):
        try:
            while True:
                with self.cv:
                    while True:
                        if self.stopped:return
                        if self.retired:
                            engine=self.retired.pop(0);job=('close',engine);break
                        items=list(self.contexts.items())
                        eligible=[]
                        for offset in range(len(items)):
                            index=(self.cursor+offset)%len(items)
                            feed,c=items[index]
                            if c['configure'] or (not c.get('actions_inflight') and c['pending'] is not None and time.monotonic()>=c['next_infer']):
                                eligible.append((index,feed,c))
                        if eligible:
                            index,feed,c=eligible[0];self.cursor=(index+1)%len(items)
                            if c['configure']:c['configure']=False;job=('configure',feed,c)
                            else:
                                pending,c['pending']=c['pending'],None
                                job=('infer',feed,c,pending,c.get('action_epoch', 0))
                            break
                        self.cv.wait(.05)
                if job[0]=='close':
                    try:job[1].close()
                    except Exception:pass
                    continue
                _,feed,c,*rest=job
                stream=c['stream']
                try:
                    if job[0]=='configure':
                        engine=self.engine_factory(feed)
                        with self.cv:
                            if not self._current(feed,c):self.retired.append(engine);continue
                            c['engine']=engine
                        engine.configure(stream)
                        state=dict(engine.state(),inference_enabled=True)
                        state.update({k:stream[k] for k in ('stream_id','session_id','config_epoch')})
                        with self.cv:
                            if c.get('external_error'):state.update(ready=False,error=c['external_error'])
                            if self._current(feed,c):c['state']=state;self.emit(dict(type='state',state=state))
                    else:
                        meta,bgr=rest[0]
                        if not c['state']['ready']:continue
                        started=time.monotonic()
                        record=c['engine'].infer(bgr,meta)
                        s=stream['settings'];c['next_infer']=started+inference_period(s)
                        if record is None:continue
                        record=dict(record,v=1,frame=dict(width=1920,height=1080))
                        record.update({k:meta[k] for k in ('stream_id','session_id','config_epoch','seq','capture_monotonic_us')})
                        P.validate_result(record)
                        with self.cv:
                            if self._current(feed,c) and c.get('action_epoch', 0) == rest[1]:
                                if getattr(c['engine'], 'campaign_model', None) or getattr(c['engine'], 'engine_model', None):
                                    state=dict(c['engine'].state(), inference_enabled=True)
                                    state.update({k:stream[k] for k in ('stream_id','session_id','config_epoch')})
                                    c['state']=state
                                    self.emit(dict(type='state',state=state))
                                self.emit(dict(type='result',result=record))
                except RetryableCampaignError as e:
                    with self.cv:
                        if self._current(feed,c) and (not rest or c.get('action_epoch', 0) == rest[1]):
                            c['next_infer']=time.monotonic()+e.retry_after
                            c['state']=dict(c['state'],ready=True,error=str(e))
                            self.emit(dict(type='state',state=c['state']))
                except Exception as e:
                    with self.cv:
                        if self._current(feed,c) and (not rest or c.get('action_epoch', 0) == rest[1]):
                            c['state']=dict(c['state'],ready=False,error=f'{type(e).__name__}: {e}'[:500])
                            self.emit(dict(type='state',state=c['state']))
        finally:
            engines=self.retired+[c['engine'] for c in self.contexts.values() if c.get('engine')]
            for engine in engines:
                try:engine.close()
                except Exception:pass

    def close(self):
        with self.cv:self.stopped=True;self.cv.notify_all()
        self.thread.join(timeout=1.)


class GlobalPublisher:
    def __init__(self, source, emit):
        self.source, self.emit = source, emit
        self.connected(())

    def connected(self, caps):
        self.supported = 'display' in caps
        self.last = object()

    def tick(self):
        import copy
        display = self.source()
        if self.supported and display != self.last:
            self.emit(dict(type='display', display=copy.deepcopy(display)))
            self.last = copy.deepcopy(display)
        return display


class ActionHandler:
    """A bounded set of actions that never blocks the link reader."""
    def __init__(self, act, emit, limit=4):
        self.act, self.emit = act, emit
        self.slots = threading.BoundedSemaphore(limit)

    def handle(self, message):
        P.validate_action(message)
        if not self.slots.acquire(blocking=False):
            self.emit(dict(type='action_reply', id=message['id'], ok=False, error='the worker is busy'))
            return

        def work():
            try:
                try:
                    result = self.act(message['feed_id'], message['action'], message.get('value'))
                    reply = dict(type='action_reply', id=message['id'], ok=True)
                    if 'message' in result:
                        reply['message'] = result['message']
                    P.validate_action_reply(reply)
                except Exception as exc:
                    reply = dict(type='action_reply', id=message['id'], ok=False,
                                 error=(str(exc) or type(exc).__name__)[:200])
                self.emit(reply)
            finally:
                self.slots.release()
        threading.Thread(target=work, daemon=True, name='worker-action').start()


class _Call:
    """An edge command already queued on the link. wait() blocks for its reply, then forgets the command (also when it times out:
    a command still unsent then never goes out late)."""
    def __init__(self, outbox, command_id, waiter):
        self.outbox, self.command_id, self.waiter = outbox, command_id, waiter

    def wait(self, timeout):
        try:
            if not self.waiter['event'].wait(timeout):raise ValueError('edge command timed out')
            reply=self.waiter['reply']
            if not reply.get('ok'):raise ValueError(reply.get('error') or 'edge command rejected')
            return reply.get('result') or {}
        finally:
            with self.outbox.cv:
                self.outbox.pending.pop(self.command_id,None)
                self.outbox.items.pop(('command',self.command_id),None)


class _Outbox:
    def __init__(self):
        self.cv = threading.Condition()
        self.connected = False
        self.items, self.pending, self.streams = {}, {}, {}
        self.result_versions={}
        self.version=0
        self.latest_state = None
        self.health = lambda: self.latest_state

    def set_streams(self, streams):
        with self.cv:
            self.version+=1
            self.result_versions={feed:self.result_versions.get(feed,self.version)
                if self.streams.get(feed)==stream else self.version for feed,stream in streams.items()}
            self.streams = streams
            self.items = {key:message for key,message in self.items.items() if self._current(message)}

    def _current(self, message):
        if message['type'] not in ('state','result'):return True
        value=message[message['type']]
        stream=self.streams.get(value['stream_id'])
        return stream is not None and P.identity(stream)==P.identity(value)

    def emit(self, message):
        with self.cv:
            if not self.connected or not self._current(message): return
            value=message.get('state') or message.get('result') or {}
            key=(message['type'],message['id'] if message['type']=='action_reply' else value.get('stream_id'))
            self.items[key] = message
            if message['type'] == 'state': self.latest_state = message['state']
            self.cv.notify_all()

    def invalidate_feed(self, feed):
        with self.cv:
            self.version+=1
            if feed in self.streams:self.result_versions[feed]=self.version
            self.items.pop(('result',feed),None)

    def submit(self, feed, op, args):
        """Put a command on the link at once and return a _Call; wait() on it for the reply. Raises ValueError when it cannot be queued."""
        command=P.validate_command(dict(type='command',id=str(uuid.uuid4()),feed_id=feed,op=op,args=args))
        waiter=dict(event=threading.Event(),reply=None)
        with self.cv:
            if not self.connected:raise ValueError('edge worker link disconnected')
            if len(self.pending)>=8:raise ValueError('too many pending edge commands')
            self.pending[command['id']]=waiter
            self.items[('command',command['id'])]=command
            self.cv.notify_all()
        return _Call(self,command['id'],waiter)

    def request(self, feed, op, args, timeout=3.):
        return self.submit(feed, op, args).wait(timeout)

    def reply(self, message):
        if type(message.get('ok')) is not bool:raise ValueError('invalid command reply')
        if message['ok'] and not isinstance(message.get('result'),dict):raise ValueError('invalid command result')
        command_id=message.get('id')
        if not isinstance(command_id,(str,int)):raise ValueError('invalid command reply id')
        with self.cv:
            waiter=self.pending.get(command_id)
            if waiter:waiter['reply']=message;waiter['event'].set()

    def invalidate(self):
        with self.cv:
            self.items.clear(); self.latest_state = None;self.streams={}
            self.result_versions.clear()
            for waiter in self.pending.values():
                waiter['reply']=dict(ok=False,error='edge worker link disconnected');waiter['event'].set()
            self.cv.notify_all()

    def write(self, sock, stop):
        try:
            while not stop.is_set():
                with self.cv:
                    self.cv.wait_for(lambda: self.items or stop.is_set(), 2.)
                    if stop.is_set(): return
                    messages = [(message,self.result_versions.get((message.get('result') or {}).get('stream_id')))
                        for message in self.items.values()]; self.items.clear()
                for message,version in messages:
                    with self.cv:
                        current=self._current(message) and (message['type']!='result' or
                            version==self.result_versions.get(message['result']['stream_id']))
                        if current and message['type']=='result':
                            # Keep validation and bounded socket publication in the
                            # same critical section as per-feed invalidation.
                            P.send_message(sock,message)
                            continue
                    if current:P.send_message(sock,message)
                if not messages: P.send_message(sock, dict(type='ping'))
                write_status(self.connected, self.health())
        except (OSError, ValueError, ConnectionError) as exc:
            print(f'worker link write failed: {type(exc).__name__}', flush=True)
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


def validate_viewer_host(host):
    import ipaddress
    try:address=ipaddress.ip_address(host)
    except ValueError as e:raise ValueError('viewer host must be a literal loopback or Tailscale IP') from e
    if not address.is_loopback and address not in ipaddress.ip_network('100.64.0.0/10'):
        raise ValueError('viewer host must be loopback or Tailscale IP')
    return host


def run(args, engine=None, stop=None, engine_factory=None):
    from .media import AccessUnitDecoder
    from .inference import InferenceEngine
    from .cloud_portal import CloudPortal
    token = P.load_token(args.token_file)
    fingerprint = normalize_fingerprint(args.fingerprint)
    host, sep, port = args.edge.rpartition(':')
    if not sep or not host: raise ValueError('--edge must be HOST:PORT')
    port = int(port)
    stop = stop or threading.Event()
    deadline = time.monotonic()+args.duration if args.duration else None
    outbox = _Outbox()
    portal = CloudPortal(outbox.request)
    portal.on_reset=outbox.invalidate_feed
    supplied=[]
    def factory(feed):
        if engine_factory:return engine_factory(feed)
        if engine is not None:
            if supplied:raise ValueError('injected multi-feed inference requires engine_factory')
            supplied.append(True);return engine
        return InferenceEngine(args.synthetic,args.threads)
    notes=None                                           # the NoteBook, once viewers are served (below)
    def emit(message):
        with portal.dispatch_lock:
            if notes is not None and message['type']=='result':notes.decorate(message['result'])   # operator notes: the edge and every viewer get them
            if portal.on_message(message):outbox.emit(message)
    runtime = MultiWorkerRuntime(factory, emit)
    runtime.on_action = portal.clear_results
    # Circle mode: the servo needs frames and the worker link's `ptz` command; the engines are reset after Back.
    from .ptz_servo import PtzServo
    servo = PtzServo(portal, lambda feed, args: outbox.submit(feed, 'ptz', args))
    portal.ptz, portal.ptz_reset = servo, runtime.reset_feed
    servo.start()
    from .display import GlobalDisplay
    publisher = GlobalPublisher(GlobalDisplay(os.environ.get('HOLOMED_GLOBAL_DISPLAY_FILE')).get, outbox.emit)
    def health():
        portal.set_global_display(publisher.tick())
        portal.tick()
        return portal.health(runtime.health(outbox.connected))
    outbox.health=health
    viewers=getattr(args,'viewers',0)
    if viewers:
        from .viewer_portal import MultiViewerLink
        from .notes import NoteBook
        from .cloud_portal import canonical
        validate_viewer_host(getattr(args,'viewer_host','127.0.0.1'))
        notes=portal.notes=NoteBook(canonical=canonical,log=lambda line:print(line,flush=True))
        notes.on_ink=portal.publish_ink
        portal.link=MultiViewerLink(portal.feeds,portal,host=getattr(args,'viewer_host','127.0.0.1'),port=viewers,
            folder=getattr(args,'viewer_folder',None),max_clients=getattr(args,'max_viewers',8),server_name='Holomed cloud portal').start()
    if deadline:
        timer = threading.Timer(args.duration, stop.set); timer.daemon=True; timer.start()
    backoff = .25
    try:
        while not stop.is_set():
            sock = None
            session_stop = threading.Event()
            writer = None
            try:
                write_status(False,health())
                sock = pinned_connect(host, port, fingerprint)
                P.send_message(sock, dict(type='hello', v=1, token=token, worker_id=args.worker_id, result_ack=True, caps=['display']))
                kind, welcome = P.recv_message(sock)
                if kind != 'json' or welcome.get('type') != 'welcome' or welcome.get('v') != 1:
                    raise ValueError('edge rejected worker authentication')
                action_handler = ActionHandler(runtime.action,
                    lambda reply, ended=session_stop: outbox.emit(reply) if not ended.is_set() else None)
                outbox.connected = True;portal.set_connected(True)
                publisher.connected(welcome.get('caps', []))
                write_status(True,health())
                writer = threading.Thread(target=outbox.write, args=(sock, session_stop), daemon=True, name='cloud-writer'); writer.start()
                def cancel_socket(watched_sock=sock, watched_stop=session_stop):
                    while not watched_stop.wait(.1):
                        if stop.is_set():
                            try: watched_sock.shutdown(socket.SHUT_RDWR)
                            except OSError: pass
                            return
                watcher = threading.Thread(target=cancel_socket, daemon=True); watcher.start()
                decoders, streams, decode_errors = {}, {}, set()
                backoff = .25
                while not stop.is_set() and not session_stop.is_set():
                    kind, payload = P.recv_message(sock)
                    if kind == 'json':
                        typ = payload.get('type')
                        if typ in ('stream','streams'):
                            if typ=='stream':
                                stream=P.validate_stream(payload['stream']) if payload.get('stream') is not None else None
                                new={stream['stream_id']:stream} if stream else {};policy={}
                            else:
                                new=P.validate_streams(payload.get('streams'));policy=payload.get('policy')
                                if not isinstance(policy,dict):raise ValueError('invalid stream policy')
                            changed={feed for feed in streams.keys()|new.keys() if streams.get(feed)!=new.get(feed)}
                            outbox.set_streams(new);portal.set_streams(new,policy)
                            runtime.set_streams(new)
                            if notes is not None:
                                for feed in changed:notes.expire_feed(feed)   # new islands: the notes end with the old ones
                            for feed in changed:
                                decoders.pop(feed,None);decode_errors.discard(feed);servo.stream_changed(feed)
                                if feed in new and new[feed].get('inference_enabled',True):
                                    decoders[feed]=AccessUnitDecoder(new[feed]['codec'])
                            streams=new
                        elif typ=='portal':portal.set_portal_state(payload.get('state'))
                        elif typ=='result_ack':portal.on_result_ack(payload)
                        elif typ=='reply':outbox.reply(payload)
                        elif typ=='action' and 'display' in welcome.get('caps', []):action_handler.handle(payload)
                        elif typ == 'ping': outbox.emit(dict(type='pong'))
                        elif typ != 'pong': raise ValueError('unexpected edge message')
                    else:
                        meta, au = payload
                        stream=streams.get(meta['stream_id'])
                        if stream is None or P.identity(meta)!=P.identity(stream):continue
                        decoder=decoders.get(meta['stream_id'])
                        if decoder is None:
                            portal.publish_video(meta,au)
                            servo.on_video(meta['stream_id'],meta,au,stream['codec'])   # only a PTZ feed: decoded small, for the servo
                            continue  # preview/video-only feeds are never decoded or modeled
                        previous_reset = decoder.reset_count
                        error=None;frames=[]
                        try:
                            frames = decoder.decode(meta, au)
                        except Exception as e:
                            error=f'decode failed: {type(e).__name__}'
                            decode_errors.add(meta['stream_id'])
                        # Runtime emits hold this same condition. Invalidate the old
                        # context, cached labels and queued results before any new emit.
                        with runtime.cv:
                            if error or decoder.reset_count != previous_reset or (frames and meta['stream_id'] in decode_errors):
                                print('worker decoder reset: ' + ('decode failed' if error else 'frame discontinuity'), flush=True)
                                runtime.reset_feed(meta['stream_id']);portal.reset_feed(meta)
                                if not error:decode_errors.discard(meta['stream_id'])
                            portal.publish_video(meta,au)
                            if error:runtime.set_error(meta['stream_id'],error)
                            else:
                                held=portal.ptz_held(meta['stream_id'])   # no inference while the camera moves or is zoomed in
                                for metadata, bgr in frames:
                                    if not held:runtime.submit(metadata,bgr)
                                    if notes is not None:notes.remember(meta['stream_id'],metadata['seq'],bgr)   # stills of ink adds
                        servo.on_frames(meta['stream_id'],frames)
            except (OSError, ValueError, ConnectionError) as exc:
                # Exception text can contain credentials or source URLs. A class
                # distinguishes timeouts, TLS failures and framing errors safely.
                print(f'worker link read failed: {type(exc).__name__}', flush=True)
            finally:
                outbox.connected = False
                publisher.connected(())
                runtime.set_streams({});outbox.invalidate();portal.set_connected(False)
                if notes is not None:notes.expire_all()
                session_stop.set()
                with outbox.cv: outbox.cv.notify_all()
                if sock:
                    try: sock.shutdown(socket.SHUT_RDWR)
                    except OSError: pass
                    sock.close()
                if writer: writer.join(timeout=1.)
                write_status(False,health())
            if deadline and time.monotonic() >= deadline: break
            stop.wait(backoff); backoff = min(backoff*2, 10.)
    finally:
        servo.close()
        runtime.close()
        if portal.link:portal.link.stop()
        if notes is not None:notes.close()
        if deadline: timer.cancel()
        write_status(False,health())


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
    parser.add_argument('--viewers',type=int,default=0,metavar='PORT',help='optional cloud viewer listener; default disabled')
    parser.add_argument('--viewer-host',default='127.0.0.1')
    parser.add_argument('--viewer-folder')
    parser.add_argument('--max-viewers',type=int,default=8)
    args = parser.parse_args(argv)
    if not 0<=args.viewers<=65535:parser.error('--viewers requires a port from 0 to65535')
    if args.max_viewers<1 or args.max_viewers>128:parser.error('--max-viewers must be1..128')
    if args.viewers:
        try:validate_viewer_host(args.viewer_host)
        except ValueError as e:parser.error(str(e))
    if args.threads is not None and args.threads < 1: parser.error('--threads must be positive')
    if args.duration is not None and args.duration <= 0: parser.error('--duration must be positive')
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, lambda *_: stop.set())
    try: run(args, stop=stop)
    except ValueError as e: parser.error(str(e))


if __name__ == '__main__': main()
