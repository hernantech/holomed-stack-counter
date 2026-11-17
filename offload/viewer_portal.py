"""One v1 video stream per authenticated viewer, with independent feed focus.

No worker, edge, inference or encoder imports. Feed providers own their bounded
GOP cache; the existing tablet link owns TLS, pairing and bounded client queues.

A viewer that states decode limits (tablet_link.decode_limits) below a feed's
native video gets the feed's reduced stream instead, when the feed offers one:
reduced_video_info() (None when it cannot), reduced_since_key() and
set_reduced_viewers(n) (it encodes only while n > 0). Feeds without these keep
every viewer on the native stream.
"""
import collections
import copy
import json
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

ALIASES = {'cam102': 'ptz5x', 'cam129': 'ptz20x'}


class MultiViewerLink:
    def __init__(self, feeds, controller, host='127.0.0.1', port=8770,
                 folder=None, max_clients=8, server_name='Holomed portal', log=None):
        gui = str(Path(__file__).resolve().parents[1] / 'mac/gui')
        if gui not in sys.path:
            sys.path.insert(0, gui)
        import tablet_link
        self.feeds, self.controller, self.tl = feeds, controller, tablet_link
        self.route_lock = threading.RLock()
        self.generations = collections.defaultdict(int)
        self.publications = collections.defaultdict(int)   # (feed_id, 'native' | 'reduced')
        self._link = tablet_link.TabletLink(
            SimpleNamespace(src=None), host=host, port=port,
            folder=str(folder or Path.home() / '.holomed/viewer_portal'),
            max_clients=max_clients, server_name=server_name, video='passthrough', log=log or print)
        # Reuse the listener/client primitives, replacing stream-specific hooks.
        for name in ('on_auth', 'on_close', 'command', '_json_loop', '_encoder_need'):
            setattr(self._link, name, getattr(self, name))

    def __getattr__(self, name):
        return getattr(self._link, name)

    def start(self):
        self._link.start()
        return self

    def stop(self):
        self._link.stop()

    def _encoder_need(self):
        pass  # This router relays compressed video and never starts an encoder.

    def _default_feed(self):
        priority = self.controller.portal_state().get('policy', {}).get('priority_feed')
        return priority if priority in self.feeds else next(iter(self.feeds), None)

    def _selected(self, c):
        return getattr(c, 'feed_id', None)

    @staticmethod
    def _variant(c):
        return getattr(c, 'variant', 'native')

    def _variant_for(self, c, feed, native):
        """('reduced', its video) when c stated decode limits that the feed's native video exceeds and the feed offers a
        smaller stream; else ('native', native). Calls the provider: never under route_lock."""
        if feed is None or not getattr(c, 'decode', None) or not callable(getattr(feed, 'reduced_video_info', None)):
            return 'native', native
        if self.tl.decodes(c.decode, native.get('codec'), native.get('w') or 0, native.get('h') or 0):
            return 'native', native
        reduced = feed.reduced_video_info()
        return ('reduced', reduced) if reduced else ('native', native)

    def _sync_reduced(self, fids):
        """Tell each feed how many viewers want its reduced stream. Never under route_lock."""
        with self.route_lock:
            authed = self._authed()
            counts = {fid: sum(1 for c in authed if self._selected(c) == fid and self._variant(c) == 'reduced' and c.want_video)
                      for fid in fids if fid in self.feeds}
        for fid, n in counts.items():
            setter = getattr(self.feeds[fid], 'set_reduced_viewers', None)
            if callable(setter):
                setter(n)

    def _state(self, c):
        # Never hold route_lock across provider calls: an edge producer may hold
        # its own feed lock while publishing video back into this router.
        fid = self._selected(c)
        feed = self.feeds.get(fid)
        try:
            state = dict(feed.state()) if feed else {'error': 'viewed feed unavailable'}
        except Exception as exc:
            state = {'error': str(exc)[:300]}
        state.pop('tablet', None)
        state.pop('resources', None)
        state['feed_id'] = fid
        state['portal'] = copy.deepcopy(self.controller.portal_state())
        state['link'] = self.status(public=True)
        state.pop('notes', None)
        notes = getattr(self.controller, 'notes_state', None)
        notes = notes(fid) if notes else None
        if notes is not None:
            state['notes'] = notes            # only this (the H100 portal's) link: a tablet without it offers no Note control
        state.pop('ink', None)
        ink = getattr(self.controller, 'ink_state', None)
        ink = ink(fid) if ink else None
        if ink is not None:
            state['ink'] = ink                # shared freehand ink of the viewed feed (docs/display.md (f)); H100 link only
        state.pop('display', None)
        source = getattr(self.controller, 'global_display', None)
        display = source() if source else None
        if display is not None:
            state['display'] = copy.deepcopy(display)
        state.pop('ptz', None)
        ptz = getattr(self.controller, 'ptz_state', None)      # circle mode (cloud portal): absent where no feed has PTZ
        ptz = ptz() if ptz else None
        if ptz:
            state['ptz'] = ptz
        return state

    def _welcome(self, c, video=None):
        if video is None:
            feed = self.feeds.get(self._selected(c))
            video = feed.video_info() if feed else dict(codec='h264', w=0, h=0, fps=0, passthrough=True)
        return dict(t='welcome', v=self.tl.PROTO, server=self.server_name,
                    feed_id=self._selected(c), video=video, frame=dict(w=1920, h=1080))

    def _labels(self, fid, record=None):
        return dict(record or dict(seq=0, stacks=[], instances=[]), t='labels', feed_id=fid)

    def _flush(self, c):
        with c.lock:
            c.vid.clear()
            c.need_key = True
            c.ctl = collections.deque(x for x in c.ctl if json.loads(x).get('t') not in ('welcome', 'labels', 'state'))

    def _focus(self, c, fid):
        previous = self._selected(c)
        for _ in range(3):
            with self.route_lock:
                feed = self.feeds.get(fid)
                generation = self.generations[fid]
                if feed is None:
                    raise ValueError(f'unknown/unavailable feed {fid!r}')
            native, labels = feed.video_info(), feed.latest_labels()
            variant, video = self._variant_for(c, feed, native)
            # State needs the desired focus, without changing the live client's
            # selection before its welcome and queue flush are ready.
            state = self._state(SimpleNamespace(feed_id=fid))
            with self.route_lock:
                if self.feeds.get(fid) is not feed or generation != self.generations[fid]:
                    continue
                c.feed_id, c.variant = fid, variant
                c.focus_generation = getattr(c, 'focus_generation', 0) + 1
                self._flush(c)
                c.send_json(self._welcome(c, video))
                c.send_json(dict(t='state', **state))
                c.send_json(self._labels(fid, labels))
                break
        else:
            raise ValueError('feed changing; retry selection')
        self.start_video(c)
        self._sync_reduced({previous, fid})

    def on_auth(self, c):
        fid = self._default_feed()
        if fid is None:
            c.feed_id = None
            c.send_json(self._welcome(c))
            c.send_json(dict(t='state', **self._state(c)))
            c.send_json(self._labels(None))
            return
        self._focus(c, fid)

    def on_close(self, c, why):
        self.tl.TabletLink.on_close(self._link, c, why)
        self._sync_reduced({self._selected(c)})

    def start_video(self, c):
        with self.route_lock:
            fid, variant = self._selected(c), self._variant(c)
            feed = self.feeds.get(fid)
            generation = self.generations[fid], getattr(c, 'focus_generation', 0)
            publication = self.publications[fid, variant]
            if feed is None or not c.want_video:
                return
        gop = feed.reduced_since_key() if variant == 'reduced' else feed.since_key()
        with self.route_lock:
            if (fid != self._selected(c) or self.feeds.get(fid) is not feed or variant != self._variant(c) or
                    generation != (self.generations[fid], getattr(c, 'focus_generation', 0))):
                return
            if publication != self.publications[fid, variant]:
                # A live AU arrived after the snapshot boundary. Replacing the
                # queue would erase it and replay an incomplete reference chain.
                # Preserve a live GOP if its key arrived; otherwise need_key
                # remains set and the existing bounded client waits for one.
                return
            with c.lock:
                c.vid.clear()
                c.need_key = True
            for item in gop:
                c.offer_video(*item)

    def publish_video(self, feed_id, seq, pts, key, au):
        self._publish(feed_id, 'native', seq, pts, key, au)

    def publish_reduced_video(self, feed_id, seq, pts, key, au):
        self._publish(feed_id, 'reduced', seq, pts, key, au)

    def _publish(self, feed_id, variant, seq, pts, key, au):
        with self.route_lock:
            self.publications[feed_id, variant] += 1
            for c in self._authed():
                if self._selected(c) == feed_id and self._variant(c) == variant:
                    c.offer_video(seq, pts, key, au)

    def publish_labels(self, feed_id, record):
        with self.route_lock:
            msg = self._labels(feed_id, record)
            for c in self._authed():
                if self._selected(c) == feed_id:
                    c.send_json(msg)

    def publish_ink(self, feed_id):
        """The feed's ink changed: send its state (which carries `ink`) to every viewer of the feed at once."""
        with self.route_lock:
            clients = [c for c in self._authed() if self._selected(c) == feed_id]
        if not clients:
            return
        state = self._state(SimpleNamespace(feed_id=feed_id))
        with self.route_lock:
            for c in clients:
                if self._selected(c) == feed_id:
                    c.send_json(dict(t='state', **state))

    def reset_feed(self, feed_id):
        with self.route_lock:
            self.generations[feed_id] += 1
            generation = self.generations[feed_id]
            # Flush immediately; provider snapshots may briefly wait for a feed
            # lock, but no old queued overlays survive this invalidation.
            clients = [c for c in self._authed() if self._selected(c) == feed_id]
            for c in clients:
                self._flush(c)
        feed = self.feeds.get(feed_id)
        native = feed.video_info() if feed else dict(codec='h264', w=0, h=0, fps=0, passthrough=True)
        variants = {id(c): self._variant_for(c, feed, native) for c in clients}
        state = self._state(SimpleNamespace(feed_id=feed_id))
        with self.route_lock:
            if generation != self.generations[feed_id]:
                return
            for c in clients:
                if self._selected(c) == feed_id:
                    self._flush(c)
                    c.variant, video = variants[id(c)]
                    c.send_json(self._welcome(c, video))
                    c.send_json(self._labels(feed_id))
                    c.send_json(dict(t='state', **state))
        self._sync_reduced({feed_id})

    def refresh_variants(self):
        """Move viewers whose right stream changed (the native size became known, or a reduced encoder failed or became
        available) to it: a new welcome and a fresh start at a keyframe. Run once a second by the JSON loop."""
        for c in self._authed():
            fid = self._selected(c)
            feed = self.feeds.get(fid)
            if feed is None or not getattr(c, 'decode', None):
                continue
            try:
                if self._variant_for(c, feed, feed.video_info())[0] != self._variant(c):
                    self._focus(c, fid)
            except Exception:
                pass                                         # a feed mid-change: the next pass retries

    def _json_loop(self):
        while not self.stop_ev.wait(1):
            self.refresh_variants()
            for c in self._authed():
                fid, focus = self._selected(c), getattr(c, 'focus_generation', 0)
                generation = self.generations[fid]
                try:
                    state = self._state(c)
                    with self.route_lock:
                        if (fid == self._selected(c) and focus == getattr(c, 'focus_generation', 0)
                                and generation == self.generations[fid]):
                            c.send_json(dict(t='state', **state))
                except Exception as exc:
                    c.send_json(dict(t='state', error=str(exc)[:300]))

    def status(self, public=False):
        with self.route_lock:
            clients = [dict(c.status(), feed_id=self._selected(c), variant=self._variant(c)) for c in self._authed()]
            state = dict(on=True, host=self.host, port=self.port, video_mode='passthrough',
                         fingerprint=self.trust.fingerprint, paired=len(self.trust.devices), clients=clients,
                         feeds={fid: dict(viewers=sum(c['feed_id'] == fid for c in clients),
                                          reduced=sum(c['feed_id'] == fid and c['variant'] == 'reduced' for c in clients))
                                for fid in self.feeds})
            if not public:
                state.update(code=self.trust.code, addresses=self._addresses())
            return state

    def command(self, c, m):
        reply = dict(t='reply', id=m.get('id'), ok=True)
        try:
            op, args = m.get('op'), m.get('args') or {}
            if not isinstance(args, dict):
                raise ValueError('command args must be an object')
            if op == 'source':
                fid = args.get('kind')
                self._focus(c, ALIASES.get(fid, fid))
            elif op == 'video':
                with self.route_lock:
                    c.want_video = bool(args.get('on', True))
                    self._flush(c)
                if c.want_video:
                    self.start_video(c)
                self._sync_reduced({self._selected(c)})
            elif op == 'state':
                reply['state'] = self._state(c)
            elif op in ('annotate', 'ink'):       # operator notes and shared ink: answered by the controller, never forwarded
                handler = getattr(self.controller, op, None)
                if handler is None:
                    raise ValueError('notes are not available' if op == 'annotate' else 'ink is not available')
                dev = getattr(c, 'device', None) or {}
                reply.update(handler(args, dict(id=dev.get('id'), name=dev.get('name'), kind=dev.get('device')), m.get('id')))
            else:
                result = self.controller.command(self._selected(c), op, args)
                if not isinstance(result, dict):
                    raise ValueError('controller returned invalid command result')
                reply.update({k: v for k, v in result.items() if k not in ('t', 'id', 'ok', 'error')})
        except Exception as exc:
            reply.update(ok=False, error=str(exc)[:300])
        return reply
