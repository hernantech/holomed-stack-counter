"""Three-feed site portal: independent local focus, global uplink/compute policy."""
import argparse
import collections
from contextlib import ExitStack
import copy
from pathlib import Path
import signal
import threading
import time

from . import protocol as P
from . import ptz
from .edge import ALIASES, DEFAULT_FEEDS, EdgeGateway, SyntheticSource, tablet_module
from .policy import FEED_IDS, forwarded_feeds, normalize_policy, profile_for, profile_settings
from .uplink import UplinkRendition
from .source_config import (SourceConfigStore, apply_saved_sources, normalize_source,
                            private_rtsp_source, public_source, sanitize_diagnostics, sanitize_source)


def identity(descriptor):
    return tuple(descriptor[k] for k in ('stream_id', 'session_id', 'config_epoch'))


class _WorkerProxy:
    def __init__(self, portal): self.portal = portal
    def set_stream(self, descriptor): self.portal.wake.set()
    def publish(self, meta, au): self.portal.worker.publish(meta, au)


class _LocalViewer:
    def __init__(self, feed): self.feed = feed
    def _on_au(self, *args):
        viewer = self.feed.portal.viewer
        if viewer: viewer.publish_video(self.feed.feed_id, *args)
    def on_result(self, result):
        viewer = self.feed.portal.viewer
        if viewer: viewer.publish_labels(self.feed.feed_id, result)
    def reset_stream(self, empty):
        # Camera threads cannot call provider snapshots spanning other feeds.
        with self.feed.viewer_lock:                      # no pre-reset GOP for a viewer that joins the reduced stream
            self.feed.viewer_gop.clear(); self.feed.viewer_gop_bytes = 0
        self.on_result(empty)
        self.feed.needs_view_reset = True
        self.feed.portal.wake.set()


class _PreparedPath:
    """Candidate uplink with its own identity/cache; the applied path stays live."""
    def __init__(self, feed, desired, base):
        self.feed, self.desired, self.base = feed, desired, base
        self.descriptor = copy.deepcopy(base)
        if feed.path_signature != desired: self.descriptor['config_epoch'] += 1
        self.rendition, self.closed = None, False
        self.gop, self.gop_bytes = collections.deque(), 0

    def encoded(self, seq, capture, key, au, decode_seq):
        feed = self.feed
        with feed.lock:
            if self.closed: return
            if feed.preparation is self:
                meta = {k: self.descriptor[k] for k in ('stream_id', 'session_id', 'config_epoch')}
                meta.update(seq=seq, capture_monotonic_us=capture, keyframe=key, decode_seq=decode_seq)
                if key: self.gop.clear(); self.gop_bytes = 0
                if key or self.gop:
                    self.gop.append((meta, au)); self.gop_bytes += len(au)
                    if len(self.gop) > 200 or self.gop_bytes > 16 * 1024 * 1024:
                        self.gop.clear(); self.gop_bytes = 0
            elif feed.rendition is self.rendition:
                feed.encoded(identity(self.descriptor), seq, capture, key, au, decode_seq)
        feed.portal.wake.set()

    def close(self):
        with self.feed.lock: self.closed = True
        if self.rendition: self.rendition.close()


class PortalFeed(EdgeGateway):
    def __init__(self, portal, feed_id, spec):
        self.portal, self.feed_id, self.spec = portal, feed_id, spec
        self.profile, self.inference_enabled, self.path_signature = None, False, None
        self.rendition, self.rendition_identity = None, None
        self.preparation = None
        self.cloud_gop, self.gop_bytes = collections.deque(), 0
        self.source_error, self.needs_view_reset = None, False
        self.retiring_source, self.replacement_spec = None, None
        # Local viewers that cannot decode the native video (their stated decode limits) get a 1080p H.264 copy, encoded
        # from the frames the source already decodes while such a viewer watches. The native stream, the uplink and the
        # recording never change. Encoders start and stop on the orchestrator thread (maintain_viewer_rendition).
        self.viewer_rendition, self.viewer_token, self.viewer_error, self.viewer_demand = None, None, None, 0
        self.viewer_gop, self.viewer_gop_bytes, self.viewer_lock = collections.deque(), 0, threading.Lock()
        super().__init__(_WorkerProxy(portal), folder=str(portal.folder / feed_id), stale_after=portal.stale_after)
        self.src_kind = feed_id
        self.viewer = _LocalViewer(self)

    def publish(self, fanout, seq, capture, key, au):
        with self.lock:
            if self.stopped or fanout is not self.fanout: return
            self.viewer._on_au(seq, capture, key, au)
            native = dict(stream_id=self.feed_id, session_id=self.session_id, config_epoch=self.config_epoch,
                          seq=seq, capture_monotonic_us=capture, keyframe=key)
            self.rec.offer('video', (dict(native, codec=self.src.passthrough_codec), au))
            if self.profile == 'native': self._cloud_publish(native, au)
        self.portal.wake.set()

    def _cloud_publish(self, meta, au):
        # Called with own gateway lock, never the portal lock. Descriptor maps are
        # atomically replaced by the orchestrator before publishing is enabled.
        current = self.portal.active_descriptors.get(self.feed_id)
        if current is None or identity(meta) != identity(current) or not self._current(meta): return
        if self.need_key and not meta['keyframe']: return
        self.need_key = False
        self.portal.worker.publish(meta, au)
        self.provenance[meta['seq']] = meta['capture_monotonic_us']
        while len(self.provenance) > 1024: self.provenance.popitem(last=False)

    def on_frame(self, frame, receipt, source):
        if source is self.src:
            rendition, preparation, viewer = self.rendition, self.preparation, self.viewer_rendition
            if rendition is not None: rendition.push(frame, source.seq, int(receipt * 1e6))
            if preparation is not None and preparation.rendition is not None:
                preparation.rendition.push(frame, source.seq, int(receipt * 1e6))
            if viewer is not None: viewer.push(frame, source.seq, int(receipt * 1e6))
        self.portal.wake.set()

    # ---- the reduced stream for local viewers (FeedView.reduced_*; offload.viewer_portal)
    def viewer_video_info(self):
        """The reduced stream's video, or None when this feed cannot offer it (no source size yet, or its encoder failed on
        this source)."""
        src = self.src
        st = getattr(src, 'stream', {}) or {}
        if self.viewer_error or not st.get('width') or not st.get('height'): return None
        try: s = profile_settings('viewer', st['width'], st['height'])
        except ValueError: return None
        fps = min(s['fps'], max(1, int(getattr(src, 'nominal_fps', 0) or s['fps'])))
        # cv2 / PyAV BGR -> I420 in both uplink encoders: BT.601, limited range
        return dict(codec='h264', w=s['width'], h=s['height'], fps=fps, matrix='bt601', range='limited', passthrough=False)

    def set_viewer_demand(self, n):
        self.viewer_demand = max(0, int(n))
        self.portal.wake.set()

    def maintain_viewer_rendition(self):
        """Orchestrator thread: an encoder exactly while a viewer wants the reduced stream and the source can feed it."""
        want = self.viewer_demand > 0 and self.src is not None and not self.viewer_error
        current = self.viewer_rendition
        if current is not None:
            error = current.status()['error']
            if error: self.viewer_error = ('local viewer encoder: ' + str(error))[:300]
            if error or not want: self.close_viewer_rendition()
            return
        info = self.viewer_video_info() if want else None
        if info is None: return
        st, token = self.src.stream, object()
        try:
            rendition = UplinkRendition('viewer', st['width'], st['height'], info['fps'],
                lambda seq, capture, key, au, ordinal: self._viewer_encoded(token, seq, capture, key, au),
                mode=self.portal.encoder_mode, encoder_factory=self.portal.encoder_factory)
        except Exception as exc:
            self.viewer_error = ('local viewer encoder: ' + str(exc))[:300]
            return
        with self.viewer_lock:
            self.viewer_rendition, self.viewer_token = rendition, token
            self.viewer_gop.clear(); self.viewer_gop_bytes = 0

    def _viewer_encoded(self, token, seq, capture, key, au):
        with self.viewer_lock:
            if token is not self.viewer_token: return    # a closed encoder's last output
            if key: self.viewer_gop.clear(); self.viewer_gop_bytes = 0
            if key or self.viewer_gop:
                self.viewer_gop.append((seq, capture, key, au)); self.viewer_gop_bytes += len(au)
                if len(self.viewer_gop) > 200 or self.viewer_gop_bytes > 16 * 1024 * 1024:
                    self.viewer_gop.clear(); self.viewer_gop_bytes = 0
        viewer = self.portal.viewer
        publish = getattr(viewer, 'publish_reduced_video', None)
        if publish: publish(self.feed_id, seq, capture, key, au)

    def reduced_since_key(self):
        with self.viewer_lock: return list(self.viewer_gop)

    def close_viewer_rendition(self):
        with self.viewer_lock:
            old, self.viewer_rendition, self.viewer_token = self.viewer_rendition, None, None
            self.viewer_gop.clear(); self.viewer_gop_bytes = 0
        if old: old.close()

    def encoded(self, expected, seq, capture, key, au, decode_seq):
        with self.lock:
            if expected != identity(self.descriptor()) or self.stopped: return
            meta = dict(stream_id=self.feed_id, session_id=self.session_id, config_epoch=self.config_epoch,
                        seq=seq, capture_monotonic_us=capture, keyframe=key, decode_seq=decode_seq)
            if key: self.cloud_gop.clear(); self.gop_bytes = 0
            if key or self.cloud_gop:
                self.cloud_gop.append((meta, au)); self.gop_bytes += len(au)
                if len(self.cloud_gop) > 200 or self.gop_bytes > 16 * 1024 * 1024:
                    self.cloud_gop.clear(); self.gop_bytes = 0
            self._cloud_publish(meta, au)
        self.portal.wake.set()

    def close_rendition(self):
        with self.lock:
            old, self.rendition = self.rendition, None
            self.rendition_identity = None
            self.cloud_gop.clear(); self.gop_bytes = 0
        if old: old.close()

    def discard_preparation(self):
        with self.lock: old, self.preparation = self.preparation, None
        if old: old.close()

    def detach(self):
        self.discard_preparation()
        self.close_rendition()
        self.close_viewer_rendition()
        self.viewer_error = None                         # a new source gets a new try
        if self.rec.on: self.rec.stop()
        old = self.src
        if old: old.on_frame = None
        self.attach_source(self.feed_id, None)
        self.retiring_source = old or self.retiring_source
        if self.retiring_source:
            self.retiring_source.close()
            self.retiring_source = None
        self.path_signature = None

    def summary(self, applied):
        with self.lock:
            source = self.src
            st = (getattr(source, 'stream', {}) or {})
            source_info = dict(width=st.get('width'), height=st.get('height'),
                               fps=getattr(source, 'nominal_fps', None))
            error = self.source_error or getattr(source, 'error', None) or self.cloud.get('error')
            if self.error in ('worker disconnected', 'worker results stale') and self.feed_id in applied['inference_feeds']:
                error = error or self.error
            local_reduced = None
            if self.viewer_demand or self.viewer_rendition or self.viewer_error:
                encoded = self.viewer_rendition.status() if self.viewer_rendition else {}
                local_reduced = dict(viewers=self.viewer_demand, error=self.viewer_error,
                                     video={k: encoded.get(k) for k in ('codec', 'width', 'height', 'fps', 'bitrate', 'encoder',
                                                                        'observed_fps', 'ready')} if encoded else None)
            video = None
            if self.rendition:
                encoded = self.rendition.status()
                error = error or encoded['error']
                if encoded['ready']:
                    video = dict(codec='h264', w=encoded['width'], h=encoded['height'], fps=encoded['fps'],
                                 target_bitrate=encoded['bitrate'], encoder=encoded['encoder'],
                                 observed_fps=encoded['observed_fps'], fallback_reason=encoded['fallback_reason'])
            elif self.profile == 'native' and source_info['width'] and source_info['height']:
                video = dict(codec=source.passthrough_codec, w=source_info['width'], h=source_info['height'],
                             fps=source_info['fps'], target_bitrate=None, encoder='passthrough')
            r = self.result
            count = None if r is None else dict(seq=r['seq'], age_s=max(0, time.monotonic() - self.result_time),
                n_inst=r.get('n_inst'), stacks=[{k: row.get(k) for k in ('track', 'shown', 'count_raw', 'occluded')}
                                              for row in r.get('stacks', [])])
            row = dict(id=self.feed_id, label=self.spec.get('label', self.feed_id), configured=bool(self.spec.get('configured')),
                        forwarded=self.feed_id in self.portal.active_descriptors,
                        inference=self.feed_id in self.portal.active_descriptors and self.feed_id in applied['inference_feeds'],
                        profile=profile_for(applied, self.feed_id) if self.feed_id in forwarded_feeds(applied) else None,
                        source=source_info, video=video, local_reduced=local_reduced,
                        status=getattr(source, 'status', 'stopped'), error=error, result=count,
                        toggles=dict(self.display, counter=self.settings['counter'], masks=self.settings['masks']),
                        recording=self.rec.status(), last_snapshot=self.last_snapshot)
            controller = self.portal.ptz.get(self.feed_id)
            if controller is not None: row['ptz'] = controller.status()    # circle mode: offload.ptz; the worker's servo reads it
            return sanitize_diagnostics(row, self.spec)


class FeedView:
    def __init__(self, feed): self.feed = feed
    def state(self):
        state = self.feed.state()
        state['inference_enabled'] = self.feed.inference_enabled
        state['portal'] = self.feed.portal.portal_state()
        return sanitize_diagnostics(state, self.feed.spec)
    def video_info(self):
        source = self.feed.src
        st = getattr(source, 'stream', {}) or {}
        return dict(codec=getattr(source, 'passthrough_codec', 'h264'), w=st.get('width') or 0,
                    h=st.get('height') or 0, fps=getattr(source, 'nominal_fps', 0),
                    matrix='bt709' if 'bt709' in str(st.get('color_space', '')) else 'bt601',
                    range='full' if st.get('color_range') in ('pc', 'jpeg') else 'limited', passthrough=True)
    def latest_labels(self):
        with self.feed.lock: return copy.deepcopy(self.feed.result) if self.feed.result is not None else self.feed.empty_labels()
    def since_key(self):
        relay = self.feed.fanout
        return relay.relay.since_key() if relay else []
    def reduced_video_info(self): return self.feed.viewer_video_info()
    def reduced_since_key(self): return self.feed.reduced_since_key()
    def set_reduced_viewers(self, n): self.feed.set_viewer_demand(n)


class PortalController:
    def __init__(self, feeds_config=None, worker=None, viewer=None, folder='.', stale_after=10,
                 source_factory=None, encoder_factory=None, initial_policy=None, encoder_mode='auto', source_overrides=()):
        self.folder, self.worker, self.viewer = Path(folder), worker, viewer
        self.stale_after, self.source_factory = stale_after, source_factory
        self.encoder_factory, self.encoder_mode = encoder_factory, encoder_mode
        self.config = apply_saved_sources(DEFAULT_FEEDS if feeds_config is None else feeds_config,
                                          folder, source_overrides)
        self.source_store = SourceConfigStore(folder)
        self.source_updates = {}
        self.source_config_pending = False
        self.lock, self.wake, self.stop_ev = threading.RLock(), threading.Event(), threading.Event()
        available = {f for f, spec in self.config.items() if spec.get('configured')}
        self.requested = normalize_policy(initial_policy or {}, available=available)
        # No policy is applied until actual capture/encoder readiness is proven.
        self.policy = normalize_policy({})
        self.pending, self.error, self.applied_once = True, None, False
        self.active_descriptors = {}
        self._global_display = None
        self.gateways = {f: PortalFeed(self, f, self.config.get(f, {'configured': False, 'label': f})) for f in FEED_IDS}
        self.feeds = {f: FeedView(g) for f, g in self.gateways.items()}
        self.ptz = {}                                    # feed id -> offload.ptz.PtzController (circle mode); empty = off
        self.thread = threading.Thread(target=self._run, daemon=True, name='portal-orchestrator')
        self.request_started = time.monotonic()
        self.last_telemetry = 0
        self.preparing_target = None

    def on_display(self, display):
        with self.lock:
            self._global_display = copy.deepcopy(display)

    def global_display(self):
        with self.lock:
            return copy.deepcopy(self._global_display)

    def start(self):
        self.thread.start(); self.wake.set(); return self

    def _source(self, feed_id, spec):
        if self.source_factory: return self.source_factory(feed_id, spec)
        tablet_module()
        if spec.get('adapter') == 'realsense':
            from .realsense import RealSenseSource
            return RealSenseSource(spec['url'], width=spec.get('width', 1280), height=spec.get('height', 720),
                                   fps=spec.get('fps', 30), encoder=spec.get('encoder', 'software'))
        import sources
        if spec.get('adapter') == 'camera': return sources.camera_source(spec['camera'])
        if feed_id == 'realsense' and spec.get('adapter') == 'rtsp':
            return private_rtsp_source(feed_id, spec)
        if spec.get('adapter') in ('rtsp', 'file'):
            import sources_linux
            return sources_linux.GstCamSource(spec.get('camera', feed_id), url=spec['url'])
        raise ValueError(f'configure a camera, RTSP/file URL or USB adapter for {feed_id}')

    def portal_state(self):
        with self.lock:
            applied, requested = copy.deepcopy(self.policy), copy.deepcopy(self.requested)
            pending, error, actual = self.pending, self.error, self.applied_once
            rs_spec = copy.deepcopy(self.config.get('realsense', {}))
            source_pending = self.source_config_pending
        rows = [self.gateways[f].summary(applied) for f in FEED_IDS]
        rs_row = next(row for row in rows if row['id'] == 'realsense')
        rs_row['source_config'] = dict(public_source(rs_spec), pending=source_pending,
            status='pending' if source_pending else 'error' if rs_row['error'] else
                   'active' if rs_row['forwarded'] else 'saved; inactive' if rs_spec.get('configured') else 'unconfigured')
        if not actual:
            for row in rows: row['forwarded'] = row['inference'] = False
        failures = [row['id'] + ': ' + row['error'] for row in rows if row['error']]
        if failures: error = '; '.join(([error] if error else []) + failures)
        return sanitize_diagnostics(dict(policy=applied, requested=requested, pending=pending, error=error,
                    feeds=rows, revision=applied['revision']), rs_spec)

    def _send_state(self):
        state = self.portal_state()
        if self.worker: self.worker.set_portal_state(state)
        self.last_telemetry = time.monotonic()

    def request_policy(self, update):
        with self.lock:
            requested = normalize_policy(update, self.requested,
                available={f for f, spec in self.config.items() if spec.get('configured')})
            requested['revision'] = self.requested['revision'] + 1
            self.requested, self.pending, self.error = requested, True, None
            self.request_started = time.monotonic()
            revision = requested['revision']
        self.wake.set()
        self._send_state()
        return dict(pending=True, revision=revision)

    def configure_source(self, args):
        if args.get('feed_id', 'realsense') != 'realsense':
            raise ValueError('client source setup supports RealSense only')
        spec = normalize_source({k: v for k, v in args.items() if k != 'feed_id'})
        with self.lock:
            try: self.source_store.save(spec)
            except OSError: raise ValueError('could not save source configuration on the Jetson') from None
            self.config['realsense'] = spec
            self.source_updates['realsense'] = spec
            self.source_config_pending = True
            self.pending, self.error = True, None
            self.request_started = time.monotonic()
        self.wake.set()
        self._send_state()
        return dict(pending=True, source_config=public_source(spec))

    def _apply_source_updates(self):
        with self.lock:
            updates, self.source_updates = self.source_updates, {}
        if not updates: return
        self._abandon_preparations()
        # Withdraw just the old source before closing it. No new source can open
        # until detach has proved the old session stopped.
        for fid, spec in updates.items():
            feed = self.gateways[fid]
            with self.lock:
                remaining = {k: v for k, v in self.active_descriptors.items() if k != fid}
                self.worker.set_streams(remaining, self.policy)
                self.active_descriptors = remaining
            # Keep the desired source even if teardown fails. A later policy
            # retry must never reopen the previous source under new public config.
            feed.replacement_spec = spec
            try:
                feed.detach()
                feed.spec, feed.source_error, feed.replacement_spec = spec, None, None
            except Exception as exc:
                feed.source_error = sanitize_source(str(exc), feed.spec)[:400]
                raise RuntimeError(feed.source_error) from None
        self.preparing_target = None
        with self.lock:
            self.pending = True
            self.request_started = time.monotonic()

    def _prepare(self, feed, policy):
        feed.source_error = None
        if feed.retiring_source is not None or feed.replacement_spec is not None:
            feed.detach()
        if feed.replacement_spec is not None:
            feed.spec, feed.replacement_spec = feed.replacement_spec, None
        if feed.src is None:
            source = self._source(feed.feed_id, feed.spec)
            feed.source_error = None
            source.on_frame = feed.on_frame
            feed.attach_source(feed.feed_id, source)
            try:
                source.start()
            except Exception:
                feed.detach()
                raise
        if getattr(feed.src, 'error', None): raise ValueError(str(feed.src.error))
        desired = profile_for(policy, feed.feed_id), feed.feed_id in policy['inference_feeds']
        current = feed.descriptor()
        st = getattr(feed.src, 'stream', {}) or {}
        if not st.get('width') or not st.get('height'): return None
        replace = feed.path_signature != desired or (desired[0] != 'native' and
                    feed.rendition_identity != identity(current))
        preparation = feed.preparation
        if preparation and (not replace or preparation.base != current or preparation.desired != desired):
            feed.discard_preparation(); preparation = None
        if replace and preparation is None:
            preparation = _PreparedPath(feed, desired, current)
            with feed.lock: feed.preparation = preparation
            if desired[0] != 'native':
                preparation.rendition = UplinkRendition(desired[0], st['width'], st['height'], current['fps'],
                    preparation.encoded, mode=self.encoder_mode, encoder_factory=self.encoder_factory)
                frame, seq, capture = feed.src.latest()
                if frame is not None: preparation.rendition.push(frame, seq, int(capture * 1e6))
        if preparation: current = copy.deepcopy(preparation.descriptor)
        if desired[0] == 'native':
            if not feed.fanout.relay.since_key(): return None
            current['forwarding'] = dict(profile='native', width=st['width'], height=st['height'],
                fps=current['fps'], bitrate=None, encoder='passthrough')
        else:
            rendition = preparation.rendition if preparation else feed.rendition
            quality = rendition.status()
            if quality['error']: raise ValueError(quality['error'])
            if not quality['ready']: return None
            current.update(codec='h264', width=quality['width'], height=quality['height'], fps=quality['fps'])
            current['forwarding'] = {k: quality[k] for k in ('profile', 'width', 'height', 'fps', 'bitrate', 'encoder')}
        current['inference_enabled'] = desired[1]
        return current

    def _abandon_preparations(self):
        for fid, feed in self.gateways.items():
            feed.discard_preparation()
            if fid not in self.active_descriptors and feed.src is not None: feed.detach()
        self.preparing_target = None

    def _reconcile(self):
        with self.lock: target = copy.deepcopy(self.requested)
        if target != self.preparing_target:
            self._abandon_preparations()
            self.preparing_target = target
        descriptors, failures = {}, []
        for feed_id in forwarded_feeds(target):
            feed = self.gateways[feed_id]
            try:
                descriptor = self._prepare(feed, target)
                if descriptor: descriptors[feed_id] = descriptor
            except Exception as exc:
                feed.source_error = sanitize_source(str(exc), feed.spec)[:400]
                failures.append(feed_id + ': ' + feed.source_error)
        with self.lock: superseded = target != self.requested
        if superseded:
            self._abandon_preparations(); return
        if failures:
            self._abandon_preparations()
            with self.lock:
                if target == self.requested:
                    self.pending, self.error, self.source_config_pending = False, '; '.join(failures), False
            self._send_state(); return
        if set(descriptors) != set(forwarded_feeds(target)):
            if time.monotonic() - self.request_started > 20:
                for fid in forwarded_feeds(target):
                    if fid not in descriptors:
                        self.gateways[fid].source_error = 'source/encoder readiness timeout'
                self._abandon_preparations()
                with self.lock:
                    if target == self.requested:
                        self.pending, self.error, self.source_config_pending = False, 'source/encoder readiness timeout', False
                self._send_state()
            return
        retired = []
        with self.lock, ExitStack() as locks:
            if target != self.requested or self.source_updates: return
            for fid in descriptors: locks.enter_context(self.gateways[fid].lock)
            # Source reconnects/settings commands can invalidate a candidate while
            # the orchestrator waits on another feed. Re-prepare before committing.
            for fid, descriptor in descriptors.items():
                feed = self.gateways[fid]
                base = feed.preparation.base if feed.preparation else descriptor
                if identity(base) != identity(feed.descriptor()): return
            previous = self.active_descriptors
            self.worker.set_streams(descriptors, target)
            replay_by_feed = {}
            for fid, descriptor in descriptors.items():
                feed = self.gateways[fid]
                if descriptor == previous.get(fid): continue
                native = feed.fanout.relay.since_key()
                preparation = feed.preparation
                if preparation:
                    if feed.rendition: retired.append(feed.rendition)
                    feed.profile, feed.inference_enabled = preparation.desired
                    feed.path_signature = preparation.desired
                    feed.config_epoch = descriptor['config_epoch']
                    feed._invalidate()
                    feed.rendition = preparation.rendition
                    feed.rendition_identity = identity(descriptor) if feed.rendition else None
                    feed.cloud_gop, feed.gop_bytes = preparation.gop, preparation.gop_bytes
                    feed.preparation = None
                if feed.profile == 'native':
                    replay_by_feed[fid] = [(dict(stream_id=fid, session_id=descriptor['session_id'],
                        config_epoch=descriptor['config_epoch'], seq=seq, capture_monotonic_us=pts, keyframe=key), au)
                        for seq, pts, key, au in native]
                else: replay_by_feed[fid] = list(feed.cloud_gop)
            self.active_descriptors = descriptors
            self.policy, self.pending, self.error, self.applied_once = target, False, None, True
            self.source_config_pending = False
            for fid, replay in replay_by_feed.items():
                feed = self.gateways[fid]
                feed.needs_view_reset = True
                feed.need_key = True
                for meta, au in replay: feed._cloud_publish(meta, au)
        for rendition in retired: rendition.close()
        for fid, feed in self.gateways.items():
            if fid not in descriptors:
                if feed.src is not None: feed.detach()
                feed.source_error = None
        self.preparing_target = None
        self._send_state()

    def refresh_health(self):
        for feed in self.gateways.values(): feed.check_stale()
        self._send_state()

    def _run(self):
        while not self.stop_ev.is_set():
            self.wake.wait(.1); self.wake.clear()
            try:
                self._apply_source_updates()
                for fid, feed in self.gateways.items():
                    if feed.needs_view_reset:
                        feed.needs_view_reset = False
                        if self.viewer: self.viewer.reset_feed(fid)
                    feed.maintain_viewer_rendition()
                with self.lock: pending = self.pending
                if not pending:
                    changed = any(fid in self.active_descriptors and feed.src and
                        identity(feed.descriptor()) != identity(self.active_descriptors[fid])
                        for fid, feed in self.gateways.items())
                    if changed:
                        with self.lock:
                            self.pending = True; self.request_started = time.monotonic()
                        pending = True
                if pending: self._reconcile()
                if time.monotonic() - self.last_telemetry >= 1: self.refresh_health()
            except Exception as exc:
                self._abandon_preparations()
                with self.lock:
                    self.pending, self.error, self.source_config_pending = False, sanitize_source(str(exc), self.config.get('realsense', {}))[:500], False
                self._send_state()

    def on_result(self, result):
        feed = self.gateways.get(result.get('stream_id'))
        return feed.on_result(result) if feed else False

    def on_state(self, state):
        if 'connected' in state:
            if not state['connected']:
                for controller in self.ptz.values(): controller.stop('worker link lost')   # the servo that drove the move is gone
            for feed in self.gateways.values(): feed.on_worker_state(state)
        else:
            feed = self.gateways.get(state.get('stream_id'))
            if feed: feed.on_worker_state(state)
        self.wake.set()

    def command(self, feed_id, op, args):
        if not isinstance(args, dict): raise ValueError('command args must be an object')
        if op == 'action':
            P.validate_action_args(args)
            target = args.get('feed', feed_id)
            if target is not None:
                fid = ALIASES.get(target, target)
                if fid not in self.gateways:
                    raise ValueError('unknown feed')
                with self.lock:
                    descriptor = self.active_descriptors.get(fid)
                    if descriptor is None:
                        raise ValueError('feed is not currently forwarded/active')
                    target = descriptor['stream_id']
            return self.worker.request_action(target, args['id'], args.get('value'))
        if op == 'portal': return self.request_policy(args)
        if op == 'configure_source': return self.configure_source(args)
        fid = ALIASES.get(feed_id, feed_id)
        feed = self.gateways.get(fid)
        if feed is None: raise ValueError('unknown feed')
        if op == 'ptz':
            # Worker-link form only (velocity/stop/save/back); the tablet's circle/back/stop is handled by the cloud portal.
            controller = self.ptz.get(fid)
            if controller is None: raise ValueError('PTZ is not configured for this feed')
            return controller.command(P.validate_ptz_command(fid, args))
        if op == 'state': return dict(state=self.feeds[fid].state())
        if feed.src is None: raise ValueError('feed is not currently forwarded/active')
        before_epoch = feed.config_epoch
        if op == 'power': feed.set_power(args.get('state'))
        elif op == 'toggle': feed.toggle(**args)
        elif op == 'mask_model': feed.set_mask_model(args.get('id'))
        elif op == 'sam3_prompt': feed.set_sam3_prompt(args.get('text'))
        elif op == 'counter': feed.set_counter(args.get('id'))
        elif op == 'device': feed.set_device(args.get('id'))
        elif op == 'record':
            feed.record_config(**{k: args[k] for k in ('res', 'fps', 'raw', 'video') if k in args})
            if 'on' in args: feed.record(bool(args['on']))
            return dict(recording=feed.rec.status())
        elif op == 'snapshot': return dict(snapshot=feed.snapshot())
        else: raise ValueError('unsupported portal command: ' + str(op))
        self.wake.set()
        return dict(pending=feed.config_epoch != before_epoch)

    def stop(self):
        self.stop_ev.set(); self.wake.set()
        if self.thread.is_alive(): self.thread.join(timeout=15)
        if self.thread.is_alive(): raise RuntimeError('portal orchestrator did not stop')
        self.active_descriptors = {}
        for controller in self.ptz.values(): controller.close()   # a last Stop
        for feed in self.gateways.values():
            feed.discard_preparation(); feed.close_rendition(); feed.close_viewer_rendition()
            if feed.retiring_source: feed.retiring_source.close()
            feed.stop()


def parser():
    from .edge import parser as edge_parser
    ap = edge_parser()
    ap.description = __doc__
    ap.add_argument('--mode', choices=('single', 'priority', 'all'), default='single')
    ap.add_argument('--priority-feed', choices=FEED_IDS, default='ptz5x')
    ap.add_argument('--primary-profile', choices=('native', '1080p', '720p'), default='native')
    ap.add_argument('--preview-profile', choices=('720p', '480p'), default='480p')
    ap.add_argument('--infer-feed', action='append', choices=FEED_IDS, default=None)
    ap.add_argument('--no-inference', action='store_true', help='forward video without cloud model compute')
    ap.add_argument('--uplink-encoder', choices=('auto', 'gst', 'software'), default='auto')
    ap.add_argument('--ptz', action='append', default=[], metavar='ptz20x=URL[,profile=0001][,home_preset=1][,hold_s=90][,invert=pan+tilt+zoom][,split=1][,zoom_min=0.1][,zoom_max=0.2]',
                    help='circle mode: let the cloud move this ONVIF PTZ camera (only ptz20x; off unless given; see offload/ptz.py)')
    ap.add_argument('--ptz-dry-run', action='store_true', help='log the exact PTZ SOAP and send nothing')
    ap.add_argument('--ptz-sim', metavar='IMAGE[,kp=.25][,kz=1.1][,latency=.3][,lag=.15][,call=.4][,blur=0][,exclusive=0][,af=1.5]', help='development: the ptz20x source is frames cropped from this large still, '
                    'moved by the PTZ commands (never contacts a camera)')
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    if args.duration is not None and args.duration <= 0: raise ValueError('duration must be positive')
    from .protocol import load_token
    from .transport import WorkerServer
    from .viewer_portal import MultiViewerLink
    config = copy.deepcopy(DEFAULT_FEEDS)
    if args.synthetic:
        for spec in config.values(): spec['configured'] = True
    source_overrides = set()
    for override in args.camera_url:
        name, sep, url = override.partition('=')
        name = ALIASES.get(name, name)
        if not sep or name not in FEED_IDS: raise ValueError('camera-url requires a canonical feed or cam alias')
        if not url.startswith(('rtsp://', 'file://', 'realsense://')):
            raise ValueError('feed URI must use rtsp://, file://, or realsense://')
        source_overrides.add(name)
        spec = config[name]
        if url.startswith('realsense://'):
            try: width, height = (int(x) for x in args.realsense_size.lower().split('x'))
            except ValueError as exc: raise ValueError('realsense-size requires WIDTHxHEIGHT') from exc
            spec.update(adapter='realsense', url=url, configured=True, width=width, height=height,
                        fps=args.realsense_fps, encoder=args.realsense_encoder)
        elif name == 'realsense' and url.startswith('rtsp://'):
            spec.update(normalize_source(dict(type='rtsp', url=url)))
        else: spec.update(adapter='file' if url.startswith('file://') else 'rtsp', url=url, configured=True)
    policy = dict(mode=args.mode, priority_feed=args.priority_feed,
                  primary_profile=args.primary_profile, preview_profile=args.preview_profile)
    if args.infer_feed is not None: policy['inference_feeds'] = args.infer_feed
    if args.no_inference: policy['inference_feeds'] = []
    factory = (lambda feed, spec: SyntheticSource(args.duration or 10, width=960, height=540, fps=12)) if args.synthetic else None
    ptz_specs = [ptz.parse_spec(text) for text in args.ptz]
    sim_camera = None
    if args.ptz_sim:
        if not ptz_specs: ptz_specs = [ptz.parse_spec('ptz20x=http://192.0.2.129/onvif/PTZ,hold_s=10')]   # TEST-NET: logged, never sent
        Path(args.folder).mkdir(parents=True, exist_ok=True)
        image, *options = args.ptz_sim.split(',')                  # IMAGE[,kp=..][,kz=..][,latency=..][,lag=..][,call=..]: sim dynamics
        sim_camera = ptz.SimCamera(image, truth_path=Path(args.folder) / 'ptz_sim_truth.jsonl',
                                   **{k: float(v) for k, _, v in (o.partition('=') for o in options)})
        config['ptz20x'].update(adapter='sim', configured=True)
        other = factory
        factory = lambda feed, spec: (ptz.SimPtzSource(sim_camera) if feed == 'ptz20x' else
                                      other(feed, spec) if other else (_ for _ in ()).throw(ValueError('no source for ' + feed)))
    if len({spec['feed'] for spec in ptz_specs}) != len(ptz_specs): raise ValueError('--ptz given twice for one feed')
    controller = PortalController(config, folder=args.folder, stale_after=args.stale_after,
        source_factory=factory, initial_policy=policy, encoder_mode=args.uplink_encoder,
        source_overrides=source_overrides)
    for spec in ptz_specs:
        if sim_camera is not None: backend, mode = ptz.SimBackend(spec['url'], spec['profile'], sim_camera), 'sim'
        else:
            backend = ptz.OnvifBackend(spec['url'], spec['profile'], dry_run=args.ptz_dry_run)
            mode = 'dry-run' if args.ptz_dry_run else 'live'
        if sim_camera is not None: sim_camera.set_home(spec['home_preset'])
        controller.ptz[spec['feed']] = ptz.PtzController(spec, backend, args.folder, mode)
        controller.ptz[spec['feed']].notify = controller._send_state     # the worker hears of away / return changes at once
        print(f"ptz: {spec['feed']} enabled ({mode}), home preset {spec['home_preset']}, auto return {spec['hold_s']} s after a move, "
              f"kill switch {Path(args.folder) / 'ptz.lock'}", flush=True)
    viewer = MultiViewerLink(controller.feeds, controller, host=args.viewer_host, port=args.viewer_port,
                              folder=str(Path(args.folder) / 'viewers'), max_clients=args.max_viewers)
    worker = WorkerServer(args.worker_host, args.worker_port, viewer.trust.context(),
        load_token(args.worker_token_file), controller.on_result, controller.on_state, on_command=controller.command, on_display=controller.on_display)
    controller.worker, controller.viewer = worker, viewer
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM): signal.signal(sig, lambda *_: stopped.set())
    try:
        worker.start(); viewer.start(); controller.start()
        start = time.monotonic()
        while not stopped.wait(.2):
            if args.duration and time.monotonic() - start >= args.duration: break
    finally:
        controller.stop(); worker.stop(); viewer.stop()
    return 0


if __name__ == '__main__': raise SystemExit(main())
