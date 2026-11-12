"""Manual, headless adapter around the validated Pipeline update/counting math.

Heavy runtime imports happen only on production configure, never for --help.
"""
import argparse
import contextlib
import os
import sys
import threading
import time
from types import SimpleNamespace

from . import protocol as P
from .campaign import COUNTERS, PREFIX, CampaignClient, RetryableCampaignError, TAXONOMY, is_campaign
from .engine_vote import SceneGate, VoteSession
from .engines import EngineRegistry, IslandTracker, is_engine


def _positive_env(key, default, zero=False):
    raw = os.environ.get(key, '').strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        value = -1.
    if not (value == value and value != float('inf') and (value >= 0 if zero else value > 0)):
        raise ValueError(f'{key} must be a {"non-negative" if zero else "positive"} number')
    return value


class _NullRecorder:
    on = False
    def note(self, *a, **kw): pass


class InferenceEngine:
    def __init__(self, synthetic=False, threads=None):
        self.synthetic, self.threads = synthetic, threads
        self.pipeline = None
        self.stream = None
        self.error = None
        self.ready = False
        self.track_nid = 0
        self.campaign_client = CampaignClient()
        self.campaign_model = None
        self.campaign_active = None
        self.engines = EngineRegistry.from_env()  # bad HOLOMED_ENGINES fails worker start
        mode = os.environ.get('HOLOMED_WORKER_MODE', '').strip() or 'full'
        if mode not in ('full', 'engines'):
            raise ValueError('HOLOMED_WORKER_MODE must be full or engines')
        # Engine-only (the box): engine rows only; modelzoo, campaign, torch and ORT are never touched.
        self.engine_only = mode == 'engines'
        self.engine_default = os.environ.get('HOLOMED_ENGINE_DEFAULT_MODEL', '').strip() or None
        if self.engine_default:
            EngineRegistry.resolve(self.engine_default)  # a malformed id fails worker start
        self.engine_route = False  # this configure went to the engine branch
        self.engine_model = None
        self.engine_active = None
        self.engine_tracker = None
        self.engine_note = None
        # Multi-read vote (spec 6): auto = follow the model's counting.vote, off = single reads.
        self.vote_mode = os.environ.get('HOLOMED_ENGINE_VOTE', '').strip() or 'auto'
        if self.vote_mode not in ('auto', 'off'):
            raise ValueError('HOLOMED_ENGINE_VOTE must be auto or off')
        self.still_energy = _positive_env('HOLOMED_VOTE_STILL_ENERGY', 2.0)
        self.still_s = _positive_env('HOLOMED_VOTE_STILL_S', 1.0, zero=True)
        self.vote_session, self.vote_decided = None, False
        self.engine_stats = dict(retries=0, contract_violations=0, last_latency_ms=None)
        self.case_lock = threading.Lock()
        self.case_epoch = 0

    def action(self, action_id, value=None):
        if self.engine_route and self.engine_model:
            if action_id.startswith('engine.'):
                from .engines import CASES, check_action_value
                row = self.engines.specs.get(self.engine_model, {})
                offered = next((a for a in row.get('actions', []) if 'engine.' + a['id'] == action_id), None)
                if offered is not None:
                    check_action_value(offered, value)
                    return self.engines.clients[row['engine']].action(
                        row, offered['id'], value, CASES.current(self.stream['stream_id']))
            if action_id == 'vote.recount' and self.vote_session is not None:
                self.vote_session.request_recount()
                return {'message': 'Counting again'}
            if action_id == 'case.new':
                from .engines import CASES
                with self.case_lock:
                    CASES.new(self.stream['stream_id'])
                    self.case_epoch += 1
                    if self.vote_session is not None:
                        self.vote_session.request_recount()
                return {'message': 'New box started'}
        raise ValueError(f'this model has no action {action_id}')

    def configure(self, stream):
        self.stream = P.validate_stream(stream)
        self.error, self.ready = None, False
        if self.synthetic:
            self.ready = self.stream['settings']['power'] != 'off'
            return
        try:
            mid = self.stream['settings']['mask_model']
            if is_engine(mid) or self.engine_only:
                # Engine models bypass all legacy loading, grouping and counting;
                # counts come from the engine, islands keep ids via the tracker.
                self.close()
                self.campaign_model = self.campaign_active = None
                self.engine_route, self.engine_model, self.engine_note = True, None, None
                self.engine_tracker = IslandTracker()
                self.vote_session, self.vote_decided = None, False
                self.engine_model, self.engine_note, waiting = self._pick_engine_model(mid)
                self.ready = self.stream['settings']['power'] != 'off'
                # Engine not up yet (start order is free): the feed stays alive and reads retry.
                self.error = waiting
                return
            self.engine_route = False
            self.engine_model = self.engine_active = self.engine_tracker = self.engine_note = None
            self.vote_session, self.vote_decided = None, False
            if is_campaign(self.stream['settings']['mask_model']):
                # Campaign recipes bypass all legacy loading, grouping and counting.
                self.close()
                self.campaign_model = self.stream['settings']['mask_model']
                row = next((r for r in self.campaign_client.catalog(force=True) if r['id'] == self.campaign_model), None)
                if not row or not row['enabled']:
                    raise RuntimeError(row['reason'] if row else 'unknown campaign recipe')
                self.ready = self.stream['settings']['power'] != 'off'
                return
            self.campaign_model = self.campaign_active = None
            self._configure_production()
            self.ready = self.stream['settings']['power'] != 'off'
        except Exception as e:
            self.error = f'{type(e).__name__}: {e}'[:500]

    def _vote_session(self):
        """The feed's VoteSession when the served model asks for a vote and the counter is on; decided once per configure,
        as soon as the model's row is known (the engine may still be starting at configure)."""
        if self.vote_decided:
            return self.vote_session
        model = self.engine_model
        row = self.engines.specs.get(model)
        if row is None:
            self.engines.catalog(force=True)
            row = self.engines.specs.get(model)
        if row is None:
            return None  # the single read raises the right (retryable) error
        self.vote_decided = True
        if row.get('vote') and self.stream['settings']['counter'] and self.vote_mode != 'off':
            tracker = self.engine_tracker

            def to_record(read, meta, items, count, vote, assign=True):
                return self.engines.to_record(read, meta, True, tracker, items=items, count=count, vote=vote, assign=assign)
            self.vote_session = VoteSession(lambda frame, meta: self.engines.read(model, frame, meta), to_record, row['vote'],
                                            SceneGate(row.get('scene_polygon'), self.still_energy, self.still_s),
                                            blank_read=self.engines.blank_read(model))
        return self.vote_session

    def _pick_engine_model(self, asked):
        """-> (engine model to serve, note or None, retry reason or None); raises when none can be served."""
        rows = {r['id']: r for r in self.engines.catalog(force=True)}
        candidates = [asked] if is_engine(asked) else []
        if self.engine_only and self.engine_default and self.engine_default != asked:
            candidates.append(self.engine_default)
        for mid in candidates:
            row, down = rows.get(mid), self.engines.unreachable(mid)
            if (row and row['enabled']) or down:
                note = None if mid == asked else f"Edge asked for {asked}; this box serves {row['label'] if row else mid}"
                return mid, note, down
        if is_engine(asked):
            row = rows.get(asked)
            raise RuntimeError(row['reason'] if row else self.engines.missing_reason(asked))
        reason = 'This worker serves engine models only; pick one in the model menu'
        if self.engine_default:
            row = rows.get(self.engine_default)
            reason += f" (default {self.engine_default}: {row['reason'] if row else self.engines.missing_reason(self.engine_default)})"
        raise RuntimeError(reason)

    def _configure_production(self):
        # Configure thread env before the first torch/ORT import. torch loads CUDA
        # shared libraries before ORT creates GPU sessions.
        if self.threads:
            for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
                os.environ[key] = str(self.threads)
        import torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; production worker requires CUDA')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for path in (os.path.join(root, 'mac'), os.path.join(root, 'mac', 'gui')):
            if path not in sys.path: sys.path.insert(0, path)
        import pipeline as module
        import modelzoo
        settings = self.stream['settings']
        if self.pipeline is None:
            ap = argparse.ArgumentParser(); module.add_args(ap)
            a = ap.parse_args([])
            a.threads = self.threads
            a.device = 'cuda'; a.source = 'none'; a.overlap = False
            a.mask_model = settings['mask_model']
            p = module.Pipeline.__new__(module.Pipeline)
            # Initialize only state consumed by Pipeline's shared model/update
            # methods. No Pipeline constructor: no source, publishers, or listeners.
            p.a = a
            p.classes = tuple(a.classes.split(','))
            p.gen, p.result, p.src, p.src_kind = 0, None, None, None
            p.counter_on, p.masks_on = settings['counter'], settings['masks']
            p.overlay_on = p.inst_on = p.boxes_on = p.points_on = True
            p.heat_on, p.minp = False, .2
            p.threads = module.thread_budget(a)
            p.rt = dict(masker='loading', counter='pending', device=None, error=None, load_s={}, threads=str(p.threads))
            p.counter_sel, p.device_sel = settings['counter_heads'], 'cuda'
            p.dev_opts, p._dev_req, p._trim_req = [], False, False
            p.overlap, p._spec, p._ov_masker, p._last_comps = False, None, None, True
            p.ov_stats = dict(parallel=0, sequential=0, wasted=0, mismatch=0, wait_s=[], fwd_s=[], masks_s=[])
            p.res_t, p.lat_s = [], []
            p.entries, problem = modelzoo.load_registry(a.registry, p.classes, cloud=True)
            if problem: raise RuntimeError(problem)
            p.compute = threading.Lock()
            p.mm = modelzoo.MaskerManager(p.entries, threads=p.threads['ort'], cache=a.mask_cache,
                                         on_activate=p._mask_activated, lock=p.compute)
            p.power, p.power_info = 'off', dict(state='off', since=time.time(), pending=None)
            p._power_t0, p._unload_req = None, False
            p.run_ev, p.stop = threading.Event(), threading.Event()
            p.switch, p._sw_t0, p._raw = None, 0., None
            p._tl = threading.RLock()
            p.tracks, p.track_gen, p.rate, p.n_updates = [], None, [], 0
            p.lc = p.LF = p.LM = p.LC = None
            p.rec, p.link, p.mon = _NullRecorder(), None, None
            p.upd_ms = []
            # Results are serialized by recorder.label_record. No overlay raster
            # is needed on the cloud; all count/track/gate math remains shared.
            p.layer_for = lambda *args: None
            self.pipeline = p
        p = self.pipeline
        if p.LF is None: p._load_models()
        if settings['counter_heads'] not in module.macshim.COUNTER_BY_ID: raise ValueError('unknown counter heads')
        p.a.min_rings, p.a.n = settings['min_rings'], settings['n']
        p.a.count_period, p.a.mask_period = settings['count_period'], settings['mask_period']
        p.counter_sel = settings['counter_heads']
        p.rt['error'] = None
        p.counter_on, p.masks_on = settings['counter'], settings['masks']
        p.power = settings['power']; p.power_info.update(state=p.power, since=time.time())
        p.gen += 1; p.result = None; p._raw = None
        self.track_nid = 0
        p.tracks, p.track_gen, p.rate = [], None, []
        p.res_t, p.lat_s = [], []
        if p.power == 'off':
            p.mm.unload()
            if p.lc is not None: p._drop_counter()
            return
        p.mm.select(settings['mask_model'])
        deadline = time.monotonic()+180
        while p.mm.active != settings['mask_model'] or p.mm.masker is None:
            snapshot = p.mm.snapshot()
            if snapshot.get('error'): raise RuntimeError(str(snapshot['error']))
            if time.monotonic() >= deadline: raise RuntimeError('mask model loading timed out')
            time.sleep(.05)
        if getattr(p.mm.masker, 'backend', None) == 'torch':
            if p.mm.masker.device != 'cuda':
                raise RuntimeError('CUDA mask execution unavailable; CPU fallback is disabled')
            p.mm.masker.set_prompt(settings.get('sam3_prompt', 'surgical instrument'))
            p.rt['masker'] = 'ready (PyTorch CUDA)'
        elif 'CUDAExecutionProvider' not in getattr(p.mm.masker, 'providers', []):
            raise RuntimeError('CUDA mask execution provider unavailable; CPU fallback is disabled')
        if p.counter_on and p.lc is None: p._load_counter()
        if p.counter_on and (p.lc is None or p.lc.load_report.get('device') != 'cuda'):
            raise RuntimeError(p.rt.get('error') or 'requested CUDA counter unavailable')
        if p.rt.get('error'): raise RuntimeError(p.rt['error'])

    def state(self):
        p, s = self.pipeline, self.stream['settings'] if self.stream else {}
        if self.engine_route or self.engine_only:
            return self._engine_state(s)
        if self.campaign_model:
            return self._campaign_state(s)
        if p:
            models = p.models_state()
            models['mask']['selected'] = s.get('mask_model')
            models['counter']['selected'] = s.get('counter_heads')
            models['counter']['active'] = p.counter_sel if p.lc is not None else None
            runtime, power = dict(p.rt), dict(p.power_info, state=p.power)
            toggles = dict(counter=p.counter_on, masks=p.masks_on, overlay=True, instances=True,
                           boxes=True, points=True, heat=False, minp=.2)
        else:
            models = dict(mask=dict(selected=s.get('mask_model'), active=None, options=[], error=self.error),
                          counter=dict(selected=s.get('counter_heads'), active=None, options=[]),
                          device=dict(selected='cuda', running=None, options=[]))
            runtime, power = {}, dict(state=s.get('power', 'off'))
            toggles = dict(counter=s.get('counter', False), masks=s.get('masks', False))
        models['mask'].update(prompt=s.get('sam3_prompt', 'surgical instrument'),
                              prompt_supported=s.get('mask_model') == 'sam31')
        if not self.synthetic:
            models['mask']['options'] = (list(models['mask'].get('options', [])) + self.campaign_client.catalog()
                                         + self.engines.catalog())
        runtime.update(decoder='software', synthetic=self.synthetic, error=self.error)
        return dict(ready=self.ready, runtime=runtime, models=models, power=power, toggles=toggles, error=self.error)

    def _campaign_state(self, settings):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        mac = os.path.join(root, 'mac')
        if mac not in sys.path: sys.path.insert(0, mac)
        import modelzoo
        entries, _ = modelzoo.load_registry(cloud=True)
        options = [dict(e, state='idle' if e['enabled'] else 'disabled', cached=False) for e in entries]
        options += self.campaign_client.catalog()
        options += self.engines.catalog()
        active = self.campaign_active
        for row in options:
            if row['id'] == active: row['state'] = 'ready'
        # A campaign count recipe supplies its own image count; the legacy
        # Quinn/Quentin counter heads never run on campaign routes.
        counting = (self.campaign_model or '')[len(PREFIX):] in COUNTERS
        counter = dict(supported=counting, enabled=counting, selected=settings.get('counter_heads'),
                       active='campaign_pb_map' if counting and active else None,
                       reason=('Image count from the selected campaign count recipe (PB-MAP); legacy counter heads unused'
                               if counting else 'Automatic counting is unavailable for campaign recipes'),
                       options=[dict(c, enabled=False, reason='Unavailable for campaign recipes') for c in modelzoo.macshim.COUNTERS])
        models = dict(mask=dict(selected=self.campaign_model, active=active, options=options, error=self.error,
                                counter_supported=counting, taxonomy=TAXONOMY, prompt_supported=False),
                      counter=counter, device=dict(selected='campaign_service', running='native_cuda_service' if active else None,
                                                   options=[dict(id='campaign_service', label='Isolated H100 CUDA runtime', available=True)]))
        runtime = dict(masker='ready (isolated native CUDA)' if active else 'waiting for a native 4K frame',
                       counter='campaign recipe image count' if counting else 'unsupported',
                       decoder='software', backend='campaign_http', error=self.error)
        return dict(ready=self.ready, runtime=runtime, models=models, power=dict(state=settings.get('power', 'off')),
                    toggles=dict(counter=counting, masks=settings.get('masks', False), overlay=True, instances=True,
                                 boxes=True, points=False, heat=False, minp=.2), error=self.error)

    def _engine_state(self, settings):
        counters = []
        if self.engine_only:
            options = []
        else:
            root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            mac = os.path.join(root, 'mac')
            if mac not in sys.path: sys.path.insert(0, mac)
            import modelzoo
            entries, _ = modelzoo.load_registry(cloud=True)
            options = [dict(e, state='idle' if e['enabled'] else 'disabled', cached=False) for e in entries]
            options += self.campaign_client.catalog()
            counters = modelzoo.macshim.COUNTERS
        rows = self.engines.catalog()
        options += rows
        active = self.engine_active
        for row in options:
            if row['id'] == active: row['state'] = 'ready'
        wish = settings.get('mask_model')
        served = self.engine_model or (wish if is_engine(wish) else self.engine_default) or ''
        row = next((r for r in rows if r['id'] == served), {})
        try:
            name, mid = self.engines.resolve(served)
        except ValueError:
            name, mid = row.get('engine', 'unknown'), row.get('model_id', 'unknown')
        info = self.engines.info(name)
        version = info.get('version') or row.get('engine_version') or 'unknown version'
        # The engine supplies counts; the legacy Quinn/Quentin heads never run on engine routes.
        counting = bool(row.get('counter_supported'))
        on = counting and settings.get('counter', False)
        per_island = bool(row.get('counting', {}).get('per_instance'))
        session = self.vote_session
        heads = 'engine_' + name + (f"_vote{session.cfg['reads']}" if session else '')
        counter = dict(supported=counting, enabled=counting, selected=settings.get('counter_heads'),
                       active=heads if on and active else None,
                       reason=('Counts come from the selected engine; legacy counter heads unused' if counting
                               else 'This engine model does not count'),
                       options=[dict(c, enabled=False, reason='Unavailable for engine models') for c in counters])
        device = (info.get('health') or {}).get('device') or 'local'
        # selected = the edge's wish, active = what this worker really serves (they differ when a box
        # serves its default engine model for an edge that asked for a legacy one).
        models = dict(mask=dict(selected=wish, active=active, options=options, error=self.error,
                                counter_supported=counting, taxonomy=row.get('taxonomy', f'engine/{name}/{mid}'),
                                prompt_supported=False),
                      counter=counter,
                      device=dict(selected='engine_service', running='engine_service' if active else None,
                                  options=[dict(id='engine_service', label=f'Engine {name} ({device})', available=True)]))
        info.update(self.engine_stats)
        if session:
            info['vote'] = dict(session.stats, state=session.state, period=session.gate.period, reads=session.cfg['reads'])
        what = ('engine per-island count' if per_island else 'engine image count') + (
            f" ({session.cfg['reads']}-read vote)" if session else '')
        runtime = dict(masker=f'ready (engine {name} {version})' if active else 'waiting for the engine',
                       counter=what if on else 'off' if counting else 'unsupported',
                       decoder='software', backend='engine_http', error=self.error, engine=info)
        notes = [self.engine_note] if self.engine_note else []
        if settings.get('power') in ('paused', 'off'):
            notes.append('Pause/Off stops frames to the engine; the engine process keeps running')
        if notes:
            runtime['note'] = '; '.join(notes)
        return dict(ready=self.ready, runtime=runtime, models=models, power=dict(state=settings.get('power', 'off')),
                    toggles=dict(counter=on, masks=settings.get('masks', False), overlay=True, instances=True,
                                 boxes=False, points=False, heat=False, minp=.2), error=self.error)

    def infer(self, bgr, meta):
        if not self.ready: return None
        s = self.stream['settings']
        if s['power'] != 'running' or not s['masks']: return None
        if self.synthetic:
            return dict(type='update', uid=f"synthetic-{meta['session_id']}-{meta['config_epoch']}-{meta['seq']}",
                        synthetic=True, source=self.stream['stream_id'], wall=time.time(), counter=False,
                        mask_model='synthetic', counter_heads='synthetic', n_inst=0, classes={}, t_ms={}, rate_hz=0,
                        stacks=[], instances=[])
        if self.engine_model:
            with self.case_lock:
                case_epoch = self.case_epoch
            try:
                session = self._vote_session()
                if session:
                    result = session.step(bgr, meta)  # None between reads and heartbeats
                else:
                    result = self.engines.infer(self.engine_model, bgr, meta, counter=s['counter'], tracker=self.engine_tracker)
            except Exception as exc:
                if isinstance(exc, RetryableCampaignError):
                    self.engine_stats['retries'] += 1
                elif 'contract violation' in str(exc):
                    self.engine_stats['contract_violations'] += 1
                self.error = str(exc)[:500]
                raise
            self.error = None
            with self.case_lock:
                if case_epoch != self.case_epoch:
                    if self.vote_session is not None:
                        self.vote_session.request_recount()   # a session made during this read took a read of the old box
                    return None
            if result is not None:
                from .display import attach
                attach(result, self.engines.specs.get(self.engine_model))
                self.engine_active = self.engine_model
                if not result.get('engine', {}).get('vote', {}).get('heartbeat'):
                    self.engine_stats['last_latency_ms'] = round(result['t_ms'].get('total', 0.), 1)
            return result
        if self.campaign_model:
            try:
                result = self.campaign_client.infer(self.campaign_model, bgr, meta)
            except Exception as exc:
                self.error = str(exc)[:500]
                raise
            self.error = None
            self.campaign_active = self.campaign_model
            return result
        import cv2
        import recorder
        import pipeline as module
        p = self.pipeline
        source_bgr = bgr
        bgr = cv2.resize(bgr, (1920, 1080), interpolation=cv2.INTER_AREA)
        p.src = SimpleNamespace(label=self.stream['stream_id'], epoch=p.gen, seq=meta['seq'], ref_of=lambda seq: None)
        with p.compute:
            # Track.nid belongs to live_feed's module, rather than a Pipeline.
            # Model operations are serialized by MultiWorkerRuntime; restore each
            # feed's allocator around the shared update and leave other users intact.
            track = getattr(getattr(p, 'LF', None), 'Track', None)
            previous = track.nid if track is not None else None
            if track is not None: track.nid = self.track_nid
            try:
                masker = getattr(getattr(p, 'mm', None), 'masker', None)
                source_frame = getattr(masker, 'source_frame', None)
                with source_frame(source_bgr) if source_frame else contextlib.nullcontext():
                    p.result = None
                    p._update(p.src, p.gen, bgr, meta['seq'])
            finally:
                if track is not None:
                    self.track_nid = track.nid
                    track.nid = previous
        return module.clean(recorder.label_record(p.result)) if p.result is not None else None

    def close(self):
        p = self.pipeline
        if p:
            p.stop.set()
            p.mm.unload()
            if p.lc is not None: p._drop_counter()
            self.pipeline = None
        self.campaign_active = None
        self.engine_active = None
        self.vote_session, self.vote_decided = None, False
