"""Model-free camera gateway. Inference lives exclusively on the authenticated worker.

Raw recordings are Annex-B raw.h264/raw.hevc, indexed by byte offset in
video.jsonl. Remux without inference: ffmpeg -r FPS -i raw.h264 -c copy raw.mp4.
"""
import argparse
import collections
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid

GUI = Path(__file__).resolve().parents[1] / 'mac' / 'gui'
DEFAULT_FEEDS = {
    'ptz5x': dict(label='PTZ 5x', adapter='camera', camera='cam102', configured=True),
    'ptz20x': dict(label='PTZ 20x', adapter='camera', camera='cam129', configured=True),
    'realsense': dict(label='RealSense', adapter='unconfigured', configured=False),
}
ALIASES = {'cam102': 'ptz5x', 'cam129': 'ptz20x'}


def tablet_module():
    # Existing source modules use sibling imports; no inference module is imported.
    if str(GUI) not in sys.path:
        sys.path.insert(0, str(GUI))
    import tablet_link
    return tablet_link


def strict_json(value):
    return json.dumps(value, allow_nan=False, separators=(',', ':'))


class RawRecording:
    """Bounded disk queue: disk stalls stop recording instead of stalling ingestion."""
    MAX_BYTES = 16 * 1024 * 1024
    MAX_ITEMS = 256

    def __init__(self, folder):
        self.folder, self.path, self.error = Path(folder), None, None
        self.cv = threading.Condition()
        self.q, self.qbytes = collections.deque(), 0
        self.on, self.closing, self.thread = False, False, None
        self.raw = True

    def status(self):
        return dict(on=self.on, dir=str(self.path) if self.path else None, error=self.error,
                    raw=self.raw, video=False, format='Annex-B + video.jsonl + labels.jsonl',
                    res='source', fps='source', queue_bytes=self.qbytes)

    def start(self, descriptor):
        if self.on:
            return
        self.stop()
        self.folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.folder).free < 150 * 1024 * 1024:
            raise RuntimeError('recording: less than 150 MiB free')
        self.path = self.folder / (time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
        self.path.mkdir()
        (self.path / 'session.json').write_text(strict_json(dict(stream=descriptor, raw=self.raw,
            format='Annex-B', replay='ffmpeg -r FPS -i raw.h264 -c copy raw.mp4 (use raw.hevc for HEVC)')))
        self.error, self.closing, self.on = None, False, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def offer(self, kind, value):
        if not self.on:
            return
        size = len(value[1]) if kind == 'video' else len(strict_json(value).encode())
        with self.cv:
            if not self.on:
                return
            if len(self.q) >= self.MAX_ITEMS or self.qbytes + size > self.MAX_BYTES:
                self.error, self.on, self.closing = 'recording queue overflow', False, True
            else:
                self.q.append((kind, value, size))
                self.qbytes += size
            self.cv.notify()

    def _run(self):
        raw = None
        try:
            with (self.path / 'labels.jsonl').open('w') as labels, (self.path / 'video.jsonl').open('w') as index:
                current_codec, current_session, offset = None, None, 0
                part = 0
                while True:
                    with self.cv:
                        self.cv.wait_for(lambda: self.q or self.closing, timeout=.5)
                        if not self.q:
                            if self.closing:
                                break
                            continue
                        kind, value, size = self.q.popleft()
                        self.qbytes -= size
                    if shutil.disk_usage(self.path).free < 150 * 1024 * 1024:
                        raise OSError('recording disk space below 150 MiB')
                    if kind == 'labels':
                        labels.write(strict_json(value) + '\n')
                    elif kind == 'video' and self.raw:
                        meta, au = value
                        codec = meta['codec']
                        if current_session != meta['session_id'] or current_codec != codec:
                            if not meta['keyframe']:
                                continue
                            if raw:
                                raw.close()
                            part += 1
                            filename = 'raw' + (f'_{part}' if part > 1 else '') + '.' + codec
                            raw = (self.path / filename).open('wb')
                            current_codec, current_session, offset = codec, meta['session_id'], 0
                        raw.write(au)
                        index.write(strict_json(dict(meta, file=filename, offset=offset, bytes=len(au))) + '\n')
                        offset += len(au)
        except Exception as exc:
            self.error = str(exc)[:300]
        finally:
            if raw:
                raw.close()
            with self.cv:
                self.on = False
                self.q.clear()
                self.qbytes = 0
            try:
                (self.path / 'status.json').write_text(strict_json(self.status()))
            except OSError:
                pass

    def stop(self):
        with self.cv:
            self.on, self.closing = False, True
            self.cv.notify_all()
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=5)
            if self.thread.is_alive():
                raise RuntimeError('recording disk writer did not stop')
        self.thread = None


class Fanout:
    """Source passthrough interface, scoped to a particular source instance."""
    def __init__(self, edge, source):
        self.edge, self.source = edge, source
        self.drop_pending_chunk = False
        self.relay = tablet_module().Relay(source.passthrough_codec, self._publish)

    def restart(self, seq0):
        with self.edge.lock:
            self.drop_pending_chunk = False
            self.relay.restart(seq0)
            self.edge.source_restart(self)

    def chunk(self, data):
        with self.edge.lock:
            self.relay.chunk(data)

    def au(self, seq, au):
        with self.edge.lock:
            self.relay.au(seq, au)

    def _publish(self, seq, pts, key, au):
        if self.drop_pending_chunk:
            # Keep the splitter until this boundary so Relay advances its source
            # AU number exactly once; the pre-invalidation AU is never published.
            self.drop_pending_chunk = False
            with self.relay.gop_lock:
                self.relay.gop.clear()
            return
        self.edge.publish(self, seq, pts, key, au)


class EdgeGateway:
    def __init__(self, worker, viewer=None, folder='.', stale_after=10, source_factory=None, feeds=None, result_validator=None):
        if stale_after <= 0:
            raise ValueError('stale_after must be positive')
        self.worker, self.viewer, self.folder = worker, viewer, Path(folder)
        self.result_validator = result_validator
        self.stale_after, self.source_factory = stale_after, source_factory
        self.lock = threading.RLock()
        self.source_lock = threading.Lock()
        self.feeds = copy.deepcopy(DEFAULT_FEEDS if feeds is None else feeds)
        self.src, self.src_kind, self.fanout = None, 'none', None
        self.session_id, self.config_epoch = str(uuid.uuid4()), 0
        # HOLOMED_DEFAULT_MASK_MODEL: start feeds on another model (e.g. a box's engine model); unset = seg7_432.
        default_mask = os.environ.get('HOLOMED_DEFAULT_MASK_MODEL', '').strip()
        if len(default_mask) > 256 or any(c.isspace() for c in default_mask):
            raise ValueError('HOLOMED_DEFAULT_MASK_MODEL must be a model id')
        self.settings = dict(power='running', mask_model=default_mask or 'seg7_432', counter_heads='pool_v1', counter=True,
                             masks=True, min_rings=4, n=9, count_period=0.0, mask_period=2.0, device='cuda',
                             sam3_prompt='surgical instrument')
        self.display = dict(overlay=True, instances=True, boxes=False, points=False, heat=False, minp=.5)
        self.provenance = collections.OrderedDict()
        self.last_seq, self.result, self.result_time = -1, None, 0
        self.cloud, self.connected, self.error = {}, False, 'worker disconnected'
        self.need_key = True
        self.rec = RawRecording(self.folder / 'recordings')
        self.last_snapshot, self.stopped = None, False

    def descriptor(self):
        with self.lock:
            st = getattr(self.src, 'stream', {}) or {}
            return dict(v=1, stream_id=self.src_kind, session_id=self.session_id, config_epoch=self.config_epoch,
                        codec=getattr(self.src, 'passthrough_codec', 'h264'),
                        width=st.get('width') or 3840, height=st.get('height') or 2160,
                        fps=getattr(self.src, 'nominal_fps', 20) or 20,
                        frame=dict(width=1920, height=1080), settings=dict(self.settings), stale_after=self.stale_after)

    def empty_labels(self):
        return dict(v=1, uid=uuid.uuid4().hex, type='update', seq=0, stream_id=self.src_kind,
                    session_id=self.session_id, config_epoch=self.config_epoch, capture_monotonic_us=0,
                    frame=dict(width=1920, height=1080), source=self.src_kind, counter=False,
                    mask_model=None, counter_heads=None, n_inst=0, classes={}, t_ms={}, rate_hz=0,
                    stacks=[], instances=[], stale=True)

    def _clear(self, error, reset=False):
        self.result, self.result_time, self.error = None, 0, error
        if self.viewer:
            if reset:
                self.viewer.reset_stream(self.empty_labels())
            else:
                self.viewer.on_result(self.empty_labels())

    def _invalidate(self, rotate=False):
        if rotate:
            self.session_id = str(uuid.uuid4())
        self.provenance.clear()
        self.last_seq, self.need_key, self.cloud = -1, True, {}
        if self.fanout:
            if self.fanout.relay.split.buf:
                self.fanout.drop_pending_chunk = True
            with self.fanout.relay.gop_lock:
                self.fanout.relay.gop.clear()
        self._clear('worker awaiting current stream/settings', reset=True)
        self.worker.set_stream(self.descriptor() if self.src else None)

    def attach_source(self, kind, source):
        with self.lock:
            self.src_kind, self.src = kind, source
            self.fanout = Fanout(self, source) if source else None
            if source:
                source.passthrough = self.fanout
            if self.viewer and hasattr(self.viewer, 'relay'):
                self.viewer.relay = self.fanout.relay if source else None
                self.viewer.relay_src = source
            self._invalidate(rotate=True)

    def source_restart(self, fanout):
        with self.lock:
            if fanout is self.fanout:
                # Sources may discover/switch codec while reconnecting.
                codec = fanout.source.passthrough_codec
                if fanout.relay.codec != codec:
                    fanout.relay = tablet_module().Relay(codec, fanout._publish)
                    if self.viewer and hasattr(self.viewer, 'relay'):
                        self.viewer.relay = fanout.relay
                self._invalidate(rotate=True)

    def publish(self, fanout, seq, pts, key, au):
        with self.lock:
            if self.stopped or fanout is not self.fanout:
                return
            if self.viewer:
                self.viewer._on_au(seq, pts, key, au)
            if self.need_key and not key:
                return
            self.need_key = False
            meta = dict(stream_id=self.src_kind, session_id=self.session_id, config_epoch=self.config_epoch,
                        seq=seq, capture_monotonic_us=pts, keyframe=key)
            # WorkerServer.publish queues only; no socket/disk operations in this callback.
            self.worker.publish(meta, au)
            self.provenance[seq] = pts
            while len(self.provenance) > 1024:
                self.provenance.popitem(last=False)
            self.rec.offer('video', (dict(meta, codec=self.descriptor()['codec']), au))

    def _current(self, obj):
        return all(obj.get(k) == v for k, v in (('stream_id', self.src_kind), ('session_id', self.session_id),
                                                ('config_epoch', self.config_epoch)))

    def on_result(self, record):
        try:
            validator = self.result_validator
            if validator is None:
                from offload.protocol import validate_result
                validator = validate_result
            record = validator(record)
            encoded = strict_json(record)
            if len(encoded.encode()) > 4 * 1024 * 1024:
                return False
            r = json.loads(encoded)
            seq, capture = r['seq'], r['capture_monotonic_us']
            if type(seq) is not int or seq < 0 or type(capture) is not int or r.get('v') != 1:
                return False
            if r.get('frame') != dict(width=1920, height=1080):
                return False
        except (KeyError, ValueError, TypeError):
            return False
        with self.lock:
            now = time.monotonic()
            if not self._current(r) or seq <= self.last_seq or self.provenance.get(seq) != capture:
                return False
            if not 0 <= now - capture / 1e6 <= self.stale_after:
                return False
            self.last_seq, self.result_time, self.error = seq, capture / 1e6, None
            if self.src and hasattr(self.src, 'ref_of'):
                r['ref'] = self.src.ref_of(seq)
            self.result = r
            self.rec.offer('labels', r)
            if self.viewer:
                self.viewer.on_result(r)
            return True

    def on_worker_state(self, state):
        with self.lock:
            if 'connected' in state:
                self.connected = bool(state['connected'])
                if not self.connected:
                    self._invalidate(rotate=True)
                    self._clear('worker disconnected')
                return
            if not self._current(state):
                return
            self.cloud = copy.deepcopy(state)
            self.error = state.get('error') or (None if state.get('ready') else 'worker not ready')
            if not state.get('ready'):
                self._clear(self.error)

    def check_stale(self, now=None):
        with self.lock:
            if self.result is not None and (now or time.monotonic()) - self.result_time > self.stale_after:
                self._clear('worker results stale')

    def state(self):
        with self.lock:
            self.check_stale()
            cloud = self.cloud
            models = copy.deepcopy(cloud.get('models') or {})
            for key, desired in (('mask', self.settings['mask_model']), ('counter', self.settings['counter_heads']),
                                 ('device', 'cuda')):
                item = models.setdefault(key, {})
                item['selected'] = desired
                item.setdefault('active', None)
                item.setdefault('options', [dict(id=desired, label=desired)])
            return dict(feeds={k: {a: copy.deepcopy(b) for a, b in v.items() if a != 'url'}
                               for k, v in self.feeds.items()}, source=dict(kind={'ptz5x': 'cam102', 'ptz20x': 'cam129'}.get(self.src_kind, self.src_kind),
                                    feed_id=ALIASES.get(self.src_kind, self.src_kind), label=getattr(self.src, 'label', None),
                                    status=getattr(self.src, 'status', 'none'), error=getattr(self.src, 'error', None)),
                        runtime=dict(cloud.get('runtime') or {}, error=self.error, mode='cloud',
                                     connected=self.connected, ready=bool(cloud.get('ready'))),
                        models=models, desired=dict(self.settings), active=copy.deepcopy(cloud),
                        power=dict(cloud.get('power') or {}, state=self.settings['power'], loading=not bool(cloud.get('ready'))),
                        toggles=dict(self.display, counter=self.settings['counter'], masks=self.settings['masks']),
                        result=copy.deepcopy(self.result), recording=self.rec.status(), last_snapshot=self.last_snapshot)

    def _configure(self, **changes):
        with self.lock:
            if any(self.settings[k] != v for k, v in changes.items()):
                self.settings.update(changes)
                self.config_epoch += 1
                self._invalidate()

    def set_power(self, state):
        if state not in ('running', 'paused', 'off'):
            raise ValueError('power must be running, paused or off')
        self._configure(power=state)

    def toggle(self, **changes):
        if set(changes) - {'counter', 'masks', *self.display}:
            raise ValueError('unknown toggle')
        for k, v in changes.items():
            if k == 'minp':
                if not isinstance(v, (float, int)) or not 0 <= v <= 1:
                    raise ValueError('minp must be between 0 and 1')
            elif type(v) is not bool:
                raise ValueError(f'{k} must be boolean')
        with self.lock:
            self.display.update({k: v for k, v in changes.items() if k in self.display})
            self._configure(**{k: v for k, v in changes.items() if k in ('counter', 'masks')})

    def _model_ids(self, kind):
        static = {'mask': {'seg7_432'}, 'counter': {'pool_v1', 'quinn_x3', 'quentin_last_x3',
                  'quinn_s0', 'quinn_s1', 'quinn_s2', 'quentin_last_s0', 'quentin_last_s1', 'quentin_last_s2'}}
        options = (self.cloud.get('models', {}).get(kind) or {}).get('options')
        return {o['id'] for o in options if o.get('enabled', True)} if options else static[kind]

    def set_mask_model(self, mid):
        with self.lock:
            if mid not in self._model_ids('mask'):
                raise ValueError('unknown or unavailable cloud mask model')
            self._configure(mask_model=mid)

    def set_sam3_prompt(self, text):
        from offload.protocol import validate_sam3_prompt
        prompt = validate_sam3_prompt(text)
        with self.lock:
            if self.settings['mask_model'] != 'sam31':
                raise ValueError('select SAM 3.1 before setting its prompt')
            if not self.cloud.get('models', {}).get('mask', {}).get('prompt_supported'):
                raise ValueError('cloud worker does not support SAM 3.1 prompts')
            self._configure(sam3_prompt=prompt)

    def set_counter(self, cid):
        with self.lock:
            if cid not in self._model_ids('counter'):
                raise ValueError('unknown or unavailable cloud counter')
            self._configure(counter_heads=cid)

    def set_device(self, device):
        if device != 'cuda':
            raise ValueError('cloud inference requires cuda')

    def resolve_feed(self, kind):
        feed = ALIASES.get(kind, kind)
        if feed != 'none' and feed not in self.feeds:
            raise ValueError('unknown source')
        return feed

    def set_source(self, kind):
        feed = self.resolve_feed(kind)
        spec = self.feeds.get(feed, {})
        if feed != 'none' and not spec.get('configured') and self.source_factory is None:
            raise ValueError(f'configure {feed} with an RTSP/file URL; USB capture needs a source adapter')
        with self.source_lock:
            if self.rec.on:
                self.rec.stop()
            with self.lock:
                old = self.src
                self.attach_source('none', None)
            if old:
                old.close()
            if feed != 'none':
                if self.source_factory:
                    source = self.source_factory(feed)
                else:
                    tablet_module()
                    import sources
                    if spec.get('adapter') == 'realsense':
                        from .realsense import RealSenseSource
                        source = RealSenseSource(spec['url'], width=spec.get('width', 1280),
                                                 height=spec.get('height', 720), fps=spec.get('fps', 30),
                                                 encoder=spec.get('encoder', 'software'))
                    elif spec.get('adapter') == 'camera':
                        source = sources.camera_source(spec['camera'])
                    elif spec.get('adapter') in ('rtsp', 'file'):
                        if not sources.LINUX:
                            raise ValueError('custom RTSP/file feed adapter currently requires Jetson/GStreamer')
                        import sources_linux
                        source = sources_linux.GstCamSource(spec.get('camera', feed), url=spec['url'])
                    else:
                        raise ValueError(f'unsupported source adapter {spec.get("adapter")!r}')
                self.attach_source(feed, source)
                source.start()

    def record_config(self, res=None, fps=None, raw=None, video=None):
        if video:
            raise ValueError('burned-in recording is unsupported in cloud mode; use raw + JSONL')
        if res not in (None, 'source') or fps not in (None, 'source'):
            raise ValueError('cloud raw recording preserves source resolution and fps')
        if raw is not None:
            if self.rec.on:
                raise ValueError('stop recording before changing raw setting')
            self.rec.raw = bool(raw)

    def record(self, on):
        with self.source_lock:
            if on:
                if self.src is None:
                    raise ValueError('select a source before recording')
                self.rec.start(self.descriptor())
            else:
                self.rec.stop()

    def snapshot(self):
        import cv2
        import numpy as np
        with self.lock:
            self.check_stale()
            frame = self.src.latest()[0] if self.src else None
            result = copy.deepcopy(self.result)
        if frame is None:
            raise RuntimeError('no local decoded frame yet')
        folder = self.folder / 'snapshots'
        folder.mkdir(parents=True, exist_ok=True)
        name = time.strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
        overlay = frame.copy()
        for stack in (result or {}).get('stacks', []):
            polys = [np.asarray(p, np.int32) for p in stack.get('polys', []) if len(p) >= 3]
            if polys:
                cv2.polylines(overlay, polys, True, (0, 255, 0), 2)
                xy = tuple(polys[0][0].reshape(-1)[:2])
                cv2.putText(overlay, str(stack.get('shown', stack.get('count', '?'))), xy,
                            cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0), 2)
        files = [name + '_raw.png', name + '_overlay.jpg', name + '.json']
        if not cv2.imwrite(str(folder / files[0]), frame) or not cv2.imwrite(str(folder / files[1]), overlay):
            raise RuntimeError('snapshot image write failed')
        (folder / files[2]).write_text(strict_json(dict(stream=self.descriptor(), result=result)))
        self.last_snapshot = str(folder / files[1])
        return dict(name=name, dir=str(folder), files=files)

    def stop(self):
        with self.lock:
            self.stopped = True
            src, self.src = self.src, None
        if src:
            src.close()
        self.rec.stop()


class SyntheticSource:
    """Finite software H264 fixture, sharing exactly one compressed feed with all peers."""
    passthrough_codec = 'h264'
    nominal_fps = 10
    stream = dict(width=320, height=240)
    label = 'synthetic test video'
    status, error, seq = 'starting', None, 0
    passthrough = None

    def __init__(self, duration=10, width=320, height=240, fps=10):
        self.duration = duration
        self.stream, self.nominal_fps = dict(width=width, height=height), fps
        self.on_frame = None
        self.stop_ev = threading.Event()
        self.lock = threading.Lock()
        self.frame, self.frame_time, self.proc = None, 0, None
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()
        return self

    def latest(self):
        with self.lock:
            return self.frame, self.seq, self.frame_time

    def ref_of(self, seq):
        return dict(synthetic=True, index=seq)

    def _run(self):
        try:
            import av
            import cv2
            tl = tablet_module()
            decoder = av.CodecContext.create('h264', 'r')
            def emit(au):
                self.seq += 1
                self.passthrough.au(self.seq, au)
                for frame in decoder.decode(av.Packet(au)):
                    image = cv2.resize(frame.to_ndarray(format='bgr24'), (1920, 1080), interpolation=cv2.INTER_AREA)
                    with self.lock:
                        self.frame, self.frame_time = image, time.monotonic()
                    if self.on_frame:
                        self.on_frame(image, self.frame_time, self)
            split = tl.AUSplitter('h264', emit)
            self.passthrough.restart(1)
            cmd = [shutil.which('ffmpeg') or 'ffmpeg', '-hide_banner', '-loglevel', 'error', '-re',
                   '-f', 'lavfi', '-i', f'testsrc2=size={self.stream["width"]}x{self.stream["height"]}:rate={self.nominal_fps}', '-t', str(self.duration),
                   '-an', '-c:v', 'libx264', '-threads', '1', '-preset', 'ultrafast', '-tune', 'zerolatency',
                   '-g', str(self.nominal_fps), '-bf', '0', '-bsf:v', 'h264_metadata=aud=insert', '-f', 'h264', '-']
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            self.status = 'running'
            while not self.stop_ev.is_set():
                data = os.read(self.proc.stdout.fileno(), 65536)
                if not data:
                    break
                split.feed(data)
            if not self.stop_ev.is_set():
                split.flush()
                if self.proc.wait(timeout=3):
                    raise RuntimeError('synthetic ffmpeg failed')
                self.status = 'complete'
        except Exception as exc:
            self.status, self.error = 'error', str(exc)[:300]
        finally:
            if self.proc and self.proc.poll() is None:
                self.proc.kill()
                self.proc.wait(timeout=3)
            if self.proc and self.proc.stdout:
                self.proc.stdout.close()

    def close(self):
        self.stop_ev.set()
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join(timeout=4)


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source', default='none', help='ptz5x, ptz20x, realsense, none (cam102/cam129 aliases supported)')
    ap.add_argument('--viewer-host', default='127.0.0.1')
    ap.add_argument('--viewer-port', default=8770, type=int)
    ap.add_argument('--worker-host', default='127.0.0.1')
    ap.add_argument('--worker-port', default=8771, type=int)
    ap.add_argument('--worker-token-file', required=True)
    ap.add_argument('--folder', default=str(Path.home() / '.config' / 'holomed' / 'cloud-edge'))
    ap.add_argument('--max-viewers', default=8, type=int)
    ap.add_argument('--stale-after', default=10, type=float)
    ap.add_argument('--camera-url', action='append', default=[], metavar='FEED=URL', help='feed rtsp://, file://, or USB realsense://SERIAL URL')
    ap.add_argument('--realsense-size', default='1280x720', metavar='WIDTHxHEIGHT', help='USB color profile dimensions')
    ap.add_argument('--realsense-fps', type=int, default=30, help='USB color profile fps')
    ap.add_argument('--realsense-encoder', default='software', choices=('software', 'auto'),
                    help='bounded libx264/PyAV encoder; auto is a compatibility alias for software')
    ap.add_argument('--synthetic', action='store_true', help='explicit model-free H264 video fixture')
    ap.add_argument('--duration', type=float, help='stop after this many seconds')
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    if args.duration is not None and args.duration <= 0:
        raise SystemExit('--duration must be positive')
    # Help/import do not load source, ML, PyAV or OpenCV dependencies.
    from offload.protocol import load_token
    from offload.transport import WorkerServer
    tl = tablet_module()
    edge = EdgeGateway(None, folder=args.folder, stale_after=args.stale_after)
    link = tl.TabletLink(edge, host=args.viewer_host, port=args.viewer_port,
                         folder=str(Path(args.folder) / 'viewers'), max_clients=args.max_viewers,
                         video='passthrough')
    edge.viewer = link
    worker = WorkerServer(args.worker_host, args.worker_port, link.trust.context(),
                          load_token(args.worker_token_file), edge.on_result, edge.on_worker_state)
    edge.worker = worker
    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stopped.set())
    try:
        import sources
        for override in args.camera_url:
            name, sep, url = override.partition('=')
            if not sep or not name or not url.startswith(('rtsp://', 'rtsps://', 'file://', 'realsense://')):
                raise ValueError('--camera-url requires FEED=rtsp://..., file://..., or realsense://SERIAL')
            name = ALIASES.get(name, name)
            spec = edge.feeds.setdefault(name, dict(label=name))
            if url.startswith('realsense://'):
                try:
                    width, height = (int(x) for x in args.realsense_size.lower().split('x'))
                except ValueError as exc:
                    raise ValueError('--realsense-size requires WIDTHxHEIGHT') from exc
                spec.update(adapter='realsense', url=url, configured=True, width=width, height=height,
                            fps=args.realsense_fps, encoder=args.realsense_encoder)
            else:
                spec.update(adapter='file' if url.startswith('file://') else 'rtsp', url=url, configured=True)
        worker.start()
        link.start()
        if args.synthetic:
            edge.source_factory = lambda kind: SyntheticSource(args.duration or 10)
            edge.set_source(args.source if args.source != 'none' else 'cam102')
        else:
            edge.set_source(args.source)
        start = time.monotonic()
        while not stopped.wait(.2):
            edge.check_stale()
            if args.duration and time.monotonic() - start >= args.duration:
                break
    finally:
        edge.stop()
        worker.stop()
        link.stop()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
