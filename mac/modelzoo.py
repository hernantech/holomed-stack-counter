"""modelzoo.py - the mask-model selector: registry, a per-model ONNX masker, and a lazy loader with a small cache.

A "mask model" is the segmenter whose instance masks are grouped into stacks (live_masks.stack_components) before the counter
runs. Today's is `seg7_432` (RF-DETR seg-medium, 7 classes, 432 px, conf 0.5). The class-agnostic RF-DETR seg-medium exports
(one class `instrument`, 864 px or 1296 px for K1, tau 0.385) are listed in

    deployment/top_model_serving/registry.json      (written by the export job; list of entries, or {"models": [...]})
      entry: id, label, path (absolute, or relative to the registry's folder), res, classes, tau, deployable, sha256;
             optional cls_cols (logit column of each class), kind ('onnx' | 'pipeline' | 'sam31'), group (classes to group), note.

With a separate data root (macshim.ROOT, e.g. the packaged app) the ONNX files live in ROOT/top_model_serving/onnx/. A
registry.json there is used if present; otherwise the code root's, with its relative paths resolved against ROOT's folder.

Entries whose file is missing are listed as disabled with the reason; a two-model pipeline (Z1) is listed as not yet supported.

OnnxMasker has RfdetrMasker's call contract, bgr -> (instances [name, score, class_id, xyxy, mask], {rf_pre, rf_infer, rf_post}),
but takes resolution, classes, logit columns and threshold per instance. live_masks / rfdetr_post read those from process-global
env vars (HOLOMED_RES / HOLOMED_CLASSES); nothing here sets them, and the frozen files are not touched. The default model uses
the frozen RfdetrMasker itself.
"""
import collections
import contextlib
import hashlib
import importlib.util
import json
import os
import threading
import time

import numpy as np

import macshim

SERVING = os.path.join(macshim.ROOT, 'top_model_serving')                  # onnx/ (fetched)
CODE_SERVING = os.path.join(macshim.DEPLOYMENT, 'top_model_serving')       # == SERVING in a checkout
REGISTRY = next((p for p in (os.path.join(SERVING, 'registry.json'), os.path.join(CODE_SERVING, 'registry.json'))
                 if os.path.exists(p)), os.path.join(SERVING, 'registry.json'))
DEFAULT_ID = 'seg7_432'
ALL7 = ('forcep', 'forcep_stack', 'fork', 'retractor', 'scalpel', 'suction', 'tweezer')
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ---------------------------------------------------------------------- registry
def default_entry(group=ALL7):
    return dict(id=DEFAULT_ID, label='RF-DETR seg-medium, 7 classes', path=macshim.ONNX, res=432, classes=list(ALL7),
                cls_cols=list(range(7)), tau=0.5, kind='legacy', deployable=True, sha256=None, group=list(group),
                note='the live default', source='built in')


def _entry(raw, base):
    """One registry row -> a normalised entry (enabled / reason filled in)."""
    eid = str(raw['id'])
    path = raw.get('path') or ''
    if path and not os.path.isabs(path):
        path = os.path.normpath(os.path.join(base, path))
    classes = list(raw.get('classes') or ['instrument'])
    one = classes == ['instrument']
    tau = raw.get('tau', raw.get('conf'))
    e = dict(id=eid, label=str(raw.get('label') or eid), path=path, res=int(raw.get('res') or 0), classes=classes,
             cls_cols=list(raw.get('cls_cols') or range(len(classes))), tau=float(tau if tau is not None else (0.385 if one else 0.5)),
             kind=str(raw.get('kind') or 'onnx'), deployable=raw.get('deployable', True), sha256=raw.get('sha256'),
             group=list(raw.get('group') or classes), note=str(raw.get('note') or ''), source='registry',
             extra={k: v for k, v in raw.items() if k not in ('id', 'label', 'path', 'res', 'classes', 'tau', 'conf', 'deployable',
                                                              'sha256', 'cls_cols', 'kind', 'group', 'note')})
    return e


def load_registry(path=REGISTRY, group7=ALL7, cloud=False):
    """-> (entries, problem). Default stays first; only cloud workers offer optional CUDA SAM3.1."""
    entries, problem = [default_entry(group7)], None
    if os.path.exists(path):
        try:
            with open(path) as registry:
                raw = json.load(registry)
            rows = raw.get('models', raw) if isinstance(raw, dict) else raw
            if isinstance(rows, dict):
                rows = [dict(v, id=v.get('id', k)) for k, v in rows.items()]
            seen = {DEFAULT_ID}
            base = os.path.dirname(os.path.abspath(path))
            if base == os.path.abspath(CODE_SERVING):     # the shipped registry: its models were fetched into the data root
                base = SERVING
            for r in rows:
                e = _entry(r, base)
                if e['id'] not in seen:
                    seen.add(e['id'])
                    entries.append(e)
        except Exception as ex:
            problem = f'registry {path}: {ex!r}'[:200]
    if cloud and not any(e['id'] == 'sam31' for e in entries):
        from sam31_masker import CHECKPOINT, CHECKPOINT_SHA256
        entries.append(dict(id='sam31', label='SAM3.1 (text prompt, cloud CUDA)', path=CHECKPOINT,
                            res=1008, classes=['instrument'], cls_cols=[0], tau=0.5, kind='sam31',
                            deployable=True, sha256=CHECKPOINT_SHA256, group=['instrument'],
                            note='Text prompt; decoded source pixels, SAM 1008px preprocessing, 1080p output', source='built in'))
    if not any(e['id'].lower().startswith('z1') for e in entries):
        entries.append(dict(id='z1', label='Z1: zoom + crop specialist (2-model pipeline)', path='', res=864, classes=['instrument'],
                            cls_cols=[0], tau=0.385, kind='pipeline', deployable=False, sha256=None, group=['instrument'],
                            note='', source='built in'))
    for e in entries:
        e['enabled'], e['reason'] = True, ''
        if e['kind'] == 'sam31' and not cloud:
            e['enabled'], e['reason'] = False, 'SAM3.1 requires the cloud CUDA worker'
        elif e['kind'] not in ('onnx', 'legacy', 'sam31') or e['id'].lower().startswith('z1'):
            e['enabled'], e['reason'] = False, 'not yet supported (two-model zoom + crop pipeline)' if e['id'].lower().startswith('z1') \
                else f"not yet supported (kind {e['kind']!r}, not a single ONNX)"
        elif not e['path'] or not os.path.isfile(e['path']):
            e['enabled'], e['reason'] = False, 'file missing: ' + (e['path'] or '(no path in the registry)')
        elif e['res'] <= 0:
            e['enabled'], e['reason'] = False, 'registry entry has no res'
        elif e['kind'] == 'sam31':
            missing = [name for name in ('sam3', 'torch') if importlib.util.find_spec(name) is None]
            if missing:
                e['enabled'], e['reason'] = False, 'optional dependency missing: ' + ', '.join(missing)
    return entries, problem


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------- masker
class OnnxMasker:
    """rfdetr_post's pre/post math with per-instance resolution / classes / columns / threshold (see the module docstring).

    Logit columns: `classes[i]` is read from column `cls_cols[i]`; every other column (the background one) is dropped, exactly
    like rfdetr_post's `cls < NUM_CLASSES`. conf = the model's tau."""

    def __init__(self, path, res, classes, cls_cols=None, conf=0.385, threads=4):
        import onnxruntime as ort
        self.res, self.classes, self.conf = int(res), list(classes), float(conf)
        self.cls_cols = list(cls_cols if cls_cols is not None else range(len(classes)))
        self.col_of = {c: i for i, c in enumerate(self.cls_cols)}            # logit column -> class index
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        prov = [p for p in ('CUDAExecutionProvider', 'CPUExecutionProvider') if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(path, sess_options=so, providers=prov)
        self.iname = self.sess.get_inputs()[0].name
        self.onames = [o.name for o in self.sess.get_outputs()]
        self.providers = self.sess.get_providers()

    def preprocess(self, bgr):
        import cv2
        r = self.res
        interp = cv2.INTER_AREA if (bgr.shape[0] > r or bgr.shape[1] > r) else cv2.INTER_LINEAR
        rgb = cv2.cvtColor(cv2.resize(bgr, (r, r), interpolation=interp), cv2.COLOR_BGR2RGB)
        img = (rgb.astype(np.float32) / 255.0 - _MEAN) / _STD
        return np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)

    def decode(self, dets, labels, masks, hw, num_select=300):
        import cv2
        H, W = hw
        logits, boxes = labels[0], dets[0]
        nq, nc = logits.shape
        prob = np.nan_to_num((1.0 / (1.0 + np.exp(-logits))).reshape(-1), nan=0.0, posinf=1.0, neginf=0.0)   # == rfdetr_post
        k = min(num_select, prob.shape[0])
        top = np.argpartition(-prob, k - 1)[:k]
        top = top[np.argsort(-prob[top])]
        scores, q_idx, col = prob[top], top // nc, top % nc
        keep = (scores > self.conf) & np.isin(col, self.cls_cols)
        scores, q_idx, col = scores[keep], q_idx[keep], col[keep]
        b = boxes[q_idx]
        x0, y0 = (b[:, 0] - 0.5 * b[:, 2]) * W, (b[:, 1] - 0.5 * b[:, 3]) * H
        x1, y1 = (b[:, 0] + 0.5 * b[:, 2]) * W, (b[:, 1] + 0.5 * b[:, 3]) * H
        out = []
        for i in range(len(scores)):
            m = None
            if masks is not None:
                m = cv2.resize(masks[0, q_idx[i]], (W, H), interpolation=cv2.INTER_LINEAR) > 0.0
            ci = self.col_of[int(col[i])]
            out.append(dict(score=float(scores[i]), class_id=ci, name=self.classes[ci],
                            xyxy=[int(round(x0[i])), int(round(y0[i])), int(round(x1[i])), int(round(y1[i]))], mask=m))
        return out

    def __call__(self, bgr):
        t0 = time.perf_counter()
        x = self.preprocess(bgr)
        t1 = time.perf_counter()
        o = dict(zip(self.onames, self.sess.run(None, {self.iname: x})))
        t2 = time.perf_counter()
        inst = self.decode(o['dets'], o['labels'], o['masks'], bgr.shape[:2])
        t3 = time.perf_counter()
        return inst, dict(rf_pre=t1 - t0, rf_infer=t2 - t1, rf_post=t3 - t2)


def build_masker(e, threads=4):
    """Entry -> a masker with the RfdetrMasker call contract. Needs macshim.install() to have run (live_masks patch)."""
    if e['kind'] == 'sam31':
        from sam31_masker import Sam31Masker
        return Sam31Masker(e['path'], conf=e['tau'])
    if e['kind'] == 'legacy':
        import live_masks as LM
        return LM.RfdetrMasker(e['path'], threads=threads, conf=e['tau'])
    return OnnxMasker(e['path'], e['res'], e['classes'], e['cls_cols'], e['tau'], threads)


# ---------------------------------------------------------------------- lazy loader + cache
class MaskerManager:
    """Loads maskers lazily on a background thread and keeps the last `cache` of them, so switching back is instant.

    select(id) never blocks: a cached model becomes active at once; otherwise state[id] = loading, the previous model stays
    active (the video and the counts keep going), and the new one is swapped in when ready (on_activate(id) is called then).
    A failed load reverts the selection to the active model and records the error. The loader waits for `gate` (set once
    macshim.install() has run), and loads one model at a time."""

    def __init__(self, entries, threads=4, cache=3, on_activate=None, log=print, lock=None):
        self.entries = collections.OrderedDict((e['id'], e) for e in entries)
        self.threads, self.cache_n, self.on_activate, self.log = threads, max(1, cache), on_activate, log
        self.lock = lock                                  # held while a model builds + warms up: the app's compute lock (one model running at a time)
        self.gate = threading.Event()
        self.cache = collections.OrderedDict()            # id -> masker, least recently used first
        self.info = {i: dict(state='idle' if e['enabled'] else 'disabled', load_s=None, warm_s=None, error=None, t_start=None, sha_ok=None)
                     for i, e in self.entries.items()}
        self.active, self.masker, self.desired, self.error = None, None, None, None
        self._lock, self._load_lock, self._token = threading.RLock(), threading.Lock(), 0
        self._dropped = False                             # unload() set it: a load that finishes before the next select() is discarded

    def select(self, mid):
        e = self.entries.get(mid)
        if e is None:
            raise ValueError(f'unknown mask model {mid!r}; options: {", ".join(self.entries)}')
        if not e['enabled']:
            raise ValueError(f"{mid}: {e['reason']}")
        with self._lock:
            self.desired, self.error, self._dropped = mid, None, False
            self._token += 1
            if mid in self.cache:
                self.cache.move_to_end(mid)
                self._activate(mid)
                return None
            if self.info[mid]['state'] == 'loading':
                return None                               # already on its way; _load activates it if still desired
            self.info[mid].update(state='loading', error=None, t_start=time.monotonic())
        th = threading.Thread(target=self._load, args=(mid,), daemon=True)
        th.start()
        return th

    def _activate(self, mid):                              # caller holds _lock
        self.active, self.masker = mid, self.cache[mid]
        self.desired = mid
        if self.on_activate:
            self.on_activate(mid)

    def unload(self):
        """Drop every loaded masker (the power switch's Off): nothing runs until select() loads one again. The selection is
        kept, so select(self.desired) brings the same model back. Returns the ids that were loaded."""
        with self._lock:
            had = list(self.cache)
            self.cache.clear()
            self.masker, self.active, self._dropped = None, None, True
            for i in had:
                if self.info[i]['state'] == 'ready':
                    self.info[i]['state'] = 'idle'
            return had

    def _load(self, mid):
        e = self.entries[mid]
        try:
            self.gate.wait()
            with self._load_lock, (self.lock if self.lock is not None else contextlib.nullcontext()):
                t0 = time.monotonic()
                self.info[mid]['t_start'] = t0
                if e.get('sha256') and e['kind'] != 'sam31':
                    self.info[mid]['sha_ok'] = sha256_of(e['path']).lower() == str(e['sha256']).lower()
                m = build_masker(e, self.threads)
                if e['kind'] == 'sam31':
                    self.info[mid]['sha_ok'] = True  # adapter enforces the official checksum before construction
                t1 = time.monotonic()
                m(np.full((1080, 1920, 3), 127, np.uint8))        # warm-up: initialize the backend's inference buffers
                t2 = time.monotonic()
            with self._lock:
                if self._dropped:                                 # unload() ran while this loaded (Off): keep nothing in memory
                    self.info[mid].update(state='idle', load_s=round(t1 - t0, 2), warm_s=round(t2 - t1, 2), error=None)
                    self.log(f'mask model {mid}: loaded while the models were turned off, discarded')
                    return
                self.cache[mid] = m
                self.info[mid].update(state='ready', load_s=round(t1 - t0, 2), warm_s=round(t2 - t1, 2), error=None)
                while len(self.cache) > self.cache_n:         # evict the least recently used that is neither active nor wanted
                    old = next((k for k in self.cache if k not in (self.active, self.desired, mid)), None)
                    if old is None:
                        break
                    del self.cache[old]
                    self.info[old]['state'] = 'idle'
                self.log(f'mask model {mid}: loaded in {t1 - t0:.1f} s, first run {t2 - t1:.1f} s, providers {m.providers if hasattr(m, "providers") else "?"}')
                if self.desired == mid:
                    self._activate(mid)
        except Exception as ex:
            msg = f'{type(ex).__name__}: {ex}'[:300]
            self.log(f'mask model {mid}: load failed: {msg}')
            with self._lock:
                self.info[mid].update(state='failed', error=msg)
                self.error = f'{mid}: {msg}'
                if self.desired == mid:
                    self.desired = self.active                 # revert the dropdown to what is really running

    def snapshot(self):
        """Plain data for the UIs: option rows plus selection / load state."""
        with self._lock:
            now = time.monotonic()
            opts = []
            for i, e in self.entries.items():
                inf = dict(self.info[i])
                opts.append(dict(id=i, label=e['label'], enabled=e['enabled'], reason=e['reason'], state=inf['state'], res=e['res'],
                                 classes=e['classes'], tau=e['tau'], deployable=e['deployable'], load_s=inf['load_s'], warm_s=inf['warm_s'],
                                 error=inf['error'], sha_ok=inf['sha_ok'], path=e['path'], sha256=e['sha256'], note=e['note'],
                                 loading_s=round(now - inf['t_start'], 1) if inf['state'] == 'loading' and inf['t_start'] else None,
                                 cached=i in self.cache))
            loading = [o['id'] for o in opts if o['state'] == 'loading']
            return dict(options=opts, selected=self.desired or self.active, active=self.active, loading=loading[0] if loading else None,
                        error=self.error)
