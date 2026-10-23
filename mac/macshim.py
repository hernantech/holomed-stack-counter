"""macshim.py - run the pool v1 counter (Quinn x3 + Quentin-last x3) on an Apple-silicon Mac (MPS or CPU).

quinn_quentin_pool_v1/ is a mirror of the workstation deploy folder (frozen code + heads, SHA256SUMS), so nothing in it
is edited. This module points that code at the local copies and patches the few CUDA-only calls it makes at runtime:

  CoLSR repo + colsr_infer.py   deployment/colsr/             (CF_PAPERS; bert-base-uncased in CoLSR/checkpoints)
  CoLSR released weights        deployment/colsr/weights/colsr_released_model_only.pth (sha256 eb242856...91b)
  real_v2 eval frames + masks   deployment/data/real_v2/      (the 214 1080p PNGs the Mayo tables were scored on)
  Mayo reference tables         deployment/data/cf_root/      (CF_ROOT, read by parity_compare.py)
  RF-DETR seg-medium op16 ONNX  deployment/top_model_serving/onnx/0_seg7_432/seg-medium_1k_30ep_op16.onnx (QQ_SEG7_ONNX overrides)
                                (md5 615ec344... = the Orin's ~/models/rfdetr/seg-medium_1k_30ep_op16.onnx)

Patches (applied by install(), only when CUDA is absent):
  - colsr_infer.build_args: args.device = 'cpu'. build_groundingdino moves the (unused) criterion to args.device, which
    defaults to 'cuda'; TokExtractor moves the model to the real device afterwards.
  - torch.cuda.synchronize -> torch.mps.synchronize (MPS) or a no-op (CPU), for live_count's stage timing.
  - torch.cuda.max_memory_allocated / _reserved -> MPS driver memory (or 0), for live_count's eval summary.
  - live_count.LiveCounter -> MacCounter (Mac defaults, fp32 only: autocast('cuda') would silently be a no-op here).
  - live_masks.RfdetrMasker default ONNX -> the local file.
  - MacCounter.reselect(out, heads): the counter selector. All six heads always run; a selection only changes which heads'
    expectations are averaged (and which points / density maps are drawn), so switching is a re-read of the last result.
    Selecting all six (the default) returns `out` untouched, i.e. bit-identical to the frozen pool v1 readout.
CoLSR's deformable attention takes its pure-PyTorch path (multi_scale_deformable_attn_pytorch) off CUDA by itself.

Code root and data root. DEPLOYMENT is the code (this checkout, or HolomedStackCounter.app/Contents/Resources/app, which is
read-only). ROOT holds the fetched weights and the outputs, in the repo layout that tools/fetch_models.py --dest writes:
  $HOLOMED_ROOT if set, else ~/Library/Application Support/HolomedStackCounter in the packaged app, else the checkout itself.
Unset in a checkout, ROOT == DEPLOYMENT and nothing below changes. When they differ (SPLIT), install() also points CoLSR's
text encoder at ROOT's bert-base-uncased (absolute path) and loads each QSet head's best.pth from ROOT's heads/; the frozen
code, the PCA assets and the head configs stay in the code root. The real_v2 eval data (qq eval) is read from the code root.
"""
import os
import sys

MAC = os.path.dirname(os.path.abspath(__file__))
DEPLOYMENT = os.path.dirname(MAC)                                     # code root
BUNDLED = os.path.isfile(os.path.join(DEPLOYMENT, 'BUNDLE.json'))     # the packaged app (mac/packaging/build_app.sh writes it)
APP_SUPPORT = os.path.expanduser('~/Library/Application Support/HolomedStackCounter')


def data_root():
    """$HOLOMED_ROOT, else the packaged app's Application Support folder, else the checkout (== fetch_models.default_dest)."""
    r = os.environ.get('HOLOMED_ROOT', '').strip()
    if r:
        return os.path.abspath(os.path.expanduser(r))
    return APP_SUPPORT if BUNDLED else DEPLOYMENT


ROOT = data_root()                                                    # weights + outputs
SPLIT = os.path.realpath(ROOT) != os.path.realpath(DEPLOYMENT)
POOL = os.path.join(DEPLOYMENT, 'quinn_quentin_pool_v1')              # frozen code + assets: LiveCounter's deploy dir
HEADS_DIR = os.path.join(ROOT, 'quinn_quentin_pool_v1', 'heads')      # <head>/best.pth
PAPERS = os.path.join(DEPLOYMENT, 'colsr')
CKPT = os.path.join(ROOT, 'colsr', 'weights', 'colsr_released_model_only.pth')
BERT = os.path.join(ROOT, 'colsr', 'CoLSR', 'checkpoints', 'bert-base-uncased')   # CoLSR's text_encoder_type
DATA = os.path.join(DEPLOYMENT, 'data', 'real_v2')
CF_ROOT = os.path.join(DEPLOYMENT, 'data', 'cf_root')
OUT = os.path.join(ROOT, 'out')
ONNX = os.path.abspath(os.path.expanduser(os.environ.get('QQ_SEG7_ONNX', os.path.join(
    ROOT, 'top_model_serving', 'onnx', '0_seg7_432', 'seg-medium_1k_30ep_op16.onnx'))))  # tools/fetch_models.py puts it here

os.environ['CF_PAPERS'] = PAPERS
os.environ['CF_ROOT'] = CF_ROOT
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('HOLOMED_NO_VPI', '1')
sys.path.insert(0, os.path.join(POOL, 'code'))

HEADS = ['quinn_s0', 'quinn_s1', 'quinn_s2', 'quentin_last_s0', 'quentin_last_s1', 'quentin_last_s2']   # == live_count.HEADS
# counter selector: id -> heads whose expectations are averaged. `name` is the wording used in the on-video text, `short` in footers.
COUNTERS = [dict(id='pool_v1', label='Pool v1 (Quinn x3 + Quentin-last x3)', short='Pool v1', name='pool v1 (Quinn x3 + Quentin-last x3)', heads=tuple(HEADS)),
            dict(id='quinn_x3', label='Quinn x3', short='Quinn x3', name='Quinn x3', heads=tuple(HEADS[:3])),
            dict(id='quentin_last_x3', label='Quentin-last x3', short='Quentin-last x3', name='Quentin-last x3', heads=tuple(HEADS[3:]))]
for _h in HEADS:
    _n = _h.replace('quentin_last', 'Quentin-last').replace('quinn', 'Quinn').replace('_s', ' seed ')
    COUNTERS.append(dict(id=_h, label=_n + ' only', short=_n, name=_h + ' only', heads=(_h,)))
COUNTER_BY_ID = {c['id']: c for c in COUNTERS}
DEFAULT_COUNTER = 'pool_v1'


def required_weights(mask=True, counter=True):
    """What the live apps load from ROOT: (label, path, is_dir). mask = the default mask model (seg7_432), counter = pool v1."""
    req = [('Mask model seg7_432 (RF-DETR ONNX)', ONNX, False)] if mask else []
    if counter:
        req += [('CoLSR released weights', CKPT, False), ('bert-base-uncased (CoLSR text encoder)', BERT, True)]
        req += [(f'Counter head {h}', os.path.join(HEADS_DIR, h, 'best.pth'), False) for h in HEADS]
    return req


def missing_weights(mask=True, counter=True):
    """The required weights that are not there yet: [dict(label, path)]. Presence only; fetch_models.py checks sha256."""
    def present(p, is_dir):
        if is_dir:
            return all(os.path.isfile(os.path.join(p, f)) for f in ('config.json', 'vocab.txt')) and \
                any(os.path.isfile(os.path.join(p, f)) for f in ('model.safetensors', 'pytorch_model.bin'))
        return os.path.isfile(p)
    return [dict(label=lab, path=p) for lab, p, d in required_weights(mask, counter) if not present(p, d)]

_INSTALLED = {}
_SINK = []  # extended run_qset outputs of the current MacCounter.count() call, in call order


def _install_run_qset(IR):
    """infer_real.run_qset with the same math and return keys, plus the per-slot instance probabilities 'p', points 'pt'
    (ROI units), 'valid' and 'nslot', which the original only rasterises into a 96x96 grid. Each call also lands in _SINK."""
    if getattr(IR.run_qset, '_mac', False):
        return

    def run_qset(R, b, dev):  # body == infer_real.run_qset (one head pass), plus the extra keys
        import numpy as np, torch
        with torch.no_grad():
            o = R['head']({k: v[None].to(dev) for k, v in b.items()})
            prob = o['logits'].softmax(1)[0].cpu()
            top = prob.topk(3)
            p = o['p'][0].cpu().numpy()
            pt = o['layers'][-1]['pt'][0].cpu().numpy()
            cen = np.zeros((96, 96), np.float32)
            for (u, v), pp in zip(pt, p):
                if pp > 0.5 and 0 <= u < 1 and 0 <= v < 1:
                    cen[int(v * 96), int(u * 96)] = 1.0
            r = dict(cls=int(prob.argmax()) + 1, conf=float(prob.max()),
                     top3=[(int(i) + 1, round(float(q), 3)) for q, i in zip(top.values, top.indices)],
                     dsum=float(o['dens'].sum()), peaks=int((p > 0.5).sum()), set=float(o['setsum'][0]),
                     nq=int(b['q_mask'].sum()), dens=o['dens'][0, 0].cpu().numpy(), cen=cen)
            r.update(p=p, pt=pt, valid=o['valid'][0].cpu().numpy(), nslot=int(R['head'].nslot))
        _SINK.append(r)
        return r
    run_qset._mac = True
    IR.run_qset = run_qset


def pick_device(name='auto'):
    """auto = cpu. On 3 real_v2 frames (2026-10-14) CPU fp32 matched the Mayo tables per head to 0.00, while MPS read
    every head 0.2-0.7 low (pool 4.08 vs 4.51 on a 5-stack) and was slower (8.3 vs 5.3 s/frame). Use mps only to debug."""
    return 'cpu' if name == 'auto' else name


def install(device='auto'):
    """Apply the patches once; returns (live_count module, device string)."""
    if _INSTALLED:
        return _INSTALLED['LC'], _INSTALLED['device']
    import torch
    device = pick_device(device)
    if not torch.cuda.is_available():
        if device.startswith('mps'):
            torch.cuda.synchronize = lambda *a, **k: torch.mps.synchronize()
            torch.cuda.max_memory_allocated = lambda *a, **k: torch.mps.driver_allocated_memory()
            torch.cuda.max_memory_reserved = lambda *a, **k: torch.mps.driver_allocated_memory()
        else:
            torch.cuda.synchronize = lambda *a, **k: None
            torch.cuda.max_memory_allocated = lambda *a, **k: 0
            torch.cuda.max_memory_reserved = lambda *a, **k: 0
    sys.path.insert(0, PAPERS)
    import colsr_infer as CI  # chdirs into the CoLSR repo (its config paths are repo-relative)
    if not getattr(CI.build_args, '_mac', False):
        orig = CI.build_args

        def build_args(*a, **k):
            args = orig(*a, **k)
            args.device = 'cpu'
            if SPLIT:                       # repo-relative checkpoints/bert-base-uncased would resolve inside the code root
                args.text_encoder_type = BERT
            return args
        build_args._mac = True
        CI.build_args = build_args

    import live_count as LC
    import live_masks as LM
    import infer_real as IR
    Base = LC.LiveCounter
    _install_run_qset(IR)
    if SPLIT and not getattr(IR.load_run, '_mac', False):
        orig_load_run = IR.load_run

        def load_run(run, dev, rd=''):      # LiveCounter reads <deploy>/heads/<head>/best.pth: take it from ROOT instead
            if rd and os.path.dirname(os.path.abspath(rd)) == os.path.join(POOL, 'heads'):
                rd = os.path.join(HEADS_DIR, os.path.basename(rd))
            return orig_load_run(run, dev, rd)
        load_run._mac = True
        IR.load_run = load_run

    class MacCounter(Base):
        def __init__(self, ckpt=CKPT, papers=PAPERS, device=device, precision='fp32', deploy=POOL, field_thread=True):
            if precision != 'fp32':
                raise SystemExit('Mac runner is fp32 only (the fp16 path is CUDA autocast; on the Orin it failed its rule anyway)')
            super().__init__(ckpt, papers, device, precision, deploy, field_thread)
            self.load_report['device'] = device

        def colsr(self, bgr, rois):
            tz, cz, tm, info = super().colsr(bgr, rois)
            self._dets = cz['dets'].astype('float32')  # (900, 5): cx, cy, w, h (frame-normalised), score
            return tz, cz, tm, info

        def count(self, bgr, masks, min_rings=0):
            """live_count.count + per stack 'viz' (what the readouts are made of, for drawing; 1080p pixel coords):
              boxes    CoLSR detections with centre in the ROI and score > 0.26: [x0, y0, x1, y1, score]. Score > 0.40 inside
                       the mask (dilated 9 px) = the 'rings' the stack test counts. CoLSR alone undercounts (macro 1.38).
              points   per head {head, pts: [[x, y, p, slot], ...]} for p > 0.05; slot 0 = a CoLSR query, 1 = a recovery slot.
                       The calibrated quantity is sum(p) (the 'set' readout), not the number of points with p > 0.5.
              density  mean of the 6 heads' density maps (96x96 over the ROI; sums to ~ the density count), + roi."""
            import numpy as np
            self._dets = None
            _SINK[:] = []
            out = super().count(bgr, masks, min_rings)
            outs = list(_SINK)
            _SINK[:] = []
            W, H = LC.SIZE
            for s in out['stacks']:
                if not s or s.get('skipped'):
                    continue
                os_, outs = outs[:len(s['heads'])], outs[len(s['heads']):]
                x0, y0, x1, y1 = s['roi']
                sx, sy = x1 - x0, y1 - y0
                pts = []
                for h, o in zip(s['heads'], os_):
                    keep = (o['p'] > 0.05) & o['valid']
                    q = len(o['p']) - o['nslot']
                    pts.append(dict(head=h['head'], set=round(float(o['p'][o['valid']].sum()), 3),
                                    pts=[[round(x0 + float(u) * sx, 1), round(y0 + float(v) * sy, 1), round(float(p), 3), int(i >= q)]
                                         for i, ((u, v), p) in enumerate(zip(o['pt'], o['p'])) if keep[i]]))
                boxes = []
                if self._dets is not None:
                    d = self._dets
                    cx, cy, bw, bh = d[:, 0] * W, d[:, 1] * H, d[:, 2] * W, d[:, 3] * H
                    sel = (d[:, 4] > 0.26) & (cx >= x0) & (cx < x1) & (cy >= y0) & (cy < y1)
                    boxes = [[round(float(a - c / 2), 1), round(float(b - e / 2), 1), round(float(a + c / 2), 1),
                              round(float(b + e / 2), 1), round(float(sc), 3)]
                             for a, b, c, e, sc in zip(cx[sel], cy[sel], bw[sel], bh[sel], d[sel, 4])]
                s['viz'] = dict(boxes=boxes, points=pts, roi=s['roi'],
                                density=np.mean([o['dens'] for o in os_], 0).astype('float32'),
                                dens_heads={h['head']: o['dens'] for h, o in zip(s['heads'], os_)})   # for reselect()
            return out

        def reselect(self, out, heads):
            """The counter selector. `out` is a count() result (all six heads ran); returns a copy whose per-stack pool / pool2 /
            count are the mean over `heads` only (same math as live_count.count: mean of the heads' e / e2, count = round(pool)),
            and whose viz keeps only those heads' points and averages only their density maps. heads == all six -> `out`
            itself, so the default readout is bit-identical to the frozen counter. Stacks gain 'heads_used' (names)."""
            import numpy as np
            heads = tuple(heads)
            if set(heads) == set(HEADS):
                return out
            stacks = []
            for s in out['stacks']:
                if not s or s.get('skipped'):
                    stacks.append(s)
                    continue
                sel = [h for h in s['heads'] if h['head'] in heads]
                if not sel:
                    raise ValueError(f'no head of {heads} in this result')
                pool = float(np.mean([h['e'] for h in sel]))
                pool2 = float(np.mean([h['e2'] for h in sel]))
                s2 = dict(s, pool=pool, pool2=pool2, count=int(round(pool)), heads_used=[h['head'] for h in sel])
                v = s.get('viz')
                if v is not None:
                    s2['viz'] = dict(v, points=[p for p in v['points'] if p['head'] in heads],
                                     density=np.mean([v['dens_heads'][h['head']] for h in sel], 0).astype('float32'))
                stacks.append(s2)
            return dict(out, stacks=stacks)

    LC.LiveCounter = MacCounter
    LC.DEF_CKPT, LC.DEF_PAPERS = CKPT, PAPERS
    d = list(LM.RfdetrMasker.__init__.__defaults__)
    d[0] = ONNX
    LM.RfdetrMasker.__init__.__defaults__ = tuple(d)
    LM.ONNX = ONNX
    _INSTALLED.update(LC=LC, device=device)
    return LC, device
