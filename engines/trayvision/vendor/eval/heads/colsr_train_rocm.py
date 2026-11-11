r"""colsr_train_rocm.py - run CoLSR's own main.py (train) on the tower's ROCm venv, plus the two checks the .cmd tasks need (H28, 2026-10-28).

Lives at C:\HoloScan_work\colsr\code\ next to msda_fallback.py; imports the CoLSR repo from C:\HoloScan_work\colsr\upstream (same files as
the app's CoLSR, compared 2026-10-28 with CRLF normalised). Nothing in the repo is edited; four things are patched in memory:
  1. msda_fallback.install(): MultiScaleDeformableAttention -> the pure-PyTorch grid_sample path (the custom op does not build on this
     wheel; ROCm tensors report is_cuda, so the stock code would take the missing-op branch). Forward verified 2026-10-22; backward = the
     thing the smoke run tests.
  2. datasets.odvg.random.sample: odvg.py samples negative labels from a SET; Python >= 3.11 raises "Population must be a sequence"
     (tower = 3.12.10, measured). The shim sorts sets first. Done at module top level, because Windows DataLoader workers (spawn) re-run
     this file as __mp_main__ and re-import odvg.
  3. CUDA_LAUNCH_BLOCKING: main.py sets it to 1 at import (serialises every kernel); popped before the first GPU call, as colsr_infer does.
  4. torch.backends.cudnn.enabled = False: MIOpen off, as every lm_v* tower run (MIOpen on collapsed the lm_v2b detector fine-tune).
  5. slconfig.FormatCode: cfg.dump() calls yapf FormatCode(..., verify=True); yapf 0.43 dropped `verify` -> TypeError before the first
     iteration (first smoke, 2026-10-28). The kwarg is dropped.
  6. ODVGDataset transforms: empty exemplars come out of odvg.py as shape (0,); the train flip/resize index them as (N, 4) -> IndexError.
     Reshaped to (0, 4) first (found by the tower CPU dry run, 2026-10-28).
Run it with C:\HoloScan_work\colsr\venv_colsr (transformers 4.57.6). NOT venv_rocm: transformers 5.20 there has no
BertModel.get_extended_attention_mask, which bertwarper.py needs (CPU dry run, 2026-10-28). The CPU dry run (config dump, all 85 train
items, val monitor, model build + freeze, one forward + loss + backward) passed under venv_colsr; GPU backward is still the smoke's job.
A background thread prints peak GPU memory every 60 s and at exit.

  python colsr_train_rocm.py train <main.py args...>      e.g. --output_dir D -c cfg.py --datasets ds.json --pretrain_model_path P
  python colsr_train_rocm.py check <output_dir> <epochs>  exit 0 iff log.txt has <epochs> finite train_loss rows and checkpoint.pth exists
  python colsr_train_rocm.py strip <output_dir> <released.pth>
      for every saved epoch: delta_eNN.pth = {'model': every tensor that differs from the released CoLSR weights}, so the Mac eval loads
      released + delta (frozen backbone + BERT stay out of the file; any frozen tensor that DID change is kept, and counted)."""
import os
import random as _random
import sys

UP = os.environ.get('COLSR_UPSTREAM', r'C:\HoloScan_work\colsr\upstream')
CODE = os.environ.get('COLSR_CODE', os.path.dirname(os.path.abspath(__file__)))
for _p in (CODE, UP):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class _SeqRandom:
    """random, with sample() accepting a set (sorted first) - odvg.py's negative-label draw on Python >= 3.11."""
    def __getattr__(self, k):
        return getattr(_random, k)

    @staticmethod
    def sample(population, k, **kw):
        if isinstance(population, (set, frozenset)):
            population = sorted(population)
        return _random.sample(population, k, **kw)


class _ExemplarFix:
    """Empty exemplars ([] in the jsonl, as the app runs CoLSR) arrive from odvg.py as torch.tensor([]) = shape (0,); the train
    transforms (hflip / resize / crop in datasets/transforms.py) index and scale them as (N, 4) -> IndexError on the first flip
    (tower CPU dry run 2026-10-28). Reshape to (0, 4) before the transforms; the model skips exemplar tokens when N == 0."""
    def __init__(self, t):
        self.t = t

    def __call__(self, image, target):
        e = target.get('exemplars')
        if e is not None and e.numel() == 0 and e.dim() != 2:
            target['exemplars'] = e.reshape(0, 4)
        return self.t(image, target)


def _patch_odvg():
    import datasets.odvg as O
    if not isinstance(O.random, _SeqRandom):
        O.random = _SeqRandom()
    if not getattr(O.ODVGDataset, '_exemplar_fix', False):
        init = O.ODVGDataset.__init__

        def __init__(self, *a, **k):
            init(self, *a, **k)
            if self.transforms is not None:
                self.transforms = _ExemplarFix(self.transforms)
        O.ODVGDataset.__init__ = __init__
        O.ODVGDataset._exemplar_fix = True


def _patch_yapf():
    """slconfig.py (util/ and groundingdino/util/) calls FormatCode(..., verify=True) from cfg.dump(); yapf 0.43 (tower venv) dropped
    `verify` -> TypeError before the first iteration (smoke run 2026-10-28). Drop the kwarg; the return value (text, changed) is unchanged."""
    import importlib
    for name in ('util.slconfig', 'groundingdino.util.slconfig'):
        try:
            S = importlib.import_module(name)
        except Exception:  # noqa: BLE001
            continue
        f = getattr(S, 'FormatCode', None)
        if f is not None and not getattr(f, '_no_verify', False):
            def _fc(text, *a, _f=f, **kw):
                kw.pop('verify', None)
                return _f(text, *a, **kw)
            _fc._no_verify = True
            S.FormatCode = _fc


if UP in sys.path and os.path.isdir(os.path.join(UP, 'datasets')):
    _patch_odvg()   # top level on purpose: also runs in spawned DataLoader workers
    _patch_yapf()


def _patch_box_loss():
    """H45b (2026-10-29, env COLSR_BOX_LOSS=1): CoLSR's SetCriterion.loss_boxes puts the L1 on the box CENTRE only
    (src_boxes[:, :2]) and the shipped cfg zeroes giou_loss_coef / set_cost_giou, so box SIZE is never trained (one shank -> several
    queries along the stripe, H45). Upstream GroundingDINO trains L1 on all four (cx, cy, w, h) with GIoU weight 2. This patch restores
    the 4-dim L1 in memory (the cfg_colsr_ft_box.py written by the set builder sets giou_loss_coef = 2.0, set_cost_giou = 2.0).
    The matcher's own L1 cost stays on centres (CoLSR's); GIoU enters the matching through set_cost_giou. Nothing on disk is edited."""
    import torch
    import torch.nn.functional as F
    import models.GroundingDINO.groundingdino as G
    from util import box_ops

    def loss_boxes(self, outputs, targets, indices, num_boxes):
        assert 'pred_boxes' in outputs
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')          # 4-dim, as upstream GroundingDINO
        losses = {'loss_bbox': loss_bbox.sum() / num_boxes}
        loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(box_ops.box_cxcywh_to_xyxy(src_boxes), box_ops.box_cxcywh_to_xyxy(target_boxes)))
        losses['loss_giou'] = loss_giou.sum() / num_boxes
        with torch.no_grad():
            losses['loss_xy'] = loss_bbox[..., :2].sum() / num_boxes
            losses['loss_hw'] = loss_bbox[..., 2:].sum() / num_boxes
        return losses
    G.SetCriterion.loss_boxes = loss_boxes
    G.SetCriterion._box_loss_patched = True
    print('[colsr_train_rocm] BOX LOSS patch active: L1 on (cx,cy,w,h); GIoU weight from cfg', flush=True)


def _mem_thread():
    import atexit, threading, time, torch

    def peak():
        if torch.cuda.is_available():
            return f'peak alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB'
        return 'no GPU'

    def loop():
        t0 = time.time()
        while True:
            time.sleep(60)
            print(f'[mem] {time.time() - t0:.0f} s: {peak()}', flush=True)
    threading.Thread(target=loop, daemon=True).start()
    atexit.register(lambda: print(f'[mem] final: {peak()}', flush=True))


def train(argv):
    import argparse
    from pathlib import Path
    import msda_fallback
    kernel = msda_fallback.install(UP)
    os.chdir(UP)
    import torch
    torch.backends.cudnn.enabled = False
    if os.environ.get('COLSR_DETERMINISTIC') == '1':   # H76 2026-10-30: nondeterminism test (opt-in; default runs unchanged)
        torch.use_deterministic_algorithms(True, warn_only=True); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False
        print('[colsr_train_rocm] deterministic algorithms ON (warn_only), CUBLAS_WORKSPACE_CONFIG=%s' % os.environ.get('CUBLAS_WORKSPACE_CONFIG'), flush=True)
    import main as M                                   # CoLSR main.py (sets CUDA_LAUNCH_BLOCKING=1 at import)
    _tl = torch.load                                   # 11-07: torch >= 2.6 defaults weights_only=True and refuses our own checkpoint.pth on resume
    def _load(*a, **k):                                #   (argparse.Namespace inside). Our own files only -> weights_only=False when not given.
        k.setdefault('weights_only', False); return _tl(*a, **k)
    torch.load = _load; M.torch.load = _load
    os.environ.pop('CUDA_LAUNCH_BLOCKING', None)
    _patch_odvg(); _patch_yapf()
    if os.environ.get('COLSR_BOX_LOSS') == '1':
        _patch_box_loss()
    import datasets.odvg as O
    import util.slconfig as S
    print(f'[colsr_train_rocm] torch {torch.__version__} hip {torch.version.hip} | MSDA {kernel} | cudnn/MIOpen {torch.backends.cudnn.enabled}'
          f' | odvg.random patched {isinstance(O.random, _SeqRandom)} | yapf verify-shim {getattr(S.FormatCode, "_no_verify", False)}'
          f' | upstream {UP}', flush=True)
    _mem_thread()
    parser = argparse.ArgumentParser('DETR training and evaluation script', parents=[M.get_args_parser()])
    args = parser.parse_args(argv)
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    M.main(args)


def check(out, epochs):
    import json, math
    rows = []
    lp = os.path.join(out, 'log.txt')
    if os.path.exists(lp):
        rows = [json.loads(l) for l in open(lp) if l.strip()]
    losses = [r.get('train_loss') for r in rows]
    ok_loss = len(losses) >= epochs and all(isinstance(x, (int, float)) and math.isfinite(x) for x in losses)
    ok_ckpt = os.path.exists(os.path.join(out, 'checkpoint.pth'))
    for r in rows:
        ap = (r.get('test_coco_eval_bbox') or [None, None])[1]   # in-loop monitor: ring_metal AP50, app prompt (count MAE is only printed)
        print(f"[check] train_loss {r.get('train_loss')} monitor_ring_AP50 {ap} epoch_time {r.get('epoch_time')}")
    print(f'[check] rows {len(rows)}/{epochs} finite_loss {ok_loss} checkpoint.pth {ok_ckpt} -> {"OK" if ok_loss and ok_ckpt else "FAIL"}')
    return 0 if (ok_loss and ok_ckpt) else 1


def strip(out, released):
    import glob, torch
    base = torch.load(released, map_location='cpu', weights_only=False)['model']
    base = {k[7:] if k.startswith('module.') else k: v for k, v in base.items()}
    seen = set()
    for p in sorted(glob.glob(os.path.join(out, 'checkpoint0*.pth'))) + [os.path.join(out, 'checkpoint.pth')]:
        if not os.path.exists(p):
            continue
        ck = torch.load(p, map_location='cpu', weights_only=False)
        ep = int(ck.get('epoch', -1))
        if ep in seen:
            continue
        seen.add(ep)
        m = {k[7:] if k.startswith('module.') else k: v for k, v in ck['model'].items()}
        delta, same, new = {}, 0, 0
        for k, v in m.items():
            if k in base and base[k].shape == v.shape and torch.equal(base[k], v):
                same += 1
            else:
                delta[k] = v.clone(); new += k not in base
        frozen_changed = [k for k in delta if k.startswith(('backbone.0', 'bert'))]
        dp = os.path.join(out, f'delta_e{ep:02d}.pth')
        torch.save({'model': delta, 'epoch': ep, 'base': 'colsr_released_model_only.pth sha256 eb242856', 'n_same': same,
                    'n_delta': len(delta), 'n_new_keys': new, 'frozen_changed': frozen_changed}, dp)
        print(f'[strip] {os.path.basename(p)} epoch {ep}: {len(delta)} tensors differ from released ({same} identical, {new} new keys,'
              f' {len(frozen_changed)} frozen-prefix changed) -> {dp} ({os.path.getsize(dp) / 1e6:.0f} MB)', flush=True)
    return 0 if seen else 1


if __name__ == '__main__':
    cmd, rest = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 1 else ('', [])
    if cmd == 'train':
        train(rest)
    elif cmd == 'check':
        sys.exit(check(rest[0], int(rest[1])))
    elif cmd == 'strip':
        sys.exit(strip(rest[0], rest[1]))
    else:
        sys.exit(__doc__)
