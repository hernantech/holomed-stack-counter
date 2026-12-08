#!/usr/bin/env python
"""Cache frozen CoLSR features as per-stack ROI crops (contract: colsr_fusion/WORKLOG.md "Shared layout").

Per frame (eval transform: resize short side 800 / long side <= 1333, ImageNet normalise, batch 1 so the
NestedTensor carries no padding; text-only prompt, empty exemplar tensor, as papers/colsr_infer.py):
  s4   Swin-B stage-0 output, stride 4, 128 ch  -- forward hook on backbone[0].layers[0] (BasicLayer),
       out[0] = x (B, H*W, C) BEFORE PatchMerging (pre-downsample; no norm0 exists for stage 0)
  s8   text-conditioned encoder memory level 0 (stride 8, 256 ch)  -- forward hook (with kwargs) on
  s16  transformer.encoder: out[0] = memory (B, sum HW, 256) split with kwargs spatial_shapes /
       level_start_index; level 1 = stride 16
  dets pred_boxes (900, cx cy w h normalised) + score = max over caption tokens of sigmoid(pred_logits)
       (engine.get_count_errs rule; padding tokens are -inf -> 0)
Each stack ROI (square, original px) -> resized px (per-axis exact scale Wr/W, Hr/H) -> roi_align
(aligned=True, sampling_ratio=2, spatial_scale=1/stride) on a zero-padded copy of the level map, so ROI
parts outside the image sample zeros; cells whose centre lies past the resized image edge (ceil padding of
the patch embed) are zeroed too. Rows are written with pwrite into raw float16 files laid out exactly as
np.memmap(shape=contract).

Modes:
  --create     pre-create the cache files for a tag (sparse), once, before launching shards
  (default)    process the frames with frame_idx % n == i (--shard i/n); resumable via _progress/
  --finalize   check every frame is done, write meta.json + DONE
"""
import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
import warnings

warnings.filterwarnings('ignore')

WORK = os.path.expanduser(os.environ.get('HOLOMED_WORK', '~/holomed'))
PAPERS = os.environ.get('CF_PAPERS', os.path.join(WORK, 'papers'))
REPO = f'{PAPERS}/CoLSR'
CFG = 'config/cfg_surgcount_vit_b.py'
DATASETS = 'config/datasets_surgcount.json'

G4, G8, G16 = 96, 48, 24
C4, C8, C16 = 128, 256, 256
NQ = 900
SHAPES = {  # per-row shapes (row dim prepended)
    's4': (C4, G4, G4), 's8': (C8, G8, G8), 's16': (C16, G16, G16), 'dets': (NQ, 5),
}
STRIDES = {'s4': 4, 's8': 8, 's16': 16}


def load_jsonl(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def row_bytes(key):
    n = 2
    for s in SHAPES[key]:
        n *= s
    return n


def sha256_head(path, nbytes=64 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        h.update(f.read(nbytes))
    return h.hexdigest()


def n_rows(key, n_stacks, n_frames):
    return n_frames if key == 'dets' else n_stacks


# --------------------------------------------------------------------------------------------- create
def do_create(a, frames, stacks):
    os.makedirs(f'{a.tag_dir}/_progress', exist_ok=True)
    for key in SHAPES:
        p = f'{a.tag_dir}/{key}.f16'
        size = n_rows(key, len(stacks), len(frames)) * row_bytes(key)
        if os.path.exists(p) and os.path.getsize(p) == size and not a.force:
            print(f'keep {p} ({size / 2**30:.2f} GiB)')
            continue
        if glob.glob(f'{a.tag_dir}/_progress/shard*.txt') and not a.force:
            sys.exit(f'{p} has wrong size but progress files exist; use --force to reset')
        with open(p, 'wb') as f:
            f.truncate(size)  # sparse, zero-filled
        print(f'created {p} [{n_rows(key, len(stacks), len(frames))}, {", ".join(map(str, SHAPES[key]))}] '
              f'{size / 2**30:.2f} GiB')
    if a.force:
        for p in glob.glob(f'{a.tag_dir}/_progress/*'):
            os.remove(p)
    json.dump(dict(n_frames=len(frames), n_stacks=len(stacks), index_dir=a.index_dir,
                   created=time.strftime('%Y-%m-%d %H:%M:%S')),
              open(f'{a.tag_dir}/_progress/layout.json', 'w'), indent=1)


def done_frames(tag_dir):
    done = set()
    for p in glob.glob(f'{tag_dir}/_progress/shard*.txt'):
        for l in open(p):
            l = l.strip()
            if l:
                done.add(int(l))
    return done


# --------------------------------------------------------------------------------------------- model
class Extractor:
    def __init__(self, ckpt, device, out_dir):
        sys.path.insert(0, PAPERS)
        import colsr_infer as CI  # chdirs into the CoLSR repo (config paths are repo-relative)
        import torch
        from util.misc import nested_tensor_from_tensor_list
        self.torch, self.nt = torch, nested_tensor_from_tensor_list
        self.args = CI.build_args(CFG, DATASETS, ckpt, out_dir)
        self.device = torch.device(device)
        model, _crit, _post = CI.build_model_main(self.args)
        sd = CI.clean_state_dict(torch.load(ckpt, map_location='cpu')['model'])
        res = model.load_state_dict(sd, strict=False)  # as colsr_infer.load_model
        self.load_report = dict(missing=list(res.missing_keys), unexpected=list(res.unexpected_keys))
        del sd
        self.model = model.to(self.device).eval()
        self.transform = CI.build_transform(self.args)
        self.caption = self.args.val_label_list[0] + ' .'
        self.box_threshold = float(self.args.box_threshold)
        self.cap = {}
        swin = model.backbone[0]
        self.hook_s4 = swin.layers[0].register_forward_hook(self._h_s4)
        self.hook_bb = swin.register_forward_hook(self._h_bb)
        self.hook_enc = model.transformer.encoder.register_forward_hook(self._h_enc, with_kwargs=True)

    def _h_s4(self, mod, inp, out):
        x, H, W = out[0], out[1], out[2]  # x: (B, H*W, 128) pre-PatchMerging
        self.cap['s4'] = x.view(x.shape[0], H, W, x.shape[-1]).permute(0, 3, 1, 2)

    def _h_bb(self, mod, inp, out):
        self.cap['bb_shapes'] = [tuple(out[k].tensors.shape[-2:]) for k in sorted(out)]
        self.cap['bb_mask_any'] = bool(any(out[k].mask.any() for k in out))

    def _h_enc(self, mod, args, kwargs, out):
        self.cap['memory'] = out[0]
        self.cap['spatial_shapes'] = kwargs['spatial_shapes']
        self.cap['level_start_index'] = kwargs['level_start_index']

    def forward(self, tensor):
        torch = self.torch
        self.cap = {}
        samples = self.nt([tensor.to(self.device, non_blocking=True)])
        assert not samples.mask.any()
        ex = [torch.tensor([]).to(self.device)]
        lab = [torch.tensor([0]).to(self.device)]
        out = self.model(samples, ex, lab, captions=[self.caption])
        mem, ss, lsi = self.cap['memory'], self.cap['spatial_shapes'], self.cap['level_start_index']
        maps = {'s4': self.cap['s4']}
        for key, lvl in (('s8', 0), ('s16', 1)):
            h, w = int(ss[lvl, 0]), int(ss[lvl, 1])
            s = int(lsi[lvl])
            maps[key] = mem[:, s:s + h * w].view(1, h, w, -1).permute(0, 3, 1, 2)
        logits = out['pred_logits'][0].sigmoid()  # (900, 256), padding tokens 0
        score = logits.max(-1).values
        # label-token-only variant (tokens strictly between [CLS] and the first '.'), QA only
        ids = out['token']['input_ids'][0].tolist()
        end = ids.index(1012) if 1012 in ids else len(ids) - 1
        score_lab = logits[:, 1:end].max(-1).values
        dets = torch.cat([out['pred_boxes'][0], score[:, None]], 1)
        info = dict(spatial_shapes=ss.tolist(), bb_shapes=self.cap['bb_shapes'],
                    s4_shape=tuple(maps['s4'].shape[-2:]),
                    count=int((score > self.box_threshold).sum()),
                    count_lab=int((score_lab > self.box_threshold).sum()))
        return maps, dets, info


def crop_level(F, roi_align, fmap, stride, rois_res, out_size, Hr, Wr):
    """fmap (1,C,Hf,Wf) fp32; rois_res (K,4) x0,y0,x1,y1 in resized px (continuous)."""
    import torch
    _, C, Hf, Wf = fmap.shape
    nvy = min(Hf, math.ceil(Hr / stride - 0.5))  # cells whose centre lies inside the image
    nvx = min(Wf, math.ceil(Wr / stride - 0.5))
    fm = fmap
    if nvy < Hf or nvx < Wf:
        fm = fmap.clone()
        fm[..., nvy:, :] = 0
        fm[..., :, nvx:] = 0
    over = max(0.0, float(-rois_res[:, 0].min()), float(-rois_res[:, 1].min()),
               float((rois_res[:, 2] - Wf * stride).max()), float((rois_res[:, 3] - Hf * stride).max()))
    P = int(math.ceil(over / stride)) + 2
    fm = F.pad(fm, (P, P, P, P))
    boxes = torch.cat([torch.zeros_like(rois_res[:, :1]), rois_res + P * stride], 1)
    return roi_align(fm, boxes, output_size=(out_size, out_size), spatial_scale=1.0 / stride,
                     sampling_ratio=2, aligned=True)


# --------------------------------------------------------------------------------------------- run
def do_run(a, frames, stacks):
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchvision.ops import roi_align

    si, sn = map(int, a.shard.split('/'))
    lay = json.load(open(f'{a.tag_dir}/_progress/layout.json'))
    assert lay['n_frames'] == len(frames) and lay['n_stacks'] == len(stacks), 'index changed since --create'
    for key in SHAPES:
        p = f'{a.tag_dir}/{key}.f16'
        assert os.path.getsize(p) == n_rows(key, len(stacks), len(frames)) * row_bytes(key), p
    by_frame = {}
    for r, st in enumerate(stacks):
        by_frame.setdefault(st['frame_idx'], []).append(r)
    done = done_frames(a.tag_dir)
    todo = [fi for fi in range(len(frames)) if fi % sn == si and fi not in done]
    if a.max_frames:
        todo = todo[:a.max_frames]
    print(f'[shard {si}/{sn}] {len(todo)} frames to do ({len(done)} already done overall)', flush=True)
    if not todo:
        return

    torch.set_num_threads(a.threads)
    ex = Extractor(a.ckpt, a.device, a.tag_dir)
    print(f'[shard {si}/{sn}] ckpt {a.ckpt}: missing={len(ex.load_report["missing"])} '
          f'unexpected={len(ex.load_report["unexpected"])} caption={ex.caption!r}', flush=True)
    transform = ex.transform

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return len(todo)

        def __getitem__(self, i):
            fi = todo[i]
            torch.set_num_threads(1)
            img = Image.open(frames[fi]['rgb']).convert('RGB')
            W, H = img.size
            t, _ = transform(img, None)
            return fi, t, W, H

    dl = torch.utils.data.DataLoader(DS(), batch_size=None, shuffle=False, num_workers=a.workers,
                                     prefetch_factor=4 if a.workers else None, persistent_workers=False)
    fds = {k: os.open(f'{a.tag_dir}/{k}.f16', os.O_RDWR) for k in SHAPES}
    rb = {k: row_bytes(k) for k in SHAPES}
    prog_path = f'{a.tag_dir}/_progress/shard{si}of{sn}.txt'
    fail_path = f'{a.tag_dir}/_progress/failed_shard{si}of{sn}.jsonl'
    pending = []

    def sync():
        for fd in fds.values():
            os.fdatasync(fd)
        with open(prog_path, 'a') as f:
            f.write(''.join(f'{fi}\n' for fi in pending))
            f.flush()
            os.fsync(f.fileno())
        pending.clear()

    torch.cuda.reset_peak_memory_stats(ex.device)
    T = dict(load=0.0, fwd=0.0, crop=0.0, write=0.0)
    n_ok, n_rows_w, size_hist, warn, t_start = 0, 0, {}, [], time.time()
    first_info = None
    counts = {}
    t_prev = time.time()
    with torch.no_grad():
        for fi, tensor, W, H in dl:
            t0 = time.time()
            T['load'] += t0 - t_prev
            try:
                fr = frames[fi]
                if (W, H) != (fr['width'], fr['height']):
                    warn.append(dict(frame_idx=fi, msg=f'image {W}x{H} != index {fr["width"]}x{fr["height"]}'))
                Hr, Wr = int(tensor.shape[1]), int(tensor.shape[2])
                size_hist[f'{W}x{H}->{Wr}x{Hr}'] = size_hist.get(f'{W}x{H}->{Wr}x{Hr}', 0) + 1
                maps, dets, info = ex.forward(tensor)
                torch.cuda.synchronize(ex.device)
                t1 = time.time()
                T['fwd'] += t1 - t0
                # stride checks (every frame, cheap)
                h4, w4 = math.ceil(Hr / 4), math.ceil(Wr / 4)
                exp = {'s4': (h4, w4), 's8': ((h4 + 1) // 2, (w4 + 1) // 2)}
                exp['s16'] = ((exp['s8'][0] + 1) // 2, (exp['s8'][1] + 1) // 2)
                for k in exp:
                    assert tuple(maps[k].shape[-2:]) == exp[k], (k, maps[k].shape, exp[k], Hr, Wr)
                if first_info is None:
                    first_info = dict(frame_idx=fi, W=W, H=H, Wr=Wr, Hr=Hr, **info)
                    print(f'[shard {si}/{sn}] first frame {fi}: {first_info}', flush=True)
                counts[fi] = [info['count'], info['count_lab']]
                rows = by_frame.get(fi, [])
                out = {}
                if rows:
                    sx, sy = Wr / W, Hr / H
                    rois = torch.tensor([stacks[r]['roi'] for r in rows], dtype=torch.float32,
                                        device=ex.device)
                    rois_res = rois * torch.tensor([sx, sy, sx, sy], device=ex.device)
                    for k, g in (('s4', G4), ('s8', G8), ('s16', G16)):
                        c = crop_level(F, roi_align, maps[k].float(), STRIDES[k], rois_res, g, Hr, Wr)
                        out[k] = c.half().cpu().numpy()
                        if not np.isfinite(out[k]).all():
                            raise FloatingPointError(f'non-finite {k} after fp16 cast '
                                                     f'(max |fp32| {float(c.abs().max()):.1f})')
                d = dets.half().cpu().numpy()
                t2 = time.time()
                T['crop'] += t2 - t1
                os.pwrite(fds['dets'], d.tobytes(), fi * rb['dets'])
                for k in out:
                    for j, r in enumerate(rows):
                        os.pwrite(fds[k], np.ascontiguousarray(out[k][j]).tobytes(), r * rb[k])
                n_rows_w += len(rows)
                T['write'] += time.time() - t2
                pending.append(fi)
                n_ok += 1
            except Exception as e:  # noqa: BLE001 -- record, keep going, frame stays not-done
                import traceback
                with open(fail_path, 'a') as f:
                    f.write(json.dumps(dict(frame_idx=fi, rgb=frames[fi]['rgb'], err=repr(e),
                                            tb=traceback.format_exc()[-2000:])) + '\n')
                print(f'[shard {si}/{sn}] FAILED frame {fi}: {e!r}', flush=True)
                torch.cuda.empty_cache()
            if len(pending) >= a.sync_every:
                sync()
            if n_ok and n_ok % a.log_every == 0:
                el = time.time() - t_start
                print(f'[shard {si}/{sn}] {n_ok}/{len(todo)} frames  {n_ok / el:.2f} fr/s  '
                      f'eta {(len(todo) - n_ok) / (n_ok / el) / 60:.1f} min  '
                      f'fwd {T["fwd"] / n_ok:.3f}s crop {T["crop"] / n_ok:.3f}s write {T["write"] / n_ok:.3f}s '
                      f'load-wait {T["load"] / n_ok:.3f}s  peak {torch.cuda.max_memory_allocated(ex.device) / 2**30:.2f} GiB',
                      flush=True)
            t_prev = time.time()
    if pending:
        sync()
    for fd in fds.values():
        os.close(fd)
    el = time.time() - t_start
    stats = dict(shard=a.shard, n_frames=n_ok, n_todo=len(todo), n_rows=n_rows_w, wall_s=round(el, 1),
                 per_frame_s={k: round(v / max(n_ok, 1), 4) for k, v in T.items()},
                 frames_per_s=round(n_ok / max(el, 1e-9), 3),
                 peak_gpu_mem_gib=round(torch.cuda.max_memory_allocated(ex.device) / 2**30, 3),
                 device=torch.cuda.get_device_name(ex.device), size_hist=size_hist, warnings=warn,
                 first_frame=first_info, load_report=ex.load_report, caption=ex.caption,
                 box_threshold=ex.box_threshold)
    tag = time.strftime('%Y%m%d_%H%M%S')
    json.dump(stats, open(f'{a.tag_dir}/_progress/stats_shard{si}of{sn}_{tag}.json', 'w'), indent=1)
    with open(f'{a.tag_dir}/_progress/counts_shard{si}of{sn}.jsonl', 'a') as f:
        for fi, c in counts.items():
            f.write(json.dumps(dict(frame_idx=fi, count=c[0], count_lab=c[1])) + '\n')
    print(f'[shard {si}/{sn}] done {n_ok}/{len(todo)} frames, {n_rows_w} rows in {el / 60:.1f} min '
          f'({n_ok / max(el, 1e-9):.2f} fr/s), peak {stats["peak_gpu_mem_gib"]} GiB', flush=True)


# --------------------------------------------------------------------------------------------- finalize
def do_finalize(a, frames, stacks):
    done = done_frames(a.tag_dir)
    missing = [fi for fi in range(len(frames)) if fi not in done]
    failed = []
    for p in glob.glob(f'{a.tag_dir}/_progress/failed_*.jsonl'):
        failed += [json.loads(l) for l in open(p) if l.strip()]
    failed_unresolved = sorted({f['frame_idx'] for f in failed} - done)
    if missing:
        print(f'NOT DONE: {len(missing)} frames missing (first: {missing[:20]}); failed unresolved: '
              f'{failed_unresolved[:20]}')
        sys.exit(1)
    shard_stats = [json.load(open(p)) for p in sorted(glob.glob(f'{a.tag_dir}/_progress/stats_shard*.json'))]
    lay = json.load(open(f'{a.tag_dir}/_progress/layout.json'))
    meta = dict(
        tag=a.tag, ckpt=os.path.abspath(a.ckpt), ckpt_sha256_first64MiB=sha256_head(a.ckpt),
        index_dir=os.path.abspath(a.index_dir), n_frames=len(frames), n_stacks=len(stacks),
        created=lay['created'], finalized=time.strftime('%Y-%m-%d %H:%M:%S'),
        files={k: dict(file=f'{k}.f16', dtype='float16',
                       shape=[n_rows(k, len(stacks), len(frames)), *SHAPES[k]],
                       rows='frames.jsonl row' if k == 'dets' else 'stacks.jsonl row') for k in SHAPES},
        model=dict(repo=REPO, commit='59143f9', config=CFG, precision='fp32', mode='eval, torch.no_grad',
                   prompt='text only, empty exemplar tensor',
                   caption=shard_stats[0].get('caption') if shard_stats else None,
                   box_threshold=shard_stats[0].get('box_threshold') if shard_stats else None,
                   load_report=shard_stats[0].get('load_report') if shard_stats else None),
        preprocess='datasets.transforms RandomResize([800], max_size=1333) (short side 800, long side <= 1333, '
                   'int() rounding as in the repo), ToTensor, Normalize(ImageNet); batch 1 -> no NestedTensor '
                   'padding; patch embed right/bottom-pads to a multiple of 4',
        roi_mapping='roi (original px, continuous) * (Wr/W, Hr/H) per axis -> resized px; roi_align(aligned=True, '
                    'sampling_ratio=2, spatial_scale=1/stride) on the level map zero-padded on all sides; cells '
                    'whose centre lies past the resized image edge are zeroed first -> outside-image = 0',
        levels=dict(
            s4=dict(stride=4, channels=C4, out=G4, source='Swin-B stage-0 output before PatchMerging (forward '
                    'hook on backbone[0].layers[0], out[0] reshaped B,C,H,W); NOT layer-normed (no norm0 for '
                    'stage 0), raw residual stream'),
            s8=dict(stride=8, channels=C8, out=G8, source='transformer.encoder output memory, level 0 (text-'
                    'conditioned via the 6 fusion layers)'),
            s16=dict(stride=16, channels=C16, out=G16, source='transformer.encoder output memory, level 1')),
        dets='pred_boxes (cx,cy,w,h normalised to the image) + score = max over caption tokens of '
             'sigmoid(pred_logits) (engine.get_count_errs rule; count = score > box_threshold 0.23)',
        shards=shard_stats,
        wall_s_total=round(sum(s['wall_s'] for s in shard_stats), 1),
        failed_frames_resolved=sorted({f['frame_idx'] for f in failed}), failed_frames_unresolved=failed_unresolved,
    )
    if a.wall_s:
        meta['wall_clock_s'] = a.wall_s
    json.dump(meta, open(f'{a.tag_dir}/meta.json', 'w'), indent=1)
    with open(f'{a.tag_dir}/DONE', 'w') as f:
        f.write(time.strftime('%Y-%m-%d %H:%M:%S') + '\n')
    print(f'wrote {a.tag_dir}/meta.json and DONE ({len(frames)} frames, {len(stacks)} stacks)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--index-dir', default=os.path.join(WORK, 'colsr_fusion', 'index'))
    ap.add_argument('--out-dir', default=os.path.join(WORK, 'colsr_fusion', 'cache'))
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--workers', type=int, default=2)
    ap.add_argument('--threads', type=int, default=2, help='torch intra-op threads (CPU cap rule)')
    ap.add_argument('--sync-every', type=int, default=16)
    ap.add_argument('--log-every', type=int, default=25)
    ap.add_argument('--max-frames', type=int, default=0)
    ap.add_argument('--create', action='store_true')
    ap.add_argument('--force', action='store_true', help='with --create: recreate files and clear progress')
    ap.add_argument('--finalize', action='store_true')
    ap.add_argument('--wall-s', type=float, default=0, help='with --finalize: launcher wall clock to record')
    a = ap.parse_args()
    a.index_dir = os.path.abspath(a.index_dir)
    a.out_dir = os.path.abspath(a.out_dir)
    a.ckpt = os.path.abspath(a.ckpt)
    a.tag_dir = f'{a.out_dir}/{a.tag}'
    frames = load_jsonl(f'{a.index_dir}/frames.jsonl')
    stacks = load_jsonl(f'{a.index_dir}/stacks.jsonl')
    if a.create:
        do_create(a, frames, stacks)
    elif a.finalize:
        do_finalize(a, frames, stacks)
    else:
        do_run(a, frames, stacks)


if __name__ == '__main__':
    main()
