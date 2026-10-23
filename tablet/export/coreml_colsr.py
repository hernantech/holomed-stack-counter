#!/usr/bin/env python
"""coreml_colsr.py - Core ML fp32 export of the frozen CoLSR forward (pool v1 counter) + parity against torch CPU.

Graph cut (what goes to Core ML, what stays as glue):
  Core ML model  'image' (1, 3, Hr, Wr) float32, already resized + normalised (colsr_infer.build_transform: PIL bilinear
                 resize to short side 800 / long side <= 1333, ToTensor, ImageNet mean/std)
                 -> every tensor the counter reads from ONE CoLSR forward:
                   s4        Swin stage-0 output (pre patch merging)            -> cz s4 ROI crops (released PCA)
                   memory    final encoder memory, all levels                   -> cz s8 / s16 ROI crops
                   enc1/enc3 encoder memory after layers 1 / 3                  -> token-cache enc1/enc3 ROI crops (pca.npz)
                   proj0/1   input_proj[0] / [1] outputs (s8 / s16 maps)        -> token-cache proj ROI crops
                   hs, refs, boxes, logits (sigmoid, caption tokens only), enc_unsel (max logit per memory token),
                   enc_hs, enc_box, enc_score, text_mem                         -> query selection (top-128, per-ROI top-96)
  The caption 'circular scissor handle .' is fixed: its BERT output is computed once and baked in as a constant (BERT is
  not on the device). Gradient checkpointing is switched off and the visual-exemplar branch (unused: no exemplars) skipped.
  Glue left for C++ (here: the unchanged Python of live_count / build_tokens / infer_real): the input resize + normalise,
  top-K selections, roi_align crops, fp16 round trips, PCA projections, per-ROI query selection, the field, QSetData, heads.

  coreml_colsr.py export  [--out DIR] [--frame 0492]     trace + convert (mlprogram, FLOAT32) -> DIR/colsr_fp32.mlpackage
  coreml_colsr.py check   [--units gpu|cpu|all]           tensor-level diff vs the torch CPU forward on one frame
  coreml_colsr.py parity  [--units gpu|cpu] [--limit 3]   live_count.count on real_v2 frames (exact masks): torch CPU forward vs
                                                          Core ML forward in the same process, same threads; per-head deltas
Run under build/heavy.sh in the colsr-coreml env (torch 2.8.0, coremltools 9.0), PYTHONNOUSERSITE=1.
"""
import argparse
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.dirname(os.path.dirname(HERE))
OUT_DEF = os.path.join(WT, 'out', 'tablet_export')
CAPTION_FIXED = 'circular scissor handle .'
NAMES = ('s4', 'memory', 'enc1', 'enc3', 'proj0', 'proj1', 'hs', 'refs', 'boxes', 'logits', 'enc_unsel', 'enc_hs', 'enc_box',
         'enc_score', 'text_mem')
UNITS = {'gpu': 'CPU_AND_GPU', 'cpu': 'CPU_ONLY', 'ane': 'ALL'}


def deploy_root():
    """The code root with the CoLSR submodule checked out: $HOLOMED_DEPLOY, this worktree, else the main checkout."""
    d = os.environ.get('HOLOMED_DEPLOY')
    if d:
        return os.path.abspath(d)
    need = ('colsr/CoLSR/main.py', 'colsr/CoLSR/checkpoints/bert-base-uncased', 'colsr/weights/colsr_released_model_only.pth',
            'data/real_v2/frames1080')   # code + the untracked weights / frames (a fresh worktree has only the code)
    if all(os.path.exists(os.path.join(WT, n)) for n in need):
        return WT
    common = subprocess.check_output(['git', '-C', WT, 'rev-parse', '--git-common-dir'], text=True).strip()
    return os.path.dirname(os.path.abspath(os.path.join(WT, common)))


def build_counter():
    D = deploy_root()
    sys.path.insert(0, os.path.join(D, 'mac'))
    import macshim
    LC, dev = macshim.install('cpu')          # chdirs into the CoLSR repo
    lc = LC.LiveCounter(field_thread=False)   # MacCounter, fp32, cpu
    return macshim, LC, lc


def real_v2(macshim, limit=0):
    """live_count.cmd_eval's frame list + exact masks (the qq eval inputs)."""
    import numpy as np
    data = macshim.DATA
    L = [json.loads(x) for x in open(f'{data}/labels.jsonl')]
    fr = sorted(r['frame'] for r in L if r['subset_v2'])
    lab = {r['frame']: r for r in L}
    if limit:
        fr = fr[:limit]
    ex = {k: (np.load(f'{data}/exact/ids_s1920_{k}.npz')['ids'] == 1).astype(np.uint8) for k in ('0496', '0579', '0868')}
    return data, fr, lab, ex


def load_bgr(data, f):
    import cv2
    return cv2.imread(f'{data}/frames1080/AccurateCountRaw_{f}.png', cv2.IMREAD_COLOR)


def image_tensor(lc, bgr):
    import numpy as np
    from PIL import Image
    t, _ = lc.ex.transform(Image.fromarray(np.ascontiguousarray(bgr[..., ::-1])), None)
    return t


# ---------------------------------------------------------------------- the traced wrapper
def prepare_for_trace(lc, t):
    """Run one eager forward (captures BERT's output for the fixed caption), then patch the model for tracing.
    Returns (wrapper module, meta)."""
    import torch
    m = lc.ex.model
    assert lc.ex.caption == CAPTION_FIXED, lc.ex.caption
    grab = {}
    hb = m.bert.register_forward_hook(lambda mod, inp, out: grab.__setitem__('h', out['last_hidden_state'].detach().clone()))
    maps, tok, T = lc.ex.forward(t)
    hb.remove()
    cap = lc.ex.cap
    ss, lsi = cap['spatial_shapes'].clone(), cap['level_start_index'].clone()
    ids = m.tokenizer([lc.ex.caption], padding='longest', return_tensors='pt')['input_ids'][0].tolist()
    end = ids.index(1012) if 1012 in ids else len(ids) - 1
    assert len(ids) == T, (ids, T)

    class FixedBert(torch.nn.Module):
        def __init__(self, h):
            super().__init__()
            self.register_buffer('h', h)

        def forward(self, **kw):
            return {'last_hidden_state': self.h}

    m.bert = FixedBert(grab['h'])
    m.combine_features = lambda feats: None    # only feeds the exemplar roi_align (no exemplars here)
    # the caption's attention masks / position ids (bertwarper.generate_masks_with_special_tokens_and_transfer_map) depend
    # only on the fixed token ids: compute them once so the traced graph holds constants, not the |= / == token ops
    GD = sys.modules[type(m).__module__]
    tk = m.tokenizer([lc.ex.caption], padding='longest', return_tensors='pt')
    fixed_masks = GD.generate_masks_with_special_tokens_and_transfer_map(tk, m.specical_tokens, m.tokenizer)
    GD.generate_masks_with_special_tokens_and_transfer_map = lambda *a, **k: fixed_masks
    # ContrastiveEmbed pads its (N, n_text) logits to max_text_len=256 with -inf through an in-place slice assignment
    # (unsupported by the converter, and a 20 MB -inf constant once folded). Every consumer here either takes a max over
    # the last axis (two-stage topk_proposals, enc_unsel, enc_score) or keeps the first T <= n_text columns (logits), so
    # the unpadded masked logits give identical outputs; the wrapper-vs-original check below confirms it.
    CE = type(m.transformer.enc_out_class_embed)

    def ce_forward(self, x, text_dict):
        res = x @ text_dict['encoded_text'].transpose(-1, -2)
        return res.masked_fill(~text_dict['text_token_mask'][:, None, :], float('-inf'))
    CE.forward = ce_forward
    # MultiScaleDeformableAttention views sampling_offsets / sampling_locations as (bs, nq, heads, levels, points, 2):
    # rank 6, over Core ML's rank-5 limit. bs is 1 here, so the same arithmetic without the batch axis stays at rank 5.
    MSDA = type(m.transformer.encoder.layers[0].self_attn)
    MSDA.forward = msda_forward_bs1
    n_ckpt = 0
    for mod in m.modules():
        for a in ('use_checkpoint', 'use_transformer_ckpt'):
            if getattr(mod, a, False):
                setattr(mod, a, False)
                n_ckpt += 1
    from util.misc import NestedTensor

    class CoreFwd(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = m

        def forward(self, img):
            lc.ex.cap = {}
            mask = torch.zeros((img.shape[0], img.shape[2], img.shape[3]), dtype=torch.bool)
            out = self.m(NestedTensor(img, mask), [torch.zeros(0)], [torch.tensor([0])], captions=[lc.ex.caption])
            c = lc.ex.cap
            logits = torch.stack([a['pred_logits'][0] for a in out['aux_outputs']] + [out['pred_logits'][0]])[:, :, :T].sigmoid()
            boxes = torch.stack([a['pred_boxes'][0] for a in out['aux_outputs']] + [out['pred_boxes'][0]])
            hs = torch.stack([h[0] for h in c['hs']])
            refs = torch.stack([r[0] for r in c['refs']])
            enc_unsel = c['enc_cls_unsel'][0].max(-1).values
            enc_score = out['interm_outputs']['pred_logits'][0].sigmoid().max(-1).values
            return (c['s4'], c['memory'], c['enc1'], c['enc3'], c['proj0'], c['proj1'], hs, refs, boxes, logits, enc_unsel,
                    c['hs_enc'][-1][0], c['ref_enc'][-1][0], enc_score, c['memory_text'][0])

    meta = dict(caption=lc.ex.caption, T=T, end=end, ids=ids, Hr=int(t.shape[1]), Wr=int(t.shape[2]),
                spatial_shapes=ss.tolist(), level_start_index=lsi.tolist(), ckpt_flags_off=n_ckpt, names=list(NAMES))
    # the original forward's own tensors, to prove the patched wrapper is the same computation
    orig = dict(hs=tok['hs'], refs=tok['refs'], boxes=tok['boxes'], enc_hs=tok['enc_hs'], enc_box=tok['enc_box'],
                enc_score=tok['enc_score'], text_mem=tok['text_mem'], s4=cap['s4'], memory=cap['memory'],
                score=tok['score'], tok=tok['tok'], mem_idx=tok['mem_idx'].float())
    return CoreFwd().eval(), meta, orig


def msda_forward_bs1(self, query, key=None, value=None, query_pos=None, key_padding_mask=None, reference_points=None,
                     spatial_shapes=None, level_start_index=None, **kwargs):
    """ms_deform_attn.MultiScaleDeformableAttention.forward + multi_scale_deformable_attn_pytorch for batch 1, every tensor
    rank <= 5 (the original's (1, nq, H, L, P, 2) views lose the batch axis). Same operations in the same order."""
    import torch
    import torch.nn.functional as F
    if value is None:
        value = query
    if query_pos is not None:
        query = query + query_pos
    if not self.batch_first:
        query = query.permute(1, 0, 2)
        value = value.permute(1, 0, 2)
    bs, nq, _ = query.shape
    _, nv, _ = value.shape
    assert bs == 1
    H, L, P = self.num_heads, self.num_levels, self.num_points
    value = self.value_proj(value)
    if key_padding_mask is not None:
        value = value.masked_fill(key_padding_mask[..., None], float(0))
    value = value.view(nv, H, -1)
    so = self.sampling_offsets(query).view(nq, H, L, P, 2)
    aw = self.attention_weights(query).view(nq, H, L * P).softmax(-1).view(nq, H, L, P)
    rp = reference_points[0]
    if rp.shape[-1] == 2:
        norm = torch.stack([spatial_shapes[..., 1], spatial_shapes[..., 0]], -1)
        loc = rp[:, None, :, None, :] + so / norm[None, None, :, None, :]
    else:
        loc = rp[:, None, :, None, :2] + so / P * rp[:, None, :, None, 2:] * 0.5
    shapes = [(int(h), int(w)) for h, w in spatial_shapes]
    D = value.shape[-1]
    vals = value.split([h * w for h, w in shapes], dim=0)
    grids = 2 * loc - 1
    sampled = []
    for lv, (h, w) in enumerate(shapes):
        v_l = vals[lv].flatten(1).transpose(0, 1).reshape(H, D, h, w)
        g_l = grids[:, :, lv].transpose(0, 1)                              # (H, nq, P, 2)
        sampled.append(F.grid_sample(v_l, g_l, mode='bilinear', padding_mode='zeros', align_corners=False))
    aw = aw.transpose(0, 1).reshape(H, 1, nq, L * P)
    out = (torch.stack(sampled, dim=-2).flatten(-2) * aw).sum(-1).view(1, H * D, nq).transpose(1, 2).contiguous()
    out = self.output_proj(out)
    if not self.batch_first:
        out = out.permute(1, 0, 2)
    return out


def tok_from_outputs(o, meta):
    """Core ML outputs (numpy) -> (maps, tok, cap) exactly as build_tokens.TokExtractor.forward + LiveCounter's hooks lay them out."""
    import torch
    g = {k: torch.from_numpy(o[k].astype('float32')) for k in NAMES}
    ss = torch.tensor(meta['spatial_shapes'], dtype=torch.long)
    lsi = torch.tensor(meta['level_start_index'], dtype=torch.long)
    enc = {'enc1': g['enc1'], 'enc3': g['enc3']}
    maps = {}
    for key, lvl in (('s8', 0), ('s16', 1)):
        h, w = int(ss[lvl, 0]), int(ss[lvl, 1]); s = int(lsi[lvl])
        for i in (1, 3):
            maps[f'enc{i}_{key}'] = enc[f'enc{i}'][:, s:s + h * w].reshape(1, h, w, -1).permute(0, 3, 1, 2)
        maps[f'proj_{key}'] = g[f'proj{lvl}']
    logits = g['logits']
    T, end = meta['T'], meta['end']
    tok = dict(hs=g['hs'], refs=g['refs'], boxes=g['boxes'], score=logits.max(-1).values, score_lab=logits[:, :, 1:end].max(-1).values,
               tok=logits[-1, :, :T], mem_idx=torch.topk(g['enc_unsel'], 900).indices, enc_hs=g['enc_hs'], enc_box=g['enc_box'],
               enc_score=g['enc_score'], text_mem=g['text_mem'], ss=ss)
    cap = dict(s4=g['s4'], memory=g['memory'], spatial_shapes=ss, level_start_index=lsi)
    return maps, tok, cap


def register_const_ops():
    """Converters for ops coremltools lacks, valid only when every input is a compile-time constant (here they only ever
    see the fixed caption's masks); a non-constant input raises instead of converting wrongly."""
    import numpy as np
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs
    from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY, register_torch_op

    def const_only(name, fn):
        if name in _TORCH_OPS_REGISTRY.name_to_func_mapping:
            return

        def conv(context, node):
            xs = _get_inputs(context, node)
            vals = [x.val if hasattr(x, 'val') else x for x in (xs[0] if len(xs) == 1 and isinstance(xs[0], (list, tuple)) else xs)]
            if any(v is None for v in vals):
                raise NotImplementedError(f'{name}: non-constant input')
            context.add(mb.const(val=fn(*vals), name=node.name))
        conv.__name__ = f'const_{name}'
        register_torch_op(conv, torch_alias=[name], override=False)

    def block_diag(*ms):
        ms = [np.atleast_2d(m) for m in ms]
        out = np.zeros((sum(m.shape[0] for m in ms), sum(m.shape[1] for m in ms)), ms[0].dtype)
        r = c = 0
        for m in ms:
            out[r:r + m.shape[0], c:c + m.shape[1]] = m
            r, c = r + m.shape[0], c + m.shape[1]
        return out
    const_only('block_diag', block_diag)


# ---------------------------------------------------------------------- commands
def cmd_export(a):
    import numpy as np
    import torch
    import coremltools as ct
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    macshim, LC, lc = build_counter()
    data, _, _, _ = real_v2(macshim)
    t = image_tensor(lc, load_bgr(data, a.frame))
    T0 = time.perf_counter()
    wrap, meta, orig = prepare_for_trace(lc, t)
    with torch.no_grad():
        ref = wrap(t[None])
    ref = {k: v.detach() for k, v in zip(NAMES, ref)}
    derived = dict(score=ref['logits'].max(-1).values, tok=ref['logits'][-1, :, :meta['T']],
                   mem_idx=torch.topk(ref['enc_unsel'], 900).indices.float())
    same = {k: float(((ref[k] if k in ref else derived[k]) - orig[k]).abs().max()) for k in orig}
    print('wrapper vs original forward, max |diff|:', json.dumps(same), flush=True)
    np.savez(os.path.join(out, f'ref_torchcpu_{a.frame}.npz'), image=t[None].numpy(), **{k: v.numpy() for k, v in ref.items()})
    t1 = time.perf_counter()
    # groundingdino.forward's loss-only text_mask loop does `tensor == True`, which the tracer records as aten::eq(Tensor,
    # bool) and then rejects; compare against int 1 / 0 instead while tracing (same result, dead code in the graph anyway).
    orig_eq = torch.Tensor.__eq__
    torch.Tensor.__eq__ = lambda self, other: orig_eq(self, int(other) if isinstance(other, bool) else other)
    try:
        with torch.no_grad():
            traced = torch.jit.trace(wrap, (t[None],), check_trace=False, strict=False)
    finally:
        torch.Tensor.__eq__ = orig_eq
    # fold the subgraphs whose inputs are all constants (the fixed caption's masks, prompt block_diag, Swin window masks,
    # position embeddings): same eager CPU ops evaluated once, so the values are those of the reference forward
    g = traced.graph
    torch._C._jit_pass_inline(g)
    torch._C._jit_pass_constant_propagation(g)
    torch._C._jit_pass_dce(g)
    register_const_ops()
    meta['trace_s'] = round(time.perf_counter() - t1, 1)
    print('traced in', meta['trace_s'], 's', flush=True)
    t2 = time.perf_counter()
    ml = ct.convert(traced, inputs=[ct.TensorType(name='image', shape=tuple(t[None].shape), dtype=np.float32)],
                    outputs=[ct.TensorType(name=n, dtype=np.float32) for n in NAMES], convert_to='mlprogram',
                    compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.iOS17,
                    compute_units=ct.ComputeUnit.CPU_ONLY)
    meta['convert_s'] = round(time.perf_counter() - t2, 1)
    pkg = os.path.join(out, 'colsr_fp32.mlpackage')
    ml.save(pkg)
    meta.update(frame=a.frame, coremltools=ct.__version__, torch=torch.__version__, package=pkg,
                package_mb=round(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(pkg) for f in fs) / 2 ** 20, 1),
                wrapper_vs_original=same, total_s=round(time.perf_counter() - T0, 1),
                shapes={k: list(v.shape) for k, v in ref.items()})
    json.dump(meta, open(os.path.join(out, 'colsr_meta.json'), 'w'), indent=1)
    print(json.dumps({k: meta[k] for k in ('Hr', 'Wr', 'T', 'trace_s', 'convert_s', 'package_mb')}), flush=True)


def load_ml(out, unit):
    import coremltools as ct
    return ct.models.MLModel(os.path.join(out, 'colsr_fp32.mlpackage'), compute_units=getattr(ct.ComputeUnit, UNITS[unit]))


def peak_rss_mb():
    """Peak resident set (MB) and, more to the point for iOS, the peak phys_footprint (what jetsam limits; it counts
    Core ML / Metal buffers in unified memory) from /usr/bin/footprint."""
    import re
    import resource
    rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 1)   # bytes on macOS
    try:
        txt = subprocess.run(['footprint', '-p', str(os.getpid())], capture_output=True, text=True, timeout=60).stdout
        m = re.search(r'phys_footprint_peak:\s*([\d.]+)\s*([KMG])B', txt)
        peak = round(float(m.group(1)) * {'K': 1 / 1024, 'M': 1, 'G': 1024}[m.group(2)], 1) if m else None
    except Exception:
        peak = None
    return dict(max_rss_mb=rss, phys_footprint_peak_mb=peak)


def cmd_check(a):
    import numpy as np
    out = os.path.abspath(a.out)
    meta = json.load(open(os.path.join(out, 'colsr_meta.json')))
    z = np.load(os.path.join(out, f"ref_torchcpu_{meta['frame']}.npz"))
    res = {}
    for unit in (['gpu', 'cpu'] if a.units == 'all' else [a.units]):
        t0 = time.perf_counter()
        ml = load_ml(out, unit)
        load_s = time.perf_counter() - t0
        times = []
        for i in range(a.reps + 1):
            t1 = time.perf_counter()
            o = ml.predict({'image': z['image']})
            times.append(time.perf_counter() - t1)
        d = {}
        for k in NAMES:
            r, c = z[k].astype(np.float64), o[k].astype(np.float64)
            assert r.shape == c.shape, (k, r.shape, c.shape)
            ad = np.abs(r - c)
            d[k] = dict(max_abs=float(ad.max()), rel=float(ad.max() / max(np.abs(r).max(), 1e-12)), mean_abs=float(ad.mean()))
        sc_r, sc_c = z['logits'][-1].max(-1), o['logits'][-1].max(-1)
        top_r, top_c = np.argsort(-sc_r)[:128], np.argsort(-sc_c)[:128]
        res[unit] = dict(units=UNITS[unit], load_s=round(load_s, 1), first_s=round(times[0], 2),
                         median_s=round(float(np.median(times[1:])), 2) if a.reps else None, peak_rss_mb=peak_rss_mb(),
                         top128_overlap=len(set(top_r) & set(top_c)), top128_same_order=bool((top_r == top_c).all()), diff=d)
        print(unit, json.dumps({k: res[unit][k] for k in ('load_s', 'first_s', 'median_s', 'top128_overlap', 'top128_same_order')}),
              {k: '%.2e/%.1e' % (v['max_abs'], v['rel']) for k, v in d.items()}, flush=True)
    json.dump(res, open(os.path.join(out, f'check_{a.units}.json'), 'w'), indent=1)


def cmd_parity(a):
    import numpy as np
    out = os.path.abspath(a.out)
    meta = json.load(open(os.path.join(out, 'colsr_meta.json')))
    macshim, LC, lc = build_counter()
    data, fr, lab, ex = real_v2(macshim, a.limit)
    ml = load_ml(out, a.units)
    orig_forward = lc.ex.forward

    def forward_coreml(tensor):
        o = ml.predict({'image': tensor[None].numpy()})
        maps, tok, cap = tok_from_outputs(o, meta)
        lc.ex.cap = cap
        return maps, tok, meta['T']

    tag = f'parity_coreml_{a.units}' + (f'_n{a.limit}' if a.limit else '')
    od = os.path.join(out, tag)
    os.makedirs(od, exist_ok=True)
    jl = open(os.path.join(od, 'rows.jsonl'), 'w')
    rows = []
    for i, f in enumerate(fr):
        bgr = load_bgr(data, f)
        m = ex[lab[f]['poly_key']]
        r = {}
        for which in (['torch', 'coreml'] if not a.no_torch else ['coreml']):
            lc.ex.forward = orig_forward if which == 'torch' else forward_coreml
            t0 = time.perf_counter()
            s = lc.count(bgr, [m])['stacks'][0]
            r[which] = dict(pool=s['pool'], count=s['count'], e={h['head']: h['e'] for h in s['heads']},
                            t_s=round(time.perf_counter() - t0, 2))
        row = dict(frame=f, stack=lab[f]['stack'], truth=lab[f]['truth'], occluded=lab[f]['occluded'], **r)
        if 'torch' in r:
            row['d_head'] = {h: round(r['coreml']['e'][h] - r['torch']['e'][h], 5) for h in r['torch']['e']}
            row['d_pool'] = round(r['coreml']['pool'] - r['torch']['pool'], 5)
        rows.append(row)
        jl.write(json.dumps(row) + '\n'); jl.flush()
        print(f, 'pool torch %s coreml %.4f' % ('%.4f' % r['torch']['pool'] if 'torch' in r else '-', r['coreml']['pool']),
              'max|d_head| %s' % (max(abs(v) for v in row['d_head'].values()) if 'd_head' in row else '-'),
              {k: v['t_s'] for k, v in r.items()}, flush=True)
    S = dict(units=UNITS[a.units], n=len(rows), peak_rss_mb=peak_rss_mb())
    S.update(bars_vs_stored(rows, os.path.join(macshim.OUT, 'parity_cpu', 'rows.jsonl')))
    if rows and 'd_head' in rows[0]:
        S['max_abs_d_head'] = max(abs(v) for r in rows for v in r['d_head'].values())
        S['bar_a_pass'] = S['max_abs_d_head'] <= 0.01
    json.dump(S, open(os.path.join(od, 'summary.json'), 'w'), indent=1)
    print(json.dumps(S))


def bars_vs_stored(rows, ref_path):
    """Pre-registered bar vs the stored CPU run (qq eval, torch 2.2.1, default threads):
    (a) per-head |e delta| <= 0.01; (b) rounded counts identical except frames whose CPU pool is within 0.02 of an x.5;
    (c) unoccluded macro MAE (mean over the 5 / 8 / 13 stacks of mean |pool - truth|) within 0.005."""
    import numpy as np
    if not os.path.isfile(ref_path):
        return {}
    ref = {}
    for x in open(ref_path):
        r = json.loads(x)
        ref[r['frame']] = r
    got = [r for r in rows if r['frame'] in ref]
    if not got:
        return {}
    d_head = [abs(r['coreml']['e'][h['head']] - h['e']) for r in got for h in ref[r['frame']]['heads']]
    near = lambda p: abs((p % 1.0) - 0.5) <= 0.02  # noqa: E731
    diff = [r['frame'] for r in got if r['coreml']['count'] != ref[r['frame']]['count']]
    diff_far = [f for f in diff if not near(ref[f]['pool'])]

    def mae(key):
        by = {}
        for r in got:
            if not r['occluded']:
                p = r['coreml']['pool'] if key == 'coreml' else ref[r['frame']]['pool']
                by.setdefault(r['stack'], []).append(abs(p - r['truth']))
        return float(np.mean([np.mean(v) for v in by.values()])) if by else None
    m_c, m_r = mae('coreml'), mae('ref')
    out = dict(stored_ref=ref_path, n_vs_stored=len(got), stored_max_abs_d_head=round(max(d_head), 5),
               stored_bar_a=max(d_head) <= 0.01, count_diff_frames=diff, count_diff_not_near_half=diff_far,
               stored_bar_b=not diff_far)
    if len(got) >= 200:
        out.update(mae_coreml=round(m_c, 4), mae_cpu=round(m_r, 4), stored_bar_c=abs(m_c - m_r) <= 0.005)
    return out


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    e = sp.add_parser('export'); e.add_argument('--frame', default='0492')
    c = sp.add_parser('check'); c.add_argument('--units', default='all', choices=['gpu', 'cpu', 'ane', 'all']); c.add_argument('--reps', type=int, default=2)
    p = sp.add_parser('parity'); p.add_argument('--units', default='gpu', choices=['gpu', 'cpu', 'ane']); p.add_argument('--limit', type=int, default=3)
    p.add_argument('--no-torch', action='store_true', help='Core ML only (compare against a stored CPU run afterwards)')
    for x in (e, c, p):
        x.add_argument('--out', default=OUT_DEF)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)       # before install() chdirs
    {'export': cmd_export, 'check': cmd_check, 'parity': cmd_parity}[a.cmd](a)


if __name__ == '__main__':
    main()
