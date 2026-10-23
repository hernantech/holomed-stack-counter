#!/usr/bin/env python
"""coreml_heads.py - the 6 QSet heads (Quinn x3 + Quentin-last x3) as Core ML fp32 mlprograms, + parity vs torch.

Inputs are the exact QSetData item the frozen path builds (infer_real.qset_inputs) for one stack, batch 1, fixed shapes.
Core ML has no bool inputs: bool / int tensors go in as float32 / int32 and are cast back inside the wrapper.
Two ops are rewritten for the converter (same math, checked in eager before tracing):
  torchvision roi_align(aligned=True, sampling_ratio=2, scale 1) -> grid_sample(border) x in-range mask + 2x2 avg pool
      (torchvision's bilinear: zero outside [-1, H] / [-1, W], clamp to the edge inside; the 2x2 samples per bin)
  aten::logit -> log(x / (1 - x)) (a coremltools converter; the inputs are already clamped to [1e-4, 1 - 1e-4])

  coreml_heads.py export [--frame 0492]   capture the 6 heads' inputs on one frame, trace, convert -> DIR/heads/<head>.mlpackage
  coreml_heads.py check  [--units gpu|cpu|all]   per-head output diff and readout e (real_v2.expect) vs torch, same inputs
Run under build/heavy.sh in colsr-coreml, PYTHONNOUSERSITE=1.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import coreml_colsr as CC  # noqa: E402

OUTS = ('logits', 'p', 'pt', 'dens', 'setsum', 'valid')
ML = {n: 'o_' + n for n in OUTS}       # Core ML output names (an input is also called 'dens': names must differ)


def roi_align_gs(inp, boxes, output_size=7, spatial_scale=1.0, sampling_ratio=2, aligned=True):
    """torchvision.ops.roi_align for the QSet call (list of per-image (Q, 4) xyxy boxes, aligned, 2x2 samples, scale 1)."""
    import torch
    import torch.nn.functional as F
    assert aligned and sampling_ratio == 2 and spatial_scale == 1.0 and isinstance(boxes, (list, tuple))
    N, C, H, W = inp.shape
    b = torch.stack(list(boxes))                                    # (N, Q, 4)
    Q, S = b.shape[1], output_size * sampling_ratio
    x1, y1, x2, y2 = b.unbind(-1)
    k = (torch.arange(S, dtype=inp.dtype) + 0.5) / sampling_ratio  # sample k of the row, in bin units
    xs = (x1 - 0.5)[..., None] + k * ((x2 - x1) / output_size)[..., None]   # (N, Q, S)
    ys = (y1 - 0.5)[..., None] + k * ((y2 - y1) / output_size)[..., None]
    gx = (2 * xs + 1) / W - 1
    gy = (2 * ys + 1) / H - 1
    grid = torch.stack([gx[:, :, None, :].expand(N, Q, S, S), gy[:, :, :, None].expand(N, Q, S, S)], -1).reshape(N, Q * S, S, 2)
    v = F.grid_sample(inp, grid, mode='bilinear', padding_mode='border', align_corners=False).view(N, C, Q, S, S)
    ok = ((xs >= -1) & (xs <= W))[:, :, None, :] & ((ys >= -1) & (ys <= H))[:, :, :, None]
    v = (v * ok[:, None].to(v.dtype)).permute(0, 2, 1, 3, 4).reshape(N * Q, C, S, S)
    return F.avg_pool2d(v, sampling_ratio)


def register_logit():
    from coremltools.converters.mil import Builder as mb
    from coremltools.converters.mil.frontend.torch.ops import _get_inputs
    from coremltools.converters.mil.frontend.torch.torch_op_registry import _TORCH_OPS_REGISTRY, register_torch_op
    if 'logit' in _TORCH_OPS_REGISTRY.name_to_func_mapping:
        return

    def logit(context, node):
        xs = _get_inputs(context, node)
        x = xs[0]
        eps = xs[1].val if len(xs) > 1 and xs[1] is not None and getattr(xs[1], 'val', None) is not None else None
        if eps is not None:
            x = mb.clip(x=x, alpha=float(eps), beta=float(1 - eps))
        one_minus = mb.sub(x=1.0, y=x)
        context.add(mb.log(x=mb.real_div(x=x, y=one_minus), name=node.name))
    try:
        register_torch_op(logit, torch_alias=['logit'])
    except ValueError:              # coremltools 9.0 ships its own logit converter (the check step verifies the numbers)
        pass


def capture_inputs(lc, LC, macshim, frame):
    """Run the frozen count on one frame (exact mask) and capture each head's QSetData item."""
    import infer_real as IR
    data, fr, lab, ex = CC.real_v2(macshim)
    bgr = CC.load_bgr(data, frame)
    caps = []
    orig = IR.run_qset

    def grab(R, b, dev):
        caps.append(b)
        return orig(R, b, dev)
    IR.run_qset = grab
    try:
        s = lc.count(bgr, [ex[lab[frame]['poly_key']]])['stacks'][0]
    finally:
        IR.run_qset = orig
    assert len(caps) == len(lc.heads), (len(caps), len(lc.heads))
    return [(name, R, b) for (name, R), b in zip(lc.heads, caps)], s


def wrap_head(head, keys, dtypes):
    import torch

    class HeadWrap(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.head = head

        def forward(self, *xs):
            b = {}
            for k, x in zip(keys, xs):
                dt = dtypes[k]
                b[k] = (x > 0.5) if dt == torch.bool else (x.to(dt) if dt != x.dtype else x)
            o = self.head(b)
            return o['logits'], o['p'], o['layers'][-1]['pt'], o['dens'], o['setsum'], o['valid'].float()
    return HeadWrap().eval()


def feeds_of(b):
    """QSetData item -> (keys, dtypes, numpy feeds with batch 1, torch tensors with batch 1)."""
    import numpy as np, torch
    keys = sorted(b)
    dtypes = {k: b[k].dtype for k in keys}
    tens, feeds = [], {}
    for k in keys:
        v = b[k][None]
        if v.dtype == torch.bool or v.is_floating_point():
            x = v.float()
        else:
            x = v.to(torch.int32)
        tens.append(x)
        feeds[k] = x.numpy().astype(np.float32 if x.is_floating_point() else np.int32)
    return keys, dtypes, feeds, tens


def cmd_export(a):
    import numpy as np, torch
    import coremltools as ct
    out = os.path.join(a.out, 'heads')
    os.makedirs(out, exist_ok=True)
    macshim, LC, lc = CC.build_counter()
    items, s = capture_inputs(lc, LC, macshim, a.frame)
    import train_qset as TQ
    import torchvision.ops as TVO
    meta = dict(frame=a.frame, pool=s['pool'], heads={})
    for name, R, b in items:
        keys, dtypes, feeds, tens = feeds_of(b)
        wrap = wrap_head(R['head'], keys, dtypes)
        with torch.no_grad():
            ref = wrap(*tens)
            TQ.roi_align = roi_align_gs                     # same math, convertible (checked right here)
            alt = wrap(*tens)
        roi_d = max(float((x - y).abs().max()) for x, y in zip(ref, alt))
        with torch.no_grad():
            traced = torch.jit.trace(wrap, tuple(tens), check_trace=False, strict=False)
        TQ.roi_align = TVO.roi_align
        register_logit()
        ml = ct.convert(traced, inputs=[ct.TensorType(name=k, shape=tuple(t.shape), dtype=np.float32 if t.is_floating_point() else np.int32)
                                        for k, t in zip(keys, tens)],
                        outputs=[ct.TensorType(name=ML[n], dtype=np.float32) for n in OUTS], convert_to='mlprogram',
                        compute_precision=ct.precision.FLOAT32, minimum_deployment_target=ct.target.iOS17,
                        compute_units=ct.ComputeUnit.CPU_ONLY)
        pkg = os.path.join(out, f'{name}.mlpackage')
        ml.save(pkg)
        np.savez(os.path.join(out, f'{name}_io.npz'), **{f'in_{k}': v for k, v in feeds.items()},
                 **{f'out_{n}': x.numpy() for n, x in zip(OUTS, ref)})
        meta['heads'][name] = dict(keys=keys, shapes={k: list(t.shape) for k, t in zip(keys, tens)}, roi_align_gs_max_diff=roi_d,
                                   package_mb=round(sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(pkg) for f in fs) / 2 ** 20, 1))
        print(name, 'roi_align_gs max|diff|', roi_d, 'pkg MB', meta['heads'][name]['package_mb'], flush=True)
    json.dump(meta, open(os.path.join(out, 'heads_meta.json'), 'w'), indent=1)


def expect_of(logits):
    """infer_real.run_qset's top3 (probabilities rounded to 3 decimals) -> real_v2.expect, as the counter reads it."""
    import numpy as np
    import real_v2 as RV
    z = logits[0].astype(np.float64)
    p = np.exp(z - z.max()); p /= p.sum()
    pt = __import__('torch').from_numpy(p.astype(np.float32))
    top = pt.topk(3)
    top3 = [(int(i) + 1, round(float(q), 3)) for q, i in zip(top.values, top.indices)]
    return RV.expect(' '.join(f'{c}:{q:.3f}' for c, q in top3)), top3


class CoreMLHead:
    """Drop-in for R['head'] in infer_real.run_qset: dict of batched tensors -> the outputs run_qset reads."""
    def __init__(self, pkg, keys, dtypes, unit):
        import coremltools as ct
        self.ml = ct.models.MLModel(pkg, compute_units=getattr(ct.ComputeUnit, CC.UNITS[unit]))
        self.keys, self.dtypes = keys, dtypes
        self.nslot = None

    def __call__(self, b):
        import numpy as np, torch
        feeds = {}
        for k in self.keys:
            v = b[k]
            feeds[k] = (v.float() if (v.dtype == torch.bool or v.is_floating_point()) else v.to(torch.int32)).numpy()
        o = self.ml.predict(feeds)
        t = {n: torch.from_numpy(np.asarray(o[ML[n]], np.float32)) for n in OUTS}
        return dict(logits=t['logits'], p=t['p'], layers=[dict(pt=t['pt'])], dens=t['dens'], setsum=t['setsum'], valid=t['valid'] > 0.5)


def cmd_check(a):
    import numpy as np
    out = os.path.join(a.out, 'heads')
    meta = json.load(open(os.path.join(out, 'heads_meta.json')))
    CC.build_counter()                      # sys.path for real_v2 (frozen code)
    import coremltools as ct
    res = {}
    for unit in (['gpu', 'cpu'] if a.units == 'all' else [a.units]):
        res[unit] = {}
        for name in meta['heads']:
            z = np.load(os.path.join(out, f'{name}_io.npz'))
            ml = ct.models.MLModel(os.path.join(out, f'{name}.mlpackage'), compute_units=getattr(ct.ComputeUnit, CC.UNITS[unit]))
            feeds = {k[3:]: z[k] for k in z.files if k.startswith('in_')}
            ml.predict(feeds)
            t0 = time.perf_counter()
            o = ml.predict(feeds)
            dt = time.perf_counter() - t0
            d = {n: float(np.abs(np.asarray(o[ML[n]], np.float64) - z[f'out_{n}']).max()) for n in OUTS}
            e_t, top_t = expect_of(z['out_logits'])
            e_c, top_c = expect_of(np.asarray(o[ML['logits']], np.float32))
            res[unit][name] = dict(e_torch=e_t, e_coreml=e_c, d_e=round(e_c - e_t, 5), top3_same=top_t == top_c, ms=round(dt * 1000, 1), max_abs=d)
            print(unit, name, 'e %.4f -> %.4f' % (e_t, e_c), 'top3 same', top_t == top_c, '%.1f ms' % (dt * 1000),
                  {k: '%.1e' % v for k, v in d.items()}, flush=True)
    json.dump(res, open(os.path.join(HERE, f'heads_check_{a.units}.json'), 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest='cmd', required=True)
    e = sp.add_parser('export'); e.add_argument('--frame', default='0492')
    c = sp.add_parser('check'); c.add_argument('--units', default='all', choices=['gpu', 'cpu', 'all'])
    for x in (e, c):
        x.add_argument('--out', default=CC.OUT_DEF)
    a = ap.parse_args()
    a.out = os.path.abspath(a.out)
    {'export': cmd_export, 'check': cmd_check}[a.cmd](a)


if __name__ == '__main__':
    main()
