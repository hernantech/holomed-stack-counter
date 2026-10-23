#!/usr/bin/env python
"""metal_diag.py - find where the pool v1 counter drifts on MPS (Apple GPU) vs CPU fp32. Diagnostic only.

  python mac/metal_diag.py fallbacks [--frame 0492]      ops that silently fall back to the CPU on MPS (warnings)
  python mac/metal_diag.py split [--frames 0492,0493]    2x2: CoLSR forward on cpu|mps x heads on cpu|mps, per-head e
  python mac/metal_diag.py modules [--frame 0492]        per-module isolation: every CoLSR module call on MPS is replayed
                                                         on the CPU copy with the same (CPU-cloned) inputs; local max abs /
                                                         rel error per module, plus the propagated error vs a CPU run
  python mac/metal_diag.py heads [--frame 0492]          the same isolation for the six QSet heads (CPU-made inputs)
  python mac/metal_diag.py compare REF_DIR DEV_DIR [--cpu-alt DIR]
                                                         the GPU parity bars on two `qq eval --out` folders (REF = CPU fp32,
                                                         same thread setting; DIR = that CPU at the other thread setting).
                                                         v1: (a) per-head |de| <= 0.01 on 0492-0494, (b) identical rounded
                                                         counts except CPU pools within 0.02 of x.5, (c) unoccluded macro
                                                         MAE within 0.005. v2: (a) tolerance max(0.01, CPU thread noise +
                                                         0.001), (c) without the edge frames + not worse by > 0.005 on all.
                                                         Plus each run vs the Mayo tables.
  python mac/metal_diag.py bench --device metal [--n 10] [--threads 6] [--out X.json]
                                                         per-update stage timing after a warm-up, CPU % + energy impact
                                                         (top) and GPU utilisation (resmon). Needs a quiet machine.

Run with HOLOMED_ROOT pointing at the data root (weights) and PYTHONNOUSERSITE=1.
"""
import argparse, json, os, sys, time, warnings
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import macshim  # noqa: E402


# ------------------------------------------------------------------------------------------------ tree helpers
def tmap(fn, x):
    """map fn over every tensor inside x (tuple / list / dict / NestedTensor / ModelOutput); other leaves as-is."""
    import torch
    if torch.is_tensor(x):
        return fn(x)
    if isinstance(x, tuple) and hasattr(x, '_fields'):
        return type(x)(*[tmap(fn, v) for v in x])
    if isinstance(x, (list, tuple)):
        return type(x)(tmap(fn, v) for v in x)
    if isinstance(x, dict):
        d = {k: tmap(fn, v) for k, v in x.items()}
        try:
            return type(x)(**d) if type(x) is not dict else d
        except Exception:
            return d
    if hasattr(x, 'tensors') and hasattr(x, 'mask'):     # util.misc.NestedTensor
        return type(x)(tmap(fn, x.tensors), tmap(fn, x.mask))
    return x


def leaves(x, out=None):
    import torch
    out = [] if out is None else out
    if torch.is_tensor(x):
        out.append(x)
    elif isinstance(x, (list, tuple)):
        for v in x:
            leaves(v, out)
    elif isinstance(x, dict):
        for v in x.values():
            leaves(v, out)
    elif hasattr(x, 'tensors') and hasattr(x, 'mask'):
        leaves(x.tensors, out); leaves(x.mask, out)
    return out


def cmp(a, b):
    """a (mps), b (cpu reference) -> dict(max_abs, rel = max_abs / max|b|, l2 = ||a-b|| / ||b||, n) over float leaves."""
    import torch
    la, lb = leaves(a), leaves(b)
    if len(la) != len(lb):
        return dict(err=f'leaf count {len(la)} vs {len(lb)}')
    mx, ref, num, den, n, ibad = 0.0, 0.0, 0.0, 0.0, 0, 0
    for x, y in zip(la, lb):
        x = x.detach().cpu()
        if x.shape != y.shape:
            return dict(err=f'shape {tuple(x.shape)} vs {tuple(y.shape)}')
        if not y.is_floating_point():
            ibad += int((x != y).sum())
            continue
        x, y = x.double(), y.double()
        fin = torch.isfinite(y) & torch.isfinite(x)
        if (torch.isfinite(y) != torch.isfinite(x)).any():
            ibad += int((torch.isfinite(y) != torch.isfinite(x)).sum())
        d = (x - y)[fin].abs()
        if d.numel():
            mx = max(mx, float(d.max())); ref = max(ref, float(y[fin].abs().max()))
            num += float((d ** 2).sum()); den += float((y[fin] ** 2).sum())
        n += 1
    return dict(max_abs=mx, rel=mx / (ref + 1e-12), l2=(num / (den + 1e-30)) ** 0.5, n=n, int_mismatch=ibad)


# ------------------------------------------------------------------------------------------------ setup
def frame_and_mask(f):
    import numpy as np, cv2
    L = {json.loads(l)['frame']: json.loads(l) for l in open(f'{macshim.DATA}/labels.jsonl')}
    bgr = cv2.imread(f'{macshim.DATA}/frames1080/AccurateCountRaw_{f}.png', cv2.IMREAD_COLOR)
    m = (np.load(f"{macshim.DATA}/exact/ids_s1920_{L[f]['poly_key']}.npz")['ids'] == 1).astype(np.uint8)
    return bgr, m, L[f]


def extractor(dev):
    import build_tokens as BT
    BT.set_fp32()
    return BT.TokExtractor(macshim.CKPT, dev, os.path.join(macshim.OUT, 'metal', '_tmp'))


def colsr_tensor(ex, bgr):
    import numpy as np
    from PIL import Image
    t, _ = ex.transform(Image.fromarray(np.ascontiguousarray(bgr[..., ::-1])), None)
    return t


# ------------------------------------------------------------------------------------------------ commands
def cmd_fallbacks(a):
    warnings.simplefilter('always')
    seen = []
    old = warnings.showwarning

    def show(msg, cat, fn, ln, file=None, line=None):
        s = str(msg)
        if 'MPS' in s or 'mps' in s:
            seen.append(s.split('\n')[0])
        old(msg, cat, fn, ln, file, line)
    warnings.showwarning = show
    LC, _ = macshim.install('mps')
    bgr, m, _ = frame_and_mask(a.frame)
    lc = LC.LiveCounter(device='mps')
    t0 = time.perf_counter()
    r = lc.count(bgr, [m])
    print(f"count ok in {time.perf_counter() - t0:.1f}s, pool {r['stacks'][0]['pool']:.4f}, fallback={os.environ.get('PYTORCH_ENABLE_MPS_FALLBACK')}")
    print('\n== MPS warnings (unique) ==')
    for s in dict.fromkeys(seen):
        print(' ', s)


def heads_out(lc, bgr, m, dev):
    """per-head e for frame bgr / mask m, heads on dev (inputs made by lc's CoLSR)."""
    r = lc.count(bgr, [m])
    return r


class Split:
    """MacCounter on CPU; its CoLSR model and/or heads moved to MPS. Captures leave MPS right after the forward, so
    every post-processing op (roi_align, PCA, topk) is the CPU path."""
    def __init__(self, LC):
        import torch
        self.torch = torch
        self.lc = LC.LiveCounter(device='cpu')
        self.cdev, self.hdev = 'cpu', 'cpu'
        ex = self.lc.ex
        orig = ex.forward

        def fwd(t):
            if self.cdev == 'cpu':
                return orig(t)
            ex.device = torch.device(self.cdev)
            try:
                maps, tok, T = orig(t)
                torch.mps.synchronize()
            finally:
                ex.device = torch.device('cpu')
            c = lambda x: x.cpu() if torch.is_tensor(x) else x  # noqa: E731
            ex.cap = {k: tmap(c, v) for k, v in ex.cap.items()}
            return tmap(c, maps), tmap(c, tok), T
        ex.forward = fwd

    def set(self, cdev, hdev):
        self.lc.ex.model.to(cdev)
        for _, R in self.lc.heads:
            R['head'].to(hdev)
        self.lc.dev = hdev
        self.cdev, self.hdev = cdev, hdev


def cmd_split(a):
    LC, _ = macshim.install('cpu')
    import torch
    torch.cuda.synchronize = lambda *x, **k: torch.mps.synchronize()
    S = Split(LC)
    frames = a.frames.split(',')
    res = {}
    for cdev, hdev in (('cpu', 'cpu'), ('cpu', 'mps'), ('mps', 'cpu'), ('mps', 'mps')):
        S.set(cdev, hdev)
        for f in frames:
            bgr, m, _ = frame_and_mask(f)
            if f == frames[0] and cdev != 'cpu' or hdev != 'cpu' and f == frames[0]:
                S.lc.count(bgr, [m])          # warm-up (MPS kernel compile)
            r = S.lc.count(bgr, [m])
            s = r['stacks'][0]
            res[(cdev, hdev, f)] = s
            base = res.get(('cpu', 'cpu', f))
            de = [round(h['e'] - b['e'], 3) for h, b in zip(s['heads'], base['heads'])] if base else None
            print(f"colsr {cdev:3s} heads {hdev:3s} {f}: pool {s['pool']:.4f} e {[round(h['e'], 3) for h in s['heads']]}"
                  f" delta {de}  t {', '.join(f'{k} {v:.2f}' for k, v in r['t'].items() if k in ('colsr_fwd', 'colsr_post', 'heads_gpu', 'total'))}",
                  flush=True)


def isolate(model_dev, model_cpu, run, skip=()):
    """Register pre/post hooks on every module of model_dev; each call is replayed on the same-named module of model_cpu
    with the inputs cloned to the CPU. -> list of (name, call#, cmp dict, seconds)."""
    import torch
    cpu_mods = dict(model_cpu.named_modules())
    stash, rows, calls, hs = defaultdict(list), [], defaultdict(int), []
    for name, mod in model_dev.named_modules():
        if not name or any(name.startswith(s) for s in skip):
            continue

        def pre(mod, args, kwargs, name=name):
            stash[name].append(tmap(lambda x: x.detach().cpu().clone(), (args, kwargs)))

        def post(mod, args, kwargs, out, name=name):
            ca, ck = stash[name].pop()
            t0 = time.perf_counter()
            try:
                with torch.no_grad():
                    ref = cpu_mods[name](*ca, **ck)
                c = cmp(out, ref)
            except Exception as e:  # noqa: BLE001
                c = dict(err=f'replay: {type(e).__name__}: {str(e)[:120]}')
            rows.append((name, calls[name], type(mod).__name__, c, time.perf_counter() - t0))
            calls[name] += 1
        hs.append(mod.register_forward_pre_hook(pre, with_kwargs=True))
        hs.append(mod.register_forward_hook(post, with_kwargs=True))
    try:
        run()
    finally:
        for h in hs:
            h.remove()
    return rows


def propagate(model_dev, model_cpu, run_dev, run_cpu, skip=()):
    """Outputs of every module call on a full CPU run vs a full MPS run (errors accumulate). -> {(name, call#): cmp}."""
    store, hs = {}, []

    def reg(model, tag):
        calls = defaultdict(int)
        for name, mod in model.named_modules():
            if not name or any(name.startswith(s) for s in skip):
                continue

            def post(mod, args, out, name=name):
                k = (name, calls[name]); calls[name] += 1
                if tag == 'cpu':
                    store[k] = tmap(lambda x: x.detach().clone(), out)
                else:
                    store[k] = cmp(out, store[k]) if k in store else dict(err='no cpu call')
            hs.append(mod.register_forward_hook(post))
    reg(model_cpu, 'cpu')
    run_cpu()
    for h in hs:
        h.remove()
    hs.clear()
    reg(model_dev, 'dev')
    run_dev()
    for h in hs:
        h.remove()
    return {k: v for k, v in store.items() if isinstance(v, dict)}


def fmt(c):
    if 'err' in c:
        return c['err']
    s = f"max_abs {c['max_abs']:.3e} rel {c['rel']:.3e} l2 {c['l2']:.3e}"
    return s + (f" INT_MISMATCH {c['int_mismatch']}" if c.get('int_mismatch') else '')


def cmd_modules(a):
    macshim.install('cpu')
    import torch
    ex_c, ex_m = extractor('cpu'), extractor('mps')
    bgr, _, _ = frame_and_mask(a.frame)
    t = colsr_tensor(ex_c, bgr)
    ex_m.forward(t); torch.mps.synchronize()                      # warm-up
    skip = tuple(s for s in a.skip.split(',') if s)
    out = os.path.join(macshim.OUT, 'metal', f'modules_{a.frame}')
    os.makedirs(out, exist_ok=True)
    t0 = time.perf_counter()
    rows = isolate(ex_m.model, ex_c.model, lambda: ex_m.forward(t), skip)
    print(f'isolation: {len(rows)} module calls in {time.perf_counter() - t0:.0f}s', flush=True)
    t0 = time.perf_counter()
    prop = propagate(ex_m.model, ex_c.model, lambda: ex_m.forward(t), lambda: ex_c.forward(t), skip)
    print(f'propagation: {len(prop)} module calls in {time.perf_counter() - t0:.0f}s', flush=True)
    with open(f'{out}/isolation.jsonl', 'w') as fh:
        for name, i, typ, c, dt in rows:
            fh.write(json.dumps(dict(name=name, call=i, type=typ, **c, replay_s=round(dt, 3), prop=prop.get((name, i)))) + '\n')
    iso = [r for r in rows if 'err' not in r[3]]
    print('\n== worst LOCAL (isolated) relative error, top %d ==' % a.top)
    for name, i, typ, c, _ in sorted(iso, key=lambda r: -r[3]['rel'])[:a.top]:
        print(f'  {name}[{i}] ({typ}): {fmt(c)}')
    print('\n== integer / finiteness mismatches (isolated) ==')
    for name, i, typ, c, _ in rows:
        if c.get('int_mismatch'):
            print(f'  {name}[{i}] ({typ}): {fmt(c)}')
    print('\n== replay errors ==')
    for name, i, typ, c, _ in rows:
        if 'err' in c:
            print(f'  {name}[{i}] ({typ}): {c["err"]}')
    print('\n== propagated error at the top-level children (execution order) ==')
    top = [n for n, _ in ex_m.model.named_children()]
    seen = set()
    for name, i, typ, c, _ in rows:
        if (name in top or name.count('.') <= a.depth) and (name, i) in prop and (name, i) not in seen:
            seen.add((name, i))
            print(f'  {name}[{i}] ({typ}): local {fmt(c) if "err" not in c else c["err"]}  |  propagated {fmt(prop[(name, i)])}')
    print(f'\n-> {out}/isolation.jsonl')


def cmd_heads(a):
    LC, _ = macshim.install('cpu')
    import torch, copy
    import infer_real as IR
    lc = LC.LiveCounter(device='cpu')
    bgr, m, _ = frame_and_mask(a.frame)
    # capture the head inputs the CPU counter builds
    got = []
    orig = IR.run_qset

    def grab(R, b, dev):
        got.append((R, b))
        return orig(R, b, dev)
    IR.run_qset = grab
    r = lc.count(bgr, [m])
    IR.run_qset = orig
    print('cpu e', [round(h['e'], 4) for h in r['stacks'][0]['heads']])
    for (name, _), (R, b) in zip(lc.heads, got):
        hm = copy.deepcopy(R['head']).to('mps').eval()
        bc = {k: v[None] for k, v in b.items()}
        bm = {k: v[None].to('mps') for k, v in b.items()}
        with torch.no_grad():
            oc, om = R['head'](bc), hm(bm)
        pc, pm = oc['logits'].softmax(1)[0], om['logits'].softmax(1)[0].cpu()
        print(f'\n{name}: logits {fmt(cmp(om["logits"], oc["logits"]))}  probs top3 cpu {pc.topk(3)} mps {pm.topk(3)}')
        rows = isolate(hm, R['head'], lambda: hm(bm))
        for n, i, typ, c, _ in sorted([r for r in rows if 'err' not in r[3]], key=lambda r: -r[3]['rel'])[:a.top]:
            print(f'  {n}[{i}] ({typ}): {fmt(c)}')
        for n, i, typ, c, _ in rows:
            if 'err' in c or c.get('int_mismatch'):
                print(f'  ! {n}[{i}] ({typ}): {fmt(c)}')


def cmd_compare(a):
    """The GPU parity bar: two `qq eval` outputs (REF = CPU fp32, DEV = a GPU config, same thread setting)."""
    import csv
    import numpy as np
    import parity_compare as PC
    ref_dir, dev_dir = a.runs
    J = {d: {r['frame']: r for r in map(json.loads, open(f'{d}/rows.jsonl'))} for d in (ref_dir, dev_dir)}
    C = {d: {r['frame']: r for r in csv.DictReader(open(f'{d}/rows.csv'))} for d in (ref_dir, dev_dir)}
    R, D = J[ref_dir], J[dev_dir]
    fr = sorted(set(R) & set(D))
    he = np.array([[h['e'] for h in R[f]['heads']] for f in fr])
    hd = np.array([[h['e'] for h in D[f]['heads']] for f in fr])
    dh = np.abs(hd - he)
    smoke = [i for i, f in enumerate(fr) if f in a.smoke.split(',')]
    edge = lambda p: abs(p - (np.floor(p) + 0.5)) <= a.edge  # noqa: E731
    flips = [(f, round(R[f]['pool'], 4), round(D[f]['pool'], 4), R[f]['count'], D[f]['count']) for f in fr if R[f]['count'] != D[f]['count']]
    flips2 = [f for f in fr if np.round(float(C[ref_dir][f]['pool2'])) != np.round(float(C[dev_dir][f]['pool2']))]
    edges = [f for f in fr if edge(R[f]['pool'])]
    bad = [x for x in flips if not edge(x[1])]
    pool_d = np.array([abs(D[f]['pool'] - R[f]['pool']) for f in fr])
    sc = {}
    full = {int(C[ref_dir][f]['stack']) for f in fr} >= set(PC.STACKS)
    for d in (ref_dir, dev_dir):
        P = PC.dev(f'{d}/rows.csv')
        P = {f: P[f] for f in fr}
        raw = {f: dict(v, pool=v['pool_raw']) for f, v in P.items()}
        sc[d] = dict(pool2=PC.score(P)['macro']['unocc']['mae'], pool=PC.score(raw)['macro']['unocc']['mae']) if full else \
            dict(pool2=None, pool=None)       # the macro needs all three stacks (a --limit run has only the 5-stack)
    out = dict(ref=ref_dir, dev=dev_dir, n=len(fr),
               a=dict(smoke_frames=[fr[i] for i in smoke], head_absdiff_max=round(float(dh[smoke].max()), 5) if smoke else None,
                      per_head=[round(float(x), 5) for x in dh[smoke].max(0)] if smoke else None),
               b=dict(count_flips=flips, pool2_round_flips=flips2, ref_edge_frames=edges, flips_outside_edge=bad),
               c=dict(unocc_macro_mae_pool2=dict(ref=sc[ref_dir]['pool2'], dev=sc[dev_dir]['pool2']),
                      unocc_macro_mae_pool=dict(ref=sc[ref_dir]['pool'], dev=sc[dev_dir]['pool'])),
               all_frames=dict(head_absdiff_max=round(float(dh.max()), 5), head_absdiff_p99=round(float(np.percentile(dh, 99)), 5),
                               pool_absdiff_max=round(float(pool_d.max()), 5), pool_absdiff_median=round(float(np.median(pool_d)), 6)))
    whole = len(fr) == len(R) == len(D)
    # bar v1 (registered 2026-10-23 before any GPU eval): fixed 0.01 in (a), full-set macro in (c)
    out['pass_v1'] = dict(a=bool(smoke) and out['a']['head_absdiff_max'] <= 0.01, b=not bad,
                          c=full and abs(sc[dev_dir]['pool2'] - sc[ref_dir]['pool2']) <= 0.005)
    out['PASS_v1'] = all(out['pass_v1'].values()) and whole
    # (a) and (c) without the frames (b) exempts (a CPU pool within --edge of x.5): one rounding flip among the 36
    # unoccluded 5-stack frames moves the macro by 0.0093, so v1's (c) cannot absorb a flip that (b) allows.
    keep = [f for f in fr if f not in edges]
    ks = [i for i, f in enumerate(fr) if i in smoke and f not in edges]
    pc = {}
    for d in (ref_dir, dev_dir):
        P = PC.dev(f'{d}/rows.csv')
        pc[d] = PC.score({f: P[f] for f in keep})['macro']['unocc']['mae'] if full else None
    out['excl_edge'] = dict(n=len(keep), a_head_absdiff_max=round(float(dh[ks].max()), 5) if ks else None,
                            c_unocc_macro_mae_pool2=dict(ref=pc[ref_dir], dev=pc[dev_dir]))
    # bar v2 (registered by the lead before any metal-2.8 number was seen):
    #  (a) per smoke frame and head: |de| <= max(0.01, |e_cpu_alt - e_cpu_ref| + 0.001), where CPU_ALT is the same CPU at the
    #      other thread setting (default vs 4 threads; --cpu-alt); without --cpu-alt the CPU's own noise counts as 0
    #  (b) unchanged
    #  (c) excluding the (b) edge frames: |macro_dev - macro_ref| <= 0.005; on all frames: macro_dev - macro_ref <= 0.005
    if a.cpu_alt:
        A = {r['frame']: r for r in map(json.loads, open(f'{a.cpu_alt}/rows.jsonl'))}
        noise = np.array([[abs(x['e'] - y['e']) for x, y in zip(A[f]['heads'], R[f]['heads'])] for f in fr])
    else:
        noise = np.zeros_like(dh)
    tol = np.maximum(0.01, noise + 0.001)
    a2 = [dict(frame=fr[i], head=R[fr[i]]['heads'][j]['head'], d=round(float(dh[i, j]), 5), tol=round(float(tol[i, j]), 5))
          for i in smoke for j in range(dh.shape[1]) if dh[i, j] > 0.01]
    out['v2'] = dict(cpu_alt=a.cpu_alt or None, a_over_0p01=a2,
                     c_full_dev_minus_ref=round(sc[dev_dir]['pool2'] - sc[ref_dir]['pool2'], 4) if full else None)
    out['pass_v2'] = dict(a=bool(smoke) and bool((dh[smoke] <= tol[smoke]).all()), b=not bad,
                          c_excl_edge=full and abs(pc[dev_dir] - pc[ref_dir]) <= 0.005,
                          c_full=full and sc[dev_dir]['pool2'] - sc[ref_dir]['pool2'] <= 0.005 + 1e-9)
    out['PASS_v2'] = all(out['pass_v2'].values()) and whole
    if full:                                    # always: each run against the Mayo tables directly
        M = PC.mayo()
        for d in (ref_dir, dev_dir):
            P = PC.dev(f'{d}/rows.csv')
            fm = sorted(set(M) & set(P))
            same = sum(np.round(P[f]['pool']) == np.round(M[f]['pool']) for f in fm)
            out.setdefault('vs_mayo', {})['ref' if d == ref_dir else 'dev'] = dict(
                rounded=f'{same}/{len(fm)}', unocc_macro=PC.score({f: P[f] for f in fm})['macro']['unocc']['mae'],
                mayo_unocc_macro=PC.score({f: M[f] for f in fm})['macro']['unocc']['mae'])
    print(json.dumps(out, indent=1))


def _top_sampler(pid, stop, out, interval=2):
    """`top -l 2 -s interval -pid pid -stats pid,cpu,power` in a loop until stop is set; the second sample of each call
    (CPU % and energy impact averaged over `interval` s) goes to out as (cpu_pct, energy_impact)."""
    import re
    import subprocess
    row = re.compile(rf'^\s*{pid}\s+([\d.]+)\s+([\d.]+)\s*$')
    while not stop.is_set():
        p = subprocess.run(['top', '-l', '2', '-s', str(interval), '-pid', str(pid), '-stats', 'pid,cpu,power'],
                           capture_output=True, text=True)
        rows = [m.groups() for m in map(row.match, p.stdout.splitlines()) if m]
        if len(rows) >= 2 and not stop.is_set():
            out.append(tuple(float(v) for v in rows[-1]))


def cmd_bench(a):
    """Per-update timing on the first --n real_v2 frames (exact masks, decoded beforehand) after one warm-up count, on
    --device, plus CPU % / energy impact (top, this process) and Apple GPU utilisation (resmon / ioreg, whole machine).
    Only numbers from a quiet machine belong in a table."""
    import threading
    import numpy as np
    import torch
    import resmon
    LC, _ = macshim.install(a.device)
    if a.threads:
        torch.set_num_threads(a.threads)
    t0 = time.perf_counter()
    lc = LC.LiveCounter(device=a.device)
    load_s = time.perf_counter() - t0
    L = [json.loads(l) for l in open(f'{macshim.DATA}/labels.jsonl')]
    frames = [frame_and_mask(f)[:2] for f in sorted(r['frame'] for r in L if r['subset_v2'])[:a.n]]
    t0 = time.perf_counter()
    lc.count(frames[0][0], [frames[0][1]])    # warm-up: on the GPU the first call compiles its kernels
    warm_s = time.perf_counter() - t0
    masker = None
    if a.masks:                                 # the live default mask model (seg7_432, ORT CPU EP), timed before each count
        import live_masks as LM
        masker = LM.RfdetrMasker(threads=a.mask_threads)
        masker(frames[0][0])
    mon = resmon.ResourceMonitor(pid=os.getpid(), interval=1.0).start()
    stop, top = threading.Event(), []
    th = threading.Thread(target=_top_sampler, args=(os.getpid(), stop, top), daemon=True)
    th.start()
    T, pools, heads_e = [], [], []
    t0 = time.perf_counter()
    for bgr, m in frames:
        tm = time.perf_counter()
        if masker is not None:
            masker(bgr)
        tm = time.perf_counter() - tm
        r = lc.count(bgr, [m])
        T.append(dict(r['t'], **({'masks': tm} if masker is not None else {})))
        pools.append(round(r['stacks'][0]['pool'], 4))
        heads_e.append([round(h['e'], 5) for h in r['stacks'][0]['heads']])
    wall = time.perf_counter() - t0
    stop.set()
    rs = mon.stop()
    th.join(timeout=10)
    med = {k: round(float(np.median([t[k] for t in T])), 3) for k in T[0]}
    out = dict(device=lc.load_report['device'], heads_device=lc.load_report.get('heads_device', lc.load_report['device']),
               torch=torch.__version__, threads=torch.get_num_threads(), n=len(T), load_s=round(load_s, 1),
               warm_up_s=round(warm_s, 1), wall_s_per_update=round(wall / len(T), 3), median_s=med,
               p95_total_s=round(float(np.percentile([t['total'] for t in T], 95)), 3), pools=pools, heads_e=heads_e,
               frames=[f for f in sorted(r['frame'] for r in L if r['subset_v2'])[:a.n]],
               top=dict(n=len(top), cpu_pct_mean=round(float(np.mean([c for c, _ in top])), 1) if top else None,
                        energy_impact_mean=round(float(np.mean([e for _, e in top])), 1) if top else None),
               resmon={k: rs[k] for k in ('proc_cpu_pct', 'sys_cpu_pct', 'gpu_util_pct', 'gpu_mem_gb', 'proc_rss_gb') if k in rs})
    print(json.dumps(out, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(out, open(a.out, 'w'), indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cmd', choices=['fallbacks', 'split', 'modules', 'heads', 'compare', 'bench'])
    ap.add_argument('runs', nargs='*', help='compare: REF_DIR DEV_DIR (two qq eval --out folders)')
    ap.add_argument('--device', default='cpu', help='bench: cpu | metal')
    ap.add_argument('--n', type=int, default=10, help='bench: frames timed (after one warm-up count)')
    ap.add_argument('--threads', type=int, default=0, help='bench: torch.set_num_threads (0 = leave as is; the GUI uses 6)')
    ap.add_argument('--out', default='', help='bench: write the result JSON here')
    ap.add_argument('--masks', action='store_true', help='bench: also time the seg7_432 RF-DETR masker (CPU EP) per frame')
    ap.add_argument('--mask-threads', type=int, default=4, help='bench: ORT threads for --masks (RfdetrMasker default 4)')
    ap.add_argument('--smoke', default='0492,0493,0494')
    ap.add_argument('--edge', type=float, default=0.02, help='compare: a CPU pool this close to x.5 may round either way')
    ap.add_argument('--cpu-alt', default='', help="compare (bar v2): the reference CPU's eval at the other thread setting")
    ap.add_argument('--frame', default='0492')
    ap.add_argument('--frames', default='0492')
    ap.add_argument('--top', type=int, default=25)
    ap.add_argument('--depth', type=int, default=2)
    ap.add_argument('--skip', default='')
    a = ap.parse_args()
    {'fallbacks': cmd_fallbacks, 'split': cmd_split, 'modules': cmd_modules, 'heads': cmd_heads, 'compare': cmd_compare,
     'bench': cmd_bench}[a.cmd](a)


if __name__ == '__main__':
    main()
