#!/usr/bin/env python
"""qq.py - run the pool v1 stack counter (Quinn x3 + Quentin-last x3) on this Mac. Launch through mac/qq (env + flags).

  qq [--device cpu|metal] eval [--limit N]       the 204 real_v2 frames with the exact SAM masks, then parity vs the
               [--masks DIR]                     Mayo tables (the Orin passed: 204/204 rounded counts, macro MAE 0.091).
                                                 --masks: DIR/<frame>.npz stack masks instead (e.g. metal_masks.py's)
  qq image IMG [--mask M ...] [--poly P ...]     count the stack(s) in one image. M = png/jpg/npz (> 0 = stack, any size);
               [--auto]                          P = "x,y x,y ..." in IMG pixels; --auto = RF-DETR stack masks (live rule)
  qq feed SOURCE [live_feed.py flags]            the Orin live loop, headless: SOURCE = video file, rtsp://..., dir:FRAMES.
                                                 Writes <out>/latest.jpg, live.jsonl (+ live.mp4 with --mp4)
  --device (before the command)                  auto = $HOLOMED_DEVICE, else cpu (the validated default); metal = CoLSR's
                                                 forward on the Apple GPU (fp32; the apps' default; parity + timings in mac/README.md)

The counter needs a stack mask: its readout is calibrated inside a tight (exact) stack mask; a loose polygon adds ~+1 on
small stacks (README "Performance"). Outputs go to deployment/out/ unless --out is given.
"""
import argparse, json, os, sys, time

# idle OpenMP threads sleep instead of spinning 200 ms after each of CoLSR's thousands of small kernels: half the CPU seconds
# per frame on the CPU, same speed, same numbers (parity re-checked: 4.506 / 4.565 / 4.624 for --limit 3 with and without,
# torch 2.2.1 and 2.8; see mac/gui/README.md "Thread budget"); the environment wins
os.environ.setdefault('KMP_BLOCKTIME', '0')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import macshim  # noqa: E402  (sets CF_* env, sys.path; patches applied in install())

CLASSES = ('forcep', 'forcep_stack', 'fork', 'retractor', 'scalpel', 'suction', 'tweezer')  # live_feed.py default


def cmd_eval(a):
    out = os.path.abspath(a.out) if a.out else ''  # before install(): colsr_infer chdirs into the CoLSR repo
    masks = os.path.abspath(a.masks) if a.masks else ''
    LC, dev = macshim.install(a.device)
    out = out or os.path.join(macshim.OUT, f'parity_{dev}' + (f'_n{a.limit}' if a.limit else ''))
    ns = argparse.Namespace(data=macshim.DATA, out=out, ckpt=macshim.CKPT, papers=macshim.PAPERS, device=dev,
                            precision='fp32', limit=a.limit, masks=masks, no_thread=False)
    Mac = LC.LiveCounter

    class EvalCounter(Mac):     # live_count.cmd_eval json-dumps each stack: drop MacCounter's viz (numpy density maps) first
        def count(self, *args, **kw):
            r = super().count(*args, **kw)
            for s in r['stacks']:
                if s:
                    s.pop('viz', None)
            return r
    LC.LiveCounter = EvalCounter
    import torch
    threads = dict(torch=torch.get_num_threads(), **{k: os.environ.get(k, '') for k in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')})
    print(f'threads: {threads}', flush=True)    # a count at a rounding edge can move with the thread count (README)
    try:
        LC.cmd_eval(ns)
    finally:
        LC.LiveCounter = Mac
    sp = os.path.join(out, 'summary.json')
    S = json.load(open(sp))
    json.dump(dict(S, threads=threads), open(sp, 'w'), indent=1)
    if a.limit:
        print(f'\n(--limit: parity_compare needs all three stacks; run without --limit for the verdict) -> {out}/rows.csv')
        return
    import parity_compare as PC
    print(f'\n== parity vs Mayo ({out}/rows.csv) ==', flush=True)
    PC.cmd_parity(f'{out}/rows.csv')


def read_mask(p, shape):
    import numpy as np, cv2
    if p.endswith('.npz'):
        z = np.load(p)
        m = z['ids'] if 'ids' in z else z[z.files[0]]
    else:
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if m is None:
            raise SystemExit(f'cannot read mask {p}')
    m = (np.asarray(m) > 0).astype(np.uint8)
    if m.shape != shape:
        m = cv2.resize(m, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return m


def poly_mask(s, shape):
    import numpy as np, cv2
    pts = np.array([[float(v) for v in xy.split(',')] for xy in s.replace(';', ' ').split()], np.float32)
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.rint(pts).astype(np.int32)], 1)
    return m


def draw(bgr, masks, stacks, title):
    import cv2
    im = bgr.copy()
    for i, (m, s) in enumerate(zip(masks, stacks)):
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if s is None or s.get('skipped'):
            cv2.drawContours(im, cs, -1, (128, 128, 128), 2)
            txt, sub = f'#{i}: not a stack', f"rings {s['rings']}" if s else 'empty mask'
        else:
            cv2.drawContours(im, cs, -1, (0, 255, 0), 3)
            txt, sub = f"#{i}: {s['count']}", f"pool {s['pool']:.2f}  heads " + ' '.join(f"{h['e']:.1f}" for h in s['heads'])
        x, y, _, _ = cv2.boundingRect(m)
        org = (max(5, x), max(60, y - 10))
        for t, o, sc in ((txt, org, 1.6), (sub, (org[0], org[1] + 40), 0.8)):
            cv2.putText(im, t, o, cv2.FONT_HERSHEY_SIMPLEX, sc, (0, 0, 0), 6, cv2.LINE_AA)
            cv2.putText(im, t, o, cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(im, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5, cv2.LINE_AA)
    cv2.putText(im, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return im


def cmd_image(a):
    import cv2
    img = os.path.abspath(a.image)
    out = os.path.abspath(a.out or os.path.join(macshim.OUT, 'image'))
    mask_paths = [os.path.abspath(p) for p in a.mask]  # before install(): colsr_infer chdirs into the CoLSR repo
    LC, dev = macshim.install(a.device)
    bgr = cv2.imread(img, cv2.IMREAD_COLOR)
    if bgr is None:
        raise SystemExit(f'cannot read {img}')
    bgr = cv2.resize(bgr, LC.SIZE, interpolation=cv2.INTER_AREA) if bgr.shape[:2] != (LC.SIZE[1], LC.SIZE[0]) else bgr
    shape = (LC.SIZE[1], LC.SIZE[0])
    masks = [read_mask(p, shape) for p in mask_paths] + [poly_mask(p, shape) for p in a.poly]
    min_rings = 0
    if a.auto:
        import live_masks as LM
        inst, _ = LM.RfdetrMasker()(bgr)
        masks += LM.stack_components(inst, CLASSES, a.min_area)
        min_rings = a.min_rings
        print(f'RF-DETR: {len(inst)} instances -> {len(masks)} components', flush=True)
    if not masks:
        raise SystemExit('no stack mask: give --mask, --poly or --auto')
    lc = LC.LiveCounter(device=dev)
    lc.count(bgr, masks[:1], min_rings)  # warm-up (the first GPU call compiles its kernels)
    r = lc.count(bgr, masks, min_rings)
    os.makedirs(out, exist_ok=True)
    stem = os.path.splitext(os.path.basename(img))[0]
    ms_total = r['t']['total'] * 1000
    cv2.imwrite(f'{out}/{stem}_count.jpg', draw(bgr, masks, r['stacks'], f'pool v1 {dev} | {ms_total:.0f} ms'))
    # viz density maps are numpy arrays: drop them from the JSON (boxes / points / roi stay)
    stacks = [dict(s, viz={k: v for k, v in s['viz'].items() if k not in ('density', 'dens_heads')}) if s and 'viz' in s else s
              for s in r['stacks']]
    json.dump(dict(image=img, device=dev, stacks=stacks, t=r['t'], info=r['info']), open(f'{out}/{stem}_count.json', 'w'),
              indent=1, default=float)
    for i, s in enumerate(r['stacks']):
        if s is None or s.get('skipped'):
            print(f'stack #{i}: not counted ({"empty mask" if s is None else "rings " + str(s["rings"])})')
        else:
            print(f"stack #{i}: count {s['count']}  (pool {s['pool']:.3f}; heads {[round(h['e'], 2) for h in s['heads']]})")
    print(f"{ms_total:.0f} ms ({', '.join(f'{k} {v * 1000:.0f}' for k, v in r['t'].items())})")
    print(f'-> {out}/{stem}_count.jpg')


def cmd_feed(a, rest):
    macshim.install(a.device)
    import live_feed as LF
    out = os.path.abspath(a.out or os.path.join(macshim.OUT, 'feed'))
    sys.argv = ['live_feed.py', '--source', a.source, '--out', out] + rest
    LF.main()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--device', default='auto', help='auto = $HOLOMED_DEVICE, else cpu (the validated default); metal = '
                    "CoLSR's forward on the Apple GPU, fp32 (mac/metal.py; falls back to cpu without a GPU); "
                    'mps = everything on MPS, no fix (debug only)')
    ap.add_argument('--profile', action='store_true', help='sample CPU / RAM / GPU every 1 s (mac/resmon.py) to '
                    'out/resources/<cmd>_<time>.csv and print mean / peak at the end')
    sp = ap.add_subparsers(dest='cmd', required=True)
    e = sp.add_parser('eval'); e.add_argument('--limit', type=int, default=0); e.add_argument('--out', default='')
    e.add_argument('--masks', default='', help='DIR of <frame>.npz stack masks (ids > 0) instead of the exact SAM masks, '
                   'e.g. metal_masks.py output; parity then compares mask sources (parity_compare.py masks)')
    i = sp.add_parser('image'); i.add_argument('image')
    i.add_argument('--mask', action='append', default=[]); i.add_argument('--poly', action='append', default=[])
    i.add_argument('--auto', action='store_true'); i.add_argument('--min-rings', type=int, default=2)
    i.add_argument('--min-area', type=int, default=4000); i.add_argument('--out', default='')
    f = sp.add_parser('feed'); f.add_argument('source'); f.add_argument('--out', default='')
    a, rest = ap.parse_known_args()
    mon = None
    if a.profile:
        import resmon
        mon = resmon.ResourceMonitor(csv_path=os.path.join(macshim.OUT, 'resources', f"{a.cmd}_{time.strftime('%Y%m%d_%H%M%S')}.csv")).start()
    try:
        run(ap, a, rest)
    finally:
        if mon:
            import resmon
            print('\n' + resmon.fmt(mon.stop()), flush=True)


def run(ap, a, rest):
    if a.cmd == 'feed':
        if a.source.startswith(('rtsp://', 'http://', 'https://', 'dir:', 'ndi')) is False:
            a.source = os.path.abspath(a.source)
        cmd_feed(a, rest)
    elif rest:
        ap.error(f'unrecognized arguments: {" ".join(rest)}')
    else:
        {'eval': cmd_eval, 'image': cmd_image}[a.cmd](a)


if __name__ == '__main__':
    main()
