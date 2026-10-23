#!/usr/bin/env python3
"""Serve a top_model_serving ONNX through the existing live path (live_feed.py -> live_masks.RfdetrMasker -> rfdetr_post ->
stack_components) WITHOUT editing those files. Stdlib only, Python 3.8+ (the Orin's system python).

  python3 serve_live.py --model t1s_all -- <live_feed.py args>             # run live_feed.main() with that model
  python3 serve_live.py --model t1s_all --selftest img1.png [img2.png ...]  # masker + grouping on images, prints a summary

What it does, in order:
  1. reads registry.json (next to this file, or --registry), takes the entry --model (kind 'onnx' only);
     the ONNX path is relative to the registry, or --onnx-dir DIR/<path> (e.g. a device copy under ~/models/top_model_serving);
  2. checks the file's sha256 against the registry (skip with --no-verify);
  3. sets HOLOMED_RES=<res> and HOLOMED_CLASSES=instrument BEFORE rfdetr_post is imported (it reads them at import);
  4. imports live_masks from --code (default: $HOLOMED_CODE, else ../quinn_quentin_pool_v1/code) and sets
     RfdetrMasker's defaults to (onnx, threads, tau), so live_feed's bare `LM.RfdetrMasker()` builds this model at conf = tau;
  5. adds `--classes instrument` to the live_feed args unless given (live_feed groups only the listed class names; with the
     old 7-name default a 1-class model would produce no stacks).
"""
import hashlib, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def opt(argv, name, default=None):
    if name in argv:
        i = argv.index(name)
        v = argv[i + 1]
        del argv[i:i + 2]
        return v
    return default


def main():
    argv = sys.argv[1:]
    rest = []
    if '--' in argv:
        i = argv.index('--')
        argv, rest = argv[:i], argv[i + 1:]
    selftest = None
    if '--selftest' in argv:
        i = argv.index('--selftest')
        selftest, argv = argv[i + 1:], argv[:i]
    mid = opt(argv, '--model')
    reg_path = opt(argv, '--registry', os.path.join(HERE, 'registry.json'))
    code = opt(argv, '--code', os.environ.get('HOLOMED_CODE') or os.path.join(HERE, '..', 'quinn_quentin_pool_v1', 'code'))
    onnx_dir = opt(argv, '--onnx-dir')
    threads = int(opt(argv, '--threads', '4'))
    tau_over = opt(argv, '--tau')
    verify = '--no-verify' not in argv
    if not mid:
        sys.exit('usage: serve_live.py --model ID [--registry R] [--code DIR] [--onnx-dir DIR] [--threads N] [--tau T] [--no-verify] '
                 '(-- live_feed args | --selftest images...)')
    raw = json.load(open(reg_path))
    rows = raw.get('models', raw) if isinstance(raw, dict) else raw
    e = next((r for r in rows if r['id'] == mid), None)
    if e is None:
        sys.exit('model %s not in %s (have: %s)' % (mid, reg_path, ', '.join(r['id'] for r in rows)))
    if e.get('kind', 'onnx') != 'onnx' or not e.get('path'):
        sys.exit('model %s is kind %r: not a single ONNX (Z1 needs its own pipeline, see README)' % (mid, e.get('kind')))
    path = os.path.join(onnx_dir, e['path']) if onnx_dir else os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(reg_path)), e['path']))
    if not os.path.isfile(path):
        sys.exit('ONNX missing: ' + path)
    if verify and e.get('sha256'):
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for b in iter(lambda: f.read(1 << 20), b''):
                h.update(b)
        if h.hexdigest() != e['sha256']:
            sys.exit('sha256 mismatch for %s: %s != registry %s' % (path, h.hexdigest(), e['sha256']))
    tau = float(tau_over) if tau_over else float(e['tau'])
    classes, group = list(e['classes']), list(e.get('group') or e['classes'])
    if list(e.get('cls_cols') or range(len(classes))) != list(range(len(classes))):
        sys.exit('registry cls_cols %r: rfdetr_post only supports classes in columns 0..n-1 with the background last' % e.get('cls_cols'))
    os.environ['HOLOMED_RES'] = str(int(e['res']))
    os.environ['HOLOMED_CLASSES'] = ','.join(classes)
    os.environ.setdefault('HOLOMED_NO_VPI', '1')
    sys.path.insert(0, os.path.abspath(code))
    import live_masks as LM
    LM.ONNX = path
    LM.RfdetrMasker.__init__.__defaults__ = (path, threads, tau)
    print('[serve_live] %s: %s res %d classes %s tau %.3f threads %d (code %s)' % (mid, path, e['res'], classes, tau, threads, code), flush=True)
    if selftest is not None:
        import time
        import cv2
        m = LM.RfdetrMasker()
        import rfdetr_post as RP
        assert RP.RES == int(e['res']) and RP.CLASSES == classes, (RP.RES, RP.CLASSES)
        print('[serve_live] providers %s, rfdetr_post RES %d CLASSES %s, conf %.3f' % (m.providers, RP.RES, RP.CLASSES, m.conf), flush=True)
        for p in selftest:
            bgr = cv2.imread(p, cv2.IMREAD_COLOR)
            t = time.time()
            inst, tm = m(bgr)
            comps = LM.stack_components(inst, tuple(group))
            print('[selftest] %s: %d instances (%s), %d stack components %s, %s, total %.0f ms' % (
                os.path.basename(p), len(inst), ','.join(sorted(set(d['name'] for d in inst))), len(comps),
                [int(c.sum()) for c in comps], ' '.join('%s %.0f' % (k, v * 1000) for k, v in tm.items()), (time.time() - t) * 1000), flush=True)
        return
    if '--classes' not in rest:
        rest += ['--classes', ','.join(group)]
    sys.argv = [os.path.join(code, 'live_feed.py')] + rest
    import live_feed
    live_feed.main()


if __name__ == '__main__':
    main()
