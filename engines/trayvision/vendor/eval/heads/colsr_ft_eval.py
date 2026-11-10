"""colsr_ft_eval.py - score the CoLSR multi-phrase fine-tune (H28) against the lm_v4 YOLO rows on the SAME val crops (2026-10-28).

Three modes, all writing under heads/results/colsr_ft_2026-10-28/:
  colsr  CoLSR detections (released weights, optionally + a delta_eNN.pth from colsr_train_rocm.py strip). Run with the APP's python
         (transformers 4.39.1, the repo's pins) - the CoLSR repo is imported read-only from the app bundle, bytecode writing off:
           PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 nice -n 15 \
             /Applications/HolomedStackCounter.app/Contents/Resources/python/bin/python3 colsr_ft_eval.py colsr --set <colsr_ft_set> \
             --tag ft_e29 --delta <delta_e29.pth> [--device mps|cpu] [--splits val,train] [--limit N]
         Two prompt modes per crop: 'single' = one phrase per forward (exactly how the app prompts CoLSR), 'joint' = all five phrases in
         one caption (how the fine-tune trained). Per query and phrase, score = max sigmoid logit over the phrase's tokens (the token
         positions come from the model's own tokenisation). No NMS (the app runs none). Top 300 queries per class kept.
         On MPS the app's BiMultiHeadAttention fix (mac/metal.py patch_colsr_mps) is applied, as the app does.
  yolo   the same crops through an ultralytics detector (system python3): --weights best.pt --tag yolo_lm_v4 [--imgsz 1024]
         conf 0.001, max_det 1000. Class names are matched by name; legacy 'shank_profile' (lm_v3) is read as hinge, per the
         lm_v4 convention.
  score  every dets file -> scores.md / scores.csv:
         (1) AP50 per class on bench (the 6 live_* crops) and lightbox (the 46 C0022_* crops), pycocotools, IoU 0.5, maxDets 1000,
             area 'all'; mean over the classes with ground truth in that subset;
         (2) count per crop for tip and hinge (also boxlock / ring_metal / ring_hole): exact % / +-1 % / MAE / bias, at a FIXED
             threshold (YOLO conf 0.25 as the lm_v3 brief; CoLSR 0.23 = its box_threshold) and at a per-class threshold chosen on
             the TRAIN crops (sweep 0.05-0.60, min count MAE) when train dets exist; plus centre-tolerance precision / recall
             (a detection is a hit if its centre lies in a not-yet-matched ground-truth box, greedy by score);
         (3) retention: ring_metal 'single' (= the app's prompt) vs zero-shot.
         (4) cAP = centre-in-box AP per class (a detection is a hit if its centre lies in an unmatched ground-truth box of its crop;
             all-point interpolated). THE fair CoLSR number: CoLSR's box loss is L1 on the box CENTRE only (groundingdino.py
             loss_boxes: l1(src[:, :2], tgt[:, :2]); w/h are logged as loss_hw under no_grad) and giou_loss_coef = 0, so its box
             sizes are never trained and IoU-based AP50 under-reads it. Compare CoLSR vs YOLO on cAP + count P/R.
  --out-name picks the results folder (one per set: the lm_v4 and lm_v4b val splits differ).
Ground truth = val_coco.json / train.jsonl from build_colsr_odvg.py (the lm_v4 boxes, 5 classes)."""
import argparse, contextlib, glob, io, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'results', 'colsr_ft_2026-10-28')
APP = '/Applications/HolomedStackCounter.app/Contents/Resources/app'
REPO = os.path.join(APP, 'colsr', 'CoLSR')
SUPPORT = os.path.expanduser('~/Library/Application Support/HolomedStackCounter/colsr')
RELEASED = os.path.join(SUPPORT, 'weights', 'colsr_released_model_only.pth')
BERT = os.path.join(SUPPORT, 'CoLSR', 'checkpoints', 'bert-base-uncased')
CLASSES = ['ring_metal', 'ring_hole', 'boxlock', 'tip', 'hinge']
ALIAS = {'shank_profile': 'hinge'}
TOPK = 300


def subset(fn):
    return 'bench' if os.path.basename(fn).startswith('live') else 'lightbox'


def load_set(set_dir):
    lm = json.load(open(f'{set_dir}/label_map.json'))
    phrases = [lm[str(i)] for i in range(len(lm))]
    gt = {'val': {}, 'train': {}}
    vc = json.load(open(f'{set_dir}/val_coco.json'))
    fn = {im['id']: im['file_name'] for im in vc['images']}
    for im in vc['images']:
        gt['val'][im['file_name']] = []
    for a in vc['annotations']:
        x, y, w, h = a['bbox']
        gt['val'][fn[a['image_id']]].append((a['category_id'], x, y, x + w, y + h))
    for l in open(f'{set_dir}/train.jsonl'):
        r = json.loads(l)
        gt['train'][r['filename']] = [(o['label'], *o['bbox']) for o in r['detection']['instances']]
    return phrases, gt


def dets_path(tag, mode, split):
    return os.path.join(OUT, 'dets', f'{tag}__{mode}__{split}.json')


# ---------------------------------------------------------------- colsr
def colsr(a):
    sys.dont_write_bytecode = True                      # never write __pycache__ into the app bundle
    sys.path.insert(0, REPO); sys.path.insert(0, os.path.join(APP, 'mac'))
    cwd = os.getcwd(); os.chdir(REPO)
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    from PIL import Image
    from main import build_model_main, get_args_parser
    os.environ.pop('CUDA_LAUNCH_BLOCKING', None)
    import datasets.transforms as T
    import util.misc as utils
    from util.misc import nested_tensor_from_tensor_list
    from util.slconfig import SLConfig
    from groundingdino.util.utils import clean_state_dict
    os.chdir(cwd)
    p = argparse.ArgumentParser(parents=[get_args_parser()])
    args = p.parse_args(['-c', os.path.join(REPO, 'config', 'cfg_surgcount_vit_b.py'), '--datasets', os.path.join(REPO, 'config', 'datasets_surgcount.json'),
                         '--pretrain_model_path', RELEASED, '--options', f'text_encoder_type={BERT}', '--eval', '--output_dir', OUT])
    utils.setup_distributed(args)
    cfg = SLConfig.fromfile(args.config_file); cfg.merge_from_dict(args.options)
    for k, v in cfg._cfg_dict.to_dict().items():
        setattr(args, k, v)
    args.debug = False; args.device = 'cpu'
    model, _crit, _post = build_model_main(args)
    state = clean_state_dict(torch.load(RELEASED, map_location='cpu')['model'])
    if a.delta:
        d = torch.load(a.delta, map_location='cpu', weights_only=False)
        state.update(clean_state_dict(d['model']))
        print(f"delta {a.delta}: epoch {d.get('epoch')} tensors {len(d['model'])} frozen_changed {len(d.get('frozen_changed', []))}")
    res = model.load_state_dict(state, strict=False)
    print(f'load: missing {len(res.missing_keys)} unexpected {len(res.unexpected_keys)}')
    model.eval()
    dev = torch.device('cpu')
    if a.device == 'mps' and torch.backends.mps.is_available():
        import metal
        dev = torch.device('mps'); model.to(dev); metal.patch_colsr_mps(model)
    tf = T.Compose([T.RandomResize([max(args.data_aug_scales)], max_size=args.data_aug_max_size), T.ToTensor(),
                    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    phrases, gt = load_set(a.set)
    tok = model.tokenizer

    def spans(caption, plist):
        enc = tok(caption, return_offsets_mapping=True)
        out, pos = [], 0
        for ph in plist:
            s = caption.index(ph, pos); e = s + len(ph); pos = e
            out.append([j for j, (o0, o1) in enumerate(enc['offset_mapping']) if o1 > o0 and o0 >= s and o1 <= e])
        return enc['input_ids'], out

    captions = {'single': [(ph + ' .', [i]) for i, ph in enumerate(phrases)], 'joint': [(' . '.join(phrases) + ' .', list(range(len(phrases))))]}
    for split in a.splits.split(','):
        files = sorted(gt[split])[:a.limit or None]
        for mode in a.modes.split(','):
            outp = dets_path(a.tag, mode, split); os.makedirs(os.path.dirname(outp), exist_ok=True)
            D, t0 = seed(a, mode, split, files), time.time()
            todo = [f for f in files if f not in D]
            print(f'{a.tag} {mode} {split}: {len(D)} crops reused (md5-identical, --seed-from), {len(todo)} to run', flush=True)
            for n, f in enumerate(todo):
                img = Image.open(f'{a.set}/images/{split}/{f}').convert('RGB'); W, H = img.size
                x, _ = tf(img, None)
                samples = nested_tensor_from_tensor_list([x]).to(dev)
                rows = []
                for cap, cls in captions[mode]:
                    with torch.no_grad():
                        o = model(samples, [torch.tensor([]).to(dev)], [torch.tensor([0]).to(dev)], captions=[cap])
                    ids, sp = spans(cap, [phrases[c] for c in cls])
                    assert list(o['token']['input_ids'][0][:len(ids)].tolist()) == ids, 'model tokenisation differs from ours'
                    lg = o['pred_logits'].sigmoid()[0].float().cpu(); bx = o['pred_boxes'][0].float().cpu()
                    xyxy = torch.stack([(bx[:, 0] - bx[:, 2] / 2) * W, (bx[:, 1] - bx[:, 3] / 2) * H,
                                        (bx[:, 0] + bx[:, 2] / 2) * W, (bx[:, 1] + bx[:, 3] / 2) * H], 1)
                    for c, toks in zip(cls, sp):
                        s = lg[:, toks].max(1).values
                        top = torch.argsort(s, descending=True)[:TOPK]
                        rows += [[c, *[round(float(v), 1) for v in xyxy[q]], round(float(s[q]), 5)] for q in top]
                D[f] = rows
                if n % 10 == 0:
                    print(f'{a.tag} {mode} {split} {n + 1}/{len(todo)} {(time.time() - t0) / (n + 1):.2f} s/crop', flush=True)
            json.dump(dict(tag=a.tag, mode=mode, split=split, delta=a.delta, device=str(dev), dets=D), open(outp, 'w'))
            print(f'wrote {outp} ({len(D)} crops, {(time.time() - t0) / max(1, len(D)):.2f} s/crop)')


def seed(a, mode, split, files):
    """--seed-from NAME --seed-set DIR: reuse detections of the same tag/mode/split from results/NAME for crops whose image bytes are
    identical (md5) in DIR and in --set. Same weights + same pixels = same forward, so only new crops are run."""
    if not (a.seed_from and a.seed_set):
        return {}
    import hashlib
    p = os.path.join(HERE, 'results', a.seed_from, 'dets', f'{a.tag}__{mode}__{split}.json')
    if not os.path.exists(p):
        return {}
    old = json.load(open(p))
    if (old.get('delta') or '') != (a.delta or ''):
        return {}
    md5 = lambda q: hashlib.md5(open(q, 'rb').read()).hexdigest()  # noqa: E731
    out = {}
    for f in files:
        q0, q1 = os.path.join(a.seed_set, 'images', split, f), os.path.join(a.set, 'images', split, f)
        if f in old['dets'] and os.path.exists(q0) and md5(q0) == md5(q1):
            out[f] = old['dets'][f]
    return out


# ---------------------------------------------------------------- yolo
def yolo(a):
    from ultralytics import YOLO
    m = YOLO(a.weights)
    cmap = {k: CLASSES.index(ALIAS.get(v, v)) for k, v in m.names.items() if ALIAS.get(v, v) in CLASSES}
    print(f'{a.weights}: names {m.names} -> {cmap}')
    _, gt = load_set(a.set)
    for split in a.splits.split(','):
        files = sorted(gt[split])[:a.limit or None]
        D = {}
        for f in files:
            r = m.predict(f'{a.set}/images/{split}/{f}', imgsz=a.imgsz, conf=0.001, max_det=1000, verbose=False, device=a.device)[0]
            b = r.boxes
            D[f] = [[cmap[int(c)], *[round(float(v), 1) for v in xy], round(float(s), 5)]
                    for xy, s, c in zip(b.xyxy.cpu().numpy(), b.conf.cpu().numpy(), b.cls.cpu().numpy()) if int(c) in cmap]
        outp = dets_path(a.tag, 'yolo', split); os.makedirs(os.path.dirname(outp), exist_ok=True)
        json.dump(dict(tag=a.tag, mode='yolo', split=split, weights=a.weights, imgsz=a.imgsz, dets=D), open(outp, 'w'))
        print(f'wrote {outp} ({len(D)} crops)')


# ---------------------------------------------------------------- score
def ap50(gt, dets, files, c):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids = {f: i + 1 for i, f in enumerate(files)}
    anns = [dict(id=k + 1, image_id=ids[f], category_id=c, bbox=[x1, y1, x2 - x1, y2 - y1], area=(x2 - x1) * (y2 - y1), iscrowd=0)
            for f in files for k, (cc, x1, y1, x2, y2) in enumerate(gt[f]) if cc == c]
    if not anns:
        return float('nan')
    for k, an in enumerate(anns):
        an['id'] = k + 1
    G = COCO(); G.dataset = dict(images=[dict(id=i) for i in ids.values()], annotations=anns, categories=[dict(id=c)])
    with contextlib.redirect_stdout(io.StringIO()):
        G.createIndex()
        dl = [dict(image_id=ids[f], category_id=c, bbox=[x1, y1, x2 - x1, y2 - y1], score=s) for f in files for (cc, x1, y1, x2, y2, s) in dets.get(f, []) if cc == c]
        if not dl:
            return 0.0
        Dt = G.loadRes(dl)
        E = COCOeval(G, Dt, 'bbox'); E.params.iouThrs = np.array([0.5]); E.params.maxDets = [1000]
        E.params.areaRng = [[0, 1e10]]; E.params.areaRngLbl = ['all']; E.params.catIds = [c]
        E.evaluate(); E.accumulate()
    p = E.eval['precision'][0, :, 0, 0, 0]
    return float(p[p > -1].mean()) if (p > -1).any() else 0.0


def cap(gt, dets, files, c):
    """centre-in-box AP: detections of class c over all crops, by score; a hit = centre inside an unmatched GT box of that crop
    (nearest GT centre if several). All-point interpolated AP (VOC 2010+)."""
    G = {f: [g for g in gt[f] if g[0] == c] for f in files}
    npos = sum(len(v) for v in G.values())
    if not npos:
        return float('nan')
    D = sorted(((d[5], f, d) for f in files for d in dets.get(f, []) if d[0] == c), key=lambda x: -x[0])
    used = {f: [False] * len(G[f]) for f in files}
    tp = np.zeros(len(D)); fp = np.zeros(len(D))
    for i, (_, f, d) in enumerate(D):
        cx, cy = (d[1] + d[3]) / 2, (d[2] + d[4]) / 2
        best, bd = -1, 1e18
        for k, g in enumerate(G[f]):
            if not used[f][k] and g[1] <= cx <= g[3] and g[2] <= cy <= g[4]:
                dd = (cx - (g[1] + g[3]) / 2) ** 2 + (cy - (g[2] + g[4]) / 2) ** 2
                if dd < bd:
                    best, bd = k, dd
        if best >= 0:
            used[f][best] = True; tp[i] = 1
        else:
            fp[i] = 1
    if not len(D):
        return 0.0
    tpc, fpc = np.cumsum(tp), np.cumsum(fp)
    rec = tpc / npos; prec = tpc / np.maximum(tpc + fpc, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def counts(gt, dets, files, c, thr):
    pred = np.array([sum(1 for d in dets.get(f, []) if d[0] == c and d[5] >= thr) for f in files], float)
    true = np.array([sum(1 for g in gt[f] if g[0] == c) for f in files], float)
    tp = npred = ntrue = 0
    for f in files:
        G = [g for g in gt[f] if g[0] == c]; used = [False] * len(G)
        P = sorted([d for d in dets.get(f, []) if d[0] == c and d[5] >= thr], key=lambda d: -d[5])
        for d in P:
            cx, cy = (d[1] + d[3]) / 2, (d[2] + d[4]) / 2
            for k, g in enumerate(G):
                if not used[k] and g[1] <= cx <= g[3] and g[2] <= cy <= g[4]:
                    used[k] = True; tp += 1; break
        npred += len(P); ntrue += len(G)
    e = pred - true
    return dict(exact=np.mean(e == 0) * 100, pm1=np.mean(np.abs(e) <= 1) * 100, mae=np.mean(np.abs(e)), bias=np.mean(e),
                P=tp / npred if npred else float('nan'), R=tp / ntrue if ntrue else float('nan'))


def pick_thr(gt, dets, files, c):
    grid = np.round(np.arange(0.05, 0.605, 0.01), 2)
    m = [counts(gt, dets, files, c, t)['mae'] for t in grid]
    return float(grid[int(np.argmin(m))])


def score(a):
    _, gt = load_set(a.set)
    runs = {}
    for p in sorted(glob.glob(os.path.join(OUT, 'dets', '*__val.json'))):
        r = json.load(open(p)); tp = p.replace('__val.json', '__train.json')
        runs[(r['tag'], r['mode'])] = (r['dets'], json.load(open(tp))['dets'] if os.path.exists(tp) else None)
    vf = sorted(gt['val']); subs = {s: [f for f in vf if subset(f) == s] for s in ('bench', 'lightbox')}
    L = [f'# CoLSR fine-tune (H28) vs YOLO on the val crops of {os.path.basename(a.set)}', '',
         f"bench = {len(subs['bench'])} live_* crops, lightbox = {len(subs['lightbox'])} C0022_* crops. "
         'AP50: pycocotools, IoU 0.5, maxDets 1000. Counts per crop at a fixed threshold (YOLO 0.25, CoLSR 0.23) and at a per-class threshold '
         'picked on the TRAIN crops (min count MAE); P/R = centre-in-box matching.', '',
         *(['**VOID: every LIGHTBOX hinge cell** (and the lightbox mean that includes it): in lm_v4_set the lightbox legacy frames carry the old '
            'shank-line box as hinge (mapping error, master chat 2026-10-28). Bench hinge is correct. Superseded by the lm_v4b set.', ''] if a.void_lightbox_hinge else []),
         '**Read CoLSR on cAP (section 2) and count P/R, not on AP50**: CoLSR trains box CENTRES only (L1 on cx,cy; GIoU weight 0), so its box '
         'sizes are untrained and IoU-based AP50 under-reads it. YOLO is scored both ways.', '', '## 1. AP50 per class (IoU 0.5)', '',
         '| run | mode | ' + ' | '.join(f'bench {c}' for c in CLASSES) + ' | bench mean | ' + ' | '.join(f'lightbox {c}' for c in CLASSES) + ' | lightbox mean |',
         '|---' * (2 * len(CLASSES) + 4) + '|']
    csv_rows = []
    def cover(dv):  # a partial run (--limit) is scored on the crops it covered only
        return {s: [f for f in subs[s] if f in dv] for s in subs}
    for (tag, mode), (dv, dt) in runs.items():
        cells = []
        for s in ('bench', 'lightbox'):
            v = [ap50(gt['val'], dv, cover(dv)[s], c) for c in range(len(CLASSES))]
            cells += [f'{x:.3f}' if x == x else '—' for x in v] + [f'**{np.nanmean(v):.3f}**' if not all(x != x for x in v) else '—']
            csv_rows += [dict(run=tag, mode=mode, subset=s, metric='AP50', cls=CLASSES[c], value=v[c]) for c in range(len(CLASSES))]
        files = [f for f in vf if f in dv]
        L.append(f'| {tag} | {mode} | ' + ' | '.join(cells) + ' |' + ('' if len(files) == len(vf) else f' ({len(files)}/{len(vf)} crops)'))
    L += ['', '## 2. cAP per class (centre-in-box AP: the CoLSR-fair metric)', '',
          '| run | mode | ' + ' | '.join(f'bench {c}' for c in CLASSES) + ' | bench mean | ' + ' | '.join(f'lightbox {c}' for c in CLASSES) + ' | lightbox mean |',
          '|---' * (2 * len(CLASSES) + 4) + '|']
    for (tag, mode), (dv, dt) in runs.items():
        cells = []
        for s in ('bench', 'lightbox'):
            v = [cap(gt['val'], dv, cover(dv)[s], c) for c in range(len(CLASSES))]
            cells += [f'{x:.3f}' if x == x else '—' for x in v] + [f'**{np.nanmean(v):.3f}**' if not all(x != x for x in v) else '—']
            csv_rows += [dict(run=tag, mode=mode, subset=s, metric='cAP', cls=CLASSES[c], value=v[c]) for c in range(len(CLASSES))]
        L.append(f'| {tag} | {mode} | ' + ' | '.join(cells) + ' |')
    L += ['', '## 3. Count per crop (exact % / ±1 % / MAE / bias; P / R)', '',
          '| run | mode | class | thr | bench | bench P/R | lightbox | lightbox P/R |', '|---|---|---|---|---|---|---|---|']
    for (tag, mode), (dv, dt) in runs.items():
        for c in (3, 4, 2, 0, 1):
            fixed = 0.25 if mode == 'yolo' else 0.23
            thrs = [('fixed', fixed)] + ([('train', pick_thr(gt['train'], dt, sorted(dt), c))] if dt else [])
            for how, t in thrs:
                row = f'| {tag} | {mode} | {CLASSES[c]} | {how} {t:.2f} |'
                for s in ('bench', 'lightbox'):
                    if not cover(dv)[s]:
                        row += ' — | — |'; continue
                    k = counts(gt['val'], dv, cover(dv)[s], c, t)
                    row += f" {k['exact']:.0f}/{k['pm1']:.0f}/{k['mae']:.2f}/{k['bias']:+.2f} | {k['P']:.2f}/{k['R']:.2f} |"
                    csv_rows += [dict(run=tag, mode=mode, subset=s, metric=f'count_{how}', cls=CLASSES[c], value=k['mae'], thr=t, **k)]
                L.append(row)
    z = runs.get(('zeroshot', 'single'))
    if z:
        L += ['', '## 4. Retention: ring_metal with the app prompt (single) vs zero-shot (AP50 and cAP)', '']
        for (tag, mode), (dv, _) in runs.items():
            if mode == 'single' and tag != 'zeroshot':
                both = {s: [f for f in subs[s] if f in dv and f in z[0]] for s in subs}
                L.append(f'- {tag}: ' + ', '.join(f'{s} AP50 {ap50(gt["val"], dv, both[s], 0):.3f} (zero-shot {ap50(gt["val"], z[0], both[s], 0):.3f}), '
                                                  f'cAP {cap(gt["val"], dv, both[s], 0):.3f} (zero-shot {cap(gt["val"], z[0], both[s], 0):.3f})'
                                                  for s in subs if both[s]))
    os.makedirs(OUT, exist_ok=True)
    open(os.path.join(OUT, 'scores.md'), 'w').write('\n'.join(L) + '\n')
    import csv
    keys = sorted({k for r in csv_rows for k in r})
    with open(os.path.join(OUT, 'scores.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(csv_rows)
    print('\n'.join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('colsr', 'yolo', 'score'))
    ap.add_argument('--set', required=True, help='colsr_ft_set folder from build_colsr_odvg.py')
    ap.add_argument('--tag', default='zeroshot'); ap.add_argument('--delta', default='')
    ap.add_argument('--weights', default=''); ap.add_argument('--imgsz', type=int, default=1024)
    ap.add_argument('--device', default='cpu'); ap.add_argument('--splits', default='val,train')
    ap.add_argument('--modes', default='single,joint'); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out-name', default='colsr_ft_2026-10-28', help='results folder under heads/results/ (one per set)')
    ap.add_argument('--void-lightbox-hinge', action='store_true', help='lm_v4_set only: mark the mis-mapped lightbox hinge cells void')
    ap.add_argument('--seed-from', default='', help='colsr mode: results folder whose dets to reuse for md5-identical crops')
    ap.add_argument('--seed-set', default='', help='colsr mode: the set folder those dets were computed on')
    a = ap.parse_args()
    a.set = os.path.abspath(a.set); a.seed_set = os.path.abspath(a.seed_set) if a.seed_set else ""
    global OUT
    OUT = os.path.join(HERE, 'results', a.out_name)
    {'colsr': colsr, 'yolo': yolo, 'score': score}[a.mode](a)


if __name__ == '__main__':
    main()
