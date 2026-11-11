"""h53_build_hn.py (H53, 2026-10-30) - hard-negative HINGE set for the single-class CoLSR head.

CoLSR/ODVG training wants >= 1 box per image, and anything unlabelled inside an image is a negative. So hard negatives are added as
EXTRA TRAIN CROPS WINDOWED ON THE CONFUSERS: for each confirmed false positive of the e11 hinge head on a TRAIN island, a window that
spans the full crop width and a band of the tool axis around the false positive, extended along the axis until it contains the
nearest labelled hinge and every labelled hinge it touches in full (so no true hinge is ever cut or left unlabelled; nothing is masked).

Confirmed false positive = e11 box (score >= THR) with IoU < 0.1 to every labelled hinge and its centre inside no labelled hinge, AND
  (a) OFF-BAND: |centre_y - median labelled-hinge centre_y| > 3 x median hinge height (H52 band rule; a second row near the handles), or
  (b) in-band but on a LABEL-COMPLETE island: labelled hinges >= labelled tips (from the YOLO labels of the same crop), so the box is
      not an unlabelled true hinge.
Canonical crops: tools run along the image Y axis (H34), so "along the tool" = Y.

  python3 h53_build_hn.py --set <colsr_hinge_set> --lm <lm_v4c_r2_set> --dets <ft_hinge_e11__single__train.json> --out <colsr_hinge_hn_set>
"""
import argparse, json, os, shutil, statistics as st, tarfile
import cv2

THR = 0.23   # overridden by --thr


def iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0])); iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True); ap.add_argument('--lm', required=True); ap.add_argument('--dets', required=True)
    ap.add_argument('--out', required=True); ap.add_argument('--tower-root', default='C:/HoloScan_work/colsr_hinge_hn_set')
    ap.add_argument('--max-frac', type=float, default=0.75, help='skip windows taller than this fraction of the crop (they add nothing)')
    ap.add_argument('--thr', type=float, default=0.23, help='mining threshold: e11 is near-clean on its own train crops at 0.23 (2 FPs / 68), so mine the weak responses (0.05: 87 FPs / 42 crops)')
    a = ap.parse_args()
    global THR; THR = a.thr
    names = {}
    for l in open(f'{a.lm}/data.yaml'):
        k, _, v = l.strip().partition(':')
        if k.strip().isdigit(): names[int(k)] = v.strip()
    inv = {v: k for k, v in names.items()}
    dets = json.load(open(a.dets))['dets']
    recs = [json.loads(l) for l in open(f'{a.set}/train.jsonl')]
    if os.path.exists(a.out): shutil.rmtree(a.out)
    shutil.copytree(a.set, a.out, ignore=shutil.ignore_patterns('*.tar'))
    new, log = [], []
    stats = dict(images=len(recs), fp_all=0, fp_offband=0, fp_inband_complete=0, fp_inband_rejected=0, windows=0, skipped_tall=0)
    for r in recs:
        fn, H, W = r['filename'], r['height'], r['width']
        gt = [o['bbox'] for o in r['detection']['instances']]
        if not gt: continue
        stem = os.path.splitext(fn)[0]
        lab = [l.split() for l in open(f'{a.lm}/labels/train/{stem}.txt')] if os.path.exists(f'{a.lm}/labels/train/{stem}.txt') else []
        n_tip = sum(1 for t in lab if t and int(t[0]) == inv.get('tip', -1)); n_hin = len(gt)
        complete = n_hin >= n_tip
        hl = st.median([b[3] - b[1] for b in gt]); row = st.median([(b[1] + b[3]) / 2 for b in gt])
        fps = []
        for d in dets.get(fn, []):
            if d[5] < THR: continue
            b = d[1:5]; cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
            if max(iou(b, g) for g in gt) >= 0.1 or any(g[0] <= cx <= g[2] and g[1] <= cy <= g[3] for g in gt): continue
            stats['fp_all'] += 1
            off = abs(cy - row) > 3 * hl
            if off: stats['fp_offband'] += 1; fps.append((cy, 'offband', b))
            elif complete: stats['fp_inband_complete'] += 1; fps.append((cy, 'inband', b))
            else: stats['fp_inband_rejected'] += 1
        # merge false positives closer than half a hinge length along the axis
        fps.sort(); merged = []
        for f in fps:
            if merged and f[0] - merged[-1][-1][0] < 0.5 * hl: merged[-1].append(f)
            else: merged.append([f])
        im = None
        for k, grp in enumerate(merged):
            y0 = min(f[2][1] for f in grp) - hl; y1 = max(f[2][3] for f in grp) + hl
            near = min(gt, key=lambda g: abs((g[1] + g[3]) / 2 - (y0 + y1) / 2))
            y0, y1 = min(y0, near[1]), max(y1, near[3])
            changed = True
            while changed:       # extend until every labelled hinge the window touches is fully inside
                changed = False
                for g in gt:
                    if g[3] > y0 and g[1] < y1 and (g[1] < y0 or g[3] > y1):
                        y0, y1 = min(y0, g[1]), max(y1, g[3]); changed = True
            y0, y1 = max(0, int(y0 - 4)), min(H, int(y1 + 4))
            if (y1 - y0) > a.max_frac * H: stats['skipped_tall'] += 1; continue
            if im is None: im = cv2.imread(f'{a.set}/images/train/{fn}')
            crop = im[y0:y1, :]
            inst = [dict(bbox=[round(g[0], 2), round(g[1] - y0, 2), round(g[2], 2), round(g[3] - y0, 2)], label=0, category=r['detection']['instances'][0]['category'])
                    for g in gt if g[1] >= y0 and g[3] <= y1]
            if not inst: continue
            nf = f'hn_{stem}_{k}.jpg'; cv2.imwrite(f'{a.out}/images/train/{nf}', crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            new.append(dict(filename=nf, height=int(y1 - y0), width=W, exemplars=[], detection=dict(instances=inst)))
            log.append(dict(src=fn, window=[y0, y1], fps=[[round(x, 1) for x in f[2]] + [f[1]] for f in grp], hinges_in=len(inst)))
            stats['windows'] += 1
    with open(f'{a.out}/train.jsonl', 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in recs + new)
    open(f'{a.out}/COUNT_TRAIN', 'w').write(f'{len(recs) + len(new)}\n')
    T = a.tower_root.rstrip('/')
    for tag, tr, va in (('', 'train.jsonl', 'val_monitor_coco.json'), ('_smoke', 'train_smoke.jsonl', 'val_monitor_smoke_coco.json')):
        json.dump({'train': [dict(root=f'{T}/images/train', anno=f'{T}/{tr}', label_map=f'{T}/label_map.json', dataset_mode='odvg')],
                   'val': [dict(root=f'{T}/images/val', anno=f'{T}/{va}', label_map=None, dataset_mode='coco')]},
                  open(f'{a.out}/datasets{tag}.json', 'w'), indent=1)
    json.dump(dict(stats=stats, windows=log), open(f'{a.out}/hard_negatives.json', 'w'), indent=1)
    tar_p = a.out.rstrip('/') + '.tar'
    with tarfile.open(tar_p, 'w') as tf: tf.add(a.out, arcname=os.path.basename(a.out.rstrip('/')))
    with tarfile.open(tar_p) as tf: members = tf.getnames()
    assert not [m for m in members if os.path.basename(m).startswith('._')]
    print(json.dumps(stats), f'| train {len(recs)} + {len(new)} = {len(recs) + len(new)} images | tar {os.path.getsize(tar_p) / 1e6:.1f} MB, {len(members)} members')


if __name__ == '__main__':
    main()
