"""h90_build.py (H90, 2026-10-29, Sean: "we have never trained on normalised data and inferred on normalised data").
TIPS-DOWN sets from existing labels, no new labelling.
  train : colsr_hinge_set train crops (e11's canonical "wider end up" crops). Rotated 180 deg when the mean GT TIP y (class 5 in the matching
          lm_v4c_r2_set YOLO label, same canonical crop) is in the upper half. No GT tip -> unchanged, flagged.
  eval  : every eval crop (colsr_hinge_set val = bench, live_hinge_set, s29_hinge_set) rotated by DETECTED tips: lm_v4c (landmark_median DEFAULT
          weights, conf 0.25, imgsz 1024, the island_cascade rule): mean detected tip y in the upper half -> 180 deg. GT boxes rotate with the image.
          On crops with GT tips (bench val, train) the detected-tip decision is compared with the GT-tip decision.
Augmentation: CoLSR's ODVG train transform is RandomHorizontalFlip + RandomResize only (no vertical flip, no rotation), so the e11 recipe already
trains without vertical/180 flips; left-right flip keeps tips-down crops tips-down. No small-rotation augmentation is added (CoLSR has none).
  python3 h90_build.py -> scratchpad/{colsr_hinge_td_set(.tar), colsr_hinge_set_tdd, live_hinge_set_tdd, s29_hinge_set_tdd}, results/h90_tips_down_2026-10-29/decisions.json"""
import json, os, shutil, tarfile, sys
import cv2
SP = '/private/tmp/claude-503/-Users-user-ClaudeTools/fec4beca-81e4-4332-9e2e-dc793ce00a80/scratchpad'
HERE = os.path.dirname(os.path.abspath(__file__)); OUTR = f'{HERE}/results/h90_tips_down_2026-10-29'
LM = f'{SP}/lm_v4c_r2_set/labels'
sys.path.insert(0, HERE); import landmark_median as LMM
model = LMM.load_model(threads=6)
def gt_tip_y(stem):
    for sp in ('train', 'val'):
        p = f'{LM}/{sp}/{stem}.txt'
        if os.path.exists(p):
            ys = [float(l.split()[2]) for l in open(p) if l.split() and l.split()[0] == '5']
            return (sum(ys) / len(ys)) if ys else None
    return 'nolabel'
def det_tip_y(im):
    r = model.predict(im, imgsz=1024, conf=LMM.CONF, device='cpu', verbose=False)[0]
    ys = [((b[1] + b[3]) / 2) / im.shape[0] for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()) if int(c) == 5]
    return (sum(ys) / len(ys)) if ys else None
rot_xyxy = lambda b, w, h: [round(w - b[2], 1), round(h - b[3], 1), round(w - b[0], 1), round(h - b[1], 1)]
def rot_coco(a, w, h): x, y, bw, bh = a['bbox']; a['bbox'] = [round(w - x - bw, 1), round(h - y - bh, 1), bw, bh]; return a
DEC = {}
def build(src, dst, split_rule, tower_root=None):
    """split_rule: dict split -> 'gt' or 'det'."""
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('*.tar'))
    flips = {}
    for split, rule in split_rule.items():
        d = f'{dst}/images/{split}'
        if not os.path.isdir(d): continue
        for fn in sorted(os.listdir(d)):
            im = cv2.imread(f'{d}/{fn}'); stem = os.path.splitext(fn)[0]
            g = gt_tip_y(stem); dt = det_tip_y(im) if rule == 'det' or isinstance(g, float) else None
            dt = float(dt) if dt is not None else None; gflip = bool(g < 0.5) if isinstance(g, float) else None; dflip = bool(dt < 0.5) if dt is not None else False
            flip = gflip if rule == 'gt' else dflip
            if flip is None: flip = False
            DEC[f'{os.path.basename(dst)}/{split}/{fn}'] = dict(gt_tip_y=g if isinstance(g, float) else None, gt_flag=('no GT tip' if g is None else 'no label' if g == 'nolabel' else ''),
                                                               det_tip_y=dt, gt_flip=gflip, det_flip=dflip, applied=bool(flip), rule=rule)
            if flip: cv2.imwrite(f'{d}/{fn}', cv2.rotate(im, cv2.ROTATE_180), [cv2.IMWRITE_JPEG_QUALITY, 95])
            flips[(split, fn)] = (flip, im.shape[1], im.shape[0])
    # rotate GT with the images: ODVG jsonl (train) + every COCO json
    for jl in ('train.jsonl', 'train_smoke.jsonl'):
        p = f'{dst}/{jl}'
        if not os.path.exists(p): continue
        R = [json.loads(l) for l in open(p)]
        for r in R:
            f, w, h = flips.get(('train', r['filename']), (False, 0, 0))
            if f:
                for i in r['detection']['instances']: i['bbox'] = rot_xyxy(i['bbox'], w, h)
        open(p, 'w').writelines(json.dumps(r) + '\n' for r in R)
    for cj in [x for x in os.listdir(dst) if x.endswith('_coco.json')]:
        C = json.load(open(f'{dst}/{cj}')); im = {i['id']: i for i in C['images']}
        for a in C['annotations']:
            i = im[a['image_id']]; f, w, h = flips.get(('val', i['file_name']), (False, 0, 0))
            if f: rot_coco(a, w, h)
        json.dump(C, open(f'{dst}/{cj}', 'w'))
    if tower_root:
        T = tower_root.rstrip('/')
        for tag, tr, va in (('', 'train.jsonl', 'val_monitor_coco.json'), ('_smoke', 'train_smoke.jsonl', 'val_monitor_smoke_coco.json')):
            json.dump({'train': [dict(root=f'{T}/images/train', anno=f'{T}/{tr}', label_map=f'{T}/label_map.json', dataset_mode='odvg')],
                       'val': [dict(root=f'{T}/images/val', anno=f'{T}/{va}', label_map=None, dataset_mode='coco')]}, open(f'{dst}/datasets{tag}.json', 'w'), indent=1)
        os.environ['COPYFILE_DISABLE'] = '1'
        with tarfile.open(dst + '.tar', 'w') as tf: tf.add(dst, arcname=os.path.basename(dst))
    n = sum(1 for v in flips.values() if v[0]); print(os.path.basename(dst), 'rotated', n, 'of', len(flips), flush=True)
build(f'{SP}/colsr_hinge_set', f'{SP}/colsr_hinge_td_set', {'train': 'gt', 'val': 'det'}, tower_root='C:/HoloScan_work/colsr_hinge_td_set')
build(f'{SP}/colsr_hinge_set', f'{SP}/colsr_hinge_set_tdd', {'val': 'det'})
build(f'{SP}/live_hinge_set', f'{SP}/live_hinge_set_tdd', {'val': 'det', 'train': 'det'})
build(f'{SP}/s29_hinge_set', f'{SP}/s29_hinge_set_tdd', {'val': 'det', 'train': 'det'})
os.makedirs(OUTR, exist_ok=True); json.dump(DEC, open(f'{OUTR}/decisions.json', 'w'), indent=1)
# agreement where GT tips exist
for grp in ('colsr_hinge_td_set/train', 'colsr_hinge_set_tdd/val'):
    v = [d for k, d in DEC.items() if k.startswith(grp) and d['gt_flip'] is not None]
    dis = [k for k, d in DEC.items() if k.startswith(grp) and d['gt_flip'] is not None and d['gt_flip'] != d['det_flip']]
    print(grp, 'GT-tip crops', len(v), 'GT says tips-up (rotate)', sum(d['gt_flip'] for d in v), '| detected-tip decision disagrees on', len(dis), dis[:8])
    print('   no GT tip / no label:', sum(1 for k, d in DEC.items() if k.startswith(grp) and d['gt_flag']))
