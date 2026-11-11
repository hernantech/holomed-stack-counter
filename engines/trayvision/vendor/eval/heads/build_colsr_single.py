"""build_colsr_single.py (H45, 2026-10-29) - SINGLE-CLASS variant of build_colsr_odvg.py: one YOLO class -> one phrase -> one CoLSR
fine-tune set. Train images without the class are dropped (ODVG needs >= 1 box per image); the in-loop monitor evaluates the class itself.
Schedule override: epochs 12, lr_drop 8, checkpoints every 6 (H28 e09/e19/e29 differed little; 3 models must fit one tower evening).
  python3 build_colsr_single.py --src <set> --out <dir> --cls shank --phrase "instrument shank" --tower-root C:/HoloScan_work/colsr_shank_set

Original doc: build_colsr_odvg.py - lm_v4 YOLO landmark set -> CoLSR (GroundingDINO ODVG) fine-tune set (H28, 2026-10-28).

Same split as lm_v4 (train 85 / val 52; val subsets: bench = live_* crops, lightbox = C0022_* crops). One phrase per class;
shank_gap and shank are dropped (empty in lm_v4: shank only exists in frames labelled from 2026-10-28 on). No whole-tool class.

Writes <out>/ (all paths inside the json files are TOWER paths under --tower-root, so the folder runs as-is after extraction):
  images/{train,val}/            the lm_v4 crops, copied unchanged
  train.jsonl                    ODVG OD-mode: {filename, height, width, exemplars: [], detection: {instances: [{bbox xyxy px, label, category}]}}
  train_smoke.jsonl              the first 2 train lines (ROCm smoke: 1 epoch, batch 2)
  label_map.json                 {"0": phrase, ...}  (ODVG label id -> phrase)
  val_coco.json                  COCO, all 5 classes (category id = ODVG label id), images carry extra.subset bench|lightbox: OUR eval
  val_monitor_coco.json          COCO, ring_metal only (category 0), images with >= 1 ring: main.py's in-loop evaluate()
  val_monitor_smoke_coco.json    the same, first 2 images
  datasets.json / datasets_smoke.json   main.py --datasets
  cfg_colsr_ft_frozen.py / cfg_colsr_ft_full.py   the shipped cfg_surgcount_vit_b.py + appended overrides
  classes.json                   YOLO class -> ODVG id / phrase, and the per-class counts
  COUNT_TRAIN                    number of train images (the .cmd asserts it after extraction)
and <out>.tar (no AppleDouble sidecars). Prints the per-class counts.
  python3 build_colsr_odvg.py --src <lm_v4_set> --out <dir> [--tower-root C:/HoloScan_work/colsr_ft_set]"""
import argparse, glob, json, os, shutil, tarfile
from collections import Counter
import cv2

APP_CFG = '/Applications/HolomedStackCounter.app/Contents/Resources/app/colsr/CoLSR/config/cfg_surgcount_vit_b.py'
TOWER_BERT = 'C:/HoloScan_work/colsr/upstream/checkpoints/bert-base-uncased'
# YOLO name -> phrase, in ODVG id order. ring_metal keeps CoLSR's own trained phrase (control / retention check).
PHRASES = None   # set from --cls/--phrase in main()
DROPPED = ()


def subset(fn):
    return 'bench' if fn.startswith('live') else 'lightbox'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--tower-root', default='C:/HoloScan_work/colsr_ft_set')
    ap.add_argument('--cls', required=True); ap.add_argument('--phrase', required=True)
    a = ap.parse_args()
    global PHRASES; PHRASES = [(a.cls, a.phrase)]
    names = {}
    for l in open(f'{a.src}/data.yaml'):
        k, _, v = l.strip().partition(':')
        if k.strip().isdigit():
            names[int(k)] = v.strip()
    ymap = {y: i for i, (n, _) in enumerate(PHRASES) for y, yn in names.items() if yn == n}
    assert len(ymap) == len(PHRASES), (names, ymap)
    if os.path.exists(a.out):
        shutil.rmtree(a.out)
    os.makedirs(a.out)
    counts, dropped, yolo_counts = {}, Counter(), {}
    recs = {}
    for sp in ('train', 'val'):
        os.makedirs(f'{a.out}/images/{sp}')
        cnt, ycnt, rs = Counter(), Counter(), []
        for ip in sorted(glob.glob(f'{a.src}/images/{sp}/*')):
            fn = os.path.basename(ip)
            im = cv2.imread(ip)
            assert im is not None, ip
            H, W = im.shape[:2]
            inst = []
            lp = f'{a.src}/labels/{sp}/{os.path.splitext(fn)[0]}.txt'
            for l in (open(lp) if os.path.exists(lp) else []):
                t = l.split()
                if not t:
                    continue
                c = int(t[0]); ycnt[names[c]] += 1
                if c not in ymap:
                    dropped[names[c]] += 1; continue
                cx, cy, w, h = map(float, t[1:5])
                x1, y1 = max(0., (cx - w / 2) * W), max(0., (cy - h / 2) * H)
                x2, y2 = min(W, (cx + w / 2) * W), min(H, (cy + h / 2) * H)
                if x2 - x1 < 1 or y2 - y1 < 1:
                    dropped['degenerate'] += 1; continue
                i = ymap[c]
                inst.append(dict(bbox=[round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)], label=i, category=PHRASES[i][1]))
                cnt[PHRASES[i][0]] += 1
            shutil.copy2(ip, f'{a.out}/images/{sp}/{fn}')
            rs.append(dict(filename=fn, height=H, width=W, exemplars=[], detection=dict(instances=inst)))
        # yolo vs converted: every kept class must match one to one
        for n, _ in PHRASES:
            assert cnt[n] == ycnt[n] - 0, (sp, n, cnt[n], ycnt[n])
        counts[sp], yolo_counts[sp], recs[sp] = dict(cnt), dict(ycnt), rs
    empty = [r['filename'] for r in recs['train'] if not r['detection']['instances']]
    recs['train'] = [r for r in recs['train'] if r['detection']['instances']]
    for fn in empty: os.remove(f'{a.out}/images/train/{fn}')
    print(f'dropped {len(empty)} train images without a {a.cls} box; {len(recs["train"])} remain')
    with open(f'{a.out}/train.jsonl', 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in recs['train'])
    with open(f'{a.out}/train_smoke.jsonl', 'w') as f:
        f.writelines(json.dumps(r) + '\n' for r in recs['train'][:2])
    json.dump({str(i): p for i, (_, p) in enumerate(PHRASES)}, open(f'{a.out}/label_map.json', 'w'), indent=1)

    def coco(rs, cats):
        imgs, anns = [], []
        for k, r in enumerate(rs, 1):
            imgs.append(dict(id=k, file_name=r['filename'], height=r['height'], width=r['width'], extra=dict(subset=subset(r['filename']))))
            for o in r['detection']['instances']:
                if o['label'] in cats:
                    x1, y1, x2, y2 = o['bbox']
                    anns.append(dict(id=len(anns), image_id=k, category_id=o['label'], bbox=[x1, y1, x2 - x1, y2 - y1],
                                     area=round((x2 - x1) * (y2 - y1), 2), segmentation=[], iscrowd=0))
        return dict(info={}, licenses=[], images=imgs, annotations=anns,
                    categories=[dict(id=i, name=PHRASES[i][1], supercategory='none') for i in cats])
    json.dump(coco(recs['val'], list(range(len(PHRASES)))), open(f'{a.out}/val_coco.json', 'w'))
    # in-loop monitor: main.py's evaluate() prompts cat_list[labels[0]] per image, so every image needs >= 1 ring_metal box
    mon = [r for r in recs['val'] if any(o['label'] == 0 for o in r['detection']['instances'])]
    json.dump(coco(mon, [0]), open(f'{a.out}/val_monitor_coco.json', 'w'))
    json.dump(coco(mon[:2], [0]), open(f'{a.out}/val_monitor_smoke_coco.json', 'w'))
    T = a.tower_root.rstrip('/')
    for tag, tr, va in (('', 'train.jsonl', 'val_monitor_coco.json'), ('_smoke', 'train_smoke.jsonl', 'val_monitor_smoke_coco.json')):
        json.dump({'train': [dict(root=f'{T}/images/train', anno=f'{T}/{tr}', label_map=f'{T}/label_map.json', dataset_mode='odvg')],
                   'val': [dict(root=f'{T}/images/val', anno=f'{T}/{va}', label_map=None, dataset_mode='coco')]},
                  open(f'{a.out}/datasets{tag}.json', 'w'), indent=1)
    base = open(APP_CFG).read()
    for tag, freeze in (('frozen', "['backbone.0', 'bert']"), ('full', '[]')):
        open(f'{a.out}/cfg_colsr_ft_{tag}.py', 'w').write(base.rstrip() + f"""

# ---- colsr_ft overrides (build_colsr_odvg.py, H28 2026-10-28) ----
text_encoder_type = '{TOWER_BERT}'
freeze_keywords = {freeze}
# label_list / val_label_list drive ONLY main.py's in-loop evaluate() + PostProcess (training captions come from label_map.json).
# Kept at CoLSR's own phrase so the in-loop monitor is the app's ring count on the val crops (retention check, no exemplars).
label_list = ['{PHRASES[0][1]}']
val_label_list = ['{PHRASES[0][1]}']
epochs = 12
lr_drop = 8
save_checkpoint_interval = 6
""")
    open(f'{a.out}/COUNT_TRAIN', 'w').write(f"{len(recs['train'])}\n")
    json.dump(dict(phrases={n: dict(id=i, phrase=p) for i, (n, p) in enumerate(PHRASES)}, dropped_yolo_classes=list(DROPPED),
                   counts=counts, yolo_counts=yolo_counts, dropped=dict(dropped),
                   val_subsets=dict(Counter(subset(r['filename']) for r in recs['val'])), monitor_images=len(mon)),
              open(f'{a.out}/classes.json', 'w'), indent=1)
    tar_p = a.out.rstrip('/') + '.tar'
    with tarfile.open(tar_p, 'w') as tf:
        tf.add(a.out, arcname=os.path.basename(a.out.rstrip('/')))
    with tarfile.open(tar_p) as tf:
        members = tf.getnames()
    assert not [m for m in members if os.path.basename(m).startswith('._')]
    print(f"train {len(recs['train'])} images, val {len(recs['val'])} "
          f"({json.load(open(f'{a.out}/classes.json'))['val_subsets']}), monitor {len(mon)}")
    print('per-class boxes (ODVG id: phrase):')
    for i, (n, p) in enumerate(PHRASES):
        print(f"  {i} {n:<10} '{p}': train {counts['train'].get(n, 0)}, val {counts['val'].get(n, 0)}")
    print(f"dropped: {dict(dropped)}; tar {tar_p} ({os.path.getsize(tar_p) / 1e6:.1f} MB, {len(members)} members)")


if __name__ == '__main__':
    main()
