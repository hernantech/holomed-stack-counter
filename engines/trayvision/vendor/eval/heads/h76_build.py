"""h76_build.py (H76, 2026-10-29) - single-class CoLSR HINGE set = the e11 colsr_hinge_set (68 real train crops, val unchanged)
+ N H59 copy-paste composite crops (canonical island crops, cutpaste_landmarks.py; hinge = YOLO class 6, kept only where >= 40 %
of the box stays visible). Only the hinge boxes are carried over; everything else in a composite crop is background, as in the real set.
Composites never contain forks or tweezers (lib_v5 qualifying clamps only), so no fork/tweezer negatives are added (H53 lesson).
  python3 h76_build.py --set <colsr_hinge_set> --comp <h59_comp_crops> --n 68 --seed 0 --out <colsr_hinge_cp1_set> --tower-root C:/HoloScan_work/colsr_hinge_cp1_set"""
import argparse, json, os, random, shutil, tarfile
import cv2
ap = argparse.ArgumentParser()
ap.add_argument('--set', required=True); ap.add_argument('--comp', required=True); ap.add_argument('--n', type=int, required=True)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', required=True); ap.add_argument('--tower-root', required=True)
a = ap.parse_args()
recs = [json.loads(l) for l in open(f'{a.set}/train.jsonl')]
phrase = json.load(open(f'{a.set}/label_map.json'))['0']
if os.path.exists(a.out): shutil.rmtree(a.out)
shutil.copytree(a.set, a.out, ignore=shutil.ignore_patterns('*.tar'))
cands = []
for fn in sorted(os.listdir(f'{a.comp}/labels/train')):
    L = [l.split() for l in open(f'{a.comp}/labels/train/{fn}') if l.strip()]
    hz = [l for l in L if l[0] == '6']
    if hz: cands.append((fn[:-4], hz))
random.Random(a.seed).shuffle(cands); pick = cands[:a.n]
new = []; nbox = 0
for stem, hz in pick:
    src = [f for f in os.listdir(f'{a.comp}/images/train') if f.startswith(stem + '.')][0]
    im = cv2.imread(f'{a.comp}/images/train/{src}'); h, w = im.shape[:2]
    nf = f'cp_{stem}.jpg'; cv2.imwrite(f'{a.out}/images/train/{nf}', im, [cv2.IMWRITE_JPEG_QUALITY, 95])
    inst = []
    for _, x, y, bw, bh in hz:
        x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
        inst.append(dict(bbox=[round(x - bw / 2, 1), round(y - bh / 2, 1), round(x + bw / 2, 1), round(y + bh / 2, 1)], label=0, category=phrase))
    nbox += len(inst); new.append(dict(filename=nf, height=h, width=w, exemplars=[], detection=dict(instances=inst)))
with open(f'{a.out}/train.jsonl', 'w') as f: f.writelines(json.dumps(r) + '\n' for r in recs + new)
open(f'{a.out}/COUNT_TRAIN', 'w').write(f'{len(recs) + len(new)}\n')
T = a.tower_root.rstrip('/')
for tag, tr, va in (('', 'train.jsonl', 'val_monitor_coco.json'), ('_smoke', 'train_smoke.jsonl', 'val_monitor_smoke_coco.json')):
    json.dump({'train': [dict(root=f'{T}/images/train', anno=f'{T}/{tr}', label_map=f'{T}/label_map.json', dataset_mode='odvg')],
               'val': [dict(root=f'{T}/images/val', anno=f'{T}/{va}', label_map=None, dataset_mode='coco')]}, open(f'{a.out}/datasets{tag}.json', 'w'), indent=1)
json.dump(dict(n_real=len(recs), n_comp=len(new), comp_hinge_boxes=nbox, candidates=len(cands), seed=a.seed, comp=[p[0] for p in pick]), open(f'{a.out}/h76_info.json', 'w'), indent=1)
os.environ['COPYFILE_DISABLE'] = '1'
tar_p = a.out.rstrip('/') + '.tar'
with tarfile.open(tar_p, 'w') as tf: tf.add(a.out, arcname=os.path.basename(a.out.rstrip('/')))
with tarfile.open(tar_p) as tf: members = tf.getnames()
assert not [m for m in members if os.path.basename(m).startswith('._')]
print(f'train {len(recs)} real + {len(new)} composite (of {len(cands)} with hinges, {nbox} hinge boxes) | tar {os.path.getsize(tar_p)/1e6:.1f} MB, {len(members)} members')
