"""h93_build.py (H93, 2026-10-30) - feature x representation matrix sets, TIPS-DOWN (H90 rule: train by Sean's GT tips, eval by the DETECTED-tip
decisions in results/h90_tips_down_2026-10-29/decisions.json; same 83 val crops for every feature).
  ring : lm_v4c_r2 ring_metal + ring_hole merged into one class, CoLSR's own phrase 'circular scissor handle' (crops with no ring dropped)
  tip  : colsr_tip_set (build_colsr_single.py --cls tip)
  hinge: colsr_hinge_td_set (H90)
Representation 'tns' = structure-tensor 3ch from H92's tensor_maps (Sobel 3, Gaussian sigma 2.5) with the coordinator's channels:
  ((cos2θ·coh+1)/2, (sin2θ·coh+1)/2, coh) inside the island (non-black pixels), 0 outside. Same boxes, same file names."""
import json, os, re, shutil, tarfile, cv2, numpy as np
SP = '/private/tmp/claude-503/-Users-user-ClaudeTools/fec4beca-81e4-4332-9e2e-dc793ce00a80/scratchpad'; HERE = os.path.dirname(os.path.abspath(__file__))
DEC = json.load(open(f'{HERE}/results/h90_tips_down_2026-10-29/decisions.json')); LM = f'{SP}/lm_v4c_r2_set/labels'
VALFLIP = {k.split('/')[-1]: v['det_flip'] for k, v in DEC.items() if k.startswith('colsr_hinge_set_tdd/val/')}
def lab(stem):
    for sp in ('train', 'val'):
        p = f'{LM}/{sp}/{stem}.txt'
        if os.path.exists(p): return [l.split() for l in open(p) if l.strip()]
    return []
def tns(im):
    mk = (im.max(2) > 8).astype(np.uint8); g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3); s = 2.5
    Jxx = cv2.GaussianBlur(gx * gx, (0, 0), s); Jyy = cv2.GaussianBlur(gy * gy, (0, 0), s); Jxy = cv2.GaussianBlur(gx * gy, (0, 0), s)
    tr = Jxx + Jyy + 1e-6; coh = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2) / tr; th2 = np.arctan2(2 * Jxy, Jxx - Jyy)
    t = np.dstack([(np.cos(th2) * coh + 1) / 2, (np.sin(th2) * coh + 1) / 2, coh]); return (np.where(mk[..., None] > 0, t, 0) * 255).astype(np.uint8)
rot = lambda b, w, h: [round(w - b[2], 1), round(h - b[3], 1), round(w - b[0], 1), round(h - b[1], 1)]
def set_paths(dst, tower):
    T = f'C:/HoloScan_work/{tower}'
    for tag, tr, va in (('', 'train.jsonl', 'val_monitor_coco.json'), ('_smoke', 'train_smoke.jsonl', 'val_monitor_smoke_coco.json')):
        json.dump({'train': [dict(root=f'{T}/images/train', anno=f'{T}/{tr}', label_map=f'{T}/label_map.json', dataset_mode='odvg')],
                   'val': [dict(root=f'{T}/images/val', anno=f'{T}/{va}', label_map=None, dataset_mode='coco')]}, open(f'{dst}/datasets{tag}.json', 'w'), indent=1)
def tar(dst):
    os.environ['COPYFILE_DISABLE'] = '1'
    with tarfile.open(dst + '.tar', 'w') as tf: tf.add(dst, arcname=os.path.basename(dst))
def ring_set():
    src, dst, PH = f'{SP}/colsr_tip_set', f'{SP}/colsr_ring_set', 'circular scissor handle'
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('*.tar'))
    def rb(stem, w, h): return [[round((float(x) - float(bw) / 2) * w, 1), round((float(y) - float(bh) / 2) * h, 1), round((float(x) + float(bw) / 2) * w, 1), round((float(y) + float(bh) / 2) * h, 1)] for c, x, y, bw, bh in lab(stem) if c in ('0', '1')]
    R = []
    for r in [json.loads(l) for l in open(f'{dst}/train.jsonl')]:
        b = rb(os.path.splitext(r['filename'])[0], r['width'], r['height'])
        if not b: os.remove(f"{dst}/images/train/{r['filename']}"); continue
        r['detection']['instances'] = [dict(bbox=x, label=0, category=PH) for x in b]; R.append(r)
    open(f'{dst}/train.jsonl', 'w').writelines(json.dumps(r) + '\n' for r in R); open(f'{dst}/train_smoke.jsonl', 'w').writelines(json.dumps(r) + '\n' for r in R[:2])
    open(f'{dst}/COUNT_TRAIN', 'w').write(f'{len(R)}\n'); json.dump({'0': PH}, open(f'{dst}/label_map.json', 'w'), indent=1)
    for cj in ('val_coco.json', 'val_monitor_coco.json', 'val_monitor_smoke_coco.json'):
        C = json.load(open(f'{dst}/{cj}')); A = []
        for im in C['images']:
            for x in rb(os.path.splitext(im['file_name'])[0], im['width'], im['height']): A.append(dict(id=len(A) + 1, image_id=im['id'], category_id=0, bbox=[x[0], x[1], x[2] - x[0], x[3] - x[1]], area=(x[2] - x[0]) * (x[3] - x[1]), iscrowd=0))
        C['annotations'] = A; C['categories'] = [dict(id=0, name=PH)]; json.dump(C, open(f'{dst}/{cj}', 'w'))
    for cfg in ('cfg_colsr_ft_frozen.py', 'cfg_colsr_ft_full.py'):
        p = f'{dst}/{cfg}'
        if os.path.exists(p): s = open(p).read(); s = re.sub(r"label_list = \[[^\]]*\]\nval_label_list = \[[^\]]*\]\nepochs", f"label_list = ['{PH}']\nval_label_list = ['{PH}']\nepochs", s); open(p, 'w').write(s)
    print('ring set', len(R), 'train crops')
def tips_down(src, dst, tower):
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('*.tar')); flips = {}
    for split in ('train', 'val'):
        for fn in os.listdir(f'{dst}/images/{split}'):
            if split == 'train':
                ys = [float(l[2]) for l in lab(os.path.splitext(fn)[0]) if l[0] == '5']; f = bool(ys and np.mean(ys) < 0.5)
            else: f = bool(VALFLIP.get(fn, False))
            im = cv2.imread(f'{dst}/images/{split}/{fn}'); flips[(split, fn)] = (f, im.shape[1], im.shape[0])
            if f: cv2.imwrite(f'{dst}/images/{split}/{fn}', cv2.rotate(im, cv2.ROTATE_180), [cv2.IMWRITE_JPEG_QUALITY, 95])
    for jl in ('train.jsonl', 'train_smoke.jsonl'):
        R = [json.loads(l) for l in open(f'{dst}/{jl}')]
        for r in R:
            f, w, h = flips[('train', r['filename'])]
            if f:
                for i in r['detection']['instances']: i['bbox'] = rot(i['bbox'], w, h)
        open(f'{dst}/{jl}', 'w').writelines(json.dumps(r) + '\n' for r in R)
    for cj in [x for x in os.listdir(dst) if x.endswith('_coco.json')]:
        C = json.load(open(f'{dst}/{cj}')); I = {i['id']: i for i in C['images']}
        for a in C['annotations']:
            f, w, h = flips.get(('val', I[a['image_id']]['file_name']), (False, 0, 0))
            if f: x, y, bw, bh = a['bbox']; a['bbox'] = [round(w - x - bw, 1), round(h - y - bh, 1), bw, bh]
        json.dump(C, open(f'{dst}/{cj}', 'w'))
    set_paths(dst, tower); tar(dst); print(os.path.basename(dst), 'train rotated', sum(1 for k, v in flips.items() if k[0] == 'train' and v[0]), 'val rotated', sum(1 for k, v in flips.items() if k[0] == 'val' and v[0]))
def to_tns(src, dst, tower=None):
    if os.path.exists(dst): shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('*.tar')); n = 0
    for root, _, fs in os.walk(f'{dst}/images'):
        for fn in fs:
            if fn.lower().endswith(('.jpg', '.png')): p = os.path.join(root, fn); cv2.imwrite(p, tns(cv2.imread(p)), [cv2.IMWRITE_JPEG_QUALITY, 95]); n += 1
    if tower: set_paths(dst, tower); tar(dst)
    print(os.path.basename(dst), 'tensor images', n)
ring_set()
tips_down(f'{SP}/colsr_ring_set', f'{SP}/colsr_ring_td_set', 'colsr_ring_td_set')
tips_down(f'{SP}/colsr_tip_set', f'{SP}/colsr_tip_td_set', 'colsr_tip_td_set')
for f in ('hinge', 'ring', 'tip'): to_tns(f'{SP}/colsr_{f}_td_set', f'{SP}/colsr_{f}_td_tns_set', f'colsr_{f}_td_tns_set')
for s in ('live_hinge_set_tdd', 's29_hinge_set_tdd', 'live_tonight_set_tdd'): to_tns(f'{SP}/{s}', f'{SP}/{s}_tns')
# a 3-crop sheet RGB | tensor
T = []
for fn in sorted(os.listdir(f'{SP}/colsr_hinge_td_set/images/train'))[:3]:
    a = cv2.imread(f'{SP}/colsr_hinge_td_set/images/train/{fn}'); b = cv2.imread(f'{SP}/colsr_hinge_td_tns_set/images/train/{fn}'); s = 500 / a.shape[0]
    T.append(np.hstack([cv2.resize(a, None, fx=s, fy=s), cv2.resize(b, None, fx=s, fy=s), np.zeros((int(a.shape[0] * s), 20, 3), np.uint8)]))
os.makedirs(f'{HERE}/results/h93_feature_rep_matrix_2026-10-30', exist_ok=True); cv2.imwrite(f'{HERE}/results/h93_feature_rep_matrix_2026-10-30/rgb_vs_tensor.jpg', np.hstack([cv2.resize(t, (t.shape[1], 500)) for t in T]))
