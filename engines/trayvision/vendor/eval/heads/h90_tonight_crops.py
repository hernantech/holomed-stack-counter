"""h90_tonight_crops.py - island crops of tonight's live 6+ counts (offline masks from the six-panel worker, gallery_live/offline/qq), largest island
per frame, rule-canonical (wider end up, island_cascade crop) -> scratchpad/live_tonight_set, and tips-down by detected tips -> live_tonight_set_tdd.
Truth = Sean's reconciled count (axes_live.csv); hand frames dropped. truth json -> results/h90_tips_down_2026-10-29/tonight_truth.json"""
import json, os, glob, shutil, cv2, numpy as np, pandas as pd, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import landmark_median as LMM
from build_lm_v2b_dataset import canonicalise
SP = '/private/tmp/claude-503/-Users-user-ClaudeTools/fec4beca-81e4-4332-9e2e-dc793ce00a80/scratchpad'
R = os.path.join(HERE, '../app/runs/live_1029_1951_noflip/recordings/20261029_195522'); G = f'{R}/gallery_live'
fm = json.load(open(f'{G}/frame_map.json')); ax = pd.read_csv(f'{R}/axes_live.csv').set_index('k')
model = LMM.load_model(threads=6)
out = {}; 
for d in ('live_tonight_set', 'live_tonight_set_tdd'):
    if os.path.exists(f'{SP}/{d}'): shutil.rmtree(f'{SP}/{d}')
    os.makedirs(f'{SP}/{d}/images/val'); shutil.copy(f'{SP}/s29_hinge_set/label_map.json', f'{SP}/{d}/'); open(f'{SP}/{d}/train.jsonl', 'w').close()
imgs = {'live_tonight_set': [], 'live_tonight_set_tdd': []}
for k, v in sorted(fm.items(), key=lambda x: int(x[0])):
    k = int(k); stem = v['frame'][:-4]
    if k not in ax.index or int(ax.loc[k, 'hand']) == 1: continue
    fr = f'{R}/frames/{v["frame"]}'; im = cv2.imread(fr)
    ms = sorted(glob.glob(f'{G}/offline/qq/{stem}/m_*.png'))
    if im is None or not ms: continue
    best = max(((cv2.imread(m, 0) > 0).astype(np.uint8) for m in ms), key=lambda m: m.sum())
    if best.shape != im.shape[:2]: best = cv2.resize(best, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
    c = LMM.island_crop(im, best, 48)
    if c is None: continue
    crop, dil, mkc, _ = c; cc, _ = canonicalise(crop, dil, mkc, [])
    r = model.predict(cc, imgsz=1024, conf=LMM.CONF, device='cpu', verbose=False)[0]
    ys = [((b[1] + b[3]) / 2) / cc.shape[0] for b, cl in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()) if int(cl) == 5]
    flip = bool(ys and float(np.mean(ys)) < 0.5); fn = f'k{k:02d}_i1.jpg'
    cv2.imwrite(f'{SP}/live_tonight_set/images/val/{fn}', cc); cv2.imwrite(f'{SP}/live_tonight_set_tdd/images/val/{fn}', cv2.rotate(cc, cv2.ROTATE_180) if flip else cc)
    for d in imgs: imgs[d].append(dict(id=len(imgs[d]) + 1, file_name=fn, height=cc.shape[0], width=cc.shape[1]))
    out[fn] = dict(k=k, truth=float(ax.loc[k, 'truth']), orientation=ax.loc[k, 'orientation'], density=ax.loc[k, 'density'], merged=int(ax.loc[k, 'merged']),
                   n_islands=int(ax.loc[k, 'n_islands']), gate=float(ax.loc[k, 'gate']), lm=float(ax.loc[k, 'lm']), hinge=float(ax.loc[k, 'hinge']), shown=float(ax.loc[k, 'shown']), td_flip=flip)
for d, I in imgs.items(): json.dump(dict(images=I, annotations=[], categories=[dict(id=0, name='hinge')]), open(f'{SP}/{d}/val_coco.json', 'w'))
os.makedirs(f'{HERE}/results/h90_tips_down_2026-10-29', exist_ok=True); json.dump(out, open(f'{HERE}/results/h90_tips_down_2026-10-29/tonight_truth.json', 'w'), indent=1)
print(len(out), 'crops; tips-down rotated', sum(v['td_flip'] for v in out.values()), '; orientation', pd.Series([v['orientation'] for v in out.values()]).value_counts().to_dict())
