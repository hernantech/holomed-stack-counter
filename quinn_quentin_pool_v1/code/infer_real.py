#!/usr/bin/env python
"""Real-frame end-to-end check of a trained FusionHead (Track 1; Track 2 LoRA runs too, see --run L*).

frame (4K AccurateCountRaw) + hand-drawn stack polygon -> exactly the training inputs -> FusionHead readouts.
  1. field stage (runs under the orient_field env, ~/miniconda3/bin/python, re-invoked as --stage field):
     4K -> 1920x1080 (cv2 INTER_AREA; training renders are 1080p and the instrument scale matches, WORKLOG), then the
     training field CLI (orient_field.py compute, sd 1, rho 5, RGB input, native res), target mask = polygon AND
     fg_chroma (variant 'fg') or the polygon itself (variant 'poly'), ROI = build_index rule on the mask bbox, field
     crop = build_field_cache crop_cont / crop_nearest (imported) with the same 6-channel uint8 encoding.
  2. CoLSR stage (surgcount env): cache_colsr_feats.Extractor (imported) on the 1080p frame, crop_level (imported) at
     the ROI, fp16 cast as in the cache, PCA projection with cache/<tag>/pca.npz exactly as compress_cache.py, dets fp16.
  3. head: train_head.StackSet.__getitem__ on in-memory copies of those arrays (train=False) -> identical field
     decoding / fix_field_padding / det heat; FusionHead from runs/<run>/best.pth (tag + ablation flags from its args).
     Readouts: cls = argmax(count classifier)+1, conf, top-3, dsum = density sum, peaks (train_head.peaks, thr 0.3);
     CoLSR-only = dets above the tag's best val thr (released 0.40, rgb_colsr 0.26) on the 9x9-dilated target mask
     (scripts/baseline_colsr.py rule).
  --selfcheck: the same field + CoLSR path on synthetic val frames with their GT stack mask, compared against
     cache/field/field.u8 and cache/<tag> rows (proves the inputs are the training inputs), plus head vs best_val_preds.

  taskset -c 0-18 env OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=0 ~/miniconda3/envs/surgcount/bin/python \
      scripts/infer_real.py --run P1a_all_released_s0 [--selfcheck]
QSet runs (train_qset.py, ckpt kind 'qset'): + token stage (build_tokens.TokExtractor on the same 1080p frame, fp32: top-128
  queries, enc1/enc3/proj ROI crops with cache/released_tokens/pca.npz) -> train_qset.QSetData on in-memory arrays -> QSet;
  extra readouts set = sum of instance probs (set_fg / set_poly columns) and peaks = #(p > 0.5).
STRIP runs (train_strip.py, ckpt kind 'strip'): same CoLSR + token stages (crops only), train_strip.StripData on in-memory
  arrays -> StripHead; extra readouts strip = Poisson-binomial argmax over 1-D centre peaks (strip_fg / strip_poly) and coral.
SIDE runs (train_side_queries.py, ckpt kind 'side'): live frozen CoLSR on the 1080p frame (fp32) capturing the decoder inputs
  + the real rows' per-layer self-attn keys/values (SideExtractor), field-placed side queries replayed through the frozen
  decoder (SideDecoder), joint readout over [in-ROI real queries + side queries] (train_side_queries.infer_stack); readouts
  set = sum p (set_fg / set_poly), cls = Poisson-binomial mode, peaks = #(p > 0.5); dsum = set.
Outputs real_eval/<run>/{table.csv, results.json, contact_sheet.jpg[, selfcheck.json]}; shared work in real_eval/_work/.
"""
import argparse, csv, json, math, os, subprocess, sys, time

# env overrides (all default to the workstation paths, under $HOLOMED_WORK, default ~/holomed) let the same code run on
# the Mayo node (mayo/eval/eval_runs.sh)
WORK = os.path.expanduser(os.environ.get('HOLOMED_WORK', '~/holomed'))
ROOT = os.environ.get('CF_ROOT', os.path.join(WORK, 'colsr_fusion'))
SCRIPTS = f'{ROOT}/scripts'
OUT = f'{ROOT}/real_eval'
REAL = os.environ.get('CF_REAL', os.path.join(WORK, 'cvat_share', 'AccurateCountRaw_frames', 'AccurateCountRaw_{}.png'))
FIELD_PY = os.environ.get('CF_FIELD_PY', os.path.expanduser('~/miniconda3/bin/python'))
TOOL = os.environ.get('CF_TOOL', os.path.join(WORK, 'colsr_stackgen', 'tools', 'orient_field.py'))
SIZE = (1920, 1080)          # training render resolution
SRC_SIZE = (3840, 2160)
BUILT = ['0620', '0662', '0703', '0744', '0786', '0827', '0868', '0992', '1034', '1075', '1116', '1158', '1199']
# ground truth: papers/colsr_fusion_design.md (built stack 13 on the 13 built frames; 0579 = 8; 0496 = 5 report-only;
# 0910 / 0951 hand frames, built stack mostly hidden by the sleeve, report-only)
TRUTH = {**{f: 13 for f in BUILT}, '0579': 8, '0496': 5, '0910': 13, '0951': 13}
SCORED = BUILT + ['0579']
GROUP = {**{f: 'built13' for f in BUILT}, '0579': 'control8', '0496': 'report', '0910': 'hand', '0951': 'hand'}
ORDER = ['0496', '0579'] + BUILT[:7] + ['0910', '0951'] + BUILT[7:]
CC_MIN_FRAC = 0.7            # 'fg' mask is used unless its largest 8-connected component holds < 70 % of its pixels
COLSR_THR = {'released': 0.40, 'rgb_colsr': 0.26}  # CoLSR-only thresholds = best val thr of runs/baseline_<tag>
NW = 4                       # worker cap (CPU rule)


def load_jsonl(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


# ============================================================================ field stage (orient_field env)
def roi_of(m):
    """build_index rule: bbox of the visible mask (exclusive max), side = ROI_SCALE*max(w,h)+ROI_PAD, centred."""
    import numpy as np
    from build_index import ROI_SCALE, ROI_PAD
    ys, xs = np.nonzero(m)
    X0, Y0, X1, Y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    side = ROI_SCALE * max(X1 - X0, Y1 - Y0) + ROI_PAD; cx, cy = (X0 + X1) / 2, (Y0 + Y1) / 2
    return [round(cx - side / 2, 2), round(cy - side / 2, 2), round(cx + side / 2, 2), round(cy + side / 2, 2)], [X0, Y0, X1, Y1]


def field_stage(job_path):
    import cv2, numpy as np
    sys.path.insert(0, SCRIPTS)
    from build_field_cache import crop_cont, crop_nearest, S
    cv2.setNumThreads(NW)
    job = json.load(open(job_path))
    wd = job['work']
    os.makedirs(f'{wd}/rgb', exist_ok=True); os.makedirs(f'{wd}/crops', exist_ok=True)
    for it in job['items']:
        dst = f"{wd}/rgb/{it['name']}.png"
        if os.path.exists(dst):
            continue
        if it.get('size'):  # real 4K frame -> training resolution
            im = cv2.imread(it['src'], cv2.IMREAD_COLOR)
            cv2.imwrite(dst, cv2.resize(im, tuple(it['size']), interpolation=cv2.INTER_AREA))
        else:  # synthetic frame already at training resolution (selfcheck): link, the key is the link stem
            os.symlink(it['src'], dst)
    lst = f'{wd}/rgb_list.txt'
    with open(lst, 'w') as f:
        f.write(''.join(f"{wd}/rgb/{it['name']}.png\n" for it in job['items']))
    # the training field CLI (scripts/run_fields.sh): sd 1, rho 5, RGB input, native resolution
    subprocess.run(['taskset', '-c', '0-18', sys.executable, TOOL, 'compute', '--list', lst, '--out', f'{wd}/fields',
                    '--workers', str(min(NW, len(job['items']))), '--skip-done', '--sd', '1', '--rho', '5', '--key', 'stem'],
                   check=True)
    for it in job['items']:
        name = it['name']
        fd = f'{wd}/fields/{name}'
        # == build_field_cache.work
        fld = cv2.imread(os.path.join(fd, 'field_rgb.png'), cv2.IMREAD_COLOR)[..., ::-1]
        fg = cv2.imread(os.path.join(fd, 'fg_chroma.png'), cv2.IMREAD_UNCHANGED)
        bgr = cv2.imread(f'{wd}/rgb/{name}.png', cv2.IMREAD_COLOR); L = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[..., 0]
        H, W = L.shape
        cont = np.dstack([fld.astype(np.float32), L.astype(np.float32)])
        masks = {}
        if 'poly' in it:
            sx, sy = W / it['src_wh'][0], H / it['src_wh'][1]
            pts = np.array(it['poly'], np.float64) * [sx, sy] - 0.5  # continuous px -> pixel-centre coords (fillPoly)
            pm = np.zeros((H, W), np.uint8)
            cv2.fillPoly(pm, [np.round(pts * 4).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=2)
            masks['poly'] = pm
            masks['fg'] = (pm & (fg > 127)).astype(np.uint8)
        if 'gt' in it:
            ids = np.load(it['gt']['masks'])['ids']
            masks['gt'] = np.isin(ids, it['gt']['members']).astype(np.uint8)
        for nm, mp in (it.get('extra') or {}).items():  # extra mask variants (real_v2.py --masks: dilated / hull / per-frame model)
            masks[nm] = (np.load(mp)['ids'] > 0).astype(np.uint8)
        rec = dict(name=name, W=W, H=H, poly=it.get('poly'), variants={})
        arrs = {}
        for mv, m in masks.items():
            roi, bb = roi_of(m)
            out = np.empty((6, S, S), np.uint8)
            c = crop_cont(cont, roi)
            out[[0, 1, 2, 4]] = np.clip(np.rint(c), 0, 255).astype(np.uint8).transpose(2, 0, 1)
            out[3] = crop_nearest(fg, roi)
            out[5] = crop_nearest(m.astype(np.uint8) * 255, roi)
            n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            areas = st[1:, cv2.CC_STAT_AREA] if n > 1 else np.array([0])
            rec['variants'][mv] = dict(roi=roi, vis_bbox=bb, side=round(roi[2] - roi[0], 1), area=int(m.sum()),
                                       n_cc=int(n - 1), n_cc_ge50=int((areas >= 50).sum()),
                                       largest_cc_frac=round(float(areas.max() / max(1, areas.sum())), 3),
                                       mask_px_in_crop=int((out[5] > 0).sum()))
            if 'poly' in masks:
                rec['variants'][mv]['frac_of_poly'] = round(float(m.sum() / max(1, masks['poly'].sum())), 3)
            arrs[f'field_{mv}'] = out
        np.savez_compressed(f'{wd}/crops/{name}.npz', **arrs)
        json.dump(rec, open(f'{wd}/crops/{name}.json', 'w'), indent=1)
        print(name, json.dumps({k: {kk: v[kk] for kk in ('side', 'area', 'n_cc_ge50', 'largest_cc_frac')} for k, v in rec['variants'].items()}), flush=True)


def run_field_stage(items, wd):
    def stale(it):  # missing, or drawn with another polygon
        p = f"{wd}/crops/{it['name']}.json"
        return not os.path.exists(p) or json.load(open(p)).get('poly') != it.get('poly')
    need = [it for it in items if stale(it)]
    if not need:
        return
    os.makedirs(wd, exist_ok=True)
    jp = f'{wd}/field_job_{os.getpid()}.json'
    json.dump(dict(work=wd, items=need), open(jp, 'w'), indent=1)
    env = dict(os.environ, OMP_NUM_THREADS=str(NW))
    subprocess.run(['taskset', '-c', '0-18', FIELD_PY, os.path.abspath(__file__), '--stage', 'field', '--job', jp],
                   check=True, env=env)


# ============================================================================ CoLSR stage (surgcount env)
def colsr_dir(wd, base):
    return f'{wd}/colsr_{base}'


def run_colsr_stage(items, wd, base, dev):
    """Frozen CoLSR features (cache_colsr_feats.Extractor) cropped at every mask variant's ROI, PCA-projected
    as compress_cache.py; cached per (work dir, CoLSR tag)."""
    import numpy as np, torch
    import torch.nn.functional as F
    from torchvision.ops import roi_align
    from PIL import Image
    import cache_colsr_feats as CF
    od = colsr_dir(wd, base)
    os.makedirs(od, exist_ok=True)
    def stale(it):  # missing, or cropped at other ROIs
        p = f"{od}/{it['name']}.json"
        if not os.path.exists(p):
            return True
        rec = json.load(open(f"{wd}/crops/{it['name']}.json"))
        return json.load(open(p)).get('rois') != {mv: v['roi'] for mv, v in rec['variants'].items()}
    need = [it for it in items if stale(it)]
    if not need:
        return
    ckpt = json.load(open(f'{ROOT}/cache/{base}/meta.json'))['ckpt']
    wait_gpu(dev, 3.0)
    ex = CF.Extractor(ckpt, dev, od)
    print(f'CoLSR {base}: {ckpt} missing={len(ex.load_report["missing"])} unexpected={len(ex.load_report["unexpected"])} '
          f'caption={ex.caption!r}', flush=True)
    z = np.load(f'{ROOT}/cache/{base}_pca/pca.npz') if os.path.exists(f'{ROOT}/cache/{base}_pca/pca.npz') else None
    pca = {k: (torch.from_numpy(z[f'{k}_mean']).float().to(ex.device), torch.from_numpy(z[f'{k}_comp']).float().to(ex.device))
           for k in ('s4', 's8', 's16')} if z is not None else None
    with torch.no_grad():
        for it in need:
            rec = json.load(open(f"{wd}/crops/{it['name']}.json"))
            img = Image.open(f"{wd}/rgb/{it['name']}.png").convert('RGB')
            W, H = img.size
            t, _ = ex.transform(img, None)
            Hr, Wr = int(t.shape[1]), int(t.shape[2])
            maps, dets, info = ex.forward(t)
            mvs = sorted(rec['variants'])
            rois = torch.tensor([rec['variants'][mv]['roi'] for mv in mvs], dtype=torch.float32, device=ex.device)
            sx, sy = Wr / W, Hr / H
            rois_res = rois * torch.tensor([sx, sy, sx, sy], device=ex.device)
            arrs = dict(dets=dets.half().cpu().numpy())
            for k, g in (('s4', CF.G4), ('s8', CF.G8), ('s16', CF.G16)):
                c = CF.crop_level(F, roi_align, maps[k].float(), CF.STRIDES[k], rois_res, g, Hr, Wr)
                raw = c.half()  # the raw cache stores float16
                arrs[f'raw_{k}'] = raw.cpu().numpy()
                if pca is not None:  # == compress_cache.py
                    x = raw.float()
                    zero = (x.abs().sum(1, keepdim=True) == 0)
                    mean, comp = pca[k]
                    y = torch.einsum('kc,nchw->nkhw', comp, x - mean[None, :, None, None])
                    arrs[f'pca_{k}'] = y.masked_fill(zero, 0.0).half().cpu().numpy()
            np.savez(f"{od}/{it['name']}.npz", variants=np.array(mvs), **arrs)
            json.dump(dict(resized=[Wr, Hr], rois={mv: rec['variants'][mv]['roi'] for mv in mvs}, **info),
                      open(f"{od}/{it['name']}.json", 'w'))
            print(f"  colsr {it['name']}: {W}x{H}->{Wr}x{Hr} frame count(>{ex.box_threshold})={info['count']}", flush=True)
    del ex
    import gc
    gc.collect()  # forward hooks hold bound methods (extractor <-> model cycle)
    torch.cuda.empty_cache()


def tokens_dir(wd):
    return f'{wd}/tokens_released'


def run_token_stage(items, wd, dev, rq_k=0):
    """QSet inputs: build_tokens.TokExtractor (frozen released CoLSR, fp32) -> top-K queries of the frame + enc1/enc3/proj
    crops at every mask variant's ROI, PCA'd with cache/released_tokens/pca.npz (== the token cache)."""
    import numpy as np, torch
    from PIL import Image
    import build_tokens as BT
    od = tokens_dir(wd)
    os.makedirs(od, exist_ok=True)
    def stale(it):
        p = f"{od}/{it['name']}.json"
        if not os.path.exists(p):
            return True
        rec = json.load(open(f"{wd}/crops/{it['name']}.json"))
        j = json.load(open(p))
        return j.get('rois') != {mv: v['roi'] for mv, v in rec['variants'].items()} or bool(rq_k and j.get('rq_K') != rq_k)
    need = [it for it in items if stale(it)]
    if not need:
        return
    BT.set_fp32()
    meta = json.load(open(f'{ROOT}/cache/released_tokens/meta.json'))
    wait_gpu(dev, 3.0)
    ex = BT.TokExtractor(json.load(open(f'{ROOT}/cache/released/meta.json'))['ckpt'], dev, od)
    pca = BT.load_pca(f'{ROOT}/cache/released_tokens/pca.npz', ex.device)
    with torch.no_grad():
        for it in need:
            rec = json.load(open(f"{wd}/crops/{it['name']}.json"))
            img = Image.open(f"{wd}/rgb/{it['name']}.png").convert('RGB')
            W, H = img.size
            t, _ = ex.transform(img, None)
            Hr, Wr = int(t.shape[1]), int(t.shape[2])
            maps, tok, T = ex.forward(t)
            _, sel = BT.select_tokens(tok, meta['K'])
            mvs = sorted(rec['variants'])
            rois = torch.tensor([rec['variants'][mv]['roi'] for mv in mvs], dtype=torch.float32, device=ex.device)
            rois_res = rois * torch.tensor([Wr / W, Hr / H, Wr / W, Hr / H], device=ex.device)
            cr = BT.pca_crops(maps, rois_res, Hr, Wr, pca, BT.WRITE_KEYS)
            rq = {}
            if rq_k:  # QSet v2: per-ROI top-K queries per mask variant (build_tokens.select_roi_tokens == the rq cache)
                per = [BT.select_roi_tokens(tok, W, H, rec['variants'][mv]['roi'], rq_k) for mv in mvs]
                rq = {k: np.stack([p[1][k] for p in per]) for k in BT.RQ_KEYS}
                rq['rq_n'] = np.array([p[0] for p in per], np.int32)
            np.savez(f"{od}/{it['name']}.npz", variants=np.array(mvs), **sel, **rq, **{k: v.cpu().numpy() for k, v in cr.items()})
            json.dump(dict(resized=[Wr, Hr], rois={mv: rec['variants'][mv]['roi'] for mv in mvs}, T=T,
                           n_det=int((sel['q_score'][-1] > 0.23).sum()), **({'rq_K': rq_k} if rq_k else {})),
                      open(f"{od}/{it['name']}.json", 'w'))
            print(f"  tokens {it['name']}: {W}x{H}->{Wr}x{Hr} T {T} frame dets>0.23 {int((sel['q_score'][-1] > 0.23).sum())}", flush=True)
    del ex
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def wait_gpu(dev, need_gb):
    import torch
    while True:
        free, tot = torch.cuda.mem_get_info(torch.device(dev) if torch.device(dev).index is not None else torch.cuda.current_device())
        if free / 2 ** 30 >= need_gb:
            print(f'GPU {dev}: {free / 2**30:.1f} GiB free', flush=True)
            return
        print(f'GPU {dev}: only {free / 2**30:.1f} GiB free (need {need_gb}), waiting 180 s', flush=True)
        time.sleep(180)


# ============================================================================ head
def load_run(run, dev, rd=''):
    import torch
    import train_head as TH
    rd = rd or f'{ROOT}/runs/{run}'
    ck = torch.load(f'{rd}/best.pth', map_location='cpu')
    a = ck['args']
    if ck.get('kind') == 'qset':  # query-set head (train_qset.py) on the token cache
        import train_qset as TQ
        head = TQ.build_model(a, ck['T']).to(dev).eval()
        head.load_state_dict(ck['model'])
        return dict(kind='qset', ck=ck, args=a, head=head, tag='released_pca', base='released', epoch=ck.get('epoch'))
    if ck.get('kind') == 'side':  # side queries replayed through the frozen CoLSR decoder (train_side_queries.py)
        import train_side_queries as TSQ
        head = TSQ.SideFusion(ck['mode'], ck['tgt_mean']).to(dev).eval()
        head.load_state_dict(ck['model'])
        return dict(kind='side', ck=ck, args=a, head=head, tag='released_pca', base='released', epoch=ck.get('epoch'))
    if ck.get('kind') == 'strip':  # field-rectified 1-D strip head (train_strip.py) on cached-style crops
        import train_strip as TS
        head = TS.build_model(a).to(dev).eval()
        head.load_state_dict(ck['model'])
        return dict(kind='strip', ck=ck, args=a, head=head, tag='released_pca', base='released', epoch=ck.get('epoch'))
    if 'lora' in ck:  # Track 2: LoRA CoLSR + head (train_lora_head.py checkpoint)
        head = TH.FusionHead(cin=TH.cache_channels(a['pca_tag'])).to(dev).eval()
        head.load_state_dict(ck['head'])
        return dict(kind='lora', ck=ck, args=a, head=head, tag=a['pca_tag'], base=a['tag'], epoch=ck.get('epoch'))
    head = TH.FusionHead(use_sem=not a.get('no_sem'), use_field=not a.get('no_field'), cin=TH.cache_channels(a['tag'])).to(dev).eval()
    head.load_state_dict(ck['model'])
    base = a['tag'][:-4] if a['tag'].endswith('_pca') else a['tag']
    return dict(kind='head', ck=ck, args=a, head=head, tag=a['tag'], base=base, epoch=ck.get('epoch'))


def lora_feats(R, jobs, dev):
    """Track 2: live LoRA CoLSR (train_lora_head.LiveCoLSR + load_lora_state) -> live_crops -> pca_project, exactly the
    train_lora_head.head_batch path (no fp16 round trip). jobs = [(items, work dir)], one LiveCoLSR session.
    Returns {name: {variant: {s4,s8,s16} float32 numpy}}."""
    import gc
    import numpy as np, torch
    from PIL import Image
    import train_lora_head as TL
    a = R['args']
    wait_gpu(dev, 3.5)
    if not os.path.exists(a['ckpt']):  # Mayo runs record the share path; use the local copy of the same file
        a['ckpt'] = os.path.join(WORK, 'colsr_train', 'weights', os.path.basename(a['ckpt']))
    colsr = TL.LiveCoLSR(a['ckpt'], dev, a['r'], a['alpha'], a['lora_dropout'], a['first_lora_layer'], a['enc_ckpt'],
                         out_dir=f'{OUT}/_work/_lora_tmp')
    TL.load_lora_state(colsr.model, R['ck']['lora'])
    colsr.pca = TL.load_pca(a['pca_tag'], colsr.device)
    colsr.set_lora_train(False)
    out = {}
    with torch.no_grad():
        for it, wd in [(it, wd) for items, wd in jobs for it in items]:
            rec = json.load(open(f"{wd}/crops/{it['name']}.json"))
            img = Image.open(f"{wd}/rgb/{it['name']}.png").convert('RGB')
            W, H = img.size
            t, _ = colsr.transform(img, None)
            Hr, Wr = int(t.shape[1]), int(t.shape[2])
            maps = colsr.maps(t.to(colsr.device))
            mvs = sorted(rec['variants'])
            rois = torch.tensor([rec['variants'][mv]['roi'] for mv in mvs], dtype=torch.float32, device=colsr.device)
            cr = TL.pca_project(TL.live_crops(maps, rois, W, H, Hr, Wr), colsr.pca)
            out[it['name']] = {mv: {k: cr[k][j].float().cpu().numpy() for k in ('s4', 's8', 's16')} for j, mv in enumerate(mvs)}
            del maps, cr
    del colsr
    gc.collect()  # hooks hold bound methods (colsr <-> model cycle)
    torch.cuda.empty_cache()
    return out


def head_inputs(tag, W, H, roi, s4, s8, s16, dets, field):
    """train_head.StackSet.__getitem__ (train=False) on in-memory arrays -> the exact training batch for one stack."""
    import numpy as np
    import train_head as TH
    ds = TH.StackSet(tag, [0], [dict(roi=roi, frame_idx=0, points=[], count=1)], [dict(width=W, height=H)], False)
    ds.s4, ds.s8, ds.s16 = s4[None], s8[None], s16[None]
    ds.dets, ds.field = dets[None], field[None]
    ds.opened = True
    return ds[0]


def run_head(R, b, dev):
    import torch
    import train_head as TH
    with torch.no_grad():
        bb = {k: v[None].to(dev) for k, v in b.items()}
        out = R['head'](bb)
        prob = out['logits'].softmax(1)[0].cpu()
        top = prob.topk(3)
        return dict(cls=int(prob.argmax()) + 1, conf=float(prob.max()),
                    top3=[(int(i) + 1, round(float(p), 3)) for p, i in zip(top.values, top.indices)],
                    dsum=float(out['dens'].sum()), peaks=int(TH.peaks(out['cen'])[0]),
                    dens=out['dens'][0, 0].cpu().numpy(), cen=out['cen'][0, 0].sigmoid().cpu().numpy())


def qset_rq_k(R):
    """QSet v2 runs trained on a per-ROI query cache (--rq TAG) need the same per-ROI selection on real frames."""
    if R.get('kind') != 'qset' or not R['args'].get('rq'):
        return 0
    return json.load(open(f"{ROOT}/cache/{R['args']['rq']}/meta.json"))['K']


def qset_inputs(W, H, roi, tz, j, cz, jc, field, args=None):
    """train_qset.QSetData.__getitem__ (train=False) on in-memory 1-frame / 1-row arrays -> the exact training item."""
    import train_qset as TQ
    import build_tokens as BT
    args = args or {}
    src = {k: tz[k][None] for k in ('q_hs', 'q_box', 'q_ref', 'q_score', 'q_score_lab', 'q_tok', 'q_enc_hs', 'q_enc_box', 'q_enc_score')}
    src.update(s4=cz['pca_s4'][jc][None], enc5_s8=cz['pca_s8'][jc][None], enc5_s16=cz['pca_s16'][jc][None],
               dets=cz['dets'][None], field=field[None], **{k: tz[k][j][None] for k in BT.WRITE_KEYS})
    if args.get('rq'):  # per-ROI queries of this variant (row 0)
        src.update({k: tz[k][j][None] for k in BT.RQ_KEYS + ('rq_n',)})
    ds = TQ.QSetData([0], [dict(roi=roi, frame_idx=0, points=[], count=1)], [dict(width=W, height=H)], False, src=src,
                     qmax=args.get('qmax', TQ.QMAX), opts=TQ.data_opts(args, None))
    return ds[0]


def run_qset(R, b, dev):
    import numpy as np, torch
    with torch.no_grad():
        o = R['head']({k: v[None].to(dev) for k, v in b.items()})
        prob = o['logits'].softmax(1)[0].cpu()
        top = prob.topk(3)
        p = o['p'][0].cpu().numpy()
        pt = o['layers'][-1]['pt'][0].cpu().numpy()
        cen = np.zeros((96, 96), np.float32)  # contact sheet: set points with p > 0.5 drawn as 'peaks'
        for (u, v), pp in zip(pt, p):
            if pp > 0.5 and 0 <= u < 1 and 0 <= v < 1:
                cen[int(v * 96), int(u * 96)] = 1.0
        return dict(cls=int(prob.argmax()) + 1, conf=float(prob.max()),
                    top3=[(int(i) + 1, round(float(q), 3)) for q, i in zip(top.values, top.indices)],
                    dsum=float(o['dens'].sum()), peaks=int((p > 0.5).sum()), set=float(o['setsum'][0]),
                    nq=int(b['q_mask'].sum()), dens=o['dens'][0, 0].cpu().numpy(), cen=cen)


def strip_inputs(W, H, roi, tz, jt, cz, jc, field, args):
    """train_strip.StripData.__getitem__ (train=False) on in-memory 1-frame / 1-row arrays -> the exact training item."""
    import train_strip as TS
    src = dict(field=field[None], dets=cz['dets'][None])
    if not args.get('no_sem'):
        src.update(s4=cz['pca_s4'][jc][None], enc5_s8=cz['pca_s8'][jc][None], enc5_s16=cz['pca_s16'][jc][None],
                   **{f'{k}_{lv}': tz[f'{k}_{lv}'][jt][None] for k in ('enc1', 'enc3', 'proj') for lv in ('s8', 's16')})
    if args.get('query'):  # STRIP --query: the frame's top-K queries (same arrays as the token cache, frame index 0)
        src.update({k: tz[k][None] for k in ('q_box', 'q_score', 'q_hs')})
    ds = TS.StripData([0], [dict(roi=roi, frame_idx=0, points=[], count=1)], [dict(width=W, height=H)], False,
                      use_sem=not args.get('no_sem'), axis=args.get('axis', 'field'), src=src, use_query=bool(args.get('query')))
    return ds[0]


def run_strip(R, b, dev):
    """StripHead readouts; dens / cen for the contact sheet = the 1-D density / centre prob back-projected onto the G4 grid."""
    import numpy as np, torch
    import train_strip as TS
    with torch.no_grad():
        bb = {k: v[None].to(dev) for k, v in b.items()}
        o = R['head'](bb)
        rd = TS.readouts(o)[0]
        d1, c1 = o['dens'][0].cpu().numpy(), o['cen'][0].sigmoid().cpu().numpy()
    th = b['theta'].numpy().astype(np.float64)
    g = (np.arange(96) + 0.5) / 96 * 2 - 1
    gx, gy = np.meshgrid(g, g)
    st = np.linalg.solve(th[:, :2], np.stack([gx.ravel() - th[0, 2], gy.ravel() - th[1, 2]]))  # ROI-normalised -> strip-normalised
    vb = np.floor((st[0] + 1) / 2 * TS.V).astype(int).reshape(96, 96)
    ok = (vb >= 0) & (vb < TS.V)
    dens, cen = np.zeros((96, 96), np.float32), np.zeros((96, 96), np.float32)
    dens[ok], cen[ok] = d1[vb[ok]], c1[vb[ok]]
    return dict(rd, dens=dens * (b['field'][5].numpy()[::4, ::4] > 0), cen=np.zeros((96, 96), np.float32), cen_strip=cen)


class SideCtx:
    """Live frozen CoLSR for side-query runs: per-frame decoder inputs (fp32, cached in memory) + the SideDecoder."""

    def __init__(self, dev):
        import train_side_queries as TSQ
        wait_gpu(dev, 3.0)  # same as the token stage (one CoLSR forward at 1333x750 + ~33 MB of frame inputs)
        self.TSQ = TSQ
        self.ex = TSQ.colsr_extractor(json.load(open(f'{ROOT}/cache/released/meta.json'))['ckpt'], dev, f'{OUT}/_work/side_tmp')
        self.dec = TSQ.SideDecoder(self.ex.model)
        self.fins = {}

    def fin(self, rgb_path):  # one frame kept (its mask variants are scored back to back; ~33 MB of GPU tensors per frame)
        if rgb_path not in self.fins:
            from PIL import Image
            self.fins.clear()
            t, _ = self.ex.transform(Image.open(rgb_path).convert('RGB'), None)
            self.fins[rgb_path] = self.ex.frame_inputs(t)
        return self.fins[rgb_path]


def run_side(R, ctx, rgb_path, W, H, roi, field):
    o = ctx.TSQ.infer_stack(R['head'], ctx.dec, ctx.fin(rgb_path), field, roi, W, H)
    o.pop('geo', None)
    return o


def dsum_pm(dens, mask_crop):
    """Kimi's masked readout: predicted density (G4 96x96) x the variant's target mask (384 crop -> 96 by max-pool,
    dilated by 4 cells = 16 px at 384 = the density's 3 sigma) summed. None if the head has no 96x96 density."""
    import numpy as np, torch, torch.nn.functional as F
    if dens is None or np.shape(dens) != (96, 96):
        return None
    m = torch.from_numpy((np.asarray(mask_crop) > 0).astype(np.float32))[None, None]
    m = F.max_pool2d(F.max_pool2d(m, 4), 9, 1, 4)[0, 0].numpy()
    return float((np.asarray(dens, np.float32) * m).sum())


def colsr_only(dets, W, H, roi, mask_crop, thr):
    """== scripts/baseline_colsr.py per-stack rule."""
    import numpy as np, cv2
    GF = 384
    x0, y0, x1, y1 = roi
    side = x1 - x0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    m = cv2.dilate(mask_crop, k) > 127
    d = dets.astype(np.float32)
    sel = d[:, 4] > thr
    u = ((d[sel, 0] * W - x0) / side * GF).astype(int)
    v = ((d[sel, 1] * H - y0) / side * GF).astype(int)
    ok = (u >= 0) & (u < GF) & (v >= 0) & (v < GF)
    return int(m[v[ok], u[ok]].sum()), (u[ok], v[ok], m[v[ok], u[ok]])


# ============================================================================ visualisation
def s8_scale(tag):
    """Fixed colour scale for the top-3 PCA channels of s8 from 200 training rows (real and synthetic on one scale)."""
    import numpy as np
    import train_head as TH
    c4, c8, c16 = TH.cache_channels(tag)
    if not os.path.exists(f'{ROOT}/cache/{tag}/s8.f16'):  # node eval bundle ships no s8 cache: fixed scale (contact sheet only)
        return np.full(3, -3.0, np.float32), np.full(3, 3.0, np.float32)
    n = sum(1 for _ in open(f'{ROOT}/index/stacks.jsonl'))
    mm = np.memmap(f'{ROOT}/cache/{tag}/s8.f16', np.float16, 'r', shape=(n, c8, 48, 48))
    rows = np.sort(np.random.default_rng(0).choice(n, 200, replace=False))
    X = np.asarray(mm[rows, :3], np.float32).transpose(1, 0, 2, 3).reshape(3, -1)
    X = X[:, np.abs(X).sum(0) > 0]
    return np.percentile(X, 1, 1), np.percentile(X, 99, 1)


def tile_row(rgb_crop, field_u8, s8, dens, cen, dets_uvm, txt, sc, T=256):
    import numpy as np, cv2
    S = 384
    m = field_u8[5] > 0
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    a = rgb_crop.copy()
    cv2.drawContours(a, cs, -1, (0, 255, 0), 1)
    u, v, inm = dets_uvm
    for uu, vv, ii in zip(u, v, inm):
        cv2.circle(a, (int(uu), int(vv)), 4, (0, 0, 255) if ii else (160, 160, 160), -1, cv2.LINE_AA)
    c2 = field_u8[0].astype(np.float32) / 127.5 - 1; s2 = field_u8[1].astype(np.float32) / 127.5 - 1
    th = 0.5 * np.arctan2(s2, c2); coh = np.clip(np.hypot(c2, s2), 0, 1)
    hsv = np.stack([((th % np.pi) / np.pi * 179).astype(np.uint8), (coh * 255).astype(np.uint8), np.full(th.shape, 255, np.uint8)], -1)
    b = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    g = cv2.cvtColor(field_u8[4], cv2.COLOR_GRAY2BGR)
    g[..., 0] = np.maximum(g[..., 0], (field_u8[3] > 0) * 140).astype(np.uint8)
    cv2.drawContours(g, cs, -1, (0, 255, 0), 1)
    lo, hi = sc
    p = np.clip((s8[:3].transpose(1, 2, 0) - lo) / (hi - lo + 1e-9), 0, 1)
    p[np.abs(s8).sum(0) == 0] = 0
    p = cv2.resize((p * 255).astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST)
    cv2.drawContours(p, cs, -1, (255, 255, 255), 1)
    dn = cv2.resize(dens / max(float(dens.max()), 1e-6), (S, S), interpolation=cv2.INTER_LINEAR)
    hm = cv2.applyColorMap((dn * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    e = cv2.addWeighted(rgb_crop, 0.45, hm, 0.55, 0)
    cv2.drawContours(e, cs, -1, (0, 255, 0), 1)
    import torch, torch.nn.functional as F
    ct = torch.from_numpy(cen)[None, None]
    pk = ((ct == F.max_pool2d(ct, 3, 1, 1)) & (ct > 0.3))[0, 0].nonzero().numpy()
    for (yy, xx) in pk:
        cv2.circle(e, (int((xx + 0.5) * S / 96), int((yy + 0.5) * S / 96)), 3, (255, 255, 0), 1, cv2.LINE_AA)
    pan = [cv2.resize(x, (T, T), interpolation=cv2.INTER_AREA) for x in (a, b, g, p, e)]
    row = np.hstack(pan)
    for j, line in enumerate(txt):
        y = 14 + 15 * j
        cv2.putText(row, line, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(row, line, (4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(row, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(40, 40, 40))


# ============================================================================ main
def selfcheck_items(n_per=1):
    """Synthetic val stacks (count 8-13, first by uid per dataset) through the real-frame path with their GT mask."""
    stacks = load_jsonl(f'{ROOT}/index/stacks.jsonl')
    frames = load_jsonl(f'{ROOT}/index/frames.jsonl')
    items = []
    for ds in ('c2k', 'n20', 'o400', 'out'):
        cand = sorted([(s['uid'], r) for r, s in enumerate(stacks) if s['dataset'] == ds and s['split'] != 'train'
                       and 8 <= s['count'] <= 13])
        for uid, r in cand[:n_per]:
            s = stacks[r]; fr = frames[s['frame_idx']]
            items.append(dict(name='syn_' + uid.replace('/', '_').replace('#', '_'), src=fr['rgb'], row=r, uid=uid,
                              count=s['count'], frame_idx=s['frame_idx'],
                              gt=dict(masks=os.path.join(os.path.dirname(fr['rgb']), 'masks.npz'), members=s['members'])))
    return items, stacks, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='P1a_all_released_s0')
    ap.add_argument('--frames', default=','.join(ORDER))
    ap.add_argument('--run-dir', default='', help='checkpoint dir if not runs/<run> (outputs still go to real_eval/<run>)')
    ap.add_argument('--device', default='cuda:0')
    ap.add_argument('--selfcheck', action='store_true')
    ap.add_argument('--stage', default='')
    ap.add_argument('--job', default='')
    a = ap.parse_args()
    if a.stage == 'field':
        return field_stage(a.job)
    import numpy as np, torch, cv2
    sys.path.insert(0, SCRIPTS)
    torch.set_num_threads(NW)
    torch.backends.cudnn.allow_tf32 = False  # CoLSR fp32 everywhere (WORKLOG 15:05)
    torch.backends.cuda.matmul.allow_tf32 = False
    import train_head as TH
    from build_field_cache import crop_cont
    dev = a.device
    polys = json.load(open(f'{OUT}/polygons.json'))['frames']
    fl = a.frames.split(',')
    wd = f'{OUT}/_work/s{SIZE[0]}'
    items = [dict(name=f, src=REAL.format(f), size=list(SIZE), src_wh=list(SRC_SIZE), poly=polys[f]['poly']) for f in fl]
    t0 = time.time()
    run_field_stage(items, wd)
    print(f'field stage ok ({time.time() - t0:.0f} s)', flush=True)
    R = load_run(a.run, dev, a.run_dir)
    print(f"run {a.run}: kind {R['kind']} tag {R['tag']} epoch {R['epoch']}", flush=True)
    run_colsr_stage(items, wd, R['base'], dev)  # frozen features (Track 1) / frozen dets (both tracks)
    if R['kind'] in ('qset', 'strip'):
        run_token_stage(items, wd, dev, qset_rq_k(R))
    side_ctx = SideCtx(dev) if R['kind'] == 'side' else None
    sc_items, stacks, frames = (selfcheck_items() if a.selfcheck else ([], None, None))
    swd = f'{OUT}/_work/selfcheck'
    if sc_items:
        run_field_stage(sc_items, swd)
        run_colsr_stage(sc_items, swd, R['base'], dev)
        if R['kind'] in ('qset', 'strip'):
            run_token_stage(sc_items, swd, dev, qset_rq_k(R))
    live = lora_feats(R, [(items, wd), (sc_items, swd)], dev) if R['kind'] == 'lora' else None
    sc = s8_scale(R['tag'])
    thr = COLSR_THR[R['base']]
    od = f"{OUT}/{a.run}"
    os.makedirs(od, exist_ok=True)

    def infer(it, w):
        rec = json.load(open(f"{w}/crops/{it['name']}.json"))
        fz = np.load(f"{w}/crops/{it['name']}.npz")
        cz = np.load(f"{colsr_dir(w, R['base'])}/{it['name']}.npz")
        mvs = list(cz['variants'])
        W, H = rec['W'], rec['H']
        rgb = cv2.imread(f"{w}/rgb/{it['name']}.png")
        res = {}
        for mv in rec['variants']:
            j = mvs.index(mv)
            roi = rec['variants'][mv]['roi']
            field = fz[f'field_{mv}']
            if R['kind'] == 'lora':
                f = live[it['name']][mv]
                s4, s8, s16 = f['s4'], f['s8'], f['s16']
            elif R['tag'].endswith('_pca'):
                s4, s8, s16 = cz['pca_s4'][j], cz['pca_s8'][j], cz['pca_s16'][j]
            else:
                s4, s8, s16 = cz['raw_s4'][j], cz['raw_s8'][j], cz['raw_s16'][j]
            if R['kind'] == 'qset':
                tz = np.load(f"{tokens_dir(w)}/{it['name']}.npz")
                b = qset_inputs(W, H, roi, tz, list(tz['variants']).index(mv), cz, j, field, R['args'])
                o = run_qset(R, b, dev)
            elif R['kind'] == 'side':
                o = run_side(R, side_ctx, f"{w}/rgb/{it['name']}.png", W, H, roi, field)
                b = {}
            elif R['kind'] == 'strip':
                tz = np.load(f"{tokens_dir(w)}/{it['name']}.npz")
                b = strip_inputs(W, H, roi, tz, list(tz['variants']).index(mv), cz, j, field, R['args'])
                o = run_strip(R, b, dev)
            else:
                b = head_inputs(R['tag'], W, H, roi, s4, s8, s16, cz['dets'], field)
                o = run_head(R, b, dev)
            co, uvm = colsr_only(cz['dets'], W, H, roi, field[5], thr)
            # real 2-D densities only: STRIP's 'dens' is its 1-D strip density back-projected per bin (sum is not a count)
            o['dsum_pm'] = dsum_pm(o.get('dens'), field[5]) if R['kind'] in ('head', 'lora', 'qset') else None
            crop = np.clip(crop_cont(rgb.astype(np.float32), roi), 0, 255).astype(np.uint8)
            res[mv] = dict(o=o, colsr_only=co, uvm=uvm, crop=crop, field=field, s8=np.asarray(s8, np.float32), roi=roi,
                           stats=rec['variants'][mv], heat_max=float(b['heat'].max()) if 'heat' in b else 0.0)
        return res

    rows, tiles = [], []
    for it in items:
        f = it['name']
        res = infer(it, wd)
        st = res['fg']['stats']
        mv = 'fg' if st['largest_cc_frac'] >= CC_MIN_FRAC else 'poly'
        r, rp = res[mv], res['poly' if mv == 'fg' else 'fg']
        o = r['o']
        rows.append(dict(frame=f, group=GROUP[f], truth=TRUTH[f], scored=f in SCORED, mask=mv, cls=o['cls'], conf=round(o['conf'], 3),
                         top3=' '.join(f'{k}:{p:.2f}' for k, p in o['top3']), dsum=round(o['dsum'], 2), peaks=o['peaks'],
                         colsr_only=r['colsr_only'], roi_side=r['stats']['side'],
                         **{f'{k}_{v}': x for v in ('fg', 'poly') for k, x in (
                             ('cls', res[v]['o']['cls']), ('conf', round(res[v]['o']['conf'], 3)), ('dsum', round(res[v]['o']['dsum'], 2)),
                             ('peaks', res[v]['o']['peaks']), ('colsr', res[v]['colsr_only']))},
                         fg_frac_of_poly=st.get('frac_of_poly'), fg_cc_ge50=st['n_cc_ge50'], fg_largest_cc=st['largest_cc_frac'],
                         side_fg=res['fg']['stats']['side'], side_poly=res['poly']['stats']['side'],
                         heat_max=round(r['heat_max'], 3),
                         **({'dsum_pm': round(o['dsum_pm'], 2), 'dsum_pm_fg': round(res['fg']['o']['dsum_pm'], 2),
                             'dsum_pm_poly': round(res['poly']['o']['dsum_pm'], 2)} if o.get('dsum_pm') is not None else {}),
                         **({'set': round(o['set'], 2), 'set_fg': round(res['fg']['o']['set'], 2), 'set_poly': round(res['poly']['o']['set'], 2),
                             'nq_fg': res['fg']['o']['nq'], 'nq_poly': res['poly']['o']['nq']} if 'set' in o else {}),
                         **({'strip': o['strip'], 'strip_fg': res['fg']['o']['strip'], 'strip_poly': res['poly']['o']['strip'],
                             'coral_fg': res['fg']['o']['coral'], 'coral_poly': res['poly']['o']['coral']} if 'strip' in o else {})))
        txt = [f"{f} [{GROUP[f]}] truth {TRUTH[f]}  mask={mv} side {r['stats']['side']:.0f}px",
               f"cls {o['cls']} ({o['conf']:.2f})  top3 " + ' '.join(f'{k}:{p:.2f}' for k, p in o['top3']),
               f"dsum {o['dsum']:.1f}  peaks {o['peaks']}  colsr>{thr} {r['colsr_only']}  | alt-mask cls {rp['o']['cls']}"
               + (f"  set {o['set']:.1f}" if 'set' in o else '') + (f"  strip {o['strip']}" if 'strip' in o else '')]
        tiles.append(tile_row(r['crop'], r['field'], r['s8'], o['dens'], o['cen'], r['uvm'], txt, sc))
        print(f"{f} truth {TRUTH[f]:2d} mask {mv:4s} cls {o['cls']:2d} ({o['conf']:.2f}) dsum {o['dsum']:5.1f} peaks {o['peaks']:2d} "
              f"colsr {r['colsr_only']:2d} | alt cls {rp['o']['cls']}" + (f" | set {o['set']:.2f} (alt {rp['o']['set']:.2f})" if 'set' in o else '')
              + (f" | strip {o['strip']} (alt {rp['o']['strip']}) coral {o['coral']}" if 'strip' in o else ''), flush=True)
    # selfcheck: inputs vs the training caches, head vs best_val_preds
    scj = []
    if sc_items:
        n = len(stacks)
        c4, c8, c16 = TH.cache_channels(R['tag'])
        fmm = np.memmap(f'{ROOT}/cache/field/field.u8', np.uint8, 'r', shape=(n, 6, 384, 384))
        cmm = {k: np.memmap(f"{ROOT}/cache/{R['tag']}/{k}.f16", np.float16, 'r', shape=(n, c, g, g))
               for k, c, g in (('s4', c4, 96), ('s8', c8, 48), ('s16', c16, 24))}
        dmm = np.memmap(f"{ROOT}/cache/{R['tag']}/dets.f16", np.float16, 'r', shape=(len(frames), 900, 5))
        vp = {}
        vpp = f"{a.run_dir or ROOT + '/runs/' + a.run}/best_val_preds.jsonl"
        if os.path.exists(vpp):
            vp = {p['row']: p for p in load_jsonl(vpp)}
        for it in sc_items:
            res = infer(it, swd)['gt']
            r_ = it['row']
            fc = np.asarray(fmm[r_]).astype(np.int16)
            fdif = np.abs(res['field'].astype(np.int16) - fc)
            cz = np.load(f"{colsr_dir(swd, R['base'])}/{it['name']}.npz")
            j = list(cz['variants']).index('gt')
            feat = {}
            for k in ('s4', 's8', 's16'):
                mine = (live[it['name']]['gt'][k] if live is not None else
                        (cz[f'pca_{k}'][j] if R['tag'].endswith('_pca') else cz[f'raw_{k}'][j])).astype(np.float32)
                ref = np.asarray(cmm[k][r_], np.float32)
                feat[k] = dict(max_abs=float(np.abs(mine - ref).max()), ref_absmax=float(np.abs(ref).max()),
                               rel=float(np.abs(mine - ref).max() / (np.abs(ref).max() + 1e-9)))
            ddif = float(np.abs(cz['dets'].astype(np.float32) - np.asarray(dmm[it['frame_idx']], np.float32)).max())
            tokchk = None
            if R['kind'] in ('qset', 'strip'):  # token stage vs cache/released_tokens (same frame / row)
                import build_tokens as BT
                tm = json.load(open(f'{ROOT}/cache/released_tokens/meta.json'))
                tmm = lambda k: np.memmap(f'{ROOT}/cache/released_tokens/{k}', tm['files'][k]['dtype'], 'r', shape=tuple(tm['files'][k]['shape']))  # noqa: E731
                tz = np.load(f"{tokens_dir(swd)}/{it['name']}.npz")
                jt = list(tz['variants']).index('gt')
                fi_ = it['frame_idx']
                cb, cs = np.asarray(tmm('q_box.f32')[fi_, -1]), np.asarray(tmm('q_score.f32')[fi_, -1])
                mb, ms = tz['q_box'][-1], tz['q_score'][-1]
                dist = np.abs(mb[:, None] - cb[None]).max(-1) + np.abs(ms[:, None] - cs[None])
                jm = dist.argmin(1); det = ms > 0.23
                tokchk = dict(box_maxd_det=float(np.abs(mb[det] - cb[jm[det]]).max()) if det.any() else 0.0,
                              score_maxd_det=float(np.abs(ms[det] - cs[jm[det]]).max()) if det.any() else 0.0,
                              same_index_frac=float((tz['q_idx'] == np.asarray(tmm('q_idx.i16')[fi_])).mean()),
                              crops={k: float(np.abs(tz[k][jt].astype(np.float32) - np.asarray(tmm(f'{k}.f16')[r_], np.float32)).max()
                                              / (np.abs(np.asarray(tmm(f'{k}.f16')[r_], np.float32)).max() + 1e-9)) for k in BT.WRITE_KEYS})
            o = res['o']
            p = vp.get(r_)
            rec = dict(uid=it['uid'], row=r_, count=it['count'], roi_mine=res['roi'], roi_index=stacks[r_]['roi'],
                       field_max_abs_diff_per_ch=[int(fdif[c].max()) for c in range(6)],
                       field_frac_px_diff_per_ch=[round(float((fdif[c] > 0).mean()), 5) for c in range(6)],
                       feat=feat, dets_max_abs_diff=ddif, cls=o['cls'], dsum=round(o['dsum'], 3), peaks=o['peaks'],
                       colsr_only=res['colsr_only'], val_pred=(dict(cls=p['cls'], dsum=round(p['dsum'], 3), peaks=p['peaks'],
                                                                     **({'set': round(p['set'], 3)} if 'set' in p else {}),
                                                                     **({'strip': p['strip']} if 'strip' in p else {})) if p else None),
                       **({'set': round(o['set'], 3), 'tokens': tokchk} if 'set' in o else {}),
                       **({'strip': o['strip'], 'tokens': tokchk} if 'strip' in o else {}))
            scj.append(rec)
            print('selfcheck', json.dumps(rec), flush=True)
            txt = [f"SYNTH {it['uid'][:44]} truth {it['count']} (GT mask) side {res['stats']['side']:.0f}px",
                   f"cls {o['cls']} ({o['conf']:.2f})  top3 " + ' '.join(f'{k}:{pp:.2f}' for k, pp in o['top3']),
                   f"dsum {o['dsum']:.1f}  peaks {o['peaks']}  colsr>{thr} {res['colsr_only']}" + (f"  | val_pred cls {p['cls']}" if p else '')]
            tiles.append(tile_row(res['crop'], res['field'], res['s8'], o['dens'], o['cen'], res['uvm'], txt, sc))
        json.dump(scj, open(f'{od}/selfcheck.json', 'w'), indent=1)
    # table + metrics
    keys = list(rows[0].keys())
    with open(f'{od}/table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
    def metr(rs, key):
        e = np.array([(round(r[key]) if key.startswith(('dsum', 'set')) else r[key]) - r['truth'] for r in rs])
        return dict(n=len(rs), mae=round(float(np.abs(e).mean()), 3), exact=round(float((e == 0).mean()), 3), bias=round(float(e.mean()), 3))
    summ = {}
    for name, sel in (('built13', lambda r: r['group'] == 'built13'), ('control8_0579', lambda r: r['frame'] == '0579'),
                      ('scored14', lambda r: r['scored']), ('report_0496', lambda r: r['frame'] == '0496'),
                      ('hand', lambda r: r['group'] == 'hand')):
        rs = [r for r in rows if sel(r)]
        if rs:
            summ[name] = {k: metr(rs, k) for k in ('cls', 'dsum', 'peaks', 'colsr_only', 'cls_fg', 'cls_poly', 'dsum_fg',
                                                   'dsum_poly', 'colsr_fg', 'colsr_poly', 'peaks_fg', 'peaks_poly', 'set', 'set_fg', 'set_poly',
                                                   'strip', 'strip_fg', 'strip_poly', 'coral_fg', 'coral_poly',
                                                   'dsum_pm', 'dsum_pm_fg', 'dsum_pm_poly')
                          if k in rs[0]}
    json.dump(dict(run=a.run, kind=R['kind'], tag=R['tag'], epoch=R['epoch'], size=SIZE, cc_min_frac=CC_MIN_FRAC,
                   colsr_thr=thr, summary=summ, rows=rows, selfcheck=scj), open(f'{od}/results.json', 'w'), indent=1)
    head = np.zeros((40, tiles[0].shape[1], 3), np.uint8)
    for j, line in enumerate([f"{a.run} ({R['kind']}, {R['tag']}, best ep {R['epoch']}) on real AccurateCountRaw frames @ {SIZE[0]}x{SIZE[1]}",
                              f"RGB crop + target mask (green) + CoLSR dets>{thr} (red in mask, grey out) | field HSV (hue theta, sat coh) | "
                              "grey L + fg_chroma (blue) + mask | s8 PCA ch0-2 (training colour scale) | density map + centre peaks (cyan)"]):
        cv2.putText(head, line, (6, 15 + 17 * j), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imwrite(f'{od}/contact_sheet.jpg', np.vstack([head] + tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    for k, v in summ.items():
        print(k, ' | '.join(f"{kk} mae {vv['mae']:.2f} ex {vv['exact']:.2f}" for kk, vv in v.items()))
    print(f'wrote {od}/table.csv, results.json, contact_sheet.jpg ({time.time() - t0:.0f} s)')


if __name__ == '__main__':
    main()
