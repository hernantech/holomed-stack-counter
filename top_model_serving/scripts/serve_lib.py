"""Shared bits for the top_model serving checks: the model list, the 3 smoke frames, and the live-app stack grouping/IoU.

Read-only use of the live app code: live_masks.stack_components / region_mask and rfdetr_post are imported from
deployment/quinn_quentin_pool_v1/code (not edited).
"""
import json, os, sys

DEP = os.environ.get('CF_DEPLOYMENT', os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
TOP = f'{DEP}/top_model'
SERVE = f'{DEP}/top_model_serving'
QQ = f'{DEP}/quinn_quentin_pool_v1/code'
DATA = f'{DEP}/data/real_v2'
FRAMES = ('0496', '0579', '0868')          # the 5 / 8 / 13 stacks
STACK = {'0496': 5, '0579': 8, '0868': 13}
OLD_IOU = {'0496': 0.6055, '0579': 0.719, '0868': 0.7536}   # 432 7-class ONNX, 'autoall' rule (jetson/masks_rfdetr2/masks.csv)
TAU = 0.385

# id, label, folder, file, res, role, deployable
MODELS = [
    ('k1_r1296_L1', 'K1 r1296, fold L1 (held out 041+042), seed 42', '1_k1_r1296_1296px', 'L1_s42_final_ema.pth', 1296, 'single', False),
    ('k1_r1296_L2', 'K1 r1296, fold L2 (held out 040), seed 42', '1_k1_r1296_1296px', 'L2_s42_final_ema.pth', 1296, 'single', False),
    ('z1_global_L1', 'Z1 global = T1s run1, fold L1', '2_z1_zoom_crop_specialist', 'global_T1s_run1_L1_final_ema.pth', 864, 'z1_global', False),
    ('z1_global_L2', 'Z1 global = T1s run1, fold L2', '2_z1_zoom_crop_specialist', 'global_T1s_run1_L2_final_ema.pth', 864, 'z1_global', False),
    ('z1_spec_L1', 'Z1 crop specialist, fold L1, seed 42', '2_z1_zoom_crop_specialist', 'specialist_L1_s42_final_ema.pth', 864, 'z1_specialist', False),
    ('z1_spec_L2', 'Z1 crop specialist, fold L2, seed 42', '2_z1_zoom_crop_specialist', 'specialist_L2_s42_final_ema.pth', 864, 'z1_specialist', False),
    ('ctrl3k_L1', 'Ctrl3k (T1s recipe, 3k steps), fold L1, seed 42', '3_ctrl3k_t1s_recipe_3k', 'L1_s42_final_ema.pth', 864, 'single', False),
    ('ctrl3k_L2', 'Ctrl3k (T1s recipe, 3k steps), fold L2, seed 42', '3_ctrl3k_t1s_recipe_3k', 'L2_s42_final_ema.pth', 864, 'single', False),
    ('t1s_all', 'T1s-all 6k (currently deployed segcls model)', '4_t1s_all_deployed_6k', 'ALL_final_ema.pth', 864, 'single', True),
    ('t1s_all_nop1_3k', 'T1s-all-nop1-3k (candidate, not recommended)', '5_t1s_all_nop1_3k_candidate', 'ALL_final_ema.pth', 864, 'single', True),
]
KEYS = ('id', 'label', 'folder', 'file', 'res', 'role', 'deployable')


def models(ids=None):
    out = [dict(zip(KEYS, m)) for m in MODELS]
    for m in out:
        m['pth'] = f"{TOP}/{m['folder']}/{m['file']}"
        m['onnx'] = f"{SERVE}/onnx/{m['folder']}/{m['file'].replace('.pth', '')}.onnx"
    return [m for m in out if not ids or m['id'] in ids]


def live():
    """(live_masks, rfdetr_post) from the pool_v1 code dir, read-only."""
    if QQ not in sys.path:
        sys.path.insert(0, QQ)
    os.environ.setdefault('HOLOMED_NO_VPI', '1')
    import live_masks as LM, rfdetr_post as RP
    return LM, RP


def set_post(RP, res, classes=('instrument',)):
    """Point rfdetr_post at a model (module globals are read at call time; same effect as HOLOMED_RES / HOLOMED_CLASSES)."""
    RP.RES, RP.CLASSES, RP.NUM_CLASSES = int(res), list(classes), len(classes)


def truth():
    import numpy as np, cv2
    LM, _ = live()
    polys = json.load(open(f'{DATA}/polygons.json'))['frames']
    reg = {k: LM.region_mask(polys[k]['poly']) for k in FRAMES}
    ex = {k: np.load(f'{DATA}/exact/ids_s1920_{k}.npz')['ids'] == 1 for k in FRAMES}
    bgr = {k: cv2.imread(f'{DATA}/frames1080/AccurateCountRaw_{k}.png', cv2.IMREAD_COLOR) for k in FRAMES}
    return reg, ex, bgr


def score_frame(inst, region, exact, tau=TAU):
    """inst = rfdetr_post-style dicts (score, name, mask bool 1080p). Live grouping (stack_components over every class, the
    'autoall' rule): the component overlapping the stack region most; plus 'any' (instances >= 50 % inside the region)."""
    import numpy as np
    LM, _ = live()
    inst = [d for d in inst if d['score'] >= tau and d['mask'] is not None]
    names = tuple(sorted({d['name'] for d in inst})) or ('instrument',)
    comps = LM.stack_components(inst, names)
    best = max(comps, key=lambda c: int((c & region).sum()), default=None)
    C = (best > 0) if best is not None and (best & region).sum() > 0 else np.zeros(region.shape, bool)
    E = exact
    inter, uni = int((C & E).sum()), int((C | E).sum())
    # instances belonging to the stack component (>= 50 % of their area inside it)
    mem = [d for d in inst if C.any() and (d['mask'] & C).sum() >= 0.5 * max(1, d['mask'].sum())]
    inreg = [d for d in inst if (d['mask'] & (region > 0)).sum() >= 0.5 * max(1, d['mask'].sum())]
    A = np.zeros(region.shape, bool)
    for d in inreg:
        A |= d['mask']
    # comps touching the stack component's neighbourhood but separate = the stack did not merge with them
    return dict(iou=round(inter / max(1, uni), 4), prec=round(inter / max(1, int(C.sum())), 4), rec=round(inter / max(1, int(E.sum())), 4),
                area=int(C.sum()), exact_area=int(E.sum()), n_comps=len(comps), n_inst=len(inst), n_members=len(mem),
                n_inst_in_region=len(inreg), member_scores=[round(d['score'], 3) for d in sorted(mem, key=lambda d: -d['score'])],
                iou_any=round(int((A & E).sum()) / max(1, int((A | E).sum())), 4)), C, mem
