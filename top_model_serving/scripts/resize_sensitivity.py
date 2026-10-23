"""How much does the input resize method move the smoke result? One model, the 3 frames, 4 resizes -> same torch net + rfdetr_post decode.
  OMP_NUM_THREADS=4 python resize_sensitivity.py --id t1s_all   -> smoke/resize_<id>.json"""
import argparse, json, os, sys
import numpy as np, cv2, torch
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import serve_lib as S
ap = argparse.ArgumentParser(); ap.add_argument('--id', required=True); a = ap.parse_args()
M = S.models([a.id])[0]
torch.set_num_threads(4)
import torchvision.transforms.functional as TF
from rfdetr import RFDETRSegMedium
LM, RP = S.live(); S.set_post(RP, M['res'])
m = RFDETRSegMedium(num_classes=1, resolution=M['res'], pretrain_weights=M['pth'], device='cpu'); net = m.model.model.eval()
reg, ex, bgr = S.truth(); r = M['res']
def norm(rgb): return RP._normalize_rgb(rgb)
V = {
 'cv2_area (live app)': lambda b: norm(cv2.cvtColor(cv2.resize(b, (r, r), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)),
 'cv2_linear': lambda b: norm(cv2.cvtColor(cv2.resize(b, (r, r), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)),
 'pil_bilinear': lambda b: norm(np.asarray(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB)).resize((r, r), Image.BILINEAR))),
 'torchvision (rfdetr predict)': lambda b: TF.normalize(TF.resize(TF.to_tensor(Image.fromarray(cv2.cvtColor(b, cv2.COLOR_BGR2RGB))), [r, r]), m.means, m.stds)[None].numpy(),
}
out = {}
for k in S.FRAMES:
    out[k] = {}
    for name, f in V.items():
        x = np.ascontiguousarray(f(bgr[k]), dtype=np.float32)
        with torch.no_grad(): o = net(torch.from_numpy(x))
        inst = RP.postprocess(o['pred_boxes'].numpy(), o['pred_logits'].numpy(), o['pred_masks'].numpy(), bgr[k].shape[:2], conf=0.2)
        res = {}
        for tau in (0.3, 0.385, 0.45):
            sc, _, _ = S.score_frame(inst, reg[k], ex[k], tau=tau); res[str(tau)] = dict(iou=sc['iou'], members=sc['n_members'], comps=sc['n_comps'])
        sc, C, mem = S.score_frame(inst, reg[k], ex[k])
        inreg = sorted([round(d['score'], 3) for d in inst if (d['mask'] & (reg[k] > 0)).sum() >= 0.5 * max(1, d['mask'].sum())], reverse=True)
        out[k][name] = dict(by_tau=res, scores_in_region_ge0p2=inreg)
        print(k, name, json.dumps(out[k][name]), flush=True)
json.dump(out, open(f"{S.SERVE}/smoke/resize_{M['id']}.json", 'w'), indent=1)
