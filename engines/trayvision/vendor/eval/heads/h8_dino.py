"""h8_dino.py — H8 (2026-10-29): FROZEN DINOv2-B patch features (RGB or Marigold normals) + a light CenterNet-style head
for the 6 landmark classes, trained on the lm_v4c train split only, scored on the 20 canonical bench crops.
  extract : cache patch tokens (orig + hflip) per image             python3 h8_dino.py extract <img_dir> <feat_dir>
  train   : fit the head on cached features                         python3 h8_dino.py train <feat_dir> <lbl_dir> <out.pt> [--init pt] [--epochs N] [--flip]
  eval    : decode + AP50 per class on cached val features          python3 h8_dino.py eval <feat_dir> <lbl_dir> <head.pt> [--dump preds.json]
  yolo    : run a YOLO .pt on the val images through the SAME evaluator (apples to apples)
Scope of every number: the crops in <feat_dir> (20 canonical bench crops for val), AP50 per class, VOC all-point interpolation.
Backbone never trains. Stride 14; head works on a 2x bilinear upsample (stride 7) so rings/tips (~3-4 patches) get a peak."""
import argparse, glob, json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

NAMES = ["ring_metal", "ring_hole", "shank_gap", "shank", "boxlock", "tip", "hinge"]
USE = [0, 1, 3, 4, 5, 6]          # shank_gap has no labels in v2 sets
P = 14; MAXS = 1036               # patch size; longest side (74 patches)
DEV = os.environ.get("H8_DEV", "mps" if torch.backends.mps.is_available() else "cpu")

# ---------------------------------------------------------------- features
def fit_size(w, h):
    s = min(MAXS / max(w, h), 1.0) if max(w, h) > MAXS else MAXS / max(w, h)
    W = max(P, int(round(w * s / P)) * P); H = max(P, int(round(h * s / P)) * P); return W, H

def extract(img_dir, feat_dir):
    from transformers import Dinov2Model
    os.makedirs(feat_dir, exist_ok=True)
    m = Dinov2Model.from_pretrained("facebook/dinov2-base").to(DEV).eval().half()
    mean = torch.tensor([0.485, 0.456, 0.406], device=DEV).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=DEV).view(1, 3, 1, 1)
    files = sorted(f for f in glob.glob(os.path.join(img_dir, "*")) if f.lower().endswith((".jpg", ".png"))); t0 = time.time()
    for i, f in enumerate(files):
        o = os.path.join(feat_dir, os.path.splitext(os.path.basename(f))[0] + ".pt")
        if os.path.exists(o): continue
        im = Image.open(f).convert("RGB"); w, h = im.size; W, H = fit_size(w, h)
        x = torch.from_numpy(np.asarray(im.resize((W, H), Image.BILINEAR))).to(DEV).permute(2, 0, 1)[None].float() / 255
        x = ((x - mean) / std).half()
        out = {}
        with torch.no_grad():
            for k, xx in (("orig", x), ("flip", torch.flip(x, dims=[3]))):
                t = m(pixel_values=xx).last_hidden_state[0, 1:]              # drop CLS; (N, 768)
                out[k] = t.reshape(H // P, W // P, -1).cpu()                   # (gh, gw, 768) fp16
        out["size"] = (w, h); torch.save(out, o)
        if (i + 1) % 20 == 0: print(i + 1, "/", len(files), round(time.time() - t0), "s", flush=True)
    print("DONE", len(files), round(time.time() - t0), "s per crop", round((time.time() - t0) / max(len(files), 1), 2))

# ---------------------------------------------------------------- data
def read_labels(lbl_path):
    B = []
    if os.path.exists(lbl_path):
        for ln in open(lbl_path):
            p = ln.split()
            if len(p) >= 5: B.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])))   # cls cx cy w h (normalised)
    return B

def load_set(feat_dir, lbl_dir):
    items = []
    for f in sorted(glob.glob(os.path.join(feat_dir, "*.pt"))):
        stem = os.path.splitext(os.path.basename(f))[0]; d = torch.load(f)
        items.append(dict(stem=stem, orig=d["orig"].float(), flip=d["flip"].float(), size=d["size"], boxes=read_labels(os.path.join(lbl_dir, stem + ".txt"))))
    return items

def gaussian(hm, cx, cy, r):
    gh, gw = hm.shape; r = max(int(r), 1); d = 2 * r + 1
    ys, xs = np.ogrid[-r:r + 1, -r:r + 1]; g = np.exp(-(xs * xs + ys * ys) / (2 * (d / 6) ** 2))
    x0, y0 = int(cx), int(cy); l, rr = min(x0, r), min(gw - x0, r + 1); t, b = min(y0, r), min(gh - y0, r + 1)
    if rr <= 0 or b <= 0 or l < 0 or t < 0: return
    hm[y0 - t:y0 + b, x0 - l:x0 + rr] = np.maximum(hm[y0 - t:y0 + b, x0 - l:x0 + rr], g[r - t:r + b, r - l:r + rr])

def targets(item, flip, up=2):
    gh, gw = item["orig"].shape[:2]; H, W = gh * up, gw * up; C = len(USE)
    hm = np.zeros((C, H, W), np.float32); wh = np.zeros((2, H, W), np.float32); off = np.zeros((2, H, W), np.float32); mask = np.zeros((H, W), np.float32)
    for c, cx, cy, w, h in item["boxes"]:
        if c not in USE: continue
        if flip: cx = 1 - cx
        x, y = cx * W, cy * H; bw, bh = w * W, h * H
        gaussian(hm[USE.index(c)], x, y, max(1, 0.3 * min(bw, bh)))
        xi, yi = min(int(x), W - 1), min(int(y), H - 1); wh[:, yi, xi] = (bw, bh); off[:, yi, xi] = (x - xi, y - yi); mask[yi, xi] = 1
    return hm, wh, off, mask

# ---------------------------------------------------------------- head
class Head(nn.Module):
    def __init__(self, cin=768, ch=256, C=len(USE)):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, ch, 1), nn.GELU(), nn.Conv2d(ch, ch, 3, padding=1), nn.GELU())
        self.hm = nn.Conv2d(ch, C, 1); self.wh = nn.Conv2d(ch, 2, 1); self.off = nn.Conv2d(ch, 2, 1)
        nn.init.constant_(self.hm.bias, -2.19)
    def forward(self, x):                       # x (B,768,gh,gw)
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False); x = self.proj(x)
        return self.hm(x), F.relu(self.wh(x)), self.off(x)

def focal(pred, gt):
    p = torch.sigmoid(pred).clamp(1e-4, 1 - 1e-4); pos = gt.eq(1).float(); neg = 1 - pos
    lp = torch.log(p) * (1 - p) ** 2 * pos; ln = torch.log(1 - p) * p ** 2 * (1 - gt) ** 4 * neg
    n = pos.sum(); return -(lp.sum() + ln.sum()) / max(n, 1.0)

def pad_batch(items, flip):
    gh = max(it["orig"].shape[0] for it in items); gw = max(it["orig"].shape[1] for it in items)
    X = torch.zeros(len(items), 768, gh, gw); T = []
    for i, it in enumerate(items):
        f = it["flip" if flip else "orig"]; X[i, :, :f.shape[0], :f.shape[1]] = f.permute(2, 0, 1)
        hm, wh, off, mk = targets(it, flip); H, W = hm.shape[1:]
        HM = np.zeros((len(USE), gh * 2, gw * 2), np.float32); WH = np.zeros((2, gh * 2, gw * 2), np.float32); OF = np.zeros_like(WH); MK = np.zeros((gh * 2, gw * 2), np.float32)
        HM[:, :H, :W] = hm; WH[:, :H, :W] = wh; OF[:, :H, :W] = off; MK[:H, :W] = mk; T.append((HM, WH, OF, MK))
    return X, [torch.from_numpy(np.stack([t[k] for t in T])) for k in range(4)]

def train(feat_dir, lbl_dir, out, init=None, epochs=150, flip=True, bs=8, lr=1e-3, log=None):
    items = load_set(feat_dir, lbl_dir); items = [it for it in items if it["boxes"]]
    head = Head().to(DEV)
    if init: head.load_state_dict(torch.load(init, map_location=DEV)); print("init from", init)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    rng = np.random.default_rng(0); t0 = time.time()
    for ep in range(epochs):
        idx = rng.permutation(len(items)); tot = 0
        for b in range(0, len(idx), bs):
            batch = [items[j] for j in idx[b:b + bs]]; fl = bool(flip and rng.random() < 0.5)
            X, (HM, WH, OF, MK) = pad_batch(batch, fl); X, HM, WH, OF, MK = X.to(DEV), HM.to(DEV), WH.to(DEV), OF.to(DEV), MK.to(DEV)
            ph, pw, po = head(X); m = MK[:, None]
            loss = focal(ph, HM) + 0.1 * (F.l1_loss(pw * m, WH * m, reduction="sum") / max(MK.sum(), 1)) + (F.l1_loss(po * m, OF * m, reduction="sum") / max(MK.sum(), 1))
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item() * len(batch)
        sched.step()
        if (ep + 1) % 10 == 0 or ep == 0:
            msg = f"ep {ep + 1}/{epochs} loss {tot / len(items):.3f} {round(time.time() - t0)}s"; print(msg, flush=True)
            if log: open(log, "a").write(msg + "\n")
    torch.save(head.state_dict(), out); print("saved", out, "train crops", len(items), "time", round(time.time() - t0), "s")

# ---------------------------------------------------------------- decode + AP
def decode(head, item, thr=0.01, topk=100):
    f = item["orig"].permute(2, 0, 1)[None].to(DEV)
    with torch.no_grad(): ph, pw, po = head(f)
    hm = torch.sigmoid(ph)[0]; keep = (F.max_pool2d(hm[None], 3, 1, 1)[0] == hm).float(); hm = hm * keep
    C, H, W = hm.shape; sc, ix = hm.reshape(-1).topk(min(topk, hm.numel())); out = []
    for s, i in zip(sc.tolist(), ix.tolist()):
        if s < thr: break
        c, r = i // (H * W), i % (H * W); y, x = r // W, r % W
        bw, bh = pw[0, :, y, x].tolist(); ox, oy = po[0, :, y, x].tolist()
        cx, cy = (x + ox) / W, (y + oy) / H; out.append((USE[c], s, cx, cy, bw / W, bh / H))
    return out

def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1)); i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)

def ap50(preds, gts, size_by_stem):
    """preds: {stem: [(cls, score, cx, cy, w, h)]} normalised; gts: {stem: [(cls, cx, cy, w, h)]}. IoU in pixel space (aspect matters)."""
    res = {}
    for c in USE:
        P_ = [(s, st, (cx * size_by_stem[st][0], cy * size_by_stem[st][1], w * size_by_stem[st][0], h * size_by_stem[st][1])) for st, L in preds.items() for (k, s, cx, cy, w, h) in L if k == c]
        G = {st: [(cx * size_by_stem[st][0], cy * size_by_stem[st][1], w * size_by_stem[st][0], h * size_by_stem[st][1]) for (k, cx, cy, w, h) in L if k == c] for st, L in gts.items()}
        npos = sum(len(v) for v in G.values())
        if npos == 0: res[NAMES[c]] = None; continue
        P_.sort(key=lambda t: -t[0]); used = {st: [False] * len(v) for st, v in G.items()}; tp = []; fp = []
        for s, st, b in P_:
            best, bj = 0, -1
            for j, g in enumerate(G.get(st, [])):
                o = iou(b, g)
                if o > best: best, bj = o, j
            if best >= 0.5 and not used[st][bj]: used[st][bj] = True; tp.append(1); fp.append(0)
            else: tp.append(0); fp.append(1)
        tp, fp = np.cumsum(tp), np.cumsum(fp); rec = tp / npos; prec = tp / np.maximum(tp + fp, 1e-9)
        mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[0], prec, [0]])
        for i in range(len(mpre) - 2, -1, -1): mpre[i] = max(mpre[i], mpre[i + 1])
        idx = np.where(mrec[1:] != mrec[:-1])[0]; res[NAMES[c]] = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    vals = [v for v in res.values() if v is not None]; res["mAP50"] = float(np.mean(vals)) if vals else 0.0; return res

def evaluate(feat_dir, lbl_dir, head_pt, dump=None):
    items = load_set(feat_dir, lbl_dir); head = Head().to(DEV); head.load_state_dict(torch.load(head_pt, map_location=DEV)); head.eval()
    preds = {it["stem"]: decode(head, it) for it in items}; gts = {it["stem"]: [(c, cx, cy, w, h) for (c, cx, cy, w, h) in it["boxes"]] for it in items}
    sizes = {it["stem"]: it["size"] for it in items}; r = ap50(preds, gts, sizes)
    # tip-count MAE per crop at conf 0.25 (what the chain counter needs)
    tm = [abs(sum(1 for p in preds[s] if p[0] == 5 and p[1] >= 0.25) - sum(1 for g in gts[s] if g[0] == 5)) for s in preds]; r["tip_count_MAE@0.25"] = float(np.mean(tm)) if tm else None
    r["n_crops"] = len(items)
    if dump: json.dump(dict(preds=preds, gts=gts, sizes=sizes), open(dump, "w"))
    print(json.dumps(r, indent=1)); return r

def yolo_eval(weights, img_dir, lbl_dir, dump=None):
    from ultralytics import YOLO
    m = YOLO(weights); files = sorted(f for f in glob.glob(os.path.join(img_dir, "*")) if f.lower().endswith((".jpg", ".png")))
    preds, gts, sizes = {}, {}, {}
    for f in files:
        st = os.path.splitext(os.path.basename(f))[0]; r = m.predict(f, imgsz=1024, conf=0.001, device="cpu", verbose=False)[0]
        w, h = Image.open(f).size; sizes[st] = (w, h); preds[st] = [(int(c), float(s), *(b / np.array([w, h, w, h])).tolist()) for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xywh.cpu().numpy())]
        gts[st] = [(c, cx, cy, ww, hh) for (c, cx, cy, ww, hh) in read_labels(os.path.join(lbl_dir, st + ".txt"))]
    r = ap50(preds, gts, sizes); tm = [abs(sum(1 for p in preds[s] if p[0] == 5 and p[1] >= 0.25) - sum(1 for g in gts[s] if g[0] == 5)) for s in preds]; r["tip_count_MAE@0.25"] = float(np.mean(tm)); r["n_crops"] = len(files)
    if dump: json.dump(dict(preds=preds, gts=gts, sizes=sizes), open(dump, "w"))
    print(json.dumps(r, indent=1)); return r

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("c", nargs="?")
    ap.add_argument("--init"); ap.add_argument("--epochs", type=int, default=150); ap.add_argument("--no-flip", action="store_true"); ap.add_argument("--dump"); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--log")
    a = ap.parse_args(); torch.set_num_threads(4)
    if a.cmd == "extract": extract(a.a, a.b)
    elif a.cmd == "train": train(a.a, a.b, a.c, init=a.init, epochs=a.epochs, flip=not a.no_flip, lr=a.lr, log=a.log)
    elif a.cmd == "eval": evaluate(a.a, a.b, a.c, dump=a.dump)
    elif a.cmd == "yolo": yolo_eval(a.a, a.b, a.c, dump=a.dump)
