r"""train_count_reg_tower.py — COUNT REGRESSION head (torchvision resnet50, 1 output, L1 on count) on island crops, so counts between the
seen values (the September set only has 3/4/6/11/16/17/18) can be interpolated — a classifier cannot output 5, 8, 13 or 20 it never saw.
Data = one or more folder-per-count roots (train/<NN>/*.jpg) with per-root sampling weights. fp32, MIOpen on, workers 8.
  python train_count_reg_tower.py <out_dir> --roots <root1>:<w1> <root2>:<w2> ... [--epochs 20 --bs 24 --img 512 --val <root>]
Verify by result: <out>/log.csv (train L1 / val MAE per epoch) + best.pt; an exit code proves nothing."""
import argparse, glob, os, random, time, csv, math
import cv2, numpy as np, torch, torch.nn as nn, torchvision
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

def norm_axis(crop, target):
    """resize so the island's major axis (minAreaRect of non-black pixels) == target px; 0 = off"""
    if not target: return crop
    g = (crop.max(axis=2) > 8).astype(np.uint8); pts = cv2.findNonZero(g)
    if pts is None or len(pts) < 20: return crop
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts); L = max(w, h)
    if L < 10: return crop
    s = target / L; return cv2.resize(crop, (max(8, int(crop.shape[1] * s)), max(8, int(crop.shape[0] * s))), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)

class Crops(Dataset):
    def __init__(self, items, img, train, norm=0, jitter=0.0): self.items, self.img, self.train, self.norm, self.jitter = items, img, train, norm, jitter
    def __len__(self): return len(self.items)
    def __getitem__(self, i):
        p, y = self.items[i]; im = cv2.imread(p); im = norm_axis(im, self.norm)
        if self.train and self.jitter: j = random.uniform(1 - self.jitter, 1 + self.jitter); im = cv2.resize(im, (max(8, int(im.shape[1] * j)), max(8, int(im.shape[0] * j))))
        h, w = im.shape[:2]; s = min(1.0, self.img / max(h, w)); im = cv2.resize(im, (max(1, int(w * s)), max(1, int(h * s))))
        c = np.zeros((self.img, self.img, 3), np.uint8); oy, ox = (self.img - im.shape[0]) // 2, (self.img - im.shape[1]) // 2; c[oy:oy + im.shape[0], ox:ox + im.shape[1]] = im
        if self.train:
            if random.random() < 0.5: c = c[:, ::-1]
            if random.random() < 0.5: c = c[::-1]
            k = random.randint(0, 3); c = np.rot90(c, k); c = np.ascontiguousarray(c)
            hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).astype(np.float32); hsv[..., 2] *= random.uniform(0.6, 1.4); hsv[..., 1] *= random.uniform(0.7, 1.3); c = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        x = torch.from_numpy(c[..., ::-1].copy()).permute(2, 0, 1).float() / 255.0; x = (x - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        return x, torch.tensor(float(y))

def scan(root):
    out = []
    for d in sorted(glob.glob(os.path.join(root, "*"))):
        if not os.path.isdir(d): continue
        try: y = int(os.path.basename(d))
        except ValueError: continue
        out += [(p, y) for p in glob.glob(os.path.join(d, "*.jpg"))]
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--roots", nargs="+", required=True); ap.add_argument("--val", default=None); ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=24); ap.add_argument("--img", type=int, default=512); ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--workers", type=int, default=8); ap.add_argument("--norm", type=int, default=0, help="island major axis -> this many px before letterboxing (0 = off)"); ap.add_argument("--jitter", type=float, default=0.0); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True); items, weights = [], []
    for r in a.roots:
        root, w = (r.rsplit(":", 1) + ["1"])[:2] if ":" in r and not r[1:3] == ":\\" else (r, "1")
        if r[1:3] == ":\\" and r.count(":") == 2: root, w = r.rsplit(":", 1)
        it = scan(root); items += it; weights += [float(w) / max(1, len(it))] * len(it); print(f"root {root}: {len(it)} crops, weight {w}", flush=True)
    val = scan(a.val) if a.val else []; print("train", len(items), "val", len(val), flush=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); m = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2); m.fc = nn.Linear(2048, 1); m = m.to(dev)
    sampler = WeightedRandomSampler(weights, num_samples=min(len(items), 12000), replacement=True)
    dl = DataLoader(Crops(items, a.img, True, a.norm, a.jitter), batch_size=a.bs, sampler=sampler, num_workers=a.workers, pin_memory=True, drop_last=True)
    dv = DataLoader(Crops(val, a.img, False, a.norm), batch_size=a.bs, shuffle=False, num_workers=a.workers) if val else None
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.epochs * len(dl)); best = 1e9
    with open(os.path.join(a.out, "log.csv"), "w", newline="") as lf:
        wr = csv.writer(lf); wr.writerow(["epoch", "train_L1", "val_MAE", "val_exact", "seconds"])
        for ep in range(a.epochs):
            m.train(); t0 = time.time(); tot = n = 0
            for x, y in dl:
                x, y = x.to(dev, non_blocking=True), y.to(dev); pred = m(x).squeeze(1); loss = torch.nn.functional.smooth_l1_loss(pred, y)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(y); n += len(y)
            vm = ve = float("nan")
            if dv:
                m.eval(); ae = ex = c = 0
                with torch.no_grad():
                    for x, y in dv: p = m(x.to(dev)).squeeze(1).cpu(); ae += (p - y).abs().sum().item(); ex += (p.round() == y).sum().item(); c += len(y)
                vm, ve = ae / c, ex / c
            wr.writerow([ep + 1, round(tot / n, 4), round(vm, 4), round(ve, 4), round(time.time() - t0)]); lf.flush()
            print(f"epoch {ep + 1}/{a.epochs} train L1 {tot / n:.3f}  val MAE {vm:.3f}  val exact {ve:.3f}  {time.time() - t0:.0f}s", flush=True)
            score = vm if dv else tot / n
            if score < best: best = score; torch.save(m.state_dict(), os.path.join(a.out, "best.pt"))
            torch.save(m.state_dict(), os.path.join(a.out, "last.pt"))
    print("DONE best", best, flush=True)

if __name__ == "__main__":
    main()
