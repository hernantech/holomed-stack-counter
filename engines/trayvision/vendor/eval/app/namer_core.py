"""namer_core.py - the H215 island namer as an importable module (2026-11-06, TrayVision 0.5.0): frozen DINOv3 ViT-L/16 CLS + the exported
multinomial LR (namer_model_h215.npz). Used by namer_server.py (stdin/stdout JSON, interface unchanged) and by heads/live_loop.py in-process
(namer FIRST: a non-forceps island counts 1 and never reaches the hinge head). Preprocessing identical to training (h200 embed.py):
square letterbox on black, 224 INTER_AREA, ImageNet mean/std, CLS token. Device: cuda > mps > cpu ('auto'), fp32.
Env: NAMER_NPZ (another exported model), NAMER_T_FORCEPS (forceps cutoff override; live 11-06 = 0.20), NAMER_THREADS."""
import os, time
import numpy as np, cv2, torch
HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "..", "heads", "weights", "dinov3_vitl16")
NPZ = os.environ.get("NAMER_NPZ") or os.path.join(HERE, "namer_model_h215.npz")


def pick_device(d="auto"):
    if d and d != "auto": return d
    if torch.cuda.is_available(): return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return "mps"
    return "cpu"


class Namer:
    def __init__(self, npz=None, device="auto", threads=None, t_forceps=None):
        torch.set_num_threads(int(threads or os.environ.get("NAMER_THREADS", "4")))
        from transformers import AutoModel
        self.npz = npz or NPZ; Z = np.load(self.npz, allow_pickle=False)
        self.coef, self.b, self.classes = Z["coef"], Z["intercept"], [str(c) for c in Z["classes"]]
        self.t = float(t_forceps if t_forceps is not None else (os.environ.get("NAMER_T_FORCEPS") or Z["t_forceps"]))
        self.bank, self.bank_sku = Z["bank"], [str(s) for s in Z["bank_sku"]]; self.fi = self.classes.index("forceps")
        self.device = pick_device(device)
        self.model = AutoModel.from_pretrained(WEIGHTS, torch_dtype=torch.float32).eval().to(self.device)
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(self.device); self.std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(self.device)
        self.info = dict(ready=True, classes=self.classes, t_forceps=self.t, device=self.device, npz=os.path.basename(self.npz))

    @staticmethod
    def square(c, S=224):
        h, w = c.shape[:2]; s = max(h, w); pad = np.zeros((s, s, 3), np.uint8)
        pad[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = c
        return cv2.resize(pad, (S, S), interpolation=cv2.INTER_AREA)

    def embed(self, crops_bgr):
        """list of BGR crops -> [N, D] L2-normalised CLS features (float64). One batched forward."""
        x = np.stack([cv2.cvtColor(self.square(c), cv2.COLOR_BGR2RGB) for c in crops_bgr])
        x = torch.from_numpy(x).permute(0, 3, 1, 2).float().to(self.device) / 255; x = (x - self.mean) / self.std
        with torch.no_grad(): f = self.model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy().astype(np.float64)
        return f / np.linalg.norm(f, axis=1, keepdims=True)

    def classify(self, crops_bgr):
        """list of BGR crops -> list of dicts {cls, p_forceps, p, model, sim, secs} (same fields as namer_server.py answered before 0.5.0)."""
        if not crops_bgr: return []
        t0 = time.time(); F = self.embed(crops_bgr); out = []
        for f in F:
            z = self.coef @ f + self.b; z -= z.max(); pr = np.exp(z) / np.exp(z).sum()
            pf = float(pr[self.fi]); other = [i for i in range(len(self.classes)) if i != self.fi]
            cls = "forceps" if pf >= self.t else self.classes[max(other, key=lambda i: pr[i])]
            sims = self.bank @ f.astype(np.float32); k = int(np.argmax(sims))
            out.append(dict(cls=cls, p_forceps=round(pf, 4), p={c: round(float(v), 4) for c, v in zip(self.classes, pr)}, model=self.bank_sku[k], sim=round(float(sims[k]), 4), secs=round((time.time() - t0) / len(F), 3)))
        return out

    def classify_path(self, path):
        im = cv2.imread(path)
        if im is None: raise ValueError("unreadable crop")
        return self.classify([im])[0]
