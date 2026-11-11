#!/usr/bin/env python3
"""H215 island namer server (2026-11-06, Sean: "metal island is or is not a stack of forceps … recall the name and class of the tool in the SAM 3
island; when it agrees it's a forceps stack we run landmark feature detection"; other tools count 1).
Loads frozen DINOv3 ViT-L/16 ONCE + the exported LR (namer_model_h215.npz), reads one island crop path per stdin line, answers one JSON line:
{"cls": "forceps"|"scissors"|..., "p_forceps": float, "p": {class: prob}, "model": nearest SKU family or null, "sim": cosine, "secs": float}
Preprocessing identical to training (h200 embed.py / h206 embed_tower.py): square letterbox on black, 224 INTER_AREA, ImageNet mean/std, CLS.
0.5.0: the model code moved to namer_core.py (shared with live_loop's in-process namer); stdin/stdout interface unchanged.
--device auto (default) = cuda > mps > cpu; NAMER_NPZ / NAMER_T_FORCEPS / NAMER_THREADS env as before."""
import sys, os, json, time, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from namer_core import Namer


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--device", default=os.environ.get("NAMER_DEVICE", "auto")); ap.add_argument("--npz", default=None); a = ap.parse_args()
    nm = Namer(npz=a.npz, device=a.device)
    sys.stdout.write(json.dumps(nm.info) + "\n"); sys.stdout.flush()
    for line in sys.stdin:
        p = line.strip()
        if not p: continue
        t0 = time.time()
        try: out = nm.classify_path(p); out["secs"] = round(time.time() - t0, 3)
        except Exception as e: out = dict(error=str(e)[:200], secs=round(time.time() - t0, 3))
        sys.stdout.write(json.dumps(out) + "\n"); sys.stdout.flush()


if __name__ == "__main__": main()
