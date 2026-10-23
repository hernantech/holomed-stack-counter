#!/usr/bin/env python
"""Zero-shot CoLSR inference on arbitrary images, with count visualizations.

Mirrors the eval path in CoLSR/engine.py (empty visual exemplars, text prompt
only) and the drawing in CoLSR/visualize.py, but takes a plain folder of images
instead of a COCO annotation file.

Usage:
  python colsr_infer.py --images DIR [--num 30] --out OUTDIR [--dedup]
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent / "CoLSR"
CALLER_CWD = Path.cwd()  # user-supplied relative paths are relative to where the script was invoked
sys.path.insert(0, str(REPO))
os.chdir(REPO)  # config paths (checkpoints/bert-base-uncased etc.) are repo-relative

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

from main import build_model_main, get_args_parser  # noqa: E402
os.environ.pop("CUDA_LAUNCH_BLOCKING", None)  # main.py sets this at import; it only slows us down

import datasets.transforms as T  # noqa: E402
import util.misc as utils  # noqa: E402
from groundingdino.util.utils import clean_state_dict  # noqa: E402
from util.misc import nested_tensor_from_tensor_list  # noqa: E402
from util.slconfig import SLConfig  # noqa: E402
from visualize import iou_postprocess  # noqa: E402

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def natural_key(p: Path):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]


def build_args(cfg_path, datasets_json, ckpt, out_dir):
    argv = [
        "-c", cfg_path,
        "--datasets", datasets_json,
        "--pretrain_model_path", ckpt,
        "--options", "text_encoder_type=checkpoints/bert-base-uncased",
        "--eval",
        "--output_dir", out_dir,
    ]
    parser = argparse.ArgumentParser(parents=[get_args_parser()])
    args = parser.parse_args(argv)
    utils.setup_distributed(args)
    cfg = SLConfig.fromfile(args.config_file)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    for k, v in cfg._cfg_dict.to_dict().items():
        if k in vars(args):
            raise ValueError(f"Key {k} can be used by args only")
        setattr(args, k, v)
    args.debug = False
    return args


def load_model(args, device):
    model, _criterion, postprocessors = build_model_main(args)
    model.to(device)
    ckpt = torch.load(args.pretrain_model_path, map_location="cpu")
    state = clean_state_dict(ckpt["model"])
    res = model.load_state_dict(state, strict=False)
    print(f"checkpoint epoch={ckpt.get('epoch')}  missing={len(res.missing_keys)}  unexpected={len(res.unexpected_keys)}")
    if res.missing_keys:
        print("  missing (first 10):", res.missing_keys[:10])
    if res.unexpected_keys:
        print("  unexpected (first 10):", res.unexpected_keys[:10])
    model.eval()
    return model, postprocessors


def build_transform(args):
    scales = getattr(args, "data_aug_scales", [800])
    max_size = getattr(args, "data_aug_max_size", 1333)
    return T.Compose([
        T.RandomResize([max(scales)], max_size=max_size),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])


def get_font(size):
    for cand in ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        if os.path.exists(cand):
            return ImageFont.truetype(cand, size)
    try:
        return ImageFont.load_default(size)
    except TypeError:
        return ImageFont.load_default()


def draw(image, boxes, scores, count_label, out_path, max_w=1920):
    """boxes: (N,4) xyxy in original pixel coords."""
    img = image.copy()
    W, H = img.size
    d = ImageDraw.Draw(img)
    r = max(4, round(W / 350))
    lw = max(1, round(W / 1500))
    for (x1, y1, x2, y2) in boxes:
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        d.rectangle((x1, y1, x2, y2), outline=(255, 80, 80), width=lw)
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill="red")
    font = get_font(max(24, W // 30))
    text = f"count = {count_label}"
    tb = d.textbbox((0, 0), text, font=font)
    pad = max(6, W // 200)
    d.rectangle((pad, pad, pad + tb[2] - tb[0] + 2 * pad, pad + tb[3] - tb[1] + 2 * pad), fill=(0, 0, 0))
    d.text((2 * pad, 2 * pad), text, fill="red", font=font)
    if W > max_w:
        img = img.resize((max_w, round(H * max_w / W)), Image.LANCZOS)
    img.save(out_path, quality=90)


@torch.no_grad()
def run_one(model, postprocessors, transform, args, device, path, sigma, dedup):
    image = Image.open(path).convert("RGB")
    W, H = image.size
    tensor, _ = transform(image, None)
    samples = nested_tensor_from_tensor_list([tensor]).to(device)
    exemplars = [torch.tensor([]).to(device)]
    labels = [torch.tensor([0]).to(device)]
    captions = [args.val_label_list[0] + " ."]

    t0 = time.time()
    outputs = model(samples, exemplars, labels, captions=captions)
    torch.cuda.synchronize()
    dt = time.time() - t0

    # Count rule A (engine.get_count_errs): queries whose max token logit > box_threshold
    logits = outputs["pred_logits"].sigmoid()[0]
    count_maxtoken = int((logits.max(dim=-1).values > args.box_threshold).sum().item())

    # Count rule B (visualize.py): postprocessed label score >= sigma
    results = postprocessors["bbox"](outputs, torch.tensor([[H, W]], device=device))[0]
    scores, boxes = results["scores"], results["boxes"]
    keep = scores >= sigma
    scores, boxes = scores[keep], boxes[keep]
    count_sigma = int(keep.sum().item())

    count_final = count_sigma
    if dedup and boxes.shape[0] > 1:
        info = torch.cat((boxes, scores.unsqueeze(-1), torch.zeros_like(scores).unsqueeze(-1)), 1)
        info = iou_postprocess(info)
        boxes, scores = info[:, :4], info[:, 4]
        count_final = int(boxes.shape[0])

    return {
        "file": path.name, "width": W, "height": H, "infer_s": round(dt, 3),
        "count_sigma": count_sigma, "count_maxtoken": count_maxtoken, "count_final": count_final,
        "boxes": boxes.cpu().tolist(), "scores": [round(float(s), 4) for s in scores.cpu()],
    }, image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, help="directory of images (or a single image)")
    ap.add_argument("--num", type=int, default=0, help="pick this many evenly spaced images (0 = all)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sigma", type=float, default=0.26, help="confidence threshold (paper: 0.26)")
    ap.add_argument("--dedup", action="store_true", help="apply the paper's duplicate-removal post-processing")
    ap.add_argument("--config", default="config/cfg_surgcount_vit_b.py")
    ap.add_argument("--datasets", default="config/datasets_surgcount.json")
    ap.add_argument("--ckpt", default="results/checkpoint_best_regular.pth")
    ap.add_argument("--prompt", default=None, help="override caption noun phrase (default: config label_list[0])")
    ap.add_argument("--no-csl", action="store_true", help="build encoder without the 64 learned CSL prompt tokens (base CountGD text path)")
    a = ap.parse_args()

    src = (CALLER_CWD / Path(a.images).expanduser()).resolve()
    out = (CALLER_CWD / Path(a.out).expanduser()).resolve()
    (out / "vis").mkdir(parents=True, exist_ok=True)

    files = [src] if src.is_file() else sorted((p for p in src.iterdir() if p.suffix.lower() in IMG_EXTS), key=natural_key)
    if a.num and a.num < len(files):
        idx = np.unique(np.round(np.linspace(0, len(files) - 1, a.num)).astype(int))
        files = [files[i] for i in idx]
    print(f"{len(files)} images selected from {src}")

    device = torch.device("cuda")
    args = build_args(a.config, a.datasets, a.ckpt, str(out))
    if a.prompt:
        args.val_label_list = [a.prompt]
    if a.no_csl:
        args.use_prompt_tuning = False
        args.num_learnable_prompt = None
    model, postprocessors = load_model(args, device)
    transform = build_transform(args)
    print(f"prompt: {args.val_label_list[0]!r}  sigma={a.sigma}  box_threshold={args.box_threshold}  dedup={a.dedup}")

    rows = []
    for i, p in enumerate(files, 1):
        rec, image = run_one(model, postprocessors, transform, args, device, p, a.sigma, a.dedup)
        draw(image, rec["boxes"], rec["scores"], rec["count_final"], out / "vis" / (p.stem + ".jpg"))
        rows.append(rec)
        print(f"[{i}/{len(files)}] {p.name}: count={rec['count_final']} (sigma={rec['count_sigma']}, maxtoken={rec['count_maxtoken']})  {rec['infer_s']}s  peak_mem={torch.cuda.max_memory_allocated() / 2**30:.2f}GB")

    with open(out / "counts.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "count_final", "count_sigma", "count_maxtoken", "infer_s", "width", "height"])
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in w.fieldnames})
    with open(out / "detections.json", "w") as f:
        json.dump(rows, f)
    print(f"wrote {out/'counts.csv'}, {out/'detections.json'}, {len(rows)} images in {out/'vis'}")


if __name__ == "__main__":
    main()
