"""Pure-numpy RF-DETR (seg) pre/post-processing — ported from rfdetr 1.6.5.

Shared by the Mac ONNX validator and the Jetson TensorRT app so both decode the
raw ONNX tensors identically. No torch / rfdetr dependency.

ONNX (seg-medium, res 432) I/O:
  input  : float32 [1,3,432,432]   ImageNet-normalized, RGB, [0,1] then norm
  dets   : float32 [1,200,4]        raw boxes, cxcywh in [0,1]
  labels : float32 [1,200,8]        raw logits (7 classes + 1 background @ idx 7)
  masks  : float32 [1,200,Hm,Wm]    raw mask logits
"""
from __future__ import annotations

import os

import numpy as np

# Defaults = the seg-medium 7-class deployment. Overridable per-run so other
# checkpoints (e.g. the 19-class synthtray_v4 box-only model @ 1280) can reuse
# this module unchanged: HOLOMED_RES=<int>, HOLOMED_CLASSES=<comma-sep names or
# path to a text file with one class per line, logit-column order>.
CLASSES = ["forcep", "forcep_stack", "fork", "retractor", "scalpel", "suction", "tweezer"]
_cls_env = os.environ.get("HOLOMED_CLASSES")
if _cls_env:
    if os.path.isfile(_cls_env):
        with open(_cls_env) as _f:
            CLASSES = [ln.strip() for ln in _f if ln.strip()]
    else:
        CLASSES = [c.strip() for c in _cls_env.split(",") if c.strip()]
NUM_CLASSES = len(CLASSES)            # logits have NUM_CLASSES+1 cols (last = background)
RES = int(os.environ.get("HOLOMED_RES", "432"))
_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# VPI does the (4K)->432 resize + BGR->RGB convert on the GPU (~4 ms at 4K vs
# ~66 ms for the cv2 CPU path) — the dominant Jetson cost at high input res.
# Falls back to cv2 transparently off-device (Mac validator) or if VPI is missing.
# Set HOLOMED_NO_VPI=1 to force the cv2 path (e.g. for A/B numerical comparison).
_USE_VPI = os.environ.get("HOLOMED_NO_VPI") != "1"
try:
    if _USE_VPI:
        import vpi  # noqa: F401
    else:
        vpi = None
except Exception:
    vpi = None


def _resize_rgb_vpi(frame: np.ndarray) -> np.ndarray:
    """GPU resize -> 432x432 + color convert to RGB8 via VPI CUDA. Returns RGB uint8.

    Accepts BGR (HxWx3) or BGRA (HxWx4, the native NDI frame). VPI's CUDA rescale
    only takes 4-channel interleaved input (BGRA8), so a 3-channel BGR frame gets a
    cheap alpha column added first; the *NDI* path passes its BGRA frame straight
    through with zero CPU channel work. VPI handles the BGR->RGB swap on the GPU.
    """
    if frame.ndim == 3 and frame.shape[2] == 4:        # BGRA (NDI native)
        bgra = frame
    else:                                              # BGR -> BGRA
        h, w = frame.shape[:2]
        bgra = np.empty((h, w, 4), np.uint8)
        bgra[:, :, :3] = frame
        bgra[:, :, 3] = 255
    bgra = np.ascontiguousarray(bgra)
    with vpi.Backend.CUDA:
        img = vpi.asimage(bgra, vpi.Format.BGRA8)
        small = img.rescale((RES, RES), interp=vpi.Interp.LINEAR)
        rgb = small.convert(vpi.Format.RGB8)           # GPU BGR->RGB swap
        with rgb.rlock_cpu() as m:
            return np.asarray(m).copy()                # 432x432x3 RGB uint8


def _resize_rgb_cv2(frame: np.ndarray) -> np.ndarray:
    """CPU fallback: cv2 resize -> 432x432 + BGR/BGRA -> RGB. Returns RGB uint8.

    INTER_AREA on downscale (better fidelity, closest to rfdetr's antialiased resize).
    """
    import cv2
    interp = cv2.INTER_AREA if (frame.shape[0] > RES or frame.shape[1] > RES) else cv2.INTER_LINEAR
    img = cv2.resize(frame, (RES, RES), interpolation=interp)
    code = cv2.COLOR_BGRA2RGB if (img.ndim == 3 and img.shape[2] == 4) else cv2.COLOR_BGR2RGB
    return cv2.cvtColor(img, code)


def _normalize_rgb(rgb: np.ndarray) -> np.ndarray:
    """432x432x3 RGB uint8 -> NCHW float32 [1,3,432,432], ImageNet-normalized."""
    img = rgb.astype(np.float32) / 255.0
    img = (img - _MEAN) / _STD
    return np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)


def preprocess(frame_bgr: np.ndarray) -> np.ndarray:
    """BGR/BGRA HxWxC uint8 -> NCHW float32 [1,3,432,432], ImageNet-normalized RGB.

    Direct (squashing) resize to 432x432 — matches rfdetr predict (no letterbox).
    Resize + color convert run on the GPU (VPI) when available, else cv2 (CPU);
    the normalize/transpose run on the tiny 432x432 array (cheap either way).
    """
    rgb = _resize_rgb_vpi(frame_bgr) if vpi is not None else _resize_rgb_cv2(frame_bgr)
    return _normalize_rgb(rgb)


def preprocess_small(frame_bgr: np.ndarray) -> np.ndarray:
    """Already-432x432 BGR/BGRA uint8 -> normalized NCHW tensor (NO resize).

    For the RTSP/NVDEC path, where nvvidconv has ALREADY resized 4K->432 on the
    GPU before the GPU->CPU copy (so the copy is ~0.7 MB, not 33 MB). We only need
    the BGR->RGB swap + ImageNet normalize here. Verified: the appsink BGRx->BGR
    frame is true BGR, so the swap matches the cv2/VPI path's RGB semantics.
    """
    import cv2
    if frame_bgr.shape[0] != RES or frame_bgr.shape[1] != RES:   # safety net
        return preprocess(frame_bgr)
    code = cv2.COLOR_BGRA2RGB if (frame_bgr.ndim == 3 and frame_bgr.shape[2] == 4) else cv2.COLOR_BGR2RGB
    return _normalize_rgb(cv2.cvtColor(frame_bgr, code))


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def postprocess(dets, labels, masks, target_hw, *, num_select=300, conf=0.5,
                want_masks=True):
    """Replicate rfdetr PostProcess (segmentation) in numpy.

    dets   [1,200,4]  cxcywh normalized
    labels [1,200,8]  raw logits
    masks  [1,200,Hm,Wm] raw logits (or None)
    target_hw: (H, W) of the frame to draw on.
    Returns list of dicts: {score, class_id, name, xyxy(int), mask(bool HxW or None)}.
    """
    H, W = target_hw
    logits = labels[0]                      # [200,8]
    boxes = dets[0]                         # [200,4]
    nq, nc = logits.shape

    prob = _sigmoid(logits).reshape(-1)     # [200*8]
    prob = np.nan_to_num(prob, nan=0.0, posinf=1.0, neginf=0.0)  # guard fp16 NaN
    k = min(num_select, prob.shape[0])
    topk = np.argpartition(-prob, k - 1)[:k]
    topk = topk[np.argsort(-prob[topk])]    # sort desc
    scores = prob[topk]
    q_idx = topk // nc                      # which query
    cls = topk % nc                         # class column (7 == background)

    keep = (scores > conf) & (cls < NUM_CLASSES)
    scores, q_idx, cls = scores[keep], q_idx[keep], cls[keep]

    # cxcywh (normalized) -> xyxy pixels
    b = boxes[q_idx]
    xc, yc, bw, bh = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    x0 = (xc - 0.5 * bw) * W
    y0 = (yc - 0.5 * bh) * H
    x1 = (xc + 0.5 * bw) * W
    y1 = (yc + 0.5 * bh) * H

    out = []
    for i in range(len(scores)):
        m = None
        if want_masks and masks is not None:
            import cv2
            ml = masks[0, q_idx[i]]                       # [Hm,Wm] logits
            mr = cv2.resize(ml, (W, H), interpolation=cv2.INTER_LINEAR)
            m = mr > 0.0
        out.append({
            "score": float(scores[i]),
            "class_id": int(cls[i]),
            "name": CLASSES[int(cls[i])],
            "xyxy": [int(round(x0[i])), int(round(y0[i])),
                     int(round(x1[i])), int(round(y1[i]))],
            "mask": m,
        })
    return out
