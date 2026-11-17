# Source: /home/user/holomed/.claude/worktrees/nb-fusion/needlebox/fusion/crop.py
# Commit: 206b1dcf2df1945bc40de896c49cc70001eeca8a (read-only source).
"""needlebox fusion (plan Task 1): the SAM-box crop shared by datasets, stress copies and inference (spec 5.2).

box_from_mask(mask, margin=0.10) -> (x0, y0, x1, y1) | None   bbox of the mask's nonzero pixels grown by margin x its
                                                              size on every side, clipped to the image
crop_resize(img, box, long_side=1280) -> (crop, scale, (x0, y0))  crop, then INTER_AREA resize so the long side is
                                                              long_side (scale = crop px per frame px)
to_crop_xy(pts, scale, x0y0) / to_frame_xy(pts, scale, x0y0)  point maps between frame and crop coordinates
box_or_full(mask | None, shape, margin) -> (box, "sam" | "full")  the SAM box, or the whole frame when SAM found none
  (ruling T1: SAM returns no instance on 27 % of synthetic v2 frames, mostly wide / occluded views; the model then reads
  the full frame, as the raw arm did, instead of reporting not seen)
"""
import cv2
import numpy as np

LONG_SIDE = 1280
MARGIN = 0.10


def box_from_mask(mask: np.ndarray, margin: float = MARGIN):
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    H, W = mask.shape[:2]
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()) + 1, int(ys.min()), int(ys.max()) + 1
    mx, my = margin * (x1 - x0), margin * (y1 - y0)
    return (max(0, int(round(x0 - mx))), max(0, int(round(y0 - my))),
            min(W, int(round(x1 + mx))), min(H, int(round(y1 + my))))


def crop_resize(img: np.ndarray, box, long_side: int = LONG_SIDE):
    x0, y0, x1, y1 = box
    c = img[y0:y1, x0:x1]
    s = long_side / max(c.shape[0], c.shape[1])
    out = cv2.resize(c, (max(1, int(round(c.shape[1] * s))), max(1, int(round(c.shape[0] * s)))),
                     interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out, s, (x0, y0)


def to_crop_xy(pts, scale: float, x0y0) -> np.ndarray:
    return (np.asarray(pts, float) - np.asarray(x0y0, float)) * scale


def to_frame_xy(pts, scale: float, x0y0) -> np.ndarray:
    return np.asarray(pts, float) / scale + np.asarray(x0y0, float)


def box_or_full(mask, shape, margin: float = MARGIN):
    b = box_from_mask(mask, margin) if mask is not None else None
    if b is None:
        return (0, 0, int(shape[1]), int(shape[0])), "full"
    return b, "sam"
