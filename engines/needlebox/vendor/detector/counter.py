# Source: /home/user/holomed/.claude/worktrees/nb-fusion/needlebox/fusion/predict.py
# Commit: 206b1dcf2df1945bc40de896c49cc70001eeca8a (read-only source).
"""RGB-only detector; crop, tensor preparation, NMS and lattice thresholds unchanged."""
import json
import time
from pathlib import Path

import numpy as np

from . import crop as fc

CONF_NMS, IOU_NMS, MAX_DET = 0.02, 0.7, 120
# zoom re-read when SAM found no box (ruling T6): cell boxes with conf >= ZOOM_CONF, at least ZOOM_MIN_CELLS of them,
# covering < ZOOM_MAX_AREA of the frame -> re-read their bbox grown by ZOOM_MARGIN per side (the pad is about half the
# open box, so 0.5 per side frames roughly the whole box, as the SAM-box training crops do)
ZOOM_CONF, ZOOM_MIN_CELLS, ZOOM_MAX_AREA, ZOOM_MARGIN = 0.25, 8, 0.25, 0.5


class DetectorCounter:
    def __init__(self, weights, slots, thr: float = 0.05, device: str = "cuda:0", zoom: bool = True,
                 tta: bool = False):
        import torch
        from ultralytics import YOLO
        from ultralytics.data.augment import LetterBox
        from ..common import pad_layout
        meta = json.loads((Path(weights).parents[1] / "fusion_meta.json").read_text())
        self.arm = meta["arm"]
        if self.arm != "R":
            raise ValueError(f"DetectorCounter requires RGB arm R, got {self.arm!r}")
        self.zoom = zoom
        self.tta = tta             # ultralytics' test-time augmentation (scales 1 / 0.83 / 0.67, flips), merged before NMS
        self.thr, self.device, self.torch = thr, device, torch
        self.model = YOLO(str(weights)).model.to(device).eval()
        self.letterbox = LetterBox(new_shape=(1280, 1280), scaleup=False)
        self.layout = pad_layout.load(str(slots))

    def prep(self, crop_bgr: np.ndarray):
        h0, w0 = crop_bgr.shape[:2]
        img = self.letterbox(image=crop_bgr)
        h1, w1 = img.shape[:2]
        r = min(h1 / h0, w1 / w0, 1.0)
        pad = ((w1 - round(w0 * r)) / 2, (h1 - round(h0 * r)) / 2)
        chw = img.transpose(2, 0, 1)
        if chw.shape[0] == 3:
            chw = chw[::-1]
        t = self.torch.from_numpy(np.ascontiguousarray(chw)).to(self.device).float()[None] / 255.0
        return t, (r, pad)

    def _detect_box(self, bgr, box):
        from ultralytics.utils.nms import non_max_suppression
        from ..model.postprocess import Det
        crop, s, xy = fc.crop_resize(bgr, box)
        x, (r, (pw, ph)) = self.prep(crop)
        with self.torch.no_grad():
            pred = self.model(x, augment=self.tta)
        p = non_max_suppression(pred, conf_thres=CONF_NMS, iou_thres=IOU_NMS, max_det=MAX_DET)[0].cpu().numpy()
        dets = []
        for x0, y0, x1, y1, conf, cls in p:
            q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
            q = (q - [pw, ph]) / r                                   # letterbox -> crop px
            dets.append(Det(int(cls), float(conf), fc.to_frame_xy(q, s, xy)))
        return dets

    def detect(self, bgr: np.ndarray, mask) -> tuple:
        """(dets in frame coordinates, info {src, crop_box, ms}): model + NMS, before the confidence threshold.
        No SAM box: the full frame is read first; when its confident cell boxes cover a small part of the frame (a far
        box, cells too small to read), the model re-reads a zoomed crop around them (src "zoom"; ruling T6)."""
        t0 = time.perf_counter()
        box, src = fc.box_or_full(mask, bgr.shape, fc.MARGIN)
        dets = self._detect_box(bgr, box)
        if src == "full" and self.zoom:
            pts = np.concatenate([d.poly for d in dets if d.conf >= ZOOM_CONF] or [np.zeros((0, 2))])
            if len(pts) >= 4 * ZOOM_MIN_CELLS:
                x0, y0 = pts.min(0)
                x1, y1 = pts.max(0)
                H, W = bgr.shape[:2]
                if (x1 - x0) * (y1 - y0) < ZOOM_MAX_AREA * H * W:
                    mx, my = ZOOM_MARGIN * (x1 - x0), ZOOM_MARGIN * (y1 - y0)
                    box = (max(0, int(x0 - mx)), max(0, int(y0 - my)), min(W, int(x1 + mx)), min(H, int(y1 + my)))
                    dets, src = self._detect_box(bgr, box), "zoom"
        return dets, {"src": src, "crop_box": list(box), "ms": round(1000 * (time.perf_counter() - t0), 1)}

    def output(self, dets, info: dict, thr: float = None) -> dict:
        from ..model.postprocess import frame_output
        out = frame_output(dets, self.layout, self.thr if thr is None else thr)
        out.update(seen=out["fit"] is not None, **info)
        return out

    def frame(self, bgr: np.ndarray, mask=None) -> dict:
        return self.output(*self.detect(bgr, mask))
