"""h58_reads.py — read one stack four ways with the SAME heads and crop path (servo_reads.reads: lm_v4c conf 0.25 + CoLSR hinge head):
 (a) wide frame at 1920, (b) wide frame at native 4K, (c) the framed zoom view warped back into wide geometry at its own resolution,
 (d) the scan mosaic warped into wide geometry. Truth per stack from calib/targets.json. Codes/text are never used as a count."""
import os, sys, json, cv2, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from servo_reads import reads
import zoom_aim as Z
DELTA = os.path.join(HERE, "results/h45_colsr_single_2026-10-29/deltas/hinge_delta_e11.pth")

def bbox_in_canvas(bbox, box, wide):
    x0, y0, x1, y1 = box; cw, ch = x1 - x0, y1 - y0
    return dict(x=(bbox["x"] * wide.W - x0) / cw, y=(bbox["y"] * wide.H - y0) / ch, w=bbox["w"] * wide.W / cw, h=bbox["h"] * wide.H / ch)

def read_all(name, bbox, wide_frame, wide, framed=None, scan=None, out_dir="."):
    """framed = (zoom frame, registration); scan = [(zoom frame, registration), ...]. Returns {source: reads dict}."""
    res = {}
    w1920 = cv2.resize(wide_frame, (1920, 1080), interpolation=cv2.INTER_AREA)
    res["wide_1920"] = reads(w1920, bbox, f"{name}_wide1920", out_dir, DELTA)
    res["wide_4k"] = reads(wide_frame, bbox, f"{name}_wide4k", out_dir, DELTA)
    box = Z.canvas_box(bbox, wide, pad=0.08); bc = bbox_in_canvas(bbox, box, wide)
    # Two scales per zoom source (H55: both models were trained on 1080p-class crops; above that they fire on text and highlights):
    #   *_native  = the zoom view at its own resolution (S = mag, in wide-4K px units),
    #   *_1920    = the same zoom pixels warped at the wide-1920 scale (S = 1920/W_wide), i.e. the training px-per-tool.
    S1920 = 1920.0 / wide.W
    if framed:
        f, r = framed
        for tag, S in (("framed_native", max(1.0, r["mag"])), ("framed_1920", S1920)):
            img, m = Z.warp_to_canvas(f, r["H"], box, S); cv2.imwrite(os.path.join(out_dir, f"{name}_{tag}_canvas.jpg"), img)
            res[tag] = reads(img, bc, f"{name}_{tag}", out_dir, DELTA); res[tag]["mag"] = r["mag"]; res[tag]["coverage"] = round(float((m > 0).mean()), 3)
    if scan:
        Sn = max(1.0, float(np.median([r["mag"] for _, r in scan])))
        for tag, S in (("scan_native", Sn), ("scan_1920", S1920)):
            img, cover = Z.mosaic(scan, box, S); cv2.imwrite(os.path.join(out_dir, f"{name}_{tag}_mosaic.jpg"), img)
            res[tag] = reads(img, bc, f"{name}_{tag}", out_dir, DELTA); res[tag]["mag"] = round(Sn, 3); res[tag]["coverage"] = round(float((cover > 0).mean()), 3); res[tag]["n_frames"] = len(scan)
    return res
