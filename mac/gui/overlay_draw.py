"""overlay_draw.py - the clean overlay's drawing, shared by the live pipeline (pipeline.py) and the offline renderer
(render_labels.py), so a rendered video looks like the window did.

A layer is a frame-sized bgr image filled with BG; anything drawn on it is copied onto the video where it differs from BG
(apply_layer). The density heatmap is alpha-blended under it (blend_heat). Labels (count tags, instrument names) are drawn
by the front end (Qt) or burnt in with draw_tags (recordings, renders). Shapes are contours in cv2's form (int32 arrays of
shape (n, 1, 2)); polys_of / contours_of turn them into plain point lists for the labels sidecar and back.
"""
import cv2
import numpy as np

BG = 1                       # layer background value (any pixel != BG is overlay)
PALETTE = [(255, 150, 40), (200, 210, 110), (230, 110, 170), (150, 220, 150), (255, 200, 150), (170, 170, 170), (200, 120, 80), (180, 230, 200)]
QUINN, QUENTIN = (0, 140, 255), (255, 0, 255)      # BGR: orange / magenta point colours (the instance palette stays cool)
BOX_HI, BOX_LO, RING_T, BOX_T = (255, 255, 0), (110, 110, 110), 0.40, 0.26   # CoLSR boxes: cyan = ring (> 0.40), grey = 0.26..0.40
HEAT_ALPHA, HEAT_LO = 0.45, 0.06                   # density heatmap: blend weight, and the normalised floor it fades in above
STACK_OK, STACK_OCC, STACK_SKIP = (168, 182, 63), (106, 115, 229), (118, 112, 106)   # outlines: teal accepted, coral obstructed, grey not a stack
TAG_OK, TAG_OCC, TAG_INST = '#3fb6a8', '#e5736a', '#cfd2d6'
FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------- shapes
def polys_of(contours, eps=1.5):
    """cv2 contours -> [[[x, y], ...], ...] simplified with approxPolyDP (eps px); tiny ones are kept as they are."""
    out = []
    for c in contours:
        c = np.asarray(c, np.int32)
        if len(c) >= 4 and eps > 0:
            c = cv2.approxPolyDP(c, eps, True)
        out.append(c.reshape(-1, 2).tolist())
    return out


def contours_of(polys):
    """The inverse: point lists -> cv2 contours."""
    return [np.asarray(p, np.int32).reshape(-1, 1, 2) for p in polys if len(p) >= 2]


def bbox_of(contours):
    """(x, y, w, h) of a set of contours, like cv2.boundingRect of the mask."""
    pts = np.concatenate([np.asarray(c, np.int32).reshape(-1, 2) for c in contours]) if contours else np.zeros((0, 2), np.int32)
    if not len(pts):
        return 0, 0, 0, 0
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    return int(x0), int(y0), int(x1 - x0 + 1), int(y1 - y0 + 1)


# ---------------------------------------------------------------------- the layer
def new_layer(W, H):
    return np.full((H, W, 3), BG, np.uint8)


def draw_instances(base, inst):
    """inst: [(class_id, contours)]: every instrument found, outlined in its class colour."""
    for cid, cs in inst:
        cv2.drawContours(base, cs, -1, PALETTE[cid % len(PALETTE)], 2)


def draw_boxes(base, viz):
    """viz: [(track, dict(boxes=[[x0, y0, x1, y1, score], ...]))]: CoLSR boxes, strong ones on top."""
    for _, v in viz:
        for x0, y0, x1, y1, sc in sorted(v['boxes'], key=lambda b: b[4]):
            hi = sc > RING_T
            p0, p1 = (int(round(x0)), int(round(y0))), (int(round(x1)), int(round(y1)))
            cv2.rectangle(base, p0, p1, BOX_HI if hi else BOX_LO, 2 if hi else 1, cv2.LINE_AA)


def draw_points(base, viz, minp):
    """viz: [(track, dict(points=[dict(head, pts=[[x, y, p, slot], ...])]))]: the heads' instance points, low p first."""
    for _, v in viz:
        pts = sorted(((p, x, y, slot, h['head'].startswith('quinn')) for h in v['points'] for x, y, p, slot in h['pts'] if p >= minp))
        for p, x, y, slot, quinn in pts:
            col, c, rad = (QUINN if quinn else QUENTIN), (int(round(x)), int(round(y))), int(round(3 + 8 * p))
            if slot == 0:                                     # CoLSR query: filled
                cv2.circle(base, c, rad, col, -1, cv2.LINE_AA)
                cv2.circle(base, c, rad, (0, 0, 0), 1, cv2.LINE_AA)
            else:                                             # recovery slot: hollow, with a dark halo
                cv2.circle(base, c, rad, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.circle(base, c, rad, col, 2, cv2.LINE_AA)


def draw_stacks(base, stacks):
    """stacks: [(state, contours)], state 'skipped' (not a stack: thin grey), 'occluded' (coral) or 'ok' (teal)."""
    for state, cs in stacks:
        if state == 'skipped':
            cv2.drawContours(base, cs, -1, STACK_SKIP, 1, cv2.LINE_AA)
        else:
            cv2.drawContours(base, cs, -1, STACK_OCC if state == 'occluded' else STACK_OK, 3, cv2.LINE_AA)


def layer_mask(layer):
    return (layer != BG).any(2)


def apply_layer(out, layer, mask):
    np.copyto(out, layer, where=mask[..., None])


def heat_patch(v, W, H):
    """viz density (sums to ~ the count) -> (x0, y0, x1, y1, colormapped bgr, alpha) over the ROI square, clipped to the frame."""
    x0, y0, x1, y1 = v['roi']
    ix, iy, w, h = int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))
    if w < 2 or h < 2:
        return None
    big = cv2.resize(np.clip(np.asarray(v['density'], np.float32), 0, None), (w, h), interpolation=cv2.INTER_LINEAR)
    n = np.clip(big / max(float(big.max()), 1e-6), 0, 1)
    cm = cv2.applyColorMap((n * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    alpha = (HEAT_ALPHA * np.clip((n - HEAT_LO) / 0.12, 0, 1)).astype(np.float32)   # soft edge above the floor
    cx0, cy0, cx1, cy1 = max(0, ix), max(0, iy), min(W, ix + w), min(H, iy + h)
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    sl = (slice(cy0 - iy, cy1 - iy), slice(cx0 - ix, cx1 - ix))
    return cx0, cy0, cx1, cy1, cm[sl], alpha[sl][..., None]


def blend_heat(out, patches):
    for x0, y0, x1, y1, hbgr, alpha in patches:
        out[y0:y1, x0:x1] = (out[y0:y1, x0:x1] * (1 - alpha) + hbgr * alpha).astype(np.uint8)


# ---------------------------------------------------------------------- labels (count tags, instrument names)
def count_tag(shown, occluded, bbox, W, H):
    """The tag the front end draws above a counted stack; x / y in 0..1 (the stack's top-left)."""
    x, y, _w, _h = bbox
    return dict(x=x / W, y=y / H, text='?' if shown is None else str(shown), kind='count', color=TAG_OCC if occluded else TAG_OK)


def instance_tags(inst, count_tags, W, H):
    """Small instrument names at each instance's top-left, except where a count tag sits. inst: [(name, (x0, y0, x1, y1))]."""
    under = lambda x, y: any(t['x'] - 0.02 <= x <= t['x'] + 0.08 and t['y'] - 0.09 <= y <= t['y'] + 0.02 for t in count_tags)
    return [dict(x=x0 / W, y=y0 / H, text=name.replace('_', ' '), kind='instance', color=TAG_INST)
            for name, (x0, y0, _x1, _y1) in inst if not under(x0 / W, y0 / H)]


def _bgr(hexcol):
    h = hexcol.lstrip('#')
    return (int(h[4:6], 16), int(h[2:4], 16), int(h[0:2], 16))


def _pill(im, x0, y0, x1, y1, r, color):
    """A filled rounded rectangle."""
    r = max(1, min(r, (x1 - x0) // 2, (y1 - y0) // 2))
    cv2.rectangle(im, (x0 + r, y0), (x1 - r, y1), color, -1)
    cv2.rectangle(im, (x0, y0 + r), (x1, y1 - r), color, -1)
    for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
        cv2.circle(im, (cx, cy), r, color, -1, cv2.LINE_AA)


def draw_tags(im, tags):
    """Burn the labels into a frame, like the Qt front end draws them: count tags (a pill with a coloured border) and small
    instrument names. tags = [dict(x, y, text, kind, color)] with x / y in 0..1. Sizes follow the frame height."""
    if not tags:
        return im
    H, W = im.shape[:2]
    k = H / 1080.0
    for t in tags:
        big = t['kind'] == 'count'
        scale, thick = (0.78 * k, 2) if big else (0.42 * k, 1)
        (tw, th), base = cv2.getTextSize(t['text'], FONT, scale, thick)
        px, py = (int(11 * k), int(5 * k)) if big else (int(6 * k), int(3 * k))
        w, h = tw + 2 * px, th + base + 2 * py
        x = int(round(t['x'] * W))
        y = int(round(t['y'] * H)) - h - int((8 if big else 3) * k)
        x0, y0 = int(min(max(4, x), W - w - 4)), int(min(max(4, y), H - h - 4))
        x1, y1 = x0 + w, y0 + h
        if big:
            _pill(im, x0, y0, x1, y1, h // 2, _bgr(t['color']))
            _pill(im, x0 + 2, y0 + 2, x1 - 2, y1 - 2, h // 2 - 2, (27, 25, 24))
            cv2.putText(im, t['text'], (x0 + px, y1 - py - base), FONT, scale, (233, 236, 236), thick, cv2.LINE_AA)
        else:
            roi = im[y0:y1, x0:x1]
            cv2.addWeighted(roi, 0.42, np.full_like(roi, (27, 25, 24)), 0.58, 0, roi)
            cv2.putText(im, t['text'], (x0 + px, y1 - py - base), FONT, scale, (225, 228, 228), thick, cv2.LINE_AA)
    return im


# ---------------------------------------------------------------------- one call for a whole label record
def render_record(rec, W, H, layers, minp=0.2):
    """A labels-sidecar 'update' record -> (layer, mask, heat patches, tags) for the chosen layers
    (a set from: outlines, counts, instances, boxes, points, heatmap)."""
    base = new_layer(W, H)
    stacks = rec.get('stacks') or []
    inst = rec.get('instances') or []
    if 'instances' in layers:
        draw_instances(base, [(d['class_id'], contours_of(d['polys'])) for d in inst])
    viz = [(s['track'], s['viz']) for s in stacks if s.get('viz')]
    if 'boxes' in layers:
        draw_boxes(base, viz)
    if 'points' in layers:
        draw_points(base, viz, minp)
    if 'outlines' in layers:
        draw_stacks(base, [('skipped' if s.get('skipped') else 'occluded' if s.get('occluded') else 'ok', contours_of(s['polys'])) for s in stacks])
    heat = [h for h in (heat_patch(v, W, H) for _, v in viz) if h] if 'heatmap' in layers else []
    tags = []
    if 'counts' in layers and rec.get('counter'):
        tags = [count_tag(s.get('shown'), s.get('occluded'), bbox_of(contours_of(s['polys'])), W, H) for s in stacks if not s.get('skipped')]
    if 'instances' in layers:
        tags = instance_tags([(d['name'], d['xyxy']) for d in inst], tags, W, H) + tags
    return base, layer_mask(base), heat, tags
