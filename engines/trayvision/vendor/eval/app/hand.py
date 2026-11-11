"""Hand gate (Sean 2026-10-29, H71): when a hand is in the tray, do not count or vote; recording continues.
Measure = fraction of skin-coloured pixels, HSV (0,40,80)-(20,180,255), in the frame's central area (rows 5-95 %, columns 15-85 %:
the drape, without the carpet at the sides) - the exact measure behind hand_check.jpg: hands >= 3.5 %, gold stacks <= 2.1 %."""
import cv2

LO, HI = (0, 40, 80), (20, 180, 255)


def skin_fraction(bgr):
    h, w = bgr.shape[:2]
    c = bgr[int(h * .05):int(h * .95), int(w * .15):int(w * .85)]
    return float(cv2.inRange(cv2.cvtColor(c, cv2.COLOR_BGR2HSV), LO, HI).mean() / 255.0)


# ---- H144 (2026-10-31): arm geometry, for tagging. skin_fraction above reads gold forceps as skin: large gold stacks sit at ~3 % with no hand.
# A wider colour range than skin_fraction (evening sun pushes skin past S 180 and hue 20: recall 35/68 on the old range), because here colour
# only proposes: gold survives the opening as thin lines and small ring clusters, and a hand is a thick connected blob that reaches the frame
# from outside. All sizes are pixels of the 480x270 working frame. Numbers and how they were picked: docs/HYPOTHESES.md, H144.
W, H = 480, 270
BLOB_LO, BLOB_HI = (0, 40, 80), (25, 255, 255)
OPEN_PX = 7             # opening kernel: removes shafts and rings (28 px at 1080p)
MIN_AREA, MAX_AREA = 1000, 36000   # blob size; the upper limit rejects a colour cast over the whole drape
MIN_RADIUS = 13.0       # largest inscribed circle (52 px radius at 1080p): tool frames <= 10.2, hands >= 15.6
ENTRY_DILATE = 5        # the arm may be split from the hand by a tool or a gap: the entry test bridges a few pixels of unopened skin


def hand_blob(bgr, poly=None):
    """Arm-geometry hand signal. Returns dict(hand, area, radius, entry) for the largest opened skin blob in the central columns.
    hand = blob size within limits, thick enough, and connected (through raw skin) to an edge of that area.
    poly (0.5.1, 11-07): the tray outline (normalised [x, y] points). Skin is then searched INSIDE the outline only and the entry edge is the
    outline's border - at 52 in the tan carpet above/below the drape sat inside the central columns and read as a permanent hand."""
    import numpy as np
    f = cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA)
    if poly:
        pm = np.zeros((H, W), np.uint8); cv2.fillPoly(pm, [np.array([[x * W, y * H] for x, y in poly], np.int32)], 255)
        m = cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), BLOB_LO, BLOB_HI) & pm
        ring = (pm > 0) & (cv2.erode(pm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) == 0)
    else:
        x0, x1 = int(W * .15), int(W * .85); ring = None
        m = cv2.inRange(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), BLOB_LO, BLOB_HI)[:, x0:x1]
    op = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OPEN_PX, OPEN_PX)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(op, connectivity=8)
    if n < 2: return dict(hand=False, area=0, radius=0.0, entry=False)
    i = 1 + int(st[1:, cv2.CC_STAT_AREA].argmax()); blob = lab == i; area = int(st[i, cv2.CC_STAT_AREA])
    radius = float(cv2.distanceTransform(op, cv2.DIST_L2, 5)[blob].max())
    _, reach = cv2.connectedComponents(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ENTRY_DILATE, ENTRY_DILATE))), connectivity=8)
    border = set(reach[ring].tolist()) if ring is not None else (set(reach[0, :]) | set(reach[-1, :]) | set(reach[:, 0]) | set(reach[:, -1]))
    entry = bool(set(reach[blob]) & (border - {0}))
    return dict(hand=bool(MIN_AREA <= area <= MAX_AREA and radius >= MIN_RADIUS and entry), area=area, radius=round(radius, 1), entry=entry)
