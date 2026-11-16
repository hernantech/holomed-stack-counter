"""Model-free post-processor (spec 4.3/4.4, plan Task 7): lattice fit, slot assignment, output contract.

Canonical lattice = the frozen replica's slot centres (PadLayout.centers, box-local metres; decades run along
+x, rows step toward the hinge = -y). Cell = k*10 + j + 1 with j along the decade (0..9) and k the decade row
(0..3). The 180-degree ambiguity is ignored (Alex 2026-11-02), so only handedness is fixed.
"""
import math
from dataclasses import dataclass

import cv2
import numpy as np

CLS_NAME = {0: "empty", 1: "needle"}


@dataclass
class Det:
    cls: int
    conf: float
    poly: np.ndarray      # (4, 2) pixels

    @property
    def center(self):
        return self.poly.mean(0)


@dataclass
class LatticeFit:
    H: np.ndarray         # 3x3, canonical (box-local metres) -> pixels
    inliers: int
    cols_span: int        # decade rows covered (of 4)
    rows_span: int        # positions along the decade covered (of 10)
    pitch_px: float


def canonical(layout):
    """(40, 2) canonical centres in cell order 1..40, and (40, 2) integer (j, k)."""
    C = np.array([layout.centers[n] for n in range(1, 41)])
    JK = np.array([((n - 1) % 10, (n - 1) // 10) for n in range(1, 41)])
    return C, JK


def handedness(layout):
    """Required sign of det[a b] in image coordinates (y down) for a = cell1->cell2, b = cell1->cell11.
    A top-down camera maps world (x, y) to image R @ (x, -y) with R a rotation, so det_img = -det_world."""
    C, _ = canonical(layout)
    a, b = C[1] - C[0], C[10] - C[0]
    return -1.0 if a[0] * b[1] - a[1] * b[0] > 0 else 1.0


def _axes(centres, sign=1.0, rho=None):
    """Along-decade axis a (short pitch) and across axis b from nearest-neighbour vectors."""
    d = centres[:, None, :] - centres[None, :, :]
    dist = np.linalg.norm(d, axis=2)
    np.fill_diagonal(dist, np.inf)
    vecs = []
    for i in range(len(centres)):
        for j in np.argsort(dist[i])[:4]:
            if np.isfinite(dist[i, j]):
                vecs.append(d[j, i])
    V = np.asarray(vecs)
    # deterministic two-direction split: angle histogram (mod 180 deg) peak, then the strongest peak >= 30 deg away
    ang = np.degrees(np.arctan2(V[:, 1], V[:, 0])) % 180.0
    hist, edges = np.histogram(ang, bins=36, range=(0, 180))
    sm = hist + np.roll(hist, 1) + np.roll(hist, -1)
    p1 = int(sm.argmax())
    dist_bins = np.minimum((np.arange(36) - p1) % 36, (p1 - np.arange(36)) % 36)
    sm2 = np.where(dist_bins >= 6, sm, -1)
    p2 = int(sm2.argmax())
    if sm2[p2] <= 0:
        return None
    centres = [(edges[p] + edges[p + 1]) / 2 for p in (p1, p2)]
    axes = []
    for c in centres:
        dd = np.abs((ang - c + 90) % 180 - 90)
        Vg = V[dd < 15]
        if len(Vg) == 0:
            return None
        ref = np.array([math.cos(math.radians(c)), math.sin(math.radians(c))])
        Vg = np.where((Vg @ ref)[:, None] < 0, -Vg, Vg)          # fold to one direction
        L = np.linalg.norm(Vg, axis=1)
        keep = L <= np.median(L) * 1.6                           # drop skip-one neighbours
        axes.append((np.median(L[keep]), Vg[keep].mean(0)))
    axes.sort(key=lambda t: t[0])
    a, b = axes[0][1], axes[1][1]
    if rho is not None:                       # sparse / occluded grids: trust the replica's pitch ratio and right angle
        ratio = np.linalg.norm(b) / max(np.linalg.norm(a), 1e-9)
        cosang = abs(np.dot(a, b)) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-9)
        if abs(ratio / rho - 1) > 0.25 or cosang > 0.35:
            b = np.array([-a[1], a[0]]) * rho
    if (a[0] * b[1] - a[1] * b[0]) * sign < 0:                   # image handedness from the replica layout
        b = -b
    return a, b


def fit_lattice(dets, layout, max_iter: int = 3):
    if len(dets) < 6:
        return None
    P = np.array([d.center for d in dets])
    Cc, _ = canonical(layout)
    rho = float(np.linalg.norm(Cc[10] - Cc[0]) / np.linalg.norm(Cc[1] - Cc[0]))   # across / along pitch
    ax = _axes(P, handedness(layout), rho)
    if ax is None:
        return None
    a, b = ax
    B = np.c_[a, b]
    jk = np.rint(np.linalg.solve(B, (P - P[0]).T).T)
    jk -= jk.min(0)
    cols_span, rows_span = int(jk[:, 1].max()) + 1, int(jk[:, 0].max()) + 1
    C, JK = canonical(layout)
    idx = {(int(j), int(k)): n for n, (j, k) in enumerate(JK)}
    src, dst = [], []
    for p, (j, k) in zip(P, jk):
        n = idx.get((int(j), int(k)))
        if n is not None:
            src.append(C[n])
            dst.append(p)
    if len(src) < 6:
        return None
    pitch = float(np.linalg.norm(a))
    H, mask = cv2.findHomography(np.float32(src), np.float32(dst), cv2.RANSAC, 0.3 * pitch)
    if H is None:
        return None
    for _ in range(max_iter):
        proj = cv2.perspectiveTransform(C[None].astype(np.float32), H)[0]
        dd = np.linalg.norm(P[:, None, :] - proj[None], axis=2)
        nn = dd.argmin(1)
        ok = dd[np.arange(len(P)), nn] < 0.45 * pitch
        if ok.sum() < 6:
            break
        H2, mask = cv2.findHomography(np.float32(C[nn[ok]]), np.float32(P[ok]), cv2.RANSAC, 0.3 * pitch)
        if H2 is None:
            break
        H = H2
    inl = int(mask.sum()) if mask is not None else 0
    if inl < 6:
        return None
    # spans from the final assignment (distinct decade rows / positions actually covered), not from rounded steps:
    # rounding over the 5|6 bank gap can add a phantom step and hide a missing edge column
    proj = cv2.perspectiveTransform(C[None].astype(np.float32), H)[0]
    nn = np.linalg.norm(P[:, None, :] - proj[None], axis=2).argmin(1)
    cols_span = len({int(JK[n][1]) for n in nn})
    rows_span = len({int(JK[n][0]) for n in nn})
    return LatticeFit(H, inl, cols_span, rows_span, pitch)


def assign_slots(dets, fit, layout, max_dist_rel: float = 1.0) -> dict:
    """One detection per cell number, never dropping a detection that lies on the grid: greedy one-to-one matching
    by distance (a collision moves the later detection to its nearest free slot). Detections farther than
    max_dist_rel x 2 x pitch from every slot centre are off the pad and ignored."""
    C, _ = canonical(layout)
    proj = cv2.perspectiveTransform(C[None].astype(np.float32), fit.H)[0]
    if not dets:
        return {}
    P = np.array([d.center for d in dets])
    D = np.linalg.norm(P[:, None, :] - proj[None], axis=2)
    on_pad = D.min(1) <= max_dist_rel * 2 * fit.pitch_px
    order = sorted(((D[i, n], -dets[i].conf, i, n) for i in range(len(dets)) if on_pad[i] for n in range(40)))
    out, used_det = {}, set()
    for _, _, i, n in order:
        if i in used_det or (n + 1) in out:
            continue
        out[n + 1] = dets[i]
        used_det.add(i)
    return out


def frame_output(dets, layout, conf_thr: float) -> dict:
    dets = [d for d in dets if d.conf >= conf_thr]
    fit = fit_lattice(dets, layout)
    slots = assign_slots(dets, fit, layout) if fit else {}
    cells = []
    for n in range(1, 41):
        d = slots.get(n)
        cells.append({"number": n, "state": CLS_NAME[d.cls] if d else "not_visible",
                      "conf": round(float(d.conf), 4) if d else None,
                      "box": d.poly.round(1).tolist() if d else None})
    needles = sorted(c["number"] for c in cells if c["state"] == "needle")
    return {"cells": cells, "count": len(needles), "complete": all(c["state"] != "not_visible" for c in cells),
            # either reading direction (the 180-degree turn of the grid is not resolved, Alex 11-02)
            "sop_order_ok": needles == list(range(1, len(needles) + 1)) or needles == list(range(41 - len(needles), 41)),
            "numbering_ok": bool(fit) and fit.cols_span >= 4 and fit.rows_span >= 10,
            "fit": None if not fit else {"inliers": fit.inliers, "cols_span": fit.cols_span, "rows_span": fit.rows_span}}
