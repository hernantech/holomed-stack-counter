"""Slot geometry of the frozen box replica, loaded from its slots_standing.json (no bpy).

Coordinates are the replica's Blender world XY in metres (Z-up). Decade rows run along X,
cells 31-40 lie along the hinge (low Y). PadLayout is what the generator, the label code and
the lattice post-processor all use, so a corrected replica flows through unchanged.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

WALL_TOL_M = 0.0005


@dataclass
class PadLayout:
    polygons: dict            # n -> (4,2) metres, order as in the JSON (xmin,ymin),(xmax,ymin),(xmax,ymax),(xmin,ymax)
    centers: dict             # n -> (2,)
    surface_z: float
    wall_sides: dict          # n -> set of "x-","x+","y-","y+"
    long_axis: dict           # n -> unit (2,) along the slot's longer side
    rows: dict                # n -> decade row 0..3
    version: str = ""
    raw: dict = field(default_factory=dict, repr=False)

    def short_side(self, n: int) -> float:
        p = self.polygons[n]
        return float(min(np.ptp(p[:, 0]), np.ptp(p[:, 1])))

    def grid_bounds(self):
        allp = np.concatenate(list(self.polygons.values()))
        return allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max()


def _area(p):
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def load(slots_json, version: str = "") -> PadLayout:
    d = json.loads(Path(slots_json).read_text())
    slots = d["slots"]
    ids = sorted(s["slot_id"] for s in slots)
    if ids != list(range(1, 41)):
        raise ValueError(f"slot ids are not 1..40: {ids[:5]}...")
    polygons, centers, rows, long_axis = {}, {}, {}, {}
    for s in slots:
        n = s["slot_id"]
        p = np.asarray(s["polygon_world_m"], float)[:, :2]
        if p.shape != (4, 2) or _area(p) <= 0:
            raise ValueError(f"slot {n}: bad polygon")
        polygons[n] = p
        centers[n] = np.asarray(s["center_world_m"], float)[:2]
        rows[n] = int(s["row"])
        w, h = np.ptp(p[:, 0]), np.ptp(p[:, 1])
        long_axis[n] = np.array([1.0, 0.0]) if w >= h else np.array([0.0, 1.0])
    allp = np.concatenate(list(polygons.values()))
    xmin, xmax, ymin, ymax = allp[:, 0].min(), allp[:, 0].max(), allp[:, 1].min(), allp[:, 1].max()
    wall_sides = {}
    for n, p in polygons.items():
        sides = set()
        if abs(p[:, 0].min() - xmin) < WALL_TOL_M:
            sides.add("x-")
        if abs(p[:, 0].max() - xmax) < WALL_TOL_M:
            sides.add("x+")
        if abs(p[:, 1].min() - ymin) < WALL_TOL_M:
            sides.add("y-")
        if abs(p[:, 1].max() - ymax) < WALL_TOL_M:
            sides.add("y+")
        wall_sides[n] = sides
    n_wall = sum(1 for s in wall_sides.values() if s)
    if n_wall != 24:
        # 4 x 10 grid: rows 0 and 3 (20 slots) + first/last slot of rows 1-2 (4 slots)
        raise ValueError(f"expected 24 wall-facing slots on a 4x10 ring, got {n_wall}")
    surface_z = float(slots[0]["surface_z_m"])
    return PadLayout(polygons, centers, surface_z, wall_sides, long_axis, rows,
                     version or str(d.get("source_scene", "")), d)
