"""Put the inside of a filled face on the surface the face is stored on.

The mapped route fills a face from its four sides (:mod:`anymesher.mapped`). On
a cylinder, cone or extrusion that is on the surface only where opposite sides
are divided alike and are the same curve moved along it. An end that is cut
aslant, or that another member divides in two, gives points a little inside or
outside (:mod:`anymesher._support_departure` refuses what is far off). Here
each such point goes to the surface, by the shortest way on round surfaces.
"""
from __future__ import annotations

import numpy as np
from anygeometry.surfaces import Cone, Cylinder, ExtrudedSurface

from ._mapped_fold import grid_folds
from ._support_departure import _support

__all__ = ["fit_to_surface"]

# A filling no farther off than this many roundings of its coordinates is on the surface.
_ROUNDING = 64.0 * np.finfo(float).eps
# A point is moved at most this share of the radius there, or of the size of a face on an extrusion.
_FAR = 0.05


def _nearest(surface, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(places, reach)``: a place on the surface beside each point, and how far off it may be believed."""
    if isinstance(surface, ExtrudedSurface):
        places = surface.evaluate_many(surface.local_uv_many(points))
        return places, np.full(len(points), _FAR * np.linalg.norm(np.ptp(points, axis=0)))
    offset = points - surface.origin
    along = offset @ surface.axis
    outward = offset - along[:, None] * surface.axis
    radius = np.linalg.norm(outward, axis=1)
    if isinstance(surface, Cylinder):
        slope, own = 0.0, np.full(len(points), surface.radius)
    else:
        slope = (surface.radius_end - surface.radius_start) / surface.height
        own = surface.radius_start + slope * along
    step = (own - radius) / (1.0 + slope * slope)
    with np.errstate(divide="ignore", invalid="ignore"):
        places = points + (step / radius)[:, None] * outward - (slope * step)[:, None] * surface.axis
    return places, _FAR * (radius + step)


def fit_to_surface(geometry, face_id: int, grid: np.ndarray) -> np.ndarray:
    """The filled ``grid`` with its inside on the face's cylinder, cone or extrusion.

    The four sides never move. The grid itself is returned, to the last bit,
    where nothing is gained: on other surfaces, where the inside is on the
    surface to rounding, and where it is no farther off than twice what the
    sides are. So it is where a point cannot be placed with certainty: the
    sides do not lie on the surface within the tolerance of the model, a point
    is far off, or the moved grid would fold.
    """
    face = geometry.faces[face_id]
    surface = _support(face) if hasattr(face, "surface") else None
    if not isinstance(surface, (Cylinder, Cone, ExtrudedSurface)) or min(grid.shape[:2]) < 3:
        return grid
    points = grid.reshape(-1, 3)
    places, reach = _nearest(surface, points)
    off = np.linalg.norm(places - points, axis=1)
    if not np.all(np.isfinite(off)) or np.any(off > reach):
        return grid
    inside = np.zeros(grid.shape[:2], dtype=bool)
    inside[1:-1, 1:-1] = True
    sides = float(off[~inside.ravel()].max())
    origin = surface.profile_origin if isinstance(surface, ExtrudedSurface) else surface.origin
    rounding = _ROUNDING * max(float(np.abs(points).max()), float(np.abs(origin).max()))
    size = float(np.linalg.norm(np.ptp(points, axis=0)))
    if (off[inside.ravel()].max() <= max(2.0 * sides, rounding)
            or sides > geometry.tolerance.effective_length(size)):
        return grid
    moved = grid.copy()
    moved[inside] = places.reshape(grid.shape)[inside]
    return grid if grid_folds(moved) else moved
