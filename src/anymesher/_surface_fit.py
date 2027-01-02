"""Put the inside of a filled face on the surface the face is stored on.

The mapped route fills a face from its four sides (:mod:`anymesher.mapped`). On
a cylinder, cone or extrusion that is on the surface only where opposite sides
are divided alike and are the same curve moved along it. An end that is cut
aslant, or that another member divides in two, gives points a little inside or
outside (:mod:`anymesher._support_departure` refuses what is far off). Here
each such point goes to the surface the shortest way.
"""
from __future__ import annotations

import warnings

import numpy as np
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.surfaces import Cone, Cylinder, ExtrudedSurface

from ._mapped_fold import grid_folds
from ._support_departure import _support

__all__ = ["fit_to_surface"]

# A point no farther off than this many roundings of its coordinates is on the surface.
_ROUNDING = 64.0 * np.finfo(float).eps
# A point is moved at most this share of the radius there, and on an extrusion this share of the size of the face.
_FAR_ROUND, _FAR_EXTRUDED = 0.25, 0.05


class _Unsure(Exception):
    """A point cannot be placed with certainty; the text says why."""


def _round(surface, grid: np.ndarray):
    """``(off, normal, reach)`` of a grid and a cylinder or cone; ``off`` is negative inside it."""
    offset = grid - surface.origin
    along = offset @ surface.axis
    outward = offset - along[..., None] * surface.axis
    radius = np.linalg.norm(outward, axis=-1)
    slope = 0.0 if isinstance(surface, Cylinder) else (surface.radius_end - surface.radius_start) / surface.height
    own = surface.radius if isinstance(surface, Cylinder) else surface.radius_start + slope * along
    length = np.hypot(1.0, slope)
    off = (radius - own) / length
    # A point on the axis has no direction outward; it is on the surface only at the tip of a cone.
    outward = np.divide(outward, radius[..., None], out=np.zeros_like(outward), where=radius[..., None] > 0.0)
    return off, (outward - slope * surface.axis) / length, _FAR_ROUND * (radius - off / length)


def _extruded(surface, grid: np.ndarray):
    """``(off, normal, reach)`` of a grid and an extrusion.

    ``None`` where it is on the surface already.

    The parameters inside start from those of the four sides, so that a point
    stays on its own part of a profile that comes back near itself.
    """
    directrix, line = surface.directrix, surface.vector / np.linalg.norm(surface.vector)
    period = 2.0 * np.pi / abs(directrix.sweep_angle) if isinstance(directrix, EllipseDirectrix) else None

    def across(values):
        return values - (values @ line)[..., None] * line

    nu, nv = grid.shape[:2]
    ring = np.concatenate((grid[:, 0], grid[-1, 1:], grid[-2::-1, -1], grid[0, -2::-1]))
    t = directrix.invert(ring - surface.extrusion_coordinate(ring)[:, None] * surface.vector)
    if period is not None:
        t = np.unwrap(t, period=period)
    a, b, c, d = np.split(t, np.cumsum([nu, nv - 1, nu - 1]))
    b, c, d = np.append(a[-1], b), np.append(c[::-1], b[-1]), np.append(d[::-1], c[-1])
    d[0] = a[0]
    u, v = np.linspace(0.0, 1.0, nu)[:, None], np.linspace(0.0, 1.0, nv)[None, :]
    t = ((1.0 - v) * a[:, None] + v * c[:, None] + (1.0 - u) * d + u * b - (
        (1.0 - u) * (1.0 - v) * a[0] + u * (1.0 - v) * a[-1] + u * v * c[-1] + (1.0 - u) * v * c[0]))
    size = np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0))
    for _ in range(12):
        gap = across(directrix.point(t) - grid)
        if np.abs(gap[1:-1, 1:-1]).max() <= _ROUNDING * size:
            return None
        first = across(directrix.derivative(t))
        speed = np.sum(first * first, axis=-1)
        bend = speed + np.sum(gap * across(directrix.second_derivative(t)), axis=-1)
        if not np.all(speed > 0.0):
            raise _Unsure("its profile stands still somewhere")
        step = np.sum(gap * first, axis=-1) / np.where(bend > 0.5 * speed, bend, speed)
        if np.max(np.abs(step) * np.sqrt(speed)) <= 1.0e-14 * size:
            break
        t = t - step
        if period is None:
            t = np.clip(t, 0.0, 1.0)
    # The gap is square to the profile here. Between neighbours the profile must take the short way.
    place = gap + across(grid)
    for at, drawn in ((t, place), (t.T, np.swapaxes(place, 0, 1))):
        half, middle = 0.5 * (drawn[1:] - drawn[:-1]), across(directrix.point(0.5 * (at[1:] + at[:-1])))
        if np.any(np.linalg.norm(middle - drawn[:-1] - half, axis=-1) > np.linalg.norm(half, axis=-1) + 1.0e-6 * size):
            raise _Unsure("its profile turns back between neighbouring nodes")
    normal = np.cross(first, line) / np.sqrt(speed)[..., None]
    return -np.sum(gap * normal, axis=-1), normal, np.full(grid.shape[:2], _FAR_EXTRUDED * size)


def fit_to_surface(geometry, face_id: int, grid: np.ndarray) -> np.ndarray:
    """The filled ``grid`` with its inside on the face's cylinder, cone or extrusion.

    The four sides never move. The grid itself is returned, to the last bit,
    where nothing is gained: on other surfaces, where the inside is on the
    surface to rounding, and where it is no farther off than twice what the
    sides are. So it is, with a warning, where a point cannot be placed with
    certainty: the sides do not lie on the surface within the tolerance of the
    model, a point is far off, an extruded profile turns back between
    neighbours, or the moved grid would fold.
    """
    face = geometry.faces[face_id]
    surface = _support(face) if hasattr(face, "surface") else None
    if not isinstance(surface, (Cylinder, Cone, ExtrudedSurface)) or min(grid.shape[:2]) < 3:
        return grid
    try:
        return _fitted(surface, grid, geometry.tolerance)
    except _Unsure as reason:
        warnings.warn(
            f"face {face_id}: the nodes inside it are filled in from its sides and may not lie on its "
            f"{type(surface).__name__}, because {reason}", RuntimeWarning, stacklevel=2)
        return grid


def _fitted(surface, grid: np.ndarray, tolerance) -> np.ndarray:
    extruded = isinstance(surface, ExtrudedSurface)
    found = (_extruded if extruded else _round)(surface, grid)
    if found is None:
        return grid
    signed, normal, reach = found
    off, inside = np.abs(signed), (slice(1, -1), slice(1, -1))
    sides = max(float(side.max()) for side in (off[0], off[-1], off[:, 0], off[:, -1]))
    # Large coordinates along the surface cost nothing, those across it do.
    origin = np.abs(surface.directrix.origin if extruded else surface.origin)
    rounding = _ROUNDING * np.sum(np.abs(normal) * (np.abs(grid) + origin), axis=-1).max()
    if off[inside].max() <= max(2.0 * sides, rounding):
        return grid
    if not sides <= tolerance.effective_length(float(np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0)))):
        raise _Unsure(f"its sides are up to {sides:.3g} off it themselves")
    if not np.all(off[inside] <= reach[inside]):
        raise _Unsure(f"they are up to {off[inside].max():.3g} off it")
    moved = grid.copy()
    moved[inside] -= signed[inside][..., None] * normal[inside]
    if grid_folds(moved):
        raise _Unsure("the mesh would fold there")
    return moved
