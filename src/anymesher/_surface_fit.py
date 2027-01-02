"""Put the inside of a filled face on the surface the face is stored on.

The mapped route fills a face from its four sides (:mod:`anymesher.mapped`). On
a cylinder, cone or extrusion that is on the surface only where opposite sides
are divided alike and are the same curve moved along it. An end that is cut
aslant, or that another member divides in two, gives points a little inside or
outside (:mod:`anymesher._support_departure` refuses what is far off). Here
each such point goes to the surface, the shortest way on round surfaces.
"""
from __future__ import annotations

import warnings

import numpy as np
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.surfaces import Cone, Cylinder, ExtrudedSurface

from ._mapped_fold import grid_folds
from ._support_departure import _support

__all__ = ["fit_to_surface"]

_INSIDE = (slice(1, -1), slice(1, -1))
# A point no farther off than this many roundings of its coordinates is on the surface.
_ROUNDING = 16.0 * np.finfo(float).eps
# A point is moved at most this share of the radius there, and on an extrusion this share of the size of the face.
_FAR_ROUND, _FAR_EXTRUDED = 0.25, 0.05


class _Unsure(Exception):
    """A point cannot be placed with certainty; the text says why."""


def _round(surface, grid: np.ndarray):
    """``(move, normal, reach)`` of a grid and a cylinder or cone.

    The way of each point to the surface, and for those inside the direction square to it and the most allowed.
    """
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
    normal = (outward - slope * surface.axis) / length
    move = -off[..., None] * normal
    return np.where(radius[..., None] > 0.0, move, off[..., None] * surface.axis), normal[_INSIDE], _FAR_ROUND * (
        radius - off / length)[_INSIDE]


def _extruded(surface, grid: np.ndarray):
    """``(move, normal, reach)`` of a grid and an extrusion, as for :func:`_round`.

    ``None`` where it is on the surface already. Each point goes to the nearest
    place in the plane of the profile, which is the shortest way where the
    extrusion is square to it. The parameters inside start from those of the
    four sides, so that a point stays on its own part of a profile that comes
    back near itself. A side taken to be on another part is off the surface by
    the gap between them, which the caller sees.
    """
    directrix, vector = surface.directrix, np.asarray(surface.vector, dtype=float)
    size = np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0))
    flat = grid - surface.extrusion_coordinate(grid)[..., None] * vector
    a, b, c, d = flat[:, 0], flat[-1], flat[:, -1], flat[0]
    # Between straight sides and two ends divided alike the filling is the surface.
    for first, second, along, other in ((a, c, b, d), (b, d, a, c)):
        if max(np.abs(second - first).max(), np.abs(along - along[0]).max(),
               np.abs(other - other[0]).max()) <= _ROUNDING * size:
            return None
    nu, nv = grid.shape[:2]
    t = directrix.invert(np.concatenate((a, b[1:], c[-2::-1], d[-2::-1])))
    oval = isinstance(directrix, EllipseDirectrix)
    if oval:
        t = np.unwrap(t, period=2.0 * np.pi / abs(directrix.sweep_angle))
    elif np.linalg.norm(np.ptp(directrix.point(np.array((0.0, 1.0))), axis=0)) <= 1.0e-9 * size:
        # The two ends of a closed profile are one place; take the end its neighbours are at.
        t = np.unwrap(t, period=1.0)
        t -= np.floor(t.mean())
        if t.min() < -1.0e-9 or t.max() > 1.0 + 1.0e-9:
            raise _Unsure("it goes past the ends of its profile")
    a, b, c, d = np.split(t, np.cumsum([nu, nv - 1, nu - 1]))
    b, c, d = np.append(a[-1], b), np.append(c[::-1], b[-1]), np.append(d[::-1], c[-1])
    d[0] = a[0]
    u, v = np.linspace(0.0, 1.0, nu)[:, None], np.linspace(0.0, 1.0, nv)[None, :]
    t = ((1.0 - v) * a[:, None] + v * c[:, None] + (1.0 - u) * d + u * b - (
        (1.0 - u) * (1.0 - v) * a[0] + u * (1.0 - v) * a[-1] + u * v * c[-1] + (1.0 - u) * v * c[0]))
    guess = t[_INSIDE].copy()
    for _ in range(40):
        # The sides have their places; a profile may stand still at its end.
        now = t[_INSIDE]
        gap, first = directrix.point(now) - flat[_INSIDE], directrix.derivative(now)
        speed = np.sum(first * first, axis=-1)
        if not np.all(speed > 0.0):
            raise _Unsure("its profile stands still somewhere")
        bend = speed + np.sum(gap * directrix.second_derivative(now), axis=-1)
        step = np.sum(gap * first, axis=-1) / np.where(bend > 0.5 * speed, bend, speed)
        if np.max(np.abs(step) * np.sqrt(speed)) <= 1.0e-12 * size:
            break
        t[_INSIDE] = now - step if oval else np.clip(now - step, 0.0, 1.0)
    else:
        raise _Unsure("their nearest places cannot be told")
    place = directrix.point(t)
    far = _FAR_EXTRUDED * size
    if np.max(np.abs(t[_INSIDE] - guess) * np.sqrt(speed)) > 2.0 * far:
        raise _Unsure("their nearest places are far along its profile")
    normal = np.cross(first, vector)
    return place - flat, normal / np.linalg.norm(normal, axis=-1)[..., None], far


def _slopes() -> np.ndarray:
    """Derivatives of the shape functions of the 8-node element, ``(2, 9, 8)``, at its middle and its nodes."""
    x, y = (np.array(at, dtype=float)[:, None] for at in (
        (0, -1, 1, 1, -1, 0, 1, 0, -1), (0, -1, -1, 1, 1, -1, 0, 1, 0)))
    a, b = np.array((-1.0, 1.0, 1.0, -1.0)), np.array((-1.0, -1.0, 1.0, 1.0))
    along = 0.25 * a * (1 + b * y) * (2 * a * x + b * y)
    aside = 0.25 * b * (1 + a * x) * (2 * b * y + a * x)
    return np.stack((
        np.hstack((along, -x * (1 - y), 0.5 * (1 - y * y), -x * (1 + y), -0.5 * (1 - y * y))),
        np.hstack((aside, -0.5 * (1 - x * x), -y * (1 + x), 0.5 * (1 - x * x), -y * (1 - x)))))


_SLOPES = _slopes()


def _normals(grid: np.ndarray) -> np.ndarray:
    """Normals ``(3, 9, n)`` of the 8-node elements of a grid at their middles and nodes."""
    nu, nv = grid.shape[:2]
    nodes = np.stack([grid[i:nu - 2 + i:2, j:nv - 2 + j:2] for i, j in (
        (0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1))])
    (ax, ay, az), (bx, by, bz) = np.moveaxis((_SLOPES @ nodes.reshape(8, -1)).reshape(2, 9, -1, 3), -1, 1)
    return np.stack((ay * bz - az * by, az * bx - ax * bz, ax * by - ay * bx))


def _turned_over(before: np.ndarray, after: np.ndarray) -> bool:
    """Whether a sound 8-node element of a grid turns over, in part or as a whole.

    The middles of the elements hold no nodes, so they are not looked at.
    """
    old, new = _normals(before), _normals(after)
    sound = np.sum(old * old[:, :1], axis=0) > 0.0
    kept = (np.sum(new * new[:, :1], axis=0) > 0.0) & (np.sum(new * old, axis=0) > 0.0)
    return bool(np.any(sound.all(axis=0) & ~kept.all(axis=0)))


def fit_to_surface(geometry, face_id: int, grid: np.ndarray, quadratic: bool = False) -> np.ndarray:
    """The filled ``grid`` with its inside on the face's cylinder, cone or extrusion.

    The four sides never move. The grid itself is returned, to the last bit,
    where nothing is gained: on other surfaces, where the inside is on the
    surface to rounding, and where it is no farther off than twice what the
    sides are. So it is, with a warning, where a point cannot be placed with
    certainty: the sides do not lie on the surface within the tolerance of the
    model, a point is far off or belongs to another part of an extruded profile
    that comes back near itself, or the moved grid would fold or turn an
    element over. In a
    ``quadratic`` grid every other station holds mid-side nodes.
    """
    face = geometry.faces[face_id]
    surface = _support(face) if hasattr(face, "surface") else None
    if not isinstance(surface, (Cylinder, Cone, ExtrudedSurface)) or min(grid.shape[:2]) < 3 or (
            quadratic and grid.shape[:2] == (3, 3)):        # no node inside
        return grid
    try:
        return _fitted(surface, grid, geometry.tolerance, quadratic)
    except _Unsure as reason:
        warnings.warn(
            f"face {face_id}: the nodes inside it are filled in from its sides and may not lie on its "
            f"{type(surface).__name__}, because {reason}", RuntimeWarning, stacklevel=2)
        return grid


def _fitted(surface, grid: np.ndarray, tolerance, quadratic: bool) -> np.ndarray:
    extruded = isinstance(surface, ExtrudedSurface)
    found = (_extruded if extruded else _round)(surface, grid)
    if found is None:
        return grid
    move, normal, reach = found
    off = np.linalg.norm(move, axis=-1)
    sides = max(float(side.max()) for side in (off[0], off[-1], off[:, 0], off[:, -1]))
    # Large coordinates along the surface cost nothing, those across it do.
    origin = np.abs(surface.directrix.origin if extruded else surface.origin)
    rounding = _ROUNDING * np.sum(np.abs(normal) * (np.abs(grid[_INSIDE]) + origin), axis=-1).max()
    off = off[_INSIDE]
    if quadratic:       # the middle of an element has no node
        off[::2, ::2] = 0.0
    if off.max() <= max(2.0 * sides, rounding):
        return grid
    if not sides <= tolerance.effective_length(float(np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0)))):
        raise _Unsure(f"its sides are up to {sides:.3g} off it themselves")
    if not np.all(off <= reach):
        raise _Unsure(f"they are up to {off.max():.3g} off it")
    moved = grid.copy()
    moved[_INSIDE] += move[_INSIDE]
    if _turned_over(grid, moved) if quadratic else grid_folds(moved):
        raise _Unsure("the mesh would fold there")
    return moved
