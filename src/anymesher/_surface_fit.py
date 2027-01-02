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

from ._support_departure import _support

__all__ = ["fit_to_surface"]

_INSIDE = (slice(1, -1), slice(1, -1))
# A point no farther off than this many roundings of its coordinates is on the surface.
_ROUNDING = 16.0 * np.finfo(float).eps
# A point is moved at most this share of the radius there, and on an extrusion this share of the size of the face.
_FAR_ROUND, _FAR_EXTRUDED = 0.25, 0.05


class _Unsure(Exception):
    """A point cannot be placed with certainty; the text says why."""


def _round(surface, grid: np.ndarray, nodes: np.ndarray):
    """``(move, normal, reach)`` of a grid and a cylinder or cone.

    The way of each point to the surface and the direction square to it, and for those inside the most allowed.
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
    return np.where(radius[..., None] > 0.0, move, off[..., None] * surface.axis), normal, _FAR_ROUND * (
        radius - off / length)[_INSIDE]


def _lean(surface) -> float:
    """How much an extrusion enlarges the rounding of a point that is taken to the plane of its profile."""
    vector = np.asarray(surface.vector, dtype=float)
    return float(np.linalg.norm(vector) / abs(vector @ surface.directrix.normal))


def _extruded(surface, grid: np.ndarray, nodes: np.ndarray):
    """``(move, normal, reach)`` of a grid and an extrusion, as for :func:`_round`.

    ``None`` where it is on the surface already. Each point goes to the nearest
    place in the plane of the profile, which is the shortest way where the
    extrusion is square to it. The parameters inside start from those of the
    four sides, so that a point stays on its own part of a profile that comes
    back near itself. A side taken to be on another part is off the surface by
    the gap between them, which the caller sees. Only ``nodes`` are looked for.
    """
    directrix, vector = surface.directrix, np.asarray(surface.vector, dtype=float)
    size = np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0))
    flat = grid - surface.extrusion_coordinate(grid)[..., None] * vector
    a, b, c, d = flat[:, 0], flat[-1], flat[:, -1], flat[0]
    # Between straight sides and two ends divided alike the filling is the surface.
    for first, second, along, other in ((a, c, b, d), (b, d, a, c)):
        if max(np.abs(second - first).max(), np.abs(along - along[0]).max(),
               np.abs(other - other[0]).max()) <= _ROUNDING * _lean(surface) * size:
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
    inside = np.zeros((nu, nv), dtype=bool)     # the sides have their places; a profile may stand still at its end
    inside[_INSIDE] = nodes
    wanted, guess = flat[inside], t[inside]
    now = guess
    # Far from the origin of the model the steps end at the rounding of the coordinates.
    least = max(1.0e-12 * size, _ROUNDING * (np.abs(flat).max() + np.abs(directrix.origin).max()))
    for _ in range(40):
        gap, first = directrix.point(now) - wanted, directrix.derivative(now)
        speed = np.sum(first * first, axis=-1)
        if not np.all(speed > 0.0):
            raise _Unsure("its profile stands still somewhere")
        bend = speed + np.sum(gap * directrix.second_derivative(now), axis=-1)
        step = np.sum(gap * first, axis=-1) / np.where(bend > 0.5 * speed, bend, speed)
        if np.max(np.abs(step) * np.sqrt(speed)) <= least:
            break
        now = now - step if oval else np.clip(now - step, 0.0, 1.0)
    else:
        raise _Unsure("their nearest places cannot be told")
    far = _FAR_EXTRUDED * size
    if np.max(np.abs(now - guess) * np.sqrt(speed)) > 2.0 * far:
        raise _Unsure("their nearest places are far along its profile")
    t[inside] = now
    place = directrix.point(t)
    normal = np.cross(directrix.derivative(t), vector)
    length = np.linalg.norm(normal, axis=-1)[..., None]
    return place - flat, np.divide(normal, length, out=np.zeros_like(normal), where=length > 0.0), far


def _shapes(count: int, quadratic: bool) -> np.ndarray:
    """Shape functions of the 4- or 8-node element and their derivatives, ``(3, places, nodes)``.

    At ``count`` times ``count`` places evenly over the element, its edges included.
    """
    x, y = (at.reshape(-1, 1) for at in np.meshgrid(*2 * (np.linspace(-1.0, 1.0, count),), indexing="ij"))
    a, b = np.array((-1.0, 1.0, 1.0, -1.0)), np.array((-1.0, -1.0, 1.0, 1.0))
    p, q = 1.0 + a * x, 1.0 + b * y
    if not quadratic:
        return 0.25 * np.stack((p * q, a * q, b * p))
    s, t = 0.5 * (1.0 - x * x), 0.5 * (1.0 - y * y)
    return np.stack((
        np.hstack((0.25 * p * q * (p + q - 3.0), s * (1 - y), t * (1 + x), s * (1 + y), t * (1 - x))),
        np.hstack((0.25 * a * q * (2 * p + q - 3.0), -x * (1 - y), t, -x * (1 + y), -t)),
        np.hstack((0.25 * b * p * (2 * q + p - 3.0), -s, -y * (1 + x), s, -y * (1 - x)))))


# The nodes of an element in its grid, and the places looked at: an 8-node element can turn over between its nodes.
_ELEMENTS = {
    False: (1, ((0, 0), (1, 0), (1, 1), (0, 1)), _shapes(3, False)),
    True: (2, ((0, 0), (2, 0), (2, 2), (0, 2), (1, 0), (2, 1), (1, 2), (0, 1)), _shapes(5, True))}


# Elements looked at together, few enough to stay in the cache of the processor.
_BLOCK = 256


def _facing(grid: np.ndarray, normal: np.ndarray, quadratic: bool) -> np.ndarray:
    """How the elements of a grid lie to the normal of the surface, at places all over each.

    Their own normal there times that of the surface, which is taken between its values at the nodes.
    """
    step, nodes, shapes = _ELEMENTS[quadratic]
    nu, nv = (size - step for size in grid.shape[:2])
    points, normals = (np.stack([part[i:nu + i:step, j:nv + j:step] for i, j in nodes]).reshape(len(nodes), -1, 3)
                       for part in (grid, normal))
    facing = np.empty((shapes.shape[1], points.shape[1]))
    for first in range(0, points.shape[1], _BLOCK):
        block = slice(first, first + _BLOCK)
        (ax, ay, az), (bx, by, bz) = (shapes[k] @ points[:, block].transpose(2, 0, 1) for k in (1, 2))
        nx, ny, nz = shapes[0] @ normals[:, block].transpose(2, 0, 1)
        facing[:, block] = (ay * bz - az * by) * nx + (az * bx - ax * bz) * ny + (ax * by - ay * bx) * nz
    return facing


def _turned_over(before: np.ndarray, after: np.ndarray, normal: np.ndarray, quadratic: bool) -> bool:
    """Whether an element of a grid that lies the right way round at a place no longer does.

    Each is compared with the surface there. Neighbours, and the corners
    of one element, can rightly differ by more than a right angle on a coarse
    grid, so they are not compared with each other.
    """
    new = _facing(after, normal, quadratic)
    if new.sum() < 0.0:
        new = -new
    if new.min() > 1.0e-12 * new.max():     # they all lie one way
        return False
    old, new = _facing(before, normal, quadratic), _facing(after, normal, quadratic)
    if old.sum() < 0.0:
        old, new = -old, -new
    least = 1.0e-12 * old.max()
    return bool(np.any((old > least) & (new <= least)))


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
    nodes = np.ones((grid.shape[0] - 2, grid.shape[1] - 2), dtype=bool)
    if quadratic:       # the middle of an element has no node
        nodes[::2, ::2] = False
    found = (_extruded if extruded else _round)(surface, grid, nodes)
    if found is None:
        return grid
    move, normal, reach = found
    off = np.linalg.norm(move, axis=-1)
    sides = max(float(side.max()) for side in (off[0], off[-1], off[:, 0], off[:, -1]))
    # Large coordinates along the surface cost nothing, those across it do.
    origin = np.abs(surface.directrix.origin if extruded else surface.origin)
    rounding = _ROUNDING * np.sum(np.abs(normal[_INSIDE]) * (np.abs(grid[_INSIDE]) + origin), axis=-1).max()
    if extruded:
        rounding *= _lean(surface)
    off = off[_INSIDE] * nodes
    if off.max() <= max(2.0 * sides, rounding):
        return grid
    if not sides <= tolerance.effective_length(float(np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0)))):
        raise _Unsure(f"its sides are up to {sides:.3g} off it themselves")
    if not np.all(off <= reach):
        raise _Unsure(f"they are up to {off.max():.3g} off it")
    moved = grid.copy()
    moved[_INSIDE] += move[_INSIDE]
    if _turned_over(grid, moved, normal, quadratic):
        raise _Unsure("the mesh would fold there")
    return moved
