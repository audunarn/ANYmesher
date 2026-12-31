"""Whether a face filled from its sides alone lies on the surface it is stored on.

The mapped route fills a face from its four sides (:mod:`anymesher.mapped`) and
never looks at the surface. On a plane, and on a cylinder, cone or extrusion
between straight sides, that fill *is* the surface. It is not where the surface
bulges between its edges, nor where one rim goes round a cone or a wall: the
fill then spans the rim like a drum skin, and a cone becomes a flat disc.
"""
from __future__ import annotations

import numpy as np
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane, RuledSurface

from ._mapped_fold import mapped_face_grid
from .errors import MeshError

__all__ = ["fill_departure", "leaves_surface", "refuse_departure", "refuse_single_rim"]

# Largest distance from the surface, as a share of the size (the diagonal of the
# box) of the face. Ordinary pipe panels, also with ends cut at 70 degrees or on
# another pipe, stay below 0.0017; the piece of a pipe inside a branch of a tenth
# of its radius has 0.009, a flat disc 0.25 or more.
_LIMIT = 0.005
# Chords per edge that tell which way a rim goes: less than half a turn each.
_RIM_CHORDS = 8
_SEEDS = 24
# Stations per direction compared on a ruled or blended surface. Its inverse is
# slow, and it varies no faster than the curves along its edges.
_BLEND_STATIONS = 9


def _evaluable(face):
    parameterization = getattr(face, "parameterization", None)
    return face.surface if parameterization is None else parameterization


def _filled_by_definition(surface) -> bool:
    return surface is None or isinstance(surface, Plane) or (
        isinstance(surface, CoonsSurface) and not surface.has_boundaries)


def _closest(surface, points: np.ndarray) -> np.ndarray:
    """Points of a surface without an inverse of its own, near the given ones.

    The best of a grid of samples, improved by Gauss-Newton steps that are only
    taken where they help. Every result is a point of the surface, so its
    distance is never too small.
    """
    t = np.linspace(0.0, 1.0, _SEEDS + 1)
    seeds = np.stack(np.meshgrid(t, t, indexing="ij"), axis=-1).reshape(-1, 2)
    samples = np.asarray(surface.evaluate_many(seeds), dtype=float)
    start = np.concatenate([
        np.argmin(np.sum((block[:, None, :] - samples[None, :, :]) ** 2, axis=2), axis=1)
        for block in np.array_split(points, len(points) // 512 + 1)])
    uv, nearest = seeds[start], samples[start]
    distance = np.linalg.norm(nearest - points, axis=1)
    for _ in range(12):
        du, dv = surface.derivatives_many(uv)
        miss = points - nearest
        a, b, c = (np.einsum("ij,ij->i", x, y) for x, y in ((du, du), (du, dv), (dv, dv)))
        p, q = np.einsum("ij,ij->i", du, miss), np.einsum("ij,ij->i", dv, miss)
        determinant = a * c - b * b
        with np.errstate(all="ignore"):
            step = np.stack(((c * p - b * q) / determinant, (a * q - b * p) / determinant), axis=1)
        trial = np.clip(uv + np.where(np.isfinite(step), step, 0.0), 0.0, 1.0)
        moved = np.asarray(surface.evaluate_many(trial), dtype=float)
        length = np.linalg.norm(moved - points, axis=1)
        better = length < distance
        if not better.any():
            break
        uv, nearest = np.where(better[:, None], trial, uv), np.where(better[:, None], moved, nearest)
        distance = np.where(better, length, distance)
    return nearest


def _distance(geometry, face_id: int, surface, points: np.ndarray) -> np.ndarray:
    """Distance of points ``(n, 3)`` from a surface; round ones and extrusions go on past their stored ends."""
    if isinstance(surface, (Cylinder, Cone)):
        offset = points - surface.origin
        along = offset @ surface.axis
        radius = np.linalg.norm(offset - along[:, None] * surface.axis, axis=1)
        if isinstance(surface, Cylinder):
            return np.abs(radius - surface.radius)
        slope = (surface.radius_end - surface.radius_start) / surface.height
        return np.abs(radius - surface.radius_start - slope * along) / np.hypot(1.0, slope)
    if isinstance(surface, ExtrudedSurface):
        # The surface goes on along its lines, which may lean: only what is square to them counts.
        miss = surface.evaluate_many(surface.local_uv_many(points)) - points
        along = np.asarray(surface.vector, dtype=float)
        along = along / np.linalg.norm(along)
        return np.linalg.norm(miss - (miss @ along)[:, None] * along, axis=1)
    elif hasattr(surface, "derivatives_many"):
        nearest = _closest(surface, points)
    else:
        uv = geometry.face_local_uv_many(face_id, points)
        nearest = np.array([surface.evaluate(float(u), float(v)) for u, v in uv]).reshape(-1, 3)
    return np.linalg.norm(nearest - points, axis=1)


def fill_departure(geometry, face_id: int, grid: np.ndarray | None = None) -> tuple[float, float]:
    """``(distance, size)``: how far the inside of a filled face is off its surface, and the size of the face.

    Taken on the evenly divided preview (:func:`mapped_face_grid`), so it is a
    property of the face: target size, refinement zones and element order do
    not change it. What the sides are off, being chords, is taken away.
    """
    surface = _evaluable(geometry.faces[int(face_id)])
    if _filled_by_definition(surface):
        return 0.0, 0.0
    if grid is None:
        grid = mapped_face_grid(geometry, face_id)
        if grid is None:
            return 0.0, 0.0
    size = float(np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0)))
    if isinstance(surface, (RuledSurface, CoonsSurface)):
        grid = grid[np.ix_(*(np.unique(np.linspace(0, n - 1, min(n, _BLEND_STATIONS)).round().astype(int))
                             for n in grid.shape[:2]))]
    distance = _distance(geometry, face_id, surface, grid.reshape(-1, 3)).reshape(grid.shape[:2])
    sides = max(float(side.max()) for side in (distance[0], distance[-1], distance[:, 0], distance[:, -1]))
    return max(float(distance[1:-1, 1:-1].max()) - sides, 0.0), size


def leaves_surface(geometry, face_id: int, grid: np.ndarray | None = None) -> bool:
    """Whether a face must not be mapped because its filling does not lie on its surface."""
    distance, size = fill_departure(geometry, face_id, grid)
    return not distance <= _LIMIT * size


def refuse_departure(geometry, face_id: int) -> None:
    """Refuse to map a face whose filling does not lie on its surface."""
    distance, size = fill_departure(geometry, face_id)
    if distance <= _LIMIT * size:
        return
    refuse_single_rim(geometry, face_id)
    raise MeshError(
        f"face {face_id}: a mapped mesh is filled from the four sides and would lie up to {distance:.6g} from the "
        f"face's {type(_evaluable(geometry.faces[int(face_id)])).__name__}, on a face {size:.6g} across, because the "
        "surface bulges between its edges. Mesh it with the native strategy, or split it into smaller patches."
    )


def _single_rim(geometry, face) -> bool:
    """Whether the only loop of a face goes round its cylinder, cone or closed extrusion."""
    surface = _evaluable(face)
    if face.holes or not isinstance(surface, (Cylinder, Cone, ExtrudedSurface)):
        return False
    extruded = isinstance(surface, ExtrudedSurface)
    if extruded:
        ends = np.asarray(surface.directrix.point(np.array([0.0, 1.0])), dtype=float)
        lower, upper = surface.directrix.bounds()
        if np.linalg.norm(ends[1] - ends[0]) > 1.0e-9 * np.linalg.norm(upper - lower):
            return False
    fractions = np.arange(_RIM_CHORDS) / _RIM_CHORDS
    points = np.concatenate([
        np.asarray(geometry.sample_edge(use.edge, fractions if use.forward else 1.0 - fractions), dtype=float)
        for use in face.loop])
    if extruded:
        first, last = surface.u_range
        turns = first + surface.local_uv_many(points)[:, 0] * (last - first)
    else:
        offset = points - surface.origin
        x, y = offset @ surface.radial_direction, offset @ np.cross(surface.axis, surface.radial_direction)
        radius = np.hypot(x, y)
        if radius.min() <= 1.0e-9 * radius.max():
            return False                    # through the tip of a cone: the loop encloses the face
        turns = np.arctan2(y, x) / (2.0 * np.pi)
    steps = np.diff(turns, append=turns[:1])
    return bool(round(float(np.sum(steps - np.round(steps)))))


def refuse_single_rim(geometry, face_id: int) -> None:
    """Refuse a face whose one rim goes round its surface: the rim does not say what it encloses."""
    face = geometry.faces[int(face_id)]
    if _single_rim(geometry, face):
        kind = type(_evaluable(face)).__name__
        raise MeshError(
            f"face {face_id} has a single rim that goes round its {kind}, so its edges do not enclose it and it cannot "
            "be meshed. Divide it into panels between straight edges: a cone into panels that meet at its point, a "
            "wall into panels between two rims."
        )
