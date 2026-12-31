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
# The preview is drawn with finer chords where those of its sides are this far off.
_CHORD_LIMIT = 0.5 * _LIMIT
# Points of a surface, per direction, that the search for the nearest one starts from.
_SEEDS = 25


def _support(face):
    """The surface a face is stored on; its chart only where that has no shape of its own."""
    surface, chart = face.surface, getattr(face, "parameterization", None)
    return chart if chart is not None and _filled_by_definition(surface) and not isinstance(surface, Plane) else surface


def _filled_by_definition(surface) -> bool:
    return surface is None or isinstance(surface, Plane) or (
        isinstance(surface, CoonsSurface) and not surface.has_boundaries)


def _polyline(points: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Point and slope at each parameter of an evenly divided polyline."""
    spans = len(points) - 1
    index = np.minimum((t * spans).astype(int), spans - 1)
    slope = (points[index + 1] - points[index]) * spans
    return points[index] + slope * (t - index / spans)[:, None], slope


def _ruled(surface, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    v = uv[:, 1, None]
    (first, du_first), (second, du_second) = (
        _polyline(side, uv[:, 0]) for side in (surface.first_boundary, surface.second_boundary))
    return first + v * (second - first), np.stack((du_first + v * (du_second - du_first), second - first), axis=1)


def _blended(surface, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    u, v = uv[:, 0, None], uv[:, 1, None]
    (bottom, du_bottom), (top, du_top) = (_polyline(side, uv[:, 0]) for side in (surface.bottom, surface.top))
    (left, dv_left), (right, dv_right) = (_polyline(side, uv[:, 1]) for side in (surface.left, surface.right))
    p00, p10, p01, p11 = surface.bottom[0], surface.bottom[-1], surface.top[0], surface.top[-1]
    low, high = p00 + u * (p10 - p00), p01 + u * (p11 - p01)
    value = bottom + v * (top - bottom) + left + u * (right - left) - low - v * (high - low)
    du = du_bottom + v * (du_top - du_bottom) + right - left - (p10 - p00) - v * (p11 - p01 - p10 + p00)
    dv = top - bottom + dv_left + u * (dv_right - dv_left) - (high - low)
    return value, np.stack((du, dv), axis=1)


def _nearest(evaluate, seeds: np.ndarray, points: np.ndarray, enough: float) -> np.ndarray:
    """Distance from each point to the nearest place found on a curve or surface.

    ``evaluate(t)`` gives the places ``(n, 3)`` and slopes ``(n, k, 3)`` at the
    parameters ``(n, k)``, which stay inside the box of the ``seeds``. From the
    best seed the search goes down by Gauss-Newton steps, shortened or taken
    one parameter at a time where the whole step does not help. It stops where
    a point is near ``enough``. Each result is the distance to a real place, so
    it is never too small.
    """
    low, high = seeds.min(axis=0), seeds.max(axis=0)
    samples = evaluate(seeds)[0]
    start = np.concatenate([
        np.argmin(np.sum((block[:, None, :] - samples[None, :, :]) ** 2, axis=2), axis=1)
        for block in np.array_split(points, len(points) // 512 + 1)])
    at, distance = seeds[start], np.linalg.norm(samples[start] - points, axis=1)
    left = np.flatnonzero(distance > enough)
    for _ in range(100):
        if not len(left):
            break
        places, slopes = evaluate(at[left])
        pull = np.einsum("nkj,nj->nk", slopes, points[left] - places)
        square = np.einsum("nkj,nlj->nkl", slopes, slopes)
        own = np.einsum("nkk->nk", square)
        single = np.divide(pull, own, out=np.zeros_like(pull), where=own > 0.0)
        count = seeds.shape[1]
        steps = [single * (np.arange(count) == k) for k in range(count)]
        if count == 2:
            determinant = own[:, 0] * own[:, 1] - square[:, 0, 1] ** 2
            full = np.stack((own[:, 1] * pull[:, 0] - square[:, 0, 1] * pull[:, 1],
                             own[:, 0] * pull[:, 1] - square[:, 0, 1] * pull[:, 0]), axis=1)
            regular = determinant > 1.0e-12 * own[:, 0] * own[:, 1]
            steps.insert(0, np.divide(full, determinant[:, None], out=np.zeros_like(full), where=regular[:, None]))
        before, best, where = distance[left], distance[left].copy(), at[left].copy()
        for scale in (1.0, 0.5, 0.125, 1.0 / 64.0, 1.0 / 4096.0):
            for step in steps:
                slow = np.flatnonzero(best > np.maximum(0.5 * before, enough))
                if not len(slow):
                    break
                trial = np.clip(at[left[slow]] + scale * step[slow], low, high)
                length = np.linalg.norm(evaluate(trial)[0] - points[left[slow]], axis=1)
                better = length < best[slow]
                best[slow[better]], where[slow[better]] = length[better], trial[better]
        distance[left], at[left] = best, where
        left = left[(best > enough) & (best < before * (1.0 - 1.0e-6))]
    return distance


def _distance(surface, points: np.ndarray, enough: float = 0.0) -> np.ndarray:
    """Distance of points ``(n, 3)`` from a surface; round ones and extrusions go on past their stored ends."""
    if isinstance(surface, (Cylinder, Cone)):
        offset = points - surface.origin
        along = offset @ surface.axis
        radius = np.linalg.norm(offset - along[:, None] * surface.axis, axis=1)
        if isinstance(surface, Cylinder):
            return np.abs(radius - surface.radius)
        slope = (surface.radius_end - surface.radius_start) / surface.height
        distance = np.abs(radius - surface.radius_start - slope * along) / np.hypot(1.0, slope)
        if slope:                           # past the tip of the cone, that is the nearest point
            foot = (along + slope * (radius - surface.radius_start)) / (1.0 + slope * slope)
            tip = np.hypot(along + surface.radius_start / slope, radius)
            distance = np.where(surface.radius_start + slope * foot < 0.0, tip, distance)
        return distance
    if isinstance(surface, ExtrudedSurface):
        line = np.asarray(surface.vector, dtype=float) / np.linalg.norm(surface.vector)

        def across(values):
            return values - (values @ line)[..., None] * line

        def profile(t):
            directrix = surface.directrix
            return across(np.asarray(directrix.point(t[:, 0]))), across(np.asarray(directrix.derivative(t[:, 0])))[:, None]

        ends = (0.0, 1.0, *surface.u_range)
        return _nearest(profile, np.linspace(min(ends), max(ends), 65)[:, None], across(points), enough)
    if isinstance(surface, RuledSurface):
        def evaluate(uv): return _ruled(surface, uv)
    elif isinstance(surface, CoonsSurface):
        def evaluate(uv): return _blended(surface, uv)
    else:
        def evaluate(uv): return surface.evaluate_many(uv), np.stack(surface.derivatives_many(uv), axis=1)
    t = np.linspace(0.0, 1.0, _SEEDS)
    return _nearest(evaluate, np.stack(np.meshgrid(t, t, indexing="ij"), axis=-1).reshape(-1, 2), points, enough)


def fill_departure(geometry, face_id: int, grid: np.ndarray | None = None) -> tuple[float, float]:
    """``(distance, size)``: how far the inside of a filled face is off its surface, and the size of the face.

    Taken on the evenly divided preview (:func:`mapped_face_grid`), so it is a
    property of the face: target size, refinement zones and element order do
    not change it. What the sides are off, being chords, is taken away.
    """
    surface = _support(geometry.faces[int(face_id)])
    if _filled_by_definition(surface):
        return 0.0, 0.0
    fineness = 1
    while True:
        if grid is None or fineness > 1:
            grid = mapped_face_grid(geometry, face_id, fineness=fineness)
            if grid is None:
                return 0.0, 0.0
        size = float(np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0)))
        distance = _distance(surface, grid.reshape(-1, 3), 0.01 * _LIMIT * size).reshape(grid.shape[:2])
        sides = max(float(side.max()) for side in (distance[0], distance[-1], distance[:, 0], distance[:, -1]))
        if sides <= _CHORD_LIMIT * size or fineness >= 256:
            return max(float(distance[1:-1, 1:-1].max()) - sides, 0.0), size
        fineness *= 4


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
        f"face's {type(_support(geometry.faces[int(face_id)])).__name__}, on a face {size:.6g} across, because the "
        "surface bulges between its edges. Mesh it with the native strategy, or split it into smaller patches."
    )


def _turns(geometry, edge: int, forward: bool, angle) -> float | None:
    """Turns of an edge round a surface; ``None`` where it passes the axis or cannot be followed.

    An edge need not be evenly parameterized. It is divided until its chords
    are nearly as long as itself and none of them goes a quarter of the way round.
    """
    length = float(geometry.edge_length(edge))
    count = 8
    while count <= 8192:
        points = np.asarray(geometry.sample_edge(edge, np.linspace(0.0, 1.0, count + 1)), dtype=float)
        turns = angle(points)
        if turns is None:
            return None
        steps = np.diff(turns)
        steps -= np.round(steps)
        if (np.abs(steps).max() <= 0.25
                and np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1)) >= 0.9 * length):
            return float(np.sum(steps)) * (1.0 if forward else -1.0)
        count *= 4
    return None


def _single_rim(geometry, face) -> bool:
    """Whether the only loop of a face goes round its cylinder, cone or closed extrusion."""
    surface = _support(face)
    if face.holes:
        return False
    if isinstance(surface, (Cylinder, Cone)):
        def angle(points):
            offset = points - surface.origin
            x, y = offset @ surface.radial_direction, offset @ np.cross(surface.axis, surface.radial_direction)
            radius = np.hypot(x, y)
            # Through the tip of a cone the loop encloses the face.
            return None if radius.min() <= 1.0e-9 * radius.max() else np.arctan2(y, x) / (2.0 * np.pi)
    elif isinstance(surface, ExtrudedSurface):
        ends = np.asarray(surface.directrix.point(np.array([0.0, 1.0])), dtype=float)
        lower, upper = surface.directrix.bounds()
        if np.linalg.norm(ends[1] - ends[0]) > 1.0e-9 * np.linalg.norm(upper - lower):
            return False
        first, last = surface.u_range

        def angle(points):
            return first + surface.local_uv_many(points)[:, 0] * (last - first)
    else:
        return False
    total = 0.0
    for use in face.loop:
        turns = _turns(geometry, use.edge, use.forward, angle)
        if turns is None:
            return False
        total += turns
    return bool(round(total))


def refuse_single_rim(geometry, face_id: int) -> None:
    """Refuse a face whose one rim goes round its surface: the rim does not say what it encloses."""
    face = geometry.faces[int(face_id)]
    if _single_rim(geometry, face):
        kind = type(_support(face)).__name__
        raise MeshError(
            f"face {face_id} has a single rim that goes round its {kind}, so its edges do not enclose it and it cannot "
            "be meshed. Divide it into panels between straight edges: a cone into panels that meet at its point, a "
            "wall into panels between two rims."
        )
