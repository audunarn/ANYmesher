"""Whether a face filled from its sides alone lies on the surface it is stored on.

The mapped route fills a face from its four sides (:mod:`anymesher.mapped`) and
never looks at the surface. On a plane, and on a cylinder, cone or extrusion
between straight sides, that fill *is* the surface. It is not where the surface
bulges between its edges, nor where one rim goes round a cone or a wall: the
fill then spans the rim like a drum skin, and a cone becomes a flat disc.
"""
from __future__ import annotations

import numpy as np
from anygeometry.errors import GeometryError
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.nurbs import NurbsSurface
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane, RuledSurface

from ._mapped_fold import mapped_face_grid
from .errors import MeshError

__all__ = ["fill_departure", "has_single_rim", "leaves_surface", "refuse_departure", "refuse_single_rim"]

# Largest distance from the surface, as a share of the size (the diagonal of the
# box) of the face. Ordinary pipe panels, also with ends cut at 70 degrees or on
# another pipe, stay below 0.0017; the piece of a pipe inside a branch of a tenth
# of its radius has 0.009, a flat disc 0.25 or more.
_LIMIT = 0.005
# The preview is drawn with finer chords where those of its sides are this far off.
_CHORD_LIMIT = 0.5 * _LIMIT
# The facets that stand for a surface follow it this closely.
_ACCURACY = 0.1 * _LIMIT
_KNOWN = (Cylinder, Cone, ExtrudedSurface, RuledSurface, CoonsSurface, NurbsSurface)
# More facets, or chords of a profile, are not made.
_MOST = 20000
# Pairs of a point and a piece of facets that are looked at together.
_AT_ONCE = 1_000_000


def _support(face):
    """The surface a face is stored on; its chart only where that has no shape of its own."""
    surface, chart = face.surface, getattr(face, "parameterization", None)
    return chart if chart is not None and _filled_by_definition(surface) and not isinstance(surface, Plane) else surface


def _filled_by_definition(surface) -> bool:
    return surface is None or isinstance(surface, Plane) or (
        isinstance(surface, CoonsSurface) and not surface.has_boundaries)


def _polyline(points: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Point at each parameter of an evenly divided polyline."""
    spans = len(points) - 1
    index = np.minimum((t * spans).astype(int), spans - 1)
    return points[index] + (points[index + 1] - points[index]) * (t * spans - index)[:, None]


def _spans(t: np.ndarray, start: np.ndarray, end: np.ndarray, degree: int, accuracy: float, most: int) -> np.ndarray:
    """Parameters that divide a direction of a surface so that no bulge hides between the places sampled.

    Between two ``t`` the surface is a polynomial of ``degree``, or a quotient
    of two. One that is flat at more places than its degree is flat all over,
    so each span gets as many parts as that takes with three places in each.
    ``start`` and ``end`` hold how far the points that draw a span have come.
    Spans that together are hardly a step are taken as one, so that crowded ones
    cost little; a longer span is never put together with others, unless there
    would be more than ``most`` parts.
    """
    parts, shortest = max(1, degree - 1), 5.0 * accuracy
    while True:
        kept = [0]
        for i in range(1, len(start)):
            if end[i] - start[kept[-1]] > shortest:
                kept.append(i)
        if len(kept) * parts <= most or len(kept) == 1:
            break
        shortest *= 2.0
    t = np.append(t[kept], t[-1])
    return np.unique(np.concatenate([t[:-1] + (t[1:] - t[:-1]) * k / parts for k in range(parts)] + [t[-1:]]))


def _travel(*lines: np.ndarray) -> np.ndarray:
    """How far lines ``(n, 3)`` of matched points have come at each point, the farthest of them."""
    steps = np.max([np.linalg.norm(np.diff(line, axis=0), axis=1) for line in lines], axis=0)
    return np.concatenate(([0.0], np.cumsum(steps)))


def _samples(accuracy: float, most: int, *sides: np.ndarray) -> np.ndarray:
    """Divisions at the points of evenly divided polylines."""
    found = []
    for points in sides:
        travel = _travel(points)
        found.append(_spans(np.linspace(0.0, 1.0, len(points)), travel[:-1], travel[1:], 1, accuracy, most))
    return np.concatenate(found)


def _knot_spans(knots, degree: int, limits, controls: np.ndarray, accuracy: float) -> np.ndarray:
    """Divisions at the knots of one direction of a NURBS surface, the first one of ``controls``."""
    knots, (first, last) = np.asarray(knots, dtype=float), limits
    low, high = min(limits), max(limits)        # a chart may run against its knots
    t = np.unique(np.concatenate(([low], knots[(knots > low) & (knots < high)], [high])))
    # A span lies within the hull of the controls that draw it.
    travel = _travel(*np.swapaxes(controls, 0, 1))
    own = np.clip(np.searchsorted(knots, t[:-1], side="right") - 1, degree, len(controls) - 1)
    return (_spans(t, travel[own - degree], travel[own], degree, accuracy, _MOST // 50) - first) / (last - first)


def _ruled(surface, uv: np.ndarray) -> np.ndarray:
    first, second = (_polyline(side, uv[:, 0]) for side in (surface.first_boundary, surface.second_boundary))
    return first + uv[:, 1, None] * (second - first)


def _blended(surface, uv: np.ndarray) -> np.ndarray:
    u, v = uv[:, 0, None], uv[:, 1, None]
    bottom, top = _polyline(surface.bottom, uv[:, 0]), _polyline(surface.top, uv[:, 0])
    left, right = _polyline(surface.left, uv[:, 1]), _polyline(surface.right, uv[:, 1])
    p00, p10, p01, p11 = surface.bottom[0], surface.bottom[-1], surface.top[0], surface.top[-1]
    low, high = p00 + u * (p10 - p00), p01 + u * (p11 - p01)
    return bottom + v * (top - bottom) + left + u * (right - left) - low - v * (high - low)


def _from_segments(points: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Distance of points from segments, both ``(..., 3)`` and matched one to one."""
    along = second - first
    length = np.sum(along * along, axis=-1)
    part = np.sum((points - first) * along, axis=-1)
    part = np.clip(np.divide(part, length, out=np.zeros_like(part), where=length > 0.0), 0.0, 1.0)
    return np.linalg.norm(points - first - part[..., None] * along, axis=-1)


def _from_triangles(points: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Distance of points ``(n, 3)`` from triangles ``(n, 3, 3)``, matched one to one."""
    a, b, c = corners[:, 0], corners[:, 1], corners[:, 2]
    distance = np.minimum(np.minimum(_from_segments(points, a, b), _from_segments(points, b, c)),
                          _from_segments(points, c, a))
    normal = np.cross(b - a, c - a)
    size = np.linalg.norm(normal, axis=1)
    above = size > 0.0
    for first, second in ((a, b), (b, c), (c, a)):
        above &= np.sum(np.cross(second - first, points - first) * normal, axis=1) >= 0.0
    distance[above] = np.abs(np.sum((points - a)[above] * normal[above], axis=1)) / size[above]
    return distance


def _from_curve(place, points: np.ndarray, accuracy: float) -> np.ndarray:
    """Distance of points from the curve ``place(t)`` for ``t`` from 0 to 1, drawn with chords."""
    t = np.linspace(0.0, 1.0, 65)
    places = place(t)
    while len(t) < _MOST // 10:
        middle = 0.5 * (t[:-1] + t[1:])
        between = place(middle)
        coarse = _from_segments(between, places[:-1], places[1:]) > accuracy
        if not np.any(coarse):
            break
        rows = np.flatnonzero(coarse)
        t, places = np.insert(t, rows + 1, middle[rows]), np.insert(places, rows + 1, between[rows], axis=0)
    return np.min(_from_segments(points[:, None], places[None, :-1], places[None, 1:]), axis=1)


def _twist(grid: np.ndarray) -> np.ndarray:
    """How far the four parts of each piece ``(3, 3, n, 3)`` are off the triangles they are drawn with, at most.

    The middle of a twisted part lies half way between its two diagonals.
    """
    first, second = grid[1:, 1:] - grid[:-1, :-1], grid[:-1, 1:] - grid[1:, :-1]
    normal = np.cross(first, second)
    size = np.linalg.norm(normal, axis=3)
    apart = np.abs(np.sum((grid[1:, :-1] - grid[:-1, :-1]) * normal, axis=3))
    return 0.5 * np.divide(apart, size, out=np.zeros_like(size), where=size > 0.0).max(axis=(0, 1))


def _facets(place, breaks, accuracy: float, points: np.ndarray) -> np.ndarray:
    """Places ``(3, 3, n, 3)`` on ``n`` pieces of the surface ``place(uv)`` over the unit square.

    Each piece is halved until it is short, straight and hardly twisted, so
    that the triangles between its nine places follow the surface. The first
    division is at the ``breaks`` of both parameters, where the surface may turn
    or begin to bulge, so that none of that hides inside a piece. Nothing else is
    assumed about the parameters, which may be very uneven. Pieces too far away
    to be nearest to any of the ``points`` are left out, so a small face cut
    out of a large surface needs no more facets than others.
    """
    heart = 0.5 * (points.min(axis=0) + points.max(axis=0))
    spread = np.linalg.norm(points - heart, axis=1).max()
    nearest = np.inf
    t = [np.union1d(np.linspace(0.0, 1.0, 9), np.clip(own, 0.0, 1.0)) for own in breaks]
    low = np.stack(np.meshgrid(t[0][:-1], t[1][:-1], indexing="ij"), axis=-1).reshape(-1, 2)
    high = np.stack(np.meshgrid(t[0][1:], t[1][1:], indexing="ij"), axis=-1).reshape(-1, 2)
    done, long = [], None
    for _ in range(80):
        at = np.stack((low, 0.5 * (low + high), high))
        uv = np.stack([np.stack((at[i, :, 0], at[j, :, 1]), axis=1) for i in range(3) for j in range(3)])
        grid = place(uv.reshape(-1, 2)).reshape(3, 3, -1, 3)
        whole = np.all(np.isfinite(grid), axis=(0, 1, 3))
        if not np.all(whole):       # a surface of another kind had no place for some of it
            low, high, grid = low[whole], high[whole], grid[:, :, whole]
        if not len(low):
            break
        if long is None:
            long = np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0)) / 12.0
        away = np.linalg.norm(grid - heart, axis=3)
        nearest = min(nearest, float(away.min()))
        # Twice the reach of its nine places, for what a piece may bulge beyond them.
        reach = np.linalg.norm(grid - grid[1, 1], axis=3).max(axis=(0, 1))
        near = away[1, 1] - 2.0 * reach <= nearest + 2.0 * spread
        low, high, grid = low[near], high[near], grid[:, :, near]
        worst = []
        for lines in (grid, grid.swapaxes(0, 1)):
            length = np.linalg.norm(lines[1] - lines[0], axis=2) + np.linalg.norm(lines[2] - lines[1], axis=2)
            off = _from_segments(lines[1], lines[0], lines[2])
            worst.append(np.maximum(length.max(axis=0) / max(long, 1.0e-300), off.max(axis=0) / accuracy))
        worst = np.stack(worst, axis=1)
        worst = np.maximum(worst, (worst == worst.max(axis=1)[:, None]) * (_twist(grid) / accuracy)[:, None])
        split = worst.max(axis=1) > 1.0
        if sum(piece.shape[2] for piece in done) + len(low) + np.count_nonzero(split) > _MOST:
            split[:] = False
        done.append(grid[:, :, ~split])
        if not np.any(split):
            break
        low, high, along = low[split], high[split], np.argmax(worst[split], axis=1)
        rows, middle = np.arange(len(low)), 0.5 * (low + high)
        upper, lower = low.copy(), high.copy()
        upper[rows, along], lower[rows, along] = middle[rows, along], middle[rows, along]
        low, high = np.concatenate((low, upper)), np.concatenate((lower, high))
    return np.concatenate(done, axis=2) if done else np.empty((3, 3, 0, 3))


def _from_surface(place, breaks, points: np.ndarray, accuracy: float) -> np.ndarray:
    """Distance of points from the surface ``place(uv)`` over the unit square, drawn with facets."""
    grid = _facets(place, breaks, accuracy, points)
    if not grid.shape[2]:
        return np.full(len(points), np.inf)
    centre = grid[1, 1]
    ring = grid[[0, 1, 2, 2, 2, 1, 0, 0], [0, 0, 0, 1, 2, 2, 2, 1]]
    reach = np.linalg.norm(ring - centre, axis=2).max(axis=0)
    lot = max(1, _AT_ONCE // len(reach))
    if len(points) > lot:       # so that many pieces do not need much memory
        return np.concatenate([_from_facets(centre, ring, reach, points[i:i + lot], accuracy)
                               for i in range(0, len(points), lot)])
    return _from_facets(centre, ring, reach, points, accuracy)


def _from_facets(centre, ring, reach, points: np.ndarray, accuracy: float) -> np.ndarray:
    middle = centre.mean(axis=0)
    p, c = points - middle, centre - middle
    apart = np.sqrt(np.maximum(np.sum(p * p, axis=1)[:, None] + np.sum(c * c, axis=1) - 2.0 * p @ c.T, 0.0))
    # First the piece whose middle is nearest, then those that can be nearer than that:
    # by the ball round the piece, and by the box round it, which is much smaller for a steep one.
    distance = _from_pieces(centre, ring, points, apart.argmin(axis=1))
    row, piece = np.nonzero(apart - reach <= distance[:, None] + accuracy)
    low, high = np.minimum(centre, ring.min(axis=0)), np.maximum(centre, ring.max(axis=0))
    found, lot, few = [], _AT_ONCE // 20, _AT_ONCE // 200
    for i in range(0, len(row), lot):
        own, other = row[i:i + lot], piece[i:i + lot]
        gap = np.linalg.norm(np.maximum(np.maximum(low[other] - points[own], points[own] - high[other]), 0.0), axis=1)
        near = gap < distance[own]
        found.append((gap[near], own[near], other[near]))
    if found:
        gap, row, piece = (np.concatenate(part) for part in zip(*found))
        order = np.argsort(gap, kind="stable")      # the nearest boxes first leave the fewest others to look at
        gap, row, piece = gap[order], row[order], piece[order]
        for i in range(0, len(row), few):
            near = i + np.flatnonzero(gap[i:i + few] < distance[row[i:i + few]])
            np.minimum.at(distance, row[near], _from_pieces(centre, ring, points[row[near]], piece[near]))
    return distance


def _from_pieces(centre, ring, points: np.ndarray, piece: np.ndarray) -> np.ndarray:
    """Distance of points from the eight triangles of a piece each, matched one to one."""
    return np.min([_from_triangles(points, np.stack((centre[piece], ring[k, piece], ring[(k + 1) % 8, piece]), axis=1))
                   for k in range(8)], axis=0)


def _by_guess(place, grid: np.ndarray, enough: float) -> np.ndarray | None:
    """Distance of a filled grid from places of a whole patch, first those that belong to it by their order.

    Never too small, because each is the distance from a place that is on the
    surface. For an ordinary patch no more than ``enough``, so that it needs no
    facets; a few steps towards nearer places are made where it is more.
    ``None`` where the corners of the grid are not those of the surface.
    """
    chart = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    own, corners = place(chart), grid[[0, -1, -1, 0], [0, 0, -1, -1]]
    apart = np.linalg.norm(own[None] - corners[:, None], axis=2)
    match = np.argmin(apart, axis=1)
    if len(set(match.tolist())) < 4 or apart.min(axis=1).max() > _LIMIT * np.linalg.norm(np.ptp(corners, axis=0)):
        return None
    p00, p10, p11, p01 = chart[match]
    even = [np.linspace(0.0, 1.0, n) for n in grid.shape[:2]]

    def at(s, t):
        s, t = s[:, None, None], t[None, :, None]
        uv = (1.0 - t) * ((1.0 - s) * p00 + s * p10) + t * ((1.0 - s) * p01 + s * p11)
        return uv, place(uv.reshape(-1, 2)).reshape(grid.shape)

    _, found = at(*even)
    distance = np.linalg.norm(found - grid, axis=2)
    if not np.all(np.isfinite(distance)):
        return None
    if distance.max() <= 0.5 * _LIMIT * np.linalg.norm(np.ptp(corners, axis=0)):
        return distance
    # The sides are divided evenly by length, the parameters of the surface may not be.
    stations = []
    for k, line in enumerate(even):
        length = np.linalg.norm(np.diff(found, axis=k), axis=2).sum(axis=1 - k)
        along = np.concatenate(([0.0], np.cumsum(length)))
        stations.append(np.interp(line * along[-1], along, line) if along[-1] > 0.0 else line)
    uv, found = at(*stations)
    again = np.linalg.norm(found - grid, axis=2)
    if again.max() > enough:
        far = again > 0.5 * enough
        again[far] = _step_nearer(place, uv[far], found[far], grid[far], again[far], enough)
    return np.fmin(distance, again)


def _step_nearer(place, uv: np.ndarray, found: np.ndarray, points: np.ndarray, distance: np.ndarray,
                 enough: float) -> np.ndarray:
    """Distance of points ``(n, 3)`` from places a few steps of least squares nearer than ``found``.

    It may miss the nearest place, so it can show that a point is near, never
    that it is far.
    """
    for _ in range(4):
        aside = np.where(uv < 0.5, 1.0e-6, -1.0e-6)
        along = [(place(uv + aside * axis) - found) / (aside @ axis)[:, None] for axis in np.eye(2)]
        gap = points - found
        a, b, c = (np.sum(p * q, axis=1) for p, q in ((along[0],) * 2, along, (along[1],) * 2))
        f, g = (np.sum(line * gap, axis=1) for line in along)
        size = a * c - b * b
        with np.errstate(all="ignore"):
            step = np.stack((c * f - b * g, a * g - b * f), axis=1) / size[:, None]
        uv = np.clip(uv + np.where(np.isfinite(step), step, 0.0), 0.0, 1.0)
        found = place(uv)
        distance = np.fmin(distance, np.linalg.norm(found - points, axis=1))
        if distance.max() <= enough:
            break
    return distance


def _ask(method, *values):
    """What a method of a surface of another kind gives; not a number where it fails, whatever it raises."""
    try:
        found = np.asarray(method(*values), dtype=float)
    except Exception:  # noqa: BLE001 - what it raises is its own affair
        return np.nan
    return found if np.all(np.isfinite(found)) else np.nan


def _place_between_sides(geometry, face, surface):
    """``place(st)`` over the unit square, for a surface that offers only ``evaluate`` and ``local_uv``.

    The kernel has every such surface place the points of the edges of its face,
    and no others: elsewhere its inverse may fail, and only the surface knows
    where its chart ends. So the parameters inside are blended from those of
    the four sides, as the places of a mapped mesh are. A chart so skewed that
    neighbouring numbers give places far apart has none in between to compare
    with, and its face is refused.
    """
    sides = []
    for k, side in enumerate(face.sides()):
        points = []
        for use in side:
            own = np.asarray(geometry.sample_edge(use.edge, np.linspace(0.0, 1.0, 33)), dtype=float)
            points.append(own if use.forward else own[::-1])
        points = np.concatenate(points)
        if k > 1:
            points = points[::-1]
        along = _travel(points)
        sides.append((along / along[-1], np.array([_ask(surface.local_uv, point) * np.ones(2) for point in points])))
    every = np.concatenate([uv for _, uv in sides])
    low, high = every.min(axis=0), every.max(axis=0)
    p00, p10, p01, p11 = sides[0][1][0], sides[0][1][-1], sides[2][1][0], sides[2][1][-1]

    def place(st):
        found = at(st)
        lost = np.any(np.isnan(found), axis=1)
        if np.any(lost):                                # a chart that is strict about its ends: just inside them
            found[lost] = at(1.0e-9 + (1.0 - 2.0e-9) * st[lost])
        return found

    def at(st):
        s, t = st.T
        a, b, c, d = (np.stack([np.interp(where, along, uv[:, k]) for k in (0, 1)], axis=1)
                      for where, (along, uv) in zip((s, t, s, t), sides))
        s, t = s[:, None], t[:, None]
        uv = (1.0 - t) * a + t * c + (1.0 - s) * d + s * b - (
            (1.0 - s) * (1.0 - t) * p00 + s * (1.0 - t) * p10 + (1.0 - s) * t * p01 + s * t * p11)
        return np.array([_ask(surface.evaluate, u, v) * np.ones(3) for u, v in np.clip(uv, low, high).tolist()])

    return place


def _distance(surface, places: np.ndarray, accuracy: float, place=None) -> np.ndarray:
    """Distance of points ``(..., 3)`` from a surface; round ones and extrusions go on past their stored ends.

    ``place`` gives the places of a surface of another kind.
    """
    return _distances(surface, places, places.reshape(-1, 3), accuracy, place).reshape(places.shape[:-1])


def _distances(surface, places: np.ndarray, points: np.ndarray, accuracy: float, place) -> np.ndarray:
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

        ends = (0.0, 1.0, *surface.u_range)
        low, wide = min(ends), max(ends) - min(ends)
        return _from_curve(lambda t: across(np.asarray(surface.directrix.point(low + wide * t))), across(points), accuracy)
    if isinstance(surface, RuledSurface):
        first, second = surface.first_boundary, surface.second_boundary
        net = np.concatenate((first, second))
        def place(uv): return _ruled(surface, uv)
        def breaks(): return _samples(accuracy, _MOST // 10, first, second), ()
    elif isinstance(surface, CoonsSurface):
        net = np.concatenate((surface.bottom, surface.top, surface.left, surface.right))
        def place(uv): return _blended(surface, uv)
        def breaks():
            return (_samples(accuracy, _MOST // 100, surface.bottom, surface.top),
                    _samples(accuracy, _MOST // 100, surface.left, surface.right))
    elif isinstance(surface, NurbsSurface):
        rows = np.asarray(surface.controls, dtype=float)
        net, place = rows.reshape(-1, 3), surface.evaluate_many
        def breaks():
            return (_knot_spans(surface.knots_u, surface.degree_u, surface.u_range, rows, accuracy),
                    _knot_spans(surface.knots_v, surface.degree_v, surface.v_range, np.swapaxes(rows, 0, 1), accuracy))
    else:
        # Nothing is known of its shape, so no piece spans more than a station of the preview.
        net = None
        def breaks(): return (np.linspace(0.0, 1.0, 25),) * 2
    if net is not None:
        # Drawn from points in a plane it lies in that plane, however uneven its parameters are.
        middle = net.mean(axis=0)
        normal = np.linalg.eigh((net - middle).T @ (net - middle))[1][:, 0]
        if np.abs((net - middle) @ normal).max() <= 0.1 * accuracy:
            return np.abs((points - middle) @ normal)
    enough = _LIMIT / _ACCURACY * accuracy
    guess = _by_guess(place, places, enough) if places.ndim == 3 else None
    if guess is not None and guess.max() <= enough:
        return guess
    distance = _from_surface(place, breaks(), points, accuracy)
    if net is None:
        # Its chart may jump, so that nothing can be blended. A place it has for a point itself counts too.
        for i in np.flatnonzero(~(distance <= 5.0 * accuracy)):
            uv = _ask(surface.local_uv, points[i]) * np.ones(2)
            distance[i] = np.fmin(distance[i], np.linalg.norm(_ask(surface.evaluate, *uv.tolist()) - points[i]))
    return distance


def fill_departure(geometry, face_id: int, grid: np.ndarray | None = None) -> tuple[float, float]:
    """``(distance, size)``: how far the inside of a filled face is off its surface, and the size of the face.

    Taken on the evenly divided preview (:func:`mapped_face_grid`), so it is a
    property of the face: target size, refinement zones and element order do
    not change it. What the sides are off, being chords, is taken away. Like
    the check for folds, it does not see a feature that lies between two of the
    24 stations, less than a twentieth of the face wide.
    """
    surface = _support(geometry.faces[int(face_id)])
    if _filled_by_definition(surface):
        return 0.0, 0.0
    place = None
    if not isinstance(surface, _KNOWN) and len(geometry.faces[int(face_id)].corners) == 4:
        place = _place_between_sides(geometry, geometry.faces[int(face_id)], surface)
    fineness = 1
    while True:
        if grid is None or fineness > 1:
            grid = mapped_face_grid(geometry, face_id, fineness=fineness)
            if grid is None:
                return 0.0, 0.0
        size = float(np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0)))
        distance = _distance(surface, grid, _ACCURACY * size, place)
        sides = max(float(side.max()) for side in (distance[0], distance[-1], distance[:, 0], distance[:, -1]))
        if not np.isfinite(sides) or sides <= _CHORD_LIMIT * size or distance.max() <= _LIMIT * size or fineness >= 256:
            return max(float(distance[1:-1, 1:-1].max()) - sides, 0.0), size
        fineness *= 4


def leaves_surface(geometry, face_id: int, grid: np.ndarray | None = None) -> bool:
    """Whether a face must not be mapped because its filling does not lie on its surface."""
    distance, size = fill_departure(geometry, face_id, grid)
    return not distance <= _LIMIT * size or has_single_rim(geometry, face_id)   # a very flat cone is near its rim too


def refuse_departure(geometry, face_id: int) -> None:
    """Refuse to map a face whose filling does not lie on its surface."""
    refuse_single_rim(geometry, face_id)
    distance, size = fill_departure(geometry, face_id)
    if distance <= _LIMIT * size:
        return
    if not np.isfinite(distance):
        raise MeshError(
            f"face {face_id}: a mapped mesh is filled from the four sides, and the face's "
            f"{type(_support(geometry.faces[int(face_id)])).__name__} gives no places to compare it with. "
            "Mesh it with the native strategy."
        )
    raise MeshError(
        f"face {face_id}: a mapped mesh is filled from the four sides and would lie up to {distance:.6g} from the "
        f"face's {type(_support(geometry.faces[int(face_id)])).__name__}, on a face {size:.6g} across, because the "
        "surface bulges between its edges. Mesh it with the native strategy, or split it into smaller patches."
    )


def _turns(geometry, edge: int, forward: bool, around) -> float | None:
    """Turns of an edge round a surface; ``None`` where it passes the axis or cannot be followed.

    ``around(points)`` gives the angles in turns and half the way round. An edge
    need not be evenly parameterized. It is divided where its chords are long or
    go far round, and all over until what they are short of its length is too
    little to hide a turn, also in an edge that climbs far while it turns.
    """
    try:
        length = float(geometry.edge_length(edge))
    except GeometryError:
        return None
    t = np.linspace(0.0, 1.0, 9)
    points = np.asarray(geometry.sample_edge(edge, t), dtype=float)
    while len(t) <= _MOST:
        round_it = around(points)
        if round_it is None:
            return None
        turns, half = round_it
        steps = np.diff(turns)
        steps -= np.round(steps)
        chords = np.linalg.norm(np.diff(points, axis=0), axis=1)
        middle = 0.5 * (t[:-1] + t[1:])
        divide = (np.abs(steps) > 0.25) | (chords > 0.25 * length)
        if not np.any(divide):
            if length - np.sum(chords) <= min(0.1 * length, half * half / (4.0 * length)):
                return float(np.sum(steps)) * (1.0 if forward else -1.0)
            divide[:] = True
        rows = np.flatnonzero(divide & (middle > t[:-1]) & (middle < t[1:]))
        if not len(rows):
            return None
        points = np.insert(points, rows + 1, np.asarray(geometry.sample_edge(edge, middle[rows]), dtype=float), axis=0)
        t = np.insert(t, rows + 1, middle[rows])
    return None


def has_single_rim(geometry, face_id: int) -> bool:
    """Whether the only loop of a face goes round its cylinder, cone or closed extrusion."""
    face = geometry.faces[int(face_id)]
    surface = _support(face)
    if face.holes:
        return False
    if isinstance(surface, (Cylinder, Cone)):
        def around(points):
            offset = points - surface.origin
            x, y = offset @ surface.radial_direction, offset @ np.cross(surface.axis, surface.radial_direction)
            radius = np.hypot(x, y)
            # Through the tip of a cone the loop encloses the face.
            if radius.min() <= 1.0e-9 * radius.max():
                return None
            return np.arctan2(y, x) / (2.0 * np.pi), np.pi * radius.min()
    elif isinstance(surface, ExtrudedSurface):
        directrix, line = surface.directrix, np.asarray(surface.vector, dtype=float) / np.linalg.norm(surface.vector)
        profile = np.asarray(directrix.point(np.linspace(0.0, 1.0, 65)), dtype=float)
        if isinstance(directrix, EllipseDirectrix):
            # Whatever part of the oval is stored: a loop goes round it or it does not.
            axes = np.array([directrix.u_vector, directrix.v_vector], dtype=float)
            reach = np.linalg.norm(axes, axis=1)
            frame = np.linalg.inv(np.column_stack((axes[0] / reach[0], axes[1] / reach[1], line)))[:2]
            half = 2.0 * np.linalg.norm(axes - (axes @ line)[:, None] * line, axis=1).max()

            def around(points):
                x, y = (frame @ (points - directrix.center).T) / reach[:, None]
                return np.arctan2(y, x) / (2.0 * np.pi), half
        elif np.linalg.norm(profile[-1] - profile[0]) <= 1.0e-9 * np.linalg.norm(np.ptp(profile, axis=0)):
            first, last = surface.u_range
            half = 0.5 * np.sum(np.linalg.norm(np.diff(profile - (profile @ line)[:, None] * line, axis=0), axis=1))

            def around(points):
                return first + surface.local_uv_many(points)[:, 0] * (last - first), half
        else:
            return False
    else:
        return False
    total = 0.0
    for use in face.loop:
        turns = _turns(geometry, use.edge, use.forward, around)
        if turns is None:
            return False
        total += turns
    return bool(round(total))


def refuse_single_rim(geometry, face_id: int) -> None:
    """Refuse a face whose one rim goes round its surface: the rim does not say what it encloses."""
    if has_single_rim(geometry, face_id):
        kind = type(_support(geometry.faces[int(face_id)])).__name__
        raise MeshError(
            f"face {face_id} has a single rim that goes round its {kind}, so its edges do not enclose it and it cannot "
            "be meshed. Divide it into panels between straight edges: a cone into panels that meet at its point, a "
            "wall into panels between two rims."
        )
