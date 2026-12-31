"""Whether a face filled from its sides alone lies on the surface it is stored on.

The mapped route fills a face from its four sides (:mod:`anymesher.mapped`) and
never looks at the surface. On a plane, and on a cylinder, cone or extrusion
between straight sides, that fill *is* the surface. It is not where the surface
bulges between its edges, nor where one rim goes round a cone or a wall: the
fill then spans the rim like a drum skin, and a cone becomes a flat disc.
"""
from __future__ import annotations

import numpy as np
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
# A place this near counts as found, whether or not there is a still nearer one.
_ENOUGH = 0.1 * _LIMIT
# Parts of a step that are tried: far down, for a surface whose parameters are very uneven.
_PARTS = tuple(0.5 ** k for k in range(20))
# Places of a surface, per direction, that the search for the nearest one starts from.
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


def _samples(points: np.ndarray) -> np.ndarray:
    """Parameters of the points of an evenly divided polyline."""
    return np.linspace(0.0, 1.0, len(points))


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


def _by_length(lines, breaks) -> tuple[np.ndarray, np.ndarray]:
    """``(s, t)``: a parameter ``s`` that runs evenly by length along some lines of a surface.

    ``lines(t)`` gives the places ``(n, m, 3)`` at ``n`` parameters on ``m``
    lines. Between the returned pairs ``s`` and ``t`` are proportional. The
    ``breaks`` of the surface, where it may have a kink, are among them.
    """
    t = np.union1d(np.linspace(0.0, 1.0, 9), np.clip(breaks, 0.0, 1.0))
    places, limit = lines(t), len(t) + 1000
    while True:
        chords = np.linalg.norm(np.diff(places, axis=0), axis=2)
        total = chords.sum(axis=0)
        share = np.max(np.divide(chords, total, out=np.zeros_like(chords), where=total > 0.0), axis=1)
        middle = 0.5 * (t[:-1] + t[1:])
        long = np.flatnonzero((share > 1.0 / _SEEDS) & (middle > t[:-1]) & (middle < t[1:]))
        if not len(long) or len(t) > limit:
            break
        t, places = np.insert(t, long + 1, middle[long]), np.insert(places, long + 1, lines(middle[long]), axis=0)
    along = np.concatenate(([0.0], np.cumsum(np.where(share > 1.0e-14, share, 0.0))))
    if not along[-1] > 0.0:
        return t, t
    last = int(np.argmax(along == along[-1]))       # a part without length at the end leads nowhere
    return along[:last + 1] / along[-1], t[:last + 1]


def _descend(evaluate, at: np.ndarray, points: np.ndarray, enough: float, low, high) -> tuple[np.ndarray, np.ndarray]:
    """Distance from each point to the nearest place found on a curve or surface, searched from ``at``.

    ``evaluate(t)`` gives the places ``(n, 3)`` and slopes ``(n, k, 3)`` at the
    parameters ``(n, k)``, which stay between ``low`` and ``high``. The search
    goes down by Gauss-Newton steps, shortened or taken one parameter at a time
    where the whole step does not help much. It stops where a point is near
    ``enough``, its slope promises no gain or a step gains next to nothing. Each result is the distance to a
    real place, so it is never too small. The second result tells the points
    whose slope still promised more than the steps gave.
    """
    at = at.copy()
    places, slopes = evaluate(at)
    distance = np.linalg.norm(places - points, axis=1)
    left, count, stuck = np.flatnonzero(distance > enough), at.shape[1], np.zeros(len(at), dtype=bool)
    for _ in range(100):
        if not len(left):
            break
        here, slope, before = at[left], slopes[left], distance[left]
        pull = np.einsum("nkj,nj->nk", slope, points[left] - places[left])
        square = np.einsum("nkj,nlj->nkl", slope, slope)
        own = np.einsum("nkk->nk", square)
        single = np.divide(pull, own, out=np.zeros_like(pull), where=own > 0.0)
        steps = [single * (np.arange(count) == k) for k in range(count)]
        if count == 2:
            determinant = own[:, 0] * own[:, 1] - square[:, 0, 1] ** 2
            full = np.stack((own[:, 1] * pull[:, 0] - square[:, 0, 1] * pull[:, 1],
                             own[:, 0] * pull[:, 1] - square[:, 0, 1] * pull[:, 0]), axis=1)
            regular = determinant > 1.0e-12 * own[:, 0] * own[:, 1]
            steps.insert(0, np.divide(full, determinant[:, None], out=np.zeros_like(full), where=regular[:, None]))
        gain = np.max([np.einsum("nk,nk->n", pull, np.clip(here + step, low, high) - here) for step in steps], axis=0)
        worth = gain > 1.0e-4 * before ** 2
        stuck[left] = worth
        for scale in _PARTS:
            reached = distance[left]
            for step in steps:
                slow = np.flatnonzero(worth & (distance[left] > np.maximum(0.7 * before, enough)))
                if not len(slow):
                    break
                trial = np.clip(here[slow] + scale * step[slow], low, high)
                found, turned = evaluate(trial)
                length = np.linalg.norm(found - points[left[slow]], axis=1)
                better = length < distance[left[slow]]
                rows = left[slow[better]]
                at[rows], places[rows], slopes[rows], distance[rows] = (
                    trial[better], found[better], turned[better], length[better])
            # Once a part of the step has helped, a shorter one is tried only as long as that helps more.
            worth &= (distance[left] < reached) | (reached >= before)
        stuck[left] &= distance[left] > enough
        left = left[(distance[left] > enough) & (distance[left] < 0.98 * before)]
    return distance, stuck


def _start(samples: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Index of the nearest sample to each point."""
    centre = samples.mean(axis=0)
    table = samples - centre
    return np.argmin(np.sum(table * table, axis=1) - 2.0 * (points - centre) @ table.T, axis=1)


def _pieces(place) -> np.ndarray:
    """Lowest and highest parameters ``(n, 2, 2)`` of the pieces of a surface, halved until none is long.

    Unlike lines of equal parameter this gives a place near every point of a
    surface with very uneven weights.
    """
    t = np.linspace(0.0, 1.0, 9)
    low = np.stack(np.meshgrid(t[:-1], t[:-1], indexing="ij"), axis=-1).reshape(-1, 2)
    high, done, long = low + t[1], [], None
    for _ in range(60):
        corners = place(np.concatenate((low, np.stack((high[:, 0], low[:, 1]), axis=1),
                                        np.stack((low[:, 0], high[:, 1]), axis=1), high))).reshape(4, -1, 3)
        if long is None:
            long = np.linalg.norm(np.ptp(corners.reshape(-1, 3), axis=0)) / _SEEDS
        sides = np.linalg.norm(corners[[1, 3, 2, 3]] - corners[[0, 2, 0, 1]], axis=2)
        sides = np.stack((sides[:2].max(axis=0), sides[2:].max(axis=0)), axis=1)
        split = sides.max(axis=1) > long
        done.append(np.stack((low, high), axis=1)[~split])
        if not np.any(split) or sum(map(len, done)) + np.count_nonzero(split) > 20000:
            done.append(np.stack((low, high), axis=1)[split])
            break
        low, high, along = low[split], high[split], np.argmax(sides[split], axis=1)
        rows, middle = np.arange(len(low)), 0.5 * (low + high)
        upper, lower = low.copy(), high.copy()
        upper[rows, along], lower[rows, along] = middle[rows, along], middle[rows, along]
        low, high = np.concatenate((low, upper)), np.concatenate((lower, high))
    return np.concatenate(done)


def _nearest(evaluate, place, breaks, points: np.ndarray, enough: float, guess: np.ndarray | None = None) -> np.ndarray:
    """Distance from each point to a curve or surface over parameters from 0 to 1.

    ``place`` gives the places of ``evaluate`` alone, which may cost less, and
    ``breaks`` for each parameter where it may have a kink. The search starts
    from the ``guess``, and where that does not come near ``enough`` from the
    nearest of a table of places, spread by length all over the surface.
    """
    distance, count = np.full(len(points), np.inf), len(breaks)
    if guess is not None:
        distance = np.linalg.norm(place(guess) - points, axis=1)
        if distance.max() <= _CHORD_LIMIT / _ENOUGH * enough:       # all of it well within the limit
            return distance
    left = np.flatnonzero(distance > enough)
    if not len(left):
        return distance

    def lines(along):
        def of(t):
            uv = np.empty((len(t), 5 if count == 2 else 1, count))
            uv[:, :, along] = t[:, None]
            if count == 2:
                uv[:, :, 1 - along] = np.linspace(0.0, 1.0, 5)
            return place(uv.reshape(-1, count)).reshape(*uv.shape[:2], 3)
        return of

    pairs = [_by_length(lines(k), breaks[k]) for k in range(count)]

    def stored(at):
        return np.stack([np.interp(at[:, k], *pair) for k, pair in enumerate(pairs)], axis=1)

    def by_length(at):
        value, slopes = evaluate(stored(at))
        rates = np.empty(at.shape)
        for k, (s, t) in enumerate(pairs):
            index = np.clip(np.searchsorted(s, at[:, k], side="right") - 1, 0, len(s) - 2)
            rates[:, k] = (t[index + 1] - t[index]) / (s[index + 1] - s[index])
        return value, slopes * rates[:, :, None]

    even = np.linspace(0.0, 1.0, _SEEDS)
    seeds = np.stack(np.meshgrid(*(even,) * count, indexing="ij"), axis=-1).reshape(-1, count)
    start = seeds[_start(place(stored(seeds)), points[left])]
    distance[left], _ = _descend(by_length, start, points[left], enough, 0.0, 1.0)
    left = np.flatnonzero(distance > enough)
    if count == 2 and len(left):
        pieces = _pieces(place)
        pieces = pieces[_start(place(pieces.mean(axis=1)), points[left])]
        # From the middle of the nearest piece, and from its corners where that does not lead on.
        corners = [pieces.mean(axis=1), *(np.stack((pieces[:, i, 0], pieces[:, j, 1]), axis=1) for i in (0, 1) for j in (0, 1))]
        again = np.arange(len(left))
        for corner in corners:
            length, stuck = _descend(evaluate, corner[again], points[left[again]], enough, 0.0, 1.0)
            distance[left[again]] = np.minimum(distance[left[again]], length)
            again = again[stuck & (distance[left[again]] > enough)]
            if not len(again):
                break
    return distance


def _guess(place, grid: np.ndarray) -> np.ndarray | None:
    """Parameters of a filled grid whose corners are those of the surface itself; ``None`` for any other face."""
    chart = np.array([(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)])
    own, corners = place(chart), grid[[0, -1, -1, 0], [0, 0, -1, -1]]
    apart = np.linalg.norm(own[None] - corners[:, None], axis=2)
    match = np.argmin(apart, axis=1)
    if len(set(match.tolist())) < 4 or apart.min(axis=1).max() > _LIMIT * np.linalg.norm(np.ptp(corners, axis=0)):
        return None
    p00, p10, p11, p01 = chart[match]
    s, t = (np.linspace(0.0, 1.0, n) for n in grid.shape[:2])
    s, t = s[:, None, None], t[None, :, None]
    return ((1.0 - t) * ((1.0 - s) * p00 + s * p10) + t * ((1.0 - s) * p01 + s * p11)).reshape(-1, 2)


def _by_its_own_inverse(surface, points: np.ndarray) -> np.ndarray:
    """Distance from the place that a surface itself gives for each point.

    For a surface that offers no more than the kernel asks of every one:
    ``evaluate`` and ``local_uv``. Only it knows where its chart ends, so it is
    not asked for any other place.
    """
    return np.array([np.linalg.norm(np.asarray(surface.evaluate(*surface.local_uv(point)), dtype=float) - point)
                     for point in points])


def _distance(surface, places: np.ndarray, enough: float = 0.0) -> np.ndarray:
    """Distance of points ``(..., 3)`` from a surface; round ones and extrusions go on past their stored ends."""
    points = places.reshape(-1, 3)
    return _distances(surface, places, points, enough).reshape(places.shape[:-1])


def _distances(surface, places: np.ndarray, points: np.ndarray, enough: float) -> np.ndarray:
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
        low, wide = min(ends), max(ends) - min(ends)

        def evaluate(t):
            value, slope = profile(low + wide * t)
            return value, wide * slope

        return _nearest(evaluate, lambda t: evaluate(t)[0], ((),), across(points), enough)
    if isinstance(surface, RuledSurface):
        def evaluate(uv): return _ruled(surface, uv)
        breaks = (_samples(surface.first_boundary), ())
    elif isinstance(surface, CoonsSurface):
        def evaluate(uv): return _blended(surface, uv)
        breaks = (np.append(_samples(surface.bottom), _samples(surface.top)),
                  np.append(_samples(surface.left), _samples(surface.right)))
    elif isinstance(surface, NurbsSurface):
        def evaluate(uv): return surface.evaluate_many(uv), np.stack(surface.derivatives_many(uv), axis=1)
        breaks = [(np.asarray(knots) - low) / (high - low) for knots, (low, high) in (
            (surface.knots_u, surface.u_range), (surface.knots_v, surface.v_range))]
    else:
        return _by_its_own_inverse(surface, points)
    place = getattr(surface, "evaluate_many", lambda uv: evaluate(uv)[0])
    return _nearest(evaluate, place, breaks, points, enough, _guess(place, places) if places.ndim == 3 else None)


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
    fineness = 1
    while True:
        if grid is None or fineness > 1:
            grid = mapped_face_grid(geometry, face_id, fineness=fineness)
            if grid is None:
                return 0.0, 0.0
        size = float(np.linalg.norm(np.ptp(grid.reshape(-1, 3), axis=0)))
        distance = _distance(surface, grid, _ENOUGH * size)
        sides = max(float(side.max()) for side in (distance[0], distance[-1], distance[:, 0], distance[:, -1]))
        if sides <= _CHORD_LIMIT * size or fineness >= 256:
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
    raise MeshError(
        f"face {face_id}: a mapped mesh is filled from the four sides and would lie up to {distance:.6g} from the "
        f"face's {type(_support(geometry.faces[int(face_id)])).__name__}, on a face {size:.6g} across, because the "
        "surface bulges between its edges. Mesh it with the native strategy, or split it into smaller patches."
    )


def _turns(geometry, edge: int, forward: bool, around) -> float | None:
    """Turns of an edge round a surface; ``None`` where it passes the axis or cannot be followed.

    ``around(points)`` gives the angles in turns and half the way round. An edge
    need not be evenly parameterized. It is divided until none of its chords
    goes a quarter of the way round and what they are short of its length is
    too little to hide a turn, also in an edge that climbs far while it turns.
    """
    length = float(geometry.edge_length(edge))
    count = 8
    while count <= 8192:
        points = np.asarray(geometry.sample_edge(edge, np.linspace(0.0, 1.0, count + 1)), dtype=float)
        round_it = around(points)
        if round_it is None:
            return None
        turns, half = round_it
        steps = np.diff(turns)
        steps -= np.round(steps)
        short = length - np.sum(np.linalg.norm(np.diff(points, axis=0), axis=1))
        if np.abs(steps).max() <= 0.25 and short <= min(0.1 * length, half * half / (4.0 * length)):
            return float(np.sum(steps)) * (1.0 if forward else -1.0)
        count *= 4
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
