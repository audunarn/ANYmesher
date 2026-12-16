"""Common ring positions on the generator lines of trimmed cylindrical faces.

A cylinder face whose two axial sides end at different axial positions (a mitre
or another oblique trim) gets different node positions on each side when every
edge is divided evenly on its own, so cross edges never form rings.  The straight
edges parallel to the axis of such a connected set of faces share one axial grid
of pitch ``target_size`` instead; the end cells absorb the remainder (0.35 to 1.35
pitches).  Faces whose two sides already end together are left exactly as they
were.

Contract for limits and cancellation (owner decision 2026-12-04: the same
standard as the existing mesher, not stricter):

* on ordinary strips the ring passes cost no more than the seed and
  triangulation steps around them;
* no ring point is built for a strip over the seed's candidate budget;
* ``cancellation_check`` is polled (phase ``quad-first:rings``) at least once
  per face and per edge, not necessarily within one edge's or ring's loop;
* the caller retries without rings at most once, and never over the caller's own
  error, a cancellation or a changed model.

Known limits, accepted:

1. the ring edge check is pairwise within one axial pitch (a shallow trim with
   many boundary segments at one position);
2. ring points use the seed's own inside-outline test, every point against every
   segment, as the unringed lattice does;
3. a plate shared by many differently directed strips is rescanned per axis;
4. station generation and one ring's containment loop do not poll inside.
"""
from __future__ import annotations

from itertools import product
from math import ceil, floor

import numpy as np
from anygeometry.curves import Straight
from anygeometry.surfaces import Cylinder

from .._stage_cancellation import check_stage
from ..triangulation import orient2d
from .domain import CylindricalQuadDomain

_PARALLEL = 1.0e-9
_POLL = 256


def _polled(items, check):
    for index, item in enumerate(items):
        if index % _POLL == 0:
            check_stage(check, "quad-first:rings")
        yield item
# Shortest end cell in pitches. 0.5 leaves a sliver corner beside a short split
# of a slanted end (face corner below the 15 degree gate on the tripod hub).
_END = 0.35


def _canonical(axis):
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    lead = next(value for value in axis if abs(value) > 1.0e-6)
    return axis if lead > 0.0 else -axis


def _ends(geometry, edge_id):
    edge = geometry.edges[edge_id]
    return (np.asarray(geometry.vertex_position(edge.start), dtype=float),
            np.asarray(geometry.vertex_position(edge.end), dtype=float))


def _parallel_edges(geometry, domain, axis):
    """Straight boundary edges of ``domain`` parallel to ``axis``."""
    found = []
    for loop in (domain.edge_uses, *domain.hole_edge_uses):
        for edge_id, _ in loop:
            if type(geometry.edges[edge_id].curve) is not Straight:
                continue
            start, end = _ends(geometry, edge_id)
            step = end - start
            length = float(np.linalg.norm(step))
            if length > 0.0 and float(np.linalg.norm(np.cross(step / length, axis))) <= _PARALLEL:
                found.append(int(edge_id))
    return found


def _sides_end_apart(geometry, edges, axis, tolerance, check=None):
    """True when the generator sides of one face do not span the same interval."""
    origin = _ends(geometry, edges[0])[0]
    sides: dict[tuple[int, ...], list] = {}  # generator line -> [point, lowest, highest]
    cell = 10.0 * tolerance
    for edge_id in _polled(edges, check):
        start, end = _ends(geometry, edge_id)
        low, high = sorted((float(start @ axis), float(end @ axis)))
        offset = (start - origin) - float((start - origin) @ axis) * axis
        key = tuple(int(value) for value in np.floor(offset / cell))
        for near in product((0, -1, 1), repeat=3):
            side = sides.get(tuple(k + n for k, n in zip(key, near)))
            if side is not None and np.linalg.norm(offset - side[0]) <= tolerance:
                side[1], side[2] = min(side[1], low), max(side[2], high)
                break
        else:
            sides[key] = [offset, low, high]
    spans = list(sides.values())
    return len(spans) > 1 and any(
        abs(side[1] - spans[0][1]) > tolerance or abs(side[2] - spans[0][2]) > tolerance
        for side in spans[1:])


def ring_station_parameters(geometry, domains, target_size, *, skip=(),
                            cancellation_check=None):
    """Return ``{edge_id: station parameters}`` for the edges placed on rings."""
    h = float(target_size)
    tolerance = 1.0e-6 * h
    axes = []
    for domain in _polled(domains, cancellation_check):
        surface = geometry.faces[domain.face_id].surface
        if isinstance(domain, CylindricalQuadDomain) and isinstance(surface, Cylinder):
            axes.append((domain, _canonical(surface.axis)))
    if not axes:
        return {}

    parent: dict[int, int] = {}

    def root(edge_id):
        parent.setdefault(edge_id, edge_id)
        while parent[edge_id] != edge_id:
            parent[edge_id] = parent[parent[edge_id]]
            edge_id = parent[edge_id]
        return edge_id

    direction: dict[int, np.ndarray] = {}
    trimmed: set[int] = set()
    for domain, axis in _polled(axes, cancellation_check):
        edges = _parallel_edges(geometry, domain, axis)
        if not edges:
            continue
        for edge_id in edges:
            direction.setdefault(edge_id, axis)
            parent[root(edge_id)] = root(edges[0])
        # Only the outer loop says how the face ends; a hole must not.
        outer = {int(edge_id) for edge_id, _ in domain.edge_uses}
        sides = [edge_id for edge_id in edges if edge_id in outer]
        if sides and _sides_end_apart(geometry, sides, axis, tolerance, cancellation_check):
            trimmed.add(sides[0])
    if not trimmed:
        return {}
    # A plate on a generator line (a longitudinal web) carries the same rings on
    # its other lines parallel to that axis, and so on through connected plates.
    by_index = [domain for domain in domains if not isinstance(domain, CylindricalQuadDomain)]
    by_edge: dict[int, list[int]] = {}
    for index, domain in _polled(enumerate(by_index), cancellation_check):
        for loop in (domain.edge_uses, *domain.hole_edge_uses):
            for edge_id, _ in loop:
                by_edge.setdefault(int(edge_id), []).append(index)
    pending = sorted(direction)
    done: dict[tuple, int] = {}  # (plate, axis) -> an edge already carrying its rings
    steps = 0
    while pending:
        if steps % _POLL == 0:
            check_stage(cancellation_check, "quad-first:rings")
        steps += 1
        edge_id = pending.pop()
        axis = direction[edge_id]
        for index in by_edge.get(edge_id, ()):
            key = (index, *np.round(axis, 6).tolist())
            if key in done:
                parent[root(edge_id)] = root(done[key])
                continue
            done[key] = edge_id
            for other in _parallel_edges(geometry, by_index[index], axis):
                if other not in direction:
                    direction[other] = axis
                    pending.append(other)
                parent[root(other)] = root(edge_id)

    groups: dict[int, list[int]] = {}
    for edge_id in _polled(sorted(direction), cancellation_check):
        groups.setdefault(root(edge_id), []).append(edge_id)
    active = {root(edge_id) for edge_id in trimmed}
    result: dict[int, tuple[float, ...]] = {}
    for key, edges in groups.items():
        if key not in active:
            continue
        axis = direction[edges[0]]
        spans = {edge_id: tuple(float(p @ axis) for p in _ends(geometry, edge_id))
                 for edge_id in edges}
        # Anchor on the end position most lines share (a square end), not on the
        # global origin, so a translated model meshes alike.
        values = np.sort(np.asarray([value for span in spans.values() for value in span]))
        clusters = np.split(values, np.flatnonzero(np.diff(values) > tolerance) + 1)
        anchor = float(max(clusters, key=len)[0])  # first (lowest) wins a tie
        for edge_id in _polled(edges, cancellation_check):
            if edge_id in skip:
                continue
            first, last = spans[edge_id]
            low, high = sorted((first, last))
            lowest = ceil((low + _END * h - anchor - tolerance) / h)
            highest = floor((high - _END * h - anchor + tolerance) / h)
            if highest < lowest:
                continue  # too short to carry a ring: keep its own division
            inner = sorted((anchor + k * h - first) / (last - first)
                           for k in range(lowest, highest + 1))
            result[edge_id] = (0.0, *map(float, inner), 1.0)
    return result


def exceeds_ring_budget(outer, h, budget):
    """Bound the same rectangular fine lattice used by the adaptive seed."""
    extent = np.ptp(np.asarray(outer, dtype=float), axis=0)
    fine = np.maximum(1, np.ceil(extent / (h / 2.0)))
    return float(fine[0]) * float(fine[1]) > budget


def ring_interior_points(domain, registry, target_size, project, outer, budget,
                         cancellation_check=None):
    """``(points, rings)`` of a ringed strip, or ``None`` when it carries none.

    ``project`` maps a boundary station to chart coordinates.  Points lie on the
    axial positions both sides share, on the columns that divide the strip.  Each
    ring is the chain from one side station through its points to the other.
    """
    if not isinstance(domain, CylindricalQuadDomain) or domain.hole_edge_uses:
        return None
    ringed = [(edge_id, forward) for edge_id, forward in domain.edge_uses
              if edge_id in registry.ring_edges]
    if not ringed:
        return None
    h = float(target_size)
    # Over the seed's candidate budget: build nothing, the seed refuses it.
    if exceeds_ring_budget(outer, h, budget):
        return None
    tolerance = 1.0e-6 * h
    chains = [np.asarray([project(station) for station in _polled(
        registry.chain(edge_id, forward), cancellation_check)], dtype=float)
        for edge_id, forward in _polled(ringed, cancellation_check)]
    along = int(np.argmax(np.abs(chains[0][-1] - chains[0][0])))
    across = 1 - along
    if any(np.ptp(chain[:, across]) > tolerance for chain in chains):
        return None
    positions = sorted(float(chain[0, across]) for chain in chains)
    low, high = positions[0], positions[-1]
    if high - low <= tolerance or any(
            min(value - low, high - value) > tolerance for value in positions):
        return None
    sides = [np.concatenate([chain for chain in chains
                             if abs(chain[0, across] - edge) <= tolerance])
             for edge in (low, high)]
    columns = max(1, int(round((high - low) / h)))
    positions = np.linspace(low, high, columns + 1)[1:-1]
    points, rings = [], []
    other = sides[1][np.argsort(sides[1][:, along])]
    for first in _polled(sides[0][np.argsort(sides[0][:, along])], cancellation_check):
        match = int(np.searchsorted(other[:, along], first[along] - tolerance))
        if match == len(other) or other[match, along] > first[along] + tolerance:
            continue
        ring = [(float(first[0]), float(first[1]))]
        for position in _polled(positions, cancellation_check):
            point = [0.0, 0.0]
            point[along], point[across] = float(first[along]), float(position)
            ring.append((point[0], point[1]))
        points.extend(ring[1:])
        ring.append((float(other[match, 0]), float(other[match, 1])))
        rings.append(tuple(ring))
    return points, tuple(rings)


def _inside(ring, segments, along):
    """True when no part of ``ring`` leaves the face.

    ``segments`` are the outline segments whose extent along the axis reaches
    the ring's position: no other can cross it, touch it or be hit by a ray at
    that position.
    """
    across = 1 - along
    for i in range(len(ring) - 1):
        a, b = ring[i], ring[i + 1]
        low, high = sorted((a[across], b[across]))
        middle = 0.5 * (a[across] + b[across])
        level = 0.5 * (a[along] + b[along])
        crossings = 0
        for c, d in segments:
            if (max(c[across], d[across]) >= low and min(c[across], d[across]) <= high):
                if (orient2d(a, b, c) * orient2d(a, b, d) < 0.0
                        and orient2d(c, d, a) * orient2d(c, d, b) < 0.0):
                    return False
                # A boundary vertex on the segment: it touches or leaves there.
                if any(p != a and p != b and low <= p[across] <= high
                       and min(a[along], b[along]) <= p[along] <= max(a[along], b[along])
                       and orient2d(a, b, p) == 0.0 for p in (c, d)):
                    return False
            if ((c[along] > level) != (d[along] > level) and middle < c[across]
                    + (level - c[along]) * (d[across] - c[across]) / (d[along] - c[along])):
                crossings += 1
        if not crossings % 2:
            return False
    return True


def ring_constraints(rings, interior, outer, target_size, cancellation_check=None):
    """Mandatory cross edges of every ring whose seed points were all accepted.

    Without them the front may pair triangles across a ring and lean a whole
    column of quads by one cell.
    """
    if not rings:
        return ()
    accepted = {(float(row[0]), float(row[1])) for row in _polled(interior, cancellation_check)}
    outline = tuple((float(row[0]), float(row[1]))
                    for row in _polled(outer, cancellation_check))
    along = int(np.argmin(np.abs(np.subtract(rings[0][-1], rings[0][0]))))
    h = float(target_size)
    # Outline segments bucketed by the axial pitches they span.
    levels = [ring[0][along] for ring in rings]
    base, top = min(levels), max(levels)
    buckets: dict[int, list] = {}
    for index, c in _polled(enumerate(outline), cancellation_check):
        d = outline[(index + 1) % len(outline)]
        low, high = sorted((c[along], d[along]))
        low, high = max(low, base - h), min(high, top + h)
        for k in _polled(range(floor((low - base) / h), floor((high - base) / h) + 1),
                         cancellation_check):
            buckets.setdefault(k, []).append((c, d))
    kept = []
    for ring in _polled(rings, cancellation_check):
        if all(point in accepted for point in ring[1:-1]):
            level = ring[0][along]
            if _inside(ring, buckets.get(floor((level - base) / h), ()), along):
                kept.extend(np.asarray((ring[i], ring[i + 1]), dtype=float)
                            for i in range(len(ring) - 1))
    return tuple(kept)
