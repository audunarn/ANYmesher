"""Point insertion for charts whose coordinates are stretched against the true shape.

The ordinary insertion takes the cavity from the in-circle test in chart
coordinates. Where one chart direction is much longer in space than the other,
that picks badly shaped triangles in space, their angles ask for more points,
and the refinement never ends. Here the test uses the local metric of the
triangle being refined.

This only chooses which cells to replace. The caller's insertion transaction
still proves orientation, coverage, incidence and constraints of the result.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from .errors import MeshError
from .triangulation import orient2d

# Up to this ratio of the two local lengths the chart circle is close enough
# to the true one, and the ordinary insertion is kept.
METRIC_CAVITY_STRETCH = Fraction(5, 4)
# trace**2/determinant of a tensor whose eigenvalues have the ratio r is (1+r)**2/r.
_LIMIT = (1+METRIC_CAVITY_STRETCH**2)**2/METRIC_CAVITY_STRETCH**2


def is_stretched(tensor) -> bool:
    """Whether one chart unit is over 1.25 times longer one way than another, exactly."""
    if not np.isfinite(tensor).all():
        raise MeshError('metric cavity requires a finite positive definite tensor')
    a, b, c, d = (Fraction(float(value)) for value in np.asarray(tensor).ravel())
    determinant = a*d-((b+c)/2)**2
    if a <= 0 or determinant <= 0:
        raise MeshError('metric cavity requires a finite positive definite tensor')
    return (a+d)**2 > _LIMIT*determinant


def _transform(tensor):
    """Chart to true shape up to its size, or None if it is flat in floating point."""
    scaled = tensor/np.max(np.diag(tensor))
    try:
        return np.linalg.cholesky(.5*(scaled+scaled.T))
    except np.linalg.LinAlgError:
        return None


def metric_circumcentre(coordinates, tensor, circumcentre):
    """Centre of the circle through the corners, measured in the tensor."""
    transform = _transform(tensor)
    if transform is None:
        return None
    origin = coordinates[0]
    # Unit size, so that only the shape decides whether the corners are in line.
    corners = (coordinates-origin) @ transform
    size = float(np.max(np.abs(corners)))
    centre = circumcentre(corners/size) if size > 0. else None
    return None if centre is None else origin+np.linalg.solve(transform.T, size*centre)


def _edge(first, second):
    return (first, second) if first < second else (second, first)


def _sides(cell):
    a, b, c = map(int, cell)
    return (a, b), (b, c), (c, a)


def _containing(points, cells, candidate):
    """Cells whose closed triangle holds the candidate, decided exactly."""
    corners = points[cells]-candidate
    following = np.roll(corners, -1, axis=1)
    left, right = corners[..., 0]*following[..., 1], corners[..., 1]*following[..., 0]
    bound = 16.*np.finfo(float).eps*(abs(left)+abs(right))+np.finfo(float).tiny
    return [int(row) for row in np.flatnonzero(np.all(left-right >= -bound, axis=1))
            if all(orient2d(points[a], points[b], candidate) >= 0. for a, b in _sides(cells[row]))]


def _connected(selected, start, cells, attached, barrier):
    found, work = set(start), list(start)
    while work:
        for side in _sides(cells[work.pop()]):
            edge = _edge(*side)
            if edge in barrier:
                continue
            for other in attached(edge):
                if other in selected and other not in found:
                    found.add(other)
                    work.append(other)
    return found


def metric_cavity(points, cells, attached, barrier, candidate, tensor, limited, poll=None):
    """Rows to replace and the sides seen from the candidate, or ``limited`` raised."""
    start = _containing(points, cells, candidate)
    if not start:
        raise limited('frontal candidate lies outside the mutable triangulation')
    transform = _transform(tensor)
    if transform is None:
        raise limited('metric cavity tensor is flat in floating point')

    def encircled(row):
        (ax, ay), (bx, by), (cx, cy) = ((points[cells[row]]-candidate) @ transform).tolist()
        return ((ax*ax+ay*ay)*(bx*cy-by*cx)-(bx*bx+by*by)*(ax*cy-ay*cx)
                +(cx*cx+cy*cy)*(ax*by-ay*bx)) > 0.

    selected, tested, work, visited = set(start), set(start), list(start), 0
    while work:
        visited += 1
        if poll is not None and visited % 256 == 0:
            poll('native-v2 metric cavity scan')
        for side in _sides(cells[work.pop()]):
            edge = _edge(*side)
            if edge in barrier:
                continue
            for other in attached(edge):
                if other not in tested:
                    tested.add(other)
                    if encircled(other):
                        selected.add(other)
                        work.append(other)
    core = frozenset(start)
    while True:
        # A metric ellipse over a chart triangulation need not be star-shaped.
        # Give back cells until the candidate sees every side and no vertex
        # is left inside. Each pass removes a cell, so this ends.
        owners = {}
        for row in selected:
            for side in _sides(cells[row]):
                owners.setdefault(_edge(*side), []).append((row, side))
        rim = {edge: rows[0] for edge, rows in owners.items() if len(rows) == 1}
        hidden = {row for row, (a, b) in rim.values()
                  if orient2d(points[a], points[b], candidate) <= 0.}
        on_rim = {node for edge in rim for node in edge}
        hidden |= {row for row in selected if any(int(node) not in on_rim for node in cells[row])}
        if not hidden:
            return selected, rim
        if hidden & core:
            hidden -= core
            if not hidden:
                raise limited('frontal candidate has no star-shaped metric cavity')
        selected = _connected(selected-hidden, start, cells, attached, barrier)


def metric_insertion(topology, candidate, tensor, *, owner, barrier, canonical, limited, poll=None):
    """Connectivity, cell owners and report of one insertion; nothing is changed."""
    points, cells = topology._points, topology._triangles
    selected, rim = metric_cavity(points, cells, topology._topology_index.attached,
                                  barrier, candidate, tensor, limited, poll)
    new = len(points)
    extended = np.vstack((points, candidate))
    kept = np.ones(len(cells), dtype=bool)
    kept[list(selected)] = False
    old_owners = topology.triangle_owners
    added = sorted((canonical((*edge, new), extended),
                    int(owner) if int(owner) != -1 else int(old_owners[row]))
                   for edge, (row, _side) in rim.items())
    rows = np.concatenate((cells[kept], np.asarray([row for row, _ in added], dtype=np.int64)))
    owners = np.concatenate((old_owners[kept], np.asarray([value for _, value in added], dtype=np.int64)))
    order = np.lexsort((rows[:, 2], rows[:, 1], rows[:, 0]))
    return rows[order], owners[order], dict(
        removed_triangles=len(selected), added_triangles=len(added), native=False)
