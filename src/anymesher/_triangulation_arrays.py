"""Array forms of the exact decisions around a planar triangulation.

Every function here either reproduces a decision that depends only on exact
signs and integer connectivity, or evaluates the same elementwise operations
as the scalar code.  A sign the float filter cannot certify is reported as
undecided and the caller asks the exact predicate, so no result depends on
batching.

Scope (owner decision, 2026-12-22): identical cells, order, refusals and
cancellation polls for well-formed inputs as the public mesher builds them.
NumPy error settings or handlers changed during the call, malformed rows and
replaced helpers are not covered.
"""
from __future__ import annotations

import numpy as np

_FLOAT_EPSILON = float(np.finfo(np.float64).eps)
_PAIR_CHUNK = 1_000_000  # point-edge pairs compared at once


def orientation_signs(first, second, third, difference_cap, magnitude_floor):
    """The certified sign of each orientation, 0 where ``orient2d`` must decide.

    The same filter as ``orient2d``; its sign is exact wherever it is trusted.
    """
    with np.errstate(all="ignore"):
        a, b = first - third, second - third
        left, right = a[..., 0] * b[..., 1], a[..., 1] * b[..., 0]
        determinant = left - right
        magnitude = np.abs(left) + np.abs(right)
        trusted = (
            (np.abs(determinant) > 8.0 * _FLOAT_EPSILON * magnitude)
            & (magnitude >= magnitude_floor)
            & (np.abs(a).max(axis=-1) <= difference_cap)
            & (np.abs(b).max(axis=-1) <= difference_cap)
        )
    return np.where(trusted, np.where(determinant > 0.0, 1, -1), 0)


class EdgeRows:
    """Undirected edges of a cell array and the cells on each, in cell order."""

    def __init__(self, cells, count):
        self.count = int(count)
        first, second = cells.ravel(), np.roll(cells, -1, axis=1).ravel()
        self.keys = self.key(first, second)
        # A stable sort lists the occurrences of an edge by cell, then side.
        self.order = np.argsort(self.keys, kind="stable")
        ordered = self.keys[self.order]
        self.unique, self.start = np.unique(ordered, return_index=True)
        self.stop = np.append(self.start[1:], len(ordered)).astype(np.int64)

    def key(self, first, second):
        first, second = np.asarray(first, dtype=np.int64), np.asarray(second, dtype=np.int64)
        return np.minimum(first, second) * self.count + np.maximum(first, second)

    def contains(self, first, second):
        return np.isin(self.key(first, second), self.unique)

    def rows(self, first, second):
        """The cells on one edge, ascending; empty when the edge is absent."""
        key = int(self.key(first, second))
        slot = int(np.searchsorted(self.unique, key))
        if slot == len(self.unique) or int(self.unique[slot]) != key:
            return []
        return (self.order[self.start[slot]:self.stop[slot]] // 3).tolist()

    def neighbours(self):
        """For each cell, the cells across its two-cell edges.

        Listed in the order in which each shared edge first occurs in the cell
        array, which is the order a dictionary built cell by cell gives.
        """
        shared = np.flatnonzero(self.stop - self.start == 2)
        early, late = self.order[self.start[shared]], self.order[self.start[shared] + 1]
        owner = np.concatenate((early, late)) // 3
        other = np.concatenate((late, early)) // 3
        order = np.lexsort((np.concatenate((early, early)), owner))
        bounds = np.searchsorted(owner[order], np.arange(len(self.keys) // 3 + 1)).tolist()
        listed = other[order].tolist()
        return [listed[a:b] for a, b in zip(bounds, bounds[1:])]


def ring_membership(points, edges, tolerance, on_segment):
    """``(on ring, in ring)`` of every point, as ``_point_on_ring``/``_point_in_ring``.

    The comparisons and the crossing abscissae are the scalar functions' own,
    evaluated for the same pairs; ``on_segment`` settles the candidates.
    """
    count = len(points)
    on = np.zeros(count, dtype=bool)
    inside = np.zeros(count, dtype=bool)
    if edges is None:
        return on, inside
    first, second = edges
    fx, fy, sx, sy = first[:, 0], first[:, 1], second[:, 0], second[:, 1]
    low_x, high_x = np.minimum(fx, sx) - tolerance, np.maximum(fx, sx) + tolerance
    low_y, high_y = np.minimum(fy, sy) - tolerance, np.maximum(fy, sy) + tolerance
    step = max(1, _PAIR_CHUNK // len(first))
    for begin in range(0, count, step):
        part = points[begin:begin + step]
        x, y = part[:, :1], part[:, 1:2]
        near = (low_x <= x) & (x <= high_x) & (low_y <= y) & (y <= high_y)
        for row, edge in zip(*(index.tolist() for index in np.nonzero(near))):
            if not on[begin + row] and on_segment(part[row], first[edge], second[edge], tolerance):
                on[begin + row] = True
        straddle = (fy > y) != (sy > y)
        straddle[on[begin:begin + step]] = False
        rows, edge = np.nonzero(straddle)
        crossing = fx[edge] + (part[rows, 1] - fy[edge]) * (sx[edge] - fx[edge]) / (sy[edge] - fy[edge])
        right = np.bincount(rows[crossing > part[rows, 0]], minlength=len(part))
        inside[begin:begin + step] = right % 2 == 1
    return on, inside | on


def strict_interior(points, polygon, signs):
    """Points certified to lie strictly inside a convex counter-clockwise polygon."""
    inside = np.ones(len(points), dtype=bool)
    for start, end in zip(polygon, np.roll(polygon, -1, axis=0)):
        inside &= signs(start, end, points) > 0
    return inside


def extreme_rows(points):
    """Rows of extreme points in sixteen directions (any rows are admissible)."""
    angles = np.arange(16) * (np.pi / 8.0)
    with np.errstate(all="ignore"):
        heights = points @ np.stack((np.cos(angles), np.sin(angles)))
    return np.unique(np.argmax(heights, axis=0)).tolist()
