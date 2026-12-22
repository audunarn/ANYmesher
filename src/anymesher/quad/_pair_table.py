"""Batched admissibility of the quads that two neighbouring residual triangles form.

The Q4 pair graph and the guided front ask the same question about the same
pairs: is the union of two T3 cells a quad that :func:`~.front.make_quad`
accepts?  This module answers it once for all current pairs.  Pairs within
``GUARD`` of a limit, unusual orientations and extreme lengths are left out,
and the callers put those to the scalar code.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from ._corner_batch import GUARD, corners, quad_margin
from .quality_gate import QUAD_FIRST_Q4_POLICY
from .state import EdgeKey, QuadMeshState

Quad = tuple[int, int, int, int]
# (cell, cell), lower id first -> shared edge and counter-clockwise quad, or None if refused.
PairTable = Mapping[tuple[int, int], tuple[EdgeKey, "Quad | None"]]


def starting_at(quad: Quad, node: int) -> Quad:
    """The same cycle written from ``node``."""
    index = quad.index(node)
    return quad[index:] + quad[:index]


def pair_table(state: QuadMeshState) -> PairTable:
    """Decided pairs of ``state``; commits that could change an entry drop the table."""
    if type(state) is not QuadMeshState:
        return {}
    if state._pair_table is None:
        state._pair_table = _build(state)
    return state._pair_table


def _build(state: QuadMeshState) -> dict[tuple[int, int], tuple[EdgeKey, Quad | None]]:
    kinds, positions = state.cell_kinds, state.nodes
    first: dict[EdgeKey, tuple[int, int, int] | None] = {}
    keys: list[tuple[int, int]] = []
    edges: list[EdgeKey] = []
    quads: list[Quad] = []
    incident: dict[EdgeKey, int] = {}
    for cell, body in state.cells.items():
        if kinds[cell] != "T3":
            continue
        a, b, c = body
        for u, v, apex in ((a, b, c), (b, c, a), (c, a, b)):
            edge = (u, v) if u < v else (v, u)
            count = incident[edge] = incident.get(edge, 0) + 1
            if count == 1:
                first[edge] = (cell, u, apex)
                continue
            other, start, far = first[edge]
            # Two counter-clockwise triangles run along their shared edge in
            # opposite directions, and their union is start, apex, end, far.
            if count == 2 and start == v:
                keys.append((other, cell) if other < cell else (cell, other))
                edges.append(edge)
                quads.append((v, apex, u, far))
    if not quads:
        return {}
    accepted, refused = _verdicts(np.array(
        [[positions[node] for node in quad] for quad in quads], dtype=np.float64))
    return {
        key: (edge, quad if good else None)
        for key, edge, quad, good, bad in zip(keys, edges, quads, accepted.tolist(), refused.tolist())
        if (good or bad) and incident[edge] == 2
    }


def _verdicts(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows of ``(n, 4, 2)`` corners that surely pass, and that surely fail, the quad gate."""
    with np.errstate(all="ignore"):
        found = corners(points)
        one, two = points[:, 2] - points[:, 0], points[:, 3] - points[:, 1]
        area = one[:, 0] * two[:, 1] - one[:, 1] * two[:, 0]
        # The scalar code reverses a clockwise walk, so only clear orientations count.
        clear = found.sized & (area > GUARD * found.longest * found.longest)
        # A scaled Jacobian of 0.2 implies the convexity and area tests at 1e-10.
        margin = quad_margin(found, QUAD_FIRST_Q4_POLICY)
        return clear & (margin > GUARD), clear & (margin < -GUARD)
