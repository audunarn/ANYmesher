"""Fit trimmed cylinders without extending local profiles across other openings."""
from collections import defaultdict, deque
from dataclasses import replace

import numpy as np
from anygeometry.curves import Straight

from .._stage_cancellation import check_stage
from ._cut_grid import _chains, _closest
from ._section_graph import angular_parameters
from ._strip_grid import _compatible, _sample, strip_grid


def _cuts(domain):
    """Place a mandatory column at each change of boundary direction."""
    for k, (edge, forward) in enumerate(domain.edge_uses[:2]):
        a, b = domain.outer_chart[k][0], domain.outer_chart[k+1][0]
        if abs(b-a) > 1.e-10*domain.chart.circumferential_length:
            if not forward:
                a, b = b, a
            return edge, [(p[0]-a)/(b-a) for loop in domain.hole_charts for p in loop]
    return None


def _pins(geometry, d, grid, check):
    """Collect transverse traces by source vertex identity and actual column."""
    surface = geometry.faces[d.face_id].surface
    extent = (d.chart.circumferential_length, d.chart.axial_length)
    tol = 1.e-10*max(1., *extent)
    x = grid[0, :, 0]
    # Across each column interval there are only len(grid)-2 usable
    # interior rows. Bound sampled trace storage by the grid capacity,
    # counting an interval once even at a split source vertex.
    occupied = np.zeros(len(x)-1, dtype=np.int64)
    traces = {}
    incidence = defaultdict(list)
    for ring, loop in zip(d.hole_charts, d.hole_edge_uses, strict=True):
        for k, (edge, forward) in enumerate(loop):
            source = geometry.edges[edge]
            if isinstance(source.curve, Straight):
                continue
            check_stage(check, "quad-first:trim-traces")
            a, b = ring[k][0], ring[(k+1) % len(ring)][0]
            if not forward:
                a, b = b, a
            i, j = _closest(x, a), _closest(x, b)
            if i == j or min(i, j) == 0 or max(i, j) == len(x)-1:
                return None
            span = occupied[min(i, j):max(i, j)]
            span += 1
            if np.any(span > len(grid)-2):
                return None
            columns = np.arange(min(i, j), max(i, j)+1)
            fractions = (x[columns]-x[i])/(x[j]-x[i])
            xyz = geometry.sample_edge(edge, angular_parameters(source.curve, fractions))
            xy = np.asarray([surface.local_uv(p) for p in xyz])*extent
            if np.max(abs(xy[:, 0]-x[columns])) > tol:
                return None
            traces[edge] = dict(zip(columns, xy[:, 1]))
            for v in (source.start, source.end):
                incidence[v].append(edge)

    pins = [[] for _ in x]
    while traces:
        root = next(iter(traces))
        pending = [root]
        row = {}
        while pending:
            e = pending.pop()
            if e not in traces:
                continue
            for col, h in traces.pop(e).items():
                if abs(row.setdefault(col, h)-h) > tol:
                    return None
            for v in (geometry.edges[e].start, geometry.edges[e].end):
                pending.extend(incidence[v])
        for col, height in row.items():
            pins[col].append((height, root))
    return pins


def _assign(pins, grid, check):
    """One row per trace. Only overlapping column ranges impose ordering."""
    above = defaultdict(set)
    degree = defaultdict(int)
    targets = defaultdict(list)
    steps = np.arange(len(grid))
    for i, column in enumerate(pins):
        if i % 256 == 0:
            check_stage(check, "quad-first:trim-order")
        z = grid[:, i, 1]
        column.sort()
        prev = None
        last = z[0]
        for height, key in column:
            if not last < height < z[-1]:
                return None
            targets[key].append(np.interp(height, z, steps))
            if prev is not None and key not in above[prev]:
                above[prev].add(key)
                degree[key] += 1
            prev, last = key, height

    # Compute feasible upper bounds first so an early rounding decision
    # cannot consume the last available row of a later trace.
    queue = deque(key for key in targets if not degree[key])
    order = []
    while queue:
        key = queue.popleft()
        order.append(key)
        for other in sorted(above[key]):
            degree[other] -= 1
            if not degree[other]:
                queue.append(other)
    if len(order) != len(targets):
        return None
    upper = {}
    for key in reversed(order):
        upper[key] = min((upper[t]-1 for t in above[key]), default=len(grid)-2)
    lower = defaultdict(lambda: 1)
    result = {}
    for key in order:
        if lower[key] > upper[key]:
            return None
        idx = min(upper[key], max(lower[key], round(np.mean(targets[key]))))
        result[key] = idx
        for other in above[key]:
            lower[other] = max(lower[other], idx+1)
    return result


def _fit(geometry, d, stations, budget, check):
    axes = []
    for edge, forward in d.edge_uses[:2]:
        t = np.asarray(stations[edge])
        axes.append(t if forward else 1.-t[::-1])
    if len(axes[0])*len(axes[1]) > budget:
        return None
    grid = _sample(geometry, d, *axes)
    for _ in range(4):
        if grid[0, 0, 0] < grid[0, -1, 0] and grid[0, 0, 1] < grid[-1, 0, 1] and (
                np.ptp(grid[:, 0, 0]) <= 1.e-10*max(1., d.chart.circumferential_length)):
            break
        grid = np.rot90(grid)
    else:
        return None
    if np.any(np.diff(grid[:, :, 1], axis=0) <= 0.):
        return None
    pins = _pins(geometry, d, grid, check)
    if pins is None:
        return None
    rows = _assign(pins, grid, check)
    if not rows:
        return None
    for i, column in enumerate(pins):
        if not column:
            continue
        z = grid[:, i, 1]
        anchors = [0, *(rows[key] for _, key in column), -1]
        heights = [z[0], *(h for h, _ in column), z[-1]]
        z[:] = np.interp(z, z[anchors], heights)
    radius = geometry.faces[d.face_id].surface.radius
    if not _compatible(grid, radius, check):
        return None
    grid.setflags(write=False)
    return grid


def local_trim_grid(geometry, domains, field, budget, check):
    """Propagate angular cuts through shared edges before locking any chain."""
    cuts = defaultdict(list)
    shells = []
    for d in domains:
        if len(d.edge_uses) != 4:
            return {}, {}
        if d.hole_edge_uses:
            data = _cuts(d)
            if data is None:
                return {}, {}
            edge, fractions = data
            if not all(0. < t < 1. for t in fractions):
                return {}, {}
            cuts[edge].extend(fractions)
        shells.append(replace(d, hole_edge_uses=(), hole_vertex_loops=(), hole_charts=(),
                              hole_areas=(), area=d.outer_area))
    stations = strip_grid(geometry, shells, field, budget, check, cuts=cuts)
    grids = {}
    if stations:
        for d in domains:
            if not d.hole_edge_uses:
                continue
            grid = _fit(geometry, d, stations, budget, check)
            if grid is None or not _chains(geometry, d, grid, stations, check):
                return {}, {}
            grids[d.face_id] = grid
    return stations, grids
