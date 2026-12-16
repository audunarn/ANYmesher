"""Coordinate station density across partially overlapping chart axes."""
from bisect import bisect_left
from collections import defaultdict, deque

import numpy as np

from .._stage_cancellation import check_stage
from ._strip_grid import coordinated_axes


_TOL = 1.e-12


def _partition(links, cuts, budget, check):
    """Close the endpoint sets under every oriented edge correspondence."""
    # Bucket only for lookup. Keep the literal source coordinates and
    # sort once, since a cycle can produce cuts in descending order.
    levels = defaultdict(dict)
    queue = deque()

    def insert(key, value):
        row = levels[key]
        i = int(value/_TOL)
        for j in (i-1, i, i+1):
            if j in row and abs(row[j]-value) <= _TOL:
                return
        row[i] = value
        queue.append((key, value))

    for key in links:
        insert(key, 0.)
        insert(key, 1.)
        for t in cuts.get(key, ()):
            insert(key, t)
    # Incompatible scale cycles can otherwise generate unlimited new cuts.
    work = 0
    while queue:
        key, t = queue.popleft()
        check_stage(check, "quad-first:surface-partition")
        work += len(links[key])
        if work > budget:
            return None
        for other, a, b, c, d in links[key]:
            if min(a, b)+_TOL < t < max(a, b)-_TOL:
                insert(other, c+(d-c)*((t-a)/(b-a)))
    return {key: sorted(row.values()) for key, row in levels.items()}


def _indices(levels, a, b):
    start = bisect_left(levels, min(a, b)-_TOL)
    stop = bisect_left(levels, max(a, b)-_TOL)
    return range(start, stop) if a < b else range(stop-1, start-1, -1)


def interval_axes(links, profiles, cuts, budget, check):
    """Match adjacent subintervals, then assemble each chart's axis in order."""
    levels = _partition(links, cuts, budget, check)
    if levels is None:
        return {}
    adjacency = defaultdict(list)
    density = {}
    for key, row in levels.items():
        check_stage(check, "quad-first:surface-intervals")
        values = profiles[key][0]
        samples = np.linspace(0., 1., len(values))
        for i, (a, b) in enumerate(zip(row, row[1:])):
            if i and i % 256 == 0:
                check_stage(check, "quad-first:surface-intervals")
            # Reparameterizing the interval to [0,1] scales its metric.
            n = max(2, int(np.ceil((b-a)*(len(values)-1)))+1)
            local = np.interp(np.linspace(a, b, n), samples, values)
            density[key, i] = [(b-a)*local]
            adjacency[key, i] = []
    for key, neighbors in links.items():
        for other, a, b, c, d in neighbors:
            first = _indices(levels[key], a, b)
            second = _indices(levels[other], c, d)
            if not first or len(first) != len(second):
                return {}
            for i, j in zip(first, second):
                adjacency[key, i].append(((other, j), (a < b) != (c < d)))
    pieces = coordinated_axes(adjacency, density, {}, budget, check)
    if not pieces:
        return {}
    result = {}
    for key, row in levels.items():
        axis = []
        for i, (a, b) in enumerate(zip(row, row[1:])):
            params = pieces[key, i]
            if len(axis)+len(params) > budget:
                return {}
            axis.extend(a+(b-a)*t for t in params[:-1])
        result[key] = (*axis, 1.)
    return result
