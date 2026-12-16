"""Develop cylindrical components between ordered source sections.

Rows follow the physical cutting planes or exact intersection branches.
Only unconstrained portions interpolate between neighboring trim ends.
Columns are generators. Only source edge IDs carry shared station identities.
"""
from math import ceil

import numpy as np
from anygeometry.curves import Arc, Straight
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc

from ._section_graph import SectionGraph, angular_parameters, section_graph

from .._stage_cancellation import check_stage
from ..quality import ASPECT_RATIO_LIMIT
from ._strip_grid import _compatible, _generator_limits, _grade_generators


def _planes(geometry, domains):
    """Represent each plane as z = intercept + slope · transverse_offset."""
    first = geometry.faces[domains[0].face_id].surface
    axis, origin = first.axis, first.origin
    planes = []
    spans = []
    seen = set()
    for d in domains:
        surface = geometry.faces[d.face_id].surface
        if (abs(surface.sweep_angle) >= 2*np.pi
                or np.linalg.norm(np.cross(surface.axis, axis)) > 1.e-12):
            return None
        for uses in (d.edge_uses, *d.hole_edge_uses):
            for e, _ in uses:
                if e in seen:
                    continue
                seen.add(e)
                edge = geometry.edges[e]
                curve = edge.curve
                if type(curve) is Straight:
                    continue
                if type(curve) is EllipticArc:
                    normal = np.cross(curve.u_vector, curve.v_vector)
                    axial = normal @ axis
                    if abs(axial) <= 1.e-12*np.linalg.norm(normal):
                        return None
                    normal = normal/axial
                    intercept = normal @ (np.asarray(curve.center)-origin)
                elif type(curve) is Arc:
                    normal = axis
                    intercept = axis @ (geometry.vertex_position(edge.start)-origin)
                else:
                    return None
                plane = np.r_[intercept, normal]
                # Equal plane equations share a level, never a mesh node.
                index = next((i for i, p in enumerate(planes)
                              if np.max(abs(plane-p)) <= 1.e-12), None)
                if index is None:
                    index = len(planes)
                    planes.append(plane)
                    spans.append([])
                spans[index].append(e)
    if len(planes) < 2:
        return None
    order = sorted(range(len(planes)), key=lambda i: planes[i][0])
    levels = np.asarray(planes)[order]
    extensions = []
    for index in order[1:-1]:
        # Carry relative axial positions around the cylinder. Extending
        # an infinite cutting plane past a local opening can intersect
        # another rim on the far side and create arbitrarily thin cells.
        intervals, anchors, fractions = [], [], []
        for edge in spans[index]:
            points = geometry.sample_edge(edge, np.array([0., .5, 1.])) - origin
            angles = np.unwrap(np.arctan2(points @ first.circumferential_direction,
                                          points @ first.radial_direction))
            left, right = sorted((angles[0], angles[-1]))
            intervals.append((left, right-left))
            ends = points[::2]
            offset = levels[[0, -1], :1] - levels[[0, -1], 1:] @ ends.T
            if np.any(offset[0] >= 0.) or np.any(offset[1] <= 0.):
                return None
            anchors.extend(angles[::2])
            fractions.extend(-offset[0]/(offset[1]-offset[0]))
        extensions.append((intervals, anchors, fractions))
    return origin, axis, levels, first, extensions


def _heights(surface, x, frame):
    if isinstance(frame, SectionGraph):
        return frame.heights(surface, x)
    origin, axis, planes, first, extensions = frame
    angle = surface.start_angle + np.sign(surface.sweep_angle)*x/surface.radius
    base = ((surface.origin-origin) + surface.radius*(
        np.cos(angle)[:, None]*surface.radial_direction
        + np.sin(angle)[:, None]*surface.circumferential_direction))
    direction = np.sign(surface.height)*(surface.axis @ axis)
    heights = (planes[:, :1]-planes[:, 1:] @ base.T)/direction
    azimuth = np.arctan2(base @ first.circumferential_direction, base @ first.radial_direction)
    for row, (intervals, anchors, fractions) in enumerate(extensions, 1):
        fixed = np.zeros_like(x, dtype=bool)
        for start, width in intervals:
            offset = (azimuth-start) % (2*np.pi)
            fixed |= (offset <= width+1.e-12) | (offset >= 2*np.pi-1.e-12)
        t = np.interp(azimuth, anchors, fractions, period=2*np.pi)
        free = heights[0]+t*(heights[-1]-heights[0])
        heights[row, ~fixed] = free[~fixed]
    return heights if direction > 0. else heights[::-1]


def _levels(axis, density, cuts, budget):
    metric = np.r_[0., np.cumsum((density[1:]+density[:-1])*.5*np.diff(axis))]
    if not np.all(np.diff(metric) > 0.):
        return None
    rows = []
    for a, b in zip(cuts, cuts[1:]):
        low, high = np.interp([a, b], axis, metric)
        count = max(1, ceil(high-low-1.e-12))
        if len(rows)+count >= budget:
            return None
        rows.append(a)
        rows.extend(np.interp(np.linspace(low, high, count+1)[1:-1], metric, axis))
    return np.asarray([*rows, cuts[-1]])


def _profiles(d, surface, frame, field, budget, check, limits=()):
    h = min([field.target_size, *(zone.size for zone in field.zones), *(v for _, v in limits)])
    cuts = []
    tol = 1.e-12 * max(1., d.chart.circumferential_length)
    for x in sorted(p[0] for ring in (d.outer_chart, *d.hole_charts) for p in ring):
        if not cuts or x-cuts[-1] > tol:
            cuts.append(x)
    if len(cuts) < 2:
        return None
    nx = max(3, 1+ceil(2*(cuts[-1]-cuts[0])/h))
    rows = len(frame.rows) if isinstance(frame, SectionGraph) else len(frame[2])
    if nx*rows > budget:
        return None
    x = np.linspace(cuts[0], cuts[-1], nx)
    z = _heights(surface, x, frame)
    if (z is None or np.min(z) < -tol or np.max(z) > d.chart.axial_length+tol
            or np.any(np.diff(z, axis=0) <= tol)):
        return None
    widths = np.hypot(1., np.gradient(z, x, axis=1))
    demand = np.zeros_like(x)
    vertical = []
    total = nx
    for k, gap in enumerate(np.diff(z, axis=0)):
        count = max(3, 1+ceil(2*gap.max()/h))
        total += nx*(count-1)
        if total > budget:
            return None
        t = np.linspace(0., 1., count)
        profile = np.empty(count)
        block = max(1, 4096//nx)
        for start in range(0, count, block):
            check_stage(check, "quad-first:cut-grid-sizing")
            v = t[start:start+block, None]
            y = np.clip(z[k]+v*gap, 0., d.chart.axial_length)
            points = np.stack((np.broadcast_to(x, y.shape), y), axis=-1)
            sizes = field.size_at(d.chart.evaluate(points.reshape(-1, 2))).reshape(y.shape)
            _grade_generators(sizes, x, limits)
            profile[start:start+block] = (gap/sizes).max(axis=1)
            stretch = (1-v)*widths[k] + v*widths[k+1]
            demand = np.maximum(demand, (stretch/sizes).max(axis=0))
        vertical.append(profile)
    return (x, demand, cuts), vertical


def _closest(axis, value):
    i = int(np.searchsorted(axis, value))
    return min((max(0, i-1), min(len(axis)-1, i)), key=lambda k: abs(axis[k]-value))


def indices(grid, points):
    """Require every registered station to occupy a distinct logical step."""
    tol = 1.e-10*max(1., float(np.max(abs(grid))))
    result = []
    for point in points:
        i = _closest(grid[0, :, 0], point[0])
        j = _closest(grid[:, i, 1], point[1])
        if np.max(abs(grid[j, i]-point)) > tol:
            return None
        result.append((i, j))
    return np.asarray(result, dtype=np.int64)


def _chains(geometry, d, grid, stations, check):
    for ring, uses in zip((d.outer_chart, *d.hole_charts),
                          (d.edge_uses, *d.hole_edge_uses), strict=True):
        vertices = indices(grid, ring)
        if vertices is None:
            return False
        for (edge, forward), a, b in zip(uses, vertices, np.roll(vertices, -1, axis=0)):
            check_stage(check, "quad-first:cut-grid-stations")
            if not forward:
                a, b = b, a
            k = int(type(geometry.edges[edge].curve) is Straight)
            if a[1-k] != b[1-k] or a[k] == b[k]:
                return False
            step = np.sign(b-a)
            ij = a+np.arange(abs(b[k]-a[k])+1)[:, None]*step
            rows = grid[ij[:, 1], ij[:, 0]]
            params = (rows[:, k]-rows[0, k])/(rows[-1, k]-rows[0, k])
            params = angular_parameters(geometry.edges[edge].curve, params)
            if np.any(np.diff(params) <= 0.):
                return False
            stored = stations.setdefault(edge, tuple(map(float, params)))
            if len(stored) != len(params) or np.max(abs(params-stored)) > 1.e-12:
                return False
            # Angular fractions are admissible only when the source
            # parameterization reproduces every proposed station.
            source = geometry.sample_edge(edge, np.asarray(stored))
            extent = (d.chart.circumferential_length, d.chart.axial_length)
            lifted = d.chart.evaluate(np.clip(rows, 0., extent))
            if np.max(abs(source-lifted)) > 1.e-10*max(1., *extent):
                return False
    return True


def cut_grid(geometry, domains, field, budget, check):
    """Return a whole connected proposal or retain the adaptive route."""
    has_branch = any(type(geometry.edges[e].curve) is CylinderIntersectionCurve
                     for d in domains for loop in (d.edge_uses, *d.hole_edge_uses) for e, _ in loop)
    frame = section_graph(geometry, domains, check) if has_branch else _planes(geometry, domains)
    if frame is None:
        return {}, {}
    profiles = []
    transitions = _generator_limits(geometry, domains, field, check)
    axes = {}
    for d in domains:
        check_stage(check, "quad-first:cut-grid-sizing")
        data = _profiles(d, geometry.faces[d.face_id].surface, frame,
                         field.face_view(d.face_id), budget, check, transitions.get(d.face_id, ()))
        if data is None:
            return {}, {}
        axes[d.face_id] = data[0]
        profiles.append(data[1])
    bands = []
    for group in zip(*profiles, strict=True):
        axis = np.linspace(0., 1., max(map(len, group)))
        density = np.zeros_like(axis)
        for values in group:
            density = np.maximum(density, np.interp(axis, np.linspace(0., 1., len(values)), values))
        fractions = _levels(axis, density, (0., 1.), budget)
        if fractions is None:
            return {}, {}
        bands.append(fractions[:-1])
    stations, grids = {}, {}
    for d in domains:
        surface = geometry.faces[d.face_id].surface
        axis, density, cuts = axes[d.face_id]
        # Shared axial bands may be much finer than this sector asked for.
        # Re-integrate its angular demand without changing any common row
        # or mandatory cut. Only try this for overly wide physical cells.
        rows = 1 + sum(map(len, bands))
        for _ in range(3):
            check_stage(check, "quad-first:cut-grid-columns")
            x = _levels(axis, density, cuts, budget)
            if x is None or len(x)*rows > budget:
                return {}, {}
            z = _heights(surface, x, frame)
            if z is None or np.any(np.diff(z, axis=0) <= 0.):
                return {}, {}
            y = np.vstack([*(z[k]+t[:, None]*(z[k+1]-z[k]) for k, t in enumerate(bands)), z[-1]])
            grid = np.stack((np.broadcast_to(x, y.shape), y), axis=-1)
            if _compatible(grid, surface.radius, check):
                break
            chord = 2*surface.radius*np.sin(np.diff(x)/(2*surface.radius))
            width = np.hypot(chord, np.diff(y, axis=1))
            height = np.diff(y, axis=0)
            shortest = np.minimum(height[:, :-1], height[:, 1:])
            if np.any(shortest <= 0.):
                return {}, {}
            ratio = np.max(np.maximum(width[:-1], width[1:]) / shortest)
            if not np.isfinite(ratio) or ratio <= ASPECT_RATIO_LIMIT:
                return {}, {}
            density = density*(ratio/ASPECT_RATIO_LIMIT)
        else:
            return {}, {}
        if not _chains(geometry, d, grid, stations, check):
            return {}, {}
        grid.setflags(write=False)
        grids[d.face_id] = grid
    return stations, grids
