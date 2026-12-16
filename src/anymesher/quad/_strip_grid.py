"""Metric station coordination across four-sided developed strips."""
from collections import defaultdict
from math import ceil

import numpy as np

from .._stage_cancellation import check_stage
from ..quality import ASPECT_RATIO_LIMIT
from .quality_gate import quad_violation


def material_positions(domain, points, check):
    """Invert known on-surface rows and obtain fresh owner material checks.

    Only simple sweeps have unique support coordinates. A point without a
    machine-precision round trip still needs the bounded nearest query.
    A negative material decision is final and must never trigger a retry.
    """
    from .._trimmed_cylinder_binding import _owner, TrimmedCylinderBinding

    if isinstance(domain.binding, TrimmedCylinderBinding):
        domain.assert_current(_owner(domain.binding.geometry))
    return source_positions(domain.binding, domain.face_id, domain.chart, points,
                            check, domain.project_many)


def source_positions(binding, face_id, chart, points, check, project):
    # Domain capture also needs inversion before a domain exists.
    from anygeometry import evaluate_trimmed_surface_chart
    from .._trimmed_cylinder_binding import TrimmedCylinderBinding, _owner
    from ..errors import MeshError

    if not isinstance(binding, TrimmedCylinderBinding):
        return project(points)
    owner = _owner(binding.geometry)
    chart._current()
    surface = owner.faces[face_id].surface
    if abs(surface.sweep_angle) >= 2*np.pi:
        return project(points)
    extent = np.array((chart.circumferential_length, chart.axial_length))
    eps = 128*np.finfo(float).eps
    result = []
    for start in range(0, len(points), 256):
        check_stage(check, "quad-first:strip-material")
        xyz = np.asarray(points[start:start+256], dtype=float)
        uv = np.asarray([surface.local_uv(p) for p in xyz])
        if np.any(uv < -eps) or np.any(uv > 1.+eps):
            result.extend(project(xyz))
            continue
        uv = np.clip(uv, 0., 1.)
        exact = np.asarray([surface.evaluate(*p) for p in uv])
        if np.any(np.linalg.norm(exact-xyz, axis=1) > eps*max(1., *extent)):
            result.extend(project(xyz))
            continue
        verified = evaluate_trimmed_surface_chart(
            owner, binding.result, face_id, uv, require_material=True,
            cancellation_check=check)
        if (verified.shape != xyz.shape or not np.isfinite(verified).all()
                or np.any(np.linalg.norm(verified-xyz, axis=1) > eps*max(1., *extent))):
            raise MeshError("strip material evaluation disagrees with source coordinates")
        result.extend(tuple(map(float, row)) for row in chart.to_chart(uv))
    chart._current()
    return tuple(result)


def _side(geometry, domain, index, parameters):
    edge, forward = domain.edge_uses[index]
    # Opposite sides run backwards around a consistently oriented loop.
    if forward == (index >= 2):
        parameters = 1. - parameters
    # This is only a spacing proposal. The seed still obtains bounded
    # owner projections for every station in the accepted registry.
    surface = geometry.faces[domain.face_id].surface
    xyz = geometry.sample_edge(edge, parameters)
    uv = np.asarray([surface.local_uv(p) for p in xyz])
    return uv * (domain.chart.circumferential_length, domain.chart.axial_length)


def _sample(geometry, domain, u, v):
    bottom, right, top, left = (
        _side(geometry, domain, i, (u, v)[i % 2]) for i in range(4))
    x, y = u[None, :, None], v[:, None, None]
    grid = ((1-y)*bottom + y*top
            + (1-x)*(left[:, None] - (1-y)*bottom[0] - y*top[0])
            + x*(right[:, None] - (1-y)*bottom[-1] - y*top[-1]))
    # Match the seed exactly on the rim. Even a one-ulp overshoot in the
    # algebraic blend of boundary points is outside a closed owner patch.
    grid[0], grid[-1] = bottom, top
    grid[:, 0], grid[:, -1] = left, right
    return grid


def _compatible(grid, radius, check, aspect_limit=ASPECT_RATIO_LIMIT):
    # A developed cylinder is isometric in the chart. Check the physical
    # chord aspect as well, and require each column to follow a generator.
    for k in (0, 1):
        dx = np.diff(grid[..., 0], axis=k)
        if np.max(abs(dx)) <= 1.e-9 * max(1., radius):
            break
    else:
        return False
    sides = [grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]]
    lengths = []
    for a, b in zip(sides, sides[1:]+sides[:1]):
        delta = b-a
        if np.any(abs(delta[..., 0]) >= np.pi*radius):
            return False
        lengths.append(np.hypot(2*radius*np.sin(delta[..., 0]/(2*radius)), delta[..., 1]))
    if np.any(np.max(lengths, axis=0) > aspect_limit*np.min(lengths, axis=0)):
        return False
    for row, corners in enumerate(zip(*(s.reshape(-1, 2) for s in sides))):
        if row % 256 == 0:
            check_stage(check, "quad-first:strip-validation")
        if quad_violation(corners):
            return False
    return True


def _generator_limits(geometry, domains, field, check):
    """Transport face targets between shared generators in developed length.

    For h(x) = h0 + x log(g), unit steps in integral(dx/h) multiply
    spacing by g. Use a half-step at the interface. This is a sizing
    proposal only, since rounding counts and mandatory cuts affect growth.
    """
    if not field.face_sizes:
        return {}
    from anygeometry.curves import Straight

    slope = np.log(1.5)
    links = defaultdict(list)
    limits = {}
    spans = {}
    for d in domains:
        check_stage(check, "quad-first:generator-sizing")
        face = d.face_id
        target = field.face_target(face)
        generators = []
        for (edge, _), point in zip(d.edge_uses, d.outer_chart, strict=True):
            if isinstance(geometry.edges[edge].curve, Straight):
                generators.append((float(point[0]), edge))
                limits[edge] = min(limits.get(edge, target), target)
        spans[face] = sorted(generators)
        for (x, a), (y, b) in zip(spans[face], spans[face][1:]):
            links[a].append((b, slope*(y-x)))
            links[b].append((a, slope*(y-x)))
    # Short sectors may be narrower than the transition. Propagate through
    # their shared edge IDs even when crossing a periodic chart seam.
    propagate_spacing(limits, links, check, "quad-first:generator-sizing")
    return {face: [(x, np.sqrt(1.5)*limits[e]) for x, e in rows
                   if np.sqrt(1.5)*limits[e] < field.face_target(face)]
            for face, rows in spans.items()}


def propagate_spacing(limits, links, check, stage):
    """Tighten edge sizes along parallel seams with nonnegative costs."""
    from heapq import heapify, heappop, heappush

    queue = [(h, edge) for edge, h in limits.items()]
    heapify(queue)
    while queue:
        h, edge = heappop(queue)
        if h > limits[edge]:
            continue
        check_stage(check, stage)
        for other, cost in links[edge]:
            if h + cost < limits[other]:
                limits[other] = h + cost
                heappush(queue, (h + cost, other))


def _grade_generators(sizes, x, limits):
    for position, target in limits:
        np.minimum(sizes, target + np.log(1.5)*np.abs(x-position), out=sizes)


def strip_grid(geometry, domains, field, budget, check, *, cuts=None, aspect_limit=ASPECT_RATIO_LIMIT):
    """Propose equal opposite counts and orientation-aware metric fractions.

    The finest transverse demand determines each station density. Merge
    profiles only through common source edge IDs. An inconsistent cycle
    declines the complete proposal before any station becomes fixed.
    """
    adjacency = defaultdict(list)
    profiles = defaultdict(list)
    transitions = _generator_limits(geometry, domains, field, check)
    for d in domains:
        check_stage(check, "quad-first:strip-sizing")
        local = field.face_view(d.face_id)
        limits = transitions.get(d.face_id, ())
        h = min([local.target_size, *(zone.size for zone in local.zones), *(v for _, v in limits)])
        if (d.hole_edge_uses or len(d.edge_uses) != 4
                or abs(geometry.faces[d.face_id].surface.sweep_angle) >= 2*np.pi):
            return {}
        lengths = [geometry.edge_length(e) for e, _ in d.edge_uses]
        counts = [max(3, 1+ceil(2*max(lengths[k::2])/h)) for k in (0, 1)]
        if counts[0]*counts[1] > budget:
            return {}
        axes = [np.linspace(0., 1., n) for n in counts]
        grid = _sample(geometry, d, *axes)
        samples = grid.reshape(-1, 2)
        extent = np.array((d.chart.circumferential_length, d.chart.axial_length))
        slack = 128 * np.finfo(float).eps * np.maximum(1., extent)
        if np.any(samples < -slack) or np.any(samples > extent+slack):
            return {}
        # Only the detached metric samples can be rounded to the support
        # endpoints. Registered coordinates are never clamped here.
        samples = np.clip(samples, 0., extent)
        sizes = np.empty(len(samples))
        for start in range(0, len(samples), 4096):
            check_stage(check, "quad-first:strip-sizing")
            block = slice(start, start+4096)
            sizes[block] = local.size_at(d.chart.evaluate(samples[block]))
        _grade_generators(sizes, samples[:, 0], limits)
        sizes = sizes.reshape(counts[1], counts[0])
        for k in (0, 1):
            first, forward = d.edge_uses[k]
            other, reverse = d.edge_uses[k+2]
            flip = forward == reverse
            adjacency[first].append((other, flip))
            adjacency[other].append((first, flip))
            tangent = np.gradient(grid, axes[k], axis=1-k)
            demand = (np.linalg.norm(tangent, axis=2)/sizes).max(axis=k)
            profiles[first].append(demand if forward else demand[::-1])

    stations = coordinated_axes(adjacency, profiles, cuts, budget, check)
    if not stations:
        return {}
    for d in domains:
        axes = []
        for edge, forward in d.edge_uses[:2]:
            params = np.asarray(stations[edge])
            axes.append(params if forward else 1.-params[::-1])
        if len(axes[0])*len(axes[1]) > budget:
            return {}
        grid = _sample(geometry, d, *axes)
        if not _compatible(grid, geometry.faces[d.face_id].surface.radius, check, aspect_limit):
            return {}
    return stations


def coordinated_axes(adjacency, profiles, cuts, budget, check):
    """Integrate shared sizing profiles, reversing coordinates by incidence."""
    stations = {}
    for root in sorted(adjacency):
        if root in stations:
            continue
        orientation = {root: False}
        pending = [root]
        density = []
        while pending:
            edge = pending.pop()
            check_stage(check, "quad-first:strip-sizing")
            for values in profiles[edge]:
                density.append(values[::-1] if orientation[edge] else values)
            for other, flip in adjacency[edge]:
                reversed_axis = orientation[edge] ^ flip
                if other not in orientation:
                    orientation[other] = reversed_axis
                    pending.append(other)
                elif orientation[other] != reversed_axis:
                    return {}
        axis = np.linspace(0., 1., max(map(len, density)))
        demand = np.zeros_like(axis)
        for values in density:
            demand = np.maximum(demand, np.interp(axis, np.linspace(0., 1., len(values)), values))
        metric = np.r_[0., np.cumsum((demand[:-1]+demand[1:])*.5*np.diff(axis))]
        count = max(1, ceil(metric[-1]-1.e-12))
        if count >= budget or not np.all(np.diff(metric) > 0.):
            return {}
        params = np.interp(np.linspace(0., metric[-1], count+1), metric, axis)
        if cuts:
            from ._cut_grid import _levels
            mandatory = sorted(1.-v if flip else v for edge, flip in orientation.items()
                               for v in cuts.get(edge, ()))
            if mandatory:
                breaks = [0.]
                for v in mandatory:
                    if v-breaks[-1] > 1.e-12:
                        breaks.append(v)
                params = _levels(axis, demand, [*breaks, 1.], budget)
                if params is None:
                    return {}
        for edge, reverse in orientation.items():
            stations[edge] = tuple(map(float, 1.-params[::-1] if reverse else params))

    return stations
