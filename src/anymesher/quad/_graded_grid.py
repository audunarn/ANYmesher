"""Coordinate graded stations on connected surface charts."""
from collections import defaultdict
from math import ceil

import numpy as np
from anygeometry.curves import Arc, Straight
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc

from .._stage_cancellation import check_stage
from ..quality import ASPECT_RATIO_LIMIT
from .domain import ConicalQuadDomain, CylindricalQuadDomain, ParametricQuadDomain, PlanarQuadDomain


def graded_grid(geometry, domains, hard, field, fixed, budget, check, *, growth_limit=1.5):
    """Return optional station chains for a compatible set of hard faces.

    Couple one chart axis at a time by shared source edge. In particular
    a shared generator propagates axial levels, never angular coordinates
    across a periodic seam. Incompatible frames keep the adaptive route.
    """
    request_field = field
    strips, lattices = {}, {}
    remaining = {d.face_id: d for d in domains}
    owners = defaultdict(list)
    for d in domains:
        for loop in (d.edge_uses, *d.hole_edge_uses):
            for edge, _ in loop:
                owners[edge].append(d.face_id)
    result = {}
    while remaining:
        pending = [next(iter(remaining))]
        component = []
        eligible = True
        while pending:
            face = pending.pop()
            if face not in remaining:
                continue
            d = remaining.pop(face)
            component.append(d)
            if face not in hard:
                eligible = False
            for loop in (d.edge_uses, *d.hole_edge_uses):
                for edge, _ in loop:
                    if edge in fixed:
                        eligible = False
                    pending.extend(owners.pop(edge, ()))
        if not eligible:
            continue
        holes = any(d.hole_edge_uses for d in component)
        composite = len(component) > 1 and any(len(d.edge_uses) > 4 for d in component)
        # A beam's independent target never sizes the shell. Resolve plate
        # targets per component and coordinate only shared chart axes.
        field = request_field
        mixed_sizes = False
        if field.has_entity_sizes:
            sizes = {field.face_target(d.face_id) for d in component}
            mixed_sizes = len(sizes) > 1
            if not mixed_sizes:
                field = field.face_view(component[0].face_id)
        cylinders = all(type(d) is CylindricalQuadDomain for d in component)
        # Oblique rims and branch cuts are not rectangles in developed UV.
        # Their own strip and cut planners coordinate shared directions.
        cut = cylinders and any(
            isinstance(geometry.edges[e].curve, (EllipticArc, CylinderIntersectionCurve))
            for d in component for loop in (d.edge_uses, *d.hole_edge_uses) for e, _ in loop
        )
        if not cylinders or (mixed_sizes and not cut):
            # Different physical spans on opposite sides need coordinated
            # station counts even with constant sizing and no inner loops.
            chart_types = (ConicalQuadDomain, ParametricQuadDomain, CylindricalQuadDomain)
            # A planar neighbor may complete a curved grid. Keep standalone
            # planar components on the existing planar construction path.
            if (any(type(d) in chart_types for d in component)
                    and all(type(d) in (*chart_types, PlanarQuadDomain) for d in component)):
                from ._surface_grid import surface_grid
                stations, grids = surface_grid(geometry, component, field, budget, check, growth_limit=growth_limit)
                result.update(stations)
                lattices.update(grids)
            continue
        stations, grids = {}, {}
        if cut:
            if holes or any(len(d.edge_uses) != 4 for d in component):
                from ._cut_grid import cut_grid
                stations, grids = cut_grid(geometry, component, field, budget, check)
                if holes and not stations:
                    from ._annular_grid import annular_grid
                    stations, grids = annular_grid(
                        geometry, component, field, budget, check, growth_limit=growth_limit)
            else:
                from ._strip_grid import strip_grid
                stations = strip_grid(geometry, component, field, budget, check)
        elif not field.is_uniform and field.zones:
            orthogonal = _component(geometry, component, field, budget, check)
            if orthogonal:
                result.update(orthogonal)
                continue
        if composite and not stations:
            from ._surface_grid import surface_grid
            fitted, grids = surface_grid(geometry, component, field, budget, check, growth_limit=growth_limit)
            if fitted:
                result.update(fitted)
                lattices.update(grids)
                continue
        if holes and not stations:
            from ._local_trim_grid import local_trim_grid
            stations, grids = local_trim_grid(geometry, component, field, budget, check)
        strips.update(stations)
        lattices.update(grids)
    return result, strips, lattices


def _component(geometry, domains, field, budget, check):
    step = min(field.target_size, *(zone.size for zone in field.zones)) / 2
    groups = defaultdict(list)
    profiles = {}
    for d in domains:
        check_stage(check, "quad-first:graded-grid")
        bounds = np.asarray(d.outer_chart)
        lo, hi = bounds.min(axis=0), bounds.max(axis=0)
        tol = 128 * np.finfo(float).eps * max(1., *abs(lo), *abs(hi))
        counts = [1 + ceil(span/step) for span in hi-lo]
        if counts[0]*counts[1] > budget or min(counts) < 2:
            return {}
        axes = [np.linspace(a, b, n) for a, b, n in zip(lo, hi, counts)]
        sizes = np.empty(counts)
        block = max(1, 4096 // counts[1])
        for start in range(0, counts[0], block):
            check_stage(check, "quad-first:graded-grid")
            rows = sizes[start:start+block]
            grid = np.stack(np.meshgrid(axes[0][start:start+block], axes[1],
                                        indexing="ij"), axis=-1)
            xyz = d.chart.evaluate(grid.reshape(-1, 2))
            rows[:] = field.size_at(xyz).reshape(rows.shape)
        for k in (0, 1):
            profiles[d.face_id, k] = (axes[k], sizes.min(axis=1-k))
        for ring, uses in zip((d.outer_chart, *d.hole_charts),
                              (d.edge_uses, *d.hole_edge_uses), strict=True):
            for (edge, forward), a, b in zip(uses, ring, ring[1:]+ring[:1], strict=True):
                curve = type(geometry.edges[edge].curve)
                if curve not in (Arc, Straight):
                    return {}
                k = int(curve is Straight)
                if abs(a[1-k]-b[1-k]) > tol or abs(a[k]-b[k]) <= tol:
                    return {}
                ends = (a[k], b[k]) if forward else (b[k], a[k])
                groups[d.face_id, k].append((edge, *ends))

    owners = defaultdict(list)
    for key, spans in groups.items():
        for edge, *_ in spans:
            owners[edge].append(key)
    result = {}
    spacings = {}
    while groups:
        key = next(iter(groups))
        axis, size = profiles[key]
        tol = 128 * np.finfo(float).eps * max(1., *abs(axis[[0, -1]]))
        pending = [key]
        edges = {}
        members = []
        while pending:
            owner = pending.pop()
            if owner not in groups:
                continue
            check_stage(check, "quad-first:graded-grid")
            members.append(owner)
            other, demand = profiles[owner]
            if abs(axis[0]-other[0]) > tol or abs(axis[-1]-other[-1]) > tol:
                return {}
            size = np.minimum(size, np.interp(axis, other, demand))
            for edge, a, b in groups.pop(owner):
                if edge in edges:
                    x, y = edges[edge]
                    if abs(x-a) > tol or abs(y-b) > tol:
                        return {}
                else:
                    edges[edge] = (a, b)
                    pending.extend(owners[edge])
        cuts = []
        for x in sorted(x for pair in edges.values() for x in pair):
            if not cuts or x-cuts[-1] > tol:
                cuts.append(x)
        # Integrate reciprocal physical spacing between mandatory cuts.
        density = 1 / size
        metric = np.r_[0., np.cumsum(np.diff(axis)*(density[1:]+density[:-1])/2)]
        levels = []
        for a, b in zip(cuts, cuts[1:]):
            low, high = np.interp([a, b], axis, metric)
            count = max(1, ceil(high-low-1.e-12))
            if len(levels) + count >= budget:
                return {}
            levels.extend([a, *np.interp(np.linspace(low, high, count+1)[1:-1], metric, axis)])
        levels = np.asarray([*levels, cuts[-1]])
        gaps = np.diff(levels)
        for member in members:
            spacings[member] = gaps
        for edge, (a, b) in edges.items():
            low, high = sorted((a, b))
            inner = levels[np.searchsorted(levels, low+tol):np.searchsorted(levels, high-tol)]
            if a > b:
                inner = inner[::-1]
            result[edge] = (0., *map(float, (inner-a)/(b-a)), 1.)
    # Mandatory trim levels may create slivers. Decline the entire proposal
    # before fixing any chain if even one sector cannot use this tensor.
    for d in domains:
        arc, axial = (spacings[d.face_id, k] for k in (0, 1))
        if (len(arc)+1)*(len(axial)+1) > budget:
            return {}
        radius = geometry.faces[d.face_id].surface.radius
        if arc.max() >= np.pi*radius:
            return {}
        chord = 2*radius*np.sin(arc/(2*radius))
        if max(arc.max()/axial.min(), axial.max()/chord.min()) > ASPECT_RATIO_LIMIT:
            return {}
    return result


class SharedGridUnavailable(Exception):
    """No common tensor was proposed. Keep normal per-policy dispatch."""


def triangulate_grid(state, check):
    """Split a detached chart grid along the better minimum-angle diagonal."""
    from .quality_gate import corner_metrics
    from .state import QuadMeshState

    cells = {}
    for index, body in enumerate(state.cells.values()):
        if index % 128 == 0:
            check_stage(check, "quad-first:triangle-grid")
        if len(body) != 4:
            raise SharedGridUnavailable
        a, b, c, d = body
        choices = (((a, b, c), (a, c, d)), ((a, b, d), (b, c, d)))

        def minimum(pair):
            return min(corner_metrics([state.position(n) for n in tri])[0] for tri in pair)

        for triangle in max(choices, key=minimum):
            cells[len(cells)] = triangle
    return QuadMeshState(state.nodes, cells, initial_front=(),
                         protected_nodes=state.protected_nodes,
                         protected_edges=state.protected_edges)
