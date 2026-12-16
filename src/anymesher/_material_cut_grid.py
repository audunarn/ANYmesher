"""Coordinate orthogonal trim stations before owner sampling and registry allocation."""
import numpy as np

from ._parametric_tensor import ParametricTensorUnsupported, _CELL_BUDGET
from ._stage_cancellation import check_stage


def _plane_coordinates(model, face, *, outer_only=False):
    """Resolve two exact rim directions, independent of the support UV basis."""
    from anygeometry.planar_exact import ExactPlane

    plane = ExactPlane.from_plane(face.surface)
    pairs = {}
    directions = []
    for loop in ((face.loop,) if outer_only else (face.loop, *face.holes)):
        for use in loop:
            edge = model.edges[use.edge]
            a, b = (plane.uv(model.vertex_position(v)) for v in (edge.start, edge.end))
            delta = (b[0]-a[0], b[1]-a[1])
            if not any(delta):
                return None
            if all(_det(direction, delta) for direction in directions):
                if len(directions) == 2:
                    return None
                directions.append(delta)
            pairs[use.edge] = (a, b)
    if len(directions) != 2:
        return None
    frame = None
    if any(x and y for x, y in directions):
        origin = pairs[face.loop[0].edge][0]
        u, v = directions
        if _det(u, v) < 0:
            v = (-v[0], -v[1])
        scale = _det(u, v)

        def local(point):
            offset = (point[0]-origin[0], point[1]-origin[1])
            return (_det(offset, v)/scale, _det(u, offset)/scale)

        frame = (np.asarray(origin, dtype=float), np.asarray((u, v), dtype=float))
        if not np.isfinite(frame[1]).all() or not np.linalg.det(frame[1]) > 0.:
            return None
        pairs = {edge: (local(a), local(b)) for edge, (a, b) in pairs.items()}
    edges = {}
    for edge, pair in pairs.items():
        ends = np.asarray(pair, dtype=float)
        if not np.isfinite(ends).all() or np.count_nonzero(ends[1]-ends[0]) != 1:
            return None
        edges[edge] = ends
    return edges, frame


def _det(a, b):
    return a[0]*b[1]-a[1]*b[0]


def _edges(binding, *, graded=False, outer_only=False):
    layout = edge_layout(binding, graded=graded, outer_only=outer_only)
    return layout[0] if layout else None


def edge_layout(binding, *, graded=False, outer_only=False):
    from anygeometry.nurbs import CurveOnSurface, NurbsSurface
    from ._material_region_binding import straight_material_plane

    model = binding.geometry
    face_id = binding.representative
    face = model.faces[face_id]
    region = binding.region
    if region.interior_constraints or len(region.boundaries) != len(face.holes)+1:
        return None
    boundaries = region.boundaries[:1] if outer_only else region.boundaries
    if straight_material_plane(model, face_id):
        layout = _plane_coordinates(model, face, outer_only=outer_only)
        if layout and set(layout[0]) == {p.source_edge for loop in boundaries for p in loop}:
            return layout
        return None
    if not isinstance(face.surface, NurbsSurface) or (not face.holes and not graded):
        return None
    edges = {}
    for loop in ((face.loop,) if outer_only else (face.loop, *face.holes)):
        for use in loop:
            edge = model.edges[use.edge]
            curve = edge.curve
            if not isinstance(curve, CurveOnSurface) or curve.support != face.surface:
                return None
            pc = curve.pcurve
            if (pc.degree != 1 or len(pc.controls) != 2 or
                    (pc.weights is not None and pc.weights[0] != pc.weights[1])):
                return None
            ends = np.asarray(model.face_boundary_uv(face_id, use.edge, np.array([0., 1.])))
            if ends.shape != (2, 2) or np.count_nonzero(ends[1]-ends[0]) != 1:
                return None
            edges[use.edge] = ends
    if set(edges) != {p.source_edge for loop in boundaries for p in loop}:
        return None
    return edges, None


def cut_parameters(binding, field, check, gradation, *, charts=None):
    """Integrate physical demand separately between mandatory trim levels."""
    layout = edge_layout(binding, graded=not field.is_uniform)
    if not layout:
        return {}
    edges, frame = layout
    return _stations(binding, edges, field, check, gradation, charts=charts, frame=frame)


def _chart_data(binding, edges, field, check, frame):
    from .quad._surface_grid import _profiles

    check_stage(check, "NURBS opening station layout")
    support = binding.geometry.faces[binding.representative].surface

    uv = np.vstack(list(edges.values()))
    origin, extent = uv.min(axis=0), np.ptp(uv, axis=0)
    if np.any(extent <= 0.):
        return None
    from anygeometry import Plane
    if type(support) is Plane:
        # _profiles samples the unit square. Literal planes have unrestricted UV.
        axes = np.stack((support.u_vector, support.v_vector))

        class PlaneChart:
            def evaluate(self, params):
                uv = origin + extent*params
                if frame is not None:
                    uv = frame[0] + uv @ frame[1]
                return support.origin + uv @ axes

        profiles = _profiles(PlaneChart(), np.zeros(2), np.ones(2), field, _CELL_BUDGET, check)
    else:
        class Chart:
            evaluate = staticmethod(support.evaluate_many)

        profiles = _profiles(Chart(), origin, extent, field, _CELL_BUDGET, check)
    if profiles is None:
        return None
    return uv, origin, extent, profiles


def _stations(binding, edges, field, check, gradation, *, charts=None, frame=None):
    # The shared solve unions axis demands after each material owner has
    # evaluated its own metric, including any finer spatial zones.
    data = _chart_data(binding, edges, field.face_view(binding.representative), check, frame)
    if data is None:
        return {}
    uv, origin, extent, profiles = data
    for _ in range(8):
        check_stage(check, "NURBS opening station balance")
        proposals = _layout(edges, uv, origin, extent, profiles)
        if not proposals:
            return {}
        if _balanced(binding.geometry, edges, proposals, profiles, origin, extent, gradation):
            if charts is not None:
                charts[binding.representative] = (edges, *data)
            return proposals
    return {}


def _balanced(model, edges, proposals, profiles, origin, extent, gradation):
    """Spread excess demand from short physical chords onto incident axes."""
    from itertools import combinations

    corners = {}
    updates = []
    for edge, params in proposals.items():
        a, b = edges[edge]
        k = int(np.argmax(abs(b-a)))
        levels = (a[k]+params*(b[k]-a[k])-origin[k])/extent[k]
        lengths = np.linalg.norm(np.diff(model.sample_edge(edge, params), axis=0), axis=1)
        if not np.all(lengths > 0.):
            return False
        intervals = list(zip(lengths, [k]*len(lengths), levels[:-1], levels[1:]))
        corners.setdefault(model.edges[edge].start, []).append(intervals[0])
        corners.setdefault(model.edges[edge].end, []).append(intervals[-1])
        updates.extend(zip(intervals, intervals[1:]))
    for incident in corners.values():
        updates.extend(combinations(incident, 2))
    # Limit the change in the requested interval size along each axis.
    # Split the available growth between the corner and its transition.
    slope = np.sqrt(gradation)-1.
    demands = [np.zeros_like(profile) for profile in profiles]
    balanced = True
    for first, second in updates:
        long, short = sorted((first, second), reverse=True)
        if long[0] <= gradation*short[0]:
            continue
        balanced = False
        length, k, a, b = long
        required = length/(short[0]*np.sqrt(gradation)*abs(b-a))
        n = len(demands[k])-1
        for point in (a, b):
            index = min(n, max(0, round(point*n)))
            demands[k][index] = max(required, demands[k][index])
    if not balanced:
        for profile, demand in zip(profiles, demands):
            spacing = 1./np.maximum(profile, demand)
            step = slope/(len(profile)-1)
            for direction in (spacing, spacing[::-1]):
                for i in range(1, len(direction)):
                    direction[i] = min(direction[i], direction[i-1]+step)
            np.maximum(profile, 1./spacing, out=profile)
    return balanced


def _span_links(charts):
    """Use native edge direction to link two normalized chart intervals."""
    from collections import defaultdict

    incidence = {}
    links = defaultdict(list)
    partial = False
    for face, (edges, _, origin, extent, _) in charts.items():
        for edge, (a, b) in edges.items():
            k = int(np.argmax(abs(b-a)))
            key = (face, k)
            start, end = (np.array([a[k], b[k]])-origin[k])/extent[k]
            if edge not in incidence:
                incidence[edge] = key, start, end
                continue
            other, left, right = incidence[edge]
            links[key].append((other, start, end, left, right))
            links[other].append((key, left, right, start, end))
            if abs(end-start) != 1. or abs(right-left) != 1.:
                partial = True
    return links, partial


def _interval_layout(charts, links, axes, check):
    """Fit density on the common portions without spreading it over a whole flange."""
    from .quad._interval_grid import interval_axes

    profiles, cuts = {}, {}
    for face, k in links:
        _, uv, origin, extent, density = charts[face]
        profiles[face, k] = [density[k]]
        cuts[face, k] = (np.unique(uv[:, k])-origin[k])/extent[k]
    pieces = interval_axes(links, profiles, cuts, _CELL_BUDGET, check)
    if not pieces:
        return False
    for (face, k), values in pieces.items():
        levels = np.asarray(values)
        # Partition lookup may treat nearby propagated cuts as coincident.
        # A literal authored station must still be present on its own chart.
        indices = np.searchsorted(levels, cuts[face, k])
        if (np.any(indices >= len(levels)) or np.any(np.diff(levels) <= 0.)
                or not np.array_equal(levels[indices], cuts[face, k])):
            return False
        axes[face][k] = levels, False
    return True


def _axis_groups(links):
    """Track relative chart orientation through a whole-span component."""
    graph = {key: [(other, (a < b) != (c < d)) for other, a, b, c, d in neighbors]
             for key, neighbors in links.items()}
    seen = set()
    for root in sorted(graph):
        if root in seen:
            continue
        orientation = {root: False}
        stack = [root]
        consistent = True
        while stack:
            node = stack.pop()
            for other, flip in graph[node]:
                reverse = orientation[node] != flip
                if other not in orientation:
                    orientation[other] = reverse
                    stack.append(other)
                elif orientation[other] != reverse:
                    consistent = False
        seen.update(orientation)
        if consistent:
            yield orientation


def _shared_levels(charts, group):
    """Integrate the upper envelope of demand between all mandatory trim cuts."""
    from .quad._cut_grid import _levels

    knots, cuts, densities = [], [], []
    for (face, k), reverse in group.items():
        _, uv, origin, extent, profiles = charts[face]
        required = (np.unique(uv[:, k])-origin[k])/extent[k]
        cuts.append(1.-required if reverse else required)
        densities.append(profiles[k][::-1] if reverse else profiles[k])
        knots.append(np.linspace(0., 1., len(profiles[k])))
    axis = np.unique(np.concatenate(knots))
    if len(axis) > _CELL_BUDGET:
        return None
    demand = np.zeros_like(axis)
    for grid, profile in zip(knots, densities):
        np.maximum(demand, np.interp(axis, grid, profile), out=demand)
    return _levels(axis, demand, np.unique(np.concatenate(cuts)), _CELL_BUDGET)


def extend_cut_charts(bindings, charts, field, check, gradation):
    """Introduce grid proposals only along seams reachable from fitted trims."""
    from collections import defaultdict

    if not charts:
        return
    neighbors = defaultdict(list)
    for binding in bindings:
        face = binding.representative
        if face in charts or len(binding.region.boundaries) != 1:
            continue
        for path in binding.region.boundaries[0]:
            neighbors[path.source_edge].append(binding)
    pending = list(charts)
    seen = set(charts)
    while pending:
        source = pending.pop()
        for edge in charts[source][0]:
            for binding in neighbors.pop(edge, ()):
                face = binding.representative
                if face in seen:
                    continue
                seen.add(face)
                check_stage(check, "material seam grid extension")
                layout = edge_layout(binding, graded=True)
                if layout is None:
                    continue
                edges, frame = layout
                # Save data for the common solve. Only a complete balanced
                # component may replace the neighbor's original proposal.
                if _stations(binding, edges, field, check, gradation, charts=charts, frame=frame):
                    pending.append(face)


def share_triangle_rims(bindings, layouts, triangles):
    """Use a fitted edge proposal on both incident faces, without gridding triangles."""
    if not triangles or not layouts:
        return
    shared = {}
    for layout in layouts.values():
        for edge, params in layout.items():
            prior = shared.setdefault(edge, params)
            if prior is not None and not np.array_equal(prior, params):
                shared[edge] = None
    for binding in bindings:
        face = binding.representative
        if face in triangles and face not in layouts:
            rim = {p.source_edge: shared[p.source_edge] for loop in binding.region.boundaries
                   for p in loop if shared.get(p.source_edge) is not None}
            if rim:
                layouts[face] = rim


def coordinate_grids(model, charts, layouts, check, gradation, *, rings, plans):
    """Balance connected components independently, before owner sampling."""
    if len(charts) < 2 and not rings:
        return
    owners = {}
    for face, (edges, *_) in charts.items():
        for edge in edges:
            owners.setdefault(edge, set()).add(face)
    seen = set()
    for root in sorted(charts):
        if root in seen:
            continue
        component = {}
        stack = [root]
        while stack:
            face = stack.pop()
            if face in seen:
                continue
            seen.add(face)
            component[face] = charts[face]
            for edge in charts[face][0]:
                stack.extend(owners.pop(edge, ()))
        _fit_grids(model, component, layouts, check, gradation, rings, plans)


def _fit_grids(model, component, layouts, check, gradation, rings, plans):
    from ._material_rings import ring_parameters

    faces = sorted(component.keys() & rings.keys())
    for attempt in range(3 if faces else 1):
        trial, fitted = {}, {}
        if len(component) > 1:
            _coordinate_component(model, component, trial, check, gradation)
            if attempt and not trial:
                return
        # A failed ring must not leave a different set of stations on
        # its neighbors. Publish the complete proposal in one step.
        for face in faces:
            data = rings[face]
            edges, uv, origin, extent, profiles = component[face]
            stations = trial.get(face, data.stations)
            if attempt and face not in trial:
                stations = _layout(edges, uv, origin, extent, profiles)
                if not stations or not _balanced(model, edges, stations, profiles, origin, extent, gradation):
                    return
            result = ring_parameters(data, edges, stations, check)
            if result is None:
                if attempt == 2:
                    return
                check_stage(check, "material ring station refinement")
                # An odd perimeter-side count can miss the centerline at
                # a sharp tip. Try the next even count on each failed axis.
                # Shared intervals and mandatory splits still take precedence.
                refined = []
                for density, side in zip(profiles, data.sides[:2], strict=True):
                    count = sum(len(stations[edge])-1 for _, _, edge, _ in side)
                    integral = np.mean((density[1:]+density[:-1])*.5)
                    if not np.isfinite(integral) or integral <= 0.:
                        return
                    target = count + (2-count%2)
                    refined.append(density*max(1., (target-.5)/integral))
                component[face] = edges, uv, origin, extent, refined
                break
            trial[face], fitted[face] = result
        else:
            layouts.update(trial)
            plans.update(fitted)
            return


def _coordinate_component(model, charts, layouts, check, gradation):
    links, partial = _span_links(charts)
    groups = [] if partial else list(_axis_groups(links))
    coupled = {face for face, _ in links}
    if not partial and sum(map(len, groups)) != len(links):
        return
    if not coupled:
        return
    for _ in range(8):
        check_stage(check, "shared plate station balance")
        axes = {face: {} for face in coupled}
        if partial and not _interval_layout(charts, links, axes, check):
            return
        for group in groups:
            levels = _shared_levels(charts, group)
            if levels is None:
                return
            for (face, k), reverse in group.items():
                axes[face][k] = levels, reverse
        trial, canonical = {}, {}
        balanced = True
        for face in sorted(coupled):
            edges, uv, origin, extent, profiles = charts[face]
            proposed = _layout(edges, uv, origin, extent, profiles, axes[face])
            if not proposed:
                return
            # A complete side uses its group's normalized axis directly.
            # Never merge distinct stations by coordinate proximity.
            for edge, (a, b) in edges.items():
                k = int(np.argmax(abs(b-a)))
                params = proposed[edge]
                if (k in axes[face] and min(a[k], b[k]) == origin[k]
                        and abs(b[k]-a[k]) == extent[k]):
                    levels, reverse = axes[face][k]
                    params = 1.-levels[::-1] if reverse != (b[k] < a[k]) else levels
                    if len(params) != len(proposed[edge]) or np.any(np.diff(params) <= 0.):
                        return
                common = canonical.setdefault(edge, params)
                if not np.array_equal(common, params):
                    # Subinterval normalization in different frames need not
                    # round identically. Correspondence is by edge and ordinal.
                    # Check each row in chart units before sharing one sequence.
                    if not partial or len(common) != len(params):
                        return
                    error = np.abs(common-params)
                    if (np.any(error*abs(b[k]-a[k]) > 16*np.finfo(float).eps*extent[k])
                            or np.any(2*np.maximum(error[:-1], error[1:]) >= np.diff(params))):
                        return
                proposed[edge] = common
            trial[face] = proposed
            if not _balanced(model, edges, proposed, profiles, origin, extent, gradation):
                balanced = False
        if balanced:
            layouts.update(trial)
            return


def _layout(edges, uv, origin, extent, profiles, shared=None):
    from .quad._cut_grid import _levels

    axes = []
    for k, density in enumerate(profiles):
        mandatory = np.unique(uv[:, k])
        cuts = (mandatory-origin[k])/extent[k]
        if shared and k in shared:
            canonical, reverse = shared[k]
            if reverse:
                indices = len(canonical)-1-np.searchsorted(canonical, 1.-cuts)
                levels = 1.-canonical[::-1]
            else:
                levels = canonical
                indices = np.searchsorted(levels, cuts)
        else:
            levels = _levels(np.linspace(0., 1., len(density)), density, cuts, _CELL_BUDGET)
            if levels is None:
                return {}
            indices = np.searchsorted(levels, cuts)
        # Preserve exact authored corners after normalization.
        if np.any(np.diff(indices) <= 0):
            return {}
        values = origin[k]+extent[k]*levels
        values[indices] = mandatory
        if np.any(np.diff(values) <= 0.):
            return {}
        axes.append(values)
    if len(axes[0])*len(axes[1]) > _CELL_BUDGET:
        return {}
    proposals = {}
    for edge, (a, b) in edges.items():
        k = int(np.argmax(abs(b-a)))
        axis = axes[k]
        lo, hi = np.searchsorted(axis, sorted((a[k], b[k])))
        levels = axis[lo:hi+1]
        if b[k] < a[k]:
            levels = levels[::-1]
        params = (levels-a[k])/(b[k]-a[k])
        if len(params) < 2 or np.any(np.diff(params) <= 0.):
            return {}
        proposals[edge] = params
    return proposals


def check_plane_junction(core, protected, chains, junctions, *, inverse=None, support=None):
    """Require the literal shared chain and a normal quad row along every segment."""
    from .surface_mesh import _boundary_alignment

    rows = {node: row for row, node in protected.items()}
    segments = []
    for edge in sorted(junctions):
        chain = chains.get(edge, ())
        if len(chain) < 2 or any(node not in rows for node in chain):
            raise ParametricTensorUnsupported("missing shared plate boundary rows")
        segments.extend((rows[a], rows[b]) for a, b in zip(chain, chain[1:]))
    points = core.node_coordinates[:, :2]
    if support is not None:
        # The analytic chart uses a diagonal preconditioner, not the full
        # physical metric. Restore physical angles for the normal-row check.
        axes = np.stack((support.u_vector, support.v_vector))
        points = (points @ inverse) @ np.linalg.cholesky(axes @ axes.T)
    alignment = _boundary_alignment(core, points, segments)
    if (alignment["quad_edge_count"] != len(segments)
            or not np.isfinite(alignment["maximum_normal_error_degrees"])
            or alignment["maximum_normal_error_degrees"] > np.degrees(np.sqrt(8*np.finfo(float).eps))):
        raise ParametricTensorUnsupported("shared plate boundary lacks normal quadrilateral rows")
    return alignment


def cut_core(outer, holes, inverse, protected, check, *, plan=None, chains=None, frame=None):
    """Match actual owner rows in UV, retaining the original chart points."""
    from .core import MeshCore
    from ._row_provenance import OutputRowProvenance
    from .quad._chart_grid import chart_grid

    rings = [np.asarray(ring)[:, :2] for ring in (outer, *holes)]
    count = sum(map(len, rings))
    if set(protected) != set(range(count)) or len(set(protected.values())) != count:
        raise ParametricTensorUnsupported("opening grid needs a distinct source for every boundary row")
    uv = [ring @ inverse for ring in rings]
    if frame is not None:
        to_grid = np.linalg.inv(frame[1])
        uv = [(ring-frame[0]) @ to_grid for ring in uv]
    if plan is None:
        candidate = chart_grid(uv[0], uv[1:], check, _CELL_BUDGET, aligned=True)
    else:
        candidate = plan.seed(uv, protected, chains, check)
    if candidate is None:
        raise ParametricTensorUnsupported("opening grid does not match owner stations")
    coverage, state = candidate
    if not np.array_equal(coverage.points[:count], np.vstack(uv)):
        raise ParametricTensorUnsupported("opening grid changed boundary rows")
    points = np.zeros((len(coverage.points), 3))
    points[:count, :2] = np.vstack(rings)
    interior = coverage.points[count:]
    if frame is not None:
        interior = frame[0] + interior @ frame[1]
    points[count:, :2] = interior @ np.linalg.inv(inverse)
    cells = np.asarray(list(state.cells.values()), dtype=np.int64)
    core = MeshCore(points, quadrilaterals=cells)
    pairs = tuple(sorted((node, row) for row, node in protected.items()))
    record = OutputRowProvenance(tuple(protected[i] for i in range(count)) +
                                 (None,)*(len(points)-count), pairs)
    record.validate(core)
    core._output_row_provenance = record
    return core


def split_material_grid(core, xyz, check):
    """Maximize the minimum physical angle while preserving owner row IDs."""
    from .core import MeshCore

    cells = core.quad_connectivity
    triangles = np.empty((len(cells), 2, 3), dtype=np.int64)
    for start in range(0, len(cells), 512):
        check_stage(check, "material grid triangle diagonals")
        block = cells[start:start+512]
        choices = block[:, [[[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]]]]
        points = xyz[choices]
        sides = np.roll(points, -1, axis=-2)-points
        lengths = np.linalg.norm(sides, axis=-1)
        if not np.isfinite(lengths).all() or np.any(lengths <= 0.):
            raise ParametricTensorUnsupported("invalid material triangle side")
        unit = sides/lengths[..., None]
        cosine = -np.sum(unit*np.roll(unit, 1, axis=-2), axis=-1)
        # The largest cosine is the smallest angle. Ties keep diagonal 0-2.
        best = np.argmin(cosine.max(axis=(2, 3)), axis=1)
        triangles[start:start+len(block)] = choices[np.arange(len(block)), best]
    split = MeshCore(core.node_coordinates, triangles.reshape(-1, 3))
    provenance = core._output_row_provenance
    provenance.validate(split)
    split._output_row_provenance = provenance
    return split
