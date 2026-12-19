"""Physical sizing on coordinate-aligned material loops in owner UV charts."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .._stage_cancellation import check_stage
from ..quality import ASPECT_RATIO_LIMIT
from .._cylindrical_chart import CylindricalMetricChart
from ._chart_grid import physical_quads_ok
from ._polygon_chart import MAX_PANEL_EDGES, PolygonChart, logical_outline, needs_fitted_rows
from ._strip_grid import coordinated_axes, propagate_spacing
from .domain import ConicalQuadDomain, ParametricQuadDomain, PlanarQuadDomain
from .quality_gate import quad_violation


@dataclass(frozen=True)
class SurfaceGrid:
    chart: np.ndarray
    loops: tuple

    def matches(self, rings):
        """Only published station rows may supply the actual boundary."""
        tol = 1.e-10*max(1., np.max(abs(self.chart)))
        return len(rings) == len(self.loops) and all(
            len(ring) == len(loop) and np.allclose(
                ring, self.chart[loop[:, 1], loop[:, 0]], atol=tol, rtol=0.)
            for ring, loop in zip(rings, self.loops))


class _PlaneGridChart:
    """Affine coordinates in an existing planar domain's physical frame."""

    def __init__(self, domain):
        self.domain = domain
        self.axes = np.array((domain.x_hat, domain.y_hat))
        ring = np.asarray(domain.outer_chart)
        # The planar x direction follows the first boundary side. Remove
        # shear along its next independent side before taking the box.
        other = ring[np.argmax(np.abs(ring[:, 1]))]
        self.shear = 0.
        for dx, dy in np.roll(ring, -1, axis=0)-ring:
            if abs(dy) > 1.e-10*abs(other[1]):
                self.shear = dx/dy
                break
        points = self._unshear(ring)
        self.lo = points.min(0)
        self.span = np.ptp(points, axis=0)

    def _unshear(self, points):
        x, y = np.asarray(points).T
        return np.column_stack((x-self.shear*y, y))

    def parameters(self, points):
        return (self._unshear(points)-self.lo)/self.span

    def to_chart(self, uv):
        xy = self.lo + uv*self.span
        xy[..., 0] += self.shear*xy[..., 1]
        return xy

    def evaluate(self, uv):
        return self.domain.origin + self.to_chart(uv) @ self.axes


def _frame(domain):
    metric_chart = not isinstance(domain, ParametricQuadDomain)
    rings = []
    for loop in (domain.outer_chart, *domain.hole_charts):
        uv = (domain.chart.to_parameters(loop) if metric_chart else
              np.asarray(loop) @ np.asarray(domain.inverse_transform).T)
        if np.any(uv < -1.e-10) or np.any(uv > 1.+1.e-10):
            return None
        rings.append(np.clip(uv, 0., 1.))
    origin, extent = rings[0].min(0), np.ptp(rings[0], axis=0)
    if min(extent) <= 1.e-12:
        return None
    # Orient the logical cells like the actual developed chart. Increasing
    # UV on a widening cone can have negative orientation in the sector.
    u, v = rings[0].T
    if u @ np.roll(v, -1) < v @ np.roll(u, -1):
        origin[0] += extent[0]
        extent[0] *= -1
    rings = [(r-origin)/extent for r in rings]
    return origin, extent, rings


def _evaluate(chart, uv, check):
    rows = uv.reshape(-1, 2)
    xyz = np.empty((len(rows), 3))
    for start in range(0, len(rows), 4096):
        check_stage(check, "quad-first:surface-sizing")
        block = slice(start, start+4096)
        params = np.clip(rows[block], 0., 1.)
        if isinstance(chart, CylindricalMetricChart):
            params = chart.to_chart(params)
        xyz[block] = chart.evaluate(params)
    return xyz.reshape((*uv.shape[:-1], 3))


def _profiles(chart, origin, extent, field, budget, check, transitions=()):
    # Estimate maximum physical spans before allocating the metric samples.
    step = min([field.target_size, *(zone.size for zone in field.zones)])
    for _, _, target in transitions:
        step = min(step, target)
    probe = np.linspace(0., 1., 9)
    coarse = origin+extent*np.stack(np.meshgrid(probe, probe), axis=2)
    samples = _evaluate(chart, coarse, check)
    counts = []
    for axis in (1, 0):
        lengths = np.linalg.norm(np.diff(samples, axis=axis), axis=2)
        span = lengths.sum(axis=axis).max()
        counts.append(max(3, 1+int(np.ceil(2*span/step))))
    if counts[0]*counts[1] > budget:
        return None
    axes = [np.linspace(0., 1., n) for n in counts]
    uv = origin+extent*np.stack(np.meshgrid(*axes), axis=2)
    xyz = _evaluate(chart, uv, check)
    size = field.size_at(xyz.reshape(-1, 3)).reshape(xyz.shape[:2])
    profiles = []
    for k, axis in enumerate(axes):
        speed = np.linalg.norm(np.gradient(xyz, axis, axis=1-k), axis=2)
        demand = (speed/size).max(axis=k)
        limits = [(t, h) for direction, t, h in transitions if k == direction]
        if limits:
            check_stage(check, "quad-first:surface-transition")
            # Integrate the longest transverse path in physical units.
            # Keep the shared tangential profile independent of this
            # transition, including on an axis-swapped neighboring patch.
            span = speed.max(axis=k)
            length = np.r_[0., np.cumsum(np.diff(axis)*(span[1:]+span[:-1])/2)]
            for t, h in limits:
                distance = np.abs(length-np.interp(t, axis, length))
                demand = np.maximum(demand, span/(h+np.log(1.5)*distance))
        profiles.append(demand)
    return profiles


def _request_spacing(face, cells, widths, refine, budget):
    """Estimate minimum station density from the limiting physical sides.

    At density d, each proposed logical interval spans at most 1/d.
    For a side of length L over width h, estimate the density needed for
    length <= aspect_limit * shortest. A floor preserves already fine
    intervals. The lifted result must still pass the exact same checks.
    """
    lengths = np.linalg.norm(np.roll(cells, -1, axis=1)-cells, axis=2)
    limit = ASPECT_RATIO_LIMIT * lengths.min(1)
    if not np.isfinite(lengths).all() or np.any(limit <= 0.):
        return False
    slender = lengths.max(1) > limit
    for k in (0, 1):
        longest = lengths[:, k::2].max(1)
        bad = longest > limit
        key = face, k
        floor, warp = refine.get(key, (0., False))
        if bad.any():
            needed = np.max((longest[bad] / limit[bad]) / widths[k][bad])
            if not np.isfinite(needed) or needed >= budget:
                return False
            refine[key] = max(floor, float(needed)), warp
        elif not slender.any():
            refine[key] = floor, True
    return True


def _layout(geometry, domain, frame, axes, chart, stations, budget, check, *, refine=None,
            polygon=False):
    if len(axes[0])*len(axes[1]) > budget:
        return None
    origin, extent, rings = frame
    uv = origin+extent*np.stack(np.meshgrid(*axes), axis=2)
    if isinstance(chart, PolygonChart):
        xy = chart.to_chart(uv)
        xyz = domain.origin + xy @ chart.axes
    else:
        xyz = _evaluate(chart, uv, check)
        if isinstance(chart, _PlaneGridChart):
            xy = chart.to_chart(uv)
        elif not isinstance(domain, ParametricQuadDomain):
            xy = domain.chart.to_chart(np.clip(uv.reshape(-1, 2), 0., 1.)).reshape(uv.shape)
        else:
            xy = uv @ np.asarray(domain.transform).T
    if polygon:
        from ..structured import MeshQualityPolicy
        policy = MeshQualityPolicy()
    loops = []
    remaining = xy.shape[0]*xy.shape[1]
    crossings = defaultdict(list)
    used = set()
    for ring, uses in zip(rings, (domain.edge_uses, *domain.hole_edge_uses), strict=True):
        vertices = np.column_stack([np.searchsorted((t[:-1]+t[1:])/2, ring[:, k])
                                    for k, t in enumerate(axes)])
        steps = []
        for (edge, forward), a, b in zip(uses, vertices, np.roll(vertices, -1, axis=0), strict=True):
            check_stage(check, "quad-first:surface-stations")
            direction = np.sign(b-a)
            if np.count_nonzero(direction) != 1:
                return None
            k = int(direction[1] != 0)
            remaining -= abs(b[k]-a[k])
            if remaining < 0:
                return None
            ij = a+np.arange(abs(b[k]-a[k])+1)[:, None]*direction
            steps.extend(ij[:-1])
            if not forward:
                ij = ij[::-1]
            values = axes[k][ij[:, k]]
            params = (values-values[0])/(values[-1]-values[0])
            stored = stations.setdefault(edge, tuple(map(float, params)))
            if len(stored) != len(params) or np.max(abs(params-stored)) > 1.e-12:
                return None
            actual = geometry.sample_edge(edge, np.asarray(stored))
            if not np.allclose(actual, xyz[ij[:, 1], ij[:, 0]], rtol=0.,
                               atol=1.e-10*max(1., geometry.edge_length(edge))):
                return None
        loop = np.asarray(steps, dtype=np.int64)
        for (i, j), (_, y) in zip(loop, np.roll(loop, -1, axis=0)):
            if (i, j) in used:
                return None
            used.add((i, j))
            if j != y:
                crossings[min(j, y)].append(i)
        loop.setflags(write=False)
        loops.append(loop)
    # Examine only material spans. The same scan in chart_grid later binds
    # the resident mesh to the literal projected source coordinates.
    failed = False
    for j, cols in crossings.items():
        check_stage(check, "quad-first:surface-quality")
        if len(cols) % 2:
            return None
        cols.sort()
        for left, right in zip(cols[::2], cols[1::2]):
            for start in range(left, right, 256):
                i = np.arange(start, min(start+256, right))[:, None]+[0, 1, 1, 0]
                y = j+np.array([0, 0, 1, 1])
                cells = xyz[y, i]
                if polygon:
                    # Nearly coincident cuts can introduce a narrow strip.
                    # Decline the patch instead of propagating the smallest
                    # interval as a global refinement across all neighbors.
                    if not physical_quads_ok(cells) or any(quad_violation(q, policy) for q in xy[y, i]):
                        return None
                elif not physical_quads_ok(cells):
                    if refine is None:
                        return None
                    widths = (axes[0][i[:, 1]] - axes[0][i[:, 0]],
                              np.full(len(i), axes[1][j+1] - axes[1][j]))
                    if not _request_spacing(domain.face_id, cells, widths, refine, budget):
                        return None
                    # A warp failure already schedules both axes. Further
                    # rows cannot rescue this trial or raise its warp scale.
                    if all(refine.get((domain.face_id, k), (0., False))[1] for k in (0, 1)):
                        return None
                    failed = True
                elif not failed and any(quad_violation(q) for q in xy[y, i]):
                    return None
    if failed:
        return None
    xy.setflags(write=False)
    return SurfaceGrid(xy, tuple(loops))


def _carry_targets(transverse, sizes, frames, charts, check):
    """Estimate the available transition distance between shared parallels."""
    from collections import Counter

    owners = Counter(e for group in transverse.values() for _, e in group)
    links = defaultdict(list)
    for (face, k), group in transverse.items():
        rows = sorted((t, e) for t, e in group if owners[e] > 1)
        if len(rows) < 2:
            continue
        check_stage(check, "quad-first:surface-transition")
        origin, extent, _ = frames[face]
        # Shortest sampled chord across the strip is conservative on
        # curved supports. Only source identity creates a graph link.
        probes = np.linspace(0., 1., 9)
        previous = None
        for t, edge in rows:
            points = np.empty((len(probes), 2))
            points[:, k], points[:, 1-k] = t, probes
            xyz = _evaluate(charts[face], origin+extent*points, check)
            if previous is not None:
                other, start = previous
                cost = np.log(1.5)*np.linalg.norm(xyz-start, axis=1).min()
                links[edge].append((other, cost))
                links[other].append((edge, cost))
            previous = edge, xyz
    if links:
        propagate_spacing(sizes, links, check, "quad-first:surface-transition")


def local_transition(geometry, domains, field, budget, check):
    """Coordinate a connected panel patch without changing unrelated owners."""
    from .domain import CylindricalQuadDomain
    if (not domains or field.beam_sizes
            or any(r.ref.kind != "face" for r in field.overrides)):
        return {}, {}
    # A turn in a uniform panel can introduce a mandatory row on the
    # neighboring panel too. Fit all selected owners or keep ordinary seeds.
    varied = len(domains) > 1 and (
        field.zones or len({field.face_target(d.face_id) for d in domains}) > 1)
    if not varied and not any(needs_fitted_rows(d) for d in domains):
        return {}, {}
    adjacent = defaultdict(set)
    owner = {}
    for d in domains:
        if (type(d) not in (PlanarQuadDomain, CylindricalQuadDomain)
                or d.hole_edge_uses or not 4 <= len(d.edge_uses) <= MAX_PANEL_EDGES
                or (type(d) is CylindricalQuadDomain and len(d.edge_uses) != 4)):
            return {}, {}
        for edge, _ in d.edge_uses:
            other = owner.setdefault(edge, d.face_id)
            adjacent[other].add(d.face_id)
            adjacent[d.face_id].add(other)
    seen = set()
    pending = {domains[0].face_id}
    while pending:
        face = pending.pop()
        seen.add(face)
        pending.update(adjacent[face] - seen)
    if len(seen) != len(domains):
        return {}, {}
    return surface_grid(geometry, domains, field, budget, check, local_patch=True)


def surface_grid(geometry, domains, field, budget, check, *, growth_limit=1.5, local_patch=False):
    """Coordinate whole axes or the intervals incident on a shared edge."""
    frames, charts, ownership = {}, {}, {}
    links, profiles, cuts = defaultdict(list), defaultdict(list), defaultdict(list)
    partial = False
    annular = set()
    # Source ownership is the only adjacency relation. Include every
    # selected owner of a nonmanifold joint, even across chart families.
    transverse = defaultdict(list)
    edge_sizes = {}
    for d in domains:
        f = d.face_id
        if isinstance(d, PlanarQuadDomain):
            from anygeometry.curves import Straight
            if any(not isinstance(geometry.edges[e].curve, Straight)
                   for loop in (d.edge_uses, *d.hole_edge_uses) for e, _ in loop):
                return {}, {}
            chart = charts[f] = _PlaneGridChart(d)
            if not np.isfinite(chart.span).all() or min(chart.span) <= 0.:
                return {}, {}
            rings = [chart.parameters(ring) for ring in (d.outer_chart, *d.hole_charts)]
            if local_patch and np.any((abs(rings[0]-np.roll(rings[0], -1, axis=0)) > 1.e-10).all(axis=1)):
                layout = logical_outline(np.asarray(d.outer_chart))
                if layout is None:
                    return {}, {}
                chart = charts[f] = PolygonChart(d, layout, check)
                rings = [chart.uv]
            frame = np.zeros(2), np.ones(2), rings
        else:
            frame = _frame(d)
            if frame is None:
                return {}, {}
            # A cylinder may use a separate certified support frame.
            charts[f] = d.chart.face_chart if isinstance(d, ConicalQuadDomain) else d.chart
        frames[f] = frame
        origin, extent, rings = frame
        if any(np.any((np.abs(ring-np.roll(ring, -1, axis=0)) > 1.e-10).all(axis=1))
               for ring in rings[1:]):
            annular.add(f)
            rings = rings[:1]
        boundaries = (d.edge_uses,) if f in annular else (d.edge_uses, *d.hole_edge_uses)
        for ring, uses in zip(rings, boundaries, strict=True):
            for (edge, forward), a, b in zip(uses, ring, np.roll(ring, -1, axis=0), strict=True):
                active = abs(b-a) > 1.e-10
                if np.count_nonzero(active) != 1:
                    return {}, {}
                k = int(active[1])
                if field.face_sizes:
                    transverse[f, 1-k].append((float(a[1-k]), edge))
                    target = field.face_target(f)
                    edge_sizes[edge] = min(edge_sizes.get(edge, target), target)
                cuts[f, k].extend(t for t in (a[k], b[k]) if 1.e-12 < t < 1.-1.e-12)
                key = f, k
                start, end = (a[k], b[k]) if forward else (b[k], a[k])
                if edge not in ownership:
                    ownership[edge] = key, start, end
                    continue
                other, left, right = ownership[edge]
                links[key].append((other, start, end, left, right))
                links[other].append((key, left, right, start, end))
                if min(abs(end-start), abs(right-left)) < 1.-1.e-12:
                    partial = True
    if edge_sizes:
        _carry_targets(transverse, edge_sizes, frames, charts, check)
    for d in domains:
        f = d.face_id
        origin, extent, _ = frames[f]
        transitions = {(k, t, edge_sizes[e]) for k in (0, 1)
                       for t, e in transverse.get((f, k), ())
                       if edge_sizes[e] < field.face_target(f)}
        demand = _profiles(charts[f], origin, extent, field.face_view(f), budget, check,
                           sorted(transitions))
        if demand is None:
            return {}, {}
        for k in (0, 1):
            profiles[f, k].append(demand[k])
    adjacency = {key: [(other, (a < b) != (c < d))
                       for other, a, b, c, d in links.get(key, ())]
                 for key in profiles if not partial or key not in links}
    # A UV rectangle can lift to a warped shell. Raise physical demand on
    # failed owners only, then recompute every linked interval before use.
    # A trial never publishes a subset of the connected component.
    refine = {}
    for factor in (1., 1.2, 1.5, 2.):
        trial = profiles
        if factor != 1.:
            if not annular and not refine:
                return {}, {}
            if annular:
                check_stage(check, "quad-first:surface-ring-refinement")
            if refine:
                check_stage(check, "quad-first:surface-quality-refinement")
            trial = {}
            for key, rows in profiles.items():
                floor, warp = refine.get(key, (0., False))
                scale = factor if warp or key[0] in annular else 1.
                trial[key] = [np.maximum(v*scale, floor) for v in rows]
        axes = coordinated_axes(adjacency, trial, cuts, budget, check)
        if adjacency and not axes:
            return {}, {}
        if partial:
            from ._interval_grid import interval_axes
            pieces = interval_axes(links, trial, cuts, budget, check)
            if not pieces:
                return {}, {}
            axes.update(pieces)
        stations, grids = {}, {}
        if axes:
            if local_patch and sum(len(axes[d.face_id, 0])*len(axes[d.face_id, 1])
                                 for d in domains) > budget:
                return {}, {}
            for d in domains:
                f = d.face_id
                values = [np.asarray(axes[f, k]) for k in (0, 1)]
                if f in annular:
                    layout = _ring_layout(geometry, d, frames[f], values, charts[f],
                                          stations, budget, check, growth_limit)
                else:
                    polygon = local_patch and (isinstance(charts[f], PolygonChart)
                                               or len(d.edge_uses) > 4)
                    layout = _layout(geometry, d, frames[f], values, charts[f], stations,
                                     budget, check, refine=refine, polygon=polygon)
                if layout is not None:
                    grids[f] = layout
                elif not annular and (f, 0) not in refine and (f, 1) not in refine:
                    return {}, {}
            if len(grids) == len(domains):
                return stations, grids
    return {}, {}


def _ring_layout(geometry, domain, frame, axes, chart, stations, budget, check, growth_limit):
    """Fit nonaligned trims inside a coordinated rectangular exterior."""
    from dataclasses import replace
    from ..structured import StructuredMeshingOptions
    from ._annular_grid import AnnularGrid, _rim, fit_rings, ring_acceptance

    check_stage(check, "quad-first:surface-ring")
    origin, extent, rings = frame
    shell = replace(domain, hole_edge_uses=(), hole_vertex_loops=(), hole_charts=(),
                    hole_areas=(), area=domain.outer_area)
    outer = _layout(geometry, shell, (origin, extent, rings[:1]), axes, chart, stations, budget, check)
    if outer is None:
        return None
    # _rim always starts at the logical origin. The owner's loop may start
    # on any edge, so recover its cyclic shift from grid indices.
    ny, nx = len(axes[1])-1, len(axes[0])-1
    border = _rim(0, 0, nx, ny)
    loop = outer.loops[0][:, ::-1]
    if len(loop) != len(border) or tuple(loop[0]) not in border:
        return None
    shift = border.index(tuple(loop[0]))
    if not np.array_equal(loop, border[shift:]+border[:shift]):
        return None

    # Search in a length-scaled rectangle. Retain the actual chart and
    # physical geometry for every acceptance decision.
    logical = np.stack(np.meshgrid(*axes), axis=2)
    xyz = _evaluate(chart, origin+extent*logical, check)
    scale = np.array([np.linalg.norm(np.diff(xyz, axis=k), axis=2).sum(axis=k).mean()
                      for k in (1, 0)])
    if not np.isfinite(scale).all() or min(scale) <= 0.:
        return None
    grid = logical*scale

    def native(points):
        return origin+extent*(points/scale)

    support = geometry.faces[domain.face_id].surface

    def sample(edge, parameters):
        pts = geometry.sample_edge(edge, np.asarray(parameters))
        # These samples only guide spacing. Retain bounded owner projections
        # for the actual registry nodes, ambiguous sweeps and failed inverses.
        if isinstance(domain, ConicalQuadDomain) and abs(support.sweep_angle) < 2*np.pi:
            uv = np.asarray([support.local_uv(p) for p in pts])
            if (uv >= 0.).all() and (uv <= 1.).all():
                back = np.asarray([support.evaluate(*p) for p in uv])
                tol = 128*np.finfo(float).eps*max(1., np.max(abs(pts)))
                if np.all(np.linalg.norm(back-pts, axis=1) <= tol):
                    return (uv-origin)/extent*scale
        if isinstance(chart, _PlaneGridChart):
            return chart.parameters((pts-domain.origin) @ chart.axes.T)*scale
        return (chart.project(pts).uv-origin)/extent*scale

    def lift(points):
        return _evaluate(chart, native(points), check)

    quality = StructuredMeshingOptions(max_element_growth=growth_limit)
    accept = ring_acceptance(grid, lift, quality, check, repair_tips=True)
    proposal = fit_rings(grid, domain.hole_edge_uses, sample, stations,
                         budget, check, lift=lift, accept=accept)
    if proposal is None:
        return None
    uv = native(np.asarray(proposal.points))
    if isinstance(domain, ParametricQuadDomain):
        xy = uv @ np.asarray(domain.transform).T
    else:
        xy = chart.to_chart(uv) if isinstance(chart, _PlaneGridChart) else domain.chart.to_chart(uv)
    n = len(border)
    xy[:n] = np.roll(xy[:n], -shift, axis=0)
    cells = tuple(tuple((i-shift)%n if i < n else i for i in row) for row in proposal.cells)
    return AnnularGrid(tuple(map(tuple, xy)), cells)
