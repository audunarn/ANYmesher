"""Conforming rings between star-shaped trims and a graded shell grid."""
from dataclasses import dataclass, replace

import numpy as np

from .._stage_cancellation import check_stage
from ._chart_grid import physical_quads_ok
from ._strip_grid import _sample, strip_grid
from .quality_gate import quad_violation


def _rim(i, j, x, y):
    return ([(j, k) for k in range(i, x)] + [(k, x) for k in range(j, y)]
            + [(y, k) for k in range(x, i, -1)] + [(k, i) for k in range(y, j, -1)])


def _angles(xy, center):
    x, y = (xy-center).T
    return np.unwrap(np.arctan2(y, x))


def _match(loop, sample, traces, center, box, normal):
    # Match authored vertices first. Then subdivide each source interval
    # by developed length, preserving the edge's own parameter direction.
    angles = _angles(box, center)
    if not np.all(np.diff(np.r_[angles, angles[0]+2*np.pi]) > 0.):
        return None
    vertices = np.array([row[0] for row in traces])
    winding = _angles(np.vstack([*traces, vertices[:1]]), center)
    direction = int(np.sign(winding[-1]-winding[0]))
    if (not np.all(direction*np.diff(winding) >= -1.e-10)
            or abs(winding[-1]-winding[0]-direction*2*np.pi) > 1.e-9):
        return None
    if normal:
        starts = [int(np.argmin(np.sum((box-p)**2, axis=1))) for p in vertices]
    else:
        starts = [int(np.argmax(np.cos(a-angles))) for a in _angles(vertices, center)]
    n = len(box)
    counts = (direction*(np.roll(starts, -1)-starts)) % n
    if not counts.all() or sum(counts) != n:
        return None
    stations = {}
    inner = []
    for (edge, forward), xy, start, count in zip(loop, traces, starts, counts, strict=True):
        dist = np.r_[0., np.cumsum(np.linalg.norm(np.diff(xy, axis=0), axis=1))]
        if np.any(np.diff(dist) <= 0.):
            return None
        if normal:
            arc = box[(start+direction*np.arange(count+1)) % n]
            lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(arc, axis=0), axis=1))]
            targets = lengths*(dist[-1]/lengths[-1])
            targets[-1] = dist[-1]
        else:
            targets = np.linspace(0., dist[-1], count+1)
        t = np.interp(targets, dist, np.linspace(0., 1., len(xy)))
        params = t if forward else 1.-t[::-1]
        stations[edge] = tuple(map(float, params))
        points = sample(edge, params)
        inner.extend((points if forward else points[::-1])[:-1])
    # Index the registered hole chain in positive box order.
    order = (direction*(np.arange(n)-starts[0])) % n
    return stations, inner, order


def _acceptable(layers, radius, check, lift=None):
    # Check the lifted shell as well as the developed Q4s. A cylindrical
    # frame at the origin avoids cancellation from large model offsets.
    a, b = layers[:-1], layers[1:]
    cells = np.stack([a, b, np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)], axis=2)
    cells = cells.reshape(-1, 4, 2)
    for start in range(0, len(cells), 256):
        check_stage(check, "quad-first:annular-quality")
        block = cells[start:start+256]
        if any(quad_violation(row) for row in block):
            return False
        if lift is None:
            angle = block[..., 0]/radius
            xyz = np.stack([radius*np.cos(angle), radius*np.sin(angle), block[..., 1]], axis=2)
        else:
            xyz = lift(block.reshape(-1, 2)).reshape(-1, 4, 3)
        if not physical_quads_ok(xyz):
            return False
    return True


class _GridSearch:
    """Exact nearest grid vertex, retaining row-major ties on rotated strips."""

    def __init__(self, grid):
        self.grid = grid
        # Index only larger grids. Each enclosure is valid even if a
        # generator runs backwards or an oblique end shears the rows.
        self.bounds = ()
        if grid.shape[0]*grid.shape[1] >= 4096:
            # Reduce each scalar coordinate separately. A reduction over
            # short two-coordinate vectors is costly on dense grids.
            def bounds(axis):
                return tuple(np.column_stack([reduce(grid[..., k], axis=axis) for k in (0, 1)])
                             for reduce in (np.min, np.max))

            self.bounds = bounds(1), bounds(0)

    def nearest(self, point):
        if not self.bounds:
            return np.unravel_index(np.argmin(np.sum((self.grid-point)**2, axis=2)),
                                    self.grid.shape[:2])

        # First obtain an upper bound from one physical grid row. Keep
        # every row and column that can tie or improve on that vertex.
        row, col = [np.sum(np.maximum(np.maximum(lo-point, point-hi), 0.)**2, axis=1)
                    for lo, hi in self.bounds]
        seed = self.grid[np.argmin(row)]
        limit = np.min(np.sum((seed-point)**2, axis=1))
        rows, cols = np.flatnonzero(row <= limit), np.flatnonzero(col <= limit)
        block = self.grid[np.ix_(rows, cols)]
        k = np.argmin(np.sum((block-point)**2, axis=2))
        j, i = divmod(k, len(cols))
        return rows[j], cols[i]


def _partitions(traces, grid, check):
    """Split available grid space at the gap between disjoint trim envelopes.

    The tensor can start on either axis and run in either direction.
    One index follows a generator. Only that index may vary at fixed x.
    These sampled envelopes guide sizing only. All fitted cells and
    source chains still require independent checks.
    """
    limits = []
    envelopes = []
    axial = int(np.ptp(grid[0, :, 0]) < np.ptp(grid[:, 0, 0]))
    lines = np.moveaxis(grid, axial, 0)
    for rows in traces:
        xy = np.vstack(rows)
        envelopes.append((xy.min(0), xy.max(0)))
        limits.append([np.zeros(2, dtype=int), np.array(grid.shape[:2])-1])
    for index, (lo, hi) in enumerate(envelopes):
        check_stage(check, "quad-first:annular-partition")
        for other in range(index):
            a, b = envelopes[other]
            gaps = np.maximum(lo-b, a-hi)
            k = int(np.argmax(gaps))
            if gaps[k] <= 0.:
                continue
            midpoint = .5*(np.maximum(lo, a)+np.minimum(hi, b))
            if k == 0:
                axis, values = 1-axial, lines[0, :, 0]
            else:
                col = np.argmin(abs(lines[0, :, 0]-midpoint[0]))
                axis, values = axial, lines[:, col, 1]
            split = int(np.argmin(abs(values-midpoint[k])))
            left, right = limits[index], limits[other]
            if (lo[k] < a[k]) != (values[0] < values[-1]):
                left, right = right, left
            left[1][axis] = min(left[1][axis], split)
            right[0][axis] = max(right[0][axis], split)
    return limits


def _ring(loop, search, sample, radius, budget, check, traces, limits, lift=None, accept=None):
    xy = np.vstack(traces)
    half = np.ptp(xy, axis=0)/2
    center = xy.min(0)+half
    if np.min(half) <= 0.:
        return None
    # Use logical bounds, even if the strip starts on a generator or
    # the oblique end profiles shear its rows.
    tried = set()
    retries = []
    # Long slots need comparable offsets on both axes. Pure angular
    # matching can pull a generator station far past a rounded end.
    radial = [(half*s, False) for s in (1.5, 1.8, 1.3, 2.1)]
    offsets = [(half+s*min(half), True) for s in (.65, .95, .45, 1.2, .25)]
    proposals = offsets+radial if max(half) > 1.4*min(half) else radial+offsets
    for extent, normal in proposals:
        check_stage(check, "quad-first:annular-grid")
        corners = center + extent*np.array([[-1,-1], [1,-1], [1,1], [-1,1]])
        nearest = [search.nearest(p) for p in corners]
        j, i = np.maximum(np.min(nearest, axis=0), limits[0])
        y, x = np.minimum(np.max(nearest, axis=0), limits[1])
        bounds = i, j, x, y
        if (bounds, normal) in tried or x <= i or y <= j:
            continue
        tried.add((bounds, normal))
        keys = _rim(*bounds)
        box = np.array([search.grid[key] for key in keys])
        match = _match(loop, sample, traces, center, box, normal)
        if match is None:
            continue
        stations, inner, order = match
        rim = np.asarray(inner)[order]
        step = np.mean(np.linalg.norm(np.roll(box, -1, axis=0)-box, axis=1))
        count = max(1, round(np.mean(np.linalg.norm(box-rim, axis=1))/step))
        for depth in (count, count+1, count+2, count-1):
            if depth < 1 or depth*len(keys) > budget:
                continue
            layers = np.linspace(rim, box, depth+1)
            if not _acceptable(layers, radius, check, lift):
                continue
            fit = True if accept is None else accept(layers, keys)
            if fit:
                return bounds, keys, stations, inner, order, layers, fit
            if depth > 1:
                retries.append((bounds, keys, stations, inner, order, rim, box, depth))

    # Keep successful uniform fits unchanged. When the physical thresholds
    # rejected them, grade radial widths by the change in tangential pitch.
    # Integrating dt / pitch(t) for linear pitch gives exponential spacing.
    for exponent in (.5, 1.):
        for bounds, keys, stations, inner, order, rim, box, depth in retries:
            check_stage(check, "quad-first:annular-grading")
            pitches = [np.linalg.norm(np.roll(row, -1, axis=0)-row, axis=1).mean()
                       for row in (rim, box)]
            if min(pitches) <= 0. or pitches[0] == pitches[1]:
                continue
            log_ratio = exponent*(np.log(pitches[1])-np.log(pitches[0]))
            if not log_ratio:
                continue
            t = np.expm1(np.linspace(0., log_ratio, depth+1))/np.expm1(log_ratio)
            layers = rim + t[:, None, None]*(box-rim)
            layers[0], layers[-1] = rim, box
            if _acceptable(layers, radius, check, lift):
                fit = accept(layers, keys)
                if fit:
                    return bounds, keys, stations, inner, order, layers, fit
    return None


@dataclass(frozen=True)
class AnnularGrid:
    points: tuple
    cells: tuple

    def seed(self, physical, check):
        from ._chart_grid import grid_state
        boundary = np.vstack(physical)
        n = len(boundary)
        if not np.allclose(self.points[:n], boundary, rtol=0.,
                           atol=1.e-10*max(1., np.max(abs(boundary)))):
            return None
        points = [*map(tuple, boundary), *self.points[n:]]
        loops = []
        start = 0
        for row in physical:
            loops.append(np.arange(start, start+len(row)))
            start += len(row)
        return grid_state(points, loops, self.cells, check, "annular-grid")


@dataclass(frozen=True)
class _TipFit:
    points: np.ndarray
    cells: np.ndarray
    added: int


def _tip_fit(layers, rows, cells, extra, outside, lift, policy, check):
    """Replace two adjacent radial columns over two layers by five Q4s.

    A sharp hole tip can require three incident cells to cover its reflex
    material angle. Keep the eight perimeter segments of each patch and
    replace its one interior vertex by two. Only disjoint patches qualify.
    """
    from ..core import MeshCore
    from .._tensor_contract import tensor_quality

    if len(rows) < 3:
        return False
    n = len(rows[0])
    boundary = lift(layers[0])
    before = np.roll(boundary, 1, axis=0)-boundary
    after = np.roll(boundary, -1, axis=0)-boundary
    lengths = np.linalg.norm(before, axis=1)*np.linalg.norm(after, axis=1)
    if np.any(lengths <= 0.):
        return False
    angle = np.degrees(np.arccos(np.clip(np.sum(before*after, axis=1)/lengths, -1., 1.)))
    tips = np.flatnonzero(angle < 360.-2*policy.quality_policy.maximum_angle)
    if not len(tips) or np.min(np.diff(np.r_[tips, tips[0]+n])) < 3:
        return False
    left, right = (tips-1)%n, (tips+1)%n
    keep = np.ones(len(cells), dtype=bool)
    keep[np.r_[left, tips, left+n, tips+n]] = False
    o, a, g = rows[:3, tips]
    b, c, f = rows[:3, left]
    e, d, h = rows[:3, right]
    y = rows.size+np.arange(len(tips))
    patch = np.vstack([np.column_stack(body) for body in (
        (o,b,c,a), (o,a,g,y), (o,y,d,e), (a,c,f,g), (y,g,h,d))])
    fitted = np.vstack((cells[keep], patch))
    tested = fitted
    if outside:
        adjacent = np.asarray(outside)
        tested = np.vstack((fitted, np.where(adjacent >= rows.size, adjacent+len(tips), adjacent)))
    for side, radial in ((.6, .15), (.55, .2), (.5, .25), (.45, .3)):
        check_stage(check, "quad-first:annular-tip")
        points = np.empty((rows.size+len(tips), 2))
        points[:rows.size] = layers.reshape(-1, 2)
        base = (1.-side-radial)*points[o]+radial*points[g]
        points[a], points[y] = base+side*points[c], base+side*points[d]
        if any(quad_violation(q) for q in points[patch]):
            continue
        xyz = lift(np.vstack((points, extra)) if outside else points)
        if not physical_quads_ok(xyz[patch]):
            continue
        report, _, poor = tensor_quality(MeshCore(xyz, quadrilaterals=tested), policy)
        if report["accepted"] and not poor:
            return _TipFit(points, fitted, len(tips))
    return False


def ring_acceptance(grid, lift, quality, check, *, repair_tips=False):
    """Check physical ring cells and their immediate grid neighbors."""
    def accept(layers, keys):
        from ..core import MeshCore
        from .._tensor_contract import tensor_quality

        check_stage(check, "material ring physical thresholds")
        # Include the adjacent grid cells across each outer edge so that
        # growth between the ring and its neighbors participates in search.
        rows = np.arange(len(layers)*len(keys)).reshape(len(layers), -1)
        lower, upper = rows[:-1], rows[1:]
        cells = np.stack((lower, upper, np.roll(upper, -1, axis=1),
                          np.roll(lower, -1, axis=1)), axis=-1).reshape(-1, 4)
        positions = dict(zip(keys, rows[-1]))
        extra, outside = [], []
        for i, (y, x) in enumerate(keys):
            yy, xx = keys[i-1]
            dy, dx = y-yy, x-xx
            a, b = (yy-dx, xx+dy), (y-dx, x+dy)
            if any(not (0 <= j < grid.shape[0] and 0 <= k < grid.shape[1]) for j, k in (a, b)):
                continue
            for key in (a, b):
                if key not in positions:
                    positions[key] = rows.size+len(extra)
                    extra.append(grid[key])
            outside.append((rows[-1, i-1], positions[a], positions[b], rows[-1, i]))
        points = layers.reshape(-1, 2)
        if outside:
            points = np.vstack((points, extra))
            cells = np.vstack((cells, outside))
        physical = MeshCore(lift(points), quadrilaterals=cells)
        report, _, poor = tensor_quality(physical, quality)
        if report["accepted"] and not poor:
            return True
        if repair_tips and report["worst"]["maximum_angle"] > quality.quality_policy.maximum_angle:
            return _tip_fit(layers, rows, cells[:rows.size-len(keys)], extra, outside,
                            lift, quality, check)
        return False

    return accept


def _strip_points(geometry, domain, stations):
    axes = []
    for edge, forward in domain.edge_uses[:2]:
        t = np.asarray(stations[edge])
        axes.append(t if forward else 1.-t[::-1])
    return _sample(geometry, domain, *axes)


def _chord_sizes(points, radius):
    delta = np.roll(points, -1, axis=-2)-points
    chord = 2*radius*np.sin(delta[..., 0]/(2*radius))
    return np.hypot(chord, delta[..., 1]).mean(axis=-1)


def _neighbor_sizes(geometry, domains, stations, check):
    """Mean physical edge lengths in source order along unperforated neighbors."""
    targets = {e for d in domains if d.hole_edge_uses for e, _ in d.edge_uses}
    sizes = {}
    for d in domains:
        if d.hole_edge_uses or not any(e in targets for e, _ in d.edge_uses):
            continue
        check_stage(check, "quad-first:annular-neighbors")
        grid = _strip_points(geometry, d, stations)
        radius = geometry.faces[d.face_id].surface.radius
        for edge, forward in d.edge_uses:
            if edge in targets:
                rows = np.stack((grid[0, :-1], grid[0, 1:], grid[1, 1:], grid[1, :-1]), axis=1)
                values = _chord_sizes(rows, radius)
                sizes[edge] = values if forward else values[::-1]
            grid = np.rot90(grid)
    return sizes


def _layout(geometry, domain, stations, budget, check, *, check_growth, neighbors, growth_limit):
    grid = _strip_points(geometry, domain, stations)
    surface = geometry.faces[domain.face_id].surface
    extent = (domain.chart.circumferential_length, domain.chart.axial_length)

    def sample(edge, params):
        xyz = geometry.sample_edge(edge, params)
        return np.asarray([surface.local_uv(p) for p in xyz])*extent

    def lift(points):
        # Rigidly equivalent cylinder coordinates avoid large world offsets.
        angle = points[:, 0]/surface.radius
        return np.column_stack((surface.radius*np.cos(angle),
                                surface.radius*np.sin(angle), points[:, 1]))

    from ..structured import StructuredMeshingOptions
    quality = StructuredMeshingOptions(max_element_growth=growth_limit)
    local = ring_acceptance(grid, lift, quality, check)
    seam = {}
    if neighbors:
        ny, nx = np.array(grid.shape[:2])-1
        border = _rim(0, 0, nx, ny)
        offset = 0
        for (edge, forward), count in zip(domain.edge_uses, (nx, ny, nx, ny), strict=True):
            if edge in neighbors:
                values = neighbors[edge]
                if len(values) != count:
                    return None
                for k, size in enumerate(values if forward else values[::-1]):
                    seam[border[offset+k], border[(offset+k+1)%len(border)]] = size
            offset += count

    def accept(layers, keys):
        if seam:
            a, b = layers[-2:]
            rows = np.stack((a, b, np.roll(b, -1, axis=0), np.roll(a, -1, axis=0)), axis=1)
            sizes = _chord_sizes(rows, surface.radius)
            for i, key in enumerate(keys):
                other = seam.get((keys[i-1], key))
                if other is not None and max(other, sizes[i-1]) > growth_limit*min(other, sizes[i-1]):
                    return False
        return local(layers, keys)

    return fit_rings(grid, domain.hole_edge_uses, sample, stations, budget, check,
                     radius=surface.radius, accept=accept if check_growth else None)


def fit_rings(grid, holes, sample, stations, budget, check, *, radius=None, lift=None, accept=None):
    """Fit disjoint rings around the trims of an oriented background grid."""
    ny, nx = np.array(grid.shape[:2])-1
    outer = _rim(0, 0, nx, ny)
    nodes = {key: k for k, key in enumerate(outer)}
    points = [tuple(grid[key]) for key in outer]
    omitted = np.zeros((ny, nx), dtype=bool)
    rings = []
    remaining = budget-(ny+1)*(nx+1)
    traces = []
    for loop in holes:
        check_stage(check, "quad-first:annular-traces")
        traces.append([sample(e, np.linspace(0., 1., 65))[::1 if forward else -1]
                       for e, forward in loop])
    limits = _partitions(traces, grid, check)
    search = _GridSearch(grid)
    for loop, rows, bounds in zip(holes, traces, limits, strict=True):
        ring = _ring(loop, search, sample, radius, remaining, check, rows, bounds, lift, accept)
        if ring is None:
            return None
        (i, j, x, y), keys, params, inner, order, layers, fit = ring
        if omitted[j:y, i:x].any() or stations.keys() & params.keys():
            return None
        omitted[j:y, i:x] = True
        stations.update(params)
        rings.append((keys, order+len(points), layers, fit))
        points.extend(map(tuple, inner))
        remaining -= len(keys)*(len(layers)-1)
        if isinstance(fit, _TipFit):
            remaining -= fit.added
            if remaining < 0:
                return None

    def node(key):
        if key not in nodes:
            nodes[key] = len(points)
            points.append(tuple(grid[key]))
        return nodes[key]

    cells = []
    for j in range(ny):
        check_stage(check, "quad-first:annular-row")
        for i in range(nx):
            if not omitted[j, i]:
                cells.append((node((j,i)), node((j,i+1)), node((j+1,i+1)), node((j+1,i))))
    for keys, previous, layers, fit in rings:
        if isinstance(fit, _TipFit):
            ids = list(previous)
            start = len(keys)*(len(layers)-1)
            for i in range(len(keys), len(fit.points)):
                if start <= i < start+len(keys):
                    ids.append(node(keys[i-start]))
                else:
                    ids.append(len(points))
                    points.append(tuple(fit.points[i]))
            cells.extend(tuple(int(ids[i]) for i in cell) for cell in fit.cells)
            continue
        for k, layer in enumerate(layers[1:], 1):
            if k == len(layers)-1:
                current = [node(key) for key in keys]
            else:
                current = range(len(points), len(points)+len(layer))
                points.extend(map(tuple, layer))
            cells.extend((int(previous[t-1]), current[t-1], current[t], int(previous[t]))
                         for t in range(len(keys)))
            previous = current
    return AnnularGrid(tuple(points), tuple(cells))


def _opening_fields(geometry, domains, field, check):
    """Bound local step by the narrow developed span of each opening."""
    from ..refinement import Refinement, SizeField

    openings = []
    for d in domains:
        for loop in d.hole_edge_uses:
            check_stage(check, "quad-first:annular-opening-size")
            surface = geometry.faces[d.face_id].surface
            xyz = np.vstack([geometry.sample_edge(e, np.linspace(0., 1., 9)) for e, _ in loop])
            uv = np.array([surface.local_uv(p) for p in xyz])
            span = np.ptp(uv, axis=0)*(d.chart.circumferential_length, d.chart.axial_length)
            center = (xyz.min(0)+xyz.max(0))/2
            if not np.isfinite(span).all() or min(span) <= 0.:
                return
            openings.append((center, min(span), np.linalg.norm(xyz-center, axis=1).max(),
                             field.face_target(d.face_id)))
    if not openings:
        return
    for divisions, rate in ((5, 1.08), (7, 1.08), (9, 1.08), (5, 1.05), (7, 1.05), (9, 1.05)):
        if all(width/divisions >= target for _, width, _, target in openings):
            continue
        zones = [Refinement(size=min(field.target_size, width/divisions),
                            center=tuple(center), radius=radius, growth=rate)
                 for center, width, radius, target in openings if width/divisions < target]
        yield SizeField(geometry, field.target_size, (*field.zones, *zones, *field.overrides),
                        active_faces=[d.face_id for d in domains])


def _sizing_trials(geometry, domains, field, check):
    from copy import copy

    yield field
    if field.zones:
        previous = field.zones
        for growth in (1.12, 1.06):
            if all(zone.growth <= growth for zone in previous):
                continue
            # Reuse captured spatial sources and only tighten their growth.
            trial = copy(field)
            trial.zones = tuple(replace(z, growth=min(z.growth, growth)) for z in field.zones)
            previous = trial.zones
            yield trial
    yield from _opening_fields(geometry, domains, field, check)


def annular_grid(geometry, domains, field, budget, check, *, growth_limit=1.5):
    """Coordinate the outer grid first. Discard all proposals on any conflict."""
    from ..structured import MeshQualityPolicy
    from ..quality import ASPECT_RATIO_LIMIT

    shells = [replace(d, hole_edge_uses=(), hole_vertex_loops=(), hole_charts=(),
                      hole_areas=(), area=d.outer_area) for d in domains]
    # With tighter sizing, avoid introducing skinny cells outside the rings.
    aspect_limit = (MeshQualityPolicy().maximum_aspect_ratio
                    if growth_limit < 1.5 else ASPECT_RATIO_LIMIT)
    original = None
    for trial in _sizing_trials(geometry, domains, field, check):
        check_stage(check, "quad-first:annular-sizing")
        stations = strip_grid(geometry, shells, trial, budget, check, aspect_limit=aspect_limit)
        if not stations:
            continue
        if trial is field:
            original = stations.copy()
        grids = _fit_component(geometry, domains, stations, budget, check,
                               check_growth=True, growth_limit=growth_limit)
        if grids is not None:
            return stations, grids
    if original is None and aspect_limit < ASPECT_RATIO_LIMIT:
        original = strip_grid(geometry, shells, field, budget, check)
    # The periodic route historically admits shape-checked strips without
    # a growth request. Preserve that option if the preferred search fails.
    # Any requested quality limits still apply to the complete published mesh.
    if original:
        grids = _fit_component(geometry, domains, original, budget, check, check_growth=False)
        if grids is not None:
            return original, grids
    return {}, {}


def _perimeter_sizes(layout, domain, stations, radius, check):
    """Read the actual ring or background cell at every outer segment."""
    counts = [len(stations[e])-1 for e, _ in domain.edge_uses]
    n = sum(counts)
    # fit_rings emits the complete exterior first in positive chart order.
    # A strip corner can own two perimeter segments, including the wrap.
    values = np.full(n, np.nan)
    points = np.asarray(layout.points)
    for start in range(0, len(layout.cells), 1024):
        check_stage(check, "quad-first:annular-perimeter")
        cells = np.asarray(layout.cells[start:start+1024])
        row, side = np.nonzero((cells < n) & (np.roll(cells, -1, axis=1) == (cells+1) % n))
        ids = cells[row, side]
        if len(np.unique(ids)) != len(ids) or np.isfinite(values[ids]).any():
            return None
        values[ids] = _chord_sizes(points[cells[row]], radius)
    if not np.isfinite(values).all() or np.any(values <= 0.):
        return None
    result = {}
    offset = 0
    for (edge, forward), count in zip(domain.edge_uses, counts, strict=True):
        block = values[offset:offset+count]
        result[edge] = block if forward else block[::-1]
        offset += count
    return result


def _fit_component(geometry, domains, stations, budget, check, *, check_growth, growth_limit=1.5):
    grids = {}
    neighbors = _neighbor_sizes(geometry, domains, stations, check) if check_growth else {}
    paired = check_growth and sum(bool(d.hole_edge_uses) for d in domains) > 1
    for d in domains:
        if d.hole_edge_uses:
            layout = _layout(geometry, d, stations, budget, check,
                             check_growth=check_growth, neighbors=neighbors, growth_limit=growth_limit)
            if layout is None:
                return None
            if paired:
                sizes = _perimeter_sizes(layout, d, stations, geometry.faces[d.face_id].surface.radius, check)
                if sizes is None:
                    return None
                for edge, values in sizes.items():
                    other = neighbors.get(edge)
                    if other is not None and (len(values) != len(other) or np.any(
                            np.maximum(values, other) > growth_limit*np.minimum(values, other))):
                        return None
                neighbors.update(sizes)
            grids[d.face_id] = layout
    return grids
