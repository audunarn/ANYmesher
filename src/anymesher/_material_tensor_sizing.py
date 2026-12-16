"""Propose synchronized source divisions for free rectangular material charts."""
import numpy as np

from ._parametric_tensor import _CELL_BUDGET, nurbs_tensor_admission
from ._stage_cancellation import check_stage
from .quality import WARP_LIMIT
from .quad._chart_grid import physical_quads_ok


class _TrimmedSupport:
    def __init__(self, surface, lo, hi):
        self.surface = surface
        self.lo = lo
        self.span = hi-lo

    def evaluate_many(self, uv):
        return self.surface.evaluate_many(self.lo+uv*self.span)


def _axes(geometry, binding):
    from anygeometry.nurbs import NurbsSurface

    face = binding.representative
    surface = geometry.faces[face].surface
    if not isinstance(surface, NurbsSurface):
        return None
    admission = nurbs_tensor_admission(geometry, face, allow_trim=True)
    if not admission.eligible:
        from ._curved_tensor import curved_loop, CurvedSupport
        loop = curved_loop(binding)
        if loop is None or not binding.geometry_approximation_error:
            return None
        return CurvedSupport(binding, loop), {use.edge: i % 2 for i, use in enumerate(loop)}
    lo, hi = np.asarray(admission.bounds)
    axes = {}
    for use in geometry.faces[face].loop:
        # Only propose uniform parameter divisions on affine pcurves.
        # The tensor consumer checks every actual owner-issued chart row.
        curve = getattr(geometry.edges[use.edge].curve, "pcurve", None)
        if curve is None or curve.degree != 1 or len(curve.controls) != 2:
            return None
        uv = np.asarray(geometry.face_boundary_uv(face, use.edge, np.array([0., 1.])))
        k = int(np.argmax(np.abs(uv[1]-uv[0])))
        if abs(uv[1, k]-uv[0, k]) != hi[k]-lo[k]:
            return None
        axes[use.edge] = k
    if sum(axes.values()) != 2:
        return None
    if np.any(lo != 0.) or np.any(hi != 1.):
        surface = _TrimmedSupport(surface, lo, hi)
    return surface, axes


def _grid(surface, counts, check, uv=None):
    if uv is None:
        x, y = (np.linspace(0., 1., n+1) for n in counts)
        uv = np.stack(np.meshgrid(x, y), axis=-1)
    uv = uv.reshape(-1, 2)
    points = np.empty((len(uv), 3))
    for start in range(0, len(uv), 1024):
        check_stage(check, "NURBS tensor physical sizing")
        block = slice(start, start+1024)
        points[block] = surface.evaluate_many(uv[block])
    return points.reshape(counts[1]+1, counts[0]+1, 3)


def _proposal(surface, counts, gradation, check):
    if (counts[0]+1)*(counts[1]+1) > _CELL_BUDGET:
        return None
    from ._curved_tensor import CurvedSupport
    uv = None
    if isinstance(surface, CurvedSupport):
        required, uv = surface.trial(counts, check)
        if uv is None:
            return required
        surface = surface.model.faces[surface.face].surface
    grid = _grid(surface, counts, check, uv)
    # Ratios at all four corners bound the imbalance between the two
    # edge families. Only increase the count along a longer physical edge.
    lengths = [np.linalg.norm(np.diff(grid, axis=k), axis=-1) for k in (1, 0)]
    du = lengths[0][[0, -1], :][:, [0, -1]]
    dv = lengths[1][[0, -1], :][:, [0, -1]]
    if not (np.all(du > 0.) and np.all(dv > 0.)):
        return None
    growth = np.array([(du/dv).max(), (dv/du).max()])
    if np.any(growth > gradation):
        # A rounded ratio can put an integral prediction one float above
        # the integer. Try the lower count first, always advancing a failing
        # axis. The next pass checks actual chords with the original limit.
        estimate = np.nextafter(counts*growth/gradation, -np.inf)
        required = np.maximum(np.ceil(estimate), counts + (growth > gradation))
        if not np.isfinite(required).all() or np.any(required > _CELL_BUDGET):
            return None
        return np.maximum(counts, required.astype(int))

    cells = np.stack((grid[:-1, :-1], grid[:-1, 1:], grid[1:, 1:], grid[1:, :-1]),
                     axis=2).reshape(-1, 4, 3)
    factor = 1.
    for start in range(0, len(cells), 1024):
        check_stage(check, "NURBS tensor physical quality")
        block = cells[start:start+1024]
        if physical_quads_ok(block):
            continue
        sides = np.roll(block, -1, axis=1)-block
        normal = np.cross(sides[:, 0], sides[:, 1])
        scale = np.linalg.norm(normal, axis=1)*np.linalg.norm(sides, axis=2).mean(1)
        if not np.all(scale > 0.):
            return None
        warp = abs((normal*sides[:, 3]).sum(axis=1))/scale
        if warp.max() <= WARP_LIMIT:
            return None
        factor = max(factor, float(warp.max()/WARP_LIMIT))
    # For a regular patch normalized chord warp is first order in size.
    # This predicts a count only. Verify the actual replacement grid.
    if not np.isfinite(factor):
        return None
    return np.ceil(counts*min(factor, 4.)).astype(int)


def _components(neighbors):
    """Visit each vertex once, including isolated vertices."""
    seen = set()
    for root in neighbors:
        if root in seen:
            continue
        seen.add(root)
        group = [root]
        for vertex in group:
            for other in neighbors[vertex]:
                if other not in seen:
                    seen.add(other)
                    group.append(other)
        yield group


def _solve_component(charts, initial, gradation, check):
    # A chart couples its two directions through physical quality. Opposite
    # sides, in contrast, share one integer variable across the whole strip.
    counts = {axis: initial[axis] for _, axes in charts for axis in axes}
    verified = {}
    for _ in range(12):
        requested = counts.copy()
        for i, (surface, axes) in enumerate(charts):
            check_stage(check, "NURBS tensor component sizing")
            pair = tuple(counts[a] for a in axes)
            if verified.get(i) == pair:
                continue
            proposed = _proposal(surface, np.array(pair), gradation, check)
            if proposed is None:
                return {}
            if tuple(proposed) == pair:
                verified[i] = pair
            # Accumulate synchronously so neighboring chart order cannot
            # affect the next quality trial, even on a closed strip.
            for axis, value in zip(axes, proposed):
                requested[axis] = max(requested[axis], int(value))
        if counts == requested:
            return counts
        counts = requested
    return {}


def tensor_divisions(geometry, bindings, seeding, gradation, check):
    """Propagate opposite and shared counts before any nodes are allocated."""
    charts = []
    opposite = {}
    for binding in bindings:
        binding.validate(check)
        data = _axes(geometry, binding)
        if data is None:
            continue
        surface, axes = data
        if len(axes) != 4:
            continue
        sides = []
        for k in (0, 1):
            a, b = (edge for edge, axis in axes.items() if axis == k)
            opposite.setdefault(a, []).append(b)
            opposite.setdefault(b, []).append(a)
            sides.append(a)
        charts.append((surface, sides))

    variables = {}
    initial = {}
    for group in _components(opposite):
        check_stage(check, "NURBS tensor strip sizing")
        variables.update(dict.fromkeys(group, group[0]))
        initial[group[0]] = max(2, max(int(seeding[e]) for e in group))

    adjacent = {a: [] for a in initial}
    by_axis = {a: [] for a in initial}
    for surface, (u, v) in charts:
        x, y = variables[u], variables[v]
        adjacent[x].append(y)
        adjacent[y].append(x)
        by_axis[x].append((surface, (x, y)))
    solved = {}
    for group in _components(adjacent):
        component = [chart for axis in group for chart in by_axis[axis]]
        solved.update(_solve_component(component, initial, gradation, check))
    return {edge: solved[a] for edge, a in variables.items() if a in solved}
