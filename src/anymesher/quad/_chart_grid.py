"""Structured cells for orthogonal, multiply trimmed developed charts."""
from collections import Counter, defaultdict

import numpy as np

from ..triangulation import PlanarTriangulation
from ..quality import ASPECT_RATIO_LIMIT, WARP_LIMIT
from .quality_gate import quad_violation
from .state import QuadMeshState


def chart_grid(outer, holes, check, budget, *, aligned=False, lattice=None, cell_indices=None):
    """Walk one logical grid edge per station and interpolate only new rows.

    The walk is discrete. Physical chart coordinates of existing vertices
    remain authoritative, including nonuniform stations near a notch.
    """
    from ._annular_grid import AnnularGrid
    physical = (outer, *holes)
    if isinstance(lattice, AnnularGrid):
        return lattice.seed(physical, check)
    from ._surface_grid import SurfaceGrid
    if isinstance(lattice, SurfaceGrid):
        if not lattice.matches(physical):
            return None
        outer, *holes = lattice.loops
        lattice = lattice.chart
        aligned = True
    elif lattice is not None:
        from ._cut_grid import indices
        logical_rings = [indices(lattice, ring) for ring in physical]
        if any(r is None for r in logical_rings):
            return None
        outer, *holes = logical_rings
        aligned = True
        if (np.any(outer.min(axis=0) != 0)
                or tuple(outer.max(axis=0)+1) != lattice.shape[:2][::-1]):
            return None
    points = []
    loops = []
    crossings = defaultdict(list)
    nodes = {}
    columns = defaultdict(list)
    span = np.ptp(outer, axis=0)
    tol = 128 * np.finfo(float).eps * max(1., *span)
    if min(span) <= tol:
        return None
    for ring in (outer, *holes):
        xy = np.asarray(ring, dtype=float)
        delta = np.roll(xy, -1, axis=0) - xy
        active = np.abs(delta) > tol
        if lattice is not None and np.any(np.abs(delta).sum(axis=1) != 1):
            return None
        if not np.all(active.sum(axis=1) == 1):
            return None
        steps = (np.sign(delta) * active).astype(np.int64)
        if np.any(steps.sum(axis=0)):
            return None
        logical = np.cumsum(steps, axis=0) - steps
        if not loops:
            logical -= logical.min(axis=0)
            extent = logical.max(axis=0)
            if (int(extent[0])+1)*(int(extent[1])+1) > budget or min(extent) < 1:
                return None
            origin = xy.min(axis=0)
            if aligned:
                # Use actual levels for nonuniform grading and hole offsets.
                axes = []
                for k in (0, 1):
                    levels = np.empty(extent[k]+1)
                    levels[logical[:, k]] = xy[:, k]
                    if np.any(np.diff(levels) <= tol):
                        return None
                    axes.append(levels)
        else:
            # Choose a whole-cell translation for a hole. It must fit
            # strictly inside the outer grid without touching another ring.
            offset = np.mean((xy-origin)/span * extent - logical, axis=0)
            if aligned:
                offset = [np.argmin(abs(axis-xy[0, k]))-logical[0, k]
                          for k, axis in enumerate(axes)]
            logical += np.rint(offset).astype(np.int64)
            if np.any(logical <= 0) or np.any(logical >= extent):
                return None
        if aligned:
            # A projected trim station can differ from the outer station
            # at the same logical level. Require an unambiguous nearest
            # level and keep its literal position for column interpolation.
            for k, axis in enumerate(axes):
                mid = (axis[:-1]+axis[1:])*.5
                if any(np.any(np.searchsorted(mid, xy[:, k]+delta) != logical[:, k])
                       for delta in (-tol, tol)):
                    return None
        start = len(points)
        loop = np.arange(start, start+len(xy), dtype=np.int64)
        loops.append(loop)
        for k, ((i, j), (di, dj)) in enumerate(zip(logical.tolist(), steps.tolist())):
            if (i, j) in nodes:
                return None
            nodes[i, j] = start+k
            columns[i].append(j)
            points.append(tuple(map(float, physical[len(loops)-1][k])))
            if dj:
                crossings[min(j, j+dj)].append(i)

    # On an unrolled cylinder, an abrupt angular shift between adjacent
    # rings creates warp in 3D. Spread the shift along each column between
    # its nearest fixed stations. Only new points receive fitted values.
    from bisect import bisect_left
    for col in columns.values():
        col.sort()

    def interior_point(i, j):
        if lattice is not None:
            return tuple(map(float, lattice[j, i]))
        col = columns[i]
        k = bisect_left(col, j)
        if not 0 < k < len(col):
            return None
        lo, hi = col[k-1:k+1]
        a, b = points[nodes[i, lo]], points[nodes[i, hi]]
        if b[1] <= a[1]:
            return None
        if aligned:
            z = axes[1]
            t = (z[j]-z[lo])/(z[hi]-z[lo])
        else:
            t = (j-lo)/(hi-lo)
        return tuple(x + (y-x)*t for x, y in zip(a, b))

    cells = []
    for j in sorted(crossings):
        row = sorted(crossings[j])
        if len(row) % 2:
            return None
        for left, right in zip(row[::2], row[1::2]):
            for i in range(left, right):
                if check is not None and len(cells) % 256 == 0:
                    check("quad-first:chart-grid-cells")
                body = []
                for key in ((i,j), (i+1,j), (i+1,j+1), (i,j+1)):
                    node = nodes.get(key)
                    if node is None:
                        xy = interior_point(*key)
                        if xy is None:
                            return None
                        points.append(xy)
                        node = nodes[key] = len(points)-1
                    body.append(node)
                cells.append(tuple(body))
                if cell_indices is not None:
                    cell_indices.append((i, j))
    return grid_state(points, loops, cells, check, "chart-grid")


def grid_state(points, loops, bodies, check, backend):
    boundary = [(int(a), int(b)) for loop in loops for a, b in zip(loop, np.roll(loop, -1))]
    n = len(boundary)
    perimeter = Counter()
    triangles = []
    cells = dict(enumerate(bodies))
    for index, body in cells.items():
        if check is not None and index % 256 == 0:
            check("quad-first:grid-coverage")
        if quad_violation([points[v] for v in body]):
            return None
        a, b, c, d = body
        triangles.extend(((a,b,c), (a,c,d)))
        perimeter.update(tuple(sorted(pair)) for pair in zip(body, body[1:]+body[:1]))
    exterior = {key for key, count in perimeter.items() if count == 1}
    if (not cells or max(perimeter.values()) > 2
            or exterior != {tuple(sorted(edge)) for edge in boundary}):
        return None
    edges = np.asarray(boundary, dtype=np.int64)
    coverage = PlanarTriangulation(
        points=np.asarray(points), triangles=np.asarray(triangles, dtype=np.int64),
        segments=edges, boundary_segments=edges, mandatory_segments=np.empty((0,2), dtype=np.int64),
        outer_loop=loops[0], hole_loops=tuple(loops[1:]), backend=backend,
        requested_backend=backend, selected_backend=backend, actual_backend=backend)
    state = QuadMeshState(dict(enumerate(points)), cells, initial_front=(),
                          protected_nodes=range(n), protected_edges=boundary)
    return coverage, state


def physical_quads_ok(xyz):
    """Check final shell chord aspect and normalized warp before locking a grid."""
    sides = np.roll(xyz, -1, axis=1)-xyz
    lengths = np.linalg.norm(sides, axis=2)
    normal = np.cross(sides[:, 0], sides[:, 1])
    distance = abs(np.sum(normal*sides[:, 3], axis=1))
    if (not np.isfinite(xyz).all() or np.any(np.linalg.norm(normal, axis=1) == 0.)
            or np.any(lengths.max(1) > ASPECT_RATIO_LIMIT*lengths.min(1))
            or np.any(distance > WARP_LIMIT*lengths.mean(1)*np.linalg.norm(normal, axis=1))):
        return False
    return True
