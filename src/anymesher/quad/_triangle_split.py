"""Three-quadrilateral refinement of a constrained triangular chart."""
import numpy as np

from ..triangulation import PlanarTriangulation
from .quality_gate import quad_violation
from .state import QuadMeshState


def split_triangles(coarse, rings, check, *, repair=False):
    """Keep every fine boundary row, sharing one new point per interior side."""
    points = []
    loops = []
    segments = []
    coarse_rows = []
    mids = {}
    for ring in rings:
        loop = np.arange(len(points), len(points) + len(ring), dtype=np.int64)
        loops.append(loop)
        points.extend(tuple(map(float, point)) for point in ring)
        segments.extend(zip(map(int, loop), map(int, np.roll(loop, -1))))
        coarse_rows.extend(map(int, loop[::2]))
        for a, mid, b in zip(loop[::2], loop[1::2], np.roll(loop[::2], -1)):
            mids[tuple(sorted((int(a), int(b))))] = int(mid)
    n = len(points)
    if not np.array_equal(coarse.points[:len(coarse_rows)], np.asarray(points)[coarse_rows]):
        return None
    for point in coarse.points[len(coarse_rows):]:
        coarse_rows.append(len(points))
        points.append(tuple(map(float, point)))
    needs_repair = False
    cells = {}
    triangles = []
    for index, triangle in enumerate(coarse.triangles):
        if check is not None and index % 128 == 0:
            check("quad-first:triangle-split")
        corners = [coarse_rows[i] for i in triangle]
        sides = []
        for a, b in zip(corners, corners[1:] + corners[:1]):
            key = (min(a, b), max(a, b))
            if key not in mids:
                mids[key] = len(points)
                points.append(tuple((x+y)*.5 for x, y in zip(points[a], points[b])))
            sides.append(mids[key])
        center = len(points)
        vertices = [points[i] for i in corners]
        points.append(tuple(sum(axis)/3 for axis in zip(*vertices)))
        children = [(a, sides[j], center, sides[j-1]) for j, a in enumerate(corners)]

        def acceptable():
            return all(quad_violation([points[i] for i in quad]) is None for quad in children)

        if not acceptable():
            # On obtuse caps, the centroid can make a child's angle nearly
            # straight. Try both inverse side-length weighting and the incenter.
            xyz = np.asarray(vertices)
            weights = np.linalg.norm(np.roll(xyz, 1, axis=0) - np.roll(xyz, -1, axis=0), axis=1)
            for trial in (1 / weights, weights):
                points[center] = tuple(np.average(xyz, weights=trial, axis=0))
                if acceptable():
                    break
            else:
                if not repair:
                    return None
                needs_repair = True
        for a, b, c, d in children:
            cells[len(cells)] = (a, b, c, d)
            triangles.extend(((a, b, c), (a, c, d)))
    if not cells:
        return None
    if needs_repair:
        from .._child_quality import repair_children

        # Keep both the registry rows and the coarse CDT immutable. The
        # physical map and publication gates still apply to a repaired seed.
        candidate = [np.asarray(row, dtype=float) for row in points]
        if repair_children(candidate, list(cells.values()), n, check, stage="quad-first:split"):
            return None
        points = [tuple(map(float, row)) for row in candidate]
    boundary = np.asarray(segments, dtype=np.int64)
    coverage = PlanarTriangulation(
        points=np.asarray(points), triangles=np.asarray(triangles, dtype=np.int64),
        segments=boundary, boundary_segments=boundary,
        mandatory_segments=np.empty((0, 2), dtype=np.int64),
        outer_loop=loops[0], hole_loops=tuple(loops[1:]),
        backend="triangle-split", requested_backend="triangle-split",
        selected_backend="triangle-split", actual_backend="triangle-split",
        native_diagnostics={"coarse_backend": coarse.actual_backend})
    state = QuadMeshState(dict(enumerate(points)), cells, initial_front=(),
                          protected_nodes=range(n), protected_edges=segments)
    return coverage, state
