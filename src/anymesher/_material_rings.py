"""Star-shaped openings in a rectangular material chart."""
from dataclasses import dataclass

import numpy as np

from ._material_cut_grid import _edges, _stations, edge_layout
from ._parametric_tensor import _CELL_BUDGET
from ._stage_cancellation import check_stage
from .quad._annular_grid import fit_rings, ring_acceptance


@dataclass(frozen=True)
class MaterialRings:
    points: np.ndarray
    cells: tuple
    # Edge direction and expected station count in proposal row order.
    boundary: tuple

    def seed(self, rings, protected, chains, check):
        from .quad._chart_grid import grid_state

        # The owner can rotate and reverse loops. Recover that permutation
        # from registry IDs only, rejecting any new or missing stations.
        positions = {node: row for row, node in protected.items()}
        mapping = np.arange(len(self.points))
        loops = []
        remaining = set()
        start = 0
        for ring in rings:
            loop = np.arange(start, start+len(ring))
            loops.append(loop)
            remaining.update((min(a, b), max(a, b)) for a, b in zip(loop, np.roll(loop, -1)))
            start += len(ring)
        offset = 0
        for edge, forward, count in self.boundary:
            check_stage(check, "NURBS ring boundary incidence")
            chain = chains.get(edge, ())
            if len(chain) != count or any(n not in positions for n in chain):
                return None
            ordered = chain if forward else chain[::-1]
            for first, second in zip(ordered, ordered[1:]):
                a, b = positions[first], positions[second]
                key = (min(a, b), max(a, b))
                if key not in remaining or offset >= len(positions):
                    return None
                remaining.remove(key)
                mapping[offset] = a
                offset += 1
        if remaining or offset != len(positions) or len(set(mapping[:offset])) != offset:
            return None
        actual = np.vstack(rings)
        if not np.allclose(self.points[:offset], actual[mapping[:offset]], atol=1.e-10, rtol=0.):
            return None
        points = self.points.copy()
        points[:offset] = actual
        cells = [tuple(map(int, cell)) for cell in mapping[np.asarray(self.cells)]]
        return grid_state(list(map(tuple, points)), loops, cells, check, "material-rings")


@dataclass(frozen=True)
class RingFrame:
    binding: object
    sides: list
    transform: tuple | None
    stations: dict
    quality: object


def ring_frame(binding, field, check, gradation, charts, quality):
    """Prepare just the outer stations so neighbors can constrain the ring grid."""
    if _edges(binding):
        return None
    layout = edge_layout(binding, outer_only=True)
    if not layout:
        return None
    edges, frame = layout
    sides = _rectangle(edges)
    if sides is None:
        return None
    check_stage(check, "NURBS opening ring layout")
    params = _stations(binding, edges, field, check, gradation, charts=charts, frame=frame)
    return RingFrame(binding, sides, frame, params, quality) if params else None


def _rectangle(edges):
    """Order complete, non-overlapping chains around a positive rectangle."""
    ends = np.vstack(list(edges.values()))
    lo, hi = ends.min(0), ends.max(0)
    if np.any(hi <= lo):
        return None
    sides = [[], [], [], []]
    for edge, (a, b) in edges.items():
        k = int(np.argmax(abs(b-a)))
        if a[1-k] not in (lo[1-k], hi[1-k]):
            return None
        index = (0 if a[1] == lo[1] else 2) if k == 0 else (1 if a[0] == hi[0] else 3)
        start, end = sorted((a[k], b[k]))
        forward = bool((a[k] < b[k]) == (index < 2))
        sides[index].append((start, end, edge, forward))
    for index, side in enumerate(sides):
        side.sort()
        if (not side or side[0][0] != lo[index%2] or side[-1][1] != hi[index%2]
                or any(a[1] != b[0] for a, b in zip(side, side[1:]))):
            return None
        if index >= 2:
            side.reverse()
    return sides


def ring_parameters(data, edges, stations, check):
    """Fit disjoint rings without changing any coordinated exterior station."""
    from anygeometry import Plane
    from anygeometry.nurbs import CurveOnSurface

    binding, sides, frame = data.binding, data.sides, data.transform
    model = binding.geometry
    face = model.faces[binding.representative]
    planar = type(face.surface) is Plane
    holes = []
    for hole in face.holes:
        loop = []
        for use in hole:
            curve = model.edges[use.edge].curve
            if not planar and (not isinstance(curve, CurveOnSurface) or curve.support != face.surface):
                return None
            loop.append((use.edge, use.forward))
        holes.append(loop)
    if {edge for loop in holes for edge, _ in loop} != {
            p.source_edge for loop in binding.region.boundaries[1:] for p in loop}:
        return None
    params = dict(stations)
    outer = [(edge, forward) for side in sides for _, _, edge, forward in side]
    axes, scale = [], []
    for k, side in enumerate(sides[:2]):
        pieces = []
        length = 0.
        for _, _, edge, forward in side:
            ab = edges[edge][:, k]
            t = params[edge]
            levels = ab[0]+t*(ab[1]-ab[0])
            levels[0], levels[-1] = ab
            pieces.append((levels if forward else levels[::-1])[:-1])
            xyz = model.sample_edge(edge, t)
            length += np.linalg.norm(np.diff(xyz, axis=0), axis=1).sum()
        axis = np.concatenate([*pieces, [side[-1][1]]])
        if (np.any(np.diff(axis) <= 0.) or len(axis)-1 !=
                sum(len(params[e])-1 for _, _, e, _ in sides[k+2])):
            return None
        axes.append(axis)
        scale.append(length/(axis[-1]-axis[0]))
    scale = np.asarray(scale)
    if np.any(scale <= 0.) or not np.isfinite(scale).all() or len(axes[0])*len(axes[1]) > _CELL_BUDGET:
        return None
    grid = np.stack(np.meshgrid(*axes), axis=-1)*scale

    if planar:
        from anygeometry.planar_exact import ExactPlane
        chart = ExactPlane.from_plane(face.surface)
        basis = np.stack((face.surface.u_vector, face.surface.v_vector))
        to_grid = np.linalg.inv(frame[1]) if frame is not None else None
        hole_ends = {}
        for loop in holes:
            for edge, _ in loop:
                line = model.edges[edge]
                uv = np.array([chart.uv(model.vertex_position(v)) for v in (line.start, line.end)], dtype=float)
                if frame is not None:
                    uv = (uv-frame[0]) @ to_grid
                hole_ends[edge] = uv

    def sample(edge, t):
        if planar:
            a, b = hole_ends[edge]
            return (a+np.asarray(t)[:, None]*(b-a))*scale
        return np.asarray(model.face_boundary_uv(binding.representative, edge, np.asarray(t)))*scale

    def native(points):
        uv = points/scale
        return uv if frame is None else frame[0]+uv @ frame[1]

    def lift(points):
        uv = native(points)
        if planar:
            return face.surface.origin + uv @ basis
        if not np.isfinite(uv).all() or np.any(uv < 0.) or np.any(uv > 1.):
            return np.full((len(uv), 3), np.nan)
        return face.surface.evaluate_many(uv)

    from .structured import StructuredMeshingOptions
    accept = ring_acceptance(grid, lift, data.quality or StructuredMeshingOptions(), check,
                             repair_tips=True)
    layout = fit_rings(grid, holes, sample, params, _CELL_BUDGET, check, lift=lift, accept=accept)
    if layout is None:
        return None
    boundary = tuple((edge, forward, len(params[edge])) for loop in (outer, *holes)
                     for edge, forward in loop)
    plan = MaterialRings(native(np.asarray(layout.points)), layout.cells, boundary)
    return params, plan
