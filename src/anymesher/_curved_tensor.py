"""Four-sided transfinite interpolation using only declared material edges."""
import numpy as np

from ._parametric_tensor import ParametricTensorUnsupported, _CELL_BUDGET
from ._stage_cancellation import check_stage


def curved_loop(binding):
    from anygeometry.nurbs import CurveOnSurface, NurbsSurface

    model = binding.geometry
    face = model.faces[binding.representative]
    if (not isinstance(face.surface, NurbsSurface) or len(face.loop) != 4 or face.holes
            or binding.region.interior_constraints or len(binding.region.boundaries) != 1):
        return None
    edges = {use.edge for use in face.loop}
    if len(edges) != 4 or edges != {p.source_edge for p in binding.region.boundaries[0]}:
        return None
    curved = False
    for edge in edges:
        curve = model.edges[edge].curve
        if not isinstance(curve, CurveOnSurface) or curve.support != face.surface:
            return None
        controls = np.asarray(curve.pcurve.controls)
        if np.ptp(controls, axis=0).min() > 0.:
            curved = True
    return face.loop if curved else None


def coons(sides):
    """Boolean sum of two ruled interpolants with shared corner correction."""
    b, r, t, l = sides
    t, l = t[::-1], l[::-1]
    u = np.linspace(0., 1., len(b))[:, None, None]
    v = np.linspace(0., 1., len(l))[None, :, None]
    grid = (1-v)*b[:, None] + v*t[:, None]
    grid += (1-u)*(l-grid[0]) + u*(r-grid[-1])
    grid[0], grid[-1], grid[:, 0], grid[:, -1] = l, r, b, t
    return grid


def registered_grid(loop, chains, rows, outer):
    """Recover side membership by node identity, independent of loop winding."""
    position = {node: row for row, node in rows.items()}
    n = len(rows)
    if len(position) != n:
        raise ParametricTensorUnsupported("curved tensor requires distinct boundary nodes")
    by_start = {}
    for use in loop:
        chain = chains.get(use.edge, ())
        if len(chain) < 3 or any(node not in position for node in chain):
            raise ParametricTensorUnsupported("curved tensor requires complete registered side chains")
        indices = [position[node] for node in chain]
        if (indices[1]-indices[0]) % n != 1:
            indices.reverse()
        if any((j-i) % n != 1 for i, j in zip(indices, indices[1:])):
            raise ParametricTensorUnsupported("curved tensor side is not contiguous")
        by_start[indices[0]] = indices
    sides = []
    start = min(by_start)
    for _ in range(4):
        if start not in by_start:
            raise ParametricTensorUnsupported("curved tensor sides do not form a loop")
        sides.append(by_start.pop(start))
        start = sides[-1][-1]
    if start != sides[0][0] or sum(len(s)-1 for s in sides) != n:
        raise ParametricTensorUnsupported("curved tensor sides do not cover the boundary")
    if any(len(sides[k]) != len(sides[k+2]) for k in range(2)):
        raise ParametricTensorUnsupported("curved tensor needs matching opposite counts")
    if len(sides[0])*len(sides[1]) > _CELL_BUDGET:
        raise ParametricTensorUnsupported("curved tensor exceeds the candidate budget")
    grid = coons([outer[s, :2] for s in sides])
    # A bilinear cell's determinant is affine. Test every corner, including
    # the actual owner rows, before evaluating the physical surface.
    corners = (grid[:-1, :-1], grid[1:, :-1], grid[1:, 1:], grid[:-1, 1:])
    for i, p in enumerate(corners):
        a, b = corners[(i+1)%4]-p, corners[i-1]-p
        if not np.all(a[..., 0]*b[..., 1] > a[..., 1]*b[..., 0]):
            raise ParametricTensorUnsupported("curved tensor has a folded chart cell")
    return sides, grid


class CurvedSupport:
    def __init__(self, binding, loop):
        self.model = binding.geometry
        self.face = binding.representative
        self.loop = loop
        self.error = binding.geometry_approximation_error

    def trial(self, counts, check):
        sides = []
        required = counts.copy()
        for i, use in enumerate(self.loop):
            check_stage(check, "NURBS curved side sizing")
            k = i % 2
            # Probe half intervals to predict when the owner's quarter-error
            # sampling proposal will need extra stations. No proof is inferred.
            t = np.linspace(0., 1., 2*counts[k]+1)
            if not use.forward:
                t = t[::-1]
            points = np.asarray(self.model.sample_edge(use.edge, t))
            chord = .5*(points[:-2:2]+points[2::2])
            if np.max(np.linalg.norm(points[1::2]-chord, axis=1)) >= self.error*.24:
                required[k] = 2*counts[k]
            sides.append(self.model.face_boundary_uv(self.face, use.edge, t[::2]))
        if not np.array_equal(required, counts):
            return required, None
        uv = coons([np.asarray(side) for side in sides]).transpose(1, 0, 2)
        if not np.isfinite(uv).all() or np.any(uv < 0.) or np.any(uv > 1.):
            return None, None
        return counts, uv
