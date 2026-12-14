"""Structured wetted-hull and downward-lid panels for a tapered prism.

Geometry is supplied by ANYgeometry. The numerics, panel order, cosine spacing, vertex first-seen order
and winding reproduce the legacy ANYmarine ``panel_body``/``_mesh`` recipe so
existing mesh hashes are expected to be unchanged. Only the outer skin (bottom,
two side walls) and the top lid are generated; no interior lattice is built.

Nothing is repaired silently: any inconsistent input or generated panel raises
:class:`MarinePanelError` (a ``ValueError``).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["MarinePanelError", "PanelMesh", "build_prism_panels",
           "mesh_prism", "nominal_resolution", "triangulate_convex", "refine_triangles", "panel_count"]


class MarinePanelError(ValueError):
    """Invalid input, budget, or generated geometry."""


def _frozen(array):
    array = np.array(array, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True, eq=False)
class PanelMesh:
    """Immutable panel mesh.

    ``faces`` is (n, max(face_sizes)) int64, triangles padded with -1; ``face_sizes`` is
    (n,) int64 holding 3 or 4. Arrays are read-only.
    """
    vertices: np.ndarray
    faces: np.ndarray
    face_sizes: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "vertices", _frozen(np.asarray(self.vertices, dtype=np.float64)))
        object.__setattr__(self, "faces", _frozen(np.asarray(self.faces, dtype=np.int64)))
        object.__setattr__(self, "face_sizes", _frozen(np.asarray(self.face_sizes, dtype=np.int64)))


def _count(name, value):
    if type(value) is not int or not 1 <= value <= 256:
        raise MarinePanelError(f"{name} must be an integer from 1 to 256")
    return value


def panel_count(ends, middle, across, vertical, *, topology="quad_first"):
    """Total wet + lid panel count (validates the four strip counts)."""
    for name, v in (("ends", ends), ("middle", middle), ("across", across),
                    ("vertical", vertical)):
        _count(name, v)
    if across < 2:
        raise MarinePanelError("across must be at least 2")
    base = 2*(2*ends+middle)*(across+vertical)
    if topology == "quad_first":
        return base
    if topology == "triangles":
        # One triangle per beam strip at each tip on both bottom and lid.
        return 2*base - 4*across
    raise MarinePanelError("Choose quad_first or triangles")


def _newell(points):
    total = np.zeros(3)
    for i in range(len(points)):
        total += np.cross(points[i], points[(i+1) % len(points)])
    return total


def _check_panel(points, direction, scale, what):
    normal = _newell(points)
    area2 = float(np.linalg.norm(normal))
    if not area2 > 1e-15*scale**2:
        raise MarinePanelError(f"Degenerate {what} panel")
    if not normal @ direction > 0:
        raise MarinePanelError(f"Invalid {what} panel winding")
    n = len(points)
    for i in range(n):
        corner = np.cross(points[(i+1) % n]-points[i], points[(i+2) % n]-points[(i+1) % n])
        if not corner @ normal > 0:
            raise MarinePanelError(f"Non-convex {what} panel")
    unit = normal/area2
    if np.max(np.abs((points-points.mean(axis=0)) @ unit)) > 1e-9*scale:
        raise MarinePanelError(f"Non-planar {what} panel")


def _assemble(panels, lid, interior, scale):
    vertices, index, faces, sizes = [], {}, [], []
    what = "lid" if lid else "wet"
    for points in panels:
        poly = []
        for point in points:
            key = tuple(point.tolist())
            if key not in index:
                index[key] = len(vertices)
                vertices.append(point)
            if index[key] not in poly:
                poly.append(index[key])
        if len(poly) not in (3, 4):
            raise MarinePanelError(f"Degenerate {what} panel")
        pts = np.array([vertices[i] for i in poly])
        direction = np.array([0., 0., -1.]) if lid else pts.mean(axis=0)-interior
        _check_panel(pts, direction, scale, what)
        sizes.append(len(poly))
        faces.append(poly+[-1]*(4-len(poly)))
    return np.array(vertices), np.array(faces), np.array(sizes)


def _edges(vertices, faces, sizes, what):
    """Undirected edge -> directed uses. Enforces conforming, consistent edges."""
    uses = {}
    for face, size in zip(faces, sizes):
        for i in range(int(size)):
            a, b = int(face[i]), int(face[(i+1) % int(size)])
            uses.setdefault((min(a, b), max(a, b)), []).append((a, b))
    boundary = set()
    for key, directed in uses.items():
        if len(directed) > 2:
            raise MarinePanelError(f"Non-manifold {what} edge")
        if len(directed) == 2:
            if directed[0] != directed[1][::-1]:
                raise MarinePanelError(f"Inconsistent {what} shared-edge orientation")
        else:
            boundary.add(directed[0])
    return {(tuple(vertices[a].tolist()), tuple(vertices[b].tolist())) for a, b in boundary}


def build_prism_panels(*, length, beam, taper, draft, slope_x, slope_y, rotation,
                       origin, resolution, graded, max_panels):
    """Return ``(wet, lid)`` :class:`PanelMesh` pair for the tapered prism.

    Local frame: x along the length centred at mid-length, y across, z from the
    keel plane (0) up to the inclined waterline ``draft + slope_x*x + slope_y*y``.
    World points are ``origin + rotation @ local``; the waterline must lie on
    world z = 0 (verified to 1e-9 of the largest dimension before it is snapped
    to exactly 0). ``resolution = (ends, middle, across, vertical)``.
    """
    from anygeometry.marine_prism import WetPrism
    try:
        shape = WetPrism(length, beam, taper, draft, slope_x, slope_y, rotation, origin)
    except ValueError as exc:
        raise MarinePanelError(str(exc)) from exc
    return mesh_prism(shape, resolution=resolution, graded=graded, max_panels=max_panels)


def triangulate_convex(loops):
    """Fan tessellation for outward, convex polygon loops."""
    return np.asarray([(loop[0], a, b) for loop in loops
                       for a, b in zip(loop[1:], loop[2:])], dtype=np.uint32)


def nominal_resolution(shape, spacing):
    """Strip counts for nominal SI spacing along each local coordinate.

    Grading redistributes these intervals. Inclined edges, diagonals and
    the tapered shoulder can have greater lengths than this target.
    """
    from anygeometry.marine_prism import WetPrism
    from math import ceil, isfinite

    if (not isinstance(shape, WetPrism) or type(spacing) not in (float, int)
            or not isfinite(spacing) or spacing <= 0):
        raise MarinePanelError("Expected a wet prism and a positive finite nominal spacing")
    depth = max(shape.waterline_height(*xy) for xy in shape.plan)
    lengths = (shape.taper, shape.length-2*shape.taper, shape.beam, depth)
    if max(lengths)/spacing > 256:
        raise MarinePanelError("Spacing needs more than 256 strips. Choose a larger size.")
    return tuple(max(low, ceil(length/spacing)) for low, length in zip((1, 1, 2, 1), lengths))


def mesh_prism(shape, *, resolution, graded, max_panels, topology="quad_first"):
    """Discretise a validated ANYgeometry WetPrism."""
    from anygeometry.marine_prism import WetPrism
    if not isinstance(shape, WetPrism):
        raise MarinePanelError("Expected an ANYgeometry WetPrism")
    L, B, T, D = shape.length, shape.beam, shape.taper, shape.draft
    if type(graded) is not bool:
        raise MarinePanelError("graded must be a bool")
    try:
        ends, middle, across, vertical = resolution
    except (TypeError, ValueError):
        raise MarinePanelError("resolution must be (ends, middle, across, vertical)") from None
    total = panel_count(ends, middle, across, vertical)
    if type(max_panels) is not int or max_panels < 1:
        raise MarinePanelError("max_panels must be a positive integer")
    target = panel_count(ends, middle, across, vertical, topology=topology)
    if target > max_panels:
        raise MarinePanelError(f"Hull and lid need {target} panels, above the {max_panels} limit")

    scale = max(1., L, B, D)
    tol = 1e-9*scale
    if min(shape.waterline_height(*v) for v in shape.plan) <= tol:
        raise MarinePanelError("Hull is too shallow at part of its plan")

    stations = [*np.linspace(0, T, ends, endpoint=False),
                *np.linspace(T, L-T, middle, endpoint=False),
                *np.linspace(L-T, L, ends+1)]
    if graded:
        beam_nodes = -np.cos(np.linspace(0., np.pi, across+1))
        levels = (1-np.cos(np.linspace(0., np.pi, vertical+1)))/2

    def section(station):
        x, width = shape.section(station)
        ys = width*beam_nodes if graded else np.linspace(-width, width, across+1)

        def point(j, k):
            y = ys[j]
            height = shape.waterline_height(x, y)
            z = height*levels[k] if graded else height*k/vertical
            p = shape.world(x, y, z)
            if k == vertical:
                if abs(p[2]) > tol:
                    raise MarinePanelError("Waterline point is not on z=0")
                p[2] = 0.
            return p
        return dict(bottom=[point(j, 0) for j in range(across+1)],
                    top=[point(j, vertical) for j in range(across+1)],
                    s0=[point(0, k) for k in range(vertical+1)],
                    s1=[point(across, k) for k in range(vertical+1)])

    secs = [section(s) for s in stations]
    wet_p, lid_p = [], []
    for l, r in zip(secs, secs[1:]):
        for i in range(across):
            wet_p.append((l["bottom"][i], l["bottom"][i+1], r["bottom"][i+1], r["bottom"][i]))
            lid_p.append((l["top"][i], l["top"][i+1], r["top"][i+1], r["top"][i]))
        for i in range(vertical):
            wet_p.append((l["s0"][i], r["s0"][i], r["s0"][i+1], l["s0"][i+1]))
            wet_p.append((l["s1"][i], l["s1"][i+1], r["s1"][i+1], r["s1"][i]))
    if len(wet_p)+len(lid_p) != total:
        raise MarinePanelError("Unexpected hull and lid panel count")
    inside = shape.world(0., 0., D/2)
    wv, wf, ws = _assemble(wet_p, False, inside, scale)
    lv, lf, ls = _assemble(lid_p, True, inside, scale)

    if topology == "triangles":
        wf, ws = _split_quads(wv, wf, ws)
        lf, ls = _split_quads(lv, lf, ls)
        if len(wf)+len(lf) != target:
            raise MarinePanelError("Unexpected subdivision count")
    wet_boundary = _edges(wv, wf, ws, "wet")
    lid_boundary = _edges(lv, lf, ls, "lid")
    if wet_boundary != lid_boundary:
        raise MarinePanelError("Wet and lid waterline boundaries do not match")
    if any(p[2] != 0. for edge in wet_boundary for p in edge):
        raise MarinePanelError("Waterline boundary is not on z=0")
    return PanelMesh(wv, wf, ws), PanelMesh(lv, lf, ls)


def _split_quads(vertices, faces, sizes, *, avoid=()):
    """Split validated convex quads along the shorter diagonal in parent order."""
    triangles = []
    for row, n in zip(faces, sizes):
        a, b, c, d = row
        if n == 3:
            triangles.append((a, b, c))
            continue
        ac = vertices[a] - vertices[c]
        bd = vertices[b] - vertices[d]
        can_ac = (min(a, c), max(a, c)) not in avoid
        can_bd = (min(b, d), max(b, d)) not in avoid
        if not can_ac and not can_bd:
            raise MarinePanelError("No conforming diagonal for imported quad")
        if can_ac and (not can_bd or ac @ ac <= bd @ bd):
            triangles.extend(((a, b, c), (a, c, d)))
        else:
            triangles.extend(((b, c, d), (b, d, a)))
    return np.asarray(triangles, dtype=np.int64), np.full(len(triangles), 3, dtype=np.int64)


def refine_triangles(vertices, faces, *, max_panels):
    """One pass of uniform 1-to-4 linear triangle subdivision.

    Returns ``(vertices, faces)``: input vertices first and unchanged, then one
    midpoint per undirected edge in first-use order. Child faces keep the parent
    winding. Open boundaries are preserved (not closed or smoothed).
    """
    if type(max_panels) is not int or max_panels < 1:
        raise MarinePanelError("max_panels must be a positive integer")
    v = np.asarray(vertices)
    f = np.asarray(faces)
    if v.dtype.kind not in "fiu" or v.ndim != 2 or v.shape[1] != 3 or len(v) == 0:
        raise MarinePanelError("vertices must be a non-empty numeric (n, 3) array")
    if f.dtype.kind not in "iu" or f.ndim != 2 or f.shape[1] != 3 or len(f) == 0:
        raise MarinePanelError("faces must be a non-empty integer (m, 3) array")
    if 4*len(f) > max_panels:
        raise MarinePanelError(f"Refinement needs {4*len(f)} panels, above the {max_panels} limit")
    v = v.astype(np.float64)
    if not np.isfinite(v).all():
        raise MarinePanelError("vertices must be finite")
    if f.min() < 0 or f.max() >= len(v):
        raise MarinePanelError("face index out of range")
    f = f.astype(np.int64)
    seen_faces, uses = set(), {}
    for face in f:
        a, b, c = (int(i) for i in face)
        if len({a, b, c}) != 3:
            raise MarinePanelError("Degenerate face (repeated vertex)")
        key = tuple(sorted((a, b, c)))
        if key in seen_faces:
            raise MarinePanelError("Duplicate face")
        seen_faces.add(key)
        cross = np.cross(v[b]-v[a], v[c]-v[a])
        longest = max(np.linalg.norm(v[b]-v[a]), np.linalg.norm(v[c]-v[b]),
                      np.linalg.norm(v[a]-v[c]))
        if not np.linalg.norm(cross) > 1e-12*longest**2:
            raise MarinePanelError("Degenerate (zero-area or sliver) face")
        for p, q in ((a, b), (b, c), (c, a)):
            uses.setdefault((min(p, q), max(p, q)), []).append((p, q))
    for directed in uses.values():
        if len(directed) > 2:
            raise MarinePanelError("Non-manifold edge")
        if len(directed) == 2 and directed[0] != directed[1][::-1]:
            raise MarinePanelError("Incompatible shared-edge orientation")
    mid, new_vertices, out = {}, [], []

    def midpoint(p, q):
        key = (min(p, q), max(p, q))
        if key not in mid:
            mid[key] = len(v)+len(new_vertices)
            new_vertices.append(0.5*v[key[0]]+0.5*v[key[1]])
        return mid[key]

    for face in f:
        a, b, c = (int(i) for i in face)
        ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
        out += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return np.vstack([v, np.array(new_vertices)]), np.array(out, dtype=np.int64)


def index_wet_panels(panels, symmetry=(0, 0), *, triangles=False):
    """Expand declared reflection planes and index coincident corners exactly."""
    raw = np.asarray(panels)
    if (raw.ndim != 3 or raw.shape[1:] != (4, 3) or raw.dtype.kind not in "fiu"
            or not len(raw) or not np.isfinite(raw).all()):
        raise MarinePanelError("Expected finite four-corner panel records")
    if len(symmetry) != 2 or not set(symmetry) <= {0, 1}:
        raise MarinePanelError("Invalid symmetry")
    z = raw[:, :, 2]
    if np.any((z.min(axis=1) < 0) & (z.max(axis=1) > 0)):
        raise MarinePanelError("Panels cross the waterline. Split the source at z = 0 m before importing.")
    # Dry panels sharing an existing waterline edge are not part of the
    # wetted boundary. Never cut panels or accept a numerical lid here.
    if np.any((z == 0).all(axis=1)) or not np.any(z < 0):
        raise MarinePanelError("Choose a wetted body without a numerical lid")
    points = raw[z.min(axis=1) < 0].astype(float)
    for axis, reflect in enumerate(symmetry):
        if reflect:
            other = points[:, ::-1].copy()
            other[:, :, axis] *= -1.
            points = np.concatenate([points, other])
    coords, inverse = np.unique(points.reshape(-1, 3), axis=0, return_inverse=True)
    rows, sizes, seen = [], [], set()
    for ids in inverse.reshape(-1, 4):
        ids = [int(n) for n in ids]
        row = [n for i, n in enumerate(ids) if n != ids[i-1]]
        key = tuple(sorted(row))
        if len(set(row)) != len(row) or len(row) < 3 or key in seen:
            raise MarinePanelError("Repeated or degenerate panel. Check symmetry and corner order.")
        seen.add(key)
        sizes.append(len(row))
        rows.append(row+[-1]*(4-len(row)))
    faces = np.asarray(rows)[:, :max(sizes)]
    if triangles and max(sizes) == 4:
        # Reflected tip quads may have the same short diagonal on the
        # symmetry plane. Splitting both there makes a four-use edge.
        from collections import Counter
        pairs = Counter((min(a, b), max(a, b)) for row, n in zip(faces, sizes) if n == 4
                        for a, b in ((row[0], row[2]), (row[1], row[3])))
        avoid = {p for p, count in pairs.items() if count > 1}
        avoid.update((min(a, b), max(a, b)) for row, n in zip(faces, sizes)
                     for a, b in zip(row[:n], np.roll(row[:n], 1)))
        faces, sizes = _split_quads(coords, faces, sizes, avoid=avoid)
    boundary = _edges(coords, faces, sizes, "imported")
    if not boundary or any(p[2] != 0 for edge in boundary for p in edge):
        raise MarinePanelError("Expected an open wetted hull with boundary edges only at z = 0 m")
    return PanelMesh(coords, faces, sizes)
