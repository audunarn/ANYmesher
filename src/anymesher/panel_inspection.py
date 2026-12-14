"""Neutral panel-mesh inspection, diagnostics and quality. NumPy only, no Qt.

Meshes are duck-typed: ``vertices`` (n, 3), ``faces`` (m, w) padded with -1,
optional ``face_sizes``, ``mesh_hash`` and ``outward_normals_verified``. Every
figure here is a geometric diagnostic of the supplied panels. None of it is a
statement about solver suitability.
"""
from dataclasses import dataclass
import hashlib

import numpy as np

@dataclass(frozen=True)
class PanelArrays:
    vertices: np.ndarray            # (n, 3) float64
    faces: np.ndarray               # (m, w) int64, padded with -1
    sizes: np.ndarray               # (m,) int64
    mesh_hash: str
    outward_normals_verified: object  # bool or None when the source does not say


@dataclass(frozen=True)
class PanelGeometry:
    centroids: np.ndarray
    normals: np.ndarray             # unit, right-hand rule on the stored winding
    areas: np.ndarray
    edge_min: np.ndarray
    edge_max: np.ndarray
    edge_mean: np.ndarray
    edge_ratio: np.ndarray          # max / min edge, inf when an edge has no length
    warp: np.ndarray                # quad non-planarity relative to the mean edge
    degenerate: np.ndarray          # bool


def panel_arrays(mesh):
    """Validated private copy of a panel mesh. Raises ValueError when unusable."""
    try:
        if (np.asarray(mesh.vertices).dtype.kind not in "fiu"
                or (np.size(mesh.faces) and np.asarray(mesh.faces).dtype.kind not in "iu")):
            raise ValueError("Invalid panel data types")
        vertices = np.array(mesh.vertices, dtype=np.float64)
        faces = np.array(mesh.faces, dtype=np.int64)
    except (AttributeError, TypeError, ValueError):
        raise ValueError("Panel mesh needs numeric vertices and faces") from None
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Panel vertices must be finite (n, 3) coordinates")
    if faces.size == 0:
        faces = faces.reshape(0, 4)
    if faces.ndim != 2 or faces.shape[1] < 3:
        raise ValueError("Panel faces must be a padded (m, 3 or more) array")
    sizes = getattr(mesh, "face_sizes", None)
    if sizes is not None and np.size(sizes) and np.asarray(sizes).dtype.kind not in "iu":
        raise ValueError("Panel sizes must be integers")
    sizes = (faces >= 0).sum(axis=1) if sizes is None else np.array(sizes, dtype=np.int64)
    if sizes.shape != (len(faces),) or ((sizes < 3) | (sizes > faces.shape[1])).any():
        raise ValueError("Panel sizes must be between 3 and the face width")
    active = np.arange(faces.shape[1])[None, :] < sizes[:, None]
    valid = np.where(active, (faces >= 0) & (faces < len(vertices)), faces == -1)
    if not valid.all():
        raise ValueError("Panel faces reference missing vertices or are padded inconsistently")
    flag = getattr(mesh, "outward_normals_verified", None)
    return PanelArrays(vertices, faces, sizes, str(getattr(mesh, "mesh_hash", "") or ""),
                       None if flag is None else bool(flag))


def _next(p):
    width = p.faces.shape[1]
    return (np.arange(width)[None, :] + 1) % p.sizes[:, None]


def panel_geometry(p):
    m, w = p.faces.shape
    if m == 0:
        zero, vec = np.zeros(0), np.zeros((0, 3))
        return PanelGeometry(vec, vec, zero, zero, zero, zero, zero, zero, zero.astype(bool))
    active = np.arange(w)[None, :] < p.sizes[:, None]
    pts = p.vertices[np.where(active, p.faces, 0)]
    centroid = (pts*active[..., None]).sum(axis=1)/p.sizes[:, None]
    rel = (pts - centroid[:, None, :])*active[..., None]
    rel_next = np.take_along_axis(rel, _next(p)[..., None], axis=1)
    vector = np.cross(rel, rel_next).sum(axis=1)/2
    area = np.linalg.norm(vector, axis=1)
    normals = np.divide(vector, area[:, None], out=np.zeros_like(vector), where=area[:, None] > 0)
    # Signed triangle moments about the vertex mean, projected onto
    # the Newell normal. Gives exact planar trapezoid centroids.
    weights = np.einsum("ijk,ik->ij", np.cross(rel, rel_next), normals)
    moment = np.einsum("ij,ijk->ik", weights, rel + rel_next)
    centroid += np.divide(moment, 6*area[:, None], out=np.zeros_like(moment), where=area[:, None] > 0)
    edge = np.linalg.norm(rel_next - rel, axis=2)
    emin = np.where(active, edge, np.inf).min(axis=1)
    emax = np.where(active, edge, -np.inf).max(axis=1)
    emean = (edge*active).sum(axis=1)/p.sizes
    ratio = np.divide(emax, emin, out=np.full(m, np.inf), where=emin > 0)
    warp = np.zeros(m)
    if w >= 4:
        axis = np.cross(rel[:, 2] - rel[:, 0], rel[:, 3] - rel[:, 1])
        length = np.linalg.norm(axis, axis=1)
        offset = np.abs(((rel[:, 1] - rel[:, 0])*axis).sum(axis=1))
        offset = np.divide(offset, length, out=np.zeros(m), where=length > 0)
        warp = np.where(p.sizes == 4, np.divide(offset, emean, out=np.zeros(m), where=emean > 0), 0.)
    keys = np.where(active, p.faces, -1 - np.arange(w)[None, :])
    keys.sort(axis=1)
    repeated = (keys[:, 1:] == keys[:, :-1]).any(axis=1)
    sliver = area <= 1e-9*np.square(emax)
    return PanelGeometry(centroid, normals, area, emin, emax, emean, ratio, warp,
                         repeated | (emin <= 0) | sliver)


def triangulate(p):
    """Fan triangles (k, 3) and the owning panel index of each. Interior diagonals stay internal."""
    tri, owner = [], []
    for j in range(1, p.faces.shape[1] - 1):
        rows = np.flatnonzero(p.sizes >= j + 2)
        tri.append(p.faces[rows][:, [0, j, j + 1]])
        owner.append(rows)
    if not tri or not sum(len(t) for t in tri):
        return np.zeros((0, 3), np.int64), np.zeros(0, np.int64)
    return np.concatenate(tri), np.concatenate(owner)


def edge_table(p):
    """Unique panel-boundary edges (k, 2) and how many panels use each."""
    active = np.arange(p.faces.shape[1])[None, :] < p.sizes[:, None]
    a = p.faces[active]
    b = np.take_along_axis(p.faces, _next(p), axis=1)[active]
    if not len(a):
        return np.zeros((0, 2), np.int64), np.zeros(0, np.int64)
    return np.unique(np.sort(np.column_stack((a, b)), axis=1), axis=0, return_counts=True)


def boundary_edges(p):
    """Real panel boundaries only. Quad diagonals are never produced."""
    return edge_table(p)[0]


def panel_outline(p, index):
    ids = p.faces[index, :p.sizes[index]]
    return np.column_stack((ids, np.roll(ids, -1)))


def normal_needles(p, g, length=.6):
    """Thin triangles from each panel centre along its normal. Returns (positions, triangles)."""
    keep = np.flatnonzero((g.areas > 0) & ~g.degenerate)
    if not len(keep):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    centre, normal = g.centroids[keep], g.normals[keep]
    reach = (length*g.edge_mean[keep])[:, None]
    first = p.vertices[p.faces[keep, 0]] - centre
    side = first - (first*normal).sum(axis=1)[:, None]*normal
    size = np.linalg.norm(side, axis=1)[:, None]
    side = np.divide(side, size, out=np.zeros_like(side), where=size > 0)
    half = .06*reach*side
    positions = np.concatenate((centre - half, centre + half, centre + reach*normal))
    k = len(keep)
    return positions, np.column_stack((np.arange(k), np.arange(k, 2*k), np.arange(2*k, 3*k)))


def content_hash(p):
    digest = hashlib.sha256()
    for part in (p.vertices.astype("<f8"), p.faces.astype("<i8"), p.sizes.astype("<i8")):
        digest.update(str(part.shape).encode())
        digest.update(part.tobytes())
    return digest.hexdigest()


def _stats(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return dict(min=None, mean=None, max=None)
    return dict(min=float(values.min()), mean=float(values.mean()), max=float(values.max()))


def quality(p, g=None):
    g = panel_geometry(p) if g is None else g
    edges, uses = edge_table(p)
    active = np.arange(p.faces.shape[1])[None, :] < p.sizes[:, None]
    used = len(np.unique(p.faces[active]))
    return dict(
        panels=len(p.faces), triangles=int((p.sizes == 3).sum()), quads=int((p.sizes == 4).sum()),
        other=int((p.sizes > 4).sum()), vertices=len(p.vertices), unused_vertices=len(p.vertices) - used,
        area=dict(_stats(g.areas), total=float(g.areas.sum())), edge_length=_stats(g.edge_mean),
        shortest_edge=_stats(g.edge_min), longest_edge=_stats(g.edge_max),
        edge_ratio=_stats(g.edge_ratio), warp_max=float(g.warp.max()) if len(g.warp) else 0.,
        degenerate=int(g.degenerate.sum()), unique_edges=len(edges),
        free_edges=int((uses == 1).sum()), shared_edges=int((uses == 2).sum()),
        nonmanifold_edges=int((uses > 2).sum()), mesh_hash=p.mesh_hash,
        content_hash=content_hash(p), outward_normals_verified=p.outward_normals_verified)


def panel_details(p, g, index):
    """Plain data for one panel. ``index`` is zero-based, ``id`` is one-based."""
    if not 0 <= index < len(p.faces):
        raise IndexError("Panel id out of range")
    ids = p.faces[index, :p.sizes[index]]
    pts = p.vertices[ids]
    edges = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    return dict(id=index + 1, sides=int(p.sizes[index]), vertex_ids=ids.tolist(),
                vertices=pts.tolist(), centroid=g.centroids[index].tolist(),
                normal=g.normals[index].tolist(), area=float(g.areas[index]),
                edge_lengths=edges.tolist(), edge_ratio=float(g.edge_ratio[index]),
                warp=float(g.warp[index]), degenerate=bool(g.degenerate[index]))


def inspection_record(p, role):
    g = panel_geometry(p)
    return dict(
        role=role, mesh_hash=p.mesh_hash, content_hash=content_hash(p),
        outward_normals_verified=p.outward_normals_verified,
        vertices=p.vertices.tolist(),
        panel_ids=list(range(1, len(p.faces) + 1)),
        faces=[row[:n].tolist() for row, n in zip(p.faces, p.sizes)],
        normals=g.normals.tolist(), centroids=g.centroids.tolist(), areas=g.areas.tolist(),
        degenerate=g.degenerate.tolist(), quality=quality(p, g))
