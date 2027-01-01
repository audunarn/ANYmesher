"""Plates that end in, or pass through, a NURBS shell: which selections have such a joint, and what is proved for them.

The owner's local approximation field has no proof for two faces that meet at an angle along a section edge, so it refuses
every selection with such a joint. A selection with one uses one common error for all its faces instead (``scale``), and two
things are proved in place of the field's clearance:

* faces without a common edge are farther apart than twice the error, so their approximations cannot meet
  (``require_unjoined_faces_apart``, before anything is meshed);
* the shell elements of the finished mesh meet in their common nodes and edges only (``require_elements_apart``).
  Beams are not looked at, here as in every other mesh: a member that crosses a face is a matter of the model.

Both fail closed: what is not proved is refused.
"""
from itertools import combinations

import numpy as np

from .errors import MeshError
from ._stage_cancellation import check_stage

_EPS = 2.0**-52
_CHUNK = 1 << 14


def section_joint_edges(geometry, faces):
    """The section edges that a flat face and a NURBS face among ``faces`` have in common."""
    from anygeometry import Plane
    from anygeometry.nurbs import NurbsSurface
    from anygeometry.support_curves import PlaneNurbsCurve
    from ._material_region_binding import straight_source_plane
    around = {}
    for face in faces:
        record = geometry.faces[face]
        for loop in (record.loop, *record.holes):
            for use in loop:
                if type(geometry.edges[use.edge].curve) is PlaneNurbsCurve:
                    flat = type(record.surface) is Plane or straight_source_plane(geometry, face)
                    around.setdefault(int(use.edge), set()).add(
                        'flat' if flat else 'nurbs' if type(record.surface) is NurbsSurface else 'other')
    return tuple(sorted(edge for edge, kinds in around.items() if {'flat', 'nurbs'} <= kinds))


def require_unjoined_faces_apart(geometry, faces, error, cancellation_check=None, *, around=None):
    """Prove every two of ``faces`` without a common edge farther apart than twice ``error``; the number of such pairs.

    ``around``: more faces that ``faces`` must keep clear of. One with an edge of ``faces`` is refused: how its elements
    meet theirs is only checked in one mesh.
    Each point of an accepted cell is within ``error`` of its own face, so their meshes cannot touch. The owner's proof
    takes a face by its edges, and says that its surface can lie outside by the surface residual for the size of that
    face, or twice that; this is added for each of the two."""
    from anygeometry._whole_face_reach import apart
    edges = {face: {int(use.edge) for loop in (geometry.faces[face].loop, *geometry.faces[face].holes) for use in loop}
             for face in faces}
    selected = set(faces)
    edges.update((face, {int(use.edge) for loop in (geometry.faces[face].loop, *geometry.faces[face].holes) for use in loop})
                 for face in around or () if face not in selected)
    bodies, pairs = {}, 0
    for first, second in combinations(sorted(edges), 2):
        if not selected.intersection((first, second)):
            continue
        if edges[first] & edges[second]:
            if not selected.issuperset((first, second)):
                raise MeshError(f'faces {first} and {second} have a common edge and must be meshed together beside a '
                                'plate-to-shell joint')
            continue
        check_stage(cancellation_check, 'clearance of faces without a common edge')
        for face in (first, second):
            if face not in bodies:
                bodies[face] = _body(geometry, face)
        (one, off), (two, beside) = bodies[first], bodies[second]
        if one is None or two is None or not apart(one, two, 2*(float(error)+off+beside)*(1+1e-12), lambda: check_stage(
                cancellation_check, 'clearance of faces without a common edge')):
            raise MeshError(f'faces {first} and {second} have no common edge and are not proved farther apart than twice the '
                            f'approximation error {float(error):.6g}; a smaller geometry_approximation_error may be needed')
        pairs += 1
    return pairs


def _body(geometry, face):
    """The owner's body of a face, and the surface residual for its size."""
    from anygeometry._whole_face_reach import face_body
    residual = 0.
    while True:
        # the size is known from the body, and the body asks for the residual: larger ones until it covers its own size
        body = face_body(geometry, face, residual)[0]
        if body is None:
            return None, residual
        needed = float(geometry.tolerance.effective_surface_residual(float(np.linalg.norm(np.subtract(*body.box)))))
        if needed <= residual:
            return body, residual
        residual = needed*(1+1e-6)


def require_elements_apart(mesh, cancellation_check=None):
    """Prove that no two shell elements of ``mesh`` meet anywhere but in the nodes and edges they share; the pairs examined.

    An element is taken as the hull of its corners, which holds the triangle, or every surface through a warped four-sided
    one. Two hulls meet only in their common corners when a plane through these has all other corners of one strictly on
    one side and those of the other strictly on the other. The search for the plane is float64 and only proposes; the
    signs are decided with a bound of every rounding error."""
    corners = {int(k): tuple(map(int, v)) for rows in (mesh.tris, mesh.quads) for k, v in rows.items()}
    if any(len(row) not in (3, 4) or len(set(row)) != len(row) for row in corners.values()):
        raise MeshError('element clearance beside a plate-to-shell joint needs linear elements with distinct corners')
    if len(corners) < 2:
        return 0
    names = np.array(sorted(corners))
    nodes = sorted({node for row in corners.values() for node in row})
    at = {node: i for i, node in enumerate(nodes)}
    points = np.array([[float(x) for x in mesh.nodes[node]] for node in nodes])
    if not np.isfinite(points).all():
        raise MeshError('element clearance needs finite nodes')
    # a triangle repeats its last corner
    table = np.array([[at[n] for n in (corners[k]+corners[k][-1:])[:4]] for k in names.tolist()])
    low, high = points[table].min(axis=1), points[table].max(axis=1)
    examined = 0
    for one, two in _near(low, high):
        check_stage(cancellation_check, 'element clearance')
        examined += len(one)
        bad = ~_only_common(points, table[one], table[two])
        if bad.any():
            k = int(np.flatnonzero(bad)[0])
            raise MeshError(f'elements {names[one[k]]} and {names[two[k]]} are not proved to meet in their common nodes only '
                            'beside a plate-to-shell joint')
    return examined


def has_section_joints(mesh):
    """Whether ``mesh`` was accepted by ``require_elements_apart`` as a whole."""
    record = getattr(mesh, 'hybrid_diagnostics', None) or {}
    approximation = record.get('geometry_approximation') if hasattr(record, 'get') else None
    return hasattr(approximation, 'get') and approximation.get('section_joints') is not None


def _near(low, high):
    """Index pairs of closed boxes that meet, in chunks: a sweep along the axis with the fewest candidates."""
    best = None
    for axis in range(3):
        order = np.argsort(low[:, axis], kind='stable')
        last = np.searchsorted(low[order, axis], high[order, axis], side='right')
        count = last-np.arange(len(order))-1
        if best is None or count.sum() < best[2].sum():
            best = order, axis, count
    order, axis, count = best
    others = [a for a in range(3) if a != axis]
    ends = np.cumsum(count)
    start = 0
    while start < len(order):
        stop = max(start+1, int(np.searchsorted(ends, (ends[start-1] if start else 0)+64*_CHUNK, side='right')))
        rows = np.arange(start, stop)
        one = np.repeat(rows, count[rows])
        offset = np.arange(len(one))-np.repeat(np.cumsum(count[rows])-count[rows], count[rows])
        a, b = order[one], order[one+1+offset]
        meet = np.all((low[a][:, others] <= high[b][:, others]) & (low[b][:, others] <= high[a][:, others]), axis=1)
        a, b = a[meet], b[meet]
        for k in range(0, len(a), _CHUNK):
            yield a[k:k+_CHUNK], b[k:k+_CHUNK]
        start = stop


def _only_common(points, first, second):
    """Per pair of corner rows: proved to meet in their common corners only."""
    same = first[:, :, None] == second[:, None, :]
    distinct = np.ones(first.shape, dtype=bool)                                 # not the repeated corner of a triangle
    distinct[:, 3] = first[:, 3] != first[:, 2]
    shared = same.any(axis=2) & distinct
    number = shared.sum(axis=1)
    # two opposite corners of a four-sided element: the way between them is inside its hull, not an edge of it
    other = same.any(axis=1)
    other[:, 3] &= second[:, 3] != second[:, 2]
    number[(number == 2) & (_opposite(shared, first) | _opposite(other, second))] = 9
    good = np.zeros(len(first), dtype=bool)
    for count, proof in ((0, _apart), (1, _apart_at_a_corner), (2, _apart_at_an_edge)):
        rows = np.flatnonzero(number == count)                                  # three common corners or two opposite ones: never proved
        if len(rows):
            good[rows] = proof(points, first[rows], second[rows], shared[rows])
    return good


def _opposite(shared, rows):
    return (rows[:, 3] != rows[:, 2]) & (shared[:, 0] & shared[:, 2] | shared[:, 1] & shared[:, 3])


def _apart(points, first, second, _shared):
    a, b = points[first], points[second]
    apart = (a[:, :, None]-b[:, None, :]).reshape(len(a), 16, 3)
    good = np.zeros(len(a), dtype=bool)
    # directions that usually do: the axes, the normals, the way between the middles
    normal = lambda p: np.cross(p[:, 2]-p[:, 0], p[:, 3]-p[:, 1])
    corner = lambda p: np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])
    ways = np.stack([*(np.broadcast_to(axis, (len(a), 3)) for axis in np.eye(3)), normal(a), normal(b), corner(a), corner(b),
                     a.mean(axis=1)-b.mean(axis=1)], axis=1)
    good |= _one_side(ways, apart) | _one_side(-ways, apart)
    rest = np.flatnonzero(~good)
    for k in range(0, len(rest), 256):
        part = rest[k:k+256]
        good[part] = _one_side(_nearest(apart[part]), apart[part])
    return good


def _apart_at_a_corner(points, first, second, shared):
    rows, column = np.arange(len(first)), shared.argmax(axis=1)
    node = first[rows, column]
    legs = _legs(points, first, second, node[:, None], points[node])
    return _one_side(_nearest(_unit(legs)), legs)


def _apart_at_an_edge(points, first, second, shared):
    rows, one = np.arange(len(first)), shared.argmax(axis=1)
    rest = shared.copy()
    rest[rows, one] = False
    ends = first[rows, one], first[rows, rest.argmax(axis=1)]
    edge = points[ends[1]]-points[ends[0]]
    legs = _legs(points, first, second, np.stack(ends, axis=1), points[ends[0]])
    along = _unit(edge)[:, None]
    flat = legs-(legs*along).sum(axis=2, keepdims=True)*along                   # seen along the edge
    ways = _nearest(_unit(flat))
    # the plane holds the edge exactly: spanned by it and ``span``, whatever ``span`` is
    span = np.cross(ways, edge[:, None])
    return _one_side_of_edge(edge, span, legs)


def _legs(points, first, second, common, origin):
    """The vectors from ``origin`` to the corners that are not common: as they are for one, reversed for the other. The
    place of a common corner is taken by a leg of the same element."""
    out = []
    for row, sign in ((first, 1.), (second, -1.)):
        free = ~(row[:, :, None] == common[:, None, :]).any(axis=2)
        fill = row[np.arange(len(row)), free.argmax(axis=1)]                    # with at most two common there is one
        out.append(sign*(points[np.where(free, row, fill[:, None])]-origin[:, None]))
    return np.concatenate(out, axis=1)


def _unit(vectors):
    length = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors/np.where(length > 0, length, 1.)


def _nearest(vectors):
    """Directions with a positive product with all ``vectors`` when there are any: the point of their hull nearest to the
    origin is one, and it is the nearest point of a corner, a line or a plane through up to three of them."""
    count = vectors.shape[1]
    found = [vectors]
    i, j = np.array(list(combinations(range(count), 2))).T
    a, d = vectors[:, i], vectors[:, j]-vectors[:, i]
    square = (d*d).sum(axis=2, keepdims=True)
    found.append(a-(a*d).sum(axis=2, keepdims=True)/np.where(square > 0, square, 1.)*d)
    i, j, k = np.array(list(combinations(range(count), 3))).T
    a = vectors[:, i]
    normal = np.cross(vectors[:, j]-a, vectors[:, k]-a)
    square = (normal*normal).sum(axis=2, keepdims=True)
    found.append((a*normal).sum(axis=2, keepdims=True)/np.where(square > 0, square, 1.)*normal)
    return np.concatenate(found, axis=1)


def _one_side(ways, legs):
    """Whether one of ``ways`` certainly has a positive product with every leg (a difference of two nodes, rounded once)."""
    value = np.einsum('pwi,pli->pwl', ways, legs)
    bound = 8*_EPS*np.einsum('pwi,pli->pwl', np.abs(ways), np.abs(legs))+1e-290
    return (value > bound).all(axis=2).any(axis=1)


def _one_side_of_edge(edge, span, legs):
    """The same for the planes through the edge and ``span``, by the determinant of edge, span and leg."""
    e, m, d = edge[:, None, None], span[:, :, None], legs[:, None]
    turn = ((1, 2, 0), (2, 0, 1), (0, 1, 2))
    value = sum((e[..., i]*m[..., j]-e[..., j]*m[..., i])*d[..., k] for i, j, k in turn)
    size = sum((np.abs(e[..., i]*m[..., j])+np.abs(e[..., j]*m[..., i]))*np.abs(d[..., k]) for i, j, k in turn)
    # products of short edges can vanish before a long leg multiplies what they have lost
    bound = 16*_EPS*size+1e-300*np.abs(d).sum(axis=-1)+1e-290
    return ((value > bound).all(axis=2) | (value < -bound).all(axis=2)).any(axis=1)
