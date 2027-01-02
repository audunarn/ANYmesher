"""Mapped (transfinite) meshing of Coons faces.

Node generation order is what guarantees conformity, so it is fixed:

1. one node per used vertex,
2. ``n - 1`` interior nodes per edge, stored in the edge's own direction,
3. face interior nodes from the Coons blend.

Faces look their boundary nodes up from the vertex and edge registries and
reverse the list when they traverse an edge backwards.  Neighbouring faces
therefore share the very same node objects, and coincident-node merging with a
tolerance is never needed.

The face interior is the transfinite (Coons) blend of the four boundary sides::

    P(u,v) = (1-v)A(u) + v C(u) + (1-u)D(v) + u B(v)
             - [(1-u)(1-v)P00 + u(1-v)P10 + u v P11 + (1-u)v P01]

Evaluated on the boundary this reproduces the boundary node positions exactly,
so the blend never moves a node off its curve.
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np

from anygeometry.entities import OrientedEdge
from anygeometry.model import GeometryModel
from anygeometry.structural import AttachmentTargetKind

from ._mapped_fold import grid_folds
from ._support_departure import refuse_departure, refuse_single_rim
from ._surface_fit import fit_to_surface
from .errors import MeshError
from .mesh import Coupling, Mesh, _NATIVE_MESH_CLASS, _NATIVE_MESH_NAMESPACE
from .refinement import Refinement, SizeField
from .seeding import Seeding, edge_distribution, solve_seeding

__all__ = [
    "ELEMENT_ORDERS",
    "coons_grid",
    "generate_mesh",
    "nodal_normals",
]

# Linear is Q4 shells and 2-node beams; quadratic is 8-node serendipity shells
# and 3-node beams.  The solver also has an experimental reduced-integration
# Q8R, which is not offered here: it is qualified for full integration only,
# and an element that is experimental in the solver would be no less
# experimental for being reachable from a menu.
ELEMENT_ORDERS: Tuple[str, ...] = ("linear", "quadratic")


def coons_grid(
    side_a: np.ndarray,
    side_b: np.ndarray,
    side_c: np.ndarray,
    side_d: np.ndarray,
) -> np.ndarray:
    """Blend four boundary polylines into a grid of positions.

    ``side_a`` and ``side_c`` run along ``u`` at ``v = 0`` and ``v = 1``;
    ``side_d`` and ``side_b`` run along ``v`` at ``u = 0`` and ``u = 1``.  The
    result has shape ``(len(side_a), len(side_b), 3)`` and reproduces the four
    boundaries exactly.

    This is shared by the mesher and by display tessellation so a face is never
    drawn as a different surface from the one that gets meshed.
    """

    side_a = np.asarray(side_a, dtype=float)
    side_b = np.asarray(side_b, dtype=float)
    side_c = np.asarray(side_c, dtype=float)
    side_d = np.asarray(side_d, dtype=float)
    if side_a.shape != side_c.shape or side_b.shape != side_d.shape:
        raise MeshError("opposite sides must have the same number of points")

    n_u = side_a.shape[0] - 1
    n_v = side_b.shape[0] - 1
    u = np.linspace(0.0, 1.0, n_u + 1).reshape(-1, 1, 1)
    v = np.linspace(0.0, 1.0, n_v + 1).reshape(1, -1, 1)

    corner_00 = side_a[0]
    corner_10 = side_a[-1]
    corner_11 = side_c[-1]
    corner_01 = side_c[0]

    return (
        (1.0 - v) * side_a[:, None, :]
        + v * side_c[:, None, :]
        + (1.0 - u) * side_d[None, :, :]
        + u * side_b[None, :, :]
        - (
            (1.0 - u) * (1.0 - v) * corner_00
            + u * (1.0 - v) * corner_10
            + u * v * corner_11
            + (1.0 - u) * v * corner_01
        )
    )


def generate_mesh(
    geometry: GeometryModel,
    *,
    target_size: float,
    overrides: Mapping[int, int] | None = None,
    beam_edges: Iterable[int] = (),
    beam_offsets: Mapping[int, float | Sequence[float]] | None = None,
    face_ids: Iterable[int] | None = None,
    seeding: Seeding | None = None,
    refinements: Iterable[Refinement] = (),
    order: str = "linear",
    mapped_kernel: str = "python",
    _independent_beams: bool = True,
    _beam_shell: Mesh | None = None,
) -> Mesh:
    """Mesh the faces of a geometry model, plus any edges carrying beams.

    ``beam_offsets`` gives a stiffener an eccentricity. A scalar stands the
    nodes off along the attached plate normal (the historical contract); a
    three-vector gives the exact global offset from the attachment line. Both
    forms create kinematic couplings back to the plating.

    ``refinements`` are local size zones: the seeding integrates the resulting
    size field along each edge, and node placement follows the same field, so
    the counts and the positions cannot disagree.

    ``order`` picks Q4 and 2-node beams or Q8 and 3-node beams.  A quadratic
    mesh has the same *elements* as a linear one at the same division counts,
    with mid-side nodes added -- so element counts stay comparable and only the
    interpolation improves.

    Set *mapped_kernel* to "native" to require the optional C++ station,
    blend and connectivity kernels. The default "python" uses NumPy.
    """

    kernels = None
    if mapped_kernel == "native":
        from . import _mapped_cpp

        _mapped_cpp.require()
        kernels = _mapped_cpp
    elif mapped_kernel != "python":
        raise MeshError(f"unknown mapped kernel {mapped_kernel!r}")

    if order not in ELEMENT_ORDERS:
        raise MeshError(
            f"unknown element order {order!r}; expected one of "
            f"{', '.join(ELEMENT_ORDERS)}"
        )

    faces = (
        list(geometry.faces)
        if face_ids is None
        else list(dict.fromkeys(int(f) for f in face_ids))
    )
    for face_id in faces:
        if face_id not in geometry.faces:
            raise MeshError(f"no face {face_id}")
        face = geometry.faces[face_id]
        if len(face.corners) != 4:
            refuse_single_rim(geometry, face_id)
            raise MeshError(
                f"face {face_id} has no four-side mapped parameterization; "
                "partition it first (triangle_to_quads handles triangles)"
            )
        if getattr(face, "holes", ()):
            raise MeshError(
                f"face {face_id} has trimmed holes; decompose it into mapped "
                "patches before using the built-in quad backend"
            )
        refuse_departure(geometry, face_id)

    beam_edge_ids = list(dict.fromkeys(int(e) for e in beam_edges))
    for edge_id in beam_edge_ids:
        if edge_id not in geometry.edges:
            raise MeshError(f"no edge {edge_id}")
    if order == "quadratic":
        _refuse_curved_beams(geometry, beam_edge_ids)

    active_edges: List[int] = []
    for face_id in faces:
        for item in geometry.faces[face_id].loop:
            active_edges.append(item.edge)
    active_edges.extend(beam_edge_ids)
    active_edges = list(dict.fromkeys(active_edges))
    if not active_edges:
        raise MeshError("nothing to mesh: no faces and no beam edges")

    if seeding is None:
        seeding = solve_seeding(
            geometry,
            size_field=SizeField(geometry, target_size, refinements),
            overrides=overrides,
            edge_ids=active_edges,
        )
    else:
        # An attachment station may add a division on an independent beam.
        # Never mutate a caller-owned seeding object to record that addition.
        seeding = Seeding(dict(seeding.divisions), seeding.sweeps,
                          dict(seeding.classes), seeding.size_field)
    size_field = seeding.size_field or SizeField(geometry, target_size)

    source_shell_edges = {
        int(use.edge)
        for face in geometry.faces.values()
        for loop in (face.loop, *face.holes)
        for use in loop
    }
    from .boundary import MemberRegistry
    from .meshing_view import GeometryMeshingView
    member_registry = MemberRegistry(GeometryMeshingView(geometry))
    attachment_stations: dict[int, set[float]] = {}
    for attachment in geometry.attachments.values():
        if attachment.member_id is None or not attachment.member_range.is_point:
            continue
        location = member_registry.locate(attachment.member_id, attachment.member_range.start)
        edge_id, parameter = location.span.edge_id, location.edge_parameter
        if edge_id in beam_edge_ids and edge_id not in source_shell_edges and 0.0 < parameter < 1.0:
            attachment_stations.setdefault(edge_id, set()).add(float(parameter))

    mesh = Mesh(
        geometry_model_id=geometry.model_id,
        geometry_revision=geometry.revision,
        seeding=seeding,
        order=order,
    )
    next_node = _Counter()
    next_element = _Counter()

    _build_vertex_nodes(geometry, mesh, active_edges, next_node)
    _build_edge_nodes(
        geometry, mesh, active_edges, seeding, size_field, next_node,
        midpoint_edges=frozenset(beam_edge_ids) - source_shell_edges,
        required_corners=attachment_stations,
        kernels=kernels,
    )
    for face_id in faces:
        _build_face(geometry, mesh, face_id, next_node, next_element, kernels=kernels)

    offsets = dict(beam_offsets or {})
    offset_registry: dict[tuple[int, tuple[str, str, str]], int] = {}
    shell_normals = None
    # Shell connectivity is complete here. Native beam/offset builders append
    # only nodes, beams and couplings, so one membership index is sufficient.
    # Populate it lazily at the original first per-beam scan, preserving earlier
    # validation/refusal order. Custom producers keep the original scan path.
    shell_node_cache: list[set[int]] | None = (
        [] if _native_beam_phase(geometry, mesh)
        and all(_plain_offset(value) for value in offsets.values()) else None
    )
    for edge_id in beam_edge_ids:
        if shell_node_cache is not None and not _native_beam_phase(geometry, mesh):
            shell_node_cache = None
        offset = offsets.get(edge_id, 0.0)
        offset_array = np.asarray(offset, dtype=float)
        if offset_array.ndim > 1 or offset_array.size not in (1, 3):
            raise MeshError(
                f"beam offset for line {edge_id} must be a scalar or 3-vector"
            )
        if not np.all(np.isfinite(offset_array)):
            raise MeshError(f"beam offset for line {edge_id} must be finite")
        if np.any(offset_array != 0.0):
            station_normals = None
            if (_beam_shell is not None and offset_array.size == 1
                    and edge_id in _beam_shell.nodes_of_edge):
                # The beam-only mesh has no incident cells. Use the same
                # ordered edge correspondence as the subsequent checked merge,
                # before the displacement registry decides which nodes coincide.
                if shell_normals is None:
                    # Avoid running custom conversions ahead of validation.
                    stations = {
                        node for edge in beam_edge_ids if edge in offsets
                        if (not _plain_offset(offsets[edge]) or
                            (np.size(offsets[edge]) == 1 and np.any(offsets[edge])))
                        for node in _beam_shell.nodes_of_edge.get(edge, ())
                    }
                    shell_normals = nodal_normals(
                        _beam_shell, include_triangles=True,
                        element_owner_normals=_owner_normals_around(
                            geometry, _beam_shell, sorted(stations), edge_id),
                    )
                chain = _beam_shell.nodes_of_edge[edge_id]
                if mesh.order == "linear" and _beam_shell.is_quadratic:
                    chain = chain[::2]  # curved B3 promotion uses corners only
                if len(chain) != len(mesh.nodes_of_edge[edge_id]):
                    raise MeshError(f"edge {edge_id} has mismatched shell/beam stations")
                station_normals = {
                    n: shell_normals[s] for n, s in zip(mesh.nodes_of_edge[edge_id], chain)
                    if s in shell_normals
                }
            _build_offset_nodes(
                geometry,
                mesh,
                edge_id,
                offset,
                next_node,
                offset_registry,
                **({"station_normals": station_normals} if station_normals is not None else {}),
            )
        if shell_node_cache is not None and _native_beam_phase(geometry, mesh):
            _build_beam(mesh, edge_id, next_element, _shell_node_cache=shell_node_cache)
        else:
            shell_node_cache = None
            _build_beam(mesh, edge_id, next_element)

    if _independent_beams and beam_edge_ids:
        # Beams whose own size differs from the shell chain they sit on are
        # rebuilt on their own stations (hybrid runs this after native faces
        # instead, and passes ``_independent_beams=False``).
        from ._independent_beams import apply_independent_beams

        apply_independent_beams(
            geometry, mesh, beam_edge_ids, size_field, offsets, source_shell_edges
        )
    return mesh





def _refuse_curved_beams(
    geometry: GeometryModel, beam_edge_ids: Sequence[int]
) -> None:
    """A quadratic beam on a curve is refused, because the solver refuses it.

    ANYfeSolver's 3-node beam is straight-sided: it requires the middle node at
    the chord midpoint and rejects anything else, since a displaced mid node
    is not a curved-beam definition.  Mid-side nodes here are placed *on the
    curve*, which is right for a Q8 shell edge and wrong for a B3.  Catching it
    at mesh time names the line and costs nothing; leaving it to the solver
    would spend the assembly first and name only an element number.
    """

    from anygeometry.curves import Straight

    curved = [
        edge_id
        for edge_id in beam_edge_ids
        if not isinstance(geometry.edges[edge_id].curve, Straight)
    ]
    if curved:
        raise MeshError(
            f"line(s) {curved} carry a beam and are curved, but a quadratic "
            "mesh would put 3-node beams on them and the solver's B3 is "
            "straight-sided. Split the curve into straight segments, or mesh "
            "this model with order='linear'."
        )


def oriented_shell_normal_contributions(
    mesh: Mesh,
    *,
    element_owner_normals: Mapping[int, Sequence[float]] | None = None,
    include_triangles: bool | None = None,
):
    """Yield ``(element_id, nodes, unit_normal)`` for every shell element.

    This is the per-element term that :func:`nodal_normals` sums, in the same
    order: the corner-diagonal (Q4) or edge (T3) normal, flipped onto its
    owner side when an owner normal is given.  Degenerate elements and, unless
    enabled, triangles are skipped exactly as there.
    """

    owners = {} if element_owner_normals is None else element_owner_normals
    use_triangles = bool(owners) if include_triangles is None else bool(include_triangles)
    for element_id, nodes in mesh.shells.items():
        # The diagonals come from the corners; a mid-side node would not
        # describe the element's plane. But every node of the element,
        # mid-sides included, gets the normal -- an eccentric stiffener on a
        # quadratic mesh needs a normal at its mid-side nodes too.
        corners = np.array(
            [mesh.nodes[node] for node in mesh.corners_of(element_id)]
        )
        if len(corners) == 3:
            if not use_triangles:
                continue
            normal = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        else:
            normal = np.cross(corners[2] - corners[0], corners[3] - corners[1])
        length = float(np.linalg.norm(normal))
        if length <= 0.0:
            continue
        normal = normal / length
        key = int(element_id)
        owner = owners.get(key)
        if owner is not None:
            made_owner = np.asarray(owner, dtype=float)
            owner_length = float(np.linalg.norm(made_owner))
            if made_owner.shape != (3,) or not np.all(np.isfinite(made_owner)) or owner_length <= 0.0:
                raise MeshError(
                    f"shell element {int(element_id)} owner normal must be a finite nonzero three-vector"
                )
            alignment = float(np.dot(normal, made_owner / owner_length))
            if abs(alignment) <= 1.0e-8:
                raise MeshError(
                    f"shell element {int(element_id)} owner normal is ambiguous or tangential"
                )
            if alignment < 0.0:
                normal = -normal
        yield key, nodes, normal


def nodal_normals(
    mesh: Mesh,
    *,
    element_owner_normals: Mapping[int, Sequence[float]] | None = None,
    include_triangles: bool | None = None,
) -> Dict[int, np.ndarray]:
    """A unit normal at every shell node, averaged over its incident plates.

    Triangle contributions are opt-in during the additive S3 release. Passing
    authoritative owner normals enables them by default; callers may also set
    ``include_triangles=True`` explicitly. The legacy no-argument call keeps
    its historical quadrilateral-only behavior.
    """

    accumulated: Dict[int, np.ndarray] = {}
    for _element_id, nodes, normal in oriented_shell_normal_contributions(
        mesh,
        element_owner_normals=element_owner_normals,
        include_triangles=include_triangles,
    ):
        for node in nodes:
            accumulated[node] = accumulated.get(node, np.zeros(3)) + normal

    normals: Dict[int, np.ndarray] = {}
    for node, total in accumulated.items():
        length = float(np.linalg.norm(total))
        if length > 0.0:
            normals[node] = total / length
    return normals


def _offset_target_faces(
    geometry: GeometryModel,
    edge_id: int,
) -> tuple[int, ...]:
    faces = set(map(int, geometry.faces_using_edge(edge_id)))
    member_ids = set(map(int, geometry.members_using_edge(edge_id)))
    for attachment in geometry.attachments.values():
        if attachment.member_id is None or int(attachment.member_id) not in member_ids:
            continue
        if attachment.target_kind is AttachmentTargetKind.FACE:
            faces.add(int(attachment.target_id))
        elif attachment.target_kind is AttachmentTargetKind.EDGE:
            faces.update(map(int, geometry.faces_using_edge(attachment.target_id)))
        elif attachment.target_kind is AttachmentTargetKind.SHEET:
            sheet = geometry.sheets.get(int(attachment.target_id))
            if sheet is None:
                continue
            faces.update(
                int(geometry.face_uses[face_use_id].face_id)
                for face_use_id in sheet.face_use_ids
            )
    return tuple(sorted(face for face in faces if face in geometry.faces))


def _owner_normals_around(
    geometry: GeometryModel,
    mesh: Mesh,
    sequence: Sequence[int],
    edge_id: int,
) -> Dict[int, np.ndarray]:
    """The owner face's normal for every shell element touching a beam line.

    A scalar offset stands a stiffener off along the nodal normal.  Averaging raw
    element normals would make its sign follow each element's winding, which
    follows the face loop on one meshing route and the face's chart on another;
    the fallback for a node without shell elements already uses the face normal.
    Aligning every element with ``face_normal`` at its centroid makes the offset
    side the face's normal side on every route, triangles included.
    """

    stations = set(int(node) for node in sequence)
    owner_of = {
        int(element): int(face_id)
        for face_id, elements in mesh.elements_of_face.items()
        for element in elements
    }
    owners: Dict[int, np.ndarray] = {}
    for element_id, nodes in mesh.shells.items():
        if not stations.intersection(int(node) for node in nodes):
            continue
        face_id = owner_of.get(int(element_id))
        if face_id is None or face_id not in geometry.faces:
            raise MeshError(
                f"line {edge_id} has a scalar beam eccentricity but shell element "
                f"{int(element_id)} at it has no owner face to orient its normal"
            )
        centroid = np.mean(
            [mesh.nodes[node] for node in mesh.corners_of(element_id)], axis=0
        )
        _projected, uv, _distance = geometry.project_to_face(face_id, centroid)
        owners[int(element_id)] = np.asarray(
            geometry.face_normal(face_id, *uv), dtype=float
        )
    return owners


def _attached_face_normal(
    geometry: GeometryModel,
    face_ids: Sequence[int],
    point: np.ndarray,
    *,
    edge_id: int,
    node_id: int,
) -> np.ndarray:
    candidates: list[np.ndarray] = []
    for face_id in face_ids:
        _projected, uv, distance = geometry.project_to_face(face_id, point)
        bounds = geometry.conservative_face_bounds(face_id)
        extent = (
            0.0
            if bounds is None
            else float(
                np.linalg.norm(
                    np.asarray(bounds[3:], dtype=float)
                    - np.asarray(bounds[:3], dtype=float)
                )
            )
        )
        tolerance = geometry.tolerance.effective_surface_residual(extent)
        if distance <= tolerance:
            candidates.append(
                np.asarray(geometry.face_normal(face_id, *uv), dtype=float)
            )
    if not candidates:
        raise MeshError(
            f"line {edge_id} has a beam eccentricity but node {node_id} lies "
            "outside every exactly attached plate range"
        )
    total = np.sum(np.asarray(candidates, dtype=float), axis=0)
    length = float(np.linalg.norm(total))
    if length <= max(float(geometry.tolerance.angular), 64.0 * np.finfo(float).eps):
        raise MeshError(
            f"line {edge_id} has ambiguous cancelling plate normals at node {node_id}"
        )
    return total / length


def _build_offset_nodes(
    geometry: GeometryModel,
    mesh: Mesh,
    edge_id: int,
    offset: float | Sequence[float],
    next_node: "_Counter",
    registry: dict[tuple[int, tuple[str, str, str]], int],
    *,
    station_normals: Dict[int, np.ndarray] | None = None,
) -> None:
    """Stand a stiffener off the plating by a scalar normal or exact vector."""

    target_faces = _offset_target_faces(geometry, edge_id)
    if not target_faces:
        raise MeshError(
            f"line {edge_id} has a beam eccentricity but neither bounds nor has "
            "an exact attachment to a plate. Remove the eccentricity, or declare "
            "the member/sheet attachment."
        )

    sequence = mesh.nodes_of_edge[edge_id]
    raw_offset = np.asarray(offset, dtype=float).reshape(-1)
    vector_offset = raw_offset if len(raw_offset) == 3 else None
    normals: Dict[int, np.ndarray] = {}
    if vector_offset is None:
        normals = station_normals if station_normals is not None else nodal_normals(
            mesh,
            element_owner_normals=_owner_normals_around(geometry, mesh, sequence, edge_id),
            include_triangles=True,
        )
        for node in sequence:
            if node not in normals:
                normals[node] = _attached_face_normal(
                    geometry,
                    target_faces,
                    mesh.nodes[node],
                    edge_id=edge_id,
                    node_id=node,
                )

    offset_nodes: List[int] = []
    for index, node in enumerate(sequence):
        displacement = (
            np.asarray(vector_offset, dtype=float)
            if vector_offset is not None
            else float(raw_offset[0]) * normals[node]
        )
        if station_normals is not None and mesh.is_quadratic and index % 2:
            # B3 is straight sided even when its corner normals differ.
            left, right = sequence[index-1], sequence[index+1]
            displacement = .5 * (
                mesh.nodes[left] + float(raw_offset[0]) * normals[left]
                + mesh.nodes[right] + float(raw_offset[0]) * normals[right]
            ) - mesh.nodes[node]
        key = (node, tuple(float(value).hex() for value in displacement))
        node_id = registry.get(key)
        if node_id is None:
            node_id = next_node.next()
            mesh.nodes[node_id] = mesh.nodes[node] + displacement
            registry[key] = node_id
        offset_nodes.append(node_id)
    mesh.offset_nodes_of_edge[edge_id] = offset_nodes


class _Counter:
    """Monotonic 1-based ID source."""

    def __init__(self) -> None:
        self._value = 0

    def next(self) -> int:
        self._value += 1
        return self._value

    def take(self, count: int) -> range:
        """Reserve consecutive IDs in exactly the scalar allocation order."""
        first = self._value + 1
        self._value += count
        return range(first, self._value + 1)


def _build_vertex_nodes(
    geometry: GeometryModel,
    mesh: Mesh,
    active_edges: Sequence[int],
    next_node: _Counter,
) -> None:
    used: List[int] = []
    for edge_id in active_edges:
        edge = geometry.edges[edge_id]
        used.append(edge.start)
        used.append(edge.end)
    for vertex_id in dict.fromkeys(used):
        node_id = next_node.next()
        mesh.node_of_vertex[vertex_id] = node_id
        mesh.nodes[node_id] = geometry.vertex_position(vertex_id).copy()


def _build_edge_nodes(
    geometry: GeometryModel,
    mesh: Mesh,
    active_edges: Sequence[int],
    seeding: Seeding,
    size_field: SizeField,
    next_node: _Counter,
    *,
    midpoint_edges: frozenset[int] = frozenset(),
    required_corners: Mapping[int, set[float]] | None = None,
    kernels=None,
) -> None:
    """Interior nodes along every active edge, in the edge's own direction.

    A quadratic mesh needs a node at each element mid-side, so an edge with
    ``n`` divisions gets ``2n - 1`` interior nodes rather than ``n - 1``.  The
    mid-side node is placed *on the curve*, not at the midpoint of the chord,
    so a Q8 on an arc follows the arc.
    """

    steps_per_division = 2 if mesh.is_quadratic else 1
    distribution = edge_distribution
    if kernels is not None:
        from functools import partial

        distribution = partial(edge_distribution, _cumulative_demand=kernels.cumulative_demand)
    required_corners = {} if required_corners is None else required_corners
    for edge_id in active_edges:
        edge = geometry.edges[edge_id]
        stations = seeding[edge_id] * steps_per_division
        sequence = [mesh.node_of_vertex[edge.start]]
        anchors = sorted(required_corners.get(edge_id, ()))
        if anchors:
            corners = sorted((0.0, *distribution(
                geometry, edge_id, seeding[edge_id], size_field), 1.0))
            for anchor in anchors:
                nearest = min(range(len(corners)), key=lambda index: abs(corners[index]-anchor))
                if abs(corners[nearest]-anchor) <= 1e-10:
                    corners[nearest] = anchor
                else:
                    corners.append(anchor)
                    corners.sort()
            if any(right-left <= 1e-12 for left, right in zip(corners, corners[1:])):
                raise MeshError("attachment station is indistinguishable from a beam corner")
            seeding.divisions[edge_id] = len(corners)-1
            if mesh.is_quadratic:
                enriched = np.empty(2*len(corners)-1, dtype=float)
                enriched[::2] = corners
                enriched[1::2] = .5*(np.asarray(corners[:-1])+np.asarray(corners[1:]))
                parameters = enriched[1:-1]
            else:
                parameters = np.asarray(corners[1:-1], dtype=float)
            stations = len(parameters) + 1
        if stations > 1:
            if not anchors:
                parameters = distribution(
                    geometry, edge_id, stations, size_field
                )
            if mesh.is_quadratic and edge_id in midpoint_edges and not anchors:
                # Grade element corners, then enrich each straight B3 segment.
                # Grading all 2n stations independently displaces the middle
                # node from its chord midpoint, violating the B3 contract.
                corners = np.concatenate((
                    [0.0], distribution(geometry, edge_id, seeding[edge_id], size_field), [1.0]
                ))
                enriched = np.empty(2 * len(corners) - 1, dtype=float)
                enriched[::2] = corners
                enriched[1::2] = 0.5 * (corners[:-1] + corners[1:])
                parameters = enriched[1:-1]
            points = geometry.sample_edge(edge_id, parameters)
            for point in points:
                node_id = next_node.next()
                mesh.nodes[node_id] = np.asarray(point, dtype=float)
                sequence.append(node_id)
        sequence.append(mesh.node_of_vertex[edge.end])
        mesh.nodes_of_edge[edge_id] = sequence


def _chain_nodes(
    mesh: Mesh, side: Sequence[OrientedEdge], face_id: int
) -> List[int]:
    """Concatenate a side's edge node lists in traversal order."""

    result: List[int] = []
    for item in side:
        sequence = mesh.nodes_of_edge[item.edge]
        if not item.forward:
            sequence = sequence[::-1]
        if not result:
            result.extend(sequence)
            continue
        if result[-1] != sequence[0]:
            raise MeshError(
                f"face {face_id} boundary is not continuous at edge "
                f"{item.edge}; the loop ordering is inconsistent"
            )
        result.extend(sequence[1:])
    return result


def _build_face(
    geometry: GeometryModel,
    mesh: Mesh,
    face_id: int,
    next_node: _Counter,
    next_element: _Counter,
    *,
    kernels=None,
) -> None:
    face = geometry.faces[face_id]
    sides = face.sides()

    # Loop order runs corner0 -A-> corner1 -B-> corner2 -C-> corner3 -D-> corner0.
    # Sides C and D are traversed against increasing u and v, so reverse them
    # to get node lists running with the parameter directions.
    side_a = _chain_nodes(mesh, sides[0], face_id)
    side_b = _chain_nodes(mesh, sides[1], face_id)
    side_c = _chain_nodes(mesh, sides[2], face_id)[::-1]
    side_d = _chain_nodes(mesh, sides[3], face_id)[::-1]

    # Grid *stations*, which is one per division when linear and two when
    # quadratic -- the extra one being the element mid-side.
    step = 2 if mesh.is_quadratic else 1
    u_stations = len(side_a) - 1
    v_stations = len(side_b) - 1
    if len(side_c) - 1 != u_stations or len(side_d) - 1 != v_stations:
        raise MeshError(
            f"face {face_id} opposite sides have different division counts "
            f"({u_stations} vs {len(side_c) - 1}, "
            f"{v_stations} vs {len(side_d) - 1}); "
            "the seeding solver should have prevented this"
        )
    n_u, n_v = u_stations // step, v_stations // step
    if n_u < 1 or n_v < 1:
        raise MeshError(f"face {face_id} needs at least one division per side")

    _check_corners(mesh, face_id, side_a, side_b, side_c, side_d)

    # ``0`` marks a grid position with no node: the centre of a quadratic
    # element, which serendipity interpolation does not use.  Node IDs are
    # 1-based, so it cannot collide with a real one.
    grid = np.zeros((u_stations + 1, v_stations + 1), dtype=int)
    grid[:, 0] = side_a
    grid[:, v_stations] = side_c
    grid[0, :] = side_d
    grid[u_stations, :] = side_b

    blend = coons_grid if kernels is None else kernels.coons_grid
    blended = blend(
        np.array([mesh.nodes[node] for node in side_a]),
        np.array([mesh.nodes[node] for node in side_b]),
        np.array([mesh.nodes[node] for node in side_c]),
        np.array([mesh.nodes[node] for node in side_d]),
    )
    if grid_folds(blended):
        raise MeshError(
            f"face {face_id}: the transfinite map of its four declared sides "
            "folds over, so a mapped mesh would place elements outside the "
            "face (typically a re-entrant corner inside one mapped side, as on "
            "an L-shaped plate). Mesh it with the native strategy, or split it "
            "into four-sided patches."
        )
    blended = fit_to_surface(geometry, face_id, blended, step == 2)
    if step == 1:
        # Keep the original i-then-j numbering and the unchanged Coons values.
        # Row views avoid copying the full interior coordinate array.
        interior_ids = next_node.take((u_stations - 1) * (v_stations - 1))
        grid[1:-1, 1:-1] = np.arange(
            interior_ids.start, interior_ids.stop, dtype=grid.dtype,
        ).reshape(u_stations - 1, v_stations - 1)
        first = interior_ids.start
        for i in range(1, u_stations):
            following = first + v_stations - 1
            mesh.nodes.update(zip(range(first, following), blended[i, 1:-1]))
            first = following
    else:
        # Odd rows hold only mid-side nodes at even columns. Each slice is
        # a view, so the positions still refer to the original Coons array.
        for i in range(1, u_stations):
            interior = slice(2, v_stations, 2) if i % 2 else slice(1, v_stations)
            positions = blended[i, interior]
            if len(positions):
                ids = next_node.take(len(positions))
                grid[i, interior] = np.arange(ids.start, ids.stop, dtype=grid.dtype)
                mesh.nodes.update(zip(ids, positions))

    mesh.grid_of_face[face_id] = grid
    element_ids = list(next_element.take(n_u * n_v))
    # Bound the conversion buffers and zip the integer columns directly.
    # There is no list or array of intermediate rows for the whole face.
    for start in range(0, len(element_ids), 2048):
        stop = min(start + 2048, len(element_ids))
        if kernels is not None:
            rows = kernels.connectivity(grid, step, start, stop)
            mesh.quads.update(zip(element_ids[start:stop], map(tuple, rows.tolist())))
            continue
        i, j = np.divmod(np.arange(start, stop, dtype=np.intp), n_v)
        if step == 2:
            i *= 2
            j *= 2
        columns = (
            grid[i, j], grid[i + step, j],
            grid[i + step, j + step], grid[i, j + step],
        )
        if step == 2:
            # Serendipity order follows the four corner edges, starting 0-1.
            columns += (
                grid[i + 1, j], grid[i + 2, j + 1],
                grid[i + 1, j + 2], grid[i, j + 1],
            )
        connectivity = zip(*(column.tolist() for column in columns))
        mesh.quads.update(zip(element_ids[start:stop], connectivity))
    mesh.elements_of_face[face_id] = element_ids


def _check_corners(
    mesh: Mesh,
    face_id: int,
    side_a: Sequence[int],
    side_b: Sequence[int],
    side_c: Sequence[int],
    side_d: Sequence[int],
) -> None:
    """The four sides must meet at shared corner nodes."""

    checks = (
        ("u=0,v=0", side_a[0], side_d[0]),
        ("u=1,v=0", side_a[-1], side_b[0]),
        ("u=1,v=1", side_b[-1], side_c[-1]),
        ("u=0,v=1", side_c[0], side_d[-1]),
    )
    for label, left, right in checks:
        if left != right:
            raise MeshError(
                f"face {face_id} corner {label} is not shared between its "
                f"sides (nodes {left} and {right}); check the corner assignment"
            )


def _build_beam(
    mesh: Mesh, edge_id: int, next_element: _Counter,
    *, _shell_node_cache: list[set[int]] | None = None,
) -> None:
    """Beam elements along a line, on the offset nodes when there are any."""

    plating = mesh.nodes_of_edge[edge_id]
    sequence = mesh.offset_nodes_of_edge.get(edge_id) or plating

    # A quadratic beam spans two stations and carries the one between them.
    step = 2 if mesh.is_quadratic else 1
    element_ids: List[int] = []
    for start in range(0, len(sequence) - step, step):
        element_id = next_element.next()
        span = sequence[start : start + step + 1]
        mesh.beams[element_id] = tuple(int(node) for node in span)
        element_ids.append(element_id)
    mesh.elements_of_edge[edge_id] = element_ids

    if _shell_node_cache:
        shell_nodes = _shell_node_cache[0]
    else:
        shell_nodes = {
            int(node)
            for connectivity in (*mesh.quads.values(), *mesh.tris.values())
            for node in connectivity
        }
        if _shell_node_cache is not None:
            _shell_node_cache.append(shell_nodes)
    if sequence is not plating and all(node in shell_nodes for node in plating):
        # One coupling per station, tying the stiffener back to the plating.
        # A beam node here sits directly above its plate node, so the record has
        # a single master.  The eccentricity is read back from the node positions
        # rather than recomputed from the offset and the normal, so the record
        # describes where the nodes actually are.
        for beam_node, plate_node in zip(sequence, plating):
            element_id = next_element.next()
            mesh.couplings[element_id] = Coupling.node_to_node(
                beam_node,
                plate_node,
                mesh.nodes[beam_node] - mesh.nodes[plate_node],
            )


def _plain_offset(value: object) -> bool:
    """No user conversion callbacks during the indexed beam phase."""
    if type(value) in (int, float):
        return True
    if type(value) in (tuple, list):
        return all(type(item) in (int, float) for item in value)
    return (type(value) is np.ndarray and value.dtype.kind in 'biuf'
            and value.dtype.fields is None and value.dtype.itemsize <= 8)


def _native_beam_phase(geometry: GeometryModel, mesh: Mesh) -> bool:
    """Closed native builders cannot edit shell connectivity during this phase."""
    return (
        _BEAM_PHASE_NATIVE_TYPES
        and type(geometry) is _BEAM_PHASE_GEOMETRY
        and type(mesh) is _BEAM_PHASE_MESH
        and Mesh is _BEAM_PHASE_MESH and _Counter is _BEAM_PHASE_COUNTER
        and len(vars(_BEAM_PHASE_MESH)) == len(_NATIVE_MESH_NAMESPACE)
        and all(name in vars(_BEAM_PHASE_MESH) and vars(_BEAM_PHASE_MESH)[name] is value
                for name, value in _NATIVE_MESH_NAMESPACE)
        and type(mesh.quads) is dict and type(mesh.tris) is dict
        and _Counter.next is _BEAM_PHASE_NEXT and _Counter.take is _BEAM_PHASE_TAKE
        and all(globals().get(name) is method for name, method in _BEAM_PHASE_BUILDERS)
    )


_BEAM_PHASE_GEOMETRY = GeometryModel
_BEAM_PHASE_MESH = _NATIVE_MESH_CLASS
# An imported replacement class must not become its own native eligibility
# anchor. Unknown implementations simply retain the original per-beam route.
_BEAM_PHASE_NATIVE_TYPES = (
    type(GeometryModel) is type and GeometryModel.__module__ == 'anygeometry.model'
    and GeometryModel.__qualname__ == 'GeometryModel'
)
_BEAM_PHASE_COUNTER = _Counter
_BEAM_PHASE_NEXT = _Counter.next
_BEAM_PHASE_TAKE = _Counter.take
_BEAM_PHASE_BUILDERS = tuple((name, globals()[name]) for name in (
    '_build_vertex_nodes', '_build_edge_nodes', '_build_face', '_chain_nodes',
    '_check_corners', '_build_offset_nodes', '_offset_target_faces',
    '_owner_normals_around', '_attached_face_normal', 'nodal_normals', '_build_beam',
))
