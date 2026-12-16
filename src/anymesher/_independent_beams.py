"""Beams that are meshed at their own size on a shared shell edge.

A beam line that is also a shell boundary edge normally shares the canonical
``nodes_of_edge`` chain with the plating. Rebuild when its size requests a different
count or a declared point lacks a beam corner. In the latter case preserve
the shell grading and split only the affected spans:

* the shell chain, ``nodes_of_edge`` and every shell element stay exactly as
  generated (canonical geometry chain, never regraded for the beam);
* on an arc a B3 midside is a fresh chord midpoint tied at the source
  half-parameter, even when that parameter matches a shell station;
* other stations that coincide with a canonical chain node reuse that node (the two
  vertex ends always do), and an eccentric station reuses an existing offset
  node of a neighbouring beam when it stands off the same chain node by the
  same displacement, so joints keep their shared nodes *and* their couplings;
* every other station is a new node on the line, tied to the shell with an
  interpolation :class:`~anymesher.mesh.Coupling` over the actual chain nodes
  (linear for Q4/T3, quadratic Lagrange for Q8/T6), with the eccentricity read
  back from the node positions exactly as the ``Coupling`` record documents;
* declared attachment and junction point stations on the edge are kept as
  beam stations, so connectivity still finds a node at every declared station;
* an eccentric beam gets offset nodes only at its real stations. Old nodes and
  couplings that belonged to the replaced beam alone are deleted; anything a
  neighbouring beam still uses is kept.  ``offset_nodes_of_edge`` is not
  written for the edge because its documented zip with ``nodes_of_edge``
  cannot hold when the chains differ.

Ownership is carried by the mesh itself (beam elements, couplings, canonical
chains); ``mesh.hybrid_diagnostics["independent_beam_edges"]`` is only an
informational record of what was rebuilt.  All indexes are built once per
call (request scoped, nothing global).
"""

from __future__ import annotations

from bisect import bisect_right
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from anygeometry.curves import Arc
from anygeometry.exact_curves import EXACT_CURVES

from .errors import MeshError
from .mesh import Coupling, Mesh

__all__ = [
    "INDEPENDENT_BEAM_EDGES",
    "STATION_POLL",
    "apply_independent_beams",
    "independent_beam_edges",
]

# Only owner-evaluable curves may propose a separate chordal beam.
# Membership alone does not establish station identity or qualification.
CHORD_CURVES = (Arc, *EXACT_CURVES)
INDEPENDENT_BEAM_EDGES = "independent_beam_edges"
# Stations created between two cancellation polls inside one edge.
STATION_POLL = 64
# Same per-edge ceiling as ``solve_seeding(max_divisions=...)``.
MAX_BEAM_DIVISIONS = 100_000


def _poll(callback: Callable[[str], None] | None, phase: str) -> None:
    if callback is not None:
        callback(phase)


def independent_beam_edges(
    geometry,
    mesh: Mesh,
    beam_edge_ids: Iterable[int],
    size_field,
    shell_edges: Iterable[int],
) -> dict[int, int]:
    """``{edge: beam divisions}`` for beams whose own size differs from the chain.

    Only beams on shell edges, and only when the field carries a size for that
    edge, can qualify; an ordinary model never does.
    """

    if not getattr(size_field, "has_entity_sizes", False):
        return {}
    shell = {int(edge) for edge in shell_edges}
    step = 2 if mesh.is_quadratic else 1
    found: dict[int, int] = {}
    for edge_id in sorted({int(edge) for edge in beam_edge_ids}):
        if edge_id not in shell:
            continue
        if edge_id not in size_field.edge_sizes and edge_id not in size_field.beam_sizes:
            continue
        chain = mesh.nodes_of_edge.get(edge_id)
        if not chain:
            continue
        stations = (len(chain) - 1) // step
        length = float(geometry.edge_length(edge_id))
        # Same rounding as the seeding demand, so a beam that already has the
        # stations it asks for (a free line) is never rebuilt.
        wanted = max(1, int(round(length / size_field.beam_target(edge_id))))
        if wanted > MAX_BEAM_DIVISIONS:
            raise MeshError(
                f"beam line {edge_id} asks for {wanted} divisions at its own size, "
                f"above the {MAX_BEAM_DIVISIONS} per-edge bound (the seeding bound)"
            )
        if wanted != stations:
            found[edge_id] = wanted
    return found


def apply_independent_beams(
    geometry,
    mesh: Mesh,
    beam_edge_ids: Iterable[int],
    size_field,
    offsets: Mapping[int, float | Sequence[float]],
    shell_edges: Iterable[int],
    cancellation_check: Callable[[str], None] | None = None,
    *, station_plans=None, station_owner=None,
) -> tuple[int, ...]:
    """Rebuild every qualifying beam on its own stations; returns the edge IDs.

    ``cancellation_check`` (the hybrid callback) is polled before the
    request-wide indexes are built, before every edge, and every
    ``STATION_POLL`` stations inside an edge.  The mesh is the caller's
    candidate working copy: cancelling raises out of this function and the
    caller publishes nothing, so no partial candidate can be returned.
    """

    # ``beam_offsets`` is optional on the public API (None); no offsets means
    # centerline beams.
    offsets = {} if offsets is None else offsets
    selected = set(map(int, beam_edge_ids)).intersection(map(int, shell_edges))
    if not selected:
        return ()
    flagged = independent_beam_edges(geometry, mesh, selected, size_field, selected)
    owner = geometry if station_owner is None else station_owner
    if not flagged and not (owner.attachments or owner.junctions):
        return ()
    _poll(cancellation_check, "independent beams: start")
    required = _RequiredStations(owner)
    plans = {}
    step = 2 if mesh.is_quadratic else 1
    for edge in sorted(selected):
        if edge not in flagged and not required.has_points:
            continue
        _poll(cancellation_check, f"independent beams: plan edge {edge}")
        anchors = required.required_parameters(edge) if required.has_points else ()
        if edge not in flagged and not any(1.0e-9 < t < 1.0 - 1.0e-9 for t in anchors):
            continue
        chain = mesh.nodes_of_edge[edge]
        stations = _shell_parameters(geometry, mesh, edge, chain)
        if edge in flagged:
            from .refinement import SizeField
            from .seeding import edge_distribution

            distribution = edge_distribution(
                geometry, edge, flagged[edge], SizeField(geometry, size_field.beam_target(edge))
            )
            corners = np.concatenate(([0.0], distribution, [1.0]))
        else:
            # Keep grading and every existing shell corner. A B3 chord
            # midpoint cannot stand in for a declared beam endpoint.
            # Inverse projection can return the float adjacent to 0 or 1.
            # Only canonicalize endpoints after checking their actual XYZ.
            length = float(geometry.edge_length(edge))
            tolerance = max(float(geometry.tolerance.effective_length(length)),
                            1.0e-12 * max(length, 1.0))
            ends = geometry.sample_edge(edge, [0., 1.])
            if not all(np.linalg.norm(mesh.nodes[n] - p) <= tolerance
                       for n, p in zip((chain[0], chain[-1]), ends, strict=True)):
                raise MeshError(f"edge {edge} shell endpoint does not match the source")
            corners = stations[::step].copy()
            corners[0], corners[-1] = 0., 1.
        planned = _insert_stations(edge, corners, anchors)
        if edge not in flagged and len(planned) == len(corners):
            continue
        flagged[edge] = len(planned) - 1
        plans[edge] = stations, planned
    if not plans:
        return ()
    index = _Index(mesh, cancellation_check)
    for edge_id, (stations, corners) in plans.items():
        _poll(cancellation_check, f"independent beams: edge {edge_id}")
        parameters = _rebuild_edge(
            geometry, mesh, edge_id, stations, corners, offsets, index, cancellation_check,
        )
        if station_plans is not None:
            station_plans[edge_id] = tuple(map(float, parameters))
    _refresh_member_associations(geometry, mesh, flagged)
    known = {int(edge) for edge in mesh.hybrid_diagnostics.get(INDEPENDENT_BEAM_EDGES, ())}
    mesh.hybrid_diagnostics[INDEPENDENT_BEAM_EDGES] = sorted(known | set(flagged))
    return tuple(sorted(flagged))


def _refresh_member_associations(geometry, mesh: Mesh, rebuilt_edges: Mapping[int, int]) -> None:
    """Republish affected member chains after all their edge stations are final."""
    for member_id in mesh.elements_of_member.keys() | mesh.nodes_of_member.keys():
        member = geometry.members.get(member_id)
        if member is None:
            continue
        uses = [geometry.member_edge_uses[use_id] for use_id in member.edge_use_ids]
        if not any(use.edge_id in rebuilt_edges for use in uses):
            continue
        elements: list[int] = []
        nodes: list[int] = []
        for use in uses:
            edge_elements = mesh.elements_of_edge.get(use.edge_id, ())
            forward = int(use.orientation) > 0
            ordered_elements = edge_elements if forward else reversed(edge_elements)
            for element in ordered_elements:
                elements.append(element)
                # Both B2 and B3 bodies are stored in station order.
                body = mesh.beams[element]
                nodes.extend(body if forward else reversed(body))
        mesh.elements_of_member[member_id] = list(dict.fromkeys(elements))
        mesh.nodes_of_member[member_id] = list(dict.fromkeys(nodes))


class _LocalShells:
    """The shell elements touching one chain, shaped like a mesh for normals."""

    def __init__(self, mesh: Mesh, element_ids: Iterable[int], owner_of: Mapping[int, int]):
        self.nodes = mesh.nodes
        self._corners = mesh.corners_of
        shells: dict[int, tuple[int, ...]] = {}
        faces: dict[int, list[int]] = {}
        for element in sorted(element_ids):
            body = mesh.quads.get(element)
            if body is None:
                body = mesh.tris[element]
            shells[element] = body
            owner = owner_of.get(element)
            if owner is not None:
                faces.setdefault(owner, []).append(element)
        self.shells = shells
        self.elements_of_face = faces

    def corners_of(self, element_id: int):
        return self._corners(element_id)


class _Index:
    """Request-scoped lookups, built once and kept current while rebuilding."""

    def __init__(
        self, mesh: Mesh,
        cancellation_check: Callable[[str], None] | None = None,
    ) -> None:
        self.mesh = mesh
        self.cancellation_check = cancellation_check
        self.node = max((0, *mesh.nodes), default=0)
        self.element = max(
            (0, *mesh.quads, *mesh.tris, *mesh.beams, *mesh.couplings), default=0
        )
        self.beam_refs: dict[int, int] = {}
        for body in mesh.beams.values():
            for node in body:
                self.beam_refs[int(node)] = self.beam_refs.get(int(node), 0) + 1
        self.couplings_of: dict[int, list[int]] = {}
        self.plate_couplings: dict[int, list[tuple[int, int, np.ndarray]]] = {}
        for record, coupling in mesh.couplings.items():
            self._note_coupling(int(record), coupling)
        self._shells_of_node: dict[int, list[int]] | None = None
        self._owner_of: dict[int, int] | None = None

    # -- ids -------------------------------------------------------------
    def next_node(self) -> int:
        self.node += 1
        return self.node

    def next_element(self) -> int:
        self.element += 1
        return self.element

    # -- couplings -------------------------------------------------------
    def _note_coupling(self, record: int, coupling: Coupling) -> None:
        beam = int(coupling.beam_node)
        self.couplings_of.setdefault(beam, []).append(record)
        if coupling.is_node_to_node:
            self.plate_couplings.setdefault(int(coupling.plate_node), []).append(
                (record, beam, np.asarray(coupling.eccentricity, dtype=float))
            )

    def add_coupling(self, coupling: Coupling) -> None:
        record = self.next_element()
        self.mesh.couplings[record] = coupling
        self._note_coupling(record, coupling)

    def single_owner(self, node: int, tolerance: float) -> None:
        """Leave one coupling record for a reused (shared) beam node.

        The ordinary mapped emitter can give a shared offset node one identical
        node-to-node record per beam that touches it.  For a node this rebuild
        keeps or reuses, exactly equivalent records collapse to the lowest
        record id; records that disagree (other masters, weights or offset)
        are never dropped - they are a typed failure.  Nodes this call does not
        touch are left exactly as generated.
        """

        records = sorted(
            record for record in self.couplings_of.get(node, ())
            if record in self.mesh.couplings
        )
        if len(records) < 2:
            return
        keep = self.mesh.couplings[records[0]]
        reference = sorted(
            (int(n), float(w)) for n, w in zip(keep.plate_nodes, keep.weights)
        )
        for record in records[1:]:
            other = self.mesh.couplings[record]
            masters = sorted(
                (int(n), float(w)) for n, w in zip(other.plate_nodes, other.weights)
            )
            if (
                len(masters) != len(reference)
                or any(
                    a[0] != b[0] or abs(a[1] - b[1]) > 1.0e-10
                    for a, b in zip(reference, masters)
                )
                or float(np.linalg.norm(
                    np.asarray(other.eccentricity, dtype=float)
                    - np.asarray(keep.eccentricity, dtype=float)
                )) > tolerance
            ):
                raise MeshError(
                    f"beam node {node} has competing couplings (records "
                    f"{records[0]} and {record}) that are not equivalent"
                )
        for record in records[1:]:
            del self.mesh.couplings[record]
        self.couplings_of[node] = [records[0]]

    def drop_node(self, node: int) -> None:
        for record in self.couplings_of.pop(node, ()):
            self.mesh.couplings.pop(record, None)
        self.mesh.nodes.pop(node, None)

    def shared_offset_node(self, plate_node: int, displacement: np.ndarray, tolerance: float):
        for record, beam, ecc in self.plate_couplings.get(plate_node, ()):
            if (
                record in self.mesh.couplings
                and beam in self.mesh.nodes
                and self.beam_refs.get(beam, 0) > 0
                and float(np.linalg.norm(ecc - displacement)) <= tolerance
            ):
                return beam
        return None

    # -- shells ----------------------------------------------------------
    def local_shells(self, chain: Sequence[int]) -> _LocalShells:
        mesh = self.mesh
        if self._shells_of_node is None:
            table: dict[int, list[int]] = {}
            for count, (element, body) in enumerate(
                [*mesh.quads.items(), *mesh.tris.items()]
            ):
                if count % 4096 == 0:
                    _poll(self.cancellation_check, "independent beams: shell index")
                for node in body:
                    table.setdefault(int(node), []).append(int(element))
            self._shells_of_node = table
            self._owner_of = {
                int(element): int(face)
                for face, elements in mesh.elements_of_face.items()
                for element in elements
            }
        touching = {
            element for node in chain for element in self._shells_of_node.get(int(node), ())
        }
        return _LocalShells(mesh, touching, self._owner_of)


class _RequiredStations:
    """Resolve point declarations against the selected structural owner."""

    def __init__(self, geometry):
        from .boundary import MemberRegistry
        from .meshing_view import GeometryMeshingView

        view = GeometryMeshingView(geometry)
        self._view = view
        by_member: dict[int, list] = {}
        for attachment in view.attachments.values():
            if attachment.member_id is not None and attachment.member_range.is_point:
                by_member.setdefault(int(attachment.member_id), []).append(
                    ("attachment", int(attachment.id), attachment.member_range)
                )
        for junction in view.junctions.values():
            for use in junction.member_uses:
                if use.member_id is not None and use.member_range.is_point:
                    by_member.setdefault(int(use.member_id), []).append(
                        ("junction", int(junction.id), use.member_range)
                    )
        self._required = by_member
        self.has_points = bool(by_member)
        if self.has_points:
            self._registry = MemberRegistry(view)

    def required_parameters(self, edge_id: int) -> list[float]:
        edge = int(edge_id)
        found: set[float] = set()
        for member_id in sorted(int(item) for item in self._view.members_using_edge(edge)):
            for kind, record_id, member_range in self._required.get(member_id, ()):
                try:
                    location = self._registry.locate(member_id, member_range.start)
                except (KeyError, ValueError) as error:
                    raise MeshError(
                        f"declared {kind} {record_id} station on member {member_id} "
                        f"cannot be resolved for beam line {edge}: {error}"
                    ) from error
                if int(location.span.edge_id) == edge:
                    found.add(float(location.edge_parameter))
        return sorted(found)


def _chain_weights(
    chain: Sequence[int], chain_parameters: np.ndarray, parameter: float, step: int
) -> tuple[tuple[int, ...], tuple[float, ...]]:
    """Interpolation of one edge parameter over the actual canonical chain."""

    # Locate the owning interval without copying a strided corner array.
    last = (len(chain_parameters) - 1) // step - 1
    element = max(0, min(last, (bisect_right(chain_parameters, parameter) - 1) // step))
    if step == 1:
        first, second = chain_parameters[element], chain_parameters[element + 1]
        span = float(second - first)
        if span <= 0.0:
            raise MeshError("shell edge stations are not increasing along the edge")
        tau = float((parameter - first) / span)
        return (
            (int(chain[element]), int(chain[element + 1])),
            (1.0 - tau, tau),
        )
    base = 2 * element
    a, b, c = (float(chain_parameters[base + offset]) for offset in range(3))
    if not (a < b < c):
        raise MeshError("shell edge stations are not increasing along the edge")
    weights = (
        (parameter - b) * (parameter - c) / ((a - b) * (a - c)),
        (parameter - a) * (parameter - c) / ((b - a) * (b - c)),
        (parameter - a) * (parameter - b) / ((c - a) * (c - b)),
    )
    return tuple(int(chain[base + offset]) for offset in range(3)), weights


def curved_shell_parameters(owner, mesh, edge, chain, tolerance):
    """Source parameters of literal shell nodes, in the source direction."""
    samples = [owner.closest_edge_point(edge, mesh.nodes[n]) for n in chain]
    params = np.asarray([t for _, t, _ in samples], dtype=float)
    stride = 2 if mesh.is_quadratic else 1
    if (len(chain) <= stride or (len(chain)-1) % stride or len(set(chain)) != len(chain)
            or not np.isfinite(params).all() or np.any((params < 0.) | (params > 1.))
            or not np.all(np.diff(params) > 0.)
            or any(not 0. <= distance <= tolerance for _, _, distance in samples)):
        raise MeshError(f"edge {edge} has invalid curved shell stations")
    return params


def independent_curve_axis(owner, mesh, edge, chain, nodes, ties, tolerance):
    """Invert a shell interpolation by linear reproduction of its parameter.

    Projecting the interpolated XYZ back to the source curve loses the station.
    Verify the full shape weights on one canonical side before accepting t.
    """
    params = curved_shell_parameters(owner, mesh, edge, chain, tolerance)
    axis = dict(zip(chain, params, strict=True))
    stride = 2 if mesh.is_quadratic else 1
    stations = {}
    for node in nodes:
        if node in axis:
            stations[node] = float(axis[node])
            continue
        record = ties.get(node)
        if record is None or not record.plate_nodes or any(m not in axis for m in record.plate_nodes):
            raise MeshError(f"edge {edge} independent arc node {node} lacks shell incidence")
        masters = record.plate_nodes
        first = axis[masters[0]]
        t = float(first + sum(w*(axis[m]-first)
                              for m, w in zip(masters, record.weights, strict=True)))
        if not 0. <= t <= 1.:
            raise MeshError(f"edge {edge} independent arc station outside source")
        expected, weights = ((masters, (1.,)) if len(masters) == 1 else
                             _chain_weights(chain, params, t, stride))
        if (masters != expected or not np.allclose(record.weights, weights, rtol=0., atol=1.e-12)):
            raise MeshError(f"edge {edge} independent arc interpolation is inconsistent")
        foot = sum(w*mesh.nodes[m] for m, w in zip(masters, weights, strict=True))
        if not np.allclose(mesh.nodes[node]-foot, record.eccentricity, rtol=0., atol=tolerance):
            raise MeshError(f"edge {edge} independent arc eccentricity is inconsistent")
        stations[node] = t
    return stations


def _shell_parameters(geometry, mesh, edge, chain):
    if isinstance(geometry.edges[edge].curve, CHORD_CURVES):
        length = float(geometry.edge_length(edge))
        tolerance = max(
            float(geometry.tolerance.effective_length(length)), 1.0e-12 * max(length, 1.0)
        )
        return curved_shell_parameters(geometry, mesh, edge, chain, tolerance)
    stations = np.asarray([geometry.closest_edge_point(edge, mesh.nodes[n])[1] for n in chain])
    if not np.isfinite(stations).all() or np.any(np.diff(stations) <= 0.0):
        raise MeshError(f"edge {edge} shell stations are not increasing along the edge")
    return stations


def _insert_stations(edge, corners, anchors):
    # Anchors are sorted. Merge them once without repeatedly sorting or
    # scanning the growing chain for every connection.
    added = []
    for anchor in anchors:
        if not (1.0e-9 < anchor < 1.0 - 1.0e-9):
            continue
        right = bisect_right(corners, anchor)
        if (right and anchor - corners[right-1] <= 1.0e-10
                or right < len(corners) and corners[right] - anchor <= 1.0e-10
                or added and anchor - added[-1] <= 1.0e-10):
            continue
        added.append(anchor)
    if len(corners) + len(added) - 1 > MAX_BEAM_DIVISIONS:
        raise MeshError(f"edge {edge}: declared stations exceed the {MAX_BEAM_DIVISIONS} division bound")
    if added:
        corners = np.sort(np.concatenate((corners, added)))
    if np.any(np.diff(corners) <= 1.0e-12):
        raise MeshError(f"edge {edge}: a declared station coincides with a beam corner")
    return corners


def _rebuild_edge(
    geometry,
    mesh: Mesh,
    edge_id: int,
    chain_parameters: np.ndarray,
    corners: np.ndarray,
    offsets: Mapping[int, float | Sequence[float]],
    index: _Index,
    cancellation_check: Callable[[str], None] | None = None,
) -> np.ndarray:
    from .mapped import _attached_face_normal, _offset_target_faces, _owner_normals_around, nodal_normals

    step = 2 if mesh.is_quadratic else 1
    chain = [int(node) for node in mesh.nodes_of_edge[edge_id]]
    chain_set = set(chain)
    length = float(geometry.edge_length(edge_id))
    tolerance = max(
        float(geometry.tolerance.effective_length(length)), 1.0e-12 * max(length, 1.0)
    )
    raw_offset = np.asarray(offsets.get(edge_id, 0.0), dtype=float).reshape(-1)
    eccentric = bool(np.any(raw_offset != 0.0))

    # Drop this edge's earlier beam: its elements, and any node that only it
    # used (a previous own-station node, an offset node) with that node's
    # couplings.  A node a neighbouring beam still references (a shared joint)
    # keeps its node *and* its couplings.
    old_nodes: set[int] = {
        int(node) for node in mesh.offset_nodes_of_edge.pop(edge_id, ())
    }
    for element in mesh.elements_of_edge.pop(edge_id, []):
        for node in mesh.beams.pop(int(element), ()):
            node = int(node)
            old_nodes.add(node)
            index.beam_refs[node] = index.beam_refs.get(node, 1) - 1
    for node in sorted(old_nodes - chain_set):
        if index.beam_refs.get(node, 0) <= 0:
            index.drop_node(node)

    if step == 2:
        parameters = np.empty(2 * len(corners) - 1, dtype=float)
        parameters[::2] = corners
        parameters[1::2] = 0.5 * (corners[:-1] + corners[1:])
    else:
        parameters = corners
    axis_points = np.asarray(geometry.sample_edge(edge_id, parameters), dtype=float)

    chain_points = np.asarray([mesh.nodes[node] for node in chain], dtype=float)
    curved = isinstance(geometry.edges[edge_id].curve, CHORD_CURVES)
    normals: dict[int, np.ndarray] = {}
    target_faces: tuple[int, ...] = ()
    if eccentric and len(raw_offset) == 1:
        target_faces = _offset_target_faces(geometry, edge_id)
        if not target_faces:
            raise MeshError(
                f"line {edge_id} has a beam eccentricity but neither bounds nor has "
                "an exact attachment to a plate. Remove the eccentricity, or declare "
                "the member/sheet attachment."
            )
        local = index.local_shells(chain)
        normals = nodal_normals(
            local,
            element_owner_normals=_owner_normals_around(geometry, local, chain, edge_id),
            include_triangles=True,
        )
        for node in chain:
            if node not in normals:
                normals[node] = _attached_face_normal(
                    geometry, target_faces, mesh.nodes[node], edge_id=edge_id, node_id=node
                )

    # A B3 midpoint belongs to the endpoint chord, including when the
    # endpoints have different offsets. Keep the exact source parameter
    # for the shell interpolation, never move an existing shell node.
    curve_chords = step == 2 and curved
    beam_nodes: list[int] = []
    pending: list[Coupling] = []
    for station, (parameter, axis) in enumerate(zip(parameters, axis_points)):
        if station and station % STATION_POLL == 0:
            _poll(cancellation_check, f"independent beams: edge {edge_id} station {station}")
        if curve_chords and station % 2:
            beam_nodes.append(index.next_node())
            continue
        if curved:
            # A nearly closed arc can have spatially close but topologically
            # distant ends. Only consider the two bracketing source stations.
            right = bisect_right(chain_parameters, parameter)
            nearest = min(range(max(0, right-1), min(len(chain), right+1)),
                          key=lambda k: abs(chain_parameters[k]-parameter))
            distance = np.linalg.norm(chain_points[nearest]-axis)
        else:
            distances = np.linalg.norm(chain_points - axis, axis=1)
            nearest = int(np.argmin(distances))
            distance = distances[nearest]
        coincident = chain[nearest] if float(distance) <= tolerance else None
        masters = weights = None
        if coincident is None or eccentric:
            masters, weights = _chain_weights(chain, chain_parameters, float(parameter), step)

        if not eccentric:
            if coincident is not None:
                beam_nodes.append(coincident)
                continue
            node = index.next_node()
            mesh.nodes[node] = np.array(axis, dtype=float)
            interpolated = sum(w * mesh.nodes[m] for w, m in zip(weights, masters))
            pending.append(Coupling(
                node, masters, tuple(float(w) for w in weights),
                tuple(float(v) for v in mesh.nodes[node] - interpolated),
            ))
            beam_nodes.append(node)
            continue

        if len(raw_offset) == 3:
            displacement = np.asarray(raw_offset, dtype=float)
        else:
            if coincident is not None:
                direction = normals[coincident]
            else:
                direction = sum(w * normals[m] for w, m in zip(weights, masters))
                norm = float(np.linalg.norm(direction))
                if norm <= 0.0:
                    direction = _attached_face_normal(
                        geometry, target_faces, axis, edge_id=edge_id, node_id=-1
                    )
                else:
                    direction = direction / norm
            displacement = float(raw_offset[0]) * np.asarray(direction, dtype=float)
        if coincident is not None:
            shared = index.shared_offset_node(int(coincident), displacement, tolerance)
            if shared is not None:
                beam_nodes.append(int(shared))
                continue
        node = index.next_node()
        mesh.nodes[node] = np.asarray(axis + displacement, dtype=float)
        if coincident is not None:
            pending.append(Coupling.node_to_node(
                node, coincident, mesh.nodes[node] - mesh.nodes[coincident]
            ))
        else:
            interpolated = sum(w * mesh.nodes[m] for w, m in zip(weights, masters))
            pending.append(Coupling(
                node, masters, tuple(float(w) for w in weights),
                tuple(float(v) for v in mesh.nodes[node] - interpolated),
            ))
        beam_nodes.append(node)

    if curve_chords:
        for i in range(1, len(beam_nodes), 2):
            if i % STATION_POLL == 1:
                _poll(cancellation_check, f"independent beams: edge {edge_id} chord {i}")
            node = beam_nodes[i]
            mesh.nodes[node] = .5*(mesh.nodes[beam_nodes[i-1]] + mesh.nodes[beam_nodes[i+1]])
            masters, weights = _chain_weights(chain, chain_parameters, float(parameters[i]), step)
            close = next((m for m in masters
                          if np.linalg.norm(mesh.nodes[m]-axis_points[i]) <= tolerance), None)
            if close is not None:
                masters, weights = (close,), (1.,)
            foot = sum(w*mesh.nodes[m] for m, w in zip(masters, weights, strict=True))
            pending.append(Coupling(node, masters, weights, tuple(mesh.nodes[node]-foot)))

    new_elements: list[int] = []
    for start in range(0, len(beam_nodes) - step, step):
        element = index.next_element()
        body = tuple(int(node) for node in beam_nodes[start : start + step + 1])
        mesh.beams[element] = body
        for node in body:
            index.beam_refs[node] = index.beam_refs.get(node, 0) + 1
        new_elements.append(element)
    mesh.elements_of_edge[edge_id] = new_elements
    # Coupling records follow the beam elements, as the ordinary builder does.
    for coupling in pending:
        index.add_coupling(coupling)
    # Match the existing structural coupling-conflict comparison: eccentricity
    # equivalence uses the owner absolute length tolerance, not edge-length scale.
    coupling_tolerance = float(geometry.tolerance.effective_length(0.0))
    for node in dict.fromkeys(beam_nodes):
        index.single_owner(int(node), coupling_tolerance)
    return parameters
