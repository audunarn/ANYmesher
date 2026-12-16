"""Admission checks for geometry-owned plate joints on a finished shell mesh."""
from collections import Counter

from .errors import MeshError


class JointCoverageError(MeshError):
    """A declared joint has lost shell incidence or endpoint identity."""


def guard_selected_owners(geometry, faces, options=None):
    """Run on the original topology, before component or surface extraction."""
    interior = getattr(geometry, "interior_edges_for_face", None)
    if interior is None:
        return
    from anygeometry import query_joint_edge

    affected = {}
    for face in geometry.faces if faces is None else faces:
        if face not in geometry.faces:
            continue  # Leave unknown identifiers to the public selector.
        for edge in interior(face):
            if query_joint_edge(geometry, edge).declared:
                affected.setdefault(edge, set()).add(face)
    if affected and options is not None and (
        options.get("order", "linear") in ("linear", "quadratic")
        and options.get("strategy", "auto") in ("auto", "native")
        and options.get("quad_options") is None
        and options.get("structured_options") is None
    ):
        # A single global native registry can carry the interior constraints.
        # The caller must check the original identities before publication.
        return tuple(sorted(affected))
    if affected:
        details = ", ".join(f"edge {e} on selected faces {sorted(owners)}"
                            for e, owners in sorted(affected.items()))
        raise JointCoverageError(f"unsupported declared interior joint: {details}")


def _undirected(stations):
    return min(stations, stations[::-1])


def _shell_sides(mesh, face):
    sides = Counter()
    for element in set(mesh.elements_of_face.get(face, ())):
        element_sides = set()
        corners = mesh.corners_of(element)
        nodes = mesh.quads[element] if element in mesh.quads else mesh.tris[element]
        count = len(corners)
        for i, start in enumerate(corners):
            end = corners[(i + 1) % count]
            if mesh.is_quadratic:
                if len(nodes) != 2 * count:
                    raise JointCoverageError(f"joint owner face {face} has an incomplete quadratic shell {element}")
                side = (start, nodes[count + i], end)
            else:
                side = (start, end)
            element_sides.add(_undirected(side))
        sides.update(element_sides)
    return sides


def require_joint_coverage(geometry, mesh, edge_ids, face_ids, *, exact=False,
                           region_owners=None, region_interior=frozenset()):
    """Check chains in source order, using exact node IDs on every selected owner."""
    selected = None if face_ids is None else set(face_ids)
    interiors = getattr(geometry, "faces_using_interior_edge", None)
    sides_by_face = {}
    vertex_by_node = {}
    step = 2 if mesh.is_quadratic else 1
    for edge_id in edge_ids:
        owners = set(geometry.faces_using_edge(edge_id))
        interior_owners = set(interiors(edge_id)) if interiors is not None else set()
        owners.update(interior_owners)
        if not owners:
            raise JointCoverageError(f"joint edge {edge_id} has no owning face")
        if selected is not None:
            owners.intersection_update(selected)
        if not owners:
            continue

        edge = geometry.edges[edge_id]
        chain = tuple(mesh.nodes_of_edge.get(edge_id, ()))
        if len(chain) <= step or (len(chain) - 1) % step:
            raise JointCoverageError(f"joint edge {edge_id} lacks a complete mesh node chain")
        unique_stations = chain[:-1] if edge.start == edge.end else chain
        if len(set(unique_stations)) != len(unique_stations) or any(n not in mesh.nodes for n in chain):
            raise JointCoverageError(f"joint edge {edge_id} has missing or repeated mesh nodes")
        for vertex, node in ((edge.start, chain[0]), (edge.end, chain[-1])):
            if mesh.node_of_vertex.get(vertex) != node:
                raise JointCoverageError(f"joint edge {edge_id} endpoint vertex {vertex} does not map to node {node}")
            prior = vertex_by_node.setdefault(node, vertex)
            if prior != vertex:
                raise JointCoverageError(f"distinct joint endpoint vertices {prior} and {vertex} share node {node}")

        segments = set()
        for i in range(0, len(chain) - 1, step):
            side = _undirected(chain[i:i + step + 1])
            if side[0] == side[-1] or side in segments:
                raise JointCoverageError(f"joint edge {edge_id} has a collapsed or repeated shell side")
            segments.add(side)
        if region_owners:
            mapped = Counter(region_owners.get(f, f) for f in owners)
            for rep, count in mapped.items():
                if (rep, edge_id) in region_interior:
                    if count != 2:
                        raise JointCoverageError(f"joint edge {edge_id} lacks two material owners")
                    interior_owners.add(rep)
                elif count != 1:
                    raise JointCoverageError(f"joint edge {edge_id} has aliased plate sides")
            owners = set(mapped)
        for face in sorted(owners):
            if face not in sides_by_face:
                sides_by_face[face] = _shell_sides(mesh, face)
            # An interior trace needs material on both sides within this face.
            required = 2 if face in interior_owners else 1
            if (exact or (region_owners and face in region_owners)) and any(
                    sides_by_face[face][side] > required for side in segments):
                raise JointCoverageError(f"edge {edge_id} has duplicate shell sides on face {face}")
            missing = [side for side in segments if sides_by_face[face][side] < required]
            if missing:
                raise JointCoverageError(f"joint edge {edge_id} lacks {len(missing)} shell sides on owning face {face}")


def require_quadratic_beam_coverage(geometry, mesh, edges, faces, check=None):
    """Prove B3 chord geometry and the shell connection at each station.

    A B3 follows its own straight chord even at an arc boundary. A distinct
    node must have a declared coupling to the corresponding shell station.
    Coordinates alone never establish connectivity.
    """
    require_boundary_beam_coverage(geometry, mesh, edges, faces, check, quadratic=True)


def _independent_chain(geometry, mesh, edge, elements, axis, stations, ties, stride, check, stage, offset):
    """Verify the requested beam stations against actual shell interpolation."""
    import numpy as np
    from ._independent_beams import CHORD_CURVES, _chain_weights, curved_shell_parameters
    from ._stage_cancellation import check_stage

    def fail():
        raise JointCoverageError(f"edge {edge} independent beam has invalid station coverage")

    if (not elements or len(stations) != stride * len(elements) + 1
            or stations[0] != 0. or stations[-1] != 1.
            or not np.all(np.diff(stations) > 0.)):
        fail()
    chain = []
    for i, element in enumerate(elements):
        body = mesh.beams.get(element, ())
        if len(body) != stride + 1 or (i and body[0] != chain[-1]):
            fail()
        chain.extend(body[1:] if i else body)
    if len(set(chain)) != len(chain) or edge in mesh.offset_nodes_of_edge:
        fail()

    tol = geometry.tolerance.effective_length(geometry.edge_length(edge))
    curved = isinstance(geometry.edges[edge].curve, CHORD_CURVES)
    params = (curved_shell_parameters(geometry, mesh, edge, axis, tol) if curved else
              np.asarray([geometry.closest_edge_point(edge, mesh.nodes[n])[1] for n in axis]))
    offset = np.asarray(offset, dtype=float).reshape(-1)
    if not np.all(np.diff(params) > 0.):
        fail()
    axis_ids = set(axis)
    points = geometry.sample_edge(edge, np.asarray(stations))
    for i, (node, t, point) in enumerate(zip(chain, stations, points, strict=True)):
        if i % 128 == 0:
            check_stage(check, stage)
        if node not in mesh.nodes:
            fail()
        interpolated = False
        if node in axis_ids:
            actual = mesh.nodes[node]
        else:
            record = ties.get(node)
            if record is None:
                fail()
            if len(record.plate_nodes) == 1:
                master, = record.plate_nodes
                if master not in axis_ids or record.weights != (1.,):
                    fail()
                actual = mesh.nodes[master]
            else:
                interpolated = True
                masters, weights = _chain_weights(axis, params, t, stride)
                if (record.plate_nodes != masters or len(record.weights) != len(weights)
                        or not np.allclose(record.weights, weights, rtol=0., atol=1.e-12)):
                    fail()
                actual = sum(w*mesh.nodes[n] for n, w in zip(masters, weights, strict=True))
            if not np.allclose(mesh.nodes[node]-actual, record.eccentricity, rtol=0., atol=tol):
                fail()
        # On a curved side, the interpolated FE position need not be
        # the exact source point. The weights above bind it to parameter t.
        if not (curved and interpolated) and not np.allclose(actual, point, rtol=0., atol=tol):
            fail()
        if i % stride == 0:
            shift = mesh.nodes[node]-point
            if len(offset) == 3:
                if not np.allclose(shift, offset, rtol=0., atol=tol):
                    fail()
            elif not np.isclose(np.linalg.norm(shift), abs(offset[0]), rtol=0., atol=tol):
                fail()
    return chain


def require_boundary_beam_coverage(geometry, mesh, edges, faces, check=None, *, quadratic,
                                   independent_stations=None, beam_offsets=None):
    import numpy as np
    from ._stage_cancellation import check_stage

    selected = set(faces)
    shared = sorted(e for e in edges if selected.intersection(geometry.faces_using_edge(e)))
    if not shared:
        return
    if mesh.is_quadratic != quadratic:
        raise JointCoverageError("boundary beam order disagrees with the shell")
    stride, family = (2, "B3") if quadratic else (1, "B2")
    stage = ("quad-first:quadratic-boundary-beam-validation" if quadratic
             else "quad-first:boundary-beam-validation")
    check_stage(check, stage)
    require_joint_coverage(geometry, mesh, shared, selected, exact=True)
    ties = {}
    for record in mesh.couplings.values():
        if record.beam_node in ties:
            raise JointCoverageError(f"duplicate beam coupling at node {record.beam_node}")
        ties[record.beam_node] = record
    seen = set()
    for edge in shared:
        axis = mesh.nodes_of_edge[edge]
        chain = mesh.offset_nodes_of_edge.get(edge) or axis
        elements = mesh.elements_of_edge.get(edge, ())
        independent = independent_stations and edge in independent_stations
        if independent:
            chain = _independent_chain(geometry, mesh, edge, elements, axis,
                                       independent_stations[edge], ties, stride, check, stage,
                                       (beam_offsets or {}).get(edge, 0.))
        elif len(chain) != len(axis) or stride * len(elements) + 1 != len(axis):
            raise JointCoverageError(f"edge {edge} has incomplete {family} coverage")
        tol = geometry.tolerance.effective_length(geometry.edge_length(edge))
        for i, element in enumerate(elements):
            if i % 128 == 0:
                check_stage(check, stage)
            body = tuple(chain[stride*i:stride*(i+1)+1])
            if (element in seen or tuple(mesh.beams.get(element, ())) != body
                    or len(set(body)) != stride+1 or any(node not in mesh.nodes for node in body)):
                raise JointCoverageError(f"edge {edge} {family} connectivity disagrees with its station chain")
            seen.add(element)
            if not quadratic:
                continue
            start, mid, end = (np.asarray(mesh.nodes[node]) for node in body)
            if not np.allclose(mid, .5*(start+end), rtol=0., atol=tol):
                raise JointCoverageError(f"edge {edge} B3 {element} is not straight-sided")
        if independent:
            continue
        for master, node in zip(axis, chain, strict=True):
            if node == master:
                continue
            record = ties.get(node)
            if (record is None or record.plate_nodes != (master,) or record.weights != (1.,)
                    or not np.allclose(record.eccentricity,
                                       np.subtract(mesh.nodes[node], mesh.nodes[master]),
                                       rtol=0., atol=tol)):
                raise JointCoverageError(
                    f"edge {edge} {family} node {node} requires a declared boundary attachment "
                    f"to shell station {master}")
