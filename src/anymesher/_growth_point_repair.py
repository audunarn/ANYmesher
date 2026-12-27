"""PRIVATE last repair of a finished candidate refused for uneven neighbours only.

Automatic uses it when every method has been refused.  A few free points beside
the uneven pairs are moved along their own plane or cylinder.  Points on edges,
joints, members and mapped grids stay where they are, no element is added or
removed, and the ordinary quality report with the ordinary limits decides.

The search is deterministic: fixed directions and steps, ties by node number.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from math import cos, dist, fsum, pi, sin
from typing import Any

import numpy as np

from anygeometry.model import GeometryModel
from anygeometry.surfaces import Cylinder, Plane

from .errors import MeshError
from .mesh import Mesh

# Beyond this many pairs the mesh is not "nearly acceptable"; no round looks at more.
MAXIMUM_PAIRS = 256
MAXIMUM_ROUNDS = 6
_STEPS = (0.16, 0.08, 0.04, 0.02)  # of the mean edge length at the pair
_DIRECTIONS = tuple((cos(k * pi / 4.0), sin(k * pi / 4.0)) for k in range(8))
_MOVES_PER_STEP = 4


def growth_only(mesh: Any, quality: Mapping[str, Any]) -> bool:
    """Whether uneven neighbours are the only fault of a mostly four-sided mesh."""

    return (type(mesh) is Mesh and mesh.order == "linear" and not quality["accepted"]
            and not any(quality["violation_counts"].values())
            and 0 < quality["growth_violation_count"] <= MAXIMUM_PAIRS
            and len(mesh.quads) > len(mesh.tris))


def best_stage(candidates) -> str | None:
    """The stage of the candidate with the fewest uneven pairs, first of equals."""

    fit = [(quality["growth_violation_count"], order, stage)
           for order, (stage, mesh, quality) in enumerate(candidates) if growth_only(mesh, quality)]
    return min(fit)[2] if fit else None


def _movable(geometry: GeometryModel, mesh: Mesh, incident) -> dict[int, Any]:
    """The surface each free point may be moved along."""

    fixed = {int(node) for node in mesh.node_of_vertex.values()}
    for table in (mesh.nodes_of_edge, mesh.offset_nodes_of_edge, mesh.nodes_of_member, mesh.beams):
        fixed.update(int(node) for nodes in table.values() for node in nodes)
    for coupling in mesh.couplings.values():
        fixed.add(int(coupling.beam_node))
        fixed.update(int(node) for node in coupling.plate_nodes)
    fixed.update(int(node) for pair in mesh.declared_plate_junction_edges for node in pair)
    owners: dict[int, set[int]] = {}
    for face, elements in mesh.elements_of_face.items():
        for element in elements:
            for node in mesh.corners_of(element):
                owners.setdefault(node, set()).add(face)
    surfaces = {}
    for face_id in mesh.elements_of_face:
        face = geometry.faces.get(face_id)
        if (face is not None and type(face.surface) in (Plane, Cylinder) and face.parameterization is None
                and face_id not in mesh.grid_of_face and face_id not in mesh.block_grids_of_face):
            surfaces[face_id] = face.surface
    movable = {}
    for node, faces in owners.items():
        if node in fixed or len(faces) != 1 or node not in incident:
            continue
        surface = surfaces.get(next(iter(faces)))
        if surface is not None:
            movable[node] = surface
    return movable


def _moved(surface, point, first: float, second: float):
    """The point after a step of two lengths along the surface."""

    u, v = surface.local_uv(point)
    if type(surface) is Plane:
        lengths = float(np.linalg.norm(surface.u_vector)), float(np.linalg.norm(surface.v_vector))
    else:
        lengths = surface.radius * surface.sweep_angle, surface.height
    return surface.evaluate(u + first / lengths[0], v + second / lengths[1])


class _Patch:
    """Element sizes and shapes around moved points, read from the live mesh."""

    def __init__(self, mesh: Mesh, options):
        self.mesh, self.options = mesh, options
        self.corners = {element: mesh.corners_of(element) for element in sorted(mesh.shells)}
        self.incident: dict[int, list[int]] = {}
        sides: dict[tuple[int, int], list[int]] = {}
        for element, body in self.corners.items():
            for a, b in zip(body, body[1:] + body[:1]):
                self.incident.setdefault(a, []).append(element)
                sides.setdefault((min(a, b), max(a, b)), []).append(element)
        self.neighbours: dict[int, list[int]] = {}
        for pair in sides.values():
            if len(pair) == 2:
                self.neighbours.setdefault(pair[0], []).append(pair[1])
                self.neighbours.setdefault(pair[1], []).append(pair[0])
        self.nodes = {node: tuple(map(float, point)) for node, point in mesh.nodes.items()}
        self.size = {element: self.measure(element) for element in self.corners}
        self.facing: dict[int, tuple[float, ...]] = {}

    def measure(self, element: int) -> float:
        points = [self.nodes[node] for node in self.corners[element]]
        return fsum(map(dist, points, points[1:] + points[:1])) / len(points)

    def turns(self, element: int) -> list[tuple[float, float, float]]:
        """The normal at every corner, as long as twice the corner triangle's area."""

        body, made = self.corners[element], []
        for a, b, c in zip(body[-1:] + body[:-1], body, body[1:] + body[:1]):
            p, q, r = self.nodes[a], self.nodes[b], self.nodes[c]
            u, v = [q[i] - p[i] for i in range(3)], [r[i] - q[i] for i in range(3)]
            made.append((u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]))
        return made

    def hold_sides(self, elements) -> None:
        """Remember which way these cells face before any point is moved."""

        for element in elements:
            if element not in self.facing:
                self.facing[element] = tuple(fsum(axis) for axis in zip(*self.turns(element)))

    def sides_kept(self, elements) -> bool:
        """Whether every corner still turns the way its cell faced at the start.

        The outline of the cells around a moved point is fixed. As long as none of
        them turns over, they cover that outline once, so the point cannot leave
        the material or pass a neighbour.
        """

        return all(fsum(a * b for a, b in zip(turn, self.facing[element])) > 0.0
                   for element in elements for turn in self.turns(element))

    def excess(self, elements) -> float:
        """How far the pairs touching these elements are above the limit, in sum."""

        limit, total, seen = self.options.max_element_growth, [], set()
        for element in elements:
            for other in self.neighbours.get(element, ()):
                pair = (min(element, other), max(element, other))
                if pair not in seen:
                    seen.add(pair)
                    a, b = self.size[element], self.size[other]
                    ratio = max(a, b) / min(a, b) if min(a, b) > 0.0 else float("inf")
                    if ratio > limit:
                        total.append(ratio - limit)
        return fsum(total)

    def shapes_pass(self, elements) -> bool:
        """The mesher's own shape measures against the requested limits."""

        from .core import MeshCore
        from .quality_v2 import MeshValidityError, evaluate_quality

        names = sorted({node for element in elements for node in self.corners[element]})
        tris = [self.corners[e] for e in elements if len(self.corners[e]) == 3]
        quads = [self.corners[e] for e in elements if len(self.corners[e]) == 4]
        try:
            quality = evaluate_quality(MeshCore.from_id_connectivity(
                np.asarray([self.nodes[node] for node in names], dtype=float), node_ids=np.asarray(names),
                triangles=np.asarray(tris, dtype=np.int64).reshape((-1, 3)),
                quadrilaterals=np.asarray(quads, dtype=np.int64).reshape((-1, 4))))
        except MeshValidityError:  # a folded cell
            return False
        policy = self.options.quality_policy
        return all(
            np.all(group.scaled_jacobian >= policy.minimum_scaled_jacobian)
            and np.all(group.aspect_ratio <= policy.maximum_aspect_ratio)
            and np.all(group.minimum_angle >= policy.minimum_angle)
            and np.all(group.maximum_angle <= policy.maximum_angle)
            and np.all(group.warpage <= policy.maximum_warpage)
            for group in (quality.triangles, quality.quadrilaterals))

    def place(self, node: int, point) -> None:
        self.nodes[node] = point
        for element in self.incident[node]:
            self.size[element] = self.measure(element)


def _relax(patch: _Patch, movable, pair) -> int:
    """Lower the excess around one pair; return the number of moves kept."""

    around = {node for element in pair for node in patch.corners[element]}
    ring = {element for node in around for element in patch.incident[node]}
    free = sorted(node for element in ring for node in patch.corners[element] if node in movable)
    free = list(dict.fromkeys(free))
    if not free:
        return 0
    patch.hold_sides({element for node in free for element in patch.incident[node]})
    length = 0.5 * (patch.size[pair[0]] + patch.size[pair[1]])
    kept = 0
    for step in _STEPS:
        for _ in range(_MOVES_PER_STEP):
            trials = []
            for node in free:
                old, cells = patch.nodes[node], patch.incident[node]
                before = patch.excess(cells)
                if not before:
                    continue
                for index, (a, b) in enumerate(_DIRECTIONS):
                    point = tuple(map(float, _moved(movable[node], old, a * step * length, b * step * length)))
                    patch.place(node, point)
                    gain = before - patch.excess(cells)
                    if gain > 1.0e-9:
                        trials.append((-gain, node, index, point))
                patch.place(node, old)
            for _gain, node, _index, point in sorted(trials):
                old = patch.nodes[node]
                patch.place(node, point)
                if patch.sides_kept(patch.incident[node]) and patch.shapes_pass(patch.incident[node]):
                    kept += 1
                    break
                patch.place(node, old)
            else:
                break
    return kept


def repair_growth_by_moving_points(
    geometry: GeometryModel, mesh: Mesh, quality: Mapping[str, Any], options: Any,
    *, cancellation_check: Callable[[str], None] | None = None,
) -> tuple[Mesh | None, Mapping[str, Any], dict[str, Any]]:
    """Return an accepted copy with a few points moved, or ``None``."""

    from .hybrid import (_check_cancellation, _declared_junction_core_edges, _neutral_shell_core,
                         _preserve_stage_cancellation, _structured_quality_report)
    from .quality_v2 import assert_valid_mesh
    from .serialize import mesh_from_dict, mesh_to_dict

    record: dict[str, Any] = {
        "kind": "growth_point_repair", "committed": False, "moved_node_ids": [], "largest_move": 0.0,
        "initial_growth_violation_count": int(quality["growth_violation_count"]),
        "initial_maximum_growth": float(quality["maximum_adjacent_element_growth"]),
    }
    if type(geometry) is not GeometryModel or not growth_only(mesh, quality):
        return None, quality, record
    patch = _Patch(mesh, options)
    movable = _movable(geometry, mesh, patch.incident)
    for _round in range(MAXIMUM_ROUNDS):
        # The pairs the report refuses; each is then brought below the plain limit.
        pairs = sorted(
            (a, b) for a, others in patch.neighbours.items() for b in set(others)
            if a < b and max(patch.size[a], patch.size[b]) > quality["effective_growth_limit"] * min(
                patch.size[a], patch.size[b]))[:MAXIMUM_PAIRS]
        kept = 0
        for pair in pairs:
            _check_cancellation(cancellation_check, "uneven neighbour repair")
            kept += _relax(patch, movable, pair)
        if not kept:
            break
    moved = [node for node in sorted(movable) if patch.nodes[node] != tuple(map(float, mesh.nodes[node]))]
    if not moved:
        return None, quality, record
    candidate = mesh_from_dict(mesh_to_dict(mesh))
    candidate.hybrid_diagnostics = dict(mesh.hybrid_diagnostics)
    candidate.seeding = mesh.seeding  # divisions and classes: no edge point is moved
    for node in moved:
        candidate.nodes[node] = np.array(patch.nodes[node], dtype=float)
    try:
        core = _neutral_shell_core(candidate)
        assert_valid_mesh(core, declared_plate_junction_edges=_declared_junction_core_edges(candidate, core))
    except MeshError as error:
        _preserve_stage_cancellation(error)
        return None, quality, record
    final = _structured_quality_report(candidate, options)
    record.update(
        moved_node_ids=moved,
        largest_move=max(dist(patch.nodes[node], tuple(map(float, mesh.nodes[node]))) for node in moved),
        final_growth_violation_count=int(final["growth_violation_count"]),
        final_maximum_growth=float(final["maximum_adjacent_element_growth"]))
    if not final["accepted"]:
        return None, quality, record
    record["committed"] = True
    return candidate, final, record
