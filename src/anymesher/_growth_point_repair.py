"""PRIVATE last repair of a finished candidate refused for uneven neighbours only.

Automatic uses it when every method has been refused.  A few free points beside
the uneven pairs are moved along their own plane or cylinder.  Points on edges,
joints, members and mapped grids stay where they are, no element is added or
removed, and the ordinary quality report with the ordinary limits decides.

The search is deterministic: fixed directions and steps, ties by node number.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import copy
from math import cos, dist, fsum, pi, sin
from typing import Any

import numpy as np

from anygeometry.curves import Arc, EllipticArc, Straight
from anygeometry.model import GeometryModel
from anygeometry.surfaces import Cylinder, Plane

try:
    from anygeometry.line_ranges import LineRange
except ImportError:  # older supported ANYgeometry builds
    LineRange = Straight

from .errors import MeshError
from .mesh import Mesh
from .triangulation import orient2d

# Beyond this many pairs the mesh is not "nearly acceptable"; no round looks at more.
MAXIMUM_PAIRS = 256
MAXIMUM_ROUNDS = 6
_STEPS = (0.16, 0.08, 0.04, 0.02)  # of the mean edge length at the pair
_DIRECTIONS = tuple((cos(k * pi / 4.0), sin(k * pi / 4.0)) for k in range(8))
_MOVES_PER_STEP = 4
_SAMPLES = 32  # pieces of a curved edge per element side along it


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
    """The face and surface each free point may be moved along."""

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
        face_id = next(iter(faces))
        if face_id in surfaces:
            movable[node] = face_id, surfaces[face_id]
    return movable


def _moved(surface, point, first: float, second: float):
    """The point after a step of two lengths along the surface."""

    u, v = surface.local_uv(point)
    if type(surface) is Plane:
        lengths = float(np.linalg.norm(surface.u_vector)), float(np.linalg.norm(surface.v_vector))
    else:
        lengths = surface.radius * surface.sweep_angle, surface.height
    return surface.evaluate(u + first / lengths[0], v + second / lengths[1])


def _follows(curve, pieces: int) -> bool:
    """Whether a curve provably stays closer to its even pieces than half a piece is long.

    So for a circle, whose pieces span less than a quarter radian, and for an ellipse not
    much flatter than one: the bend over an angle d is at most a*d*d/8, a piece at least
    nearly b*d. Nothing of the kind holds for a free-form or intersection curve.
    """

    if type(curve) is Arc:
        return True
    if type(curve) is not EllipticArc:
        return False
    largest, smallest = np.linalg.svd(np.array((curve.u_vector, curve.v_vector)), compute_uv=False)
    return bool(abs(curve.sweep_angle) / pieces * largest <= 3.5 * smallest)


class _Outline:
    """The true edges of a face, sampled much closer than the mesh.

    The straight sides of the mesh cut a curved edge short. A point between such a side
    and the curve is inside the mesh's outline and yet off the face. ``project_to_face``
    does not tell: it samples a curved edge coarsely and clips a Plane to its unit patch.
    Only straight, circular and elliptic edges can be judged; no point of another face is moved.
    """

    def __init__(self, geometry: GeometryModel, mesh: Mesh, face_id: int):
        face = geometry.faces[face_id]
        self.surface, starts, ends, curved = face.surface, [], [], []
        for item in (item for loop in (face.loop, *face.holes) for item in loop):
            edge = geometry.edges[item.edge]
            curve = edge.curve
            straight = type(curve) in (Straight, LineRange)
            pieces = 1 if straight else _SAMPLES * max(1, len(mesh.nodes_of_edge.get(item.edge, ())) - 1)
            if not straight and not _follows(curve, pieces):
                raise ValueError("an edge curve that samples cannot stand for")
            points = np.array(geometry.sample_edge(item.edge, np.linspace(0.0, 1.0, pieces + 1)))
            # Edges meet in the vertex itself: a rounded end would leave a gap in the outline.
            points[0], points[-1] = geometry.vertices[edge.start].position, geometry.vertices[edge.end].position
            starts.append(points[:-1])
            ends.append(points[1:])
            curved.append(np.full(len(points) - 1, not straight))
        start, end, bent = np.concatenate(starts), np.concatenate(ends), np.concatenate(curved)
        self.bent = start[bent], end[bent]
        self.flat = [np.asarray([self.surface.local_uv(point) for point in points]) for points in (start, end)]

    def holds(self, point) -> bool:
        """Whether a point is on the face, and farther from every short piece of curve than that is long."""

        start, end = self.bent
        if type(self.surface) is Plane and not len(start):
            return True  # straight edges only: the sides of the cells decide exactly
        along = end - start
        square = np.einsum("ij,ij->i", along, along)
        share = np.clip(np.einsum("ij,ij->i", point - start, along) / np.where(square > 0.0, square, 1.0), 0.0, 1.0)
        away = point - start - share[:, None] * along
        if not np.all(np.einsum("ij,ij->i", away, away) > square):
            return False
        # Straight up from the point (along the axis of a cylinder) an odd number of edges is crossed.
        # The side a corner lies on is read from that corner alone, so pieces that share it agree.
        u, v = self.surface.local_uv(point)
        (first, last), near = self.flat, np.inf
        left, right = first[:, 0] - u, last[:, 0] - u
        if type(self.surface) is Cylinder:  # the short way round from the point
            turn = 2.0 * pi / abs(self.surface.sweep_angle)  # a full turn, in u
            left, right = left - turn * np.round(left / turn), right - turn * np.round(right / turn)
            near = 0.5 * turn  # a piece that seems longer passes behind the cylinder
        across = ((left > 0.0) != (right > 0.0)) & (np.abs(right - left) < near)
        left, right, first, last = left[across], right[across], first[across, 1], last[across, 1]
        # A corner straight above is itself, to the digit, for both edges that meet there.
        height = np.where(right == 0.0, last, first - left / (right - left) * (last - first))
        return int(np.count_nonzero(height > v)) % 2 == 1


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
        self.facing: dict[int, int] = {}

    def measure(self, element: int) -> float:
        points = [self.nodes[node] for node in self.corners[element]]
        return fsum(map(dist, points, points[1:] + points[:1])) / len(points)

    def turns(self, element: int, node: int, surface) -> list[int]:
        """The turn at every corner in the surface's own coordinates: 1, -1, or 0 for straight or unknown."""

        base_u, base_v = surface.local_uv(self.nodes[node])
        flat = []
        for corner in self.corners[element]:
            u, v = surface.local_uv(self.nodes[corner])
            u, v = u - base_u, v - base_v
            if type(surface) is Cylinder:
                turn = u * surface.sweep_angle  # the short way round, across the seam as well
                turn -= 2.0 * pi * round(turn / (2.0 * pi))
                u = turn / surface.sweep_angle
            flat.append((u, v))
        if type(surface) is Cylinder:
            wide = [u * surface.sweep_angle for u, _v in flat]
            if not max(wide) - min(wide) < 0.5 * pi:
                return [0]  # a cell over a quarter turn or more is too coarse to judge
        signs = (orient2d(a, b, c) for a, b, c in zip(flat[-1:] + flat[:-1], flat, flat[1:] + flat[:1]))
        return [(sign > 0.0) - (sign < 0.0) for sign in signs]

    def hold_sides(self, node: int, surface) -> bool:
        """Remember how the cells around a free point turn; a point beside an unclear cell stays."""

        for element in self.incident[node]:
            if element not in self.facing:
                turns = set(self.turns(element, node, surface))
                self.facing[element] = turns.pop() if len(turns) == 1 else 0
        return all(self.facing[element] for element in self.incident[node])

    def sides_kept(self, node: int, surface) -> bool:
        """Whether every corner around a moved point still turns as its cell did at the start.

        The outline of these cells is fixed. While none of them turns over on the
        surface they cover that outline once, so the point stays between its neighbours.
        """

        return all(set(self.turns(element, node, surface)) == {self.facing[element]}
                   for element in self.incident[node])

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


def _relax(patch: _Patch, movable, pair, inside) -> int:
    """Lower the excess around one pair; return the number of moves kept."""

    around = {node for element in pair for node in patch.corners[element]}
    ring = {element for node in around for element in patch.incident[node]}
    free = sorted(node for element in ring for node in patch.corners[element] if node in movable)
    free = [node for node in dict.fromkeys(free) if patch.hold_sides(node, movable[node][1])]
    if not free:
        return 0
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
                    point = tuple(map(float, _moved(movable[node][1], old, a * step * length, b * step * length)))
                    patch.place(node, point)
                    gain = before - patch.excess(cells)
                    if gain > 1.0e-9:
                        trials.append((-gain, node, index, point))
                patch.place(node, old)
            for _gain, node, _index, point in sorted(trials):
                old = patch.nodes[node]
                patch.place(node, point)
                if (patch.sides_kept(node, movable[node][1]) and patch.shapes_pass(patch.incident[node])
                        and inside(node, point)):
                    kept += 1
                    break
                patch.place(node, old)
            else:
                break
    return kept


def _inside(geometry: GeometryModel, mesh: Mesh, face_id: int, point, outlines: dict[int, _Outline | None]) -> bool:
    """Whether a moved point is on the trimmed face itself."""

    if face_id not in outlines:
        try:
            outlines[face_id] = _Outline(geometry, mesh, face_id)
        except Exception:  # edges that cannot be judged: no point of this face is moved
            outlines[face_id] = None
    outline = outlines[face_id]
    return outline is not None and outline.holds(np.asarray(point, dtype=float))


def repair_growth_by_moving_points(
    geometry: GeometryModel, mesh: Mesh, quality: Mapping[str, Any], options: Any,
    *, cancellation_check: Callable[[str], None] | None = None,
) -> tuple[Mesh | None, Mapping[str, Any], dict[str, Any]]:
    """Return an accepted copy with a few points moved, or ``None``."""

    from .hybrid import (_check_cancellation, _declared_junction_core_edges, _element_growth, _neutral_shell_core,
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
    outlines: dict[int, _Outline | None] = {}

    def inside(node: int, point) -> bool:
        return _inside(geometry, mesh, movable[node][0], point, outlines)

    current = copy(mesh)
    for _round in range(MAXIMUM_ROUNDS):
        # The report's own pairs; each is then brought below the plain limit.
        current.nodes = {node: np.array(point, dtype=float) for node, point in patch.nodes.items()}
        pairs = [tuple(pair[:2]) for pair in _element_growth(
            current, limit=quality["effective_growth_limit"])[1]][:MAXIMUM_PAIRS]
        kept = 0
        for pair in pairs:
            _check_cancellation(cancellation_check, "uneven neighbour repair")
            kept += _relax(patch, movable, pair, inside)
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
