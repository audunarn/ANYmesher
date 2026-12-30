"""Edge seeding: how many elements each line is divided into.

Under mapped meshing this is the piece with no fallback, so it gets solved
explicitly rather than guessed at.

Every edge carries a division count ``n``.  A mapped face requires its
opposite sides to agree::

    sum(n over side 0) == sum(n over side 2)
    sum(n over side 1) == sum(n over side 3)

A shared edge has exactly one ``n``, which is where persistent topology pays
off: conformity between neighbouring faces becomes automatic rather than a
coincident-node tolerance problem.  But the constraints **propagate across the
whole assembly** -- seeding one edge forces its opposite, which forces the
neighbouring face's edge across the shared boundary, and so on.

The solve is:

1. derive a desired ``n`` per edge by integrating the size field along it --
   just ``length / target`` when the field is uniform -- or take an explicit
   override;
2. union-find the forced equalities -- opposite sides that are both a single
   edge must have equal ``n`` -- into equivalence classes holding one ``n``;
3. bounded iterative repair for multi-edge chains: raise the coarser side to
   match the finer, refining the coarsest edges first;
4. re-verify, and report any unresolvable configuration by naming the face.

Repair only ever refines, so the process is monotone.  Pathological cyclic
topologies are caught by a sweep cap rather than looping forever.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import operator
from typing import Dict, Iterable, List, Mapping, Sequence

import numpy as np

from anygeometry.curves import Straight
from anygeometry.entities import Edge, Face, OrientedEdge
from anygeometry.model import GeometryModel
from anygeometry.surfaces import Plane

from ._seeding_feasibility import contradictory_equations
from .refinement import SizeField

__all__ = [
    "Seeding",
    "SeedingConflict",
    "SeedingInfeasible",
    "edge_demand",
    "edge_distribution",
    "solve_seeding",
]

# Samples per edge when integrating a size field.  The field varies smoothly
# and only its integral is wanted, so this is plenty; it is fixed rather than
# adaptive so two runs of the same model always seed identically.
_FIELD_SAMPLES = 64


class SeedingConflict(ValueError):
    """Raised when no division count satisfies every mapped-face constraint."""


class SeedingInfeasible(SeedingConflict):
    """The opposite-side equations are proven to have no solution.

    ``face_ids`` are the faces whose equations contradict each other and
    ``edge_ids`` the edges on the contradicting sides.
    """

    def __init__(self, message: str, *, face_ids: Sequence[int] = (),
                 edge_ids: Sequence[int] = ()) -> None:
        super().__init__(message)
        self.face_ids = tuple(face_ids)
        self.edge_ids = tuple(edge_ids)


def _exhausted(message: str) -> SeedingConflict:
    """A refusal that means the repair gave up, not that a cause is known."""

    error = SeedingConflict(message)
    error._repair_exhausted = True
    return error


@dataclass
class Seeding:
    """Division counts per edge, satisfying every mapped-face constraint.

    Carries the size field it was solved against so node *placement* grades the
    same way the counts did.  A seeding solved for one field and used to place
    nodes against another would put the right number of nodes in the wrong
    places.
    """

    divisions: Dict[int, int]
    sweeps: int = 0
    classes: Dict[int, int] = field(default_factory=dict)
    size_field: SizeField | None = None

    def __getitem__(self, edge_id: int) -> int:
        return self.divisions[edge_id]

    def side_divisions(self, side: Sequence[OrientedEdge]) -> int:
        return sum(self.divisions[item.edge] for item in side)

    def total_elements_estimate(self, geometry: GeometryModel) -> int:
        """Shell element count the current seeding would produce."""

        total = 0
        for face in geometry.faces.values():
            sides = face.sides()
            total += self.side_divisions(sides[0]) * self.side_divisions(sides[1])
        return total


def edge_demand(
    geometry: GeometryModel, edge_id: int, size_field: SizeField
) -> float:
    """How many elements a size field asks for along one edge.

    The integral of ``ds / size(s)``: with a uniform field this is just
    ``length / target``, and with a graded one it counts each stretch of the
    edge against the size wanted *there*.  Returned unrounded so the caller
    decides how to turn it into a whole number of divisions.
    """

    if size_field.is_uniform:
        return geometry.edge_length(edge_id) / size_field.target_size

    # Entity overrides scale one edge's demand by its own size.  With no
    # spatial zones the field is constant, so this is exactly length / size
    # (the same expression a global target of that size would give).
    entity_size = getattr(size_field, "edge_sizes", {}).get(int(edge_id))
    if not getattr(size_field, "zones", ()):
        size = size_field.target_size if entity_size is None else entity_size
        return geometry.edge_length(edge_id) / size

    parameters = np.linspace(0.0, 1.0, _FIELD_SAMPLES + 1)
    points = geometry.sample_edge(edge_id, parameters)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    # Size at each segment midpoint, which is where the segment is spent.
    midpoints = 0.5 * (points[:-1] + points[1:])
    sizes = size_field.size_at(midpoints)
    if entity_size is not None:
        if entity_size > size_field.target_size:
            # Coarse entity: the (global-clamped) field is scaled up so a
            # spatial refine zone still refines this edge proportionally.
            sizes = sizes * (entity_size / size_field.target_size)
        else:
            # Fine entity: an implicit plate zone may already ask this much.
            sizes = np.minimum(sizes, entity_size)
    return float(np.sum(steps / sizes))


def edge_distribution(
    geometry: GeometryModel, edge_id: int, divisions: int, size_field: SizeField,
    *, _cumulative_demand=None,
) -> np.ndarray:
    """Interior node parameters along an edge, graded by the size field.

    Nodes are placed at equal spacing in the *unit mesh* -- the coordinate in
    which one unit is one element -- so a stretch asking for half the size gets
    twice the nodes.  With a uniform field this reduces to equal spacing in
    arc length, and for a straight line or an arc that is equal spacing in
    parameter, which is exactly what the ungraded mesher already did.
    """

    if divisions < 2:
        return np.zeros(0, dtype=float)

    parameters = np.linspace(0.0, 1.0, _FIELD_SAMPLES + 1)
    points = geometry.sample_edge(edge_id, parameters)
    steps = np.linalg.norm(np.diff(points, axis=0), axis=1)
    midpoints = 0.5 * (points[:-1] + points[1:])
    sizes = size_field.size_at(midpoints)
    if _cumulative_demand is None:
        cumulative = np.concatenate(([0.0], np.cumsum(steps / sizes)))
    else:
        cumulative = _cumulative_demand(steps, sizes)
    total = float(cumulative[-1])
    if total <= 0.0:
        raise SeedingConflict(f"edge {edge_id} has no length to divide")

    wanted = np.arange(1, divisions, dtype=float) * total / divisions
    # Monotone, so a plain interpolation inverts it.
    return np.interp(wanted, cumulative, parameters)


class _UnionFind:
    def __init__(self) -> None:
        self._parent: Dict[int, int] = {}

    def add(self, item: int) -> None:
        self._parent.setdefault(item, item)

    def find(self, item: int) -> int:
        self.add(item)
        root = item
        while self._parent[root] != root:
            root = self._parent[root]
        # Path compression.
        while self._parent[item] != root:
            self._parent[item], item = root, self._parent[item]
        return root

    def union(self, left: int, right: int) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            # Keep the lower ID as the representative so results are stable.
            if right_root < left_root:
                left_root, right_root = right_root, left_root
            self._parent[right_root] = left_root


def _raise_side_minimum(
    side: Sequence[OrientedEdge],
    minimum: int,
    *,
    desired: Dict[int, int],
    demands: Mapping[int, float],
) -> None:
    """Refine one mapped side deterministically to a minimum station count."""

    while sum(desired[item.edge] for item in side) < minimum:
        chosen = max(
            (item.edge for item in side),
            key=lambda edge_id: (
                demands[edge_id] / desired[edge_id],
                -edge_id,
            ),
        )
        desired[chosen] += 1


def _apply_face_shape_minimums(
    faces: Sequence[Face],
    *,
    desired: Dict[int, int],
    demands: Mapping[int, float],
    localized_structured_face_ids: frozenset[int] = frozenset(),
    composite_structured_face_ids: frozenset[int] = frozenset(),
) -> None:
    """Bound mapped-axis station anisotropy before compatibility solving.

    Imprinting can create a geometrically thin four-sided strip. Target-size
    seeding alone then assigns one division through the thickness but leaves
    target-sized stations along the strip, forcing acute native transition
    cells. Keep every model edge and station endpoint authoritative while
    refining the coarser axis to the 30-degree triangular spacing bound.
    """

    for face in faces:
        sides = face.sides()
        # A simple mapped quad has an independent, unchanged final aspect and
        # growth gate. Its thin axis need not impose the native triangle's
        # 30-degree spacing bound on every opposite-side seed class.
        maximum_step_ratio = (
            3.0 if face.id in localized_structured_face_ids
            and (all(len(side) == 1 for side in sides)
                 or face.id in composite_structured_face_ids)
            else 1.7320508075688772  # sqrt(3), tan(30 deg) inverse
        )
        axes: list[tuple[tuple[int, int], float, float]] = []
        for pair in ((0, 2), (1, 3)):
            axis_demand = max(
                sum(demands[item.edge] for item in sides[index])
                for index in pair
            )
            axis_count = max(
                sum(desired[item.edge] for item in sides[index])
                for index in pair
            )
            axes.append((pair, axis_demand, axis_demand / axis_count))
        reference_step = min(item[2] for item in axes)
        if reference_step <= 0.0:
            continue
        for pair, axis_demand, axis_step in axes:
            local_reference = reference_step
            if face.id in composite_structured_face_ids:
                # A short segment constrains the transverse spacing for local
                # aspect, not every segment around the entire face. Keep the
                # existing mapped ratio 3 and all final element quality gates.
                transverse = (1, 3) if pair == (0, 2) else (0, 2)
                local_reference = min(
                    demands[item.edge] / desired[item.edge]
                    for index in transverse for item in sides[index]
                )
            if axis_step <= maximum_step_ratio * local_reference:
                continue
            minimum = max(
                1,
                int(np.ceil(axis_demand / (maximum_step_ratio * local_reference))),
            )
            for index in pair:
                _raise_side_minimum(
                    sides[index],
                    minimum,
                    desired=desired,
                    demands=demands,
                )


def _apply_face_boundary_minimums(
    faces: Sequence[Face],
    *,
    desired: Dict[int, int],
    demands: Mapping[int, float],
    maximum_step_ratio: float = 1.25,
    localized_structured_face_ids: frozenset[int] = frozenset(),
    composite_structured_face_ids: frozenset[int] = frozenset(),
) -> None:
    """Prevent short imprint segments from forcing abrupt native transitions."""

    for face in faces:
        if (face.id in localized_structured_face_ids and len(face.corners) == 4
                and not face.holes
                and (all(len(side) == 1 for side in face.sides())
                     or face.id in composite_structured_face_ids)):
            # The mapped-axis and final quality checks handle this block.
            # Propagating its shortest edge around the entire boundary makes
            # an isolated thin strip set the resolution of distant bays.
            continue
        loops = (face.loop,) + face.holes
        edge_ids = tuple(
            dict.fromkeys(item.edge for loop in loops for item in loop)
        )
        if not edge_ids:
            continue
        reference_step = min(
            demands[edge_id] / desired[edge_id]
            for edge_id in edge_ids
        )
        if reference_step <= 0.0:
            continue
        for edge_id in edge_ids:
            minimum = max(
                1,
                int(
                    np.ceil(
                        demands[edge_id]
                        / (maximum_step_ratio * reference_step)
                    )
                ),
            )
            desired[edge_id] = max(desired[edge_id], minimum)


def _composite_structured_faces(
    geometry: GeometryModel,
    size_field: SizeField,
    faces: Sequence[Face],
    localized: frozenset[int],
    demands: Mapping[int, float] | None = None,
) -> frozenset[int]:
    """Extend localized sizing only to native uniform straight planar blocks.

    Explicit Plane support is already the affine-chart contract. Boundary
    stations are retained individually: removing the shortest-segment heuristic
    changes demands, never topology, pins or the opposite-side equations. The
    structured caller still checks actual aspect, growth and Jacobian quality.
    Custom supports/fields and nonuniform refinement retain their old route.
    """
    if not localized or type(geometry) is not GeometryModel or type(size_field) is not SizeField:
        return frozenset()
    if not size_field.is_uniform:
        return frozenset()
    return frozenset(
        face.id for face in faces
        if type(face) is Face and face.id in localized
        and len(face.corners) == 4 and not face.holes and len(face.loop) > 4
        and type(face.surface) is Plane and face.parameterization is None
        and (demands is None or all(demands[item.edge] > 0.0 for item in face.loop))
        and all(type(item) is OrientedEdge
                and type(geometry.edges[item.edge]) is Edge
                and type(geometry.edges[item.edge].curve) is Straight
                for item in face.loop)
    )


def solve_seeding(
    geometry: GeometryModel,
    *,
    target_size: float | None = None,
    size_field: SizeField | None = None,
    overrides: Mapping[int, int] | None = None,
    minimum_divisions: Mapping[int, int] | None = None,
    edge_ids: Iterable[int] | None = None,
    unstructured_face_ids: Iterable[int] = (),
    max_sweeps: int = 200,
    max_divisions: int = 100_000,
    maximum_adjacent_growth: float | None = None,
    localized_structured_face_ids: Iterable[int] = (),
    cancellation_check=None,
) -> Seeding:
    """Resolve division counts for every edge.

    ``target_size`` is the desired element edge length; pass a ``size_field``
    instead to seed against local refinement zones.  ``overrides`` pins
    specific edges; pinned edges are never refined, so a pinned edge that
    conflicts with another pinned edge is reported instead of being silently
    overridden.  ``minimum_divisions`` raises the unpinned initial demand
    before opposite-side constraints are solved. Faces explicitly delegated to
    local unstructured refinement keep shared edge demand/overrides, but do not
    impose mapped-axis compatibility or whole-face uniform transition estimates.
    Generated-mesh quality gates remain authoritative.
    ``localized_structured_face_ids`` is used by the quality-gated structured
    planner for existing planar mapped faces: simple quads retain their
    vertices and growth constraints without imposing the shortest boundary
    segment on an entire face.
    """

    if size_field is None:
        if target_size is None:
            raise ValueError("solve_seeding needs a target_size or a size_field")
        size_field = SizeField(geometry, target_size)
    elif target_size is not None and target_size != size_field.target_size:
        raise ValueError(
            "solve_seeding was given both a target_size and a size_field with "
            "a different target; pass one or the other"
        )

    unstructured_faces = frozenset(int(face) for face in unstructured_face_ids)
    if not unstructured_faces.issubset(geometry.faces):
        raise SeedingConflict("unstructured seeding references unknown faces")
    overrides = dict(overrides or {})
    minimum_divisions = dict(minimum_divisions or {})
    if maximum_adjacent_growth is not None and (
            not np.isfinite(maximum_adjacent_growth) or maximum_adjacent_growth <= 1.):
        raise SeedingConflict("adjacent growth must be finite and greater than one")
    localized_structured_faces = frozenset(
        int(face_id) for face_id in localized_structured_face_ids
    )
    if not localized_structured_faces.issubset(geometry.faces):
        raise SeedingConflict("localized structured spacing references unknown faces")
    edges = (
        list(geometry.edges)
        if edge_ids is None
        else list(dict.fromkeys(int(e) for e in edge_ids))
    )
    for edge_id in overrides:
        if edge_id not in geometry.edges:
            raise SeedingConflict(f"override given for unknown edge {edge_id}")
        if overrides[edge_id] < 1:
            raise SeedingConflict(
                f"edge {edge_id} override must be at least 1 division"
            )
    for edge_id, count in minimum_divisions.items():
        if edge_id not in geometry.edges or isinstance(count, bool) or not isinstance(count, int) or count < 1:
            raise SeedingConflict(f"edge {edge_id} minimum division count is invalid")

    demands = {
        edge_id: float(edge_demand(geometry, edge_id, size_field))
        for edge_id in edges
    }
    desired = {
        edge_id: max(1, int(round(demands[edge_id])),
                     minimum_divisions.get(edge_id, 1) if edge_id not in overrides else 1)
        for edge_id in edges
    }

    boundary_faces = [
        face
        for face in geometry.faces.values()
        if face.id not in unstructured_faces and all(
            item.edge in desired
            for loop in (face.loop,) + face.holes
            for item in loop
        )
    ]
    composite_structured_faces = _composite_structured_faces(
        geometry, size_field, boundary_faces, localized_structured_faces, demands,
    )
    _apply_face_boundary_minimums(
        boundary_faces,
        desired=desired,
        demands=demands,
        localized_structured_face_ids=localized_structured_faces,
        composite_structured_face_ids=composite_structured_faces,
    )

    faces = [
        face
        for face in boundary_faces
        if len(face.corners) == 4
        and not face.holes
        and all(item.edge in desired for item in face.loop)
    ]
    _apply_face_shape_minimums(
        faces, desired=desired, demands=demands,
        localized_structured_face_ids=localized_structured_faces,
        composite_structured_face_ids=composite_structured_faces,
    )

    union = _UnionFind()
    for edge_id in edges:
        union.add(edge_id)
    for face in faces:
        sides = face.sides()
        for first, second in ((0, 2), (1, 3)):
            if len(sides[first]) == 1 and len(sides[second]) == 1:
                union.union(sides[first][0].edge, sides[second][0].edge)

    members: Dict[int, List[int]] = {}
    for edge_id in edges:
        members.setdefault(union.find(edge_id), []).append(edge_id)

    counts: Dict[int, int] = {}
    locked: Dict[int, bool] = {}
    for root, group in members.items():
        pinned = {
            overrides[edge_id] for edge_id in group if edge_id in overrides
        }
        if len(pinned) > 1:
            raise SeedingConflict(
                "conflicting division overrides on edges "
                f"{sorted(e for e in group if e in overrides)}: "
                f"{sorted(pinned)}. These edges are forced to share a division "
                "count by opposite-side constraints."
            )
        if pinned:
            counts[root] = pinned.pop()
            locked[root] = True
        else:
            # Err finer: taking the max never under-refines a shared edge.
            counts[root] = max(desired[edge_id] for edge_id in group)
            locked[root] = False

    # Repair ranks edges by how many elements the field wants along them, not
    # by raw length, so grading steers refinement to where it is asked for.
    # Under a uniform field this is length divided by a constant, so the
    # ordering -- and therefore the resulting mesh -- is unchanged.
    sweeps = 0
    try:
        for sweeps in range(1, max_sweeps + 1):
            if cancellation_check is not None:
                cancellation_check("global seed compatibility and growth")
            changed = False
            for face in faces:
                sides = face.sides()
                for first, second in ((0, 2), (1, 3)):
                    if _repair_axis(
                        face,
                        sides[first],
                        sides[second],
                        union=union,
                        counts=counts,
                        locked=locked,
                        demands=demands,
                        max_divisions=max_divisions,
                    ):
                        changed = True
            if maximum_adjacent_growth is not None:
                changed |= _repair_composite_growth(
                    faces, composite_structured_faces, union, counts, locked,
                    demands, maximum_adjacent_growth, max_divisions,
                )
                changed |= _repair_growth(geometry, faces, union, counts, locked,
                                          maximum_adjacent_growth, max_divisions)
            if not changed:
                break
        else:
            raise _exhausted(
                f"edge seeding did not settle within {max_sweeps} sweeps; the "
                "faces form a constraint cycle that keeps forcing refinement. "
                "Pin division counts with overrides, or split the offending faces."
            )
    except SeedingConflict as error:
        # Reached only where seeding refuses anyway, so successful requests
        # never run the exact check.
        if getattr(error, "_repair_exhausted", False):
            _refuse_if_infeasible(faces, union, counts, locked, cancellation_check)
        raise

    divisions = {edge_id: counts[union.find(edge_id)] for edge_id in edges}
    _verify(geometry, faces, divisions)
    return Seeding(
        divisions=divisions,
        sweeps=sweeps,
        classes={edge_id: union.find(edge_id) for edge_id in edges},
        size_field=size_field,
    )


def _refuse_if_infeasible(faces, union, counts, locked, cancellation_check) -> None:
    """Replace an exhausted repair by a proof that no counts exist, if there is one."""

    check = None if cancellation_check is None else (
        lambda: cancellation_check("seeding feasibility"))
    equations = []
    owners = []
    for number, face in enumerate(faces):
        if check is not None and number % 256 == 0:
            check()
        sides = face.sides()
        for first, second in ((0, 2), (1, 3)):
            terms: Dict[int, int] = {}
            constant = 0
            for sign, index in ((1, first), (-1, second)):
                for item in sides[index]:
                    root = union.find(item.edge)
                    if locked[root]:
                        # Exact integers: a NumPy pin must not wrap around, and a
                        # non-integral one leaves the question unanswered.
                        try:
                            constant += sign * operator.index(counts[root])
                        except TypeError:
                            if check is not None:
                                check()
                            return
                    else:
                        terms[root] = terms.get(root, 0) + sign
            terms = {root: value for root, value in terms.items() if value}
            if terms or constant:
                equations.append((terms, constant))
                owners.append((
                    face.id,
                    tuple(item.edge for item in sides[first]),
                    tuple(item.edge for item in sides[second]),
                ))
    found = contradictory_equations(equations, check=check)
    if found is None:
        return
    chosen = [owners[index] for index in found]
    face_ids = sorted({face_id for face_id, _, _ in chosen})
    edge_ids = sorted({edge for _, left, right in chosen for edge in left + right})
    detail = "; ".join(
        f"face {face_id}: edges {list(left)} against edges {list(right)}"
        for face_id, left, right in chosen[:8])
    if len(chosen) > 8:
        detail += f"; and {len(chosen) - 8} more"
    raise SeedingInfeasible(
        f"edge seeding has no solution: the opposite-side equations of faces {face_ids} "
        "cannot all hold with at least one division per edge, given the counts shared "
        f"through other faces and any pinned counts ({detail}). Split one of these "
        "faces, change its corners, or relax pinned divisions.",
        face_ids=face_ids, edge_ids=edge_ids,
    )


def _repair_composite_growth(faces, admitted, union, counts, locked, demands, limit, maximum):
    """Bound station jumps at individual straight chain joints, not face-wide.

    Uniform demands are lengths divided by one common target, so ratios are
    physical station-width ratios. This conservative estimate remains subject
    to the generated element growth gate. Opposite-side repair in the same
    bounded monotone solve propagates any raised count without moving a joint.
    """
    if not admitted:
        return False
    changed = False
    for face in faces:
        if face.id not in admitted:
            continue
        for side in face.sides():
            for first, second in zip(side, side[1:]):
                a, b = union.find(first.edge), union.find(second.edge)
                if a == b:
                    # Raising a shared class cannot change this width ratio.
                    # Leave the actual two-dimensional growth gate authoritative.
                    continue
                left = demands[first.edge] / counts[a]
                right = demands[second.edge] / counts[b]
                if left <= limit * right and right <= limit * left:
                    continue
                edge, root, small = ((first.edge, a, right) if left > right
                                     else (second.edge, b, left))
                if locked[root]:
                    raise SeedingConflict(
                        f"face {face.id} composite growth requires refinement of pinned edge {edge}")
                wanted = int(np.ceil(demands[edge] / (limit * small)))
                if wanted > maximum:
                    raise _exhausted(f"composite growth exceeded {maximum} divisions per edge")
                if wanted > counts[root]:
                    counts[root] = wanted
                    changed = True
    return changed


def _repair_growth(geometry, faces, union, counts, locked, limit, maximum):
    """Coordinate transverse station widths across shared mapped boundaries.

    This is a seeding estimate, not a quality certificate. Curved and warped
    cells remain subject to the unchanged generated-mesh quality gates.
    """
    incidence = {}
    statistics = {}
    for face in faces:
        sides = face.sides()
        steps = []
        for axis in (0, 1):
            steps.append(max(
                sum(geometry.edge_length(item.edge) for item in sides[index]) /
                sum(counts[union.find(item.edge)] for item in sides[index])
                for index in (axis, axis+2)))
        statistics[face.id] = (sides, steps)
        for index, side in enumerate(sides):
            for item in side:
                incidence.setdefault(item.edge, []).append((face.id, index % 2))
    changed = False
    for edge, owners in sorted(incidence.items()):
        for position, (first, along) in enumerate(owners):
            for second, other_along in owners[position+1:]:
                if first == second:
                    continue
                first_sides, a = statistics[first]
                second_sides, b = statistics[second]
                if sum(a) <= limit * sum(b) and sum(b) <= limit * sum(a):
                    continue
                sides, large, axis, small = (first_sides, a, along, b) if sum(a)>sum(b) else (
                    second_sides, b, other_along, a)
                # Shared-edge counts fix the along-boundary spacing. Refine
                # only the transverse direction, never an explicit pin.
                transverse = 1-axis
                wanted_step = limit*sum(small)-large[axis]
                if wanted_step <= 0.:
                    continue  # actual gate will report an unresolved transition
                for index in (transverse, transverse+2):
                    side = sides[index]
                    length = sum(geometry.edge_length(item.edge) for item in side)
                    wanted = int(np.ceil(length/wanted_step))
                    total = sum(counts[union.find(item.edge)] for item in side)
                    while total < wanted:
                        roots = sorted({union.find(item.edge) for item in side
                                        if not locked[union.find(item.edge)]})
                        if not roots:
                            raise SeedingConflict(
                                f"shared edge {edge} growth requires refinement of pinned transverse sides")
                        chosen = min(roots, key=lambda root: (counts[root], root))
                        counts[chosen] += 1
                        if counts[chosen] > maximum:
                            raise _exhausted(f"growth seeding exceeded {maximum} divisions per edge")
                        total = sum(counts[union.find(item.edge)] for item in side)
                        changed = True
    return changed


def _repair_axis(
    face: Face,
    side_a: Sequence[OrientedEdge],
    side_b: Sequence[OrientedEdge],
    *,
    union: _UnionFind,
    counts: Dict[int, int],
    locked: Dict[int, bool],
    demands: Mapping[int, float],
    max_divisions: int,
) -> bool:
    """Bring one pair of opposite sides into agreement.  True if changed."""

    total_a = sum(counts[union.find(item.edge)] for item in side_a)
    total_b = sum(counts[union.find(item.edge)] for item in side_b)
    if total_a == total_b:
        return False

    short = side_a if total_a < total_b else side_b
    deficit = abs(total_a - total_b)

    # A class can appear more than once on the same side; adding one division
    # to it then raises the side total by its multiplicity.
    weights: Dict[int, int] = {}
    class_demand: Dict[int, float] = {}
    for item in short:
        root = union.find(item.edge)
        weights[root] = weights.get(root, 0) + 1
        class_demand[root] = class_demand.get(root, 0.0) + demands[item.edge]

    adjustable = [root for root in weights if not locked[root]]
    if not adjustable:
        raise SeedingConflict(
            f"face {face.id} needs {deficit} more division(s) on one side, but "
            "every edge there has a pinned division count. Relax an override "
            "or split the face."
        )

    while deficit > 0:
        candidates = [
            root for root in adjustable if weights[root] <= deficit
        ]
        if not candidates:
            raise SeedingConflict(
                f"face {face.id} cannot match its opposite sides exactly: "
                f"{deficit} division(s) remain but every adjustable edge there "
                "would overshoot. Split the face or pin its divisions."
            )
        # Refine the coarsest edge first, so repair improves mesh quality
        # rather than degrading it.  Ties break on class ID for determinism.
        chosen = max(
            candidates,
            key=lambda root: (class_demand[root] / counts[root], -root),
        )
        counts[chosen] += 1
        if counts[chosen] > max_divisions:
            raise _exhausted(
                f"edge seeding exceeded {max_divisions} divisions on one edge "
                f"while repairing face {face.id}; the model is over-constrained."
            )
        deficit -= weights[chosen]

    return True


def _verify(
    geometry: GeometryModel,
    faces: Sequence[Face],
    divisions: Mapping[int, int],
) -> None:
    for face in faces:
        sides = face.sides()
        for first, second in ((0, 2), (1, 3)):
            total_a = sum(divisions[item.edge] for item in sides[first])
            total_b = sum(divisions[item.edge] for item in sides[second])
            if total_a != total_b:
                raise SeedingConflict(
                    f"face {face.id} opposite sides disagree after seeding: "
                    f"{total_a} vs {total_b} divisions"
                )
