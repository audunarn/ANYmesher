"""Production hybrid meshing over authoritative ANYgeometry topology.

The orchestrator deliberately keeps geometry and discretization ownership
separate.  Geometry supplies persistent entity identity, surfaces, structural
records, tolerances and preflight truth.  ANYmesher supplies edge stations,
surface triangulation/recombination and neutral mesh associations.

Mapped faces are delegated to :mod:`anymesher.mapped` unchanged.  Native faces
consume the same model-edge node sequences, so a mapped/native interface shares
node IDs by construction rather than by coordinate welding.
"""

from __future__ import annotations

from collections.abc import Callable
from copy import copy as shallow_copy, deepcopy
from dataclasses import dataclass, replace
from enum import Enum
from functools import partial
from time import perf_counter
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from anygeometry.curves import Arc, Straight
from anygeometry.entities import EntityRef, OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.model import GeometryModel
from anygeometry.surfaces import CoonsSurface, Cone, Cylinder, Plane, RuledSurface
from anygeometry.nurbs import NurbsSurface
try:
    from anygeometry.surfaces import ExtrudedSurface
except ImportError:  # Older supported ANYgeometry builds predate schema 6.
    ExtrudedSurface = ()

from .boundary import GlobalEdgeBoundaryRegistry, MemberRegistry
from .core import MeshCore
from ._stage_cancellation import (check_stage as _stage_check, passive_scope as _passive_scope,
    passive_signal as _passive_signal, poll_passive as _poll_passive,
    is_stage_cancellation as _is_stage_cancellation,
    preserve_stage_cancellation as _preserve_stage_cancellation, stage_scope as _stage_scope)
from .errors import MeshError, StructuredQualityRejected
from ._hybrid_candidate import _HybridCandidateContext, new_candidate_runtime
from ._runtime_counters import (
    geometry_runtime_diagnostics,
    merge_operation_counts,
    new_operation_counts,
    operation_counts_scope,
)
from ._mapped_fold import grid_folds, mapped_face_folds, mapped_face_grid
from ._support_departure import leaves_surface, refuse_single_rim
from .mapped import (
    ELEMENT_ORDERS,
    _refuse_curved_beams,
    generate_mesh as generate_mapped_mesh,
)
from .mesh import Mesh
from .meshing_view import GeometryMeshingView
from ._interior_joint_inputs import face_interior_edges, interior_joint_inputs
from .prepared import remap_prepared_mesh_associations
from .preparation import (
    StructuralPreparationOptions,
    StructuralPreparationReport,
    prepare_structural_closure,
)
from .quality_v2 import assert_valid_mesh, evaluate_quality
from .refinement import Refinement, SizeField
from .metric import (
    ExperimentalMetricProvider,
    IsotropicMetricControl,
    MetricFieldSpec,
)
from .native_v2 import ComponentSeedRegistry, NativeMeshingOptions
from ._component_reservations import ComponentNodeReservationPool
from .quad.boundary import BoundaryStationKey, BoundaryStationRegistry
from .quad.timing import record_quad_stage, timed_quad_call
from .quad.domain import (ConicalQuadDomain, CylindricalQuadDomain, ParametricQuadDomain, PlanarQuadDomain,
                          face_query_frame)
from .quad.driver import run_planar_quad_driver
from .quad import high_order as _high_order
from .quad.high_order import (
    HighOrderBoundaryMidside,
    HighOrderGeometryReport,
    HighOrderMeshCertificate,
    ValidityStatus,
    _certify_mapping_validity_batch,
    certify_mapping_validity,
    evaluate_mapping,
)
from .quad.options import QuadMeshingOptions
from .quad.quality_gate import validate_triangle_angle_rule
from .quad.mcf_seed import optimize_q4_seed_mcf
from .quad.optimize import optimize_quad_state
from .quad.residual import improve_residual_triangles
from .quad.seed import build_planar_quad_seed, source_chart_axis_lengths
from .quad.public_integration import (
    QuadPublicUnsupported,
    publish_atomically,
    route_quad_first,
)
from .quad.state import QuadMeshState
from .quad.validate import QuadQualityRejected, validate_planar_quad_result
from .s3_production import owner_pass_where, prepare_qualified_s3_mesh
from .s3_repair import S3RepairError
from .seeding import Seeding, SeedingConflict, SeedingInfeasible, edge_distribution, solve_seeding
from .serialize import mesh_from_dict, mesh_to_dict
from .structural_pipeline import (
    GeometryMutationPolicy,
    OverlapPolicy,
    PreflightStatus,
    StructuralMeshingPipeline,
)
from .surface_mesh import SurfaceMeshOptions, mesh_planar_surface
from .structured import (
    MeshQualityPolicy,
    StructuredLayoutReport,
    StructuredMeshingOptions,
    apply_structured_layout,
    plan_structured_layout,
    regularity_metrics,
)

__all__ = [
    "CertificationMode",
    "HybridMeshResult",
    "MeshingStrategy",
    "generate_hybrid_mesh",
    "generate_hybrid_mesh_result",
]




class MeshingStrategy(str, Enum):
    """Face-discretization policy for the production orchestrator."""

    AUTO = "auto"
    MAPPED = "mapped"
    NATIVE = "native"
    # Explicit opt-in: the planar quad-first pipeline seeded by the SmartMapped
    # prototype through ``anymesher.smart_mapped``.  Never selected by AUTO.
    SMART_MAPPED = "smart_mapped"


class CertificationMode(str, Enum):
    """Geometry audit scope requested for this generation."""

    NONE = "none"
    INTERACTIVE = "interactive"
    STRICT = "strict"


@dataclass(frozen=True)
class HybridMeshResult:
    """Mesh plus the provenance needed by UI/runtime publication."""

    mesh: Mesh
    strategy_by_face: Mapping[int, str]
    triangulation_backend_by_face: Mapping[int, Mapping[str, Any]]
    preflight: tuple[Any, ...]
    connectivity: Any | None
    audit_report: Any | None
    certification_mode: CertificationMode
    certifiable: bool
    structured_layout: StructuredLayoutReport | None = None
    structural_preparation: StructuralPreparationReport | None = None
    route_receipt: Any | None = None  # NurbsRouteReceipt for NURBS faces tried on the tensor route, else None


@dataclass(frozen=True)
class _LoopBoundary:
    node_ids: tuple[int, ...]
    midside_ids: tuple[int, ...]
    uv: np.ndarray
    segment_specs: tuple[tuple[int, float, float] | None, ...]


def _enum_value(value: Any, enum_type: type[Enum], name: str) -> Any:
    if isinstance(value, enum_type):
        return value
    try:
        return enum_type(str(value).strip().lower())
    except ValueError as error:
        choices = ", ".join(item.value for item in enum_type)
        raise MeshError(f"unknown {name} {value!r}; expected one of {choices}") from error


def _face_ids(geometry: GeometryModel, face_ids: Iterable[int] | None) -> tuple[int, ...]:
    values = (
        tuple(sorted(int(item) for item in geometry.faces))
        if face_ids is None
        else tuple(sorted(dict.fromkeys(int(item) for item in face_ids)))
    )
    missing = [identifier for identifier in values if identifier not in geometry.faces]
    if missing:
        raise MeshError(f"no face {missing[0]}")
    return values


def _member_edges(
    view: GeometryMeshingView,
    beam_edges: Iterable[int],
    member_ids: Iterable[int] | None,
) -> tuple[int, ...]:
    result = {int(edge_id) for edge_id in beam_edges}
    available = getattr(view, "members", {})
    selected = (
        tuple(sorted(int(item) for item in available))
        if member_ids is None
        else tuple(sorted(dict.fromkeys(int(item) for item in member_ids)))
    )
    registry = MemberRegistry(view)
    for member_id in selected:
        try:
            spans = registry.spans(member_id)
        except (KeyError, ValueError) as error:
            raise MeshError(f"no structural member {member_id}") from error
        result.update(int(span.edge_id) for span in spans)
    missing = [identifier for identifier in sorted(result) if identifier not in view.edges]
    if missing:
        raise MeshError(f"no edge {missing[0]}")
    return tuple(sorted(result))


def _active_edges(
    geometry: GeometryModel,
    face_ids: Sequence[int],
    beam_edges: Sequence[int],
) -> tuple[int, ...]:
    result = set(int(item) for item in beam_edges)
    for face_id in face_ids:
        face = geometry.faces[face_id]
        result.update(face_interior_edges(geometry, face_id))
        for loop in (face.loop, *face.holes):
            result.update(int(item.edge) for item in loop)
    return tuple(sorted(result))


def _active_structural_owners(
    view: GeometryMeshingView,
    face_ids: Iterable[int],
    edge_ids: Iterable[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return exact structural owners seeded by the requested topology."""

    sheets = {
        int(sheet_id)
        for face_id in face_ids
        for sheet_id in view.sheets_for_face(int(face_id))
    }
    members = {
        int(member_id)
        for edge_id in edge_ids
        for member_id in view.members_using_edge(int(edge_id))
    }
    return tuple(sorted(sheets)), tuple(sorted(members))


def _mappable(geometry: GeometryModel, face_id: int) -> bool:
    """Automatic strategy: a four-sided face whose transfinite map is the face.

    An L-shaped plate can declare four corners with its re-entrant corner
    inside one mapped side; blending those sides folds the grid over and would
    publish elements outside the face, so such faces go to native meshing.
    So do faces that bulge between their sides: the map knows only the sides,
    while native meshing puts every point on the surface.
    """
    face = geometry.faces[face_id]
    if len(face.corners) != 4 or face_interior_edges(geometry, face_id) or face.holes:
        return False
    grid = mapped_face_grid(geometry, face_id)
    return grid is None or not (grid_folds(grid) or leaves_surface(geometry, face_id, grid))


def _refuse_folded_topology_surface(geometry: GeometryModel, face_id: int) -> None:
    """Fail clearly when a face's only surface is a folded topology blend.

    A face created without a surface gets a topology-derived Coons surface from
    its four declared sides.  When that blend folds (an L-shaped outline, for
    example) the owner geometry itself overlaps, so neither the mapped nor the
    native chart can represent the face; say so instead of reporting a
    self-intersecting chart loop.
    """
    face = geometry.faces[face_id]
    surface = face.surface
    if (
        getattr(face, "parameterization", None) is None
        and isinstance(surface, CoonsSurface)
        and not surface.has_boundaries
        and mapped_face_folds(geometry, face_id)
    ):
        raise MeshError(
            f"face {face_id} has no surface of its own, and the Coons surface "
            "derived from its four declared sides folds over (a re-entrant "
            "corner inside one side, as on an L-shaped outline). Attach a Plane "
            "surface (for example GeometryModel.add_plate) or split the face "
            "into four-sided patches."
        )


def _quad_face_frame(geometry: Any, domain: Any) -> Any:
    """Owner of face-uv queries for a quad-first domain.

    A cylindrical domain whose chart works in its support frame (a distinct
    face parameterization, MESH-B A2) answers them from the support; every
    other domain keeps the source geometry.
    """
    return face_query_frame(geometry, domain)


def _native_chart_uv(geometry: GeometryModel, face: Any, face_id: int, point: Any) -> tuple[float, float]:
    """Chart coordinates of a boundary point for native planar meshing.

    ``face_local_uv`` clips to the unit patch, which for a Plane support
    spanned by four declared corners collapses every boundary point outside
    that quadrilateral (e.g. the second arm of an L-shaped plate).  A Plane's
    own affine coordinates are exact and unbounded, and ``face_point`` lifts
    them back without clipping; inside the unit patch they are identical.
    """
    if getattr(face, "parameterization", None) is None and isinstance(face.surface, Plane):
        u, v = face.surface.local_uv(point)
        return float(u), float(v)
    return geometry.face_local_uv(face_id, point)


def _native_planar_support(geometry: GeometryModel, face_id: int) -> Plane | None:
    """The Plane whose affine coordinates are this face's own ``(u, v)``.

    A face created without a surface carries a topology-backed Coons marker.
    ``face_point`` blends its four sides, each parameterized by arc length.
    When every side is one straight segment and the corners form a
    parallelogram, that blend is exactly the affine map of a Plane through
    the corners. Native meshing then uses the Plane's physical metric chart
    instead of the unit parameter square, which would stretch every element
    by the side-length ratio. Lifting still evaluates the owner face. Any
    other support returns None and keeps its parameter chart.
    """
    face = geometry.faces[face_id]
    surface = face.surface
    if isinstance(surface, Plane):
        return surface
    if (
        getattr(face, "parameterization", None) is not None
        or not isinstance(surface, CoonsSurface)
        or surface.has_boundaries
        or len(face.corners) != 4
    ):
        return None
    sides = face.sides()
    corners = [
        np.asarray(geometry.face_point(face_id, u, v), dtype=float)
        for u, v in ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0))
    ]
    origin, first, second, opposite = corners
    u_vector, v_vector = first - origin, second - origin
    extent = max(float(np.linalg.norm(point - origin)) for point in corners)
    tolerance = geometry.tolerance.effective_length(extent)
    if float(np.linalg.norm(np.cross(u_vector, v_vector))) <= tolerance * extent:
        return None
    if float(np.linalg.norm(opposite - first - second + origin)) > tolerance:
        return None
    for side in sides:
        if not side or any(
            not isinstance(geometry.edges[item.edge].curve, Straight) for item in side
        ):
            return None
        start = np.asarray(
            geometry.vertex_position(geometry.oriented_start_vertex(side[0])), dtype=float
        )
        end = np.asarray(
            geometry.vertex_position(geometry.oriented_end_vertex(side[-1])), dtype=float
        )
        lengths = [float(geometry.edge_length(item.edge)) for item in side]
        total = sum(lengths)
        travelled = 0.0
        for item, length in zip(side[:-1], lengths):
            travelled += length
            joint = np.asarray(
                geometry.vertex_position(geometry.oriented_end_vertex(item)), dtype=float
            )
            # Arc-length chains are linear only if each joint sits at its
            # length fraction of one straight segment.
            if float(np.linalg.norm(joint - (start + travelled / total * (end - start)))) > tolerance:
                return None
    return Plane(origin, u_vector, v_vector)


def _blocked_preflight(states: Sequence[Any]) -> tuple[Any, ...]:
    blocked = []
    for state in states:
        status = getattr(state, "status", None)
        value = getattr(status, "value", status)
        if value in {PreflightStatus.BLOCKED.value, PreflightStatus.STALE.value}:
            blocked.append(state)
    return tuple(blocked)


def _next_identifier(values: Iterable[int]) -> int:
    return max((int(item) for item in values), default=0) + 1


def _collapse_entity_targets(
    geometry: GeometryModel,
    target_size: float,
    refinements: Sequence[Refinement],
    source_faces: Sequence[int],
    source_beams: Sequence[int],
) -> tuple[float, tuple[Refinement, ...]]:
    """Fold a uniform entity override of the whole selection into the target.

    When every selected face and every selected beam line carries an entity
    size override and they all agree, the selection is exactly an isolated
    entity meshed at that size.  Using it as the global target reproduces the
    equivalent global-target mesh bit for bit (coarser or finer, tensor seeds
    and every regular fast path included).  Any other mixture keeps its
    per-entity overrides for the size field.  Refine-only zones are untouched.
    """

    refinements = tuple(refinements)
    overrides = [item for item in refinements if item.mode == "override"]
    if not overrides:
        return target_size, refinements
    # Validate every request against the ORIGINAL global contract before
    # anything is folded or dropped: a missing entity, or a refine-only zone
    # coarser than the original target, is an error here and can never vanish
    # into the fast path.  (The field is discarded; it is a check only.)
    SizeField(geometry, target_size, refinements)
    # An override equal to the global target is a no-op; it leaves no trace.
    live = tuple(
        item for item in refinements
        if not (item.mode == "override" and item.size == target_size)
    )
    if not (source_faces or source_beams):
        return target_size, live
    faces: dict[int, float] = {}
    edges: dict[int, float] = {}
    for item in overrides:
        assert item.ref is not None
        table = faces if item.ref.kind == "face" else edges
        key = int(item.ref.id)
        table[key] = min(item.size, table.get(key, item.size))
    if not (
        all(int(face) in faces for face in source_faces)
        and all(int(edge) in edges for edge in source_beams)
    ):
        return target_size, live
    sizes = {faces[int(face)] for face in source_faces} | {
        edges[int(edge)] for edge in source_beams
    }
    if len(sizes) != 1:
        return target_size, live
    effective = float(next(iter(sizes)))
    # Admitted refine-only zones that cannot refine the effective target are
    # inert there (finer entity target); they were validated above.
    return effective, tuple(
        item for item in refinements
        if item.mode != "override" and item.size <= effective
    )


def _entity_edge_pins(
    geometry: GeometryModel,
    target_size: float,
    refinements: Sequence[Refinement],
    face_groups: Mapping[int, Any],
    overrides: Mapping[int, int] | None,
) -> dict[int, int]:
    """Division counts for edges shared by faces that are meshed in separate calls.

    ``face_groups`` maps every selected face to the call that meshes it.  An
    edge touched by more than one call gets the count its finest adjacent plate
    asks for, so the separately generated boundary stations agree.  Explicit
    user pins win and are never overwritten.
    """

    from .seeding import edge_demand

    field = SizeField(
        geometry, target_size, tuple(refinements), active_faces=tuple(face_groups)
    )
    owners: dict[int, set[Any]] = {}
    for face_id, group in face_groups.items():
        face = geometry.faces[int(face_id)]
        for loop in (face.loop, *face.holes):
            for use in loop:
                owners.setdefault(int(use.edge), set()).add(group)
    fixed = {int(edge) for edge in (overrides or {})}
    return {
        edge: max(1, int(round(edge_demand(geometry, edge, field))))
        for edge, groups in sorted(owners.items())
        if len(groups) > 1 and edge not in fixed
    }


def _remap_entity_overrides(
    refinements: Sequence[Refinement],
    source_to_final_faces: Mapping[int, Sequence[int]],
    source_to_final_edges: Mapping[int, Sequence[int]],
) -> tuple[Refinement, ...]:
    """Re-bind entity size overrides to every descendant of their source entity."""

    result: list[Refinement] = []
    # A descendant shared by two exactly coincident source edges must receive
    # one size.  Each source first resolves its own requests (the finer wins);
    # the resolved sizes are then compared across the sources that share a
    # descendant, so the outcome cannot depend on request order.
    resolved: dict[int, float] = {}
    for item in refinements:
        assert item.ref is not None
        if item.ref.kind == "edge":
            key = int(item.ref.id)
            resolved[key] = min(float(item.size), resolved.get(key, float(item.size)))
    edge_size: dict[int, float] = {}
    for source_id, size in sorted(resolved.items()):
        for final_id in source_to_final_edges.get(source_id, (source_id,)):
            previous = edge_size.setdefault(int(final_id), size)
            if previous != size:
                raise MeshError(
                    f"working edge {final_id} receives conflicting exact "
                    "size overrides"
                )
    for item in refinements:
        assert item.ref is not None
        table = source_to_final_faces if item.ref.kind == "face" else source_to_final_edges
        for final_id in table.get(int(item.ref.id), (int(item.ref.id),)):
            result.append(
                replace(item, ref=EntityRef(item.ref.kind, int(final_id)))
            )
    return tuple(result)


def _would_add_boundary_stations(loops: Sequence[np.ndarray], size: float) -> bool:
    """Whether ``mesh_planar_surface`` would subdivide a segment of these loops.

    Same rule as its boundary densification, ``ceil(length / size) > 1``. Only
    segments near or above ``size`` are measured one by one, so rounding is
    identical where it can matter.
    """
    for loop in loops:
        steps = np.roll(loop, -1, axis=0) - loop
        lengths = np.sqrt(np.einsum("ij,ij->i", steps, steps))
        for index in np.flatnonzero(lengths > size * (1.0 - 1.0e-12)):
            if np.linalg.norm(steps[index]) / size > 1.0:
                return True
    return False


def _boundary_is_registered(core: MeshCore, input_rows: int, shared_rows: Iterable[int]) -> bool:
    """Whether every corner node on the core's free edges is a registered station.

    Registered rows are the leading input boundary rows and the rows native
    meshing published through the shared-seed registry.
    """
    use: dict[tuple[int, int], int] = {}
    for connectivity, active, corners in (
        (core.triangle_connectivity, core.triangle_active, 3),
        (core.quad_connectivity, core.quad_active, 4),
    ):
        cells = np.asarray(connectivity)[np.asarray(active, dtype=bool)][:, :corners].tolist()
        for cell in cells:
            for first, second in zip(cell, cell[1:] + cell[:1]):
                key = (first, second) if first < second else (second, first)
                use[key] = use.get(key, 0) + 1
    shared = {int(row) for row in shared_rows}
    return all(
        node < input_rows or node in shared
        for edge, count in use.items() if count == 1
        for node in edge
    )


def _station_parameters(
    geometry: GeometryModel,
    edge_id: int,
    stations: int,
    size_field: SizeField,
) -> np.ndarray:
    if stations < 1:
        raise MeshError(f"edge {edge_id} has an invalid zero-division seed")
    interior = (
        edge_distribution(geometry, edge_id, stations, size_field)
        if stations > 1
        else np.empty(0, dtype=float)
    )
    return np.concatenate(([0.0], np.asarray(interior, dtype=float), [1.0]))


def _ensure_edge_registry(
    geometry: GeometryModel,
    view: GeometryMeshingView,
    mesh: Mesh,
    registry: GlobalEdgeBoundaryRegistry,
    edge_ids: Sequence[int],
    seeding: Seeding,
    size_field: SizeField,
    order: str,
    *, owner_stations=None, shared_quadratic_edges=(), joint_parameters=None,
) -> None:
    next_node = _next_identifier(mesh.nodes)
    steps_per_division = 2 if order == "quadratic" else 1
    for edge_id in edge_ids:
        if edge_id not in seeding.divisions:
            raise MeshError(f"seeding has no division count for edge {edge_id}")
        sequence = mesh.nodes_of_edge.get(edge_id)
        targets = None if owner_stations is None else owner_stations.get(edge_id)
        if sequence is None:
            edge = geometry.edges[edge_id]
            for vertex_id in (edge.start, edge.end):
                if vertex_id not in mesh.node_of_vertex:
                    mesh.node_of_vertex[vertex_id] = next_node
                    point = (geometry.vertex_position(vertex_id) if targets is None else
                             targets[0. if vertex_id == edge.start else 1.])
                    mesh.nodes[next_node] = np.asarray(point, dtype=float)
                    next_node += 1
            stations = int(seeding[edge_id]) * steps_per_division
            if targets is not None:
                parameters = np.asarray(sorted(targets), dtype=float)
            elif joint_parameters and edge_id in joint_parameters:
                base = joint_parameters[edge_id]
                parts, remainder = divmod(stations, len(base)-1)
                if remainder or parts not in (1, 2, 4):
                    raise MeshError("incompatible graded plate station count")
                parameters = np.interp(np.arange(stations+1)/parts, np.arange(len(base)), base)
            elif edge_id in shared_quadratic_edges:
                # Match the quad producer: grade corners once, then insert
                # the parameter midpoint of each interval. Grading 2*n
                # stations independently moves midsides on nonuniform edges.
                corners = _station_parameters(geometry, edge_id, int(seeding[edge_id]), size_field)
                parameters = np.empty(stations + 1, dtype=float)
                parameters[::2] = corners
                parameters[1::2] = (corners[:-1] + corners[1:]) * .5
            else:
                parameters = _station_parameters(geometry, edge_id, stations, size_field)
            sequence = [mesh.node_of_vertex[edge.start]]
            if len(parameters) > 2:
                points = (geometry.sample_edge(edge_id, parameters[1:-1]) if targets is None else
                          np.asarray([targets[float(t)] for t in parameters[1:-1]]))
                for point in points:
                    mesh.nodes[next_node] = np.asarray(point, dtype=float)
                    sequence.append(next_node)
                    next_node += 1
            sequence.append(mesh.node_of_vertex[edge.end])
            mesh.nodes_of_edge[edge_id] = sequence
        else:
            parameters = (np.asarray(sorted(targets), dtype=float) if targets is not None else
                          _station_parameters(geometry, edge_id, len(sequence) - 1, size_field))
        if targets is None and isinstance(geometry.edges[edge_id].curve, Straight):
            # Existing straight-edge nodes can include canonical B3 chord
            # midpoints. Register their actual owner parameters rather than
            # regrading the doubled station count independently.
            edge = geometry.edges[edge_id]
            start = np.asarray(geometry.vertex_position(edge.start), dtype=float)
            chord = np.asarray(geometry.vertex_position(edge.end), dtype=float) - start
            denominator = float(chord @ chord)
            if denominator > 0.0:
                parameters = np.asarray([
                    float((mesh.nodes[node] - start) @ chord) / denominator
                    for node in sequence
                ])
        if len(parameters) != len(sequence):
            raise MeshError(
                f"edge {edge_id} boundary registry length disagrees with its seeding"
            )
        if targets is not None and any(
                tuple(map(float, mesh.nodes[node])) != tuple(targets[float(parameter)])
                for node, parameter in zip(sequence, parameters)):
            raise MeshError('NURBS registry station does not match its owner literal target')
        registry.register_many(
            edge_id,
            parameters,
            points=[mesh.nodes[node_id] for node_id in sequence],
            node_ids=sequence,
            owner=geometry.handle("edge", edge_id),
        )


def _published_boundary_registry(
    geometry: GeometryModel,
    mesh: Mesh,
) -> GlobalEdgeBoundaryRegistry:
    """Rebuild exact source-edge stations after detached preparation."""

    registry = GlobalEdgeBoundaryRegistry(GeometryMeshingView(geometry))
    for edge_id, sequence in sorted(mesh.nodes_of_edge.items()):
        if edge_id not in geometry.edges or not sequence:
            continue
        parameters: list[float] = []
        for node_id in sequence:
            _point, parameter, distance = geometry.closest_edge_point(
                edge_id, mesh.nodes[node_id]
            )
            length = geometry.edge_length(edge_id)
            tolerance = max(
                geometry.tolerance.effective_length(length),
                128.0 * np.finfo(float).eps * max(length, 1.0),
            )
            if distance > tolerance:
                raise MeshError(
                    f"published node {node_id} is not on exact source edge "
                    f"{edge_id} (residual {distance:.6g} m)"
                )
            parameters.append(float(parameter))
        registry.register_many(
            edge_id,
            parameters,
            points=[mesh.nodes[node_id] for node_id in sequence],
            node_ids=sequence,
            owner=geometry.handle("edge", edge_id),
        )
    return registry


def _source_backend_diagnostics(
    source_to_working_faces: Mapping[int, Sequence[int]],
    source_strategies: Mapping[int, str],
    working_diagnostics: Mapping[int, Mapping[str, Any]],
) -> dict[int, Mapping[str, Any]]:
    result: dict[int, Mapping[str, Any]] = {}
    for source_face, descendants in sorted(
        source_to_working_faces.items()
    ):
        records = [
            dict(working_diagnostics[face_id])
            for face_id in descendants
            if face_id in working_diagnostics
        ]
        # A material region executes once while retaining every consumed face
        # diagnostic. Do not multiply its timing when publishing the authored face.
        region_records = set()
        unique_records = []
        for record in records:
            region = record.get('material_region')
            if region is not None:
                key = tuple(region['source_faces'])
                if key in region_records:
                    continue
                region_records.add(key)
            unique_records.append(record)
        records = unique_records
        if len(records) == 1:
            result[source_face] = {
                **records[0],
                "structured_action": source_strategies[source_face],
                "working_face_ids": list(descendants),
            }
            continue
        selected = {str(item.get("actual_backend", "unknown")) for item in records}
        result[source_face] = {
            "requested_backend": (
                records[0].get("requested_backend") if len(records) == 1 else "mapped"
            ),
            "selected_backend": (
                records[0].get("selected_backend") if len(records) == 1 else "mapped"
            ),
            "actual_backend": (
                records[0].get("actual_backend")
                if len(selected) == 1 and records
                else ("mapped" if not selected or selected == {"mapped"} else "mixed")
            ),
            "fallback_reason": (
                records[0].get("fallback_reason") if len(records) == 1 else None
            ),
            "phase_seconds": {
                "working_face_total": sum(
                    float(value)
                    for record in records
                    for value in record.get("phase_seconds", {}).values()
                )
            },
            "structured_action": source_strategies[source_face],
            "working_face_ids": list(descendants),
            "working_face_diagnostics": records,
        }
    return result


def _neutral_shell_core(mesh: Mesh) -> MeshCore:
    node_ids = np.asarray(sorted(mesh.nodes), dtype=np.int64)
    coordinates = np.asarray([mesh.nodes[int(item)] for item in node_ids], dtype=float)
    triangle_ids = np.asarray(sorted(mesh.tris), dtype=np.int64)
    quad_ids = np.asarray(sorted(mesh.quads), dtype=np.int64)
    triangle_width = 6 if mesh.is_quadratic else 3
    quad_width = 8 if mesh.is_quadratic else 4
    triangles = np.asarray(
        [mesh.tris[int(item)] for item in triangle_ids], dtype=np.int64
    ).reshape((-1, triangle_width))
    quadrilaterals = np.asarray(
        [mesh.quads[int(item)] for item in quad_ids], dtype=np.int64
    ).reshape((-1, quad_width))
    return MeshCore.from_id_connectivity(
        coordinates,
        node_ids=node_ids,
        triangles=triangles,
        quadrilaterals=quadrilaterals,
        triangle_ids=triangle_ids,
        quad_ids=quad_ids,
    )


def _declared_junction_core_edges(
    mesh: Mesh, core: MeshCore
) -> tuple[tuple[int, int], ...]:
    node_rows = {
        int(node_id): row for row, node_id in enumerate(core.node_ids)
    }
    result: set[tuple[int, int]] = set()
    for first, second in mesh.declared_plate_junction_edges:
        try:
            edge = (node_rows[int(first)], node_rows[int(second)])
        except KeyError as error:
            raise MeshError(
                "declared plate-junction edge references a missing mesh node"
            ) from error
        result.add((min(edge), max(edge)))
    return tuple(sorted(result))


def _prepared_plate_junction_edges(
    mesh: Mesh,
    report: StructuralPreparationReport,
    edge_descendants: Mapping[int, Sequence[int]],
) -> tuple[tuple[int, int], ...]:
    step = 2 if mesh.is_quadratic else 1
    result: set[tuple[int, int]] = set()
    for prepared_edge_id in report.declared_face_connection_edges:
        descendants = edge_descendants.get(int(prepared_edge_id))
        if not descendants:
            raise MeshError(
                "declared plate-junction edge "
                f"{prepared_edge_id} has no final structured descendant"
            )
        for edge_id in descendants:
            sequence = mesh.nodes_of_edge.get(int(edge_id))
            if sequence is None or len(sequence) < step + 1:
                raise MeshError(
                    f"declared plate-junction edge {edge_id} has no seeded mesh boundary"
                )
            if (len(sequence) - 1) % step:
                raise MeshError(
                    f"declared plate-junction edge {edge_id} has inconsistent order"
                )
            for index in range(0, len(sequence) - 1, step):
                first = int(sequence[index])
                second = int(sequence[index + step])
                result.add((min(first, second), max(first, second)))
    return tuple(sorted(result))


def _plate_junction_owner_state(
    geometry: GeometryModel, edge_id: int
) -> tuple[tuple[int, ...], bool]:
    """Return exact Sheet owners and explicit non-manifold authority.

    Two distinct Sheets sharing one geometry edge form an ordinary structural
    junction.  Three or more Sheet owners are genuinely non-manifold and must
    be explicitly declared on at least one owning Sheet; otherwise generation
    fails closed instead of silently converting accidental topology into an
    accepted junction.
    """

    owners = tuple(int(item) for item in geometry.sheets_using_edge(int(edge_id)))
    declared = any(
        int(edge_id) in geometry.sheets[sheet_id].declared_non_manifold_edges
        for sheet_id in owners
    )
    from anygeometry import query_joint_edge
    declared=declared or query_joint_edge(getattr(geometry,"source",geometry),edge_id).declared
    if len(owners) >= 3 and not declared:
        raise MeshError(
            f"edge {int(edge_id)} is an undeclared non-manifold junction shared "
            f"by {len(owners)} structural Sheets"
        )
    return owners, declared


def _topology_plate_junction_edges(
    mesh: Mesh,
    geometry: GeometryModel,
) -> tuple[tuple[int, int], ...]:
    """Return seeded mesh edges shared by distinct structural Sheets.

    Ordinary internal face boundaries in one Sheet (for example the facets of
    a cylinder) are manifold shell edges, not structural junctions.  Treating
    them as junctions makes the published connection set both misleading and
    far larger than the actual plate-to-plate interface.
    """

    step = 2 if mesh.is_quadratic else 1
    result: set[tuple[int, int]] = set()
    for edge_id in sorted(geometry.edges):
        sheet_ids, declared_non_manifold = _plate_junction_owner_state(
            geometry, int(edge_id)
        )
        if len(sheet_ids) < 2 and not declared_non_manifold:
            continue
        sequence = mesh.nodes_of_edge.get(int(edge_id))
        if sequence is None or len(sequence) < step + 1:
            continue
        if (len(sequence) - 1) % step:
            raise MeshError(
                f"topology-owned plate-junction edge {edge_id} has inconsistent order"
            )
        for index in range(0, len(sequence) - 1, step):
            first = int(sequence[index])
            second = int(sequence[index + step])
            result.add((min(first, second), max(first, second)))
    return tuple(sorted(result))


def _geometry_plate_junction_edge_ids(
    geometry: GeometryModel,
) -> tuple[int, ...]:
    """Return exact geometry edges carrying structural plate junctions.

    A caller may provide a closure that has already been imprinted by the
    public structural-preparation workflow.  Such a call intentionally has no
    new ``StructuralPreparationReport``; the committed Sheet ownership is then
    the junction authority.  Recovering these exact edge IDs keeps planning
    and native boundary alignment identical to a closure prepared inside this
    function, without proximity matching or hidden welding.
    """

    result: list[int] = []
    for edge_id in sorted(geometry.edges):
        sheet_ids, declared_non_manifold = _plate_junction_owner_state(
            geometry, int(edge_id)
        )
        if len(sheet_ids) >= 2 or declared_non_manifold:
            result.append(int(edge_id))
    return tuple(result)


def _element_growth(
    mesh: Mesh,
    *,
    limit: float,
) -> tuple[float, tuple[tuple[int, int, float], ...]]:
    from .mesh import _NATIVE_MESH_CLASS, _NATIVE_MESH_NAMESPACE
    from .quad import transition_smoothing as transition
    # Batch only the native facade. Custom descriptors/producers and coordinate
    # dtypes retain the original read/conversion/callback order below.
    namespace = vars(_NATIVE_MESH_CLASS)
    extra_names = namespace.keys() - dict(_NATIVE_MESH_NAMESPACE).keys()
    # copyreg caches an empty slot-name list when an ordinary nonslotted Mesh
    # is deep-copied/pickled. It changes no lookup/arithmetic callback.
    native_namespace = (not extra_names or
                        (extra_names == {'__slotnames__'}
                         and type(namespace['__slotnames__']) is list
                         and len(namespace['__slotnames__']) == 0))
    native = (type(mesh) is _NATIVE_MESH_CLASS and Mesh is _NATIVE_MESH_CLASS
              and native_namespace
              and all(namespace.get(name) is value
                      for name, value in _NATIVE_MESH_NAMESPACE)
              and 'corners_of' not in vars(mesh)
              and type(mesh.nodes) is dict and type(mesh.quads) is dict and type(mesh.tris) is dict
              and transition._native_norm_available()
              and transition._NATIVE_MEAN and np.mean is transition._MEAN)
    native_cells = None
    batched = None
    if native:
        native = (all(type(node) is int and type(point) is np.ndarray
                      and point.dtype == np.dtype(np.float64) and point.shape == (3,)
                      and point.flags.c_contiguous for node, point in mesh.nodes.items())
                  and all(type(cid) is int and type(body) is tuple
                          and len(body) in widths and all(type(node) is int for node in body)
                          for elements, widths in ((mesh.quads, (4, 8)), (mesh.tris, (3, 6)))
                          for cid, body in elements.items()))
    if native:
        native_cells = {cid: mesh.corners_of(cid) for cid in sorted(mesh.shells)}
        if all(node in mesh.nodes for body in native_cells.values() for node in body):
            from itertools import islice
            batched = {}
            remaining = iter(native_cells.items())
            while chunk := dict(islice(remaining, 256)):
                nodes = dict.fromkeys(node for body in chunk.values() for node in body)
                index = {node: row for row, node in enumerate(nodes)}
                xyz = np.asarray([mesh.nodes[node] for node in nodes], dtype=float).reshape((-1, 3))
                batched.update(transition._characteristic_lengths(xyz, index, chunk))
    characteristic: dict[int, float] = {}
    incidence: dict[tuple[int, int], list[int]] = {}
    for element_id in sorted(mesh.shells):
        corners = mesh.corners_of(element_id) if batched is None else native_cells[element_id]
        lengths = []
        for first, second in zip(corners, corners[1:] + corners[:1]):
            edge = tuple(sorted((int(first), int(second))))
            if batched is None:
                lengths.append(
                    float(np.linalg.norm(mesh.nodes[second] - mesh.nodes[first]))
                )
            incidence.setdefault(edge, []).append(int(element_id))
        characteristic[int(element_id)] = (float(np.mean(lengths)) if batched is None
                                            else batched[int(element_id)])
    maximum = 1.0
    violations: list[tuple[int, int, float]] = []
    for attached in incidence.values():
        if len(attached) != 2:
            continue
        first, second = attached
        small = min(characteristic[first], characteristic[second])
        ratio = (
            float("inf")
            if small <= 0.0
            else max(characteristic[first], characteristic[second]) / small
        )
        maximum = max(maximum, ratio)
        if ratio > limit + 1.0e-14:
            violations.append((min(first, second), max(first, second), ratio))
    return maximum, tuple(sorted(violations))


def _structured_quality_report(
    mesh: Mesh,
    options: StructuredMeshingOptions,
) -> dict[str, Any]:
    core = _neutral_shell_core(mesh)
    quality = evaluate_quality(
        core,
        declared_plate_junction_edges=_declared_junction_core_edges(mesh, core),
    )
    policy = options.quality_policy
    violations: dict[str, int] = {
        "minimum_scaled_jacobian": 0,
        "maximum_aspect_ratio": 0,
        "minimum_angle": 0,
        "maximum_angle": 0,
        "maximum_warpage": 0,
    }
    poor: set[int] = set()
    for group in (quality.triangles, quality.quadrilaterals):
        masks = {
            "minimum_scaled_jacobian": (
                group.scaled_jacobian < policy.minimum_scaled_jacobian
            ),
            "maximum_aspect_ratio": (
                group.aspect_ratio > policy.maximum_aspect_ratio
            ),
            "minimum_angle": group.minimum_angle < policy.minimum_angle,
            "maximum_angle": group.maximum_angle > policy.maximum_angle,
            "maximum_warpage": group.warpage > policy.maximum_warpage,
        }
        for name, mask in masks.items():
            violations[name] += int(np.count_nonzero(mask))
            poor.update(int(item) for item in group.element_ids[mask])
    # Independently optimized conforming charts can differ by a sub-percent
    # amount at their shared boundary after their local quality passes.  Keep
    # the configured limit authoritative while allowing only that numerical
    # chart-merge tolerance; materially graded transitions remain rejected.
    growth_relative_tolerance = 0.01
    effective_growth_limit = options.max_element_growth * (
        1.0 + growth_relative_tolerance
    )
    growth, growth_pairs = _element_growth(
        mesh,
        limit=effective_growth_limit,
    )
    growth_violations = len(growth_pairs)
    accepted = not any(violations.values()) and growth_violations == 0
    return {
        "accepted": accepted,
        "policy": policy.to_dict(),
        "violation_counts": violations,
        "poor_element_ids": sorted(poor),
        "minimum_scaled_jacobian": quality.minimum_scaled_jacobian,
        "maximum_aspect_ratio": quality.maximum_aspect_ratio,
        "minimum_angle": quality.minimum_angle,
        "maximum_angle": max(
            (
                float(np.max(group.maximum_angle))
                for group in (quality.triangles, quality.quadrilaterals)
                if len(group)
            ),
            default=90.0,
        ),
        "maximum_warpage": quality.maximum_warpage,
        "maximum_adjacent_element_growth": growth,
        "growth_limit": options.max_element_growth,
        "growth_relative_tolerance": growth_relative_tolerance,
        "effective_growth_limit": effective_growth_limit,
        "growth_violation_count": growth_violations,
        "growth_violation_pairs": [
            [first, second, ratio]
            for first, second, ratio in growth_pairs[:16]
        ],
    }


def _planar_growth_fan_repair(
    geometry: GeometryModel,
    mesh: Mesh,
    quality: Mapping[str, Any],
    options: StructuredMeshingOptions,
    *,
    native_face_ids: Iterable[int],
    cancellation_check: Callable[[str], None] | None = None,
) -> tuple[Mesh | None, Mapping[str, Any], Mapping[str, Any]]:
    """Try bounded interior fans at failed linear native/mapped transitions.

    Every original station and cell boundary is retained. A convex Q4 on an
    authoritative Plane may become four T3s around one owner-chart interior
    point; no curved or quadratic capability is implied. Only a fully accepted
    final quality/validity report can replace the deferred candidate.
    """
    from .triangulation import orient2d

    diagnostic: dict[str, Any] = {
        "kind": "planar_growth_fan", "attempted": False, "committed": False,
        "replaced_quads": {}, "new_node_ids": [], "iterations": 0,
    }
    if (type(mesh) is not Mesh or type(geometry) is not GeometryModel
            or mesh.order != "linear" or quality.get("accepted", False)
            or not quality.get("growth_violation_count", 0)
            or any(quality.get("violation_counts", {}).values())
            or mesh.automatic_beam_connections or mesh.automatic_shell_connections
            or any(len(coupling.plate_nodes) != 1 for coupling in mesh.couplings.values())):
        return None, quality, diagnostic
    native = frozenset(native_face_ids)
    owners: dict[int, list[int]] = {}
    for face_id, elements in mesh.elements_of_face.items():
        for element in elements:
            owners.setdefault(int(element), []).append(int(face_id))
    associated = {int(element) for table in (mesh.elements_of_edge, mesh.elements_of_member)
                  for elements in table.values() for element in elements}
    candidate = deepcopy(mesh)
    current_quality = quality
    next_node = max(candidate.nodes, default=0) + 1
    next_element = max((*candidate.quads, *candidate.tris, *candidate.beams,
                        *candidate.couplings), default=0) + 1
    # Work is bounded independently of model size. Unresolved cascades retain
    # the original candidate and its normal fallback/refusal path.
    for iteration in range(4):
        _check_cancellation(cancellation_check, "planar growth fan selection")
        selected: dict[int, tuple[int, np.ndarray]] = {}
        for pair in current_quality.get("growth_violation_pairs", ()):
            first, second = map(int, pair[:2])
            def characteristic(element):
                body = candidate.corners_of(element)
                return float(np.mean([np.linalg.norm(candidate.nodes[b] - candidate.nodes[a])
                    for a, b in zip(body, body[1:] + body[:1])]))
            larger = max((first, second), key=lambda e: (characteristic(e), e))
            body = candidate.quads.get(larger)
            owner_ids = owners.get(larger, ())
            if (body is None or len(body) != 4 or len(owner_ids) != 1
                    or larger in associated):
                continue
            face_id = owner_ids[0]
            if (face_id not in native or face_id in candidate.grid_of_face
                    or face_id in candidate.block_grids_of_face or face_id not in geometry.faces):
                continue
            face = geometry.faces[face_id]
            surface = face.surface
            if type(surface) is not Plane or face.parameterization is not None:
                continue
            xyz = np.asarray([candidate.nodes[n] for n in body], dtype=float)
            uv = np.asarray([surface.local_uv(point) for point in xyz], dtype=float)
            if not np.all(np.isfinite(uv)):
                continue
            turns = [orient2d(uv[i], uv[(i+1) % 4], uv[(i+2) % 4]) for i in range(4)]
            if not (all(turn > 0. for turn in turns) or all(turn < 0. for turn in turns)):
                continue
            extent = max(float(np.linalg.norm(point - xyz[0])) for point in xyz)
            tolerance = geometry.tolerance.effective_length(extent)
            if any(float(np.linalg.norm(surface.evaluate(*p) - x)) > tolerance
                   for p, x in zip(uv, xyz)):
                continue
            center = surface.evaluate(*np.mean(uv, axis=0))
            if np.all(np.isfinite(center)):
                selected[larger] = (face_id, center)
        if not selected:
            break
        diagnostic["attempted"] = True
        diagnostic["iterations"] = iteration + 1
        replacements: dict[int, tuple[int, ...]] = {}
        for element in sorted(selected):
            _check_cancellation(cancellation_check, "planar growth fan subdivision")
            face_id, center = selected[element]
            body = candidate.quads.pop(element)
            node = next_node
            next_node += 1
            candidate.nodes[node] = np.array(center, copy=True)
            ids = (element, next_element, next_element+1, next_element+2)
            next_element += 3
            for index, identifier in enumerate(ids):
                candidate.tris[identifier] = (body[index], body[(index+1) % 4], node)
                owners[identifier] = [face_id]
                if element in candidate.activity:
                    candidate.activity[identifier] = candidate.activity[element]
            replacements[element] = ids
            diagnostic["replaced_quads"][element] = list(ids)
            diagnostic["new_node_ids"].append(node)
        for table in (candidate.elements_of_face, candidate.elements_of_sheet):
            for owner, elements in table.items():
                table[owner] = [new for element in elements
                                for new in replacements.get(int(element), (element,))]
        _check_cancellation(cancellation_check, "planar growth fan validity")
        core = _neutral_shell_core(candidate)
        try:
            assert_valid_mesh(core, declared_plate_junction_edges=_declared_junction_core_edges(candidate, core))
        except MeshError as _stage_error:
            _preserve_stage_cancellation(_stage_error)
            return None, quality, diagnostic
        current_quality = _structured_quality_report(candidate, options)
        if current_quality["accepted"]:
            diagnostic["committed"] = True
            diagnostic["initial_growth_violation_count"] = int(quality["growth_violation_count"])
            diagnostic["final_quality"] = current_quality
            return candidate, current_quality, diagnostic
        if any(current_quality["violation_counts"].values()):
            break
    return None, quality, diagnostic


def _junction_growth_repair(
    geometry: GeometryModel,
    mesh: Mesh,
    quality: Mapping[str, Any],
    options: StructuredMeshingOptions,
) -> tuple[Mesh | None, Mapping[str, Any], Mapping[str, Any]]:
    """Repair marginal growth across declared plate junctions without topology edits."""

    declared = {
        tuple(sorted((int(first), int(second))))
        for first, second in mesh.declared_plate_junction_edges
    }
    protected_nodes = {
        int(node_id)
        for sequence in mesh.nodes_of_edge.values()
        for node_id in sequence
    }
    node_faces: dict[int, set[int]] = {}
    for face_id, element_ids in mesh.elements_of_face.items():
        for element_id in element_ids:
            for node_id in mesh.corners_of(int(element_id)):
                node_faces.setdefault(int(node_id), set()).add(int(face_id))

    targets: dict[int, list[np.ndarray]] = {}
    target_faces: dict[int, int] = {}
    junctions: set[tuple[int, int]] = set()
    for violation in quality.get("growth_violation_pairs", ()):
        first_element, second_element = map(int, violation[:2])
        first_corners = mesh.corners_of(first_element)
        second_corners = mesh.corners_of(second_element)
        shared = set(first_corners) & set(second_corners)
        if len(shared) != 2:
            continue
        junction = tuple(sorted(int(value) for value in shared))
        if junction not in declared:
            continue
        characteristic: dict[int, float] = {}
        for element_id, corners in (
            (first_element, first_corners),
            (second_element, second_corners),
        ):
            characteristic[element_id] = float(
                np.mean(
                    [
                        np.linalg.norm(mesh.nodes[second] - mesh.nodes[first])
                        for first, second in zip(corners, corners[1:] + corners[:1])
                    ]
                )
            )
        larger = max(
            (first_element, second_element),
            key=lambda element_id: (characteristic[element_id], element_id),
        )
        midpoint = 0.5 * (mesh.nodes[junction[0]] + mesh.nodes[junction[1]])
        movable: list[int] = []
        for node_id in mesh.corners_of(larger):
            owner_faces = node_faces.get(int(node_id), set())
            if (
                node_id in shared
                or int(node_id) in protected_nodes
                or len(owner_faces) != 1
            ):
                continue
            owner_face = next(iter(owner_faces))
            if owner_face not in geometry.faces or not isinstance(
                geometry.faces[owner_face].surface, Plane
            ):
                continue
            movable.append(int(node_id))
            target_faces[int(node_id)] = owner_face
        if not movable:
            continue
        junctions.add(junction)
        for node_id in movable:
            targets.setdefault(node_id, []).append(np.asarray(midpoint, dtype=float))

    initial = {
        "growth_violation_count": int(quality.get("growth_violation_count", 0)),
        "maximum_adjacent_element_growth": float(
            quality.get("maximum_adjacent_element_growth", 1.0)
        ),
        "maximum_aspect_ratio": float(quality.get("maximum_aspect_ratio", 1.0)),
    }
    if not targets:
        return None, quality, {
            "attempted": False,
            "committed": False,
            "junction_node_pairs": [],
            "face_ids": [],
            "moved_node_ids": [],
            "relaxation": 0.0,
            "initial_quality": initial,
            "final_quality": initial,
        }

    for relaxation in (0.005, 0.01, 0.02, 0.04, 0.08):
        candidate = mesh_from_dict(mesh_to_dict(mesh))
        candidate.hybrid_diagnostics = dict(mesh.hybrid_diagnostics)
        for node_id in sorted(targets):
            target = np.mean(np.vstack(targets[node_id]), axis=0)
            candidate.nodes[node_id] = (
                mesh.nodes[node_id]
                + relaxation * (target - mesh.nodes[node_id])
            )
        try:
            candidate_core = _neutral_shell_core(candidate)
            assert_valid_mesh(
                candidate_core,
                declared_plate_junction_edges=_declared_junction_core_edges(
                    candidate, candidate_core
                ),
            )
        except MeshError as _stage_error:
            _preserve_stage_cancellation(_stage_error)
            continue
        candidate_quality = _structured_quality_report(candidate, options)
        if not candidate_quality["accepted"]:
            continue
        final = {
            "growth_violation_count": int(
                candidate_quality.get("growth_violation_count", 0)
            ),
            "maximum_adjacent_element_growth": float(
                candidate_quality.get("maximum_adjacent_element_growth", 1.0)
            ),
            "maximum_aspect_ratio": float(
                candidate_quality.get("maximum_aspect_ratio", 1.0)
            ),
        }
        return candidate, candidate_quality, {
            "attempted": True,
            "committed": True,
            "junction_node_pairs": [list(pair) for pair in sorted(junctions)],
            "face_ids": sorted(set(target_faces.values())),
            "moved_node_ids": sorted(targets),
            "relaxation": relaxation,
            "initial_quality": initial,
            "final_quality": final,
        }
    return None, quality, {
        "attempted": True,
        "committed": False,
        "junction_node_pairs": [list(pair) for pair in sorted(junctions)],
        "face_ids": sorted(set(target_faces.values())),
        "moved_node_ids": [],
        "relaxation": 0.0,
        "initial_quality": initial,
        "final_quality": initial,
    }


def _quality_rejection_message(quality: Mapping[str, Any]) -> str:
    counts = {
        str(name): int(value)
        for name, value in quality.get("violation_counts", {}).items()
        if int(value)
    }
    details = ", ".join(f"{name}={count}" for name, count in sorted(counts.items()))
    growth = int(quality.get("growth_violation_count", 0))
    if growth:
        details = f"{details}, " if details else ""
        details += f"element_growth={growth}"
    poor = tuple(int(item) for item in quality.get("poor_element_ids", ())[:16])
    suffix = f"; poor element IDs {poor}" if poor else ""
    return f"structured mesh violates quality_v2 ({details or 'unspecified'}){suffix}"


def _quality_rejection_details(
    aligned: Mapping[str, Any], baseline: Mapping[str, Any]
) -> dict[str, Any]:
    aligned_counts = {
        str(name): int(value)
        for name, value in aligned.get("violation_counts", {}).items()
    }
    baseline_counts = {
        str(name): int(value)
        for name, value in baseline.get("violation_counts", {}).items()
    }
    rejection_metrics = sorted(
        name for name, count in aligned_counts.items() if count > 0
    )
    aligned_growth = int(aligned.get("growth_violation_count", 0))
    if aligned_growth:
        rejection_metrics.append("element_growth")
    return {
        "rejection_metrics": rejection_metrics,
        "aligned_violation_counts": aligned_counts,
        "baseline_violation_counts": baseline_counts,
        "aligned_growth_violation_count": aligned_growth,
        "baseline_growth_violation_count": int(
            baseline.get("growth_violation_count", 0)
        ),
        "aligned_maximum_adjacent_element_growth": float(
            aligned.get("maximum_adjacent_element_growth", 1.0)
        ),
        "baseline_maximum_adjacent_element_growth": float(
            baseline.get("maximum_adjacent_element_growth", 1.0)
        ),
    }


def _compose_descendants(
    first: Mapping[int, Sequence[int]],
    second: Mapping[int, Sequence[int]],
) -> dict[int, tuple[int, ...]]:
    return {
        int(source): tuple(
            dict.fromkeys(
                final
                for intermediate in intermediates
                for final in second.get(int(intermediate), (int(intermediate),))
            )
        )
        for source, intermediates in first.items()
    }


def _remap_edge_divisions(
    source: GeometryModel,
    working: GeometryModel,
    source_to_working_edges: Mapping[int, Sequence[int]],
    overrides: Mapping[int, int] | None,
) -> dict[int, int] | None:
    if overrides is None:
        return None
    remapped: dict[int, int] = {}
    for source_edge, raw_requested in sorted(overrides.items()):
        source_edge = int(source_edge)
        if source_edge not in source.edges:
            raise MeshError(f"edge override references missing source edge {source_edge}")
        requested = int(raw_requested)
        if isinstance(raw_requested, bool) or requested < 1:
            raise MeshError(f"edge {source_edge} override must be a positive integer")
        descendants = tuple(
            int(item)
            for item in source_to_working_edges.get(source_edge, (source_edge,))
        )
        if len(descendants) == 1:
            previous = remapped.setdefault(descendants[0], requested)
            if previous != requested:
                raise MeshError(
                    f"working edge {descendants[0]} receives conflicting exact overrides"
                )
            continue
        if requested < len(descendants):
            raise MeshError(
                f"edge {source_edge} override requests {requested} total divisions "
                f"but immutable preparation created {len(descendants)} non-empty "
                "descendants; increase the explicit total"
            )
        lengths = np.asarray(
            [working.edge_length(item) for item in descendants],
            dtype=float,
        )
        total_length = float(lengths.sum())
        if total_length <= 0.0:
            raise MeshError(f"source edge {source_edge} has zero-length descendants")
        remaining = requested - len(descendants)
        raw = lengths / total_length * remaining
        additions = np.floor(raw).astype(int)
        counts = np.ones(len(descendants), dtype=int) + additions
        remainder = requested - int(counts.sum())
        if remainder > 0:
            order = sorted(
                range(len(descendants)),
                key=lambda index: (
                    -(raw[index] - additions[index]),
                    descendants[index],
                ),
            )
            for index in order[:remainder]:
                counts[index] += 1
        for descendant, count in zip(descendants, counts):
            previous = remapped.setdefault(descendant, int(count))
            if previous != int(count):
                raise MeshError(
                    f"working edge {descendant} receives conflicting exact overrides"
                )
    return remapped


def _remap_edge_values(
    source: GeometryModel,
    source_to_working_edges: Mapping[int, Sequence[int]],
    values: Mapping[int, float | Sequence[float]] | None,
    *,
    label: str,
) -> dict[int, float | tuple[float, float, float]] | None:
    if values is None:
        return None
    remapped: dict[int, float | tuple[float, float, float]] = {}
    for raw_source_edge, raw_value in sorted(values.items()):
        source_edge = int(raw_source_edge)
        if source_edge not in source.edges:
            raise MeshError(f"{label} references missing source edge {source_edge}")
        array = np.asarray(raw_value, dtype=float).reshape(-1)
        if len(array) not in (1, 3) or not np.all(np.isfinite(array)):
            raise MeshError(f"{label} for edge {source_edge} must be finite")
        value: float | tuple[float, float, float] = (
            float(array[0])
            if len(array) == 1
            else tuple(float(item) for item in array)
        )
        for descendant in source_to_working_edges.get(source_edge, (source_edge,)):
            descendant = int(descendant)
            previous = remapped.setdefault(descendant, value)
            if previous != value:
                raise MeshError(
                    f"working edge {descendant} receives conflicting exact {label}"
                )
    return remapped


def _remap_refinements(
    working: GeometryModel,
    source_to_working_faces: Mapping[int, Sequence[int]],
    source_to_working_edges: Mapping[int, Sequence[int]],
    refinements: Sequence[Refinement],
) -> tuple[Refinement, ...]:
    made: list[Refinement] = []
    for refinement in refinements:
        reference = refinement.ref
        if reference is None:
            made.append(refinement)
            continue
        mapping = (
            source_to_working_faces
            if reference.kind == "face"
            else source_to_working_edges
            if reference.kind == "edge"
            else None
        )
        descendants = (
            tuple(mapping.get(reference.id, (reference.id,)))
            if mapping is not None
            else (reference.id,)
        )
        container = {
            "vertex": working.vertices,
            "edge": working.edges,
            "face": working.faces,
        }.get(reference.kind)
        if container is None or any(item not in container for item in descendants):
            raise MeshError(
                f"refinement {refinement.name!r} has unresolved {reference.kind} "
                f"target {reference.id}"
            )
        made.extend(
            replace(refinement, ref=EntityRef(reference.kind, int(item)))
            for item in descendants
        )
    return tuple(made)


def _preparation_payload(
    preparation: StructuralPreparationReport | None,
    structured: StructuredLayoutReport | None,
    source_to_working_faces: Mapping[int, Sequence[int]],
    source_to_working_edges: Mapping[int, Sequence[int]],
    *,
    source_model_id: str,
) -> dict[str, Any]:
    structured_payload = None if structured is None else structured.to_dict()
    if structured_payload is not None:
        structured_payload["plan"]["model_id"] = str(source_model_id)
    return {
        "status": (
            structured.status
            if structured is not None
            else (preparation.status if preparation is not None else "not_required")
        ),
        "structural_closure": (
            None if preparation is None else preparation.to_dict()
        ),
        "structured_layout": structured_payload,
        "source_to_working_faces": {
            str(key): list(values)
            for key, values in sorted(source_to_working_faces.items())
        },
        "source_to_working_edges": {
            str(key): list(values)
            for key, values in sorted(source_to_working_edges.items())
        },
    }


def _stable_diagnostic_record(value: Any) -> Any:
    """Remove wall-clock samples from persisted reproducibility records."""

    if isinstance(value, Mapping):
        return {
            str(key): _stable_diagnostic_record(item)
            for key, item in value.items()
            if str(key) != "phase_seconds"
        }
    if isinstance(value, (list, tuple)):
        return [_stable_diagnostic_record(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _signed_area(points: np.ndarray) -> float:
    return 0.5 * float(
        np.sum(points[:, 0] * np.roll(points[:, 1], -1))
        - np.sum(points[:, 1] * np.roll(points[:, 0], -1))
    )


def _reverse_loop(boundary: _LoopBoundary) -> _LoopBoundary:
    count = len(boundary.node_ids)
    nodes = tuple(reversed(boundary.node_ids))
    uv = boundary.uv[::-1].copy()
    if not boundary.midside_ids:
        specs = tuple(
            boundary.segment_specs[(count - 2 - index) % count]
            for index in range(count)
        )
        return _LoopBoundary(nodes, (), uv, specs)
    mids = tuple(
        boundary.midside_ids[(count - 2 - index) % count]
        for index in range(count)
    )
    specs = tuple(
        boundary.segment_specs[(count - 2 - index) % count]
        for index in range(count)
    )
    return _LoopBoundary(nodes, mids, uv, specs)


def _loop_boundary(
    geometry: GeometryModel,
    mesh: Mesh,
    face_id: int,
    loop: Sequence[OrientedEdge],
    *,
    quadratic: bool,
    counter_clockwise: bool,
    boundary_registry: GlobalEdgeBoundaryRegistry,
    automatically_seeded_shared_edges: frozenset[int],
) -> _LoopBoundary:
    corner_nodes: list[int] = []
    midside_nodes: list[int] = []
    segment_specs: list[tuple[int, float, float] | None] = []
    for oriented in loop:
        sequence = list(mesh.nodes_of_edge[oriented.edge])
        if not oriented.forward:
            sequence.reverse()
        if quadratic:
            if (len(sequence) - 1) % 2:
                raise MeshError(
                    f"quadratic edge {oriented.edge} does not have paired corner/midside stations"
                )
            edge_corners = sequence[::2]
            edge_midsides = sequence[1::2]
            midside_nodes.extend(edge_midsides)
        else:
            edge_corners = sequence
        corner_nodes.extend(edge_corners[:-1])
        if int(oriented.edge) in automatically_seeded_shared_edges:
            parameter_by_node = {
                int(entry.node_id): float(entry.key.parameter)
                for entry in boundary_registry.entries(int(oriented.edge))
                if entry.node_id is not None
            }
            for first_node, second_node in zip(edge_corners[:-1], edge_corners[1:]):
                first_parameter = parameter_by_node[int(first_node)]
                second_parameter = parameter_by_node[int(second_node)]
                segment_specs.append(
                    (
                        int(oriented.edge),
                        min(first_parameter, second_parameter),
                        max(first_parameter, second_parameter),
                    )
                )
        else:
            segment_specs.extend(None for _ in range(len(edge_corners) - 1))
    if len(corner_nodes) < 3:
        raise MeshError(f"face {face_id} has fewer than three boundary stations")
    _refuse_folded_topology_surface(geometry, face_id)
    if quadratic and len(midside_nodes) != len(corner_nodes):
        raise MeshError(f"face {face_id} has an inconsistent quadratic boundary")
    try:
        uv = np.asarray(
            [
                _native_chart_uv(geometry, geometry.faces[face_id], face_id, mesh.nodes[node_id])
                for node_id in corner_nodes
            ],
            dtype=float,
        )
    except GeometryError as error:
        raise MeshError(
            f"native face {face_id} has no qualified surface chart: {error}. "
            "Attach an authoritative Plane/Cylinder surface or partition it "
            "into mapped patches; ANYmesher will not invent geometry truth."
        ) from error
    if uv.shape != (len(corner_nodes), 2) or not np.all(np.isfinite(uv)):
        raise MeshError(f"face {face_id} surface chart returned invalid UV coordinates")
    boundary = _LoopBoundary(
        tuple(corner_nodes), tuple(midside_nodes), uv, tuple(segment_specs)
    )
    area = _signed_area(uv)
    scale = max(float(np.max(np.abs(uv))), 1.0)
    if abs(area) <= 128.0 * np.finfo(float).eps * scale * scale:
        raise MeshError(
            f"face {face_id} has a degenerate surface chart; its boundary cannot be triangulated"
        )
    if (area > 0.0) != bool(counter_clockwise):
        boundary = _reverse_loop(boundary)
    return boundary


def _core_edge_midsides(core: Any) -> dict[tuple[int, int], int]:
    result: dict[tuple[int, int], int] = {}
    triangles = np.asarray(core.triangle_connectivity, dtype=np.int64)
    quadrilaterals = np.asarray(core.quad_connectivity, dtype=np.int64)
    for row in triangles:
        if len(row) >= 6:
            for first, second, middle in (
                (row[0], row[1], row[3]),
                (row[1], row[2], row[4]),
                (row[2], row[0], row[5]),
            ):
                result[tuple(sorted((int(first), int(second))))] = int(middle)
    for row in quadrilaterals:
        if len(row) >= 8:
            for first, second, middle in (
                (row[0], row[1], row[4]),
                (row[1], row[2], row[5]),
                (row[2], row[3], row[6]),
                (row[3], row[0], row[7]),
            ):
                result[tuple(sorted((int(first), int(second))))] = int(middle)
    return result


def _active_rows(connectivity: Any, activity: Any) -> Iterable[np.ndarray]:
    rows = np.asarray(connectivity, dtype=np.int64)
    flags = np.asarray(activity, dtype=bool)
    if len(flags) != len(rows):
        raise MeshError("native mesh connectivity/activity arrays disagree")
    return rows[flags]


def _check_cancellation(
    cancellation_check: Callable[[str], None] | None, stage: str
) -> None:
    _stage_check(cancellation_check, stage)


def _publish_native_face_elements(mesh, face_id, core, core_to_global):
    """Publish qualified local connectivity through the existing source-ID map."""
    next_element = _next_identifier((*mesh.quads, *mesh.tris, *mesh.beams))
    elements: list[int] = []
    for row in _active_rows(core.triangle_connectivity, core.triangle_active):
        connectivity = tuple(core_to_global[int(item)] for item in row)
        mesh.tris[next_element] = connectivity
        elements.append(next_element)
        next_element += 1
    for row in _active_rows(core.quad_connectivity, core.quad_active):
        connectivity = tuple(core_to_global[int(item)] for item in row)
        mesh.quads[next_element] = connectivity
        elements.append(next_element)
        next_element += 1
    if not elements:
        raise MeshError(f"native meshing produced no active elements for face {face_id}")
    mesh.elements_of_face[face_id] = elements


def _mesh_native_face(geometry, mesh, face_id, **options):
    """Mesh one face; a cancellation signal can stop a curved face but never changes it.

    Many steps of a curved face keep a slower, plainer path for callbacks, which
    may run any code between two reads. A signal runs none, so the face is meshed
    as without a callback and the signal is polled beside it. A request that brings
    code of its own (a metric provider, a triangulator), or asks for the native backend
    where there is none, keeps the callback path, and nothing about it changes. Beside
    a kept signal, a triangulator registered meanwhile counts from the next face.
    Not covered: plain values that run code when read, such as a ``str`` subclass.
    """
    binding = options.get('_material_region_binding')
    signal = options.get('cancellation_check')
    if signal is not None and binding is not None and binding.requires_curvilinear:
        from anygeometry import is_cancellation_signal
        if is_cancellation_signal(signal):
            from ._material_region_binding import _material_scope_backend
            from .native import unregistered_native_boundary
            beside = dict(options, cancellation_check=None)
            with unregistered_native_boundary() as built_in:
                if built_in and _material_scope_backend(beside) is not None:
                    with _passive_scope(signal):
                        try:
                            return _mesh_native_face_attempts(geometry, mesh, face_id, **beside)
                        except Exception as error:
                            # Whatever a stopped run was about to say is not a verdict on the face.
                            if not _is_stage_cancellation(error) and signal.cancelled:
                                from ._stage_cancellation import _StageCancelled
                                raise _StageCancelled(f'native face {face_id} cancelled') from error
                            raise
    return _mesh_native_face_attempts(geometry, mesh, face_id, **options)


def _mesh_native_face_attempts(geometry, mesh, face_id, **options):
    """Rebuild only a refused face at bounded finer interior spacing.

    No candidate from a failed owner proof survives. Boundary/global identities
    are restored before rebuilding and any new station still uses the normal
    owner-authored shared-edge publication route.
    """
    binding = options.get('_material_region_binding')
    if binding is None or not binding.requires_curvilinear:
        return _mesh_native_face_once(geometry, mesh, face_id, **options)
    from ._publication_snapshot import PublicationSnapshot
    from ._material_region_binding import _SourceCellResolutionRequired
    from anygeometry import is_cancellation_signal
    original_check = options.get('cancellation_check')
    callback_errors = []
    def checked(phase):
        try:
            result = original_check(phase)
        except BaseException as error:
            callback_errors.append(error)
            raise
        if result is True:
            raise MeshError(f'{phase} cancelled')
        # Legacy native consumers accept void callbacks; normalize every
        # non-cancellation return so they cannot apply broader truthiness.
        return None
    if original_check is not None and not is_cancellation_signal(original_check):
        options = dict(options, cancellation_check=checked)
    snapshot = PublicationSnapshot(mesh, options['boundary_registry'],
        options['component_seed_registry'], binding, binding._curvilinear_state)
    initial_zones = ()
    from .refinement import SizeField
    if type(options.get('size_field')) is SizeField and hasattr(binding,'initial_curvature_size_zones'):
        initial_zones = binding.initial_curvature_size_zones(options['size_field'].target_size,
            options.get('cancellation_check') if original_check is not None else _passive_signal())
    localized_zones = []
    for retry in range(4):
        try:
            binding.validate(None)
            if snapshot.changed():
                raise MeshError('source-cell attempt state changed before callback')
            check = options.get('cancellation_check')
            phase = f'native face {face_id} source-cell resolution attempt {retry}'
            _poll_passive(phase)
            if check is not None and check(phase) is True:
                raise MeshError(f'{phase} cancelled')
            if snapshot.changed():
                raise MeshError('source-cell attempt state changed during callback')
            binding.validate(None)
            attempt_options = options
            if (initial_zones or localized_zones) and options.get('size_field') is not None:
                from .refinement import SizeField
                original_field = options['size_field']
                if type(original_field) is SizeField:
                    from copy import copy
                    refined_field = copy(original_field)
                    refined_field.zones = (*original_field.zones, *initial_zones, *localized_zones)
                    refined_field._sources = (*original_field._sources,
                        *(zone.sources(geometry) for zone in (*initial_zones,*localized_zones)))
                    attempt_options = dict(options, size_field=refined_field)
            from ._material_region_binding import material_read_scope
            with material_read_scope(binding, attempt_options) as material_read:
                diagnostics = _mesh_native_face_once(geometry, mesh, face_id,
                    **attempt_options, _interior_resolution_scale=2. ** -retry,
                    _owner_size_zone_count=len(initial_zones) + len(localized_zones))
            # Close the read-only corner chart scope before changing
            # its chord authority. The attempt snapshot still protects
            # the new stations and the final cell proof on a retry.
            if options.get('_quadratic_material_count') == 1:
                from ._quadratic_material import promote_material
                promote_material(mesh, options['boundary_registry'], (binding,),
                                 set(options['component_seed_registry'].assigned_node_ids),
                                 _passive_signal() if check is None else check)
            if material_read is not None:
                diagnostics['detached_material_evaluations'] = material_read['evaluations']
            if initial_zones:
                diagnostics['initial_curvature_size_zones'] = len(initial_zones)
            if retry:
                diagnostics['source_cell_resolution'] = {
                    'refinement_retries': retry,
                    'interior_scale': 2. ** -retry,
                    'localized_failure_zones': len(localized_zones),
                }
            _poll_passive(f'native face {face_id} publication')   # still inside the rollback
            return diagnostics
        except _SourceCellResolutionRequired as error:
            snapshot.restore()
            if (any(error is original for original in callback_errors) or retry == 3
                    or getattr(error, "boundary_failure_kind", None) == "boundary_limited"):
                raise
            # Pure refine-only proposal from the actual refused cell. This does
            # not change the fixed or local approximation allowance.
            xyz = getattr(error, 'cell_xyz', ())
            if xyz and getattr(error, 'face_id', None) == face_id:
                import math
                from .refinement import Refinement
                centre = tuple(sum(row[k] for row in xyz)/len(xyz) for k in range(3))
                radius = max(math.dist(centre, row) for row in xyz)
                if math.isfinite(radius) and radius > 0:
                    localized_zones.append(Refinement(size=min(radius/2, options['size_field'].target_size*2.**(-retry-2)), radius=radius,
                        center=centre, name='source-cell owner refusal'))
        except BaseException:
            snapshot.restore()
            raise


from ._route_receipt import build_receipt as build_route_receipt


def _try_parametric_tensor(geometry, face_id, outer, holes, constraints, pinned, chart_inverse,
                           protected_rows, analytic_chart, quality_options, binding,
                           interior_scale, diagnostics, declared_junction_edges=(), order='linear',
                           recombine=True, size_field=None, owner_zone_count=0, request_refusal=None, chains=None, check=None, graded_cut=False, ring_plan=None,
                           triangle_grid=False, registered_nodes=None):
    """Opt-in tensor core, or None (typed refusal recorded) so the native route runs unchanged."""
    from ._parametric_tensor import ParametricTensorUnsupported, parametric_tensor_core
    from ._route_receipt import TensorRefusal
    def refuse(reason, kind):
        diagnostics['parametric_tensor_refusal'] = reason
        diagnostics['parametric_tensor_refusal_kind'] = kind.value
        return None
    if request_refusal:
        return refuse('request outside the tensor allowlist: ' + request_refusal, TensorRefusal.REQUEST_OUTSIDE_ALLOWLIST)
    if binding is None or analytic_chart is None or protected_rows is None:
        return refuse('tensor route requires an owner-bound NURBS material region', TensorRefusal.NO_OWNER_BOUND_REGION)
    if not binding.requires_curvilinear or order != 'linear':
        return refuse('tensor route requires a linear NURBS material region', TensorRefusal.NOT_LINEAR)
    declared = {int(edge) for edge in declared_junction_edges}
    region = binding.region
    edges = {int(path.source_edge) for paths in region.boundaries for path in paths}
    edges.update(int(path.source_edge) for path in region.interior_constraints)
    junctions = edges & declared
    if junctions:
        from ._material_region_binding import straight_material_plane
        if not (graded_cut and chains is not None and not region.interior_constraints
                and straight_material_plane(geometry, face_id)):
            return refuse('tensor route does not evaluate declared-junction alignment', TensorRefusal.DECLARED_JUNCTION)
    if interior_scale < 1.:
        return refuse('owner proof requested finer resolution than a fixed tensor can supply',
                      TensorRefusal.FINER_RESOLUTION_REQUIRED)
    if not recombine and not (triangle_grid and graded_cut and chains is not None):
        return refuse('tensor route yields quadrilaterals only; recombine=False was requested',
                      TensorRefusal.TRIANGLES_REQUESTED)
    # Owner-added curvature / source-cell zones are the last ``owner_zone_count`` zones; the tensor lets the
    # owner proof judge those. Only a planned cut grid consumes user spatial
    # zones. Other candidates retain the uniform-field contract.
    if (size_field is None or type(size_field) is not SizeField or size_field.edge_sizes
            or (not graded_cut and len(size_field.zones) != owner_zone_count)):
        return refuse('tensor route cannot honour a non-uniform size field or feature controls',
                      TensorRefusal.NON_UNIFORM_SIZING)
    try:
        if (holes or graded_cut) and chains is not None:
            if (constraints and any(map(len, constraints))) or (pinned is not None and len(pinned)):
                return refuse('opening grid requires free interior rows', TensorRefusal.UNSUPPORTED_FACE)
            from ._material_cut_grid import cut_core, edge_layout
            layout = None if ring_plan is not None else edge_layout(binding, graded=graded_cut)
            if ring_plan is None and not layout:
                return refuse('opening grid requires two aligned side directions', TensorRefusal.UNSUPPORTED_FACE)
            core = cut_core(outer, holes, chart_inverse, protected_rows, check,
                            plan=ring_plan, chains=chains, frame=layout[1] if layout else None)
            if junctions:
                from ._material_cut_grid import check_plane_junction
                alignment = check_plane_junction(
                    core, protected_rows, chains, junctions, inverse=chart_inverse, support=region.support)
            diagnostics["material_grid_candidate"] = "annular" if ring_plan is not None else "orthogonal"
        else:
            core, _ = parametric_tensor_core(outer, holes, constraints, pinned, chart_inverse, protected_rows,
                                             binding=binding, chains=chains)
    except ParametricTensorUnsupported as error:
        return refuse(str(error), TensorRefusal.UNSUPPORTED_FACE)
    from ._tensor_contract import tensor_quality
    xyz = np.asarray(analytic_chart.evaluate(core.node_coordinates[:, :2]), dtype=float)
    if triangle_grid:
        from ._material_cut_grid import split_material_grid
        # Use the literal boundary rows that final analytic admission checks.
        xyz = xyz.copy()
        for row, node in protected_rows.items():
            xyz[row] = registered_nodes[node]
        try:
            core = split_material_grid(core, xyz, check)
        except ParametricTensorUnsupported as error:
            return refuse(str(error), TensorRefusal.UNSUPPORTED_FACE)
    physical = MeshCore(xyz, core.triangle_connectivity, core.quad_connectivity)
    report, maximum_growth, growth_poor = tensor_quality(physical, quality_options)
    if not report['accepted'] or growth_poor:
        from ._tensor_contract import non_default_gate_options
        named = non_default_gate_options(quality_options)
        return refuse('tensor candidate misses the final quality or growth gate'
                      + (f' (non-default {named})' if named else ''), TensorRefusal.QUALITY_OR_GROWTH_GATE)
    if junctions:
        # The split retains every exterior edge of each checked parent.
        # Never count a triangle pair as a published quadrilateral.
        if triangle_grid:
            diagnostics["plate_junction_triangle_pairs"] = {
                "segments": alignment["quad_edge_count"],
                "maximum_normal_error_degrees": alignment["maximum_normal_error_degrees"],
            }
        else:
            diagnostics["plate_junction_alignment"] = alignment
    diagnostics['parametric_tensor_quality'] = {'worst': report['worst'], 'maximum_growth': maximum_growth}
    return core


def _mesh_native_face_once(
    geometry: GeometryModel,
    mesh: Mesh,
    face_id: int,
    *,
    order: str,
    recombine: bool,
    native_backend: Any,
    native_options: NativeMeshingOptions,
    size_field: SizeField,
    metric_model_uuid: str,
    metric_geometry_revision: int,
    boundary_registry: GlobalEdgeBoundaryRegistry,
    automatically_seeded_shared_edges: frozenset[int],
    component_seed_registry: ComponentSeedRegistry,
    quality_options: StructuredMeshingOptions | None,
    declared_junction_edges: Iterable[int],
    evaluate_declared_junction_alignment: bool,
    refine_declared_junction_transition: bool,
    cancellation_check: Callable[[str], None] | None,
    _cylindrical_binding: Any = None,
    _plate_loops: tuple = (),
    _plate_all_quad: bool = False,
    _material_region_binding: Any = None,
    _material_input_eligibility: Any = None,
    _quadratic_material_count: int = 0,
    _respect_growth_limit: bool = False,
    _interior_resolution_scale: float = 1.,
    _nurbs_tensor: str | None = None,
    _owner_size_zone_count: int = 0,
    _nurbs_tensor_refusal: str | None = None,
    _graded_cut: bool = False,
    _triangle_grid: bool = False,
    _ring_plan=None,
) -> dict[str, Any]:
    if getattr(component_seed_registry, "_deferred_cylindrical_components", None):
        from ._cylindrical_recombine import assert_face_open

        assert_face_open(component_seed_registry, face_id)
    boundary_started = perf_counter()
    _check_cancellation(cancellation_check, f"native face {face_id} boundary start")
    face = geometry.faces[face_id]
    planar_support = _native_planar_support(geometry, face_id)
    quadratic = order == "quadratic"
    if _material_region_binding is not None:
        _material_region_binding.validate(cancellation_check)
        region_loops = tuple(
            _LoopBoundary(nodes, (), uv, specifications)
            for nodes, uv, specifications in _material_region_binding.loops(
                mesh, boundary_registry, automatically_seeded_shared_edges))
        if not region_loops:
            raise MeshError('material region has no outer boundary')
        normalized = []
        for index, loop in enumerate(region_loops):
            area = _signed_area(loop.uv)
            if not np.isfinite(area) or abs(area) <= 128 * np.finfo(float).eps * max(float(np.max(np.abs(loop.uv))), 1.)**2:
                raise MeshError('material region has a degenerate surface chart')
            normalized.append(_reverse_loop(loop) if (area > 0.) != (index == 0) else loop)
        outer, holes = normalized[0], tuple(normalized[1:])
    else:
        outer = _loop_boundary(
            geometry,
            mesh,
            face_id,
            _plate_loops[0] if _plate_loops else face.loop,
            quadratic=quadratic,
            counter_clockwise=True,
            boundary_registry=boundary_registry,
            automatically_seeded_shared_edges=automatically_seeded_shared_edges,
        )
        holes = tuple(
            _loop_boundary(
                geometry,
                mesh,
                face_id,
                loop,
                quadratic=quadratic,
                counter_clockwise=False,
                boundary_registry=boundary_registry,
                automatically_seeded_shared_edges=automatically_seeded_shared_edges,
            )
            for loop in (_plate_loops[1:] if _plate_loops else face.holes)
        )
    loops = (outer, *holes)
    cylindrical_chart = None
    if isinstance(face.surface, Cylinder) and (
            native_options.point_placement == "frontal_delaunay" or _cylindrical_binding is not None):
        # The public orchestrator supplies revision-bound geometry-owner evidence.
        from ._cylindrical_atlas import CylindricalAtlasBinding
        from ._cylindrical_patch import CylindricalPatchBinding
        from ._trimmed_cylinder_binding import TrimmedCylinderBinding

        if not isinstance(_cylindrical_binding, (CylindricalAtlasBinding, CylindricalPatchBinding, TrimmedCylinderBinding)):
            raise MeshError("cylindrical frontal_delaunay requires an accepted owner binding")
        if (
            _cylindrical_binding.model_id != geometry.model_id
            or _cylindrical_binding.revision != geometry.revision
        ):
            raise MeshError("cylindrical atlas does not bind the working geometry")
        uses = tuple(
            sector.face_use for sector in _cylindrical_binding.face_records
            if sector.face.id == face_id
        )
        if len(uses) != 1:
            raise MeshError("cylindrical native face requires one qualified FaceUse")
        cylindrical_chart = _cylindrical_binding.chart_for(
            uses[0], cancellation_check=cancellation_check
        )
    analytic_chart = None
    if (native_options.point_placement == "frontal_delaunay" and not quadratic
            and (isinstance(face.surface, Cone) or isinstance(face.surface, ExtrudedSurface)
                 or (_material_region_binding is not None
                     and _material_region_binding.requires_curvilinear))):
        from ._analytic_metric_chart import AnalyticMetricChart
        analytic_chart = AnalyticMetricChart(geometry, face_id, cancellation_check,
                                           region_binding=_material_region_binding)
    analytic_entry = None if analytic_chart is None else analytic_chart._authority
    chart_transform = (np.eye(2, dtype=float) if analytic_chart is None
                       else np.array(analytic_chart.transform, copy=True))
    if cylindrical_chart is not None:
        chart_transform = np.diag((
            cylindrical_chart.circumferential_length,
            cylindrical_chart.axial_length,
        ))
    if planar_support is not None and analytic_chart is None:
        # The chart is the physical metric of the plane, so the target size is
        # applied in metres whatever else the model contains.
        u_vector = np.asarray(planar_support.u_vector, dtype=float)
        v_vector = np.asarray(planar_support.v_vector, dtype=float)
        metric = np.asarray(
            (
                (float(np.dot(u_vector, u_vector)), float(np.dot(u_vector, v_vector))),
                (float(np.dot(v_vector, u_vector)), float(np.dot(v_vector, v_vector))),
            ),
            dtype=float,
        )
        chart_transform = np.linalg.cholesky(metric)
    chart_inverse = np.linalg.inv(chart_transform)
    analytic_transform_bytes = (None if analytic_chart is None
                                else chart_transform.tobytes())
    analytic_inverse_bytes = (None if analytic_chart is None
                              else chart_inverse.tobytes())

    def require_analytic_choice():
        if analytic_chart is None:
            return
        if (analytic_chart._authority is not analytic_entry
                or chart_transform.tobytes() != analytic_transform_bytes
                or chart_inverse.tobytes() != analytic_inverse_bytes
                or chart_transform.tobytes() != analytic_chart.transform.tobytes()
                or chart_inverse.tobytes() != analytic_chart.inverse.tobytes()):
            raise MeshError('analytic chart choice changed before native input')
        analytic_chart.validate_reference()
        if (analytic_chart._authority is not analytic_entry
                or chart_transform.tobytes() != analytic_transform_bytes
                or chart_inverse.tobytes() != analytic_inverse_bytes):
            raise MeshError('analytic chart choice changed during owner validation')

    require_analytic_choice()
    physical_jacobian = np.column_stack((
        np.asarray(planar_support.u_vector, dtype=np.float64),
        np.asarray(planar_support.v_vector, dtype=np.float64),
    )) @ chart_inverse.T if planar_support is not None else None
    metric_to_physical = None
    if analytic_chart is not None:
        physical_jacobian = analytic_chart.jacobians
        metric_to_physical = analytic_chart.evaluate
    if cylindrical_chart is not None:
        physical_jacobian = cylindrical_chart.jacobians
        metric_to_physical = cylindrical_chart.evaluate
    if planar_support is not None and analytic_chart is None:
        metric_origin = np.asarray(planar_support.origin, dtype=np.float64)
        metric_u = np.asarray(planar_support.u_vector, dtype=np.float64)
        metric_v = np.asarray(planar_support.v_vector, dtype=np.float64)

        def metric_to_physical(chart_points: np.ndarray) -> np.ndarray:
            parameter_points = np.asarray(chart_points, dtype=np.float64) @ chart_inverse
            return (
                metric_origin[None, :]
                + parameter_points[:, 0, None] * metric_u[None, :]
                + parameter_points[:, 1, None] * metric_v[None, :]
            )
    chart_outer = np.asarray(outer.uv, dtype=float) @ chart_transform
    chart_holes = tuple(
        np.asarray(loop.uv, dtype=float) @ chart_transform for loop in holes
    )
    chart_loops = (chart_outer, *chart_holes)
    region_constraints, region_pinned_ids, region_pinned_uv = (), (), np.empty((0, 2))
    if _material_region_binding is not None:
        region_constraints, region_pinned_ids, region_pinned_uv = _material_region_binding.interior(
            mesh, boundary_registry,
            boundary_rows={node: row for loop in loops for node, row in zip(loop.node_ids, loop.uv)})
    joint_rows = None
    interior_edges = face_interior_edges(geometry, face_id)
    if interior_edges:
        if _material_region_binding is not None:
            raise MeshError("persistent interior joints require a single-face native chart")
        region_constraints, region_pinned_uv, joint_rows = interior_joint_inputs(
            geometry, mesh, face_id, interior_edges, loops, _native_chart_uv)
    chart_constraints = tuple(segment @ chart_transform for segment in region_constraints)
    chart_pinned = region_pinned_uv @ chart_transform
    automatically_seeded_shared_segments: dict[
        tuple[int, int], tuple[int, float, float]
    ] = {}
    boundary_parameters = {}
    boundary_offset = 0
    for loop in loops:
        count = len(loop.node_ids)
        for local, specification in enumerate(loop.segment_specs):
            if specification is not None:
                if cylindrical_chart is not None or analytic_chart is not None:
                    edge_id = specification[0]
                    if edge_id not in boundary_parameters:
                        _check_cancellation(cancellation_check, "native edge boundary lookup")
                        boundary_parameters[edge_id] = {
                            int(entry.node_id): float(entry.key.parameter)
                            for entry in boundary_registry.entries(edge_id)
                            if entry.node_id is not None
                        }
                    parameters = boundary_parameters[edge_id]
                    following = (local + 1) % count
                    ends = (local, following) if local < following else (following, local)
                    specification = (
                        edge_id,
                        parameters[loop.node_ids[ends[0]]],
                        parameters[loop.node_ids[ends[1]]],
                    )
                automatically_seeded_shared_segments[
                    tuple(sorted((boundary_offset + local, boundary_offset + (local + 1) % count)))
                ] = specification
        boundary_offset += count
    segments = [
        float(np.linalg.norm(loop[(index + 1) % len(loop)] - loop[index]))
        for loop in chart_loops
        for index in range(len(loop))
    ]
    boundary_seconds = perf_counter() - boundary_started
    # Edge seeding is authoritative.  A size just above the longest registered
    # chart segment lets the surface filler add interior points without adding
    # unregistered boundary stations.
    chart_size = max(segments) * (1.0 + 64.0 * np.finfo(float).eps)
    if planar_support is not None and (size_field.is_uniform or _plate_loops):
        # Boundary pins constrain the boundary, not the spacing of the whole
        # planar interior. Keep the registered-segment floor (no new boundary
        # stations) while applying the nominal size in this physical chart.
        # Nonuniform fields retain their existing local-refinement route.
        chart_size = max(chart_size, size_field.target_size)
    seeded_general_chart = analytic_chart is not None
    if cylindrical_chart is not None:
        from ._trimmed_cylinder_binding import TrimmedCylinderBinding
        from anygeometry import EllipticArc,CylinderIntersectionCurve
        seeded_general_chart = (isinstance(_cylindrical_binding,TrimmedCylinderBinding)
            and any(isinstance(path.curve,(EllipticArc,CylinderIntersectionCurve))
                    for record in _cylindrical_binding.face_records
                    for loop in record.boundaries for path in loop))
        if seeded_general_chart:
            # Exact protected boundary stations may be much finer than the
            # requested interior field. Preserve them while the selected
            # native path fills the interior and enforces its quality gates.
            chart_size=size_field.target_size
    face_native_options = native_options
    if native_options.point_placement == "frontal_delaunay" and not isinstance(
        face.surface, Plane
    ) and cylindrical_chart is None and analytic_chart is None:
        from .errors import NativeSurfaceUnsupported
        raise NativeSurfaceUnsupported(
            "frontal_delaunay activation is currently limited to planar faces"
        )
    size_metric_spec = MetricFieldSpec.from_size_field(size_field)
    if (analytic_chart is not None and _material_region_binding is not None
            and native_options.metric_mode == "isotropic_spatial"):
        # Owner-refined boundary stations can be much finer than the nominal
        # field. Carry their scale into curved NURBS interior proposals instead
        # of filling a finely sampled boundary with cells that fail the separate
        # source-to-linear-mesh error requirement. This grants no proof: final
        # cell, conformity and physical-quality gates remain mandatory. The
        # canonical graded proposal keeps boundary resolution local; source
        # curvature/user constraints and final owner cell proofs still apply.
        # Chord-distance controls are composed before the native entry.
        graded_caller = (native_options.point_placement == 'frontal_delaunay'
            and native_options.metric_mode == 'isotropic_spatial'
            and native_options.experimental_metric_provider is None)
        if graded_caller:
            proposed, affine_spacing, graded_spacing = _material_region_binding.interior_size_proposal(
                size_metric_spec.global_control.target_size, cancellation_check,
                _boundary_graded=True, _with_graded=True)
        else:
            # Unknown/legacy providers keep the exact existing affine proposal
            # and fallback law; only the canonical graded route opts in above.
            proposed, affine_spacing = _material_region_binding.interior_size_proposal(
                size_metric_spec.global_control.target_size, cancellation_check,
                _boundary_graded=(native_options.point_placement == 'frontal_delaunay'),
                _with_affine=True)
            graded_spacing = affine_spacing
        proposed *= _interior_resolution_scale
        size_metric_spec = replace(size_metric_spec,
            global_control=IsotropicMetricControl(proposed))
        if type(face.surface) is NurbsSurface:
            # Seed the free interior at the proposed physical spacing too.
            # Sampled stretch is only a mesher heuristic; owner cell proofs
            # still certify the resulting approximation over whole cells.
            seed_world_size = proposed
            if native_options.metric_field is not None:
                seed_world_size = min(seed_world_size,
                    native_options.metric_field.global_control.target_size)
            jacobians = analytic_chart.jacobians(np.vstack(chart_loops))
            try:
                stretch = float(np.max(np.linalg.svd(jacobians, compute_uv=False)))
            except np.linalg.LinAlgError as exc:
                raise MeshError('NURBS interior seed stretch could not be evaluated') from exc
            if not np.isfinite(stretch) or stretch <= 0.:
                raise MeshError('NURBS interior seed stretch must be finite and positive')
            # target_size also limits frontal offcentre height, even when the
            # optional lattice is omitted. Restore its nominal chart scale only
            # for this freshly bound graded proposal; fine metrics
            # still constrain each offcentre through the actual local tensor.
            chart_size = (seed_world_size / stretch if graded_spacing else
                          min(chart_size, seed_world_size / stretch))
    supplemental_metric_field = None
    if (
        native_options.metric_mode == "isotropic_spatial"
        and (isinstance(face.surface, Plane) or cylindrical_chart is not None or analytic_chart is not None)
    ):
        if native_options.metric_field is not None:
            explicit = native_options.metric_field
            face_native_options = replace(
                native_options,
                metric_field=MetricFieldSpec(
                    IsotropicMetricControl(
                        min(
                            explicit.global_control.target_size,
                            size_metric_spec.global_control.target_size,
                        )
                    ),
                    feature_controls=(
                        *explicit.feature_controls,
                        *size_metric_spec.feature_controls,
                    ),
                    imported_samples=explicit.imported_samples,
                    maximum_anisotropy=min(
                        explicit.maximum_anisotropy,
                        size_metric_spec.maximum_anisotropy,
                    ),
                    maximum_gradation=min(
                        explicit.maximum_gradation,
                        size_metric_spec.maximum_gradation,
                    ),
                ),
            )
        elif native_options.experimental_metric_provider is None:
            face_native_options = replace(
                native_options,
                metric_field=size_metric_spec,
            )
        else:
            supplemental_metric_field = size_metric_spec
    if (analytic_chart is not None and _material_region_binding is not None
            and native_options.metric_mode == "isotropic_spatial"):
        # Compose after explicit/user controls so the owner's protected chord
        # spacing uses the effective global cap and effective gradation.
        if face_native_options.metric_field is not None:
            face_native_options = replace(face_native_options,
                metric_field=_material_region_binding.boundary_size_metric(
                    face_native_options.metric_field, cancellation_check))
        elif supplemental_metric_field is not None:
            supplemental_metric_field = _material_region_binding.boundary_size_metric(
                supplemental_metric_field, cancellation_check)
    # Optional lattice rows must obey the same protected-segment exclusion
    # as later frontal insertions, including on the first attempt. Caller pins
    # and shared boundary rows are never passed to the free-seed filter.
    initial_owner_seed_clearance = False
    if (seeded_general_chart and analytic_chart is not None
            and native_options.point_placement == "frontal_delaunay"
            and native_options.metric_mode == "isotropic_spatial"):
        from .surface_mesh import _analytic_preview_chart
        initial_owner_seed_clearance = _analytic_preview_chart(metric_to_physical) is analytic_chart
    deferred_recombine = (cylindrical_chart is not None and not quadratic
        and bool(recombine) and native_options.point_placement == "frontal_delaunay")
    if deferred_recombine:
        from ._cylindrical_recombine import register_face

        deferred_settings = SurfaceMeshOptions(
            target_size=chart_size, recombine=True, order="linear",
            backend=native_backend, native_options=face_native_options,
            prefer_quality_policy=True,
            **({} if quality_options is None else {
                "min_scaled_jacobian": quality_options.quality_policy.minimum_scaled_jacobian,
                "max_aspect_ratio": quality_options.quality_policy.maximum_aspect_ratio,
                "min_angle": quality_options.quality_policy.minimum_angle,
                "max_angle": quality_options.quality_policy.maximum_angle,
                "max_warpage": quality_options.quality_policy.maximum_warpage,
                "max_element_growth": quality_options.max_element_growth,
            }),
        )
        register_face(
            geometry, mesh, face_id, _cylindrical_binding,
            component_seed_registry, deferred_settings,
            effective_metric_field=(
                MetricFieldSpec.uniform(chart_size)
                if face_native_options.metric_mode == "legacy"
                else face_native_options.metric_field
            ),
            supplemental_metric_field=supplemental_metric_field,
        )
        recombine = False
    native_outer, native_holes = chart_outer, chart_holes
    native_constraints, native_pinned = chart_constraints, chart_pinned
    protected_input_rows = joint_rows
    if _material_region_binding is not None:
        if _material_input_eligibility is None:
            raise MeshError('material input provenance requires route eligibility context')
        # The receipt certifies the same detached arrays passed into native
        # meshing. Owner callbacks cannot substitute the earlier chart arrays.
        native_outer = np.array(chart_outer, copy=True)
        native_holes = tuple(np.array(item, copy=True) for item in chart_holes)
        native_constraints = tuple(np.array(item, copy=True) for item in chart_constraints)
        native_pinned = np.array(chart_pinned, copy=True)
        emitted = {
            'transform': np.array(chart_transform, copy=True),
            'chart_loops': (native_outer, *native_holes),
            'chart_constraints': native_constraints,
            'chart_pinned': native_pinned,
        }
        receipt = _material_region_binding.input_provenance(
            mesh, boundary_registry, loops, region_pinned_ids,
            _material_input_eligibility, emitted, cancellation_check)
        require_analytic_choice()
        from ._row_provenance import material_input_rows
        protected_input_rows = material_input_rows(receipt)
        records = getattr(component_seed_registry, '_material_input_provenance', None)
        if records is None:
            records = {}
            component_seed_registry._material_input_provenance = records
        records[face_id] = receipt
    surface_diagnostics: dict[str, Any] = {}
    primary_output_origin = None
    primary_output_entry = None
    tensor_core = None
    from .regional_source_faces import retained_core, stage_reused_source_face
    retained = retained_core(
        geometry, face_id, _material_region_binding, mesh, boundary_registry,
        native_outer, protected_input_rows, chart_transform, holes=native_holes,
        constraints=native_constraints, pinned=native_pinned,
        order='quadratic' if _quadratic_material_count else order,
        declared=declared_junction_edges, mapped=_nurbs_tensor,
        recombine=recombine, size_field=size_field, owner_zones=_owner_size_zone_count,
        cancellation_check=cancellation_check, quality_options=quality_options)
    if _nurbs_tensor and retained is None:
        tensor_core = _try_parametric_tensor(
            geometry, face_id, native_outer, native_holes, native_constraints, native_pinned,
            chart_inverse, protected_input_rows, analytic_chart, quality_options,
            _material_region_binding, _interior_resolution_scale, surface_diagnostics,
            declared_junction_edges, order, recombine, size_field, _owner_size_zone_count,
            _nurbs_tensor_refusal, chains=mesh.nodes_of_edge if _nurbs_tensor == 'allowed' else None,
            check=cancellation_check, graded_cut=_graded_cut, ring_plan=_ring_plan,
            triangle_grid=_triangle_grid, registered_nodes=mesh.nodes)
        if tensor_core is None and _nurbs_tensor in ('required', 'mapped'):
            # Explicit quad-first never falls back to the native route.
            from .quad.public_integration import QuadPublicUnsupported
            raise QuadPublicUnsupported(
                'NURBS quad-first tensor route refused face %d: %s'
                % (face_id, surface_diagnostics.get('parametric_tensor_refusal')))
    if tensor_core is not None or retained is not None:
        core = tensor_core if retained is None else retained
        if quality_options is not None:
            policy = quality_options.quality_policy
            surface_options = SurfaceMeshOptions(
                recombine=recombine, order=order, target_size=chart_size, backend=native_backend,
                min_scaled_jacobian=policy.minimum_scaled_jacobian, max_aspect_ratio=policy.maximum_aspect_ratio,
                min_angle=policy.minimum_angle, max_angle=policy.maximum_angle, max_warpage=policy.maximum_warpage,
                max_element_growth=quality_options.max_element_growth, prefer_quality_policy=True,
                declared_junction=("plate_junction_alignment" in surface_diagnostics
                                   or "plate_junction_triangle_pairs" in surface_diagnostics),
                native_options=face_native_options)
        primary_output_origin = getattr(core, '_output_row_provenance', None)
        primary_output_entry = (primary_output_origin.source_by_row, primary_output_origin.source_to_row)
        if tensor_core is not None:
            boundary_count = len(native_outer) + sum(map(len, native_holes))
            surface_diagnostics['parametric_tensor'] = {
                'cells': int(core.triangle_active.sum() if _triangle_grid else core.quad_active.sum()),
                'nodes': int(core.num_nodes),
                'boundary_nodes': boundary_count, 'interior_nodes': int(core.num_nodes) - boundary_count,
                'insertion_accounting': {'cuts': 0, 'staged_nodes': 0, 'admitted_nodes': 0,
                                         'touched_cells': 0, 'work': 0, 'retained_insertions': 0}}
    elif _plate_all_quad:
        from ._planar_imprint import subdivide_plate

        coarse_diagnostics = {}
        seed = mesh_planar_surface(
            native_outer[::2], [row[::2] for row in native_holes],
            target_size=chart_size, recombine=True, order="linear",
            backend=native_backend, owner=geometry.handle("face", face_id),
            cancellation_check=cancellation_check, diagnostics=coarse_diagnostics,
            native_options=face_native_options, _boundary_is_seeded=True,
            _grade_imprint=True, _polish_quality_candidates=True,
            _imprint_field=size_field, _metric_to_physical=metric_to_physical)
        core = subdivide_plate(seed, chart_loops, quadratic, cancellation_check)
        surface_diagnostics.update(
            requested_backend=native_backend, selected_backend=coarse_diagnostics["selected_backend"],
            actual_backend=coarse_diagnostics["actual_backend"],
            fallback_reason=coarse_diagnostics.get("fallback_reason"),
            plate_subdivision={"quads": len(core.quad_connectivity), "seed": coarse_diagnostics})
    elif quality_options is None:
        core = mesh_planar_surface(
            native_outer,
            native_holes,
            constraints=native_constraints,
            interior_points=native_pinned,
            target_size=chart_size,
            recombine=recombine,
            order=order,
            backend=native_backend,
            owner=geometry.handle("face", face_id),
            cancellation_check=cancellation_check,
            diagnostics=surface_diagnostics,
            native_options=(
                None
                if cylindrical_chart is not None
                and native_options.metric_mode == "isotropic_spatial"
                else face_native_options
            ),
            _metric_model_uuid=metric_model_uuid,
            _metric_geometry_revision=metric_geometry_revision,
            _metric_to_physical=metric_to_physical,
            _coordinate_batch_size=8 if analytic_chart is not None else 1,
            _metric_jacobian=physical_jacobian,
            _automatically_seeded_shared_segments=automatically_seeded_shared_segments,
            _component_seed_registry=component_seed_registry,
            _supplemental_metric_field=supplemental_metric_field,
            _preserve_spatial_refinement=(cylindrical_chart is not None or analytic_chart is not None),
            _polish_quality_candidates=planar_support is not None,
            _grade_imprint=bool(_plate_loops),
            _imprint_field=size_field if _plate_loops else None,
            _boundary_is_seeded=bool(_plate_loops) or seeded_general_chart or joint_rows is not None,
            _protected_node_ids=protected_input_rows,
            _respect_growth_limit=_respect_growth_limit,
            _mandatory_only_frontal_seed=initial_owner_seed_clearance,
            _protect_generated_seed_disks=((_interior_resolution_scale < 1.
                or initial_owner_seed_clearance)
                and _material_region_binding is not None
                and _material_region_binding.requires_curvilinear),
            _cartesian_rectangle_candidate=(
                type(geometry) is GeometryModel and type(face.surface) is Plane
                and face.parameterization is None
                and not quadratic and type(size_field) is SizeField and size_field.is_uniform
                and not _plate_loops and not face.holes and not chart_constraints and not len(chart_pinned)
                and all(type(geometry.edges[item.edge].curve) is Straight for item in face.loop)
                and type(face_native_options) is NativeMeshingOptions
                and (native_backend is None or type(native_backend) is str)
            ),
            options=(
                SurfaceMeshOptions(
                    target_size=chart_size, recombine=recombine, order=order,
                    backend=native_backend, native_options=face_native_options,
                    prefer_quality_policy=True,
                )
                if cylindrical_chart is not None
                and native_options.metric_mode == "isotropic_spatial"
                else None
            ),
        )
        if _material_region_binding is not None:
            primary_output_origin = getattr(core, '_output_row_provenance', None)
            if primary_output_origin is not None:
                primary_output_entry = (primary_output_origin.source_by_row,
                                        primary_output_origin.source_to_row)
    else:
        quality_policy = quality_options.quality_policy
        face_edge_ids = {
            int(item.edge)
            for boundary in (face.loop, *getattr(face, "holes", ()))
            for item in boundary
        }
        outer_edge_ids = {int(item.edge) for item in face.loop}
        if _material_region_binding is not None:
            region = _material_region_binding.region
            face_edge_ids = {int(path.source_edge) for paths in region.boundaries for path in paths}
            face_edge_ids.update(int(path.source_edge) for path in region.interior_constraints)
            outer_edge_ids = {int(path.source_edge) for path in region.boundaries[0]}
        declared_edge_ids = {int(edge_id) for edge_id in declared_junction_edges}
        has_declared_junction = bool(
            face_edge_ids.intersection(declared_edge_ids)
        )
        has_unconstrained_outer_boundary = bool(
            outer_edge_ids.difference(declared_edge_ids)
        )
        evaluate_outer_alignment = (
            not has_declared_junction
            or (
                evaluate_declared_junction_alignment
                and has_unconstrained_outer_boundary
            )
        )
        evaluate_hole_alignment = not has_declared_junction
        surface_options = SurfaceMeshOptions(
            recombine=recombine,
            order=order,
            target_size=chart_size,
            backend=native_backend,
            min_scaled_jacobian=quality_policy.minimum_scaled_jacobian,
            max_aspect_ratio=quality_policy.maximum_aspect_ratio,
            min_angle=quality_policy.minimum_angle,
            max_angle=quality_policy.maximum_angle,
            max_warpage=quality_policy.maximum_warpage,
            max_element_growth=quality_options.max_element_growth,
            prefer_quality_policy=True,
            declared_junction=has_declared_junction,
            native_options=face_native_options,
        )
        core = mesh_planar_surface(
            native_outer,
            native_holes,
            constraints=native_constraints,
            interior_points=native_pinned,
            options=surface_options,
            owner=geometry.handle("face", face_id),
            cancellation_check=cancellation_check,
            diagnostics=surface_diagnostics,
            _evaluate_boundary_alignment=evaluate_outer_alignment,
            _evaluate_hole_alignment=evaluate_hole_alignment,
            _refine_boundary_transition=refine_declared_junction_transition,
            _metric_model_uuid=metric_model_uuid,
            _metric_geometry_revision=metric_geometry_revision,
            _metric_to_physical=metric_to_physical,
            _coordinate_batch_size=8 if analytic_chart is not None else 1,
            _metric_jacobian=physical_jacobian,
            _automatically_seeded_shared_segments=automatically_seeded_shared_segments,
            _component_seed_registry=component_seed_registry,
            _supplemental_metric_field=supplemental_metric_field,
            _preserve_spatial_refinement=(cylindrical_chart is not None or analytic_chart is not None),
            _polish_quality_candidates=planar_support is not None,
            _boundary_is_seeded=seeded_general_chart or joint_rows is not None,
            _protected_node_ids=protected_input_rows,
            _respect_growth_limit=_respect_growth_limit,
            _mandatory_only_frontal_seed=initial_owner_seed_clearance,
            _protect_generated_seed_disks=((_interior_resolution_scale < 1.
                or initial_owner_seed_clearance)
                and _material_region_binding is not None
                and _material_region_binding.requires_curvilinear),
        )
        if _material_region_binding is not None:
            primary_output_origin = getattr(core, '_output_row_provenance', None)
            if primary_output_origin is not None:
                primary_output_entry = (primary_output_origin.source_by_row,
                                        primary_output_origin.source_to_row)
        parameter_fallback = (
            planar_support is not None
            and not np.allclose(chart_transform, np.eye(2), rtol=1.0e-12, atol=1.0e-14)
            and not surface_diagnostics.get("quality_policy", {}).get(
                "accepted", True
            )
        )
        if parameter_fallback and _material_region_binding is not None:
            raise MeshError('material Plane parameter fallback has no output provenance')
        # The fallback applies the physical target size to (u, v). It may not
        # add boundary stations: edge seeding is authoritative and the
        # splittable keys name the registered ones. Keep the physical
        # candidate instead.
        if parameter_fallback and not _would_add_boundary_stations(
            tuple(np.asarray(loop.uv, dtype=float) for loop in loops),
            surface_options.target_size,
        ):
            parameter_diagnostics: dict[str, Any] = {}
            parameter_core = mesh_planar_surface(
                np.asarray(outer.uv, dtype=float),
                tuple(np.asarray(loop.uv, dtype=float) for loop in holes),
                options=surface_options,
                owner=geometry.handle("face", face_id),
                cancellation_check=cancellation_check,
                diagnostics=parameter_diagnostics,
                _evaluate_boundary_alignment=evaluate_outer_alignment,
                _evaluate_hole_alignment=evaluate_hole_alignment,
                _refine_boundary_transition=refine_declared_junction_transition,
                _metric_model_uuid=metric_model_uuid,
                _metric_geometry_revision=metric_geometry_revision,
                _metric_to_physical=lambda parameter_points: (
                    metric_origin[None, :]
                    + np.asarray(parameter_points, dtype=np.float64)[:, 0, None] * metric_u[None, :]
                    + np.asarray(parameter_points, dtype=np.float64)[:, 1, None] * metric_v[None, :]
                ),
                _metric_jacobian=np.column_stack((metric_u, metric_v)),
                _automatically_seeded_shared_segments=automatically_seeded_shared_segments,
                _component_seed_registry=component_seed_registry,
                _supplemental_metric_field=supplemental_metric_field,
                _respect_growth_limit=_respect_growth_limit,
            )
            # The parameter chart may scale/shear lengths and angles. Its
            # apparent quality cannot replace a physically better candidate.
            from .surface_mesh import _quality_threshold_report, _quality_not_worse
            uv = parameter_core.node_coordinates[:, :2]
            physical_core = MeshCore(
                metric_origin[None, :] + uv[:, 0, None]*metric_u[None, :]
                + uv[:, 1, None]*metric_v[None, :],
                parameter_core.triangle_connectivity,
                parameter_core.quad_connectivity,
                node_active=parameter_core.node_active,
                triangle_active=parameter_core.triangle_active,
                quad_active=parameter_core.quad_active,
            )
            physical_policy = _quality_threshold_report(evaluate_quality(physical_core), surface_options)
            parameter_diagnostics["physical_quality_policy"] = physical_policy
            if (parameter_diagnostics.get("quality_policy", {}).get("accepted", False)
                    and _quality_not_worse(physical_policy, surface_diagnostics["quality_policy"])
                    and _boundary_is_registered(
                        parameter_core,
                        sum(len(loop.node_ids) for loop in loops),
                        (record["local_node_id"] for record in
                         parameter_diagnostics.get("native_v2", {}).get("shared_nodes", ())),
                    )):
                parameter_diagnostics["chart_fallback"] = {
                    "from": "physical_metric",
                    "to": "parameter",
                    "reason": "physical metric candidate missed explicit policy",
                }
                core = parameter_core
                surface_diagnostics = parameter_diagnostics
                chart_inverse = np.eye(2, dtype=float)
                chart_loops = tuple(
                    np.asarray(loop.uv, dtype=float) for loop in loops
                )
        if has_declared_junction:
            alignment_scope = {
                "outer_boundary": (
                    "evaluated"
                    if evaluate_outer_alignment
                    else "skipped_declared_junction_only_boundary"
                ),
                "hole_boundary": "skipped_declared_junction_interface",
            }
            surface_diagnostics["declared_junction_alignment_scope"] = (
                alignment_scope
            )
            complex_geometry = surface_diagnostics.setdefault(
                "complex_geometry", {}
            )
            complex_geometry["alignment_scope"] = alignment_scope
            if not evaluate_outer_alignment:
                complex_geometry["alignment_evaluation"] = (
                    "skipped_declared_junction_only_boundary"
                )
                surface_diagnostics["boundary_collar_skip_reason"] = (
                    "declared_junction_only_boundary"
                )
    surface_diagnostics.setdefault("phase_seconds", {})[
        "boundary_registration"
    ] = boundary_seconds
    if cylindrical_chart is not None:
        diagnostic_key = ("cylindrical_frontal_delaunay"
            if native_options.point_placement == "frontal_delaunay" else "cylindrical_material_chart")
        surface_diagnostics[diagnostic_key] = {
            "chart": ("owner_certified_sector_physical_lengths"
                      if _cylindrical_binding.certification_kind == "full_period_sector_atlas"
                      else "owner_certified_patch_physical_lengths"),
            "circumferential_length": cylindrical_chart.circumferential_length,
            "axial_length": cylindrical_chart.axial_length,
            "protected_seeds": "existing_global_edge_registry",
            "periodic_topology": ("connected_owner_sector_faces"
                                  if _cylindrical_binding.certification_kind == "full_period_sector_atlas"
                                  else "nonperiodic_owner_patch"),
            "owner_contract": _cylindrical_binding.certification_kind,
        }
    _check_cancellation(cancellation_check, f"native face {face_id} lifting start")
    require_analytic_choice()
    if cylindrical_chart is not None:
        _cylindrical_binding.validate()
    region_core_to_global = None
    if _material_region_binding is not None:
        receipt.validate(cancellation_check)
        output_origin = getattr(core, '_output_row_provenance', None)
        if (output_origin is None or output_origin is not primary_output_origin
                or (output_origin.source_by_row, output_origin.source_to_row)
                != primary_output_entry):
            raise MeshError('material primary output has no protected row provenance')
        region_core_to_global = output_origin.validate(core)
    if analytic_chart is not None:
        from .surface_mesh import SurfaceMeshOptions as AnalyticQualityOptions
        settings = (AnalyticQualityOptions.for_admission() if quality_options is None else surface_options)
        registered = np.asarray([mesh.nodes[node] for loop in loops for node in loop.node_ids])
        registered_rows = None
        if _material_region_binding is not None:
            registered_rows = {row: mesh.nodes[node] for row, node in region_core_to_global.items()}
            _material_region_binding.validate_constraints(core, mesh, boundary_registry, region_core_to_global)
        surface_diagnostics['analytic_physical_quality'] = analytic_chart.certify_core(
            core, settings,
            registered if _material_region_binding is None else np.empty((0, 3)),
            registered_rows=registered_rows)
        if _material_region_binding is not None:
            region_settings = getattr(component_seed_registry, '_material_region_quality_settings', {})
            region_settings[face_id] = settings
            component_seed_registry._material_region_quality_settings = region_settings
    lifting_started = perf_counter()
    assert_valid_mesh(core)

    input_uv = np.vstack(chart_loops)
    coordinates = np.asarray(core.node_coordinates, dtype=float)
    region_coordinates = (None if _material_region_binding is None else
                          analytic_chart.evaluate(coordinates[:, :2]))
    if retained is not None:
        # The chart row ledger and the source-cell proof use the original UV.
        # A round-trip through a numerical metric transform may round a corner.
        scale = float(np.linalg.norm(np.ptp(region_coordinates, axis=0)))
        residual = geometry.tolerance.effective_surface_residual(scale)
        if np.any(np.linalg.norm(region_coordinates - retained._retained_source_xyz, axis=1) > residual):
            raise MeshError('retained source coordinates differ from current surface evaluation')
        region_coordinates = retained._retained_source_xyz
    if _material_region_binding is None and (len(coordinates) < len(input_uv) or not np.allclose(
        coordinates[: len(input_uv), :2], input_uv, rtol=0.0, atol=2.0e-14
    )):
        raise MeshError(
            f"native face {face_id} changed its registered boundary ordering; "
            "conformal identity cannot be guaranteed"
        )

    core_to_global: dict[int, int] = {}
    offset = 0
    if _material_region_binding is None:
        for loop in loops:
            for local, node_id in enumerate(loop.node_ids):
                core_to_global[offset + local] = int(node_id)
            offset += len(loop.node_ids)
    else:
        core_to_global.update(region_core_to_global)

    if joint_rows is not None:
        origin = getattr(core, "_output_row_provenance", None)
        if origin is None:
            raise MeshError(f"native face {face_id} lost its protected interior joint stations")
        emitted = origin.validate(core)
        if set(emitted.values()) != set(joint_rows.values()):
            raise MeshError(f"native face {face_id} omitted a protected interior joint station")
        if any(emitted.get(row) != node for row, node in core_to_global.items()):
            raise MeshError(f"native face {face_id} changed a boundary station identity")
        core_to_global.update(emitted)

    if quadratic:
        edge_midsides = _core_edge_midsides(core)
        offset = 0
        for loop in loops:
            count = len(loop.node_ids)
            for local, node_id in enumerate(loop.midside_ids):
                key = tuple(sorted((offset + local, offset + (local + 1) % count)))
                core_mid = edge_midsides.get(key)
                if core_mid is None:
                    raise MeshError(
                        f"native face {face_id} lost a quadratic boundary segment"
                    )
                previous = core_to_global.setdefault(core_mid, int(node_id))
                if previous != int(node_id):
                    raise MeshError(
                        f"native face {face_id} produced conflicting midside identity"
                    )
            offset += count
        if joint_rows is not None:
            row_by_node = {node: row for row, node in emitted.items()}
            for edge in interior_edges:
                chain = mesh.nodes_of_edge[edge]
                for i in range(0, len(chain) - 2, 2):
                    a, mid, b = chain[i:i+3]
                    side = tuple(sorted((row_by_node[a], row_by_node[b])))
                    local_mid = edge_midsides.get(side)
                    if local_mid is None or core_to_global.setdefault(local_mid, mid) != mid:
                        raise MeshError(f"face {face_id} lost quadratic joint edge {edge} midside {mid}")

    for record in surface_diagnostics.get("native_v2", {}).get("shared_nodes", ()):
        core_node = int(record["local_node_id"])
        node_id = int(record["node_id"])
        edge_id = int(record["edge_id"])
        if core_node in core_to_global or not 0 <= core_node < len(coordinates):
            raise MeshError(
                "native-v2 shared-node receipt conflicts with boundary topology: "
                f"face={face_id}, local_node={core_node}, node_count={len(coordinates)}, "
                f"protected_row={core_node in core_to_global}, edge={edge_id}, "
                f"route={surface_diagnostics.get('native_v2', {}).get('selected_route')}"
            )
        u, v = (
            float(value)
            for value in (coordinates[core_node, :2] @ chart_inverse)
        )
        candidate = (region_coordinates[core_node]
                     if _material_region_binding is not None else
                     np.asarray(geometry.face_point(face_id, u, v), dtype=float))
        tolerance = geometry.tolerance.effective_length(geometry.edge_length(edge_id))
        if cylindrical_chart is not None or _material_region_binding is not None:
            from fractions import Fraction

            numerator, denominator = record["station"]
            if not isinstance(numerator, int) or not isinstance(denominator, int) or denominator <= 0:
                raise MeshError("cylindrical split requires an exact native edge station")
            parameter = float(Fraction(numerator, denominator))
            if not 0. < parameter < 1.:
                raise MeshError("cylindrical split station must be strictly inside its source edge")
            if _material_region_binding is not None and _material_region_binding.requires_curvilinear:
                _owner_uv, edge_point = _material_region_binding.curvilinear_station(
                    edge_id, Fraction(numerator, denominator), cancellation_check)
            else:
                edge_point = geometry.sample_edge(edge_id, np.asarray([parameter]))[0]
            distance = float(np.linalg.norm(candidate - edge_point))
        else:
            edge_point, parameter, distance = geometry.closest_edge_point(edge_id, candidate)
        if distance > tolerance:
            raise MeshError("native-v2 shared split left its topology-owned edge")
        exact_point = np.asarray(edge_point, dtype=float)
        previous_point = mesh.nodes.get(node_id)
        if (previous_point is not None and _material_region_binding is not None
                and _material_region_binding.requires_curvilinear
                and not np.array_equal(previous_point, exact_point)):
            raise MeshError('NURBS shared station changed its owner literal target')
        if previous_point is not None and not np.allclose(
            previous_point, exact_point, rtol=0.0, atol=tolerance
        ):
            raise MeshError("component seed registry reused a node at another point")
        mesh.nodes[node_id] = exact_point
        sequence = mesh.nodes_of_edge[edge_id]
        if node_id not in sequence:
            material_neighbour = any(
                other in getattr(component_seed_registry, '_material_region_representatives', {})
                for other in geometry.faces_using_edge(edge_id))
            if cylindrical_chart is not None or analytic_chart is not None or material_neighbour:
                from ._shared_triangle_split import propagate_triangle_split

                stations = {
                    int(entry.node_id): float(entry.key.parameter)
                    for entry in boundary_registry.entries(edge_id)
                    if entry.node_id is not None
                }
                ordered = sorted(sequence, key=stations.__getitem__)
                brackets = tuple(
                    (a, b) for a, b in zip(ordered, ordered[1:])
                    if stations[a] < parameter < stations[b]
                )
                if len(brackets) != 1:
                    raise MeshError("shared station has no unique registered source-edge interval")
                cache = getattr(component_seed_registry, "_published_triangle_incidence", None)
                if cache is None:
                    cache = {}
                    component_seed_registry._published_triangle_incidence = cache
                propagate_triangle_split(
                    mesh,
                    {getattr(component_seed_registry, '_material_region_representatives', {}).get(other, other)
                     for other in geometry.faces_using_edge(edge_id)
                     if other not in (_material_region_binding.face_ids
                                      if _material_region_binding is not None else (face_id,))},
                    brackets[0], node_id, cache=cache,
                )
                stations[node_id] = parameter
                sequence.append(node_id)
                sequence.sort(key=stations.__getitem__)
            else:
                sequence.append(node_id)
                sequence.sort(
                    key=lambda value: geometry.closest_edge_point(
                        edge_id, mesh.nodes[value]
                    )[1]
                )
        boundary_registry.register(
            edge_id,
            float(parameter),
            exact_point,
            node_id=node_id,
            owner=geometry.handle("edge", edge_id),
        )
        core_to_global[core_node] = node_id

    next_node = _next_identifier(mesh.nodes)
    reserved_node_ids = set(component_seed_registry.assigned_node_ids)
    for core_node in range(len(coordinates)):
        if core_node in core_to_global:
            continue
        u, v = (
            float(value)
            for value in (coordinates[core_node, :2] @ chart_inverse)
        )
        point = (region_coordinates[core_node]
                 if _material_region_binding is not None else
                 np.asarray(geometry.face_point(face_id, u, v), dtype=float))
        if point.shape != (3,) or not np.all(np.isfinite(point)):
            raise MeshError(f"face {face_id} surface evaluation returned an invalid point")
        while next_node in reserved_node_ids or next_node in mesh.nodes:
            next_node += 1
        core_to_global[core_node] = next_node
        mesh.nodes[next_node] = point
        next_node += 1

    _publish_native_face_elements(mesh, face_id, core, core_to_global)
    if quadratic and joint_rows is not None:
        # Source-curve midsides can leave the chart chord. Re-certify the
        # actual 3D maps after replacing local midsides with registry nodes.
        for family, shells in (("Q8", mesh.quads), ("T6", mesh.tris)):
            elements = {e: shells[e] for e in mesh.elements_of_face[face_id] if e in shells}
            if elements:
                _validate_promoted_element_family(mesh.nodes, elements, family)
    if _nurbs_tensor == 'mapped':
        grid = core._parametric_tensor_grid
        mesh.grid_of_face[face_id] = np.asarray(
            [core_to_global[int(row)] for row in grid.flat], dtype=np.int64).reshape(grid.shape)
    if _material_region_binding is not None:
        uv = coordinates[:, :2] @ chart_inverse if retained is None else retained._retained_source_uv
        _material_region_binding.record_curvilinear_rows(uv, core_to_global)
        if not _quadratic_material_count:
            _material_region_binding.certify_curvilinear_published(
                mesh, boundary_registry, _passive_signal() if cancellation_check is None else cancellation_check)
        # A shared quadratic component must finish every corner topology
        # before replacing any common chain with half intervals.
        if retained is not None:
            stage_reused_source_face(_material_region_binding, face_id, core, core_to_global, mesh)
    if _material_region_binding is not None:
        _material_region_binding.validate(cancellation_check)
        region = _material_region_binding.region
        surface_diagnostics['material_region'] = {
            'source_faces': sorted(_material_region_binding.face_ids),
            'authored_face': _material_region_binding.authored_face,
            'cancelled_seams': [handle.id for handle in region.cancelled_seams],
            'interior_constraint_edges': [path.source_edge for path in region.interior_constraints],
            'retained_vertices': [handle.id for handle in region.retained_vertices],
            'pinned_stations': len(region_pinned_ids),
        }
    if deferred_recombine:
        from ._cylindrical_recombine import mark_staged

        mark_staged(component_seed_registry, face_id, mesh, surface_diagnostics)
    if cylindrical_chart is not None and not deferred_recombine:
        from ._shared_triangle_split import repair_completed_cylindrical_neighbours

        repair_reports = repair_completed_cylindrical_neighbours(
            mesh,
            geometry,
            _cylindrical_binding,
            component_seed_registry,
            cancellation_check=cancellation_check,
        )
        if repair_reports:
            surface_diagnostics["cylindrical_shared_boundary_repair"] = repair_reports
    surface_diagnostics.setdefault("phase_seconds", {})[
        "surface_lifting_and_publication"
    ] = perf_counter() - lifting_started
    return surface_diagnostics


def _audit_geometry(
    geometry: GeometryModel,
    mode: CertificationMode,
    *,
    change_set: Any | None,
    policy: Any | None,
) -> tuple[Any | None, bool]:
    if mode is CertificationMode.NONE:
        return None, False
    if mode is CertificationMode.INTERACTIVE:
        if change_set is None:
            return None, False
        return geometry.audit_changed_region(change_set, policy=policy), False

    report = geometry.strict_audit(policy=policy)
    if (getattr(report, "revision", None) != geometry.revision
            or str(getattr(report, "model_id", None)) != str(geometry.model_id)
            or getattr(report, "scope", None) != "full_model"):
        raise MeshError("strict certification requires a current source audit")
    certifiable = bool(getattr(report, "certifiable", False))
    for name in ("ok", "passed", "valid"):
        value = getattr(report, name, None)
        if value is not None and not bool(value):
            raise MeshError(f"strict geometry certification failed: {report}")
    issues = getattr(report, "issues", ())
    if issues:
        raise MeshError(f"strict geometry certification found {len(issues)} issue(s)")
    if not certifiable:
        raise MeshError("strict geometry audit returned a non-certifiable report")
    return report, True


# ---------------------------------------------------------------------------
# Quad-first execution: front -> count -> TinyAD -> atomic publish.
#
# An explicit, in-scope ``quad_options`` must NOT silently fall back to the
# legacy body.  The worker chain below exercises the Q3 front step, the Q4
# integer min-cost-flow count worker, and the Q5 TinyAD patch optimizer, then
# atomically publishes a ``HybridMeshResult``.  The ``None`` dispatch sentinel
# still runs the legacy body byte-identically, so this helper is only reached
# for a validated explicit request.
# ---------------------------------------------------------------------------

def _quad_first_seed(
    geometry: GeometryModel,
    face_id: int,
) -> tuple[
    QuadMeshState, tuple[int, int], dict[int, np.ndarray], dict[int, int]
]:
    """Build the Q3 seed plus exact geometry-to-mesh corner associations."""
    if face_id not in geometry.faces:
        raise MeshError(f"no face {face_id}")
    face = geometry.faces[face_id]
    if len(face.corners) != 4 or len(face.loop) != 4 or getattr(face, "holes", ()):
        raise QuadPublicUnsupported(
            "quad-first public route currently requires one untrimmed four-corner face"
        )

    corners: list[np.ndarray] = []
    corner_vertex_ids: list[int] = []
    for corner_index in face.corners:
        use = face.loop[int(corner_index)]
        edge = geometry.edges[int(use.edge)]
        vertex_id = int(edge.start if use.forward else edge.end)
        corner_vertex_ids.append(vertex_id)
        corners.append(np.asarray(geometry.vertices[vertex_id].position, dtype=float))
    p0, p1, p2, p3 = corners

    x_axis = p1 - p0
    x_len = float(np.linalg.norm(x_axis))
    normal = np.cross(p1 - p0, p3 - p0)
    normal_len = float(np.linalg.norm(normal))
    if x_len <= 1.0e-14 or normal_len <= 1.0e-14:
        raise QuadPublicUnsupported("quad-first face has a degenerate planar frame")
    x_hat = x_axis / x_len
    normal_hat = normal / normal_len
    y_hat = np.cross(normal_hat, x_hat)
    scale = max(float(np.linalg.norm(point - p0)) for point in corners) or 1.0
    if max(abs(float((point - p0) @ normal_hat)) for point in corners) > max(1.0e-10, 1.0e-9 * scale):
        raise QuadPublicUnsupported("quad-first public route currently requires a planar face")

    # Q3's canonical node numbering is (BL, BR, TL, TR), while the face loop
    # is cyclic (BL, BR, TR, TL).  Preserve exact topology with this mapping.
    published = (p0, p1, p3, p2)
    nodes = {
        node: (
            float((point - p0) @ x_hat),
            float((point - p0) @ y_hat),
        )
        for node, point in enumerate(published)
    }
    state = QuadMeshState(
        nodes=nodes,
        cells={0: (0, 1, 2), 1: (1, 2, 3)},
        initial_front=((0, 1), (0, 2), (1, 3), (2, 3)),
    )
    published_vertex_ids = (
        corner_vertex_ids[0],
        corner_vertex_ids[1],
        corner_vertex_ids[3],
        corner_vertex_ids[2],
    )
    return (
        state,
        (0, 1),
        {
            node: np.array(point, dtype=float, copy=True)
            for node, point in enumerate(published)
        },
        {vertex_id: node for node, vertex_id in enumerate(published_vertex_ids)},
    )


def _quad_first_normalize_face_ids(
    value: Any,
) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)):
        value = (value,)
    if not isinstance(value, Iterable) or isinstance(value, Mapping):
        value = (value,)
    values = tuple(dict.fromkeys(int(item) for item in value))
    if not values:
        return None
    return tuple(sorted(values))


def _scoped_planar_boundary_beam_edges(
    geometry: Any,
    beam_edges: Sequence[int],
    quad_result: "HybridMeshResult",
    refinements: Sequence[Any],
) -> tuple[int, ...]:
    """Curved beam edges that the straight-sided B3 chord contract admits.

    Scope (everything else keeps the generic curved-beam refusal): an ``Arc``
    source edge that is a source-boundary edge of at least one quad-first
    face, every owning quad-first face is a planar chart, the shell published
    a complete quadratic station chain for it, and the size field is uniform.
    The solver's B3 is straight-sided, so such a beam is discretized into
    straight B3 segments whose midside is the chord midpoint of the beam
    end nodes, while the shell Q8/T6 boundary midside stays on the source arc.
    """
    if tuple(refinements):
        return ()
    mesh = quad_result.mesh
    family_by_face = dict(mesh.hybrid_diagnostics.get("geometry_family_by_face", {}))
    quad_faces = {int(face) for face in mesh.elements_of_face}
    scoped: list[int] = []
    for edge_id in beam_edges:
        edge_id = int(edge_id)
        curve = geometry.edges[edge_id].curve
        if isinstance(curve, Straight) or not isinstance(curve, Arc):
            continue
        chain = mesh.nodes_of_edge.get(edge_id)
        if chain is None or len(chain) < 3 or len(chain) % 2 == 0:
            continue
        owners = [int(face) for face in geometry.faces_using_edge(edge_id) if int(face) in quad_faces]
        if not owners or any(family_by_face.get(face, family_by_face.get(str(face))) != "planar"
                             for face in owners):
            continue
        scoped.append(edge_id)
    return tuple(sorted(scoped))


def _promote_linear_beam_result_to_b3(
    legacy_result: "HybridMeshResult",
    scoped_edges: frozenset[int],
    quad_mesh: Mesh,
) -> "HybridMeshResult":
    """Re-express a linear beam pass as straight-sided B3 elements.

    Every beam element ``(a, b)`` becomes ``(a, m, b)`` with ``m`` a new node
    at the chord midpoint of the (offset) end nodes; the axis chain of each
    beam edge is interleaved with the chord midpoints of its axis stations.
    An unoffset scoped edge also publishes the interleaved chain as its
    ``offset_nodes_of_edge`` so the beam keeps nodes distinct from the shell
    arc midsides; connectivity then couples each chord midside to the shell
    midside with the geometric chord-arc difference as eccentricity.  Pure:
    the supplied result is not modified.
    """
    # Shallow copy: immutable reports and metadata (diagnostic mapping proxies
    # cannot be deep-copied) are shared unchanged.  Only the containers this
    # function adds to or replaces entries of are copied explicitly; node
    # coordinates are never mutated, so the arrays themselves may be shared.
    mesh = shallow_copy(legacy_result.mesh)
    if mesh.is_quadratic:
        raise MeshError("linear beam pass unexpectedly produced a quadratic mesh")
    mesh.nodes = dict(mesh.nodes)
    mesh.nodes_of_edge = dict(mesh.nodes_of_edge)
    mesh.offset_nodes_of_edge = dict(mesh.offset_nodes_of_edge)
    mesh.beams = dict(mesh.beams)
    next_node = max((int(node) for node in mesh.nodes), default=0) + 1

    def _chord_midside(first: int, second: int) -> int:
        nonlocal next_node
        node_id = next_node
        next_node += 1
        mesh.nodes[node_id] = 0.5 * (
            np.asarray(mesh.nodes[first], dtype=float) + np.asarray(mesh.nodes[second], dtype=float)
        )
        return node_id

    def _interleave(sequence: Sequence[int]) -> list[int]:
        result = [int(sequence[0])]
        for first, second in zip(sequence, sequence[1:]):
            result.extend((_chord_midside(int(first), int(second)), int(second)))
        return result

    beam_edges = sorted(int(edge) for edge in mesh.elements_of_edge)
    new_beams: dict[int, tuple[int, ...]] = {}
    for edge_id in beam_edges:
        elements = [int(element) for element in mesh.elements_of_edge[edge_id]]
        axis = mesh.nodes_of_edge.get(edge_id)
        offset_chain = mesh.offset_nodes_of_edge.get(edge_id)
        sequence = offset_chain or axis
        if axis is None or len(elements) != len(sequence) - 1:
            raise MeshError(f"linear beam edge {edge_id} has an inconsistent station chain")
        if edge_id in scoped_edges:
            # No station is moved or adopted: the shell's canonical chain and
            # the beam axis chain must already carry the same stations.  Any
            # mismatch is a typed refusal (the merge repeats the geometric
            # station check), never a silent relocation.
            shell_chain = quad_mesh.nodes_of_edge.get(edge_id)
            if shell_chain is None or len(shell_chain) != 2 * len(axis) - 1:
                raise MeshError(
                    f"edge {edge_id} shell station chain does not match its beam divisions"
                )
        if offset_chain:
            new_axis = _interleave(axis)
            new_offset = _interleave(offset_chain)
        else:
            new_axis = _interleave(axis)
            new_offset = list(new_axis) if edge_id in scoped_edges else None
        for index, element in enumerate(elements):
            first, middle, second = new_offset[2 * index: 2 * index + 3] if new_offset else new_axis[2 * index: 2 * index + 3]
            if (first, second) != tuple(int(node) for node in mesh.beams[element]):
                raise MeshError(f"linear beam element {element} does not follow its edge chain")
            new_beams[element] = (first, middle, second)
        mesh.nodes_of_edge[edge_id] = new_axis
        if new_offset is not None:
            mesh.offset_nodes_of_edge[edge_id] = new_offset
    mesh.beams.update(new_beams)
    mesh.order = "quadratic"
    return replace(legacy_result, mesh=mesh)


def _validate_linear_boundary_beam_ownership(
    geometry: Any, mesh: Mesh, quad_faces: frozenset[int],
    cancellation_check: Any = None,
) -> None:
    """Verify B2 coverage against source-owned shell boundary segments.

    Station matching alone proves node identity, but cannot prove that the
    shell cells actually consume every segment of the published chain. Build
    each incident face's topological boundary once; coordinates never identify
    owners or weld nodes. Offset chains retain their separate beam identities.
    """
    from collections import Counter

    shared = {
        int(edge): tuple(int(face) for face in geometry.faces_using_edge(int(edge))
                         if int(face) in quad_faces)
        for edge, elements in mesh.elements_of_edge.items()
        if any(int(element) in mesh.beams for element in elements)
    }
    shared = {edge: faces for edge, faces in shared.items() if faces}
    if not shared:
        return
    boundaries = {}
    for face in sorted({face for faces in shared.values() for face in faces}):
        _check_cancellation(cancellation_check, "quad-first:boundary-beam-validation")
        segments = Counter()
        for index, element in enumerate(mesh.elements_of_face[face]):
            if index % 256 == 0:
                _check_cancellation(cancellation_check, "quad-first:boundary-beam-validation")
            body = mesh.quads.get(element)
            if body is None:
                body = mesh.tris[element]
            for first, second in zip(body, (*body[1:], body[0])):
                segments[frozenset((int(first), int(second)))] += 1
        boundaries[face] = {segment for segment, count in segments.items() if count == 1}
    owners = {}
    for edge, faces in shared.items():
        _check_cancellation(cancellation_check, "quad-first:boundary-beam-validation")
        axis = mesh.nodes_of_edge[edge]
        chain = mesh.offset_nodes_of_edge.get(edge) or axis
        elements = mesh.elements_of_edge[edge]
        if len(chain) != len(axis) or len(elements) != len(axis) - 1:
            raise MeshError(f"edge {edge} has incomplete linear boundary beam coverage")
        for position, element in enumerate(elements):
            if position % 256 == 0:
                _check_cancellation(cancellation_check, "quad-first:boundary-beam-validation")
            element = int(element)
            if element in owners:
                raise MeshError(f"beam element {element} has multiple source-edge owners")
            owners[element] = edge
            if tuple(mesh.beams.get(element, ())) != tuple(chain[position:position + 2]):
                raise MeshError(f"edge {edge} beam connectivity disagrees with its station chain")
            segment = frozenset(map(int, axis[position:position + 2]))
            if len(segment) != 2 or any(segment not in boundaries[face] for face in faces):
                raise MeshError(f"edge {edge} beam segment is not an incident shell boundary")


def _rebuild_member_groups(geometry, mesh):
    # The merged beam IDs/nodes have a new namespace. Rebuild member groups
    # from authoritative source edge uses, not the pre-merge numeric IDs.
    for member_id, member in geometry.members.items():
        member_elements: list[int] = []
        member_nodes: list[int] = []
        for use_id in member.edge_use_ids:
            use = geometry.member_edge_uses[use_id]
            edge_id = int(use.edge_id)
            elements = list(mesh.elements_of_edge.get(edge_id, ()))
            nodes = list(mesh.offset_nodes_of_edge.get(edge_id)
                         or mesh.nodes_of_edge.get(edge_id, ()))
            if not elements:
                continue
            if int(use.orientation) < 0:
                elements.reverse()
                nodes.reverse()
            member_elements.extend(elements)
            member_nodes.extend(nodes)
        if member_elements:
            mesh.elements_of_member[int(member_id)] = list(dict.fromkeys(member_elements))
            mesh.nodes_of_member[int(member_id)] = list(dict.fromkeys(member_nodes))


def _stations_after_merge(report: Any, node_map: Mapping[int, int]) -> Any:
    """Copy one face's report with the shared stations of its frontal receipts in merged node numbers."""
    if isinstance(report, Mapping):
        return {
            name: [{**row, "node_id": int(node_map[int(row["node_id"])]), "numbering": "merged"} for row in item]
            if name == "shared_nodes" else _stations_after_merge(item, node_map)
            for name, item in report.items()
        }
    if type(report) in (list, tuple):
        return type(report)(_stations_after_merge(item, node_map) for item in report)
    return report


def _merge_quad_first_and_legacy(
    geometry: Any,
    *,
    quad_faces: frozenset[int],
    legacy_faces: frozenset[int],
    quad_result: "HybridMeshResult",
    legacy_result: "HybridMeshResult",
    curved_beam_edges: frozenset[int] = frozenset(),
    cancellation_check: Any = None,
) -> "HybridMeshResult":
    """Combine the quad-first and legacy neutral meshes on exact geometry IDs.

    The quad result owns the canonical node and element IDs; legacy nodes and
    shells are reindexed only when a legacy node ID collides with a quad one.
    Every association is matched on geometry identity: ``node_of_vertex``
    vertex IDs, ``nodes_of_edge`` edge IDs, ``elements_of_face`` face IDs.
    No coordinate welding is performed; disagreements raise.

    ``curved_beam_edges`` (scoped planar-boundary Arc beams, see
    :func:`_scoped_planar_boundary_beam_edges`) are matched on their corner
    stations only: the straight-sided B3 chord midsides stay distinct nodes
    from the shell's on-arc midsides and are kept in the beam chain
    (``offset_nodes_of_edge``) while ``nodes_of_edge`` keeps the shell chain.
    """

    if quad_faces & legacy_faces:
        raise MeshError("same face claimed by both quad-first and legacy routes")
    if not quad_faces:
        raise MeshError("quad-first/legacy merge requires quad-first faces")
    if not legacy_faces and not legacy_result.mesh.beams:
        raise MeshError("quad-first/legacy merge requires legacy faces or beams")

    quad_mesh = quad_result.mesh
    legacy_mesh = legacy_result.mesh

    vertex_to_node: dict[int, int] = {
        int(vertex): int(node)
        for vertex, node in quad_mesh.node_of_vertex.items()
    }

    legacy_node_to_vertex: dict[int, int] = {
        int(node): int(vertex)
        for vertex, node in legacy_mesh.node_of_vertex.items()
    }

    quad_node_ids = {int(node) for node in quad_mesh.nodes}
    # Linear beam stations must keep their IDs when the same shell corners
    # and member are promoted.  Reserve the linear shell/beam corner namespace
    # before adding either family's quadratic midsides.
    stable_beam_promotion = bool(legacy_mesh.beams and not legacy_faces and quad_mesh.order == "quadratic")
    if stable_beam_promotion:
        quad_corner_ids = {
            int(node) for body in quad_mesh.quads.values() for node in body[:4]
        } | {
            int(node) for body in quad_mesh.tris.values() for node in body[:3]
        } | {int(node) for node in quad_mesh.node_of_vertex.values()}
        if not quad_corner_ids:
            raise MeshError("quadratic quad-first beam merge has no shell corners")
        next_id = max(quad_corner_ids) + 1
    else:
        quad_corner_ids = quad_node_ids
        next_id = (max(quad_node_ids) + 1) if quad_node_ids else 0
    new_vertex_to_node: dict[int, int] = {}
    for legacy_vertex in sorted(set(legacy_node_to_vertex.values())):
        if legacy_vertex in vertex_to_node:
            continue
        new_vertex_to_node[legacy_vertex] = next_id
        next_id += 1
    node_map: dict[int, int] = {}
    for legacy_node_id, legacy_vertex in legacy_node_to_vertex.items():
        if legacy_vertex in vertex_to_node:
            node_map[legacy_node_id] = vertex_to_node[legacy_vertex]
        else:
            node_map[legacy_node_id] = new_vertex_to_node[legacy_vertex]
    vertex_to_node.update(new_vertex_to_node)
    # A source edge is a common owner of shell-boundary and beam stations.
    # Match by that edge's ordered canonical station chain, with a geometric
    # consistency check; unrelated coincident nodes are never welded.
    shared_station_map: dict[int, int] = {}
    for shared_edge in sorted(set(quad_mesh.nodes_of_edge) & set(legacy_mesh.nodes_of_edge)):
        quad_chain = tuple(map(int, quad_mesh.nodes_of_edge[shared_edge]))
        legacy_chain = tuple(map(int, legacy_mesh.nodes_of_edge[shared_edge]))
        if len(quad_chain) != len(legacy_chain):
            raise MeshError(
                f"edge {shared_edge} has {len(quad_chain)} quad-first stations "
                f"but {len(legacy_chain)} legacy stations"
            )
        edge_length = float(geometry.edge_length(int(shared_edge)))
        tolerance = max(geometry.tolerance.effective_length(edge_length),
                        128.0 * np.finfo(float).eps * max(edge_length, 1.0))
        scoped_curved = int(shared_edge) in curved_beam_edges
        for station_position, (quad_node, legacy_node) in enumerate(zip(quad_chain, legacy_chain)):
            if scoped_curved and station_position % 2:
                # Straight-sided B3 midside (chord midpoint) versus the shell's
                # on-arc midside: two distinct canonical nodes by contract.
                continue
            if not np.allclose(quad_mesh.nodes[quad_node], legacy_mesh.nodes[legacy_node],
                               rtol=0.0, atol=tolerance):
                raise MeshError(f"edge {shared_edge} has mismatched shell/beam station positions")
            prior = shared_station_map.setdefault(legacy_node, quad_node)
            if prior != quad_node:
                raise MeshError(f"legacy node {legacy_node} has conflicting edge-station owners")
            vertex_owner = node_map.get(legacy_node)
            if vertex_owner is not None and vertex_owner != quad_node:
                raise MeshError(f"edge {shared_edge} disagrees with source vertex ownership")
    # An offset scoped beam has chord midsides on its offset chain; the matching
    # unoffset axis chord midsides carry no element and are not published.
    dropped_legacy_nodes: set[int] = set()
    for scoped_edge in curved_beam_edges:
        legacy_axis = legacy_mesh.nodes_of_edge.get(int(scoped_edge))
        legacy_offsets = legacy_mesh.offset_nodes_of_edge.get(int(scoped_edge))
        if legacy_axis and legacy_offsets:
            kept_nodes = {int(node) for node in legacy_offsets}
            dropped_legacy_nodes.update(
                int(node) for node in legacy_axis[1::2] if int(node) not in kept_nodes
            )
    legacy_corner_ids = (
        {int(node) for body in legacy_mesh.beams.values() for node in (body[0], body[-1])}
        if stable_beam_promotion else set()
    )
    legacy_order = (
        sorted(legacy_corner_ids) + sorted(set(map(int, legacy_mesh.nodes)) - legacy_corner_ids)
        if stable_beam_promotion else sorted(int(node) for node in legacy_mesh.nodes)
    )
    for legacy_node_id in legacy_order:
        if (legacy_node_id in node_map or legacy_node_id in shared_station_map
                or legacy_node_id in dropped_legacy_nodes):
            continue
        node_map[legacy_node_id] = next_id
        next_id += 1

    quad_node_map = {node: node for node in quad_corner_ids}
    if stable_beam_promotion:
        for quad_node_id in sorted(quad_node_ids - quad_corner_ids):
            quad_node_map[quad_node_id] = next_id
            next_id += 1
    node_map.update({legacy_node: quad_node_map[quad_node]
                     for legacy_node, quad_node in shared_station_map.items()})

    merged_nodes: dict[int, np.ndarray] = {
        quad_node_map[int(node)]: np.asarray(pos, dtype=float)
        for node, pos in quad_mesh.nodes.items()
    }
    for legacy_node, legacy_pos in legacy_mesh.nodes.items():
        if int(legacy_node) in dropped_legacy_nodes:
            continue
        merged = node_map.get(int(legacy_node))
        if merged is None:
            raise MeshError(
                f"legacy node {legacy_node} is not associated with a vertex"
            )
        if merged not in merged_nodes:
            merged_nodes[merged] = np.asarray(legacy_pos, dtype=float)

    merged_quads: dict[int, tuple[int, ...]] = {
        int(element_id): tuple(quad_node_map[int(node)] for node in quad_body)
        for element_id, quad_body in quad_mesh.quads.items()
    }
    merged_tris: dict[int, tuple[int, ...]] = {
        int(element_id): tuple(quad_node_map[int(node)] for node in tri_body)
        for element_id, tri_body in quad_mesh.tris.items()
    }
    occupied_quad_shell_ids = set(merged_quads) | set(merged_tris)
    next_element_id = (
        max(occupied_quad_shell_ids) + 1 if occupied_quad_shell_ids else 0
    )

    def _remap_body(body: Any) -> tuple[int, ...]:
        return tuple(node_map[int(node)] for node in body)

    # Legacy element IDs are remapped in their own namespace; quad-first
    # shell IDs remain authoritative even when numeric IDs collide.
    element_id_map: dict[int, int] = {}
    for legacy_element_id in sorted(int(e) for e in legacy_mesh.quads):
        new_id = next_element_id
        next_element_id += 1
        element_id_map[legacy_element_id] = new_id
        merged_quads[new_id] = _remap_body(
            legacy_mesh.quads[legacy_element_id]
        )
    for legacy_element_id in sorted(int(e) for e in legacy_mesh.tris):
        new_id = next_element_id
        next_element_id += 1
        element_id_map[legacy_element_id] = new_id
        merged_tris[new_id] = _remap_body(
            legacy_mesh.tris[legacy_element_id]
        )
    if legacy_mesh.beams:
        legacy_beams: dict[int, tuple[int, ...]] = {}
        for legacy_element_id in sorted(int(e) for e in legacy_mesh.beams):
            new_id = next_element_id
            next_element_id += 1
            element_id_map[legacy_element_id] = new_id
            legacy_beams[new_id] = _remap_body(
                legacy_mesh.beams[legacy_element_id]
            )
    else:
        legacy_beams = {}

    nodes_of_edge: dict[int, list[int]] = {}
    for edge_id, sequence in quad_mesh.nodes_of_edge.items():
        nodes_of_edge[int(edge_id)] = [quad_node_map[int(node)] for node in sequence]
    for edge_id, sequence in legacy_mesh.nodes_of_edge.items():
        edge_key = int(edge_id)
        canonical = [
            node_map.get(int(node), int(node)) for node in sequence
        ]
        existing = nodes_of_edge.get(edge_key)
        if existing is not None:
            if (edge_key in curved_beam_edges and len(existing) == len(canonical)
                    and existing[::2] == canonical[::2]):
                nodes_of_edge[edge_key] = existing
                continue
            if existing != canonical:
                raise MeshError(
                    f"legacy nodes_of_edge[{edge_key}] disagrees with "
                    f"quad-first nodes_of_edge: {existing!r} != "
                    f"{canonical!r}"
                )
            # Keep the complete validated shell/beam station chain.  Offset
            # beam stations are indexed against this axis chain when declared
            # attachments create shell couplings; collapsing to endpoints
            # silently leaves interior beam nodes disconnected.
            nodes_of_edge[edge_key] = existing
        else:
            nodes_of_edge[edge_key] = canonical

    elements_of_face: dict[int, list[int]] = {
        int(face_id): [int(eid) for eid in element_ids]
        for face_id, element_ids in quad_mesh.elements_of_face.items()
    }
    for face_id, legacy_element_ids in legacy_mesh.elements_of_face.items():
        face_id = int(face_id)
        if face_id in elements_of_face:
            raise MeshError(
                f"both the quad-first and legacy routes emitted elements "
                f"for face {face_id}"
            )
        elements_of_face[face_id] = [
            element_id_map[int(element_id)]
            for element_id in legacy_element_ids
        ]

    for face_id, quad_element_ids in quad_mesh.elements_of_face.items():
        if int(face_id) not in quad_faces:
            raise MeshError(
                f"quad-first emitted elements for face {face_id} outside the "
                f"selected quad faces {sorted(quad_faces)}"
            )
    for face_id, legacy_element_ids in legacy_mesh.elements_of_face.items():
        if int(face_id) not in legacy_faces:
            raise MeshError(
                f"legacy emitted elements for face {face_id} outside the "
                f"selected legacy faces {sorted(legacy_faces)}"
            )

    offset_nodes_of_edge: dict[int, list[int]] = {
        int(edge_id): [node_map[int(node)] for node in sequence]
        for edge_id, sequence in legacy_mesh.offset_nodes_of_edge.items()
    } | {
        int(edge_id): [quad_node_map[int(node)] for node in sequence]
        for edge_id, sequence in quad_mesh.offset_nodes_of_edge.items()
    }

    merged_mesh = Mesh(
        geometry_model_id=quad_mesh.geometry_model_id,
        geometry_revision=quad_mesh.geometry_revision,
        nodes=merged_nodes,
        quads=merged_quads,
        tris=merged_tris,
        beams=legacy_beams,
        node_of_vertex=vertex_to_node,
        nodes_of_edge=nodes_of_edge,
        offset_nodes_of_edge=offset_nodes_of_edge,
        elements_of_face=elements_of_face,
        elements_of_edge={
            int(edge_id): [
                element_id_map.get(int(element_id), int(element_id))
                for element_id in element_ids
            ]
            for edge_id, element_ids in legacy_mesh.elements_of_edge.items()
        },
        order=quad_mesh.order,
    )
    if legacy_mesh.seeding is not None:
        merged_mesh.seeding = legacy_mesh.seeding

    if merged_mesh.order == "linear" and merged_mesh.beams:
        _validate_linear_boundary_beam_ownership(
            geometry, merged_mesh, quad_faces, cancellation_check
        )

    _rebuild_member_groups(geometry, merged_mesh)

    merged_mesh.thickness_of_face = {
        int(face_id): float(value)
        for face_id, value in quad_mesh.thickness_of_face.items()
    }
    for face_id, value in legacy_mesh.thickness_of_face.items():
        key = int(face_id)
        normalized = float(value)
        if key in merged_mesh.thickness_of_face:
            existing = merged_mesh.thickness_of_face[key]
            if existing != normalized:
                raise MeshError(
                    f"quad-first/legacy merge disagrees on face {key} "
                    f"thickness ({existing} != {normalized})"
                )
        else:
            merged_mesh.thickness_of_face[key] = normalized
    merged_mesh.structural_preparation = dict(quad_mesh.structural_preparation)
    for key, value in legacy_mesh.structural_preparation.items():
        if key in merged_mesh.structural_preparation:
            existing = merged_mesh.structural_preparation[key]
            if existing != value:
                raise MeshError(
                    f"quad-first/legacy merge disagrees on structural "
                    f"preparation record {key!r}"
                )
        else:
            merged_mesh.structural_preparation[key] = value

    legacy_s3 = legacy_mesh.structural_preparation.get("qualified_s3")
    if isinstance(legacy_s3, Mapping):
        remapped_s3 = deepcopy(dict(legacy_s3))

        def _mapped_element_id(value: Any) -> int:
            identifier = int(value)
            return int(element_id_map.get(identifier, identifier))

        def _mapped_node_id(value: Any) -> int:
            identifier = int(value)
            return int(node_map.get(identifier, identifier))

        if "element_ids" in remapped_s3:
            remapped_s3["element_ids"] = [
                _mapped_element_id(value)
                for value in remapped_s3["element_ids"]
            ]
        for record_key in ("element_owner_normals", "element_owner_sources"):
            values = remapped_s3.get(record_key)
            if isinstance(values, Mapping):
                remapped_s3[record_key] = {
                    str(_mapped_element_id(element_id)): deepcopy(value)
                    for element_id, value in values.items()
                }
        nodal_normals = remapped_s3.get("nodal_normals")
        if isinstance(nodal_normals, Mapping):
            remapped_s3["nodal_normals"] = {
                str(_mapped_node_id(node_id)): deepcopy(value)
                for node_id, value in nodal_normals.items()
            }
        admission = remapped_s3.get("admission")
        if isinstance(admission, Mapping):
            admission = deepcopy(dict(admission))
            elements = admission.get("elements")
            if isinstance(elements, list):
                for element in elements:
                    if isinstance(element, dict) and "element_id" in element:
                        element["element_id"] = _mapped_element_id(
                            element["element_id"]
                        )
            remapped_s3["admission"] = admission
        repair = remapped_s3.get("repair")
        if isinstance(repair, Mapping):
            repair = deepcopy(dict(repair))
            attempts = repair.get("attempts")
            if isinstance(attempts, list):
                for attempt in attempts:
                    if isinstance(attempt, dict) and "element_ids" in attempt:
                        attempt["element_ids"] = [
                            _mapped_element_id(value)
                            for value in attempt["element_ids"]
                        ]
            remapped_s3["repair"] = repair
        merged_mesh.structural_preparation["qualified_s3"] = remapped_s3

    for sheet_id, sheet in geometry.sheets.items():
        merged_mesh.elements_of_sheet[int(sheet_id)] = sorted(
            {
                int(element_id)
                for face_use_id in sheet.face_use_ids
                for element_id in merged_mesh.elements_of_face.get(
                    int(geometry.face_uses[face_use_id].face_id), ()
                )
            }
        )
    merged_mesh.declared_plate_junction_edges = _topology_plate_junction_edges(
        merged_mesh, geometry
    )

    # The quad route's diagnostics name quad-route node IDs.  The merge keeps
    # them (identity) except when quadratic beam promotion renumbers the quad
    # midside nodes; then translate them here, at the producer boundary, so the
    # published ``quad_first`` evidence is in the merged mesh's namespace.  The
    # translator refuses any field without an explicit schema (fail closed).
    quad_diagnostics: Any = quad_mesh.hybrid_diagnostics
    if quad_diagnostics and any(old != new for old, new in quad_node_map.items()):
        from .regional_update import translate_hybrid_diagnostics

        quad_diagnostics = translate_hybrid_diagnostics(
            quad_mesh,
            quad_node_map,
            {int(e): int(e) for e in (*quad_mesh.quads, *quad_mesh.tris, *quad_mesh.beams)}
            | {int(e): int(e) for e in quad_mesh.couplings},
        )

    if not legacy_faces:
        # Flat and wrapped copies are independent records (never aliased).
        merged_mesh.hybrid_diagnostics.update(deepcopy(dict(quad_diagnostics)))

    for legacy_report in (legacy_result,):
        for legacy_face_id, legacy_diagnostic in (
            legacy_report.triangulation_backend_by_face.items()
        ):
            merged_mesh.hybrid_diagnostics[str(legacy_face_id)] = (
                _stations_after_merge(legacy_diagnostic, node_map)
            )
    merged_mesh.hybrid_diagnostics["quad_first_face_ids"] = sorted(
        quad_faces
    )
    merged_mesh.hybrid_diagnostics["legacy_face_ids"] = sorted(legacy_faces)
    if "boundary_station_gradation" in legacy_mesh.hybrid_diagnostics:
        merged_mesh.hybrid_diagnostics["boundary_station_gradation"] = dict(
            legacy_mesh.hybrid_diagnostics["boundary_station_gradation"])
    merged_mesh.hybrid_diagnostics["quad_first"] = quad_diagnostics

    legacy_strategies: dict[int, str] = {
        int(face_id): str(value)
        for face_id, value in legacy_result.strategy_by_face.items()
    }
    # Preserve the quad route's own provenance label ("smart_mapped" for the
    # explicit SmartMapped strategy); ordinary quad-first stays "quad_first".
    merged_strategies = {
        face_id: str(quad_result.strategy_by_face.get(face_id, "quad_first"))
        for face_id in sorted(quad_faces)
    }
    merged_strategies.update(
        {
            face_id: legacy_strategies[face_id]
            for face_id in sorted(legacy_faces)
            if face_id in legacy_strategies
        }
    )
    for face_id in sorted(legacy_faces):
        if face_id not in merged_strategies:
            raise MeshError(
                f"legacy result has no strategy for face {face_id}"
            )

    legacy_backends: dict[int, Mapping[str, Any]] = {
        int(face_id): dict(value)
        for face_id, value in legacy_result.triangulation_backend_by_face.items()
    }
    merged_backends: dict[int, Mapping[str, Any]] = {
        int(face_id): {
            "backend": str(
                dict(quad_result.triangulation_backend_by_face.get(face_id) or {})
                .get("backend", "quad_first")
            )
        }
        for face_id in sorted(quad_faces)
    }
    merged_backends.update(
        {
            face_id: {
                "backend": legacy_backends[face_id].get(
                    "actual_backend", "legacy"
                )
            }
            for face_id in sorted(legacy_faces)
            if face_id in legacy_backends
        }
    )
    for face_id in sorted(legacy_faces):
        if face_id not in merged_backends:
            raise MeshError(
                f"legacy result has no backend provenance for face {face_id}"
            )

    merged_preflight = tuple(quad_result.preflight)
    if legacy_result.preflight is not None:
        merged_preflight = merged_preflight + tuple(legacy_result.preflight)

    return HybridMeshResult(
        mesh=merged_mesh,
        strategy_by_face=merged_strategies,
        triangulation_backend_by_face=merged_backends,
        preflight=merged_preflight,
        connectivity=quad_result.connectivity if legacy_result.connectivity is None else legacy_result.connectivity,
        audit_report=(
            quad_result.audit_report
            if legacy_result.audit_report is None
            else legacy_result.audit_report
        ),
        certification_mode=quad_result.certification_mode,
        certifiable=bool(
            quad_result.certifiable and legacy_result.certifiable
        ),
        structured_layout=(
            legacy_result.structured_layout
            if quad_result.structured_layout is None
            else quad_result.structured_layout
        ),
        structural_preparation=(
            legacy_result.structural_preparation
            if quad_result.structural_preparation is None
            else quad_result.structural_preparation
        ),
    )


def _quad_first_apply_qualified_s3(
    result: HybridMeshResult,
    source_geometry: GeometryModel,
    cancellation_check: Callable[[str], None] | None,
) -> HybridMeshResult:
    """Attach the established qualified-S3 admission to a quad-first result."""
    _check_cancellation(cancellation_check, "quad-first qualified S3 preparation start")
    try:
        with owner_pass_where(lambda: True):  # an owner refusal must not leave a mesh to inspect
            prepared_mesh, record = prepare_qualified_s3_mesh(result.mesh, source_geometry)
    except S3RepairError as error:
        # The geometry-valid candidate has already passed the quad-first
        # publication audit. Keep it available to the opt-in recovery caller;
        # strict callers still receive the same typed failure.
        error.inspectable_result = result
        raise
    record["authority_model"].update(
        {
            "source_model_id": str(source_geometry.model_id),
            "source_revision": int(source_geometry.revision),
        }
    )
    payload = dict(prepared_mesh.structural_preparation)
    payload["qualified_s3"] = record
    prepared_mesh.structural_preparation = payload
    diagnostics = dict(prepared_mesh.hybrid_diagnostics)
    diagnostics["qualified_s3_preparation"] = {
        "contract_id": record["contract_id"],
        "element_count": len(record["element_ids"]),
        "formulation_id": record["formulation_id"],
        "legacy_fallback": record["legacy_fallback"],
        "status": record["status"],
    }
    prepared_mesh.hybrid_diagnostics = diagnostics
    _check_cancellation(cancellation_check, "quad-first qualified S3 preparation complete")
    return replace(result, mesh=prepared_mesh)


_PROMOTION_SCALAR_CERTIFIER = certify_mapping_validity


def _validate_promoted_element_family(nodes, elements, family):
    """Validate final shells in sorted order with bounded native-array chunks."""
    def require_positive(element_id, report):
        if report.status is not ValidityStatus.CERTIFIED_POSITIVE:
            raise MeshError(
                f"quadratic promotion final {family} element {element_id} is "
                f"{report.status.value}"
            )

    # Do not prefetch custom coordinate conversions or custom evaluators past
    # an earlier failing element. Native ndarray metadata checks have no user
    # callbacks; malformed native values are handled in scalar consumption order.
    native = (
        certify_mapping_validity is _PROMOTION_SCALAR_CERTIFIER
        and _high_order.certify_mapping_validity is certify_mapping_validity
        and type(nodes) is dict and type(elements) is dict
        and all(type(node) is int for node in nodes)
        and all(type(element_id) is int for element_id in elements)
        and all(type(value) is np.ndarray and value.dtype == np.dtype(np.float64)
                and value.shape == (3,) for value in nodes.values())
        and all(type(body) is tuple and len(body) == (8 if family == "Q8" else 6)
                and all(type(node) is int for node in body)
                for body in elements.values())
    )
    ordered = iter(sorted(elements.items()))
    if not native:
        for element_id, body in ordered:
            coordinates = np.asarray([nodes[node] for node in body], dtype=float)
            require_positive(element_id, certify_mapping_validity(coordinates, family))
        return
    while True:
        records = []
        gathering_error = None
        for _ in range(256):
            try:
                element_id, body = next(ordered)
            except StopIteration:
                break
            try:
                coordinates = np.asarray([nodes[node] for node in body], dtype=float)
            except Exception as error:
                _preserve_stage_cancellation(error)
                gathering_error = (element_id, body, error, error.__traceback__)
                break
            records.append((element_id, coordinates))
        if records:
            batch = np.stack([row for _, row in records])
            for (element_id, _), report in zip(
                records, _certify_mapping_validity_batch(batch, family),
            ):
                require_positive(element_id, report)
        if gathering_error is not None:
            # Earlier certificate failures have already been raised.
            _, _, error, traceback = gathering_error
            raise error.with_traceback(traceback)
        if not records:
            break


def _promote_quad_first_quadratic(
    mesh: Mesh,
    geometry: GeometryModel,
    *,
    target_size: float,
    domains_by_face: Mapping[int, Any] | None = None,
    cancellation_check: Callable[[str], None] | None = None,
    protected_interior_nodes: Iterable[int] = (),
    strip_faces: frozenset[int] = frozenset(),
    boundary_parameters: Mapping[int, Mapping[int, float]] | None = None,
    projected_rims=None,
) -> None:
    """Promote final quad-first Q4/T3 cells to strict-valid canonical Q8/T6.

    Work is staged on a detached copy.  Exact source-edge midsides are used on
    every geometry-owned boundary segment.  If that exact curvature would fold
    a boundary-adjacent T6, only an unprotected opposite corner may be moved,
    deterministically along the source-curve bulge direction.  Publication is
    atomic after a final strict CH1 validity pass.
    """
    if mesh.is_quadratic:
        return
    if mesh.beams or mesh.couplings:
        raise QuadPublicUnsupported(
            "quadratic quad-first does not yet qualify beam/coupling promotion"
        )
    h = float(target_size)
    if not np.isfinite(h) or h <= 0.0:
        raise MeshError("quadratic promotion target_size must be finite and positive")
    _check_cancellation(cancellation_check, "quad-first:quadratic-promotion")

    working = deepcopy(mesh)

    edge_keys: set[tuple[int, int]] = set()
    for body in working.quads.values():
        corners = tuple(int(node) for node in body[:4])
        edge_keys.update(
            (min(first, second), max(first, second))
            for first, second in zip(corners, corners[1:] + corners[:1])
        )
    for body in working.tris.values():
        corners = tuple(int(node) for node in body[:3])
        edge_keys.update(
            (min(first, second), max(first, second))
            for first, second in zip(corners, corners[1:] + corners[:1])
        )

    face_domains = dict(domains_by_face or {})
    for face_id in working.elements_of_face:
        if int(face_id) not in face_domains:
            surface = geometry.faces[int(face_id)].surface
            if isinstance(surface, Cone):
                face_domains[int(face_id)] = ConicalQuadDomain.from_geometry(geometry, int(face_id))
            elif isinstance(surface, ExtrudedSurface):
                face_domains[int(face_id)] = ParametricQuadDomain.from_geometry(geometry, int(face_id))
            else:
                face_domains[int(face_id)] = PlanarQuadDomain.from_geometry(geometry, int(face_id))
    owner_faces_by_edge: dict[tuple[int, int], set[int]] = {}
    for face_id, element_ids in working.elements_of_face.items():
        for element_id in element_ids:
            body = working.quads.get(element_id)
            corner_count = 4
            if body is None:
                body = working.tris.get(element_id)
                corner_count = 3
            if body is None:
                continue
            corners = tuple(int(node) for node in body[:corner_count])
            for first, second in zip(corners, corners[1:] + corners[:1]):
                key = (min(first, second), max(first, second))
                owner_faces_by_edge.setdefault(key, set()).add(int(face_id))

    # Reuse the same validated source intervals as the quality pass, including
    # regularized intersection curves where angular and curve fractions differ.
    source_midpoints = _quality_boundary_midpoints(working, geometry, boundary_parameters)
    boundary_data: dict[tuple[int, int], tuple[int, np.ndarray]] = {}
    for edge_id, sequence in working.nodes_of_edge.items():
        chain = [int(node) for node in sequence]
        for first, second in zip(chain, chain[1:]):
            key = (min(first, second), max(first, second))
            if key not in edge_keys:
                raise MeshError(
                    f"quadratic promotion boundary segment {key} is not a final-cell edge"
                )
            midpoint = source_midpoints[key]
            if midpoint.shape != (3,) or not np.all(np.isfinite(midpoint)):
                raise MeshError(
                    f"quadratic promotion produced an invalid source-edge midside on edge {edge_id}"
                )
            previous = boundary_data.get(key)
            if previous is not None and not np.allclose(
                previous[1], midpoint, rtol=0.0, atol=1.0e-12
            ):
                raise MeshError(
                    f"quadratic promotion has conflicting source-edge midsides for {key}"
                )
            boundary_data[key] = (int(edge_id), midpoint)

    protected_nodes = {
        int(node)
        for sequence in working.nodes_of_edge.values()
        for node in sequence
    }
    protected_nodes.update(int(node) for node in working.node_of_vertex.values())
    interior_anchors = tuple(sorted({int(node) for node in protected_interior_nodes}))
    if any(node not in working.nodes for node in interior_anchors):
        raise MeshError("quadratic promotion has an unknown protected interior node")
    protected_nodes.update(interior_anchors)

    # Reuse bounded corner projections only inside this detached promotion.
    # A node can belong to different charts at a seam. A trial repair can
    # also move it and then roll it back, so compare literal XYZ on reuse.
    projected_corners = dict(projected_rims or {})
    if strip_faces:
        from .quad._strip_grid import material_positions
        for face in sorted(strip_faces):
            # Only registered rim rows have source incidence. Interior
            # corners and midsides need independent bounded projections.
            domain = face_domains[face]
            nodes = sorted({n for loop in (domain.edge_uses, *domain.hole_edge_uses)
                            for edge, _ in loop for n in working.nodes_of_edge[edge]})
            points = [working.nodes[n] for n in nodes]
            rows = material_positions(face_domains[face], points, cancellation_check)
            for n, p, row in zip(nodes, points, rows, strict=True):
                projected_corners[face, n] = tuple(p), row

    # Bound owner work between cancellation polls. Only the two built-in
    # domains whose scalar projector delegates to project_many opt in.
    batch_domains = (CylindricalQuadDomain, ConicalQuadDomain)

    def _projection_batches(domain, keys, position_of, stage):
        for start in range(0, len(keys), 32):
            _check_cancellation(cancellation_check, stage)
            domain.assert_current(geometry)
            group = keys[start:start + 32]
            points = [position_of(key) for key in group]
            rows = domain.project_many(points)
            domain.assert_current(geometry)
            yield from zip(group, points, rows, strict=True)

    pending: dict[int, set[int]] = {}
    for edge, owners in owner_faces_by_edge.items():
        if edge in boundary_data or len(owners) != 1:
            continue
        face = next(iter(owners))
        if type(face_domains.get(face)) in batch_domains:
            pending.setdefault(face, set()).update(edge)
    for face, nodes in sorted(pending.items()):
        missing = sorted(
            node for node in nodes
            if (face, node) not in projected_corners
            or projected_corners[face, node][0] != tuple(working.nodes[node])
        )
        for node, point, row in _projection_batches(
            face_domains[face], missing, working.nodes.__getitem__,
            "quad-first:quadratic-corner-projection",
        ):
            projected_corners[face, node] = tuple(point), row

    def _corner_chart(domain, node):
        position = working.nodes[node]
        if not isinstance(domain, (CylindricalQuadDomain, ConicalQuadDomain)):
            return domain.project(position)
        key = (domain.face_id, node)
        xyz = tuple(position)
        previous = projected_corners.get(key)
        if previous is not None and previous[0] == xyz:
            domain.assert_current(geometry)
            return previous[1]
        chart_point = domain.project(position)
        projected_corners[key] = xyz, chart_point
        return chart_point

    def _candidate_midpoint(first: int, second: int) -> np.ndarray:
        key = (min(int(first), int(second)), max(int(first), int(second)))
        owned = boundary_data.get(key)
        if owned is not None:
            return np.asarray(owned[1], dtype=float)
        owner_faces = tuple(sorted(owner_faces_by_edge.get(key, ())))
        chart_owned = [
            face_domains[face]
            for face in owner_faces
            if isinstance(face_domains.get(face), (CylindricalQuadDomain, ConicalQuadDomain, ParametricQuadDomain))
        ]
        if chart_owned:
            if len(owner_faces) != 1 or len(chart_owned) != 1:
                raise MeshError(
                    f"non-boundary curved shell edge {key} has conflicting face ownership"
                )
            domain = chart_owned[0]
            first_chart = _corner_chart(domain, first)
            second_chart = _corner_chart(domain, second)
            midpoint_chart = (
                0.5 * (float(first_chart[0]) + float(second_chart[0])),
                0.5 * (float(first_chart[1]) + float(second_chart[1])),
            )
            return np.asarray(domain.lift(midpoint_chart), dtype=float)
        return 0.5 * (
            np.asarray(working.nodes[first], dtype=float)
            + np.asarray(working.nodes[second], dtype=float)
        )

    def _tentative_report(body: tuple[int, ...], family: str):
        corner_count = 4 if family == "Q8" else 3
        corners = tuple(int(node) for node in body[:corner_count])
        midsides = [
            _candidate_midpoint(corners[index], corners[(index + 1) % corner_count])
            for index in range(corner_count)
        ]
        coordinates = np.asarray(
            [working.nodes[node] for node in corners] + midsides, dtype=float
        )
        return certify_mapping_validity(coordinates, family)

    element_specs: dict[tuple[int, str], tuple[int, ...]] = {}
    incident_by_node: dict[int, set[tuple[int, str]]] = {}
    curved_boundary_keys: set[tuple[int, int]] = set()
    scale_tol = max(1.0e-13, 128.0 * np.finfo(np.float64).eps * max(1.0, h))

    for key, (_edge_id, exact_midpoint) in boundary_data.items():
        first, second = key
        chord = 0.5 * (
            np.asarray(working.nodes[first], dtype=float)
            + np.asarray(working.nodes[second], dtype=float)
        )
        if float(np.linalg.norm(np.asarray(exact_midpoint) - chord)) > scale_tol:
            curved_boundary_keys.add(key)

    for element_id, body in sorted(working.quads.items()):
        key = (int(element_id), "Q8")
        corners = tuple(int(node) for node in body[:4])
        element_specs[key] = corners
        for node in corners:
            incident_by_node.setdefault(node, set()).add(key)
    for element_id, body in sorted(working.tris.items()):
        key = (int(element_id), "T6")
        corners = tuple(int(node) for node in body[:3])
        element_specs[key] = corners
        for node in corners:
            incident_by_node.setdefault(node, set()).add(key)

    repair_scope = tuple(
        key
        for key, corners in element_specs.items()
        if any(
            (min(first, second), max(first, second)) in curved_boundary_keys
            for first, second in zip(corners, corners[1:] + corners[:1])
        )
    )

    def _noncertified_scope():
        result: list[tuple[int, str, tuple[int, ...], Any]] = []
        for element_id, family in repair_scope:
            body = element_specs[(element_id, family)]
            report = _tentative_report(body, family)
            if report.status is not ValidityStatus.CERTIFIED_POSITIVE:
                result.append((element_id, family, body, report))
        result.sort(key=lambda row: (row[0], row[1]))
        return result

    repair_count = 0
    repaired_nodes: set[int] = set()
    max_corner_displacement = 0.0
    repair_cap = min(256, max(32, len(curved_boundary_keys)))
    alpha_values = (0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)

    while True:
        before_rows = _noncertified_scope()
        if not before_rows:
            break
        if repair_count >= repair_cap:
            raise MeshError(
                f"quadratic promotion exhausted {repair_cap} bounded corner repairs"
            )
        _check_cancellation(
            cancellation_check, "quad-first:quadratic-promotion-repair"
        )

        element_id, family, corners, report = before_rows[0]
        if family != "T6":
            raise MeshError(
                "quadratic promotion requires an unqualified Q8 boundary retile "
                f"outside CH2 scope (element {element_id}, status={report.status.value})"
            )

        candidates: list[
            tuple[float, tuple[int, int], int, int, np.ndarray]
        ] = []
        for index in range(3):
            first = corners[index]
            second = corners[(index + 1) % 3]
            opposite = corners[(index + 2) % 3]
            key = (min(first, second), max(first, second))
            owned = boundary_data.get(key)
            if key not in curved_boundary_keys or owned is None:
                continue
            chord = 0.5 * (
                np.asarray(working.nodes[first], dtype=float)
                + np.asarray(working.nodes[second], dtype=float)
            )
            direction = np.asarray(owned[1], dtype=float) - chord
            magnitude = float(np.linalg.norm(direction))
            if magnitude <= scale_tol or opposite in protected_nodes:
                continue
            candidates.append(
                (magnitude, key, int(owned[0]), int(opposite), direction)
            )
        if not candidates:
            raise MeshError(
                "quadratic promotion cannot repair non-certified T6 element "
                f"{element_id}: no movable curved-boundary opposite corner"
            )
        candidates.sort(key=lambda item: (-item[0], item[1], item[3]))

        accepted = False
        for _magnitude, edge_key, source_edge, corner_id, direction in candidates:
            old_position = np.asarray(working.nodes[corner_id], dtype=float).copy()
            incident = tuple(sorted(incident_by_node.get(corner_id, ())))
            for alpha in alpha_values:
                displacement = float(alpha) * direction
                displacement_norm = float(np.linalg.norm(displacement))
                if displacement_norm > 0.5 * h + scale_tol:
                    continue
                candidate = old_position + displacement
                if candidate.shape != (3,) or not np.all(np.isfinite(candidate)):
                    continue
                working.nodes[corner_id] = candidate
                if all(
                    _tentative_report(
                        element_specs[incident_key], incident_key[1]
                    ).status
                    is ValidityStatus.CERTIFIED_POSITIVE
                    for incident_key in incident
                ):
                    accepted = True
                    repair_count += 1
                    repaired_nodes.add(corner_id)
                    total_displacement = float(
                        np.linalg.norm(
                            np.asarray(working.nodes[corner_id], dtype=float)
                            - np.asarray(mesh.nodes[corner_id], dtype=float)
                        )
                    )
                    max_corner_displacement = max(
                        max_corner_displacement, total_displacement
                    )
                    break
            if accepted:
                break
            working.nodes[corner_id] = old_position

        if not accepted:
            raise MeshError(
                "quadratic promotion could not repair T6 element "
                f"{element_id} beside an exact curved source edge"
            )
    if any(not np.array_equal(working.nodes[node], mesh.nodes[node])
           for node in interior_anchors):
        raise MeshError("quadratic promotion moved a protected attachment anchor")
    # Allocate exactly one midside per final shell edge after all corner repairs.
    new_nodes = dict(working.nodes)
    next_node = max(new_nodes, default=-1) + 1
    midside_of_edge: dict[tuple[int, int], int] = {}
    for first, second in sorted(edge_keys):
        midpoint = _candidate_midpoint(first, second)
        if midpoint.shape != (3,) or not np.all(np.isfinite(midpoint)):
            raise MeshError(
                f"quadratic promotion produced an invalid midside on edge {(first, second)}"
            )
        midside_of_edge[(first, second)] = next_node
        new_nodes[next_node] = midpoint.copy()
        next_node += 1

    def _mid(first: int, second: int) -> int:
        key = (min(int(first), int(second)), max(int(first), int(second)))
        try:
            return midside_of_edge[key]
        except KeyError as error:
            raise MeshError(
                f"quadratic promotion shell segment {key} is not a final-cell edge"
            ) from error

    new_quads: dict[int, tuple[int, ...]] = {}
    for element_id, body in working.quads.items():
        c0, c1, c2, c3 = (int(node) for node in body[:4])
        new_quads[int(element_id)] = (
            c0, c1, c2, c3,
            _mid(c0, c1), _mid(c1, c2), _mid(c2, c3), _mid(c3, c0),
        )
    new_tris: dict[int, tuple[int, ...]] = {}
    for element_id, body in working.tris.items():
        c0, c1, c2 = (int(node) for node in body[:3])
        new_tris[int(element_id)] = (
            c0, c1, c2, _mid(c0, c1), _mid(c1, c2), _mid(c2, c0),
        )

    new_nodes_of_edge: dict[int, list[int]] = {}
    for edge_id, sequence in working.nodes_of_edge.items():
        chain = [int(node) for node in sequence]
        if not chain:
            new_nodes_of_edge[int(edge_id)] = []
            continue
        expanded = [chain[0]]
        for first, second in zip(chain, chain[1:]):
            expanded.extend((_mid(first, second), second))
        new_nodes_of_edge[int(edge_id)] = expanded

    # Final strict CH1 validity gate on the exact connectivity to be published.
    strict_started = perf_counter()
    _validate_promoted_element_family(new_nodes, new_quads, "Q8")
    _validate_promoted_element_family(new_nodes, new_tris, "T6")
    record_quad_stage("strict_validation", perf_counter() - strict_started)

    boundary_records_by_face: dict[int, list[HighOrderBoundaryMidside]] = {int(fid): [] for fid in working.elements_of_face}
    for shell_edge, (source_edge_id, _exact_midpoint) in sorted(boundary_data.items()):
        first, second = shell_edge
        _p0, parameter0, _d0 = geometry.closest_edge_point(int(source_edge_id), working.nodes[first])
        _p1, parameter1, _d1 = geometry.closest_edge_point(int(source_edge_id), working.nodes[second])
        lower, upper = sorted((float(parameter0), float(parameter1)))
        midside_id = int(midside_of_edge[shell_edge])
        _near, parameter_mid, residual = geometry.closest_edge_point(int(source_edge_id), new_nodes[midside_id])
        curve_name = type(geometry.edges[int(source_edge_id)].curve).__name__
        curvature_class = (
            "straight" if curve_name == "Straight"
            else "analytic_curved" if curve_name == "Arc"
            else "sampled"
        )
        record = HighOrderBoundaryMidside(
            canonical_edge=(int(source_edge_id), round(lower, 15), round(upper, 15)),
            source_edge_id=int(source_edge_id), station_interval=(float(lower), float(upper)),
            parameter=float(parameter_mid), node_id=midside_id, residual=float(residual),
            curvature_class=curvature_class,
        )
        for owner_face in sorted(owner_faces_by_edge.get(shell_edge, ())):
            boundary_records_by_face.setdefault(int(owner_face), []).append(record)

    face_reports: list[HighOrderGeometryReport] = []
    all_residuals: list[float] = []
    for face_id in sorted(working.elements_of_face):
        domain = face_domains.get(int(face_id))
        if domain is None:
            raise MeshError(f"quadratic promotion lacks a chart domain for face {face_id}")
        face_elements = tuple(int(item) for item in working.elements_of_face[face_id])
        q8_count = sum(element_id in new_quads for element_id in face_elements)
        t6_count = sum(element_id in new_tris for element_id in face_elements)
        face_edges: set[tuple[int, int]] = set()
        for element_id in face_elements:
            body = new_quads.get(element_id)
            corner_count = 4
            if body is None:
                body = new_tris.get(element_id)
                corner_count = 3
            if body is None:
                raise MeshError(f"quadratic face {face_id} lost element {element_id}")
            corners = tuple(int(node) for node in body[:corner_count])
            face_edges.update((min(a, b), max(a, b)) for a, b in zip(corners, corners[1:] + corners[:1]))
        boundary_records = tuple(sorted(boundary_records_by_face.get(int(face_id), ()), key=lambda item: repr(item.canonical_edge)))
        residuals = [float(item.residual) for item in boundary_records]
        interior_edges = sorted(face_edges.difference(boundary_data))
        def _midpoint_of(shell_edge):
            return np.asarray(new_nodes[midside_of_edge[shell_edge]], dtype=float)

        if type(domain) in batch_domains:
            for _, midpoint, row in _projection_batches(
                domain, interior_edges, _midpoint_of,
                "quad-first:quadratic-midside-projection",
            ):
                projected = np.asarray(domain.lift(row), dtype=float)
                residuals.append(float(np.linalg.norm(projected - midpoint)))
        else:
            for shell_edge in interior_edges:
                midpoint = _midpoint_of(shell_edge)
                projected = np.asarray(domain.lift(domain.project(midpoint)), dtype=float)
                residuals.append(float(np.linalg.norm(projected - midpoint)))
        max_residual = max(residuals, default=0.0)
        all_residuals.extend(residuals)
        cylindrical = isinstance(domain, CylindricalQuadDomain)
        conical = isinstance(domain, ConicalQuadDomain)
        parametric = isinstance(domain, ParametricQuadDomain)
        chart_owned = cylindrical or conical or parametric
        if cylindrical:
            chart_origin = tuple(float(value) for value in domain.lift((0.0, 0.0)))
        elif conical or parametric:
            chart_origin = tuple(float(value) for value in domain.lift(domain.outer_chart[0]))
        else:
            chart_origin = tuple(float(value) for value in domain.origin)
        if parametric:
            surface = geometry.faces[int(face_id)].surface
            geometry_family = (
                "extruded" if isinstance(surface, ExtrudedSurface)
                else "ruled" if isinstance(surface, RuledSurface) else "coons"
            )
        else:
            geometry_family = "conical" if conical else ("cylindrical" if cylindrical else "planar")
        curvature_classes = tuple(sorted({item.curvature_class for item in boundary_records}))
        face_reports.append(HighOrderGeometryReport(
            model_id=str(geometry.model_id), revision=int(geometry.revision), face_id=int(face_id),
            geometry_family=geometry_family, chart_kind=type(domain).__name__,
            chart_origin=chart_origin, boundary_projection="source-edge-parameter-midpoint",
            interior_projection="owner-chart-midpoint" if chart_owned else "chord-midpoint",
            q8_count=int(q8_count), t6_count=int(t6_count),
            certified_elements=int(q8_count + t6_count), total_elements=int(q8_count + t6_count),
            boundary_midsides=boundary_records, edge_curvature_classes=curvature_classes,
            interior_midside_count=len(interior_edges), max_geometry_residual=float(max_residual),
        ))

    unique_boundary = {item.canonical_edge for report in face_reports for item in report.boundary_midsides}
    certificate = HighOrderMeshCertificate(
        status=ValidityStatus.CERTIFIED_POSITIVE, model_id=str(geometry.model_id), revision=int(geometry.revision),
        reports=tuple(face_reports), q8_count=len(new_quads), t6_count=len(new_tris),
        unique_midside_count=len(midside_of_edge), unique_boundary_midside_count=len(unique_boundary),
        max_geometry_residual=max(all_residuals, default=0.0), order="quadratic", target_size=float(h),
        route=str(working.hybrid_diagnostics.get("route", "quad-first")),
    )

    diagnostics = deepcopy(working.hybrid_diagnostics)
    diagnostics["quadratic_promotion"] = {
        "status": "APPLIED",
        "unique_midsides": len(midside_of_edge),
        "exact_boundary_midsides": len(boundary_data),
        "repair_count": repair_count,
        "repaired_corner_nodes": sorted(repaired_nodes),
        "max_corner_displacement": float(max_corner_displacement),
    }

    diagnostics["high_order_geometry"] = certificate.to_dict()

    _check_cancellation(cancellation_check, "quad-first:quadratic-promotion-ready")
    mesh.nodes = new_nodes
    mesh.quads = new_quads
    mesh.tris = new_tris
    mesh.nodes_of_edge = new_nodes_of_edge
    mesh.hybrid_diagnostics = diagnostics
    mesh.order = "quadratic"

_QUAD_FIRST_MIN_NORMALIZED_JACOBIAN = 0.05
_QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES = 5.0


_REPAIR_NATIVE_MAPPING = evaluate_mapping
_REPAIR_NORMAL_LOOKAHEAD = 16
_REPAIR_NATIVE_DOMAIN_PROJECT = ParametricQuadDomain.project
_REPAIR_NATIVE_DOMAIN_LIFT = ParametricQuadDomain.lift


def _repair_coordinates_only_safe(nodes, normal, family):
    """Whether the fixed-grid mapping can be omitted when only nodes are used.

    This is evaluation admission, not a quality/validity decision.  All actual
    repair decisions still evaluate the complete mapping.  The finite bound
    keeps even squared cross products below float64 overflow on the fixed
    Q8/T6 grids; underflow must be unobservable.  Use the original normal norm
    operation so a zero (including underflowed) normal follows the full refusal
    route.  Unsupported inputs likewise retain the original evaluator.
    """
    if (evaluate_mapping is not _REPAIR_NATIVE_MAPPING
            or np.geterr()["under"] != "ignore"
            or family not in ("Q8", "T6")
            or type(nodes) is not np.ndarray
            or type(normal) is not np.ndarray
            or nodes.dtype != np.dtype(float)
            or normal.dtype != np.dtype(float)
            or nodes.shape != ((8 if family == "Q8" else 6), 3)
            or normal.shape != (3,)):
        return False
    if not (np.max(np.abs(nodes)) <= float(2**200)
            and np.max(np.abs(normal)) <= float(2**200)):
        return False
    return float(np.linalg.norm(normal)) > 0.0


def _quality_boundary_midpoints(mesh, geometry, boundary_parameters=None):
    """Use exact station provenance where supplied, retaining legacy queries."""
    boundary_midpoints = {}
    for edge_id, chain in mesh.nodes_of_edge.items():
        known = dict((boundary_parameters or {}).get(edge_id, {}))
        if known and not known.keys() <= set(chain):
            raise MeshError("quality repair station parameter is not on its declared edge chain")
        tagged = [(index, known[node]) for index, node in enumerate(chain) if node in known]
        if any(not np.isfinite(value) or not 0. <= value <= 1. for _, value in tagged):
            raise MeshError("quality repair station parameter is invalid")
        if any(b <= a for (_, a), (_, b) in zip(tagged, tagged[1:])):
            raise MeshError("quality repair station parameters do not follow the ordered edge chain")
        if tagged:
            expected = np.asarray(geometry.sample_edge(edge_id, np.asarray([value for _, value in tagged])), dtype=float)
            for (index, _), point in zip(tagged, expected):
                actual = np.asarray(mesh.nodes[chain[index]], dtype=float)
                scale = max(1., float(np.max(np.abs(actual))), float(np.max(np.abs(point))))
                if not np.allclose(actual, point, rtol=0., atol=1.e-10*scale):
                    raise MeshError("quality repair station parameter disagrees with source geometry")
        for first, second in zip(chain, chain[1:]):
            key = (min(first, second), max(first, second))
            t0 = known[first] if first in known else geometry.closest_edge_point(edge_id, mesh.nodes[first])[1]
            t1 = known[second] if second in known else geometry.closest_edge_point(edge_id, mesh.nodes[second])[1]
            point = np.asarray(geometry.sample_edge(edge_id, np.asarray([(t0+t1)/2]))[0], dtype=float)
            old = boundary_midpoints.get(key)
            if old is not None and not np.allclose(old, point, atol=1e-12, rtol=0):
                raise MeshError("quad-first quality repair has conflicting source midsides")
            boundary_midpoints[key] = point
    return boundary_midpoints


class _RepairTrialCache:
    """Call-local exact-coordinate bindings, never a persisted quality proof."""
    def __init__(self, maximum):
        self.maximum = max(1, int(maximum))
        self.entries = {}

    def get(self, key, nodes):
        entry = self.entries.get(key)
        if (entry is None or entry[0].shape != nodes.shape or entry[0].dtype != nodes.dtype
                or not np.array_equal(entry[0], nodes)):
            return None
        return entry[1], entry[2].copy()

    def put(self, key, nodes, quality, normal):
        if key not in self.entries and len(self.entries) >= self.maximum:
            self.entries.pop(next(iter(self.entries)))
        self.entries[key] = (np.frombuffer(nodes.tobytes(), dtype=nodes.dtype).reshape(nodes.shape),
                             quality, np.frombuffer(normal.tobytes(), dtype=normal.dtype).reshape(normal.shape))


def _repair_node_replies(mesh, geometry, domains_by_face, boundary_midpoints, chart_positions,
                         cancellation_check):
    """Opt-in replies for the first quality pass's one-position cylinder projections, or None."""
    from ._projection_options import requested_workers  # stdlib only: nothing else is loaded
    if requested_workers() < 2:
        return None
    from ._projection_batches import native_mesh, plain_body, plain_point, prefetch_node_projections, usable
    if not usable(geometry):  # native owner and no ambient geometry context: else no mesh scan
        return None
    # Only a native passive Mesh with plain containers is read; anything custom is left
    # to the unchanged serial loop (no property, descriptor or protocol runs here).
    if (not native_mesh(mesh, "nodes", "quads", "elements_of_face")
            or type(domains_by_face) is not dict or type(boundary_midpoints) is not dict
            or type(chart_positions) is not dict):
        return None
    nodes, quads = mesh.nodes, mesh.quads
    rows_of = {}
    domains = []
    try:
        for face_id, elements in mesh.elements_of_face.items():
            if type(face_id) is not int or type(elements) is not list:
                return None
            domain = domains_by_face.get(face_id)
            if type(domain) is not CylindricalQuadDomain:
                continue
            rows, seen = [], set()
            for element in elements:
                if type(element) is not int:
                    return None
                body = quads.get(element)
                if body is None:
                    continue
                if not plain_body(body, (4, 8)):
                    return None
                for index, first in enumerate(body):
                    second = body[(index + 1) % len(body)]
                    if (min(first, second), max(first, second)) in boundary_midpoints:
                        continue
                    for node in (first, second):
                        if node in seen:
                            continue
                        seen.add(node)
                        position = nodes[node]
                        if not plain_point(position):
                            return None
                        cached = chart_positions.get((face_id, node))
                        if cached is None or not np.array_equal(cached[0], position):
                            rows.append(np.array([position], dtype=float))
            if rows:
                rows_of[id(domain)] = rows
                domains.append(domain)
    except (KeyError, IndexError, TypeError, ValueError, AttributeError):
        return None  # the unchanged serial loop raises the same error where it belongs
    poll = (lambda label: None) if cancellation_check is None else (
        lambda label: _check_cancellation(cancellation_check, "quad-first:quality-repair"))
    return prefetch_node_projections(geometry, domains, lambda domain: rows_of[id(domain)], poll=poll)


def _repair_quad_first_quality(
    mesh, geometry, domains_by_face, cancellation_check=None,
    protected_interior_nodes=(),
    allow_corner_relocation=False,
    protected_regular_nodes=(),
    regular_cells=(),
    t3_minimum_angle=15.0,
    boundary_parameters=None,
    _batch_initial_normals=True,
    projected_rims=None,
    _screen_faces=True,
):
    """Replace a low-quality Q4 by its best certified T3 diagonal.

    Evaluate the would-be Q8/T6 maps on the owner surface before promotion.
    Both linear and quadratic requests therefore make the same deterministic
    corner-topology decision; residual triangles remain first-class cells.

    ``protected_regular_nodes``/``regular_cells`` (SmartMapped only) freeze the
    regular rectangle footprints: their nodes never move (so every relocation,
    precertification, smoothing and aspect move is confined to the irregular
    cavity) and those cells are never split.  Quality gates are unchanged; a
    regular cell or residual triangle that cannot meet them is reported as a
    concrete ``QuadQualityRejected`` instead of being "repaired" by disturbing
    a regular footprint.  Before reporting, a residual T3 is repaired by a
    bounded local irregular-cavity replacement (see the block below); no
    boundary node or station moves.  Empty arguments leave behaviour
    bit-identical.
    """
    regular_cell_set = {int(item) for item in regular_cells}
    quad_samples = np.asarray([(a, b) for a in np.linspace(-1., 1., 9)
                               for b in np.linspace(-1., 1., 9)], dtype=float)
    tri_samples = np.asarray([(i/8, j/8) for i in range(9)
                              for j in range(9-i)], dtype=float)
    boundary_midpoints = _quality_boundary_midpoints(mesh, geometry, boundary_parameters)

    # Quality repair revisits the same corner through many incident cells and
    # candidate moves.  A chart projection rebuilds the face trim, so cache it
    # by node and position; a tentative move automatically invalidates its row.
    chart_positions: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    for key, (position, chart) in (projected_rims or {}).items():
        chart_positions[key] = np.asarray(position), np.asarray(chart)

    # Elements far from every limit skip the scalar evaluation below; see _repair_screen.  The screen projects whole
    # batches here, which costs less than starting workers for one-position requests.
    screen = node_replies = None
    if _screen_faces and evaluate_mapping is _REPAIR_NATIVE_MAPPING:
        from ._repair_screen import open_screen
        screen = open_screen(mesh, geometry, domains_by_face, boundary_midpoints, chart_positions, quad_samples,
                             _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN, _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES,
                             _preserve_stage_cancellation)
    if screen is None:
        node_replies = _repair_node_replies(
            mesh, geometry, domains_by_face, boundary_midpoints, chart_positions, cancellation_check)

    def node_chart(face_id: int, node_id: int) -> np.ndarray:
        key = (int(face_id), int(node_id))
        position = np.asarray(mesh.nodes[node_id], dtype=float)
        cached = chart_positions.get(key)
        if cached is not None and np.array_equal(cached[0], position):
            return cached[1]
        chart = None if node_replies is None else node_replies.project_one(
            domains_by_face[face_id], position)
        if chart is None:
            chart = domains_by_face[face_id].project(position)
        chart = np.asarray(chart, dtype=float)
        chart_positions[key] = (position.copy(), chart)
        return chart

    def midpoint(face_id, first, second):
        key = (min(first, second), max(first, second))
        owned = boundary_midpoints.get(key)
        if owned is not None:
            return owned
        domain = domains_by_face[face_id]
        a, b = mesh.nodes[first], mesh.nodes[second]
        if isinstance(domain, (CylindricalQuadDomain, ConicalQuadDomain, ParametricQuadDomain)):
            chart_a, chart_b = node_chart(face_id, first), node_chart(face_id, second)
            return np.asarray(domain.lift((.5*(chart_a[0]+chart_b[0]),
                                           .5*(chart_a[1]+chart_b[1]))), dtype=float)
        return .5 * (np.asarray(a) + np.asarray(b))

    sampled_by_nodes: dict[int, tuple[np.ndarray, Any]] = {}
    trial_cache = _RepairTrialCache(max(64, 2*len(mesh.shells)))

    def trial(face_id, corners, family, samples, *, coordinates_only=False):
        nodes = np.asarray([mesh.nodes[n] for n in corners] + [
            midpoint(face_id, corners[i], corners[(i+1) % len(corners)])
            for i in range(len(corners))], dtype=float)
        domain = domains_by_face[face_id]
        cache_key = None
        if (not isinstance(domain, PlanarQuadDomain) and type(geometry) is GeometryModel
                and evaluate_mapping is _REPAIR_NATIVE_MAPPING
                and getattr(geometry.face_local_uv, '__func__', None) is GeometryModel.face_local_uv
                and getattr(geometry.face_normal, '__func__', None) is GeometryModel.face_normal
                and getattr(geometry.face_point, '__func__', None) is GeometryModel.face_point):
            cache_key = (face_id, tuple(corners), family, samples.shape, samples.dtype.str, samples.tobytes(),
                         geometry.model_id, geometry.revision, tuple(sorted(np.geterr().items())))
            cached = trial_cache.get(cache_key, nodes)
            if cached is not None:
                return cached[0], nodes, cached[1]
        if isinstance(domain, PlanarQuadDomain):
            normal = np.asarray(domain.normal, dtype=float)
        else:
            centre = np.mean(nodes[:len(corners)], axis=0)
            frame = _quad_face_frame(geometry, domain)
            u, v = frame.face_local_uv(face_id, centre)
            normal = frame.face_normal(face_id, u, v)
        # The aspect scan uses only the rebuilt coordinates.  Preserve every
        # construction/conversion before admission and evaluate these same
        # arrays on fallback, rather than invoking owner protocols twice.
        if (coordinates_only and type(domain) is PlanarQuadDomain
                and _repair_coordinates_only_safe(nodes, normal, family)):
            return None, nodes, normal
        sampled = evaluate_mapping(nodes, family, samples, reference_normal=normal)
        quality = float(np.min(sampled.normalized_quality))
        if cache_key is not None:
            trial_cache.put(cache_key, nodes, quality, normal)
        # Keep the exact immutable trial array alive until its normal check.
        # A moved corner creates a new array, so no old mapping is reused.
        sampled_by_nodes[id(nodes)] = (nodes, sampled)
        if len(sampled_by_nodes) > 512:
            sampled_by_nodes.clear()
            sampled_by_nodes[id(nodes)] = (nodes, sampled)
        return quality, nodes, normal

    owner_normal_cache = {}

    def normal_key(face_id, nodes, family, samples, reference_normal):
        capability = getattr(geometry, 'supports_topology_face_batch', None)
        domain = domains_by_face[face_id]
        if (not _batch_initial_normals
                or np.geterr() != {'divide': 'warn', 'over': 'warn', 'under': 'ignore', 'invalid': 'warn'}
                or np.geterrcall() is not None
                or type(geometry) is not GeometryModel
                or type(domain) is not ParametricQuadDomain
                or evaluate_mapping is not _REPAIR_NATIVE_MAPPING
                or getattr(capability, '__func__', None) is not getattr(GeometryModel, 'supports_topology_face_batch', None)
                or getattr(domain.project, '__func__', None) is not _REPAIR_NATIVE_DOMAIN_PROJECT
                or getattr(domain.lift, '__func__', None) is not _REPAIR_NATIVE_DOMAIN_LIFT
                or not callable(capability) or not capability(face_id)
                or any(getattr(getattr(geometry, name), '__func__', None)
                       is not getattr(GeometryModel, name) for name in
                       ('face_local_uv', 'face_local_uv_many', 'face_normal',
                        'face_normal_many', 'face_point', 'evaluate_face_many',
                        'face_derivatives_many'))):
            return None
        return (face_id, id(domain), geometry.model_id, geometry.revision,
                tuple(sorted(np.geterr().items())), id(np.geterrcall()),
                family, samples.shape, samples.dtype.str, samples.tobytes(),
                nodes.shape, nodes.dtype.str, nodes.tobytes(),
                reference_normal.shape, reference_normal.dtype.str, reference_normal.tobytes())

    def prefetch_normals(face_id, elements):
        # At most16 initial cells. Publication is all-or-nothing, and cached
        # evidence is consumed only after the original per-cell cancellation.
        owner_normal_cache.clear()
        pending = []
        if normal_key(face_id, np.empty((0, 3)), 'Q8', quad_samples, np.empty(3)) is None:
            return
        try:
            cells = []
            for element in elements:
                body = mesh.quads.get(element)
                if body is None:
                    continue
                nodes = np.asarray([mesh.nodes[n] for n in body] + [
                    midpoint(face_id, body[i], body[(i+1) % len(body)])
                    for i in range(len(body))], dtype=float)
                cells.append((body, nodes))
            if not cells:
                return
            centres = np.asarray([np.mean(nodes[:len(body)], axis=0) for body, nodes in cells])
            centre_uv = geometry.face_local_uv_many(face_id, centres)
            for (body, nodes), uv in zip(cells, centre_uv):
                # Retain the original finite-difference scalar owner normal.
                normal = geometry.face_normal(face_id, *uv)
                key = normal_key(face_id, nodes, 'Q8', quad_samples, normal)
                if key is None:
                    return
                sampled = evaluate_mapping(nodes, 'Q8', quad_samples, reference_normal=normal)
                quality = float(np.min(sampled.normalized_quality))
                trial_key = (face_id, tuple(body), 'Q8', quad_samples.shape,
                             quad_samples.dtype.str, quad_samples.tobytes(),
                             geometry.model_id, geometry.revision, tuple(sorted(np.geterr().items())))
                trial_cache.put(trial_key, nodes, quality, normal)
                if np.any(np.linalg.norm(sampled.jacobian_vector, axis=1) <= 0.):
                    continue
                pending.append((key, sampled))
            if pending:
                points = np.concatenate([item[1].points for item in pending], axis=0)
                uv = geometry.face_local_uv_many(face_id, points)
                normals = geometry.face_normal_many(face_id, uv)
                offset = 0
                made = {}
                for key, sampled in pending:
                    count = len(sampled.points)
                    made[key] = (sampled, normals[offset:offset+count].copy())
                    offset += count
                owner_normal_cache.update(made)
        except (GeometryError, MeshError, ValueError, TypeError,
                FloatingPointError, np.linalg.LinAlgError):
            # Replay supported owner failures at their original cell, after
            # its cancellation callback, without exposing partial lookahead.
            owner_normal_cache.clear()
            trial_cache.entries.clear()
            sampled_by_nodes.clear()
            chart_positions.clear()

    def normal_error(face_id, nodes, family, samples, reference_normal):
        key = normal_key(face_id, nodes, family, samples, reference_normal)
        cached_normal = owner_normal_cache.get(key) if key is not None else None
        entry = sampled_by_nodes.get(id(nodes))
        sampled = (cached_normal[0] if cached_normal is not None else
                   entry[1] if entry is not None and entry[0] is nodes else
                   evaluate_mapping(nodes, family, samples,
                                    reference_normal=reference_normal))
        jacobians = np.asarray(sampled.jacobian_vector, dtype=float)
        lengths = np.linalg.norm(jacobians, axis=1)
        if np.any(lengths <= 0.0):
            return float("inf")
        domain = domains_by_face[face_id]
        if isinstance(domain, PlanarQuadDomain):
            owner_normals = np.broadcast_to(np.asarray(domain.normal, dtype=float),
                                            jacobians.shape)
        else:
            frame = _quad_face_frame(geometry, domain)
            batch_uv = getattr(frame, "face_local_uv_many", None)
            if cached_normal is not None:
                owner_normals = cached_normal[1]
            elif batch_uv is None:
                # ANYgeometry 0.4.3 did not yet expose this optional batch
                # API. Preserve the scalar owner result on that supported
                # dependency line.
                uv = np.asarray(
                    [frame.face_local_uv(face_id, point) for point in sampled.points],
                    dtype=float,
                ).reshape((-1, 2))
            else:
                uv = batch_uv(face_id, sampled.points)
            if cached_normal is None:
                owner_normals = frame.face_normal_many(face_id, uv)
        cosines = np.einsum("ij,ij->i", jacobians / lengths[:, None], owner_normals)
        return float(np.max(np.degrees(np.arccos(np.clip(cosines, -1.0, 1.0)))))

    repaired = []
    normal_splits = []
    unresolved = []
    relocated_for_split = []
    relocated_quads = []
    protected = {int(node) for chain in mesh.nodes_of_edge.values() for node in chain}
    protected.update(int(node) for node in protected_interior_nodes)
    protected.update(int(node) for node in protected_regular_nodes)
    face_of_cell = {int(element): int(face) for face, elements in mesh.elements_of_face.items()
                    for element in elements}
    next_element = max((*mesh.quads, *mesh.tris), default=-1) + 1
    for face_id, elements in list(mesh.elements_of_face.items()):
        replacement = []
        for element_index, element_id in enumerate(elements):
            body = mesh.quads.get(element_id)
            if body is None:
                replacement.append(element_id)
                continue
            if cancellation_check is not None:
                _check_cancellation(cancellation_check, "quad-first:quality-repair")
            if screen is not None:
                screen.advance(face_id, elements, element_index)
                if screen.is_clear(element_id, body):
                    replacement.append(element_id)
                    continue
            if element_index % _REPAIR_NORMAL_LOOKAHEAD == 0 and _batch_initial_normals:
                prefetch_normals(face_id, elements[element_index:element_index+_REPAIR_NORMAL_LOOKAHEAD])
            current, current_nodes, current_normal = trial(face_id, body, "Q8", quad_samples)
            current_normal_error = normal_error(
                face_id, current_nodes, "Q8", quad_samples, current_normal)
            needs_normal_repair = current_normal_error > _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES
            if current >= _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN and not needs_normal_repair:
                replacement.append(element_id)
                continue
            if element_id in regular_cell_set:
                # A regular footprint that fails the unchanged gates is a
                # concrete blocked-quality report, never a split or a move.
                unresolved.append((face_id, element_id, current))
                replacement.append(element_id)
                continue
            if allow_corner_relocation and isinstance(domains_by_face[face_id], PlanarQuadDomain):
                # A boundary-adjacent seed can leave one free quad corner too
                # close to a source arc or re-entrant corner.  Move only that
                # corner, and accept the move only when every incident mapping
                # already meets the full owner-normal and strict certificates.
                domain = domains_by_face[face_id]
                # Before the corners: with all of them protected, none is tried.
                accepted = False
                for node in body:
                    if node in protected:
                        continue
                    old = np.asarray(mesh.nodes[node], dtype=float).copy()
                    own_uv = node_chart(face_id, node)
                    local_length = max(float(np.linalg.norm(old-mesh.nodes[other]))
                                       for other in body if other != node)
                    neighborhood = tuple((owner, cell) for owner, cells in
                                         mesh.elements_of_face.items() for cell in cells
                                         if node in (mesh.quads.get(cell) or mesh.tris[cell]))
                    for fraction in (.1, .2, .3, .4, .5, .6):
                        if accepted:
                            break
                        for angle in range(16):
                            direction = np.asarray((np.cos(angle*np.pi/8),
                                                    np.sin(angle*np.pi/8)))
                            try:
                                candidate = np.asarray(domain.lift(tuple(
                                    own_uv + fraction*local_length*direction)), dtype=float)
                            except MeshError as _stage_error:
                                _preserve_stage_cancellation(_stage_error)
                                continue
                            mesh.nodes[node] = candidate
                            evidence = [(owner, cell, *trial(
                                owner, mesh.quads.get(cell) or mesh.tris[cell],
                                "Q8" if cell in mesh.quads else "T6",
                                quad_samples if cell in mesh.quads else tri_samples))
                                for owner, cell in neighborhood]
                            accepted = all(q >= _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN and
                                normal_error(owner, nodes,
                                             "Q8" if cell in mesh.quads else "T6",
                                             quad_samples if cell in mesh.quads else tri_samples,
                                             normal) <= _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES and
                                certify_mapping_validity(
                                    nodes, "Q8" if cell in mesh.quads else "T6",
                                    reference_normal=normal).status
                                is ValidityStatus.CERTIFIED_POSITIVE
                                for owner, cell, q, nodes, normal in evidence)
                            if accepted:
                                relocated_quads.append((face_id, element_id, node,
                                    float(np.linalg.norm(candidate-old)), current))
                                break
                            mesh.nodes[node] = old
                    if accepted:
                        replacement.append(element_id)
                        break
                if accepted:
                    continue
            choices = []
            for pair in (((body[0], body[1], body[2]), (body[0], body[2], body[3])),
                         ((body[0], body[1], body[3]), (body[1], body[2], body[3]))):
                evidence = [trial(face_id, tri, "T6", tri_samples) for tri in pair]
                score = min(item[0] for item in evidence)
                if score < _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN:
                    continue
                if needs_normal_repair and any(
                    normal_error(face_id, nodes, "T6", tri_samples, normal)
                    > _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES
                    for _, nodes, normal in evidence
                ):
                    continue
                if all(certify_mapping_validity(nodes, "T6", reference_normal=normal).status
                       is ValidityStatus.CERTIFIED_POSITIVE for _, nodes, normal in evidence):
                    choices.append((score, pair))
            if not choices and not needs_normal_repair:
                # A Q4 can put three consecutive corners nearly on a source
                # boundary. Its Q8 Jacobian then approaches zero at the middle
                # corner regardless of where the fourth corner is moved. A
                # diagonal split is viable only after the free corner moves
                # far enough into the owner chart. Try that move transactionally
                # against both proposed T6 cells and every incident neighbor.
                domain = domains_by_face[face_id]
                pairs = (((body[0], body[1], body[2]), (body[0], body[2], body[3])),
                         ((body[0], body[1], body[3]), (body[1], body[2], body[3])))
                for pair in pairs:
                    if choices:
                        break
                    common = set(pair[0]) & set(pair[1])
                    for node in sorted(common - protected):
                        old = np.asarray(mesh.nodes[node], dtype=float).copy()
                        own_uv = node_chart(face_id, node)
                        other_uv = np.mean([node_chart(face_id, other)
                                            for other in body if other != node], axis=0)
                        direction = own_uv - other_uv
                        if float(np.linalg.norm(direction)) <= 1e-14:
                            continue
                        local_length = max(float(np.linalg.norm(old-mesh.nodes[other]))
                                           for other in body if other != node)
                        for alpha in (1.0, 2.0, 4.0, 8.0):
                            try:
                                candidate = np.asarray(
                                    domain.lift(tuple(own_uv + alpha*direction)), dtype=float)
                            except MeshError as _stage_error:
                                _preserve_stage_cancellation(_stage_error)
                                continue
                            movement = float(np.linalg.norm(candidate-old))
                            if movement > .25*local_length:
                                continue
                            mesh.nodes[node] = candidate
                            evidence = [trial(face_id, tri, "T6", tri_samples)
                                        for tri in pair]
                            score = min(item[0] for item in evidence)
                            acceptable = score >= _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN and all(
                                certify_mapping_validity(nodes, "T6", reference_normal=normal).status
                                is ValidityStatus.CERTIFIED_POSITIVE and
                                normal_error(face_id, nodes, "T6", tri_samples, normal)
                                <= _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES
                                for _, nodes, normal in evidence)
                            if acceptable:
                                for neighbor, neighbor_body in (*mesh.quads.items(), *mesh.tris.items()):
                                    if neighbor == element_id or node not in neighbor_body:
                                        continue
                                    neighbor_face = face_of_cell[neighbor]
                                    is_quad = neighbor in mesh.quads
                                    q, nodes, normal = trial(
                                        neighbor_face, neighbor_body,
                                        "Q8" if is_quad else "T6",
                                        quad_samples if is_quad else tri_samples)
                                    if (q < _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN or
                                        normal_error(neighbor_face, nodes,
                                                     "Q8" if is_quad else "T6",
                                                     quad_samples if is_quad else tri_samples,
                                                     normal) > _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES or
                                        certify_mapping_validity(
                                            nodes, "Q8" if is_quad else "T6",
                                            reference_normal=normal).status
                                            is not ValidityStatus.CERTIFIED_POSITIVE):
                                        acceptable = False
                                        break
                            if acceptable:
                                choices.append((score, pair))
                                relocated_for_split.append(
                                    (face_id, element_id, node, movement, score))
                                break
                            mesh.nodes[node] = old
                        if choices:
                            break
            if not choices:
                unresolved.append((face_id, element_id, current))
                replacement.append(element_id)
                continue
            _, pair = max(choices, key=lambda item: item[0])
            del mesh.quads[element_id]
            mesh.tris[element_id] = pair[0]
            mesh.tris[next_element] = pair[1]
            face_of_cell[next_element] = face_id
            replacement.extend((element_id, next_element))
            repaired.append((face_id, element_id, next_element, current))
            if needs_normal_repair:
                normal_splits.append((face_id, element_id, current_normal_error))
            next_element += 1
        mesh.elements_of_face[face_id] = replacement
    incident = {}
    for face_id, elements in mesh.elements_of_face.items():
        for element_id in elements:
            body = mesh.quads.get(element_id)
            if body is None:
                body = mesh.tris[element_id]
            for node in body:
                incident.setdefault(int(node), set()).add((face_id, element_id))

    def quality(face_id, element_id, *, coordinates_only=False):
        body = mesh.quads.get(element_id)
        if body is not None:
            return trial(face_id, body, "Q8", quad_samples,
                         coordinates_only=coordinates_only)
        return trial(face_id, mesh.tris[element_id], "T6", tri_samples,
                     coordinates_only=coordinates_only)

    gauss, gauss_weights = np.polynomial.legendre.leggauss(8)

    def lengths(nodes, corner_count):
        values = []
        for index in range(corner_count):
            a, b, middle = nodes[index], nodes[(index+1) % corner_count], nodes[corner_count+index]
            tangent = (gauss-.5)[:, None]*a - 2*gauss[:, None]*middle + (gauss+.5)[:, None]*b
            values.append(float(gauss_weights @ np.linalg.norm(tangent, axis=1)))
        return values

    moved = []
    precert_moved = []
    for face_id, elements in mesh.elements_of_face.items():
        domain = domains_by_face[face_id]
        for element_id in elements:
            if element_id not in mesh.tris:
                continue
            before, initial_nodes, initial_normal = quality(face_id, element_id)
            strict_ok = (certify_mapping_validity(
                initial_nodes, "T6", reference_normal=initial_normal).status
                is ValidityStatus.CERTIFIED_POSITIVE)
            if before >= _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN and strict_ok:
                continue
            body = mesh.tris[element_id]
            if allow_corner_relocation and isinstance(domain, PlanarQuadDomain) and not strict_ok:
                # Exact source-arc midsides can invalidate a T6 even when its
                # sampled quality is acceptable. Resolve that before publishing
                # linear corners, so quadratic promotion need not move them.
                precert_done = False
                for index in range(3):
                    first, second = body[index], body[(index+1) % 3]
                    node = body[(index+2) % 3]
                    key = (min(first, second), max(first, second))
                    exact = boundary_midpoints.get(key)
                    if exact is None or node in protected:
                        continue
                    chord = .5*(np.asarray(mesh.nodes[first]) + np.asarray(mesh.nodes[second]))
                    direction = exact-chord
                    if float(np.linalg.norm(direction)) <= 1e-12:
                        continue
                    old = np.asarray(mesh.nodes[node], dtype=float).copy()
                    neighborhood = tuple(sorted(incident[node]))
                    local_length = max(float(np.linalg.norm(old-mesh.nodes[other]))
                                       for other in body if other != node)
                    for alpha in (.5, 1., 2., 3., 4., 6., 8., 12.):
                        candidate = old + alpha*direction
                        movement = float(np.linalg.norm(candidate-old))
                        if movement > .5*local_length:
                            continue
                        mesh.nodes[node] = candidate
                        evidence = [quality(owner, cell) for owner, cell in neighborhood]
                        precert_done = all(q >= _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN and
                            normal_error(owner, nodes, "Q8" if cell in mesh.quads else "T6",
                                quad_samples if cell in mesh.quads else tri_samples,
                                normal) <= _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES and
                            certify_mapping_validity(nodes, "Q8" if cell in mesh.quads else "T6",
                                reference_normal=normal).status is ValidityStatus.CERTIFIED_POSITIVE
                            for (owner, cell), (q, nodes, normal) in zip(neighborhood, evidence))
                        if precert_done:
                            precert_moved.append((face_id, element_id, node, movement))
                            break
                        mesh.nodes[node] = old
                    if precert_done:
                        break
                if precert_done:
                    continue
            for index, node in enumerate(body):
                if node in protected:
                    continue
                others = (body[(index+1) % 3], body[(index+2) % 3])
                old = np.asarray(mesh.nodes[node], dtype=float).copy()
                own_uv = node_chart(face_id, node)
                edge_uv = .5 * (node_chart(face_id, others[0])
                               + node_chart(face_id, others[1]))
                direction = own_uv - edge_uv
                local_length = max(float(np.linalg.norm(old-mesh.nodes[other])) for other in others)
                neighborhood = tuple(sorted(incident[node]))
                neighbours = sorted({other for owner, cell in neighborhood
                                     for other in (mesh.quads.get(cell) or mesh.tris[cell]) if other != node})
                centroid = np.mean([node_chart(face_id, other) for other in neighbours], axis=0)
                accepted = False
                for adjustment in (direction, centroid-own_uv):
                    for alpha in (.1, .25, .5, 1.0):
                        try:
                            candidate = np.asarray(domain.lift(tuple(own_uv + alpha*adjustment)), dtype=float)
                        except MeshError as _stage_error:
                            _preserve_stage_cancellation(_stage_error)
                            continue
                        if float(np.linalg.norm(candidate-old)) > .25*local_length:
                            continue
                        mesh.nodes[node] = candidate
                        evidence = [quality(owner, cell) for owner, cell in neighborhood]
                        accepted = all(q >= _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN and
                            normal_error(owner, nodes, "Q8" if cell in mesh.quads else "T6",
                                quad_samples if cell in mesh.quads else tri_samples,
                                normal) <= _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES and
                            certify_mapping_validity(nodes, "Q8" if cell in mesh.quads else "T6",
                                reference_normal=normal).status is ValidityStatus.CERTIFIED_POSITIVE
                            for (owner, cell), (q, nodes, normal) in zip(neighborhood, evidence))
                        if accepted:
                            moved.append((face_id, element_id, node, float(np.linalg.norm(candidate-old))))
                            break
                        mesh.nodes[node] = old
                    if accepted:
                        break
                else:
                    continue
                break
    aspect_moves = []
    for _pass in range(2):
        changed = False
        for face_id, elements in mesh.elements_of_face.items():
            domain = domains_by_face[face_id]
            for element_id in elements:
                body = mesh.quads.get(element_id)
                if body is None:
                    body = mesh.tris[element_id]
                if screen is not None and screen.is_clear(element_id, body):
                    continue
                _, nodes, _ = quality(face_id, element_id, coordinates_only=True)
                edge_lengths = lengths(nodes, len(body))
                ratio = max(edge_lengths) / min(edge_lengths)
                if ratio <= 20.0:
                    continue
                shortest = int(np.argmin(edge_lengths))
                ends = (body[shortest], body[(shortest+1) % len(body)])
                for node, other in ((ends[0], ends[1]), (ends[1], ends[0])):
                    if node in protected:
                        continue
                    old = np.asarray(mesh.nodes[node], dtype=float).copy()
                    own_uv = node_chart(face_id, node)
                    other_uv = node_chart(face_id, other)
                    direction = own_uv-other_uv
                    norm = float(np.linalg.norm(direction))
                    if norm <= 1e-14:
                        continue
                    delta = max(edge_lengths)/20.0-min(edge_lengths)
                    neighborhood = tuple(sorted(incident[node]))
                    accepted = False
                    for alpha in (1.0, 1.5, 2.0):
                        try:
                            candidate = np.asarray(domain.lift(tuple(own_uv+alpha*delta*direction/norm)), dtype=float)
                        except MeshError as _stage_error:
                            _preserve_stage_cancellation(_stage_error)
                            continue
                        if float(np.linalg.norm(candidate-old)) > .25*max(edge_lengths):
                            continue
                        mesh.nodes[node] = candidate
                        evidence = [quality(owner, cell) for owner, cell in neighborhood]
                        accepted = all(q >= _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN and
                            normal_error(owner, coords, "Q8" if cell in mesh.quads else "T6",
                                quad_samples if cell in mesh.quads else tri_samples,
                                normal) <= _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES and
                            max(lengths(coords, len(mesh.quads.get(cell) or mesh.tris[cell]))) /
                            min(lengths(coords, len(mesh.quads.get(cell) or mesh.tris[cell]))) <= 20.0 and
                            certify_mapping_validity(coords, "Q8" if cell in mesh.quads else "T6",
                                reference_normal=normal).status is ValidityStatus.CERTIFIED_POSITIVE
                            for (owner, cell), (q, coords, normal) in zip(neighborhood, evidence))
                        if accepted:
                            aspect_moves.append((face_id, element_id, node, float(np.linalg.norm(candidate-old))))
                            changed = True
                            break
                        mesh.nodes[node] = old
                    if accepted:
                        break
        if not changed:
            break
    blocked_triangles = []
    cavity_repairs = []
    if regular_cell_set:
        # Bounded local irregular-cavity repair (SmartMapped only).  With every
        # regular footprint frozen, a residual T3 beside a curved source edge
        # can fail the unchanged Jacobian floor because its exact owner midside
        # bulges relative to its height.  No boundary node or station moves and
        # no source segment is split.  For each blocked T3 the adjacent
        # NON-regular Q4 sharing an edge is united with it into a simple
        # pentagon; a vertex-mean centroid is inserted and the pair is replaced
        # by an oriented five-triangle fan.  The fan is committed only as a
        # complete pass: positive chart areas (star visibility), exact area
        # coverage and edge incidence, then, for EVERY new T6, the unchanged
        # Jacobian floor, owner-normal limit, strict certificate and the T3
        # minimum angle.  Source (boundary) midsides stay with
        # ``boundary_midpoints``; the new internal midsides are chords.  A failed
        # trial leaves the mesh untouched (nothing is mutated before the gates
        # pass) and the next adjacent quad is tried, up to a fixed bound.
        floor = _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN
        angle_floor = float(t3_minimum_angle)

        def gate_body(face_id, body):
            value, nodes, normal = trial(face_id, body, "T6", tri_samples)
            sound = (normal_error(face_id, nodes, "T6", tri_samples, normal)
                     <= _QUAD_FIRST_MAX_NORMAL_ERROR_DEGREES
                     and certify_mapping_validity(nodes, "T6", reference_normal=normal).status
                     is ValidityStatus.CERTIFIED_POSITIVE)
            return float(value), bool(sound and value >= floor)

        def triangle_min_angle(body):
            points = [np.asarray(mesh.nodes[node], dtype=float) for node in body[:3]]
            angles = []
            for index in range(3):
                first = points[(index + 1) % 3] - points[index]
                second = points[(index + 2) % 3] - points[index]
                denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
                if denominator <= 0.0:
                    return 0.0
                angles.append(float(np.degrees(np.arccos(np.clip(
                    float(np.dot(first, second)) / denominator, -1.0, 1.0)))))
            return min(angles)

        def cavity_edges(body):
            return [(min(body[index], body[(index + 1) % len(body)]),
                     max(body[index], body[(index + 1) % len(body)]))
                    for index in range(len(body))]

        # Edge adjacency is derived once for the whole mesh and updated only
        # when a fan is committed (no all-mesh scan per trial).
        edge_cells = {}
        for owner_face, elements in mesh.elements_of_face.items():
            for cell in elements:
                body = mesh.quads.get(cell) or mesh.tris.get(cell)
                if body is None:
                    continue
                for edge_key in cavity_edges(body):
                    edge_cells.setdefault(edge_key, []).append((owner_face, cell))

        def polygon_area(points):
            return 0.5 * float(sum(points[i][0] * points[(i + 1) % len(points)][1]
                                   - points[(i + 1) % len(points)][0] * points[i][1]
                                   for i in range(len(points))))

        def segments_cross(p, q, r, s):
            def side(a, b, c):
                return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            return (side(p, q, r) * side(p, q, s) < 0.0
                    and side(r, s, p) * side(r, s, q) < 0.0)

        def try_cavity(face_id, tri_cell, quad_cell, shared):
            nonlocal next_element
            domain = domains_by_face[face_id]
            if not isinstance(domain, PlanarQuadDomain):
                return None
            tri_body = mesh.tris[tri_cell]
            quad_body = mesh.quads[quad_cell]
            # Orient: the triangle traverses the shared edge t0 -> t1, so a
            # consistently oriented quad traverses it t1 -> t0.
            start = next((i for i in range(3)
                          if {tri_body[i], tri_body[(i + 1) % 3]} == set(shared)), None)
            if start is None:
                return None
            t0, t1, t2 = (tri_body[(start + step) % 3] for step in range(3))
            where = next((i for i in range(4)
                          if quad_body[i] == t1 and quad_body[(i + 1) % 4] == t0), None)
            if where is None:
                return None
            _q1, _q0, extra_a, extra_b = (quad_body[(where + step) % 4] for step in range(4))
            ring = (t0, extra_a, extra_b, t1, t2)
            if len(set(ring)) != 5:
                return None
            chart = [np.asarray(node_chart(face_id, node), dtype=float) for node in ring]
            area = polygon_area(chart)
            scale = max(max(float(np.linalg.norm(chart[i] - chart[(i + 1) % 5]))
                            for i in range(5)), 1.0e-300)
            # Chart area of the triangle (t0, t1, t2) plus the quad
            # (t1, t0, a, b): the cavity must cover exactly the old cells.
            old_area = (polygon_area([chart[0], chart[3], chart[4]])
                        + polygon_area([chart[3], chart[0], chart[1], chart[2]]))
            if area <= 1.0e-12 * scale * scale:
                return None
            # Simple pentagon: no two non-adjacent boundary edges cross.
            for i in range(5):
                for j in range(i + 2, 5):
                    if i == 0 and j == 4:
                        continue
                    if segments_cross(chart[i], chart[(i + 1) % 5],
                                      chart[j], chart[(j + 1) % 5]):
                        return None
            centroid = np.mean(chart, axis=0)
            fan_areas = [polygon_area([centroid, chart[i], chart[(i + 1) % 5]])
                         for i in range(5)]
            if (min(fan_areas) <= 1.0e-12 * scale * scale
                    or abs(sum(fan_areas) - area) > 1.0e-10 * area
                    or abs(area - old_area) > 1.0e-10 * area):
                return None
            try:
                lifted = np.asarray(domain.lift(tuple(float(v) for v in centroid)), dtype=float)
            except MeshError as _stage_error:
                _preserve_stage_cancellation(_stage_error)
                return None
            new_node = int(max(mesh.nodes)) + 1
            fan = tuple((new_node, ring[i], ring[(i + 1) % 5]) for i in range(5))
            incidence = {}
            for body in fan:
                for edge_key in cavity_edges(body):
                    incidence[edge_key] = incidence.get(edge_key, 0) + 1
            for i in range(5):
                if incidence.get((min(ring[i], ring[(i + 1) % 5]),
                                  max(ring[i], ring[(i + 1) % 5]))) != 1:
                    return None
                if incidence.get((min(new_node, ring[i]), max(new_node, ring[i]))) != 2:
                    return None
            mesh.nodes[new_node] = lifted
            states = [gate_body(face_id, body) for body in fan]
            angles = [triangle_min_angle(body) for body in fan]
            if not (all(state[1] for state in states)
                    and all(angle >= angle_floor for angle in angles)):
                mesh.nodes.pop(new_node, None)
                return None
            # Commit the complete pass.
            before_quality = quality(face_id, tri_cell)[0]
            for edge_key in cavity_edges(tri_body):
                edge_cells[edge_key].remove((face_id, tri_cell))
            for edge_key in cavity_edges(quad_body):
                edge_cells[edge_key].remove((face_id, quad_cell))
            del mesh.quads[quad_cell]
            mesh.tris[tri_cell] = fan[0]
            mesh.tris[quad_cell] = fan[1]
            made = [tri_cell, quad_cell]
            for body in fan[2:]:
                mesh.tris[next_element] = body
                mesh.elements_of_face[face_id].append(next_element)
                made.append(next_element)
                next_element += 1
            for cell, body in zip(made, fan):
                for edge_key in cavity_edges(body):
                    edge_cells.setdefault(edge_key, []).append((face_id, cell))
            protected.add(new_node)
            cavity_repairs.append({
                "face": int(face_id), "triangle": int(tri_cell), "quad": int(quad_cell),
                "polygon": [int(node) for node in ring], "node": int(new_node),
                "centroid_chart": [float(v) for v in centroid],
                "quality_before": float(before_quality),
                "quality_after": float(min(state[0] for state in states)),
                "min_angle": float(min(angles)),
                "cells": [int(cell) for cell in made],
            })
            return made

        blocked_queue = [
            (face_id, element_id)
            for face_id, elements in mesh.elements_of_face.items()
            for element_id in elements
            if element_id in mesh.tris and element_id not in regular_cell_set
            and quality(face_id, element_id)[0] < floor
        ]
        touched = set(blocked_queue)
        attempts = 0
        attempt_cap = max(24, 3 * len(blocked_queue))
        for face_id, tri_cell in blocked_queue:
            tri_body = mesh.tris.get(tri_cell)
            if tri_body is None or quality(face_id, tri_cell)[0] >= floor:
                continue
            trials = []
            for edge_key in cavity_edges(tri_body):
                neighbours = [item for item in edge_cells.get(edge_key, ())
                              if item[1] != tri_cell]
                if (len(neighbours) == 1 and neighbours[0][0] == face_id
                        and neighbours[0][1] in mesh.quads
                        and neighbours[0][1] not in regular_cell_set):
                    trials.append((neighbours[0][1], edge_key))
            for quad_cell, edge_key in sorted(trials):
                if attempts >= attempt_cap:
                    break
                if cancellation_check is not None:
                    _check_cancellation(cancellation_check, "quad-first:cavity-repair")
                attempts += 1
                made = try_cavity(face_id, tri_cell, quad_cell, edge_key)
                if made is not None:
                    touched.update((face_id, cell) for cell in made)
                    break
        unresolved[:] = [item for item in unresolved if item[1] in mesh.quads]
        # Residual triangles that the frozen-footprint repair could not lift to
        # the unchanged Jacobian floor are reported, not hidden.
        for face_id, element_id in sorted(touched):
            if element_id not in mesh.tris:
                continue
            value = quality(face_id, element_id)[0]
            if value < floor:
                blocked_triangles.append((face_id, element_id, float(value)))
    mesh.hybrid_diagnostics["quad_quality_repair"] = {
        "minimum_normalized_jacobian": _QUAD_FIRST_MIN_NORMALIZED_JACOBIAN,
        "split_quads": repaired,
        "normal_splits": normal_splits,
        "relocated_for_split": relocated_for_split,
        "relocated_quads": relocated_quads,
        "unresolved_quads": unresolved,
        "moved_nodes": moved,
        "precert_moved": precert_moved,
        "aspect_moves": aspect_moves,
        "protected_interior_nodes": tuple(sorted(int(node) for node in protected_interior_nodes)),
    }
    if regular_cell_set:
        mesh.hybrid_diagnostics["quad_quality_repair"]["regular_footprint_guard"] = {
            "regular_cells": len(regular_cell_set),
            "protected_regular_nodes": len({int(node) for node in protected_regular_nodes}),
            "blocked_triangles": blocked_triangles,
            "cavity_repairs": cavity_repairs,
        }
        if blocked_triangles:
            face_id, element_id, value = blocked_triangles[0]
            raise QuadQualityRejected(
                f"smart mapped repair is blocked: {len(blocked_triangles)} residual "
                f"triangle(s) remain below the normalized-Jacobian floor "
                f"{_QUAD_FIRST_MIN_NORMALIZED_JACOBIAN} with every regular rectangle "
                f"footprint ({len(regular_cell_set)}) frozen; first: face {face_id} "
                f"element {element_id} ({value!r})"
            )
    if unresolved:
        # Never publish an element the repair itself classified as failing.
        face_id, element_id, value = unresolved[0]
        raise QuadQualityRejected(
            f"quad-first repair left {len(unresolved)} element(s) below the "
            f"normalized-Jacobian floor {_QUAD_FIRST_MIN_NORMALIZED_JACOBIAN}; "
            f"first: face {face_id} element {element_id} ({value!r})"
        )


class _QuadFaceRefusalContext:
    """The face whose per-face quad-first stage is running, for refusal diagnostics only.

    ``raised`` holds (by identity) every exception the caller's cancellation callback
    raised during the call, so caller-owned exceptions are never annotated.
    """

    __slots__ = ("domain", "raised", "ringed")

    def __init__(self) -> None:
        self.domain: Any = None
        self.raised: list[BaseException] = []
        self.ringed = False

    def owns(self, error: BaseException) -> bool:
        """Whether ``error`` (or an exception it was raised from) came from the caller's callback.

        Identity checks only: no exception in the chain is tested for truth or equality.
        """
        if not self.raised:
            return False
        seen: list[BaseException] = []
        current: BaseException | None = error
        while current is not None and not any(current is item for item in seen):
            seen.append(current)
            if any(current is item for item in self.raised):
                return True
            following = current.__cause__
            current = current.__context__ if following is None else following
        return False

    def track(self, callback: "Callable[[str], Any] | None") -> "Callable[[str], Any] | None":
        """The callback unchanged in effect (same return value and exception), recording what it raises.

        A typed cancellation signal is passed through untouched: owners type-check it
        (``is_cancellation_signal``) and it reports by return value, never by raising.
        """
        if callback is None:
            return None
        from anygeometry import is_cancellation_signal

        if is_cancellation_signal(callback):
            return callback
        raised = self.raised

        def tracked(*args: Any, **kwargs: Any) -> Any:
            try:
                return callback(*args, **kwargs)
            except BaseException as error:
                raised.append(error)
                raise

        return tracked


def _quad_face_refusal_location(error: BaseException, domain: Any) -> "tuple[float, float, float] | None":
    """Lifted centroid of the refusal's chart points (failing cell or lost segments), or ``None``."""
    try:
        chart = getattr(error, "cell_uv", None)
        if chart is None:
            chart = getattr(error, "segment_uv", None)
        if chart is None:
            return None
        chart = np.asarray(chart, dtype=float)
        if chart.ndim != 2 or chart.shape[1] != 2 or len(chart) == 0:
            return None
        lifted = np.asarray([domain.lift(point) for point in chart], dtype=float)
        centroid = lifted.mean(axis=0)
        if centroid.shape != (3,) or not np.all(np.isfinite(centroid)):
            return None
        return tuple(float(value) for value in centroid)
    except Exception:  # diagnostics never replace the refusal
        return None


def _annotate_quad_face_refusal(error: MeshError, context: _QuadFaceRefusalContext) -> None:
    """Record the working face (and the failing cell's or lost segments' 3D centroid) on a per-face refusal.

    Diagnostics only and message-neutral: the exception keeps its type, cause and
    message (recovery records ``str(error)``, so a changed message would change a
    successful fallback result); it gains the attributes ``quad_first_face`` and
    ``quad_first_location`` (``None`` when unknown), set afresh on every raise.
    Callers (ANYfem) render them.  Exceptions from the caller's cancellation
    callback and refusals outside the per-face loop are untouched.
    """
    domain = context.domain
    if domain is None or _is_stage_cancellation(error) or context.owns(error):
        return
    try:
        face_id = int(domain.face_id)
    except Exception:
        return
    location = _quad_face_refusal_location(error, domain)
    try:
        error.quad_first_face = face_id
        error.quad_first_location = location
    except Exception:  # an exception type without an instance dict keeps its refusal
        return


def _quad_first_execute(geometry: GeometryModel, /, **options: Any) -> "HybridMeshResult":
    """Run :func:`_quad_first_execute_faces`; a refusal inside one face's stage records that face.

    Ring stations never add a refusal: when a ringed attempt is refused, the
    whole call is repeated without rings and says so.
    """
    check = options.get("cancellation_check")
    # Off when another route or a member rebuilds a shared line from its count.
    allow_rings = options.pop("allow_rings", True)
    fallback = None
    owner = (str(geometry.model_id), int(geometry.revision))
    while True:
        context = _QuadFaceRefusalContext()
        if check is not None:
            options["cancellation_check"] = context.track(check)
        try:
            result = _quad_first_execute_faces(
                geometry, _refusal_context=context,
                _ring_stations=allow_rings and fallback is None, **options)
        except MeshError as error:
            # Never retry the caller's own error or cancellation, nor over a
            # model that changed: the retry would hide the refusal.
            if (context.ringed and not context.owns(error)
                    and not _is_stage_cancellation(error)
                    and (str(geometry.model_id), int(geometry.revision)) == owner):
                fallback = str(error)
                continue
            from .quad.front import FrontNoCandidate, FrontRejected
            if isinstance(error, (FrontNoCandidate, FrontRejected, QuadQualityRejected)):
                error.quad_generation_failure = not context.owns(error) and not _is_stage_cancellation(error)
            _annotate_quad_face_refusal(error, context)
            raise
        if fallback is not None:
            result.mesh.hybrid_diagnostics["ring_stations_fallback"] = fallback
        return result


def _quad_first_execute_faces(
    geometry: GeometryModel,
    *,
    face_ids: tuple[int, ...],
    target_size: float,
    certification_mode: "CertificationMode",
    options: "QuadMeshingOptions",
    capabilities: "Any",
    order: str = "linear",
    refinements: tuple[Refinement, ...] = (),
    overrides: Mapping[int, int] | None = None,
    _canonical_stations: "Mapping[int, Sequence[float]] | None" = None,
    layout_policy: str = "existing",
    t3_minimum_angle: float = 15.0,
    t3_angle_action: str = "error",
    first_node_id: int = 0,
    cancellation_check: "Callable[[str], None] | None" = None,
    smart_mapped: "Any | None" = None,
    quality_retry: _QuadQualityRecovery | None = None,
    reserve_transition: bool = False,
    context_faces: "Sequence[int] | None" = None,
    _refusal_context: _QuadFaceRefusalContext | None = None,
    _ring_stations: bool = True,
    _all_quad_faces: frozenset[int] = frozenset(),
    _chart_triangles: frozenset[int] = frozenset(),
    _prefer_cylindrical_grid: bool = False,
    _annular_growth_limit: float = 1.5,
) -> "HybridMeshResult":
    """Execute the genuine PQ-M1 target-size planar quad route.

    Entity size overrides in ``refinements`` are plate-scoped: the one shared
    boundary-station registry takes each shared edge from the finest adjacent
    plate of ``context_faces`` (default: the selected faces), and every plate's
    seed, MCF and Q5 run at that plate's own target through a per-plate view of
    the field and registry.  Without entity sizes the plate view is the very
    same field and registry, so the ordinary route is unchanged.

    ``smart_mapped`` (a per-call ``anymesher.smart_mapped.SmartMappedRun``)
    selects the SmartMapped seed through an explicit argument and turns on the
    regular-rectangle footprint guard; ``None`` keeps the ordinary route.

    A shared exact boundary-station registry is captured first, then every face
    receives a fresh PQ2 seed consumed by the bounded PQ-M1 front driver.
    Q4 MCF and TinyAD remain available as direct adapters, but are not part of
    this public dataflow and are reported truthfully as NOT_INTEGRATED.
    """
    h = float(target_size)
    if not np.isfinite(h) or h <= 0.0:
        raise MeshError("quad-first target_size must be finite and positive")
    _check_cancellation(cancellation_check, "quad-first:seed")
    quad_face_ids = tuple(sorted(set(int(item) for item in face_ids)))
    if not quad_face_ids:
        raise MeshError("quad-first requires at least one selected face")
    quad_size_field = SizeField(
        geometry, h, tuple(refinements),
        active_faces=quad_face_ids if context_faces is None else tuple(context_faces),
    )

    for face_id in quad_face_ids:
        face = geometry.faces.get(face_id)
        if face is None:
            raise QuadPublicUnsupported(f"unknown quad-first face {face_id}")
        try:
            refuse_single_rim(geometry, face_id)
        except MeshError as exc:
            raise QuadPublicUnsupported(str(exc)) from exc
    cylinder_face_ids = tuple(
        face_id for face_id in quad_face_ids
        if isinstance(geometry.faces[face_id].surface, Cylinder)
    )
    cylindrical_bindings: dict[int, Any] = {}
    if cylinder_face_ids:
        from ._cylindrical_public import prepare_bindings

        try:
            cylindrical_bindings = timed_quad_call("qualification", prepare_bindings,
                geometry,
                cylinder_face_ids,
                NativeMeshingOptions(point_placement="frontal_delaunay"),
                cancellation_check=cancellation_check,
                # MESH-B A2: quad-first meshes a distinct face
                # parameterization in the certified support frame.
                support_frame_parameterizations=True,
            )
        except MeshError as exc:
            _preserve_stage_cancellation(exc)
            raise QuadPublicUnsupported(
                "quad-first public route requires planar or owner-qualified "
                f"cylindrical faces: {exc}"
            ) from exc
    domains_list: list[Any] = []
    geometry_family_by_face: dict[int, str] = {}
    try:
        for face_id in quad_face_ids:
            surface = geometry.faces[face_id].surface
            if isinstance(surface, Cylinder):
                binding = cylindrical_bindings.get(face_id)
                if binding is None:
                    raise QuadPublicUnsupported(
                        f"owner cylindrical binding unavailable for face {face_id}"
                    )
                domain = CylindricalQuadDomain.from_binding(
                    geometry, face_id, binding
                )
                family = "cylindrical"
            elif isinstance(surface, Cone):
                domain = ConicalQuadDomain.from_geometry(geometry, face_id)
                family = "conical"
            elif isinstance(surface, ExtrudedSurface):
                # A small curved child may satisfy a corner-only planar check
                # even though its exact owner support remains curved.
                domain = ParametricQuadDomain.from_geometry(geometry, face_id)
                family = "extruded"
            elif isinstance(surface, (RuledSurface, CoonsSurface)):
                boundary_map = getattr(geometry, "face_boundary_uv", None)
                known_sweep = (
                    isinstance(surface, CoonsSurface) and callable(boundary_map)
                    and boundary_map(face_id, geometry.faces[face_id].loop[0].edge, 0.) is not None
                )
                # A translational curved strip has coplanar corner vertices;
                # those corners cannot qualify its curved owner as a plane.
                if known_sweep:
                    domain = ParametricQuadDomain.from_geometry(geometry, face_id)
                    family = "coons"
                else:
                    try:
                        domain = PlanarQuadDomain.from_geometry(geometry, face_id)
                        family = "planar"
                    except MeshError as _stage_error:
                        _preserve_stage_cancellation(_stage_error)
                        domain = ParametricQuadDomain.from_geometry(geometry, face_id)
                        family = "ruled" if isinstance(surface, RuledSurface) else "coons"
            else:
                domain = PlanarQuadDomain.from_geometry(geometry, face_id)
                family = "planar"
            domains_list.append(domain)
            geometry_family_by_face[face_id] = family
        domains = tuple(domains_list)
    except MeshError as exc:
        _preserve_stage_cancellation(exc)
        raise QuadPublicUnsupported(str(exc)) from exc
    junction = None
    if (reserve_transition and order == "linear" and layout_policy == "adaptive"
            and not overrides and not _canonical_stations and not refinements
            and not _all_quad_faces and not _chart_triangles):
        from .quad.opening_sizes import skew_junction
        junction = skew_junction(geometry, domains, cancellation_check)
    planned_sizes = {}
    transition_options = {"skew_junction": True} if junction else {}
    if quality_retry is not None:
        from .quad.opening_sizes import plan_opening_sizes
        quad_size_field, planned_sizes = plan_opening_sizes(
            geometry, domains, quad_size_field, quality_retry, cancellation_check,
            crossing=smart_mapped is not None and junction == "crossing")
        opening_faces = frozenset(d.face_id for d in domains
                                  if d.hole_edge_uses and d.face_id in planned_sizes)
        quality_retry = replace(quality_retry, faces=quality_retry.faces | opening_faces)
        if smart_mapped is not None:
            smart_mapped.growth_faces = quality_retry.faces
            smart_mapped.junction_band = junction == "branch"
    registry_overrides = overrides
    if smart_mapped is not None:
        # SmartMapped boundary profile: internally derived arc divisions enter
        # the registry before any seeding; the same rule serves both orders.
        # Ordinary (non-SmartMapped) routes keep ``overrides`` untouched.
        registry_overrides = smart_mapped.boundary_overrides(
            geometry, domains, h, size_field=quad_size_field, overrides=overrides)
    # Coordinate the first adaptive seed on compound outlines, where fixed
    # opposing rows can otherwise miss a reentrant corner.
    transition_budget = 0
    from .quad._polygon_chart import needs_fitted_rows
    polygon = any(needs_fitted_rows(d) for d in domains)
    if ((not quad_size_field.is_uniform or polygon)
            and not geometry.attachments
            and not registry_overrides and not planned_sizes):
        if smart_mapped is None and reserve_transition and quality_retry is None:
            from .quad.seed import _FINE_CANDIDATE_BUDGET
            transition_budget = _FINE_CANDIDATE_BUDGET
        elif smart_mapped is not None and (
                (quality_retry is not None and not polygon)
                or (quality_retry is None and reserve_transition and polygon)):
            transition_budget = smart_mapped.transition_budget
    registry = timed_quad_call("boundary_stations", BoundaryStationRegistry.for_domains,
        geometry, domains, h, size_field=quad_size_field,
        overrides=registry_overrides,
        _canonical_stations=_canonical_stations,
        _independent_refined_counts=not quad_size_field.is_uniform,
        _adaptive_independent_counts=layout_policy == "adaptive",
        _transition_budget=transition_budget,
        _all_quad_faces=_all_quad_faces,
        _prefer_cylindrical_grid=(_prefer_cylindrical_grid or bool(_chart_triangles)),
        _annular_growth_limit=_annular_growth_limit,
        _ring_stations=_ring_stations and smart_mapped is None,
        _cancellation_check=cancellation_check,
    )
    if _chart_triangles and not set(quad_face_ids) <= registry.graded_faces | registry.strip_faces:
        from .quad._graded_grid import SharedGridUnavailable
        raise SharedGridUnavailable
    if _refusal_context is not None:
        _refusal_context.ringed = bool(registry.ring_edges)
    if smart_mapped is not None:
        smart_mapped.record_boundary_divisions(registry)
        if quality_retry is not None:
            smart_mapped.continue_strip_rows(
                domains, registry, quad_size_field, quality_retry.options.max_element_growth,
                cancellation_check)

    point_seed_cuts: dict[int, tuple[float, float]] = {}
    point_attachment_face_id: int | None = None
    # Frame of point_seed_cuts on the attachment face (face_query_frame).
    point_attachment_frame: Any = geometry
    if options.quality_model == "shape_jacobian":
        point_attachments = [
            item for item in geometry.attachments.values()
            if str(item.target_kind) == "face"
            and int(item.target_id) in quad_face_ids
            and str(item.kind) == "member_through_face"
            and len(item.target_parameters) == 2
            and all(parameter.is_point and 0.0 < parameter.start < 1.0
                    for parameter in item.target_parameters)
        ]
        if len(point_attachments) == 1:
            item = point_attachments[0]
            owner = next(domain for domain in domains
                         if domain.face_id == int(item.target_id))
            if len(owner.edge_uses) != 4 or owner.hole_edge_uses:
                raise QuadPublicUnsupported(
                    "interior member attachment point seed requires a four-sided owner face without holes"
                )
            owner_edges = {edge for edge, _ in owner.edge_uses}
            # On sufficiently resolved directly connected patches, the same
            # source-chart grid keeps both sides of the point load comparable
            # to the structured Q8 reference. At coarse sizes its mandatory
            # four-cell star would oversample the short chart direction.
            for domain in domains:
                if domain.face_id == owner.face_id or len(domain.edge_uses) != 4 or domain.hole_edge_uses:
                    continue
                if not owner_edges.intersection(edge for edge, _ in domain.edge_uses):
                    continue
                if min(source_chart_axis_lengths(geometry, domain, shortest=True)) >= 4.0 * h:
                    point_seed_cuts[domain.face_id] = (.5, .5)
            cut = tuple(parameter.start for parameter in item.target_parameters)
            point_attachment_frame = _quad_face_frame(geometry, owner)
            if point_attachment_frame is not geometry:
                # MESH-B A2: attachment parameters stay in the face frame (owner
                # contract). The seed works in the support frame, so carry the
                # same physical anchor over into support coordinates.
                anchor = geometry.face_point(int(item.target_id), *cut)
                cut = tuple(point_attachment_frame.face_local_uv(int(item.target_id), anchor))
            point_seed_cuts[int(item.target_id)] = cut
            point_attachment_face_id = int(item.target_id)


    global_nodes: dict[int, np.ndarray] = {}
    node_of_vertex: dict[int, int] = {}
    global_node_of_station: dict[BoundaryStationKey, int] = {}
    station_objects: dict[BoundaryStationKey, Any] = {}
    for edge_id in sorted(registry.chains):
        for station in registry.chain(edge_id, True):
            station_objects.setdefault(station.key, station)
    station_keys = sorted(
        station_objects,
        key=lambda key: (0 if key.kind == "vertex" else 1, int(key.entity_id), int(key.divisions), int(key.ordinal)),
    )
    for global_id, key in enumerate(station_keys, start=first_node_id):
        station = station_objects[key]
        global_node_of_station[key] = global_id
        global_nodes[global_id] = np.asarray(station.position, dtype=float)
        if key.kind == "vertex":
            node_of_vertex[int(key.entity_id)] = global_id

    quads: dict[int, tuple[int, ...]] = {}
    tris: dict[int, tuple[int, ...]] = {}
    elements_of_face: dict[int, list[int]] = {}
    face_driver: dict[int, dict[str, Any]] = {}
    face_validation: dict[int, dict[str, Any]] = {}
    published_cells: dict[int, dict[int, int]] = {}
    source_boundaries = {}
    face_q4: dict[int, dict[str, Any]] = {}
    face_q5: dict[int, dict[str, Any]] = {}
    transition_original_xyz: dict[int, np.ndarray] = {}
    transition_face_states: dict[int, Any] = {}
    boundary_parameters: dict[int, dict[int, float]] = {}
    projected_rims = {}
    # One mesh invocation sees many identical, geometry-derived integer MCF
    # instances. Reuse only validated successful answers from earlier faces.
    q4_solution_cache: dict[tuple[Any, Any], Any] = {}
    q5_budget_total = min(int(options.max_local_optimizations), 8)
    if quality_retry is not None:
        q5_budget_total = max(0, q5_budget_total - quality_retry.previous_worker_calls)
    q5_budget_remaining = q5_budget_total
    # Local transition search needs positive headroom but makes no worker
    # calls. Keep the last unit available across both assembly attempts.
    reserve = int(reserve_transition and smart_mapped is None and q5_budget_total > 0 and len(domains) > 1
                  and all(type(d) is PlanarQuadDomain for d in domains))
    next_node_id = first_node_id + len(global_nodes)
    next_element_id = 0

    refusal = _QuadFaceRefusalContext() if _refusal_context is None else _refusal_context

    def record_opening_failure(error, domain, *, aligned, status):
        # Final physical refusal can occur on the seed or after assembly
        # repairs. In either case charge all work spent up to that gate.
        import os
        if (quality_retry is None and getattr(error, "cell_uv", None)
                and domain.hole_edge_uses and all(type(d) is PlanarQuadDomain for d in domains)
                and (smart_mapped is not None or
                     (q5_budget_remaining and not aligned and (reserve or status != "DISABLED")
                      and os.environ.get("ANYMESH_Q5_DISABLE_WORKER") != "1"))):
            error._opening_failure = (domain.face_id, q5_budget_total - q5_budget_remaining,
                                      frozenset(face_validation))
            if reserve:
                error._transition_faces = _moved_quad_faces(face_q5)

    def face_seed_registry(domain):
        face_h = quad_size_field.face_target(domain.face_id)
        # The registry (and its shared canonical chains) is one for the call;
        # a plate with its own target sees it under that target.
        return face_h, (
            registry if face_h == h else replace(registry, target_size=float(face_h))
        )

    def rim_batches(domain):
        from .quad.seed import rim_projection_batches
        face_h, face_registry = face_seed_registry(domain)
        return rim_projection_batches(
            domain, face_registry, face_h, station_objects, layout_policy=layout_policy,
            source_aligned_cut=point_seed_cuts.get(domain.face_id))

    # Opt-in (ANYMESHER_PROJECTION_WORKERS): independent owner projection
    # batches of exact cylindrical rims, computed ahead and consumed one-shot
    # by the unchanged sequential seeding below. None keeps the serial path.
    projection_replies = None
    from ._projection_options import requested_workers  # stdlib only; disabled/invalid loads nothing else
    if smart_mapped is None and requested_workers() >= 2:
        from ._projection_batches import prefetch_rim_projections
        projection_replies = prefetch_rim_projections(
            geometry, domains, rim_batches,
            poll=lambda label: _check_cancellation(cancellation_check, label))

    for domain in domains:
        refusal.domain = domain
        _check_cancellation(cancellation_check, "quad-first:face-seed")
        # The ordinary adaptive route (no SmartMapped seed builder) also admits
        # split-edge rectangles as a station-conforming tensor and freezes any
        # admitted regular tensor through Q5; every other face keeps the
        # unchanged adaptive seed. The explicit existing layout is untouched.
        seed_extra = {"edge_aligned": True} if (
            smart_mapped is None and layout_policy == "adaptive"
            and isinstance(domain, PlanarQuadDomain)
        ) else {}
        if (smart_mapped is None and (domain.face_id in _all_quad_faces
                or domain.face_id in registry.graded_faces or domain.face_id in registry.strip_faces)):
            seed_extra["all_quad"] = True
        if (domain.face_id in planned_sizes and seed_extra.get("edge_aligned")
                and not domain.hole_edge_uses):
            # Preserve the rectangular seed's station fractions and aspect
            # checks. Coons interpolation is only for oblique neighbors.
            from .quad.opening_sizes import has_oblique_corner
            seed_extra["_fit_neighbor"] = has_oblique_corner(domain)
        rim_rows = {}
        if smart_mapped is None and type(domain) in (CylindricalQuadDomain, ConicalQuadDomain):
            seed_extra["_rim_projections"] = station_objects, rim_rows
            if projection_replies is not None and type(domain) is CylindricalQuadDomain:
                seed_extra["_projection_replies"] = projection_replies
        face_h, face_registry = face_seed_registry(domain)
        face_field = quad_size_field.face_view(domain.face_id)
        seed = timed_quad_call("seeding",
            build_planar_quad_seed if smart_mapped is None else smart_mapped.seed_builder,
            geometry,
            domain.face_id,
            face_h,
            domain=domain,
            registry=face_registry,
            size_field=face_field,
            source_aligned_cut=point_seed_cuts.get(domain.face_id),
            layout_policy=layout_policy,
            cancellation_check=cancellation_check,
            **seed_extra,
        )
        # Recorded before MCF/front/Q5 can touch the resident state.
        edge_aligned_record = ({
            "boundary_stations": len(seed.station_to_node),
            "interior_points": len(seed.state.nodes) - len(seed.station_to_node),
            "tensor_cells": len(seed.state.cells),
        } if getattr(seed, "edge_aligned", False) else None)
        complete_pairs = 0
        if domain.face_id in _all_quad_faces:
            from .quad.mcf_seed import pair_complete_seed
            complete_pairs = pair_complete_seed(seed.state, cancellation_check)
        q4_report = timed_quad_call("optimization", optimize_q4_seed_mcf,
            seed.state,
            target_size=face_h,
            cancellation_check=cancellation_check,
            size_field=face_field,
            domain=domain,
            validated_solution_cache=q4_solution_cache,
        )
        face_q4[domain.face_id] = q4_report.to_dict()
        if domain.face_id in _all_quad_faces:
            face_q4[domain.face_id]["complete_seed_pairs"] = complete_pairs
        if smart_mapped is not None:
            # Optimization-only pins: seed rectangle nodes are protected for the
            # front and Q5 only; released before the unchanged validator below.
            smart_mapped.protect_optimization_pins(domain.face_id, seed.state)
        driven = timed_quad_call("front", run_planar_quad_driver,
            seed,
            options,
            allow_recovery=True,
            cancellation_check=cancellation_check,
        )
        state = driven.state
        flip_report = timed_quad_call("front", improve_residual_triangles,
            state, cancellation_check=cancellation_check,
        )
        recover_face = (quality_retry is not None
                        and (domain.face_id in quality_retry.faces
                             or domain.face_id in quality_retry.transition_faces)
                        and edge_aligned_record is None)
        q5_report = timed_quad_call("optimization", optimize_quad_state,
            state,
            target_size=face_h,
            # A station-conforming tensor has no irregular node to improve;
            # freezing its regular interior keeps every grid line on its
            # boundary stations, so neither Q5 nor transition smoothing runs.
            max_local_optimizations=(0 if edge_aligned_record is not None
                                     else q5_budget_remaining - reserve),
            cancellation_check=cancellation_check,
            size_field=face_field,
            domain=domain,
            t3_minimum_angle=t3_minimum_angle,
            t3_angle_action=t3_angle_action,
            # Both requested orders share this linear corner mesh; smoothing
            # precedes quadratic promotion and its unchanged mapping gates.
            linear_transition_quality=edge_aligned_record is None and not recover_face,
            **transition_options,
        )
        q5_budget_remaining = max(0, q5_budget_remaining - q5_report.worker_calls)
        if recover_face and q5_budget_remaining > 0:
            # Recovery replaces the usual transition pass on rejected faces.
            # Run while SmartMapped footprint pins are still active. Keep
            # the optimizer status and the ordinary full-shell rollback veto.
            import os
            if os.environ.get("ANYMESH_Q5_DISABLE_WORKER") != "1":
                from .quad.transition_smoothing import smooth_planar_transitions
                transition = smooth_planar_transitions(
                    state, domain, budget=q5_budget_remaining,
                    cancellation_check=cancellation_check,
                    t3_minimum_angle=t3_minimum_angle, t3_angle_action=t3_angle_action,
                    recovery_policy=quality_retry.options,
                    **transition_options)
                transition["stage"] = "explicit_quality_recovery"
                original = transition.pop("_original_positions", ())
                q5_report = replace(q5_report, transition_quality=transition,
                                    transition_original_positions=original)
        if smart_mapped is not None:
            # Seed -> MCF -> front -> flips -> Q5 must not have dissolved or
            # moved any regular rectangle (fail closed, never repaired later).
            smart_mapped.audit_state(domain.face_id, state, "front_q5")
            # The validator requires protected nodes to be exactly the geometry
            # stations: release only the recorded extras (verified unchanged).
            smart_mapped.release_optimization_pins(domain.face_id, state)
        if domain.face_id in _chart_triangles:
            from .quad._graded_grid import triangulate_grid
            state = triangulate_grid(state, cancellation_check)
        try:
            validation = timed_quad_call("front_validation", validate_planar_quad_result,
                state, face=domain.face_id, reference_area=seed.discrete_area, seed=seed,
                t3_minimum_angle=t3_minimum_angle, t3_angle_action=t3_angle_action,
            )
        except QuadQualityRejected as error:
            record_opening_failure(error, domain, aligned=edge_aligned_record is not None,
                                   status=q5_report.status)
            raise
        face_driver[domain.face_id] = driven.report.to_dict()
        face_driver[domain.face_id]["residual_flips"] = flip_report.to_dict()
        face_driver[domain.face_id]["seed_triangulation_backend"] = (
            seed.triangulation.actual_backend
        )
        if layout_policy == "adaptive":
            face_driver[domain.face_id]["layout_seed"] = {
                "boundary_stations": len(seed.station_to_node),
                "interior_points": len(seed.state.nodes) - len(seed.station_to_node),
                "targeted_reseed_points": seed.targeted_reseed_count,
            }
        if edge_aligned_record is not None:
            face_driver[domain.face_id]["edge_aligned_seed"] = edge_aligned_record
        q5_face_report = q5_report.to_dict()
        q5_face_report["resident_moved_node_ids"] = list(q5_face_report["moved_node_ids"])
        face_q5[domain.face_id] = q5_face_report
        face_validation[domain.face_id] = validation.to_dict()

        local_to_global: dict[int, int] = {}
        station_for_local = {
            int(local): key for key, local in seed.station_to_node.items()
        }
        for local_node in sorted(int(node) for node in state.nodes):
            key = station_for_local.get(local_node)
            lifted = np.asarray(domain.lift(state.position(local_node)), dtype=float)
            if key is not None:
                global_id = global_node_of_station.get(key)
                if global_id is None:
                    raise MeshError(f"boundary station {key!r} was not preallocated")
                existing = global_nodes[global_id]
                scale = max(
                    1.0,
                    float(np.max(np.abs(existing))),
                    float(np.max(np.abs(lifted))),
                )
                if not np.allclose(
                    existing, lifted, rtol=0.0, atol=1.0e-10 * scale
                ):
                    raise MeshError(
                        f"shared boundary station {key!r} has inconsistent lifted coordinates"
                    )
                # Only reuse a literal bounded owner projection, after the
                # source lift check above. Scope by face even on shared seams.
                # Both consumers compare XYZ on reuse. Interior corners and
                # every new midside still require independent verification.
                receipt = rim_rows.get(key)
                if (receipt is not None and receipt[0] == tuple(existing)
                        and receipt[1] == tuple(state.position(local_node))):
                    projected_rims[domain.face_id, global_id] = receipt
                local_to_global[local_node] = global_id
            else:
                global_id = next_node_id
                next_node_id += 1
                global_nodes[global_id] = lifted
                local_to_global[local_node] = global_id

        for edge_id, _ in (use for loop in (domain.edge_uses, *domain.hole_edge_uses)
                           for use in loop):
            parameters = boundary_parameters.setdefault(edge_id, {})
            for station in face_registry.chain(edge_id, True):
                local = seed.station_to_node.get(station.key)
                if local is None:
                    raise MeshError("quality repair boundary station was not present in its face seed")
                node = local_to_global[local]
                if node != global_node_of_station[station.key]:
                    raise MeshError("quality repair boundary station has inconsistent global identity")
                value = float(station.parameter)
                if node in parameters and parameters[node] != value:
                    raise MeshError("quality repair shared station has inconsistent source parameters")
                parameters[node] = value

        face_q5[domain.face_id]["moved_node_ids"] = [
            local_to_global[int(node)]
            for node in face_q5[domain.face_id]["resident_moved_node_ids"]
        ]
        if q5_report.transition_original_positions:
            original_uv = dict(q5_report.transition_original_positions)
            transition_face_states[domain.face_id] = (state, seed, original_uv)
            transition = face_q5[domain.face_id]["transition_quality"]
            transition["global_moved_node_ids"] = [local_to_global[node] for node in original_uv]
            for local_node, position in original_uv.items():
                transition_original_xyz[local_to_global[local_node]] = np.asarray(domain.lift(position), dtype=float)

        face_elements: list[int] = []
        element_of_local_cell: dict[int, int] = {}
        published_cells[domain.face_id] = element_of_local_cell
        for local_cell in sorted(int(cid) for cid in state.cells):
            body = tuple(
                local_to_global[int(node)] for node in state.cell(local_cell)
            )
            element_id = next_element_id
            next_element_id += 1
            element_of_local_cell[local_cell] = element_id
            kind = state.cell_kind(local_cell)
            if kind == "Q4":
                quads[element_id] = body
            elif kind == "T3":
                tris[element_id] = body
            else:
                raise MeshError(
                    f"quad-first final cell {local_cell} has kind {kind!r}"
                )
            face_elements.append(element_id)
        source_boundaries[domain.face_id] = {
            tuple(sorted((local_to_global[a], local_to_global[b])))
            for a, b in seed.triangulation.boundary_segments
        }
        elements_of_face[domain.face_id] = face_elements
        if smart_mapped is not None:
            smart_mapped.bind_face(
                domain.face_id, state, element_of_local_cell,
                local_to_global, global_nodes,
            )
        domain.assert_current(geometry)
    refusal.domain = None

    nodes_of_edge: dict[int, list[int]] = {}
    for edge_id in sorted(registry.chains):
        chain_nodes: list[int] = []
        for station in registry.chain(edge_id, True):
            global_id = global_node_of_station.get(station.key)
            if global_id is None:
                raise MeshError(
                    f"canonical boundary station {station.key!r} was not published"
                )
            chain_nodes.append(global_id)
        nodes_of_edge[int(edge_id)] = chain_nodes

    mesh = Mesh(
        geometry_model_id=getattr(geometry, "model_id", None),
        geometry_revision=getattr(geometry, "revision", None),
        nodes=global_nodes,
        quads=quads,
        tris=tris,
        node_of_vertex=node_of_vertex,
        nodes_of_edge=nodes_of_edge,
        elements_of_face=elements_of_face,
        order="linear",
    )
    if transition_original_xyz:
        from .quad.transition_smoothing import adjudicate_assembled_transition
        mesh.declared_plate_junction_edges = _topology_plate_junction_edges(mesh, geometry)
        transition_audit = adjudicate_assembled_transition(
            mesh, transition_original_xyz, cancellation_check,
            **transition_options)
        if not transition_audit["accepted"]:
            # Restore only this pass. The saved coordinates are post-Q5, so
            # earlier TinyAD moves and every connectivity/owner record remain.
            mesh.nodes.update(transition_original_xyz)
            for face_id, (state, seed, original_uv) in transition_face_states.items():
                tx = state.transaction()
                for node, position in original_uv.items():
                    tx.move_node(node, position)
                tx.commit()
                face_validation[face_id] = validate_planar_quad_result(
                    state, face=face_id, reference_area=seed.discrete_area, seed=seed,
                    t3_minimum_angle=t3_minimum_angle, t3_angle_action=t3_angle_action).to_dict()
                transition = face_q5[face_id]["transition_quality"]
                transition.update(status="ROLLED_BACK_FULL_SHELL",
                    attempted_moved_node_ids=transition["moved_node_ids"],
                    moved_node_ids=[], global_moved_node_ids=[], max_displacement=0.,
                    final_excess=transition["initial_excess"])
        for face_id in transition_face_states:
            face_q5[face_id]["transition_quality"]["assembled_shell"] = dict(transition_audit)
        transition_face_states.clear()
    for face_id, validation_record in face_validation.items():
        validation_record["t3_angle_warning_cells"] = [
            published_cells[face_id][cell]
            for cell in validation_record["t3_angle_warning_cells"]
        ]
    protected_interior_nodes = ()
    if options.quality_model == "shape_jacobian":
        if point_attachment_face_id is not None:
            anchor_xyz = np.asarray(point_attachment_frame.face_point(
                point_attachment_face_id,
                *point_seed_cuts[point_attachment_face_id],
            ), dtype=float)
            owner_elements = mesh.elements_of_face[point_attachment_face_id]
            owner_corners = {
                int(node) for element_id in owner_elements
                for node in mesh.corners_of(element_id)
            }
            anchors = tuple(node for node in owner_corners
                            if float(np.linalg.norm(mesh.nodes[node] - anchor_xyz)) <= 1e-10)
            if len(anchors) != 1:
                raise MeshError("quad-first point seed did not publish one exact attachment anchor")
            protected_interior_nodes = anchors
        if smart_mapped is None:
            timed_quad_call("repair", _repair_quad_first_quality,
                mesh, geometry, {domain.face_id: domain for domain in domains},
                cancellation_check=cancellation_check,
                protected_interior_nodes=protected_interior_nodes,
                allow_corner_relocation=layout_policy == "adaptive",
                boundary_parameters=boundary_parameters,
                projected_rims=projected_rims,
            )
        else:
            smart_mapped.audit_mesh("before_repair", mesh)
            timed_quad_call("repair", _repair_quad_first_quality,
                mesh, geometry, {domain.face_id: domain for domain in domains},
                cancellation_check=cancellation_check,
                protected_interior_nodes=protected_interior_nodes,
                allow_corner_relocation=layout_policy == "adaptive",
                protected_regular_nodes=smart_mapped.protected_nodes(),
                regular_cells=smart_mapped.regular_cells(),
                t3_minimum_angle=t3_minimum_angle,
                boundary_parameters=boundary_parameters,
            )
    if smart_mapped is not None:
        smart_mapped.audit_mesh("after_repair", mesh)
    for sheet_id, sheet in geometry.sheets.items():
        mesh.elements_of_sheet[int(sheet_id)] = sorted(
            {
                int(element_id)
                for face_use_id in sheet.face_use_ids
                for element_id in mesh.elements_of_face.get(
                    int(geometry.face_uses[face_use_id].face_id), ()
                )
            }
        )
    mesh.declared_plate_junction_edges = _topology_plate_junction_edges(
        mesh, geometry
    )
    mesh.hybrid_diagnostics["high_order_geometry"] = {"status": "NOT_APPLICABLE", "reports": []}
    if order == "quadratic":
        adaptive_corners = ({node: np.asarray(position, dtype=float).copy()
                             for node, position in mesh.nodes.items()}
                            if layout_policy == "adaptive" else None)
        timed_quad_call("promotion_including_validation", _promote_quad_first_quadratic,
            mesh,
            geometry,
            target_size=h,
            domains_by_face={domain.face_id: domain for domain in domains},
            cancellation_check=cancellation_check,
            protected_interior_nodes=protected_interior_nodes,
            strip_faces=registry.strip_faces,
            boundary_parameters=boundary_parameters,
            projected_rims=projected_rims,
        )
        if adaptive_corners is not None and any(
            not np.array_equal(mesh.nodes[node], position)
            for node, position in adaptive_corners.items()
        ):
            raise MeshError(
                "adaptive quad-first quadratic promotion changed linear corner coordinates"
            )
    if smart_mapped is not None:
        smart_mapped.audit_mesh("final", mesh)
    repair = mesh.hybrid_diagnostics.get("quad_quality_repair", {})
    changed = any(repair.get(key) for key in (
        "split_quads", "normal_splits", "relocated_for_split", "relocated_quads",
        "moved_nodes", "precert_moved", "aspect_moves",
    )) or repair.get("regular_footprint_guard", {}).get("cavity_repairs")
    if (changed or mesh.hybrid_diagnostics.get("quadratic_promotion", {}).get("repair_count")
            or certification_mode is CertificationMode.STRICT):
        from .quad.state import QuadMeshState
        from collections import Counter

        for domain in domains:
            _check_cancellation(cancellation_check, "quad-first:final-quality")
            face = domain.face_id
            cells = {e: mesh.corners_of(e) for e in mesh.elements_of_face[face]}
            incidence = Counter(tuple(sorted((body[i-1], node)))
                                for body in cells.values() for i, node in enumerate(body))
            if {side for side, count in incidence.items() if count == 1} != source_boundaries[face]:
                raise MeshError(f"final boundary changed on face {face}")
            nodes = {n for body in cells.values() for n in body}
            positions = {n: domain.project(mesh.nodes[n]) for n in sorted(nodes)}
            final = QuadMeshState(nodes=positions, cells=cells)
            refusal.domain = domain
            try:
                face_validation[face] = validate_planar_quad_result(
                    final, face=face, reference_area=face_validation[face]["reference_area"],
                    t3_minimum_angle=t3_minimum_angle, t3_angle_action=t3_angle_action,
                ).to_dict()
            except QuadQualityRejected as error:
                record_opening_failure(error, domain, aligned="edge_aligned_seed" in face_driver[face],
                                       status=face_q5[face]["status"])
                raise
            refusal.domain = None
    q4_reports = tuple(face_q4.values())
    q4_statuses = tuple(str(item["status"]) for item in q4_reports)
    if any(status == "APPLIED" for status in q4_statuses):
        q4_status = "APPLIED"
    elif any(status == "UNAVAILABLE_SKIPPED" for status in q4_statuses):
        q4_status = "UNAVAILABLE_SKIPPED"
    elif any(status == "NO_MATCH" for status in q4_statuses):
        q4_status = "NO_MATCH"
    else:
        q4_status = "NO_ELIGIBLE"
    q4_diagnostics = {
        "status": q4_status,
        "candidate_components": sum(int(item["candidate_components"]) for item in q4_reports),
        "eligible_components": sum(int(item["eligible_components"]) for item in q4_reports),
        "solved_components": sum(int(item["solved_components"]) for item in q4_reports),
        "worker_calls": sum(int(item["worker_calls"]) for item in q4_reports),
        "applied_pairs": sum(int(item["applied_pairs"]) for item in q4_reports),
        "initial_t3": sum(int(item["initial_t3"]) for item in q4_reports),
        "final_t3": sum(int(item["final_t3"]) for item in q4_reports),
        "initial_q4": sum(int(item["initial_q4"]) for item in q4_reports),
        "final_q4": sum(int(item["final_q4"]) for item in q4_reports),
        "skipped_large": sum(int(item["skipped_large"]) for item in q4_reports),
        "skipped_unbalanced": sum(int(item["skipped_unbalanced"]) for item in q4_reports),
        "skipped_nonbipartite": sum(int(item["skipped_nonbipartite"]) for item in q4_reports),
        "skipped_infeasible": sum(int(item["skipped_infeasible"]) for item in q4_reports),
        "skipped_component_cap": sum(int(item["skipped_component_cap"]) for item in q4_reports),
        "component_sizes": [
            int(value)
            for item in q4_reports
            for value in item["component_sizes"]
        ],
        "arc_counts": [
            int(value)
            for item in q4_reports
            for value in item["arc_counts"]
        ],
        "added_q4_ids_by_face": {
            int(face_id): list(item["added_q4_ids"])
            for face_id, item in face_q4.items()
        },
        "generation_by_face": {
            int(face_id): {
                "before": int(item["generation_before"]),
                "after": int(item["generation_after"]),
            }
            for face_id, item in face_q4.items()
        },
        "selected_pairs_by_face": {
            int(face_id): list(item["selected_pairs"])
            for face_id, item in face_q4.items()
        },
        "total_cost": sum(int(item["total_cost"]) for item in q4_reports),
        "component_bounds": (
            list(q4_reports[0]["component_bounds"]) if q4_reports else []
        ),
        "faces": face_q4,
    }

    q5_reports = tuple(face_q5.values())
    q5_statuses = tuple(str(item["status"]) for item in q5_reports)
    if any(status == "APPLIED" for status in q5_statuses):
        q5_status = "APPLIED"
    elif q5_statuses and all(status == "DISABLED" for status in q5_statuses):
        q5_status = "DISABLED"
    elif any(status == "UNAVAILABLE_SKIPPED" for status in q5_statuses):
        q5_status = "UNAVAILABLE_SKIPPED"
    elif any(status == "NOIMPROVE" for status in q5_statuses):
        q5_status = "NOIMPROVE"
    else:
        q5_status = "NO_ELIGIBLE"
    q5_diagnostics = {
        "status": q5_status,
        "eligible_nodes": sum(int(item["eligible_nodes"]) for item in q5_reports),
        "attempts": sum(int(item["attempts"]) for item in q5_reports),
        "applied": sum(int(item["applied"]) for item in q5_reports),
        "worker_calls": sum(int(item["worker_calls"]) for item in q5_reports),
        "objective_initial_sum": sum(float(item["objective_initial_sum"]) for item in q5_reports),
        "objective_final_sum": sum(float(item["objective_final_sum"]) for item in q5_reports),
        "moved_node_ids": [node for item in q5_reports for node in item["moved_node_ids"]],
        "max_displacement": max((float(item["max_displacement"]) for item in q5_reports), default=0.0),
        "worker_statuses": [status for item in q5_reports for status in item["worker_statuses"]],
        "budget": q5_budget_total,
        "budget_cap": 8,
        "faces": face_q5,
    }

    if quality_retry is not None:
        if planned_sizes:
            q5_diagnostics["planned_face_sizes"] = planned_sizes
        q5_diagnostics["previous_worker_calls"] = quality_retry.previous_worker_calls
        q5_diagnostics["quality_recovery"] = (
            "smart_mapped_background" if smart_mapped is not None else "planar_transition"
        )
    angle_warning_count = sum(
        int(item["t3_angle_warning_count"]) for item in face_validation.values()
    )
    mesh.hybrid_diagnostics.update(
        {
            "route": (
                "quad-first-parametric-curved"
                if any(value in {"ruled", "coons"} for value in geometry_family_by_face.values())
                else (
                    "quad-first-conical"
                    if "conical" in geometry_family_by_face.values()
                    else (
                        "quad-first-cylindrical"
                        if "cylindrical" in geometry_family_by_face.values()
                        else "quad-first"
                    )
                )
            ),
            "geometry_family_by_face": dict(geometry_family_by_face),
            "quad_first_api": "public/1",
            "seed_mode": options.seed_mode,
            "layout_policy": layout_policy,
            "orientation": options.orientation,
            "quality_model": options.quality_model,
            "line_search": options.line_search,
            "front": {"faces": face_driver},
            "validation": {"faces": face_validation},
            "t3_angle_rule": {
                "minimum_angle": t3_minimum_angle,
                "action": t3_angle_action,
                "warning_count": angle_warning_count,
            },
            "certifiable": angle_warning_count == 0,
            "q4": q4_diagnostics,
            "q5": q5_diagnostics,
        }
    )
    if smart_mapped is not None:
        mesh.hybrid_diagnostics["meshing_strategy"] = "smart_mapped"
        mesh.hybrid_diagnostics["smart_mapped"] = smart_mapped.report()

    face_strategy_label = "quad_first" if smart_mapped is None else "smart_mapped"
    strategy_by_face = {
        face_id: ("chart_triangles" if face_id in _chart_triangles else face_strategy_label)
        for face_id in quad_face_ids
    }
    triangulation_backend_by_face = {
        face_id: {"backend": strategy_by_face[face_id], "q4": face_q4[face_id]["status"]}
        for face_id in quad_face_ids
    }
    if capabilities is None:
        capability_dict: dict[str, Any] = {}
    elif getattr(capabilities, "to_dict", None) is not None:
        capability_dict = capabilities.to_dict()
    else:
        capability_dict = dict(capabilities)
    if any(value in {"cylindrical", "conical"} for value in geometry_family_by_face.values()):
        capability_dict["unsupported_scope"] = (
            "unqualified_curved",
            "Q9+",
        )
    provisional = HybridMeshResult(
        mesh=mesh,
        strategy_by_face=strategy_by_face,
        triangulation_backend_by_face=triangulation_backend_by_face,
        preflight=({"capability": capability_dict},),
        connectivity=None,
        audit_report=None,
        certification_mode=certification_mode,
        certifiable=angle_warning_count == 0,
    )
    def _validate(candidate: Any) -> None:
        if not isinstance(candidate, HybridMeshResult):
            raise MeshError(
                "quad-first provisional result is not a HybridMeshResult"
            )
        if not candidate.mesh.quads and not (
                _chart_triangles == frozenset(quad_face_ids) and candidate.mesh.tris):
            raise QuadQualityRejected("quad-first result exposed no quad elements")
        coords = np.asarray(list(candidate.mesh.nodes.values()), dtype=float)
        if coords.size == 0 or not np.all(np.isfinite(coords)):
            raise MeshError(
                "quad-first result exposed a non-finite or empty mesh"
            )
        for domain in domains:
            domain.assert_current(geometry)
        registry.assert_current(geometry)

    return publish_atomically(
        provisional,
        validate=_validate,
        cancellation_check=cancellation_check,
        publish=lambda published: published,
    )

def _candidate_s3_record_is_stale(
    record: Mapping[str, Any],
    mesh: Mesh,
    source_geometry: GeometryModel,
) -> bool:
    """Return whether a candidate's qualified-S3 record no longer matches it.

    A selected candidate's admission record is publishable only when it
    describes exactly the mesh being published: candidate swaps, shell
    repairs, or any other mutation invalidate an earlier record.
    """

    try:
        recorded_elements = sorted(
            int(value) for value in record["element_ids"]
        )
        recorded_revision = int(
            (record.get("authority_model") or {})["source_revision"]
        )
    except (KeyError, TypeError, ValueError):
        return True
    return (
        recorded_elements != sorted(int(value) for value in mesh.tris)
        or recorded_revision != int(source_geometry.revision)
    )


def _prune_native_recombination_nodes(mesh: Mesh) -> int:
    """Discard inactive T6 diagonal midsides after recombination, keeping IDs.

    Native MeshCore retains inactive triangles for its recombination receipts.
    Their internal diagonal midsides are not Q8 nodes. Final publication must
    not expose these as free, unconnected degrees of freedom. Keep every node
    referenced by an element, coupling or public geometry/member/grid binding.
    """
    referenced = set(mesh.node_of_vertex.values())
    for table in (mesh.quads, mesh.tris, mesh.beams, mesh.nodes_of_edge,
                  mesh.offset_nodes_of_edge, mesh.nodes_of_member):
        for nodes in table.values():
            referenced.update(map(int, nodes))
    for coupling in mesh.couplings.values():
        referenced.add(int(coupling.beam_node))
        referenced.update(map(int, coupling.plate_nodes))
    for grid in mesh.grid_of_face.values():
        referenced.update(map(int, np.asarray(grid).ravel()))
    for grids in mesh.block_grids_of_face.values():
        for grid in grids:
            referenced.update(map(int, np.asarray(grid).ravel()))
    discarded = mesh.nodes.keys() - referenced
    for node in discarded:
        del mesh.nodes[node]
    return len(discarded)


def _finalize_hybrid_candidate(
    candidate: _HybridCandidateContext,
    *,
    structured_layout: StructuredLayoutReport | None = None,
    structured_options: StructuredMeshingOptions | None = None,
    publication_stage: str = "hybrid generation complete",
    runtime: Mapping[str, Any] | None = None,
    phase_sources: Sequence[Mapping[str, float]] | None = None,
    cancellation_check: Callable[[str], None] | None = None,
) -> HybridMeshResult:
    """Finalize and publish exactly one selected hybrid mesh candidate.

    Connectivity is applied here, once, to the candidate's own working mesh;
    every selected shell repair (deferred-S3 qualification, junction
    growth repair) has already been completed on that mesh, so the
    published couplings refer to the repaired coordinates and elements
    and no S3 shell edit occurs after the final couplings or the final
    quality validation.
    Source-association remapping, final quality/admission validation, and the
    publication freshness check all run before the result is returned, so no
    incomplete candidate can escape the public API.
    """

    # The existing source-association remapper reconstructs registry parameters
    # by closest-point projection. Curvilinear authority requires declared,
    # owner-qualified source-parameter transport before that route can admit it.
    from ._material_region_binding import (face_requires_curvilinear, generation_curvilinear_faces,
                                          curvilinear_reference_candidates)
    curvilinear_generation = bool(curvilinear_reference_candidates(candidate.mesh)) or (
        bool(getattr(candidate.mesh, 'tris', {}) or getattr(candidate.mesh, 'quads', {}))
        and bool(generation_curvilinear_faces(candidate.working_geometry, candidate.working_geometry.faces)))
    if curvilinear_generation:
        # Labels are not authority to select a proximity-based remapper.
        # Validate retained actual cells before any repair or publication.
        from .material_source_transfer import _validated_curvilinear_reference_uv
        from .s3_production import _element_face_map
        _element_face_map(candidate.mesh)
        _validated_curvilinear_reference_uv(candidate.working_geometry, candidate.mesh)
        if candidate.defer_qualified_s3:
            raise MeshError('deferred curvilinear S3 repair requires fresh owner cell qualification')
    curvilinear_faces = tuple(face for face, cells in candidate.mesh.elements_of_face.items()
            if cells and face_requires_curvilinear(candidate.working_geometry, face))
    identity_curvilinear = bool(curvilinear_faces) and (
        candidate.source_geometry is candidate.working_geometry
        and set(candidate.source_to_final_faces) == set(candidate.source_geometry.faces)
        and all(tuple(children) == (face,) for face, children in candidate.source_to_final_faces.items())
        and set(candidate.source_to_final_edges) == set(candidate.source_geometry.edges)
        and all(tuple(children) == (edge,) for edge, children in candidate.source_to_final_edges.items()))
    clone_curvilinear = bool(curvilinear_faces) and (
        candidate.source_geometry is not candidate.working_geometry
        and set(candidate.source_to_final_faces) == set(candidate.source_geometry.faces)
        and all(tuple(children) == (face,) for face, children in candidate.source_to_final_faces.items())
        and set(candidate.source_to_final_edges) == set(candidate.source_geometry.edges)
        and all(tuple(children) == (edge,) for edge, children in candidate.source_to_final_edges.items()))
    if curvilinear_faces and not (identity_curvilinear or clone_curvilinear):
        raise MeshError('NURBS source association remapping requires qualified source-parameter transport')
    mesh = candidate.mesh
    geometry = candidate.working_geometry
    source_geometry = candidate.source_geometry
    phase_seconds = candidate.phase_seconds
    track = candidate.runtime if runtime is None else dict(runtime)
    qualified_s3_record = candidate.qualified_s3_record
    if candidate.defer_qualified_s3:
        # Qualify in working geometry BEFORE connectivity: no S3 shell
        # edit may occur after the final couplings or after the final
        # quality validation, so this is the last shell mutation of
        # finalization.
        qualified_s3_started = perf_counter()
        _check_cancellation(
            cancellation_check, "qualified S3 production preparation start"
        )
        mesh, qualified_s3_record = prepare_qualified_s3_mesh(
            mesh, geometry
        )
        qualified_s3_record["authority_model"].update(
            {
                "source_model_id": str(source_geometry.model_id),
                "source_revision": int(source_geometry.revision),
            }
        )
        _check_cancellation(
            cancellation_check, "qualified S3 production preparation complete"
        )
        phase_seconds["qualified_s3_preparation"] = (
            perf_counter() - qualified_s3_started
        )
    connectivity_started = perf_counter()
    _check_cancellation(cancellation_check, "hybrid connectivity start")
    for element_id in (*mesh.quads, *mesh.tris, *mesh.beams):
        mesh.activity.setdefault(int(element_id), 1.0)
    connectivity_counts = new_operation_counts()
    with operation_counts_scope(connectivity_counts):
        connectivity = candidate.pipeline.apply_connectivity(mesh)
    merge_operation_counts(
        track.setdefault("operation_counts", {}), connectivity_counts
    )
    if candidate.structured_report is not None or structured_layout is not None:
        # Connectivity reports retain the established first-record conflict
        # and refusal diagnostics. Publication requires that every equation
        # actually materialized belongs to the final repaired mesh.
        beam_nodes = {node for nodes in mesh.beams.values() for node in nodes}
        shell_nodes = {node for nodes in mesh.shells.values() for node in nodes}
        for record_id, coupling in mesh.couplings.items():
            if (
                coupling.beam_node not in beam_nodes
                or not set(coupling.plate_nodes).issubset(shell_nodes)
            ):
                raise MeshError(
                    f"selected hybrid candidate coupling {record_id} "
                    "does not reference the final beam and shell mesh"
                )
    phase_seconds["structural_connectivity"] = (
        perf_counter() - connectivity_started
    )
    if mesh.is_quadratic and "native" in candidate.source_strategies.values():
        _check_cancellation(cancellation_check, "native inactive node cleanup")
        cleanup_started = perf_counter()
        track["discarded_inactive_native_nodes"] = _prune_native_recombination_nodes(mesh)
        phase_seconds["native_inactive_node_cleanup"] = perf_counter() - cleanup_started
    track["connectivity_application_count"] = (
        int(track.get("connectivity_application_count", 0)) + 1
    )
    candidate.view.assert_current(geometry)
    audit_report, certifiable = _audit_geometry(
        geometry,
        candidate.certification_mode,
        change_set=candidate.change_set,
        policy=candidate.audit_policy,
    )
    mapped_working_elements = {
        int(element_id)
        for face_id in candidate.mapped_faces
        for element_id in mesh.elements_of_face.get(face_id, ())
    }
    if candidate.preparation_report is not None:
        # These generated joint identities belong to the working model. Check
        # its final shell incidence before associations are remapped to source IDs.
        from ._joint_coverage import require_joint_coverage
        prepared_joints = candidate.preparation_report.declared_face_connection_edges
        if prepared_joints:
            from ._joint_coverage import JointCoverageError
            joint_edges = set()
            for original in prepared_joints:
                mapped = candidate.prepared_to_final_edges.get(original)
                if not mapped:
                    raise JointCoverageError(f"prepared joint edge {original} lost its mapping")
                joint_edges.update(mapped)
            active_faces = {face for original in candidate.source_faces
                            for face in candidate.source_to_final_faces[original]}
            require_joint_coverage(geometry, mesh, sorted(joint_edges), active_faces,
                                   region_owners=candidate.region_owners,
                                   region_interior=candidate.region_interior)
        if candidate.region_owners and mesh.is_quadratic:
            for family, elements in (("T6", mesh.tris), ("Q8", mesh.quads)):
                _check_cancellation(cancellation_check, f"planar imprint {family} validity")
                _validate_promoted_element_family(mesh.nodes, elements, family)
            candidate.extra_diagnostics["planar_imprint"]["positive_mappings"] = (
                len(mesh.tris) + len(mesh.quads))
        mesh.declared_plate_junction_edges = _prepared_plate_junction_edges(
            mesh,
            candidate.preparation_report,
            candidate.prepared_to_final_edges,
        )
    if not clone_curvilinear and not identity_curvilinear and (
        candidate.preparation_report is not None
        or candidate.structured_report is not None
    ):
        working_backend_diagnostics = candidate.triangulation_backend_by_face
        remap_prepared_mesh_associations(
            mesh,
            source_geometry,
            geometry,
            source_to_working_faces=candidate.source_to_final_faces,
            source_to_working_edges=candidate.source_to_final_edges,
        )
        triangulation_backend_by_face = _source_backend_diagnostics(
            {
                face_id: candidate.source_to_final_faces[face_id]
                for face_id in candidate.source_faces
            },
            candidate.source_strategies,
            working_backend_diagnostics,
        )
        boundary_registry = _published_boundary_registry(source_geometry, mesh)
    else:
        triangulation_backend_by_face = candidate.triangulation_backend_by_face
        boundary_registry = candidate.boundary_registry
    mesh.declared_plate_junction_edges = tuple(
        sorted(
            set(mesh.declared_plate_junction_edges)
            | set(_topology_plate_junction_edges(mesh, source_geometry))
        )
    )
    # Freeze the source associations only after adding shared plate junctions.
    if clone_curvilinear:
        from .material_source_transfer import _publish_identity_source_transfer
        mesh.boundary_registry = candidate.boundary_registry
        boundary_registry = _publish_identity_source_transfer(
            source_geometry, geometry, mesh, candidate.boundary_registry)
        if qualified_s3_record is not None:
            from .material_source_transfer import _qualify_identity_source_s3
            qualified_s3_record = _qualify_identity_source_s3(source_geometry, geometry, mesh)
    if candidate.preparation_report is not None:
        mesh.automatic_intersections = (
            candidate.preparation_report.face_connections
        )
        mesh.automatic_beam_connections = len(connectivity.actions)
    structured_report = candidate.structured_report
    if structured_report is not None:
        quality = _structured_quality_report(
            mesh,
            structured_report.plan.options,
        )
        metrics = regularity_metrics(
            mesh,
            target_size=candidate.target_size,
            minimum_size_ratio=(
                structured_report.plan.options.minimum_size_ratio
            ),
            maximum_size_ratio=(
                structured_report.plan.options.maximum_size_ratio
            ),
            mapped_element_ids=mapped_working_elements,
        )
        structured_report = replace(
            structured_report,
            quality=quality,
            metrics=metrics,
        )
        if not quality["accepted"]:
            raise MeshError(
                "structured quality regressed between candidate selection "
                f"and publication: {_quality_rejection_message(quality)}"
            )
    else:
        structured_report = structured_layout
        if structured_layout is not None and structured_options is not None:
            final_quality = _structured_quality_report(
                mesh, structured_options
            )
            if not final_quality["accepted"]:
                raise MeshError(
                    "selected fallback violates the structured quality "
                    "policy after finalization: "
                    f"{_quality_rejection_message(final_quality)}"
                )
    if (
        qualified_s3_record is not None
        and _candidate_s3_record_is_stale(
            qualified_s3_record, mesh, source_geometry
        )
    ):
        # Invariant: the published admission record describes exactly
        # the final shell.  Deferred-S3 qualification, junction repair,
        # and every other shell mutation completed before connectivity,
        # so a stale record here is an impossible state, not a repair
        # opportunity.
        raise MeshError(
            "qualified-S3 admission record does not describe the "
            "published shell"
        )
    preparation_payload = _preparation_payload(
        candidate.preparation_report,
        structured_report,
        candidate.source_to_final_faces,
        candidate.source_to_final_edges,
        source_model_id=str(source_geometry.model_id),
    )
    if qualified_s3_record is not None:
        preparation_payload["qualified_s3"] = qualified_s3_record
    mesh.structural_preparation = preparation_payload
    strategies = dict(candidate.source_strategies)
    result = HybridMeshResult(
        mesh=mesh,
        strategy_by_face=strategies,
        triangulation_backend_by_face=triangulation_backend_by_face,
        preflight=candidate.preflight,
        connectivity=connectivity,
        audit_report=audit_report,
        certification_mode=candidate.certification_mode,
        certifiable=certifiable,
        structured_layout=structured_report,
        structural_preparation=candidate.preparation_report,
        route_receipt=build_route_receipt(triangulation_backend_by_face),
    )
    runtime_phase_seconds: dict[str, float] = {}
    for source in (
        (phase_seconds,) if phase_sources is None else tuple(phase_sources)
    ):
        for key, value in source.items():
            runtime_phase_seconds[key] = (
                runtime_phase_seconds.get(key, 0.0) + float(value)
            )
    for key, value in track.get("phase_seconds", {}).items():
        runtime_phase_seconds[key] = (
            runtime_phase_seconds.get(key, 0.0) + float(value)
        )
    mesh.hybrid_diagnostics = {
        "requested_target_size": candidate.target_size,
        "complex_geometry": {
            "strategy_ladder": [
                "mapped_or_structured",
                "native",
                "detached_decomposition",
                "qualified_gmsh",
            ],
            "component_candidate_budget": 6,
            "source_face_count": len(candidate.source_faces),
            "final_face_count": len(candidate.faces),
            "declared_junction_edge_count": len(
                candidate.final_declared_junction_edges
            ),
            "source_strategy_by_face": {
                str(face_id): candidate.source_strategies[face_id]
                for face_id in sorted(candidate.source_strategies)
            },
        },
        "strategy_by_face": dict(strategies),
        "triangulation_backend_by_face": {
            int(face_id): _stable_diagnostic_record(values)
            for face_id, values in triangulation_backend_by_face.items()
        },
        "geometry_model_id": str(source_geometry.model_id),
        "geometry_revision": int(source_geometry.revision),
        "certification_mode": candidate.certification_mode.value,
        "certifiable": bool(certifiable),
        "preflight_count": len(candidate.preflight),
        "structured_layout_status": (
            None if structured_report is None else structured_report.status
        ),
        "structured_plan_hash": (
            None if structured_report is None
            else structured_report.plan.plan_hash
        ),
        "structured_quality": (
            None if structured_report is None
            else structured_report.to_dict()["quality"]
        ),
        "structural_preparation_hash": (
            None
            if candidate.preparation_report is None
            else candidate.preparation_report.preparation_hash
        ),
        "qualified_s3_preparation": (
            None
            if qualified_s3_record is None
            else {
                "contract_id": qualified_s3_record["contract_id"],
                "element_count": len(qualified_s3_record["element_ids"]),
                "formulation_id": qualified_s3_record["formulation_id"],
                "legacy_fallback": qualified_s3_record["legacy_fallback"],
                "status": qualified_s3_record["status"],
            }
        ),
        "reused_prepared_working_copy": candidate.reuse_prepared_working_copy,
        "phase_seconds": dict(phase_seconds),
        "completed_phases": sorted(phase_seconds),
        "runtime": {
            "candidate_count": int(track.get("candidate_count", 1)),
            "connectivity_application_count": int(
                track.get("connectivity_application_count", 0)
            ),
            "operation_counts": dict(track.get("operation_counts") or {}),
            "phase_seconds": runtime_phase_seconds,
        },
    }
    mesh.hybrid_diagnostics.update(candidate.extra_diagnostics)
    if candidate.final_cylindrical_repairs:
        mesh.hybrid_diagnostics[
            'cylindrical_shared_boundary_final_repair'
        ] = candidate.final_cylindrical_repairs
    mesh.boundary_registry = boundary_registry
    candidate.publication_guard(publication_stage, mesh, boundary_registry, cancellation_check)
    return result


from .approximation_policy import _resolve_public_approximation


@_stage_scope
def validate_mesh_quality(
    geometry: GeometryModel | None,
    mesh: Mesh,
    *,
    quality_options: StructuredMeshingOptions | Mapping[str, Any] | None = None,
    cancellation_check: Callable[[str], None] | None = None,
) -> dict[str, Any] | None:
    """Validate final mesh quality without changing its producer or grid.

    None requests no validation. The returned report grants no geometry,
    source-transfer or solver-admission authority. A live geometry is required
    when a cancellation callback needs source guarding.
    """
    if quality_options is None:
        return None
    options = StructuredMeshingOptions.create(quality_options)
    if cancellation_check is not None:
        if geometry is None:
            raise MeshError("quality callback requires live geometry")
        from ._authored_component_stage import _mesh_digest
        from ._material_region_binding import boundary_registry_pin
        view = GeometryMeshingView(geometry)
        mesh_pin = _mesh_digest(mesh)
        registry = getattr(mesh, "boundary_registry", None)
        registry_pin = None if registry is None else boundary_registry_pin(registry)
        def poll(phase):
            _check_cancellation(cancellation_check, phase)
            view.assert_current()
            if (_mesh_digest(mesh) != mesh_pin
                    or getattr(mesh, "boundary_registry", None) is not registry
                    or (registry is not None and boundary_registry_pin(registry) != registry_pin)):
                raise MeshError("mesh or registry changed during quality callback")
        poll("mesh quality validation start")
    report = _structured_quality_report(mesh, options)
    if cancellation_check is not None:
        poll("mesh quality validation complete")
    if not report["accepted"]:
        rejection = MeshError(
            "explicit mesh quality policy failed: "
            + str(report["violation_counts"])
            + "; growth violations=" + str(report["growth_violation_count"]))
        rejection._requested_quality_rejection = True
        rejection._quality_report = report
        raise rejection
    return report


def _requested_quality(quality_options, quad_options, structured_options):
    """The quality policy a request asks its finished mesh to meet, or ``None``."""

    if quality_options is None and quad_options is not None:
        return structured_options
    return quality_options


def _admit_quad_result(source, revision, result, options):
    """Apply final admission to direct, merged and policy-selected meshes."""
    mesh = result.mesh
    if options.get("qualified_s3"):
        record = mesh.structural_preparation.get("qualified_s3")
        if not record or _candidate_s3_record_is_stale(record, mesh, source):
            raise MeshError("qualified S3 admission does not cover the final triangle set")
    mode = result.certification_mode
    if mode is CertificationMode.NONE:
        return result
    report, certified = _audit_geometry(
        source, mode, change_set=options.get("change_set"), policy=options.get("audit_policy"))
    if source.revision != revision or (certified and (
        mesh.geometry_revision != revision or mesh.geometry_model_id != source.model_id
    )):
        raise MeshError("quad-first certification requires a current source audit")
    if certified:
        from .quality import verify_mesh_quality
        final_quality = verify_mesh_quality(mesh)
        if not final_quality.ok:
            raise MeshError(f"strict final shell quality failed: {final_quality.warnings}")
        mesh.hybrid_diagnostics["strict_shell_quality"] = final_quality.as_dict()
    mesh.hybrid_diagnostics["certifiable"] = certified
    return replace(result, audit_report=report, certifiable=certified)


@dataclass(frozen=True)
class _QuadQualityRecovery:
    faces: frozenset[int]
    previous_worker_calls: int
    options: StructuredMeshingOptions
    early: bool = False
    completed_faces: frozenset[int] = frozenset()
    transition_faces: frozenset[int] = frozenset()


def _moved_quad_faces(reports):
    # The retry starts from fresh seeds. Recheck prior improvements locally,
    # without asking the size planner to refine unrelated components.
    return frozenset(face for face, row in reports.items()
                     if row["applied"] or row.get("transition_quality", {}).get("moved_node_ids"))


def _quality_recovery(mesh, report, smart, options):
    """Collect the union of failed shapes and both sides of graded interfaces."""
    import os
    diagnostic = mesh.hybrid_diagnostics
    q5 = diagnostic.get("q5")
    if not q5 or diagnostic.get("route") != "quad-first":
        return None
    if not smart and (os.environ.get("ANYMESH_Q5_DISABLE_WORKER") == "1"
                      or q5["worker_calls"] >= q5["budget"]):
        return None

    affected = set(report["poor_element_ids"])
    if report["growth_violation_count"]:
        # The diagnostic report previews just sixteen pairs. Recompute the
        # entire set at the requested limit, before chart-merge allowance.
        _, pairs = _element_growth(mesh, limit=options.max_element_growth)
        affected.update(cell for a, b, _ in pairs for cell in (a, b))
    faces = frozenset(
        face for face, elements in mesh.elements_of_face.items()
        if not affected.isdisjoint(elements)
    )
    if not faces:
        return None
    moved = _moved_quad_faces(q5["faces"]) if not smart and len(q5["faces"]) > 1 else frozenset()
    return _QuadQualityRecovery(faces, q5["worker_calls"], options, transition_faces=moved)


def _admit_requested_quality(function):
    """Admit the ordinary result first. Allow one same-route quality recovery."""
    from functools import wraps
    @wraps(function)
    def admitted(*args, quality_options=None, **kwargs):
        if kwargs.get("element_policy") is not None or kwargs.get("face_element_policies") is not None:
            from .element_policy import generate_with_policy
            return generate_with_policy(generate_hybrid_mesh_result, *args,
                                        quality_options=quality_options, **kwargs)
        requested = _requested_quality(
            quality_options, kwargs.get("quad_options"), kwargs.get("structured_options"))
        options = None if requested is None else StructuredMeshingOptions.create(requested)
        from ._joint_coverage import guard_selected_owners, require_joint_coverage
        source = args[0] if args else kwargs["geometry"]
        if kwargs.get("face_ids") is not None:
            kwargs["face_ids"] = tuple(kwargs["face_ids"])
        selected = kwargs.get("face_ids")
        interior = guard_selected_owners(source, selected, kwargs)
        revision = source.revision
        if kwargs.get("_quality_retry") is not None:
            raise MeshError("quality recovery requires a rejected candidate")
        smart = (quality_options is not None and _enum_value(
            kwargs.get("strategy", MeshingStrategy.AUTO), MeshingStrategy, "meshing strategy"
        ) is MeshingStrategy.SMART_MAPPED)
        recover = (quality_options is not None and kwargs.get("order", "linear") == "linear"
                   and (smart or kwargs.get("quad_options") is not None)
                   and kwargs.get("quad_face_ids") is None and not kwargs.get("_policy_front")
                   and not kwargs.get("_defer_finalization"))
        if recover:
            for name in ("beam_edges", "member_ids", "refinements"):
                if kwargs.get(name) is not None:
                    kwargs[name] = tuple(kwargs[name])

        def attempt(**extra):
            if recover:
                extra["_reserve_transition"] = True
            result = function(*args, **kwargs, **extra)
            if interior:
                require_joint_coverage(source, result.mesh, interior, selected)
            if kwargs.get("quad_options") is not None:
                require_joint_coverage(source, result.mesh,
                                       _geometry_plate_junction_edge_ids(source), selected)
                result = _admit_quad_result(source, revision, result, kwargs)
            return result

        check = kwargs.get("cancellation_check")
        try:
            result = attempt()
        except QuadQualityRejected as error:
            _preserve_stage_cancellation(error)
            failure = getattr(error, "_opening_failure", None)
            if (not recover or failure is None or not getattr(error, "quad_generation_failure", False)
                    or source.revision != revision):
                raise
            face, spent, completed = failure
            retry = _QuadQualityRecovery(frozenset({face}), spent, options, early=True,
                                         completed_faces=completed,
                                         transition_faces=getattr(error, "_transition_faces", frozenset()))
        else:
            if options is None:
                return result
            try:
                validate_mesh_quality(source, result.mesh, quality_options=options, cancellation_check=check)
                return result
            except MeshError as error:
                _preserve_stage_cancellation(error)
                report = getattr(error, "_quality_report", None)
                if not recover or report is None or source.revision != revision:
                    raise
                retry = _quality_recovery(result.mesh, report, smart, options)
                if retry is None:
                    raise

        view = GeometryMeshingView(source)
        _check_cancellation(check, "quad-first:quality-recovery")
        view.assert_current()
        try:
            result = attempt(_quality_retry=retry)
        except QuadQualityRejected as error:
            _preserve_stage_cancellation(error)
            if getattr(error, "quad_generation_failure", False):
                error.add_note("One quality recovery exhausted during face validation.")
            raise
        try:
            validate_mesh_quality(source, result.mesh, quality_options=options, cancellation_check=check)
        except MeshError as error:
            _preserve_stage_cancellation(error)
            report = getattr(error, "_quality_report", None)
            if report is not None:
                # Preserve the public refusal and its measured report. Identify
                # limiting owners even when the new failure moved across a rim.
                failed = set(report["poor_element_ids"])
                failed.update(cell for a, b, _ in report["growth_violation_pairs"] for cell in (a, b))
                owners = sorted(f for f, cells in result.mesh.elements_of_face.items()
                                if not failed.isdisjoint(cells))
                pins = sorted(int(edge) for edge in (kwargs.get("overrides") or {}))
                error.add_note(
                    f"One quality recovery exhausted on faces {owners[:16]} "
                    f"({len(owners)} identified). Measured angles {report['minimum_angle']:.6g}"
                    f" to {report['maximum_angle']:.6g}, aspect {report['maximum_aspect_ratio']:.6g}, "
                    f"growth {report['maximum_adjacent_element_growth']:.6g}. "
                    f"Preserved division overrides on {len(pins)} edges {pins[:16]}.")
            raise
        return result
    return admitted


@_stage_scope
@_admit_requested_quality
@_resolve_public_approximation
def generate_hybrid_mesh_result(
    geometry: GeometryModel,
    *,
    target_size: float,
    strategy: MeshingStrategy | str = MeshingStrategy.AUTO,
    overrides: Mapping[int, int] | None = None,
    beam_edges: Iterable[int] = (),
    beam_offsets: Mapping[int, float | Sequence[float]] | None = None,
    member_ids: Iterable[int] | None = None,
    face_ids: Iterable[int] | None = None,
    seeding: Seeding | None = None,
    refinements: Iterable[Refinement] = (),
    order: str = "linear",
    recombine: bool = True,
    native_backend: Any = "auto",
    native_options: NativeMeshingOptions | Mapping[str, Any] | None = None,
    geometry_approximation_error: float | None = None,
    geometry_approximation_policy=None,
    geometry_approximation_resolution=None,
    geometry_approximation_source=None,
    structured_options: StructuredMeshingOptions | Mapping[str, Any] | None = None,
    # Sizing preference for annular layouts, independent of final admission.
    ring_growth_target: float = 1.5,
    # The first attempt is unchanged. Only a refused linear quad route can retry.
    quality_options: StructuredMeshingOptions | Mapping[str, Any] | None = None,
    structural_preparation: (
        StructuralPreparationOptions | Mapping[str, Any] | bool | None
    ) = None,
    qualified_s3: bool = False,
    quad_options: QuadMeshingOptions | Mapping[str, Any] | None = None,
    quad_t3_minimum_angle: float = 15.0,
    quad_t3_angle_action: str = "error",
    layout_policy: str | None = None,
    quad_face_ids: Iterable[int] | None = None,
    element_policy: str | None = None,
    face_element_policies: Mapping[int, str] | None = None,
    _connected_extrusions: tuple[int, ...] = (),
    _all_quad_faces: frozenset[int] = frozenset(),
    _policy_front: str | None = None,
    _triangle_faces: frozenset[int] = frozenset(),
    _shared_quadratic_edges: frozenset[int] = frozenset(),
    overlap_policy: OverlapPolicy | str = OverlapPolicy.CONNECT_DECLARED,
    mutation_policy: GeometryMutationPolicy | str = GeometryMutationPolicy.READ_ONLY,
    certification_mode: CertificationMode | str = CertificationMode.NONE,
    change_set: Any | None = None,
    audit_policy: Any | None = None,
    cancellation_check: Callable[[str], None] | None = None,
    _native_surface_options: StructuredMeshingOptions | None = None,
    _evaluate_declared_junction_alignment: bool = True,
    _refine_declared_junction_transition: bool = False,
    _defer_finalization: bool = False,
    _quality_retry: _QuadQualityRecovery | None = None,
    _reserve_transition: bool = False,
    _respect_native_growth_limit: bool = False,
    _growth_repair: str | None = None,
    _independent_beams: bool = True,
    _beam_shell: Mesh | None = None,
    _nurbs_tensor: str | None = None,
    _release_planar_on_infeasible: bool = True,
) -> HybridMeshResult | _HybridCandidateContext:
    """Generate a model-bound mapped/native mesh from an explicit ownership policy.

    ``cancellation_check`` receives diagnostic safe-phase names. Cancellation is
    cooperative, so its latency is bounded by the current uninterrupted phase.
    The default read-only policy protects editable source geometry.  A caller
    selecting ``working_copy`` declares that the supplied model is already an
    isolated mesh-job closure and may be finalized in place.
    """

    # The caller request exactly as given; the NURBS tensor allowlist (``_tensor_contract``) judges this snapshot.
    _tensor_request = {name: value for name, value in locals().items() if name != 'geometry'}
    from ._tensor_contract import valid_ring_growth_target
    if not valid_ring_growth_target(ring_growth_target):
        raise MeshError("ring_growth_target must be a number between 1 and 1.5")
    _annular_growth_limit = float(ring_growth_target)
    from ._material_region_binding import checked_geometry_approximation_error
    geometry_approximation_error = checked_geometry_approximation_error(geometry_approximation_error)
    phase_seconds: dict[str, float] = {}
    operation_counts = new_operation_counts()
    _check_cancellation(cancellation_check, "hybrid generation start")
    target_size = float(target_size)
    if not np.isfinite(target_size) or target_size <= 0.0:
        raise MeshError("target_size must be finite and positive")
    default_native_controls = native_options is None
    native_options = NativeMeshingOptions.coerce(native_options)
    if order not in ELEMENT_ORDERS:
        raise MeshError(
            f"unknown element order {order!r}; expected one of {', '.join(ELEMENT_ORDERS)}"
        )
    strategy = _enum_value(strategy, MeshingStrategy, "meshing strategy")
    # Judged on the request as given, before any internal re-routing: only a plain
    # native request may release, and so may the passes it starts itself.
    may_release = (_release_planar_on_infeasible and quad_options is None
                   and strategy is MeshingStrategy.NATIVE)
    certification_mode = _enum_value(
        certification_mode, CertificationMode, "certification mode"
    )
    overlap_policy = _enum_value(overlap_policy, OverlapPolicy, "overlap policy")
    mutation_policy = _enum_value(
        mutation_policy, GeometryMutationPolicy, "geometry mutation policy"
    )
    # Explicit SmartMapped: resolve the request into a normal quad-first call
    # (default shape_jacobian options when none are supplied) plus a per-call
    # run object that is handed to ``_quad_first_execute`` by argument.  No
    # module global is replaced; unsupported requests raise SmartMappedRefusal
    # (a MeshError that is never QuadPublicUnsupported, so nothing falls back).
    smart_mapped_run = None
    if strategy is MeshingStrategy.SMART_MAPPED:
        from .smart_mapped import prepare_smart_mapped_request

        refinements = tuple(refinements)
        if any(getattr(item, "mode", "refine") == "override" for item in refinements):
            # A uniform entity size over the whole selection is simply the
            # target (decided here, before the request is prepared, so it takes
            # the very route a global target of that size takes); anything else
            # is plate-scoped and handled by the quad-first plate views.
            target_size, refinements = _collapse_entity_targets(
                geometry,
                target_size,
                refinements,
                _face_ids(
                    geometry, None if face_ids is None else tuple(int(i) for i in face_ids)
                ),
                _member_edges(
                    GeometryMeshingView(geometry),
                    tuple(int(item) for item in beam_edges),
                    None if member_ids is None else tuple(int(item) for item in member_ids),
                ),
            )

        quad_options, smart_mapped_run = prepare_smart_mapped_request(
            quad_options=quad_options,
            quad_face_ids=quad_face_ids,
            structured_options=structured_options,
            seeding=seeding,
            # Beam-only entity sizes never reach the shell seed builder.
            refinements=tuple(
                item for item in refinements
                if getattr(item, "mode", "refine") != "override"
            ),
            overrides=overrides,
            deferred=_defer_finalization,
        )
    if type(qualified_s3) is not bool:
        raise MeshError("qualified_s3 must be Boolean")
    if layout_policy is None:
        # Omitted: the quad-first route (explicit quad_options, which SmartMapped
        # also supplies above) defaults to the adaptive layout. Every other
        # route keeps the existing layout. ``None`` is only a sentinel for
        # omission: an explicit "existing" or "adaptive" is honoured as given.
        layout_policy = "adaptive" if quad_options is not None else "existing"
    elif layout_policy not in ("existing", "adaptive"):
        raise MeshError("layout_policy must be 'existing' or 'adaptive'")
    if layout_policy == "adaptive" and quad_options is None:
        raise MeshError("adaptive layout requires explicit quad_options")
    try:
        quad_t3_minimum_angle, quad_t3_angle_action = validate_triangle_angle_rule(
            quad_t3_minimum_angle, quad_t3_angle_action,
        )
    except ValueError as error:
        raise MeshError(str(error)) from None
    if quad_options is None and (quad_t3_minimum_angle != 15.0 or
                                 quad_t3_angle_action != "error"):
        raise MeshError("quad triangle angle controls require quad_options")
    if certification_mode is CertificationMode.STRICT and quad_t3_angle_action == "warning":
        raise MeshError("strict certification cannot use warning-only triangle angles")

    # Quad-first narrow dispatch: explicit ``quad_options`` is the only signal
    # that the quad-first contract applies.  Public integration validates the
    # scope (out-of-scope ``order`` raises a typed
    # :class:`QuadPublicUnsupported`).  ``require_workers=False`` keeps the
    # PQ-M1 public route self-contained: no worker probes run, and the
    # capability report truthfully reports both workers as NOT_INTEGRATED.
    # ``None`` leaves the legacy body byte-identical; ``None`` stays legacy.
    # When quad options are present the result is produced by the genuine
    # planar quad driver; residual faces remain on the legacy body and the
    # two routes are merged with deterministic conflict checks.
    _quad_normalized, _quad_capabilities = route_quad_first(
        quad_options, order=order, planar=True, require_workers=False
    )
    if quad_options is not None and _quad_normalized is None:
        raise MeshError("explicit quad_options must not coerce to None")

    source_geometry = geometry
    requested_beam_edges = tuple(int(item) for item in beam_edges)
    requested_member_ids = (
        None if member_ids is None else tuple(int(item) for item in member_ids)
    )
    requested_face_ids = (
        None if face_ids is None else tuple(int(item) for item in face_ids)
    )
    requested_seeding = seeding
    requested_refinements = tuple(refinements)
    refinements = requested_refinements

    preflight_started = perf_counter()
    source_view = GeometryMeshingView(source_geometry)
    source_faces = _face_ids(source_geometry, requested_face_ids)
    from ._material_region_binding import face_requires_curvilinear, generation_curvilinear_faces
    _nurbs_tensor_refusal = None
    spatial_cut_grid = False
    triangle_grid_request = (_policy_front == "prepared" and _nurbs_tensor == "allowed"
                             and not recombine and bool(source_faces)
                             and set(source_faces) == set(_triangle_faces))
    from ._material_region_binding import direct_quad_chart
    direct = (quad_options is not None and geometry_approximation_error is None
              and direct_quad_chart(source_geometry, source_faces))
    nurbs_selected = (not direct and not _connected_extrusions
                      and bool(generation_curvilinear_faces(source_geometry, source_faces)))
    if nurbs_selected:
        if geometry_approximation_error is None:
            raise MeshError('curvilinear approximation resolution did not supply an error limit')
        if _nurbs_tensor not in (None, 'allowed', 'required'):
            raise MeshError('_nurbs_tensor must be None, "allowed" or "required"')
        from ._tensor_contract import request_refusal
        # The tensor contract applies to the corner mesh only. Promotion
        # and the final literal-cell proof run after every face is assembled.
        corner_request = _tensor_request
        if order == "quadratic":
            from ._quadratic_material import require_quadratic_owner
            require_quadratic_owner()
            corner_request = dict(_tensor_request, order="linear")
        contract_problem = request_refusal(corner_request, native_options, _quad_normalized)
        if (contract_problem and _policy_front == "prepared" and _nurbs_tensor == "allowed"
                and requested_refinements and not requested_member_ids and not requested_beam_edges):
            spatial_cut_grid = request_refusal(
                corner_request, native_options, _quad_normalized, spatial_cut_grid=True,
                triangle_grid=triangle_grid_request) is None
        if contract_problem is None and _member_edges(source_view, requested_beam_edges, requested_member_ids):
            contract_problem = 'structural members or beam edges are present; member selection is not honoured'
        _nurbs_tensor_refusal = contract_problem
        if quad_options is not None:
            # Explicit quad-first is served only by the tensor route, and only when every selected face is
            # an admitted NURBS face; anything else keeps the typed refusal (fail closed).
            from ._parametric_tensor import nurbs_tensor_admission
            problem = None
            if strategy is MeshingStrategy.SMART_MAPPED or smart_mapped_run is not None:
                problem = 'smart-mapped request'
            for face in source_faces:
                admission = (nurbs_tensor_admission(source_geometry, face, allow_trim=True)
                             if face_requires_curvilinear(source_geometry, face)
                             else None)
                if admission is None:
                    problem = problem or f'face {face} is not a NURBS face'
                elif not admission.eligible:
                    problem = problem or f'face {face}: {admission.code}'
            problem = problem or contract_problem
            if problem is None and quad_face_ids is not None:
                selector = _quad_first_normalize_face_ids(quad_face_ids)
                if selector is not None and set(selector) != {int(face) for face in source_faces}:
                    problem = 'quad_face_ids must cover exactly the selected NURBS faces'
            if problem is not None:
                raise QuadPublicUnsupported(
                    'NURBS cut cells require the owner-bound native reference-cell route (' + problem + ')')
            if strategy is MeshingStrategy.MAPPED:
                raise MeshError('NURBS material approximation does not admit the generic mapped route')
            quad_options = None
            _quad_normalized = None
            quad_face_ids = None
            layout_policy = 'existing'
            strategy = MeshingStrategy.NATIVE
            _nurbs_tensor = 'required'
            _nurbs_tensor_refusal = None
        if strategy is MeshingStrategy.MAPPED:
            from ._material_region_binding import polynomial_tensor_chart
            if not all(polynomial_tensor_chart(source_geometry, face) is not None
                       for face in source_faces):
                raise MeshError('NURBS material approximation does not admit the generic mapped route')
            if contract_problem is not None:
                raise MeshError('mapped source tensor cannot honour the request: ' + contract_problem)
            strategy = MeshingStrategy.NATIVE
            _nurbs_tensor = 'mapped'
        if strategy is MeshingStrategy.AUTO:
            strategy = MeshingStrategy.NATIVE
            if _nurbs_tensor is None:
                _nurbs_tensor = 'allowed'
        if default_native_controls:
            native_options = replace(native_options, point_placement='frontal_delaunay',
                                     metric_mode='isotropic_spatial')
        if native_options.point_placement != 'frontal_delaunay':
            raise MeshError('NURBS approximation requires linear frontal material regions')
        if structured_options is not None:
            raise MeshError('NURBS reference cells require native topology without structured layout planning')
    source_beams = _member_edges(
        source_view, requested_beam_edges, requested_member_ids
    )
    if not source_faces and not source_beams:
        raise MeshError("nothing to mesh: no faces and no beam edges")

    # Entity size overrides (mode="override") are not spatial zones.  A uniform
    # override of the whole selection is the target; anything else is per-entity
    # and only the routes that honour it may run.
    target_size, requested_refinements = _collapse_entity_targets(
        source_geometry, target_size, requested_refinements, source_faces, source_beams
    )
    refinements = requested_refinements
    _remaining_overrides = [
        item for item in requested_refinements if item.mode == "override"
    ]
    if _remaining_overrides and structured_options is not None:
        raise MeshError(
            "structured layout planning does not support mixed per-entity mesh "
            "sizes; use one size for the selection or drop structured_options"
        )
    # Policy selection may compare descendants to their authored faces or
    # retry a subset. Keep that source intact even on a disposable input.
    reuse_prepared_working_copy = (
        mutation_policy is GeometryMutationPolicy.WORKING_COPY and _policy_front is None
    )

    def prepare_selection():
        source_sheets, source_members = _active_structural_owners(
            source_view, source_faces, source_beams
        )
        source_pipeline = StructuralMeshingPipeline(
            source_view,
            overlap_policy=overlap_policy,
            mutation_policy=mutation_policy,
            active_sheet_ids=source_sheets,
            active_member_ids=source_members,
        )
        source_preflight = tuple(source_pipeline.preflight())
        blocked = _blocked_preflight(source_preflight)
        if blocked:
            detail = "; ".join(str(item) for item in blocked[:5])
            raise MeshError(f"structural meshing preflight blocked generation: {detail}")

        preparation_started = perf_counter()

        def checked_preparation(stage):
            _check_cancellation(cancellation_check, stage)
            # Check before the authorized restore_topology can replace changes
            # made by a callback on the working copy.
            source_view.assert_current()

        with geometry_runtime_diagnostics() as geometry_counts:
            with operation_counts_scope(operation_counts):
                geometry, preparation_report = prepare_structural_closure(
                    source_geometry,
                    face_ids=source_faces,
                    beam_edges=source_beams,
                    options=structural_preparation,
                    cancellation_check=(checked_preparation if reuse_prepared_working_copy
                                        and cancellation_check is not None else cancellation_check),
                    reuse_working_copy=reuse_prepared_working_copy,
                )
        merge_operation_counts(operation_counts, geometry_counts, prefix="geometry.")
        phase_seconds["structural_preparation"] = perf_counter() - preparation_started
        if reuse_prepared_working_copy:
            if (geometry is not source_geometry or preparation_report is None
                    or preparation_report.model_id != str(source_view.model_id)
                    or geometry.model_id != source_view.model_id
                    or preparation_report.source_revision != source_view.revision
                    or preparation_report.working_revision != geometry.revision
                    or geometry.tolerance != source_view.tolerance):
                raise MeshError("working-copy preparation does not match the source and working revisions")
        else:
            source_view.assert_current()
        return geometry, preparation_report

    boundary_job = False
    boundary_field = None
    if (_policy_front == "auto" and order in ("linear", "quadratic") and not nurbs_selected
            and source_beams and seeding is None
            and (not _remaining_overrides or _independent_beams)
            and not _defer_finalization):
        from ._boundary_b3 import all_boundary_beams
        boundary_job = all_boundary_beams(source_geometry, source_beams, source_faces,
                                          quadratic=order == "quadratic")
        if boundary_job and _remaining_overrides:
            from ._independent_beams import CHORD_CURVES

            boundary_field = SizeField(source_geometry, target_size, requested_refinements,
                                       active_faces=source_faces)
            # Independent spacing needs a supported source parameter map.
            boundary_job = all(
                isinstance(source_geometry.edges[e].curve, (Straight, *CHORD_CURVES))
                or (e not in boundary_field.edge_sizes and e not in boundary_field.beam_sizes)
                for e in source_beams
            )

    # A front can partition the selection only after ruling out connections
    # across its parts. Reuse the detached closure when topology changes.
    closure = None
    if (boundary_job or (_policy_front in ("auto", "explicit") and _quad_normalized is not None)) and (
            structural_preparation is not False
            and (len(source_faces) > 1 or source_beams)):
        closure = prepare_selection()
        report = closure[1]

        def boundary(model, face_id):
            face = model.faces[face_id]
            return tuple(tuple(use.edge for use in loop) for loop in (face.loop, *face.holes))

        if report is not None and (
            (not boundary_job and (report.member_connections or report.member_sheet_connections))
            # The provider also reports existing shared boundary edges as
            # applications. These already have a common front registry.
            or any(e not in source_geometry.edges or len(source_geometry.faces_using_edge(e)) < 2
                   for e in report.declared_face_connection_edges)
            or any(report.source_to_working_faces[f] != (f,)
                   or face_interior_edges(closure[0], f)
                   or boundary(closure[0], f) != boundary(source_geometry, f) for f in source_faces)
            or any(report.source_to_working_edges[e] != (e,) for e in source_beams)
        ):
            if _policy_front == "explicit":
                raise MeshError("structural connections require automatic element policy layout")
            boundary_job = False
            if _quad_normalized is not None:
                _quad_normalized = None
                quad_face_ids = None
                strategy = MeshingStrategy.AUTO
                recombine = True
        elif not boundary_job:
            closure = None

    # A prepared assembly can acquire attachments and junctions while
    # retaining identical boundary topology. Apply those connections to
    # the completed shell, including any triangle-only owners.
    if boundary_job:
        from ._boundary_b3 import build_boundary_beams
        from ._joint_coverage import require_boundary_beam_coverage
        shell_options = dict(
            _tensor_request, beam_edges=(), beam_offsets=None, member_ids=(),
            face_ids=source_faces, target_size=target_size, refinements=requested_refinements,
            qualified_s3=False, _policy_front="boundary-shell",
        )
        # The nested selection must obtain its own owner plan. The private
        # result of the outer classification is never a public request option.
        shell_options.pop("_connected_extrusions", None)
        shell = generate_hybrid_mesh_result(source_geometry, **shell_options)
        source_view.assert_current()
        build_boundary_beams(source_geometry, shell.mesh, source_beams,
                             dict(beam_offsets or {}), cancellation_check)
        independent_stations = {}
        prepared, report = closure or (source_geometry, None)
        if boundary_field is not None or (_independent_beams and (prepared.attachments or prepared.junctions)):
            from ._independent_beams import apply_independent_beams

            apply_independent_beams(
                source_geometry, shell.mesh, source_beams, boundary_field, beam_offsets,
                shell.mesh.nodes_of_edge, cancellation_check, station_plans=independent_stations,
                station_owner=prepared,
            )
        _rebuild_member_groups(source_geometry, shell.mesh)
        if qualified_s3:
            shell = _quad_first_apply_qualified_s3(shell, source_geometry, cancellation_check)
        working_view = GeometryMeshingView(prepared)
        sheets, members = _active_structural_owners(working_view, source_faces, source_beams)
        pipeline = StructuralMeshingPipeline(
            working_view, overlap_policy=overlap_policy, mutation_policy=mutation_policy,
            active_sheet_ids=sheets, active_member_ids=members)
        for table in (shell.mesh.quads, shell.mesh.tris, shell.mesh.beams):
            for element in table:
                shell.mesh.activity.setdefault(element, 1.)
        connectivity = pipeline.apply_connectivity(shell.mesh)
        if connectivity.issues:
            raise MeshError(f"boundary beam connectivity is incomplete: {connectivity.issues[0]}")
        require_boundary_beam_coverage(
            source_geometry, shell.mesh, source_beams, source_faces, cancellation_check,
            quadratic=order == "quadratic", independent_stations=independent_stations,
            beam_offsets=beam_offsets)
        _check_cancellation(cancellation_check, "quad-first:before-publication")
        source_view.assert_current()
        if report is not None:
            shell.mesh.structural_preparation.update(_preparation_payload(
                report, shell.structured_layout, report.source_to_working_faces,
                report.source_to_working_edges, source_model_id=str(source_geometry.model_id)))
            shell.mesh.automatic_intersections = report.face_connections
            shell.mesh.automatic_beam_connections = len(connectivity.actions)
        return replace(shell, connectivity=connectivity, preflight=tuple(connectivity.states),
                       structural_preparation=report)

    _quad_face_selector = _quad_first_normalize_face_ids(quad_face_ids)
    if _quad_normalized is not None and _quad_face_selector is not None:
        _selected_face_set = {int(face_id) for face_id in source_faces}
        _quad_selected = frozenset(_quad_face_selector)
        _missing = sorted(_quad_selected - _selected_face_set)
        if _missing:
            raise MeshError(
                "quad_face_ids must be a subset of the selected faces; "
                f"face {_missing[0]} is not selected {sorted(_selected_face_set)}"
            )
    if _quad_normalized is not None:
        _quad_scope_faces = (
            tuple(source_faces)
            if _quad_face_selector is None
            else tuple(_quad_face_selector)
        )
        if order == "quadratic" and source_beams:
            _cylindrical_boundary_edges = {
                int(use.edge)
                for face_id in _quad_scope_faces
                if isinstance(source_geometry.faces[int(face_id)].surface, Cylinder)
                for use in source_geometry.faces[int(face_id)].loop
            }
            _coowned_cylindrical_beams = sorted(
                set(map(int, source_beams)) & _cylindrical_boundary_edges
            )
            if _coowned_cylindrical_beams:
                raise QuadPublicUnsupported(
                    "quadratic cylindrical quad-first does not qualify beam ownership on a source-boundary edge"
                )
            _conical_boundary_edges = {
                int(use.edge)
                for face_id in _quad_scope_faces
                if isinstance(source_geometry.faces[int(face_id)].surface, Cone)
                for use in source_geometry.faces[int(face_id)].loop
            }
            _coowned_conical_beams = sorted(
                set(map(int, source_beams)) & _conical_boundary_edges
            )
            if _coowned_conical_beams:
                raise QuadPublicUnsupported(
                    "quadratic conical quad-first does not qualify beam ownership on a source-boundary edge"
                )
        for _quad_scope_face_id in _quad_scope_faces:
            _surface = getattr(
                source_geometry.faces[int(_quad_scope_face_id)],
                "surface",
                None,
            )
            if _surface is None or isinstance(_surface, Plane):
                continue
            if isinstance(_surface, Cylinder):
                continue
            if isinstance(_surface, Cone):
                continue
            if isinstance(_surface, ExtrudedSurface):
                if order == "quadratic" and source_beams:
                    _boundary_edges = {
                        int(use.edge)
                        for use in source_geometry.faces[int(_quad_scope_face_id)].loop
                    }
                    if set(map(int, source_beams)) & _boundary_edges:
                        raise QuadPublicUnsupported(
                            "quadratic extruded quad-first does not qualify beam ownership on a source-boundary edge"
                        )
                continue
            if isinstance(_surface, (RuledSurface, CoonsSurface)):
                try:
                    PlanarQuadDomain.from_geometry(
                        source_geometry, int(_quad_scope_face_id)
                    )
                except MeshError as _stage_error:
                    _preserve_stage_cancellation(_stage_error)
                    if order == "quadratic" and source_beams:
                        _metric_boundary_edges = {
                            int(use.edge)
                            for use in source_geometry.faces[int(_quad_scope_face_id)].loop
                        }
                        _coowned_metric_beams = sorted(
                            set(map(int, source_beams)) & _metric_boundary_edges
                        )
                        if _coowned_metric_beams:
                            raise QuadPublicUnsupported(
                                "quadratic metric-curved quad-first does not qualify beam ownership on a source-boundary edge"
                            )
                    continue
                else:
                    continue
            _corner_vertices = tuple(
                source_geometry.face_corner_vertices(int(_quad_scope_face_id))
            )
            if len(_corner_vertices) != 4:
                raise QuadPublicUnsupported(
                    "quad-first public route currently requires a four-corner planar face"
                )
            _corner_points = [
                np.asarray(source_geometry.vertex_position(vertex_id), dtype=float)
                for vertex_id in _corner_vertices
            ]
            _p0, _p1, _p2, _p3 = _corner_points
            _normal = np.cross(_p1 - _p0, _p3 - _p0)
            _normal_length = float(np.linalg.norm(_normal))
            if _normal_length <= 1.0e-14:
                raise QuadPublicUnsupported(
                    "quad-first public route currently requires a planar face"
                )
            _normal /= _normal_length
            _center = np.asarray(
                source_geometry.face_point(int(_quad_scope_face_id), 0.5, 0.5),
                dtype=float,
            )
            _scale = max(
                max(float(np.linalg.norm(point - _p0)) for point in _corner_points),
                1.0,
            )
            _residual = max(
                abs(float((point - _p0) @ _normal))
                for point in (*_corner_points, _center)
            )
            if _residual > max(1.0e-10, 1.0e-9 * _scale):
                raise QuadPublicUnsupported(
                    "quad-first public route currently requires a planar face"
                )
    if _quad_face_selector is not None and quad_options is None:
        raise MeshError(
            "quad_face_ids requires an explicit quad_options selector"
        )
    if _quad_normalized is not None and _quad_face_selector is not None:
        _selected_face_set = {int(face_id) for face_id in source_faces}
        _quad_selected = frozenset(_quad_face_selector)
        _missing = sorted(_quad_selected - _selected_face_set)
        if _missing:
            raise MeshError(
                "quad_face_ids must be a subset of the selected faces; "
                f"face {_missing[0]} is not selected {sorted(_selected_face_set)}"
            )
        _legacy_selected = sorted(_selected_face_set - _quad_selected)
        _check_cancellation(cancellation_check, "quad-mixed:dispatch")
        # Plates meshed by separate calls share boundary stations only through
        # pinned counts, even with a uniform target size.
        _mixed_pins: dict[int, int] = {}
        if _legacy_selected:
            _mixed_pins = _entity_edge_pins(
                source_geometry,
                target_size,
                requested_refinements,
                {
                    int(face_id): ("quad" if int(face_id) in _quad_selected else "legacy")
                    for face_id in source_faces
                },
                overrides,
            )
        quad_result = _quad_first_execute(
            geometry,
            face_ids=tuple(sorted(_quad_selected)),
            context_faces=source_faces,
            _all_quad_faces=_all_quad_faces,
            _annular_growth_limit=_annular_growth_limit,
            target_size=target_size,
            certification_mode=certification_mode,
            options=_quad_normalized,
            capabilities=_quad_capabilities,
            order=order,
            refinements=requested_refinements,
            overrides={**_mixed_pins, **dict(overrides or {})} if _mixed_pins else overrides,
            layout_policy=layout_policy,
            t3_minimum_angle=quad_t3_minimum_angle,
            t3_angle_action=quad_t3_angle_action,
            first_node_id=1 if source_beams or _policy_front == "boundary-shell" else 0,
            cancellation_check=cancellation_check,
            allow_rings=False,
        )
        _check_cancellation(cancellation_check, "quad-mixed:legacy")
        shared_quadratic_edges = frozenset()
        if order == "quadratic" and requested_refinements:
            shared_quadratic_edges = frozenset(
                use.edge for f in _legacy_selected
                for loop in (source_geometry.faces[f].loop, *source_geometry.faces[f].holes)
                for use in loop if use.edge in quad_result.mesh.nodes_of_edge
            )
        legacy_result = generate_hybrid_mesh_result(
            source_geometry,
            _shared_quadratic_edges=shared_quadratic_edges,
            _release_planar_on_infeasible=may_release,
            geometry_approximation_error=geometry_approximation_error,
            target_size=target_size,
            strategy=strategy,
            overrides={**_mixed_pins, **dict(overrides or {})} if _mixed_pins else overrides,
            beam_edges=requested_beam_edges,
            beam_offsets=beam_offsets,
            member_ids=requested_member_ids,
            face_ids=tuple(_legacy_selected),
            seeding=requested_seeding,
            refinements=requested_refinements,
            order=order,
            recombine=recombine,
            native_backend=native_backend,
            native_options=native_options,
            structured_options=structured_options,
            structural_preparation=structural_preparation,
            # Admission belongs to the assembled triangle set, including
            # residuals on the quad side and all final element IDs.
            qualified_s3=False,
            overlap_policy=overlap_policy,
            mutation_policy=mutation_policy,
            certification_mode=certification_mode,
            change_set=change_set,
            audit_policy=audit_policy,
            cancellation_check=cancellation_check,
            _native_surface_options=_native_surface_options,
            _evaluate_declared_junction_alignment=_evaluate_declared_junction_alignment,
            _refine_declared_junction_transition=_refine_declared_junction_transition,
        )
        merged = _merge_quad_first_and_legacy(
            source_geometry,
            quad_faces=frozenset(_quad_selected),
            legacy_faces=frozenset(_legacy_selected),
            quad_result=quad_result,
            legacy_result=legacy_result,
            cancellation_check=cancellation_check,
        )

        if qualified_s3:
            merged = _quad_first_apply_qualified_s3(merged, source_geometry, cancellation_check)

        def _validate_merged(candidate: HybridMeshResult) -> None:
            if not candidate.mesh.quads:
                raise MeshError("quad-mixed result exposed no quad elements")
            for face_id in sorted(_selected_face_set):
                if not candidate.mesh.elements_of_face.get(face_id):
                    raise MeshError(
                        f"quad-mixed result has no elements for face {face_id}"
                    )
            coord_arrays = [
                np.asarray(pos, dtype=float)
                for pos in candidate.mesh.nodes.values()
            ]
            if any(
                not np.all(np.isfinite(arr)) for arr in coord_arrays
            ):
                raise MeshError("quad-mixed result exposed a non-finite mesh")

        return publish_atomically(
            merged,
            validate=_validate_merged,
            cancellation_check=cancellation_check,
            publish=lambda published: published,
        )
    if _quad_normalized is not None:
        if smart_mapped_run is not None and _quality_retry:
            smart_mapped_run.growth_faces = _quality_retry.faces
        # Explicit quad-first shell route.  Beam/member ownership is meshed by
        # the established legacy beam path, then connected to the final Q4 shell
        # by StructuralMeshingPipeline; Q3/Q4/Q5 still run exactly once.
        quad_result = _quad_first_execute(
            geometry,
            face_ids=source_faces,
            context_faces=source_faces,
            _all_quad_faces=_all_quad_faces,
            _annular_growth_limit=_annular_growth_limit,
            _chart_triangles=_triangle_faces,
            _prefer_cylindrical_grid=_policy_front in ("auto", "boundary-shell"),
            target_size=target_size,
            certification_mode=certification_mode,
            options=_quad_normalized,
            capabilities=_quad_capabilities,
            order=order,
            refinements=requested_refinements,
            overrides=overrides,
            layout_policy=layout_policy,
            t3_minimum_angle=quad_t3_minimum_angle,
            t3_angle_action=quad_t3_angle_action,
            first_node_id=1 if source_beams or _policy_front == "boundary-shell" else 0,
            cancellation_check=cancellation_check,
            smart_mapped=smart_mapped_run,
            quality_retry=_quality_retry,
            reserve_transition=_reserve_transition,
            allow_rings=not source_beams,
        )
        if not source_beams:
            if qualified_s3:
                quad_result = _quad_first_apply_qualified_s3(
                    quad_result, source_geometry, cancellation_check
                )
            return quad_result

        # Scoped boundary curved beams (straight-sided B3 chord
        # segments, shell midsides stay on the arc) are admitted explicitly;
        # every other curved beam keeps the generic solver-contract refusal.
        scoped_curved_beams: tuple[int, ...] = ()
        if order == "quadratic":
            scoped_curved_beams = _scoped_planar_boundary_beam_edges(
                source_geometry, source_beams, quad_result, requested_refinements,
            )
            _refuse_curved_beams(
                source_geometry,
                tuple(edge for edge in source_beams if int(edge) not in scoped_curved_beams),
            )

        _check_cancellation(cancellation_check, "quad-first:beam-generation")
        beam_overrides = dict(overrides or {})
        station_stride = 2 if order == "quadratic" else 1
        for edge_id in source_beams:
            chain = quad_result.mesh.nodes_of_edge.get(int(edge_id))
            if chain is not None:
                if (len(chain) - 1) % station_stride:
                    raise MeshError(f"edge {edge_id} has an incomplete quadratic station chain")
                beam_overrides[int(edge_id)] = (len(chain) - 1) // station_stride
        beam_result = generate_hybrid_mesh_result(
            source_geometry,
            _release_planar_on_infeasible=may_release,
            geometry_approximation_error=geometry_approximation_error,
            target_size=target_size,
            # The beam pass owns no faces: it must not re-enter SmartMapped.
            strategy=(
                MeshingStrategy.AUTO
                if strategy is MeshingStrategy.SMART_MAPPED
                else strategy
            ),
            overrides=beam_overrides,
            beam_edges=requested_beam_edges,
            beam_offsets=beam_offsets,
            member_ids=requested_member_ids,
            face_ids=(),
            seeding=requested_seeding,
            refinements=requested_refinements,
            # Scoped curved beams: a linear beam pass is re-expressed as B3
            # chord segments below (the mapped beam builder refuses curved B3).
            order="linear" if scoped_curved_beams else order,
            recombine=recombine,
            native_backend=native_backend,
            native_options=native_options,
            structured_options=structured_options,
            structural_preparation=structural_preparation,
            qualified_s3=False,
            overlap_policy=overlap_policy,
            mutation_policy=mutation_policy,
            certification_mode=certification_mode,
            change_set=change_set,
            audit_policy=audit_policy,
            cancellation_check=cancellation_check,
            _native_surface_options=_native_surface_options,
            _evaluate_declared_junction_alignment=_evaluate_declared_junction_alignment,
            _refine_declared_junction_transition=_refine_declared_junction_transition,
            # Own-size beams are rebuilt below, on the merged shell chains.
            _independent_beams=False,
            _beam_shell=quad_result.mesh,
        )
        if scoped_curved_beams:
            beam_result = _promote_linear_beam_result_to_b3(
                beam_result, frozenset(scoped_curved_beams), quad_result.mesh
            )
        merged = _merge_quad_first_and_legacy(
            source_geometry,
            quad_faces=frozenset(int(face) for face in source_faces),
            legacy_faces=frozenset(),
            quad_result=quad_result,
            legacy_result=beam_result,
            curved_beam_edges=frozenset(scoped_curved_beams),
            cancellation_check=cancellation_check,
        )
        if _independent_beams and (
            _remaining_overrides or source_geometry.attachments or source_geometry.junctions
        ):
            from ._independent_beams import apply_independent_beams

            apply_independent_beams(
                source_geometry,
                merged.mesh,
                source_beams,
                SizeField(
                    source_geometry, target_size, requested_refinements,
                    active_faces=source_faces,
                ),
                dict(beam_offsets or {}),
                {
                    int(use.edge)
                    for face in source_geometry.faces.values()
                    for loop in (face.loop, *face.holes)
                    for use in loop
                },
                cancellation_check=cancellation_check,
            )
            _check_cancellation(cancellation_check, "independent beams complete")
        if scoped_curved_beams:
            merged.mesh.hybrid_diagnostics["curved_beam_b3"] = {
                "contract": "straight_sided_b3_chord_midside",
                "edges": [int(edge) for edge in scoped_curved_beams],
                "shell_midsides": "source_arc",
                "beam_midsides": "chord_midpoint_of_beam_end_nodes",
            }
        if qualified_s3:
            merged = _quad_first_apply_qualified_s3(
                merged, source_geometry, cancellation_check
            )

        active_sheets, active_members = _active_structural_owners(
            source_view, source_faces, source_beams
        )
        pipeline = StructuralMeshingPipeline(
            source_view,
            overlap_policy=overlap_policy,
            mutation_policy=mutation_policy,
            active_sheet_ids=active_sheets,
            active_member_ids=active_members,
        )
        for element_id in (*merged.mesh.quads, *merged.mesh.tris, *merged.mesh.beams):
            merged.mesh.activity.setdefault(int(element_id), 1.0)
        connectivity = pipeline.apply_connectivity(merged.mesh)
        merged = replace(
            merged,
            preflight=tuple(connectivity.states),
            connectivity=connectivity,
        )

        def _validate_quad_beam(candidate: HybridMeshResult) -> None:
            if not candidate.mesh.quads:
                raise MeshError("quad-first beam result exposed no quad elements")
            if not candidate.mesh.beams:
                raise MeshError("quad-first beam result exposed no beam elements")
            if candidate.connectivity is None or candidate.connectivity.issues:
                issues = () if candidate.connectivity is None else candidate.connectivity.issues
                raise MeshError(
                    f"quad-first beam connectivity is incomplete ({len(issues)} issues); "
                    f"first: {issues[0] if issues else 'missing report'}"
                )

        return publish_atomically(
            merged,
            validate=_validate_quad_beam,
            cancellation_check=cancellation_check,
            publish=lambda published: published,
        )

    if closure is None:
        closure = prepare_selection()
    geometry, preparation_report = closure
    if preparation_report is None:
        source_to_prepared_faces = {
            face_id: (face_id,) for face_id in source_geometry.faces
        }
        source_to_prepared_edges = {
            edge_id: (edge_id,) for edge_id in source_geometry.edges
        }
    else:
        source_to_prepared_faces = dict(
            preparation_report.source_to_working_faces
        )
        source_to_prepared_edges = dict(
            preparation_report.source_to_working_edges
        )
    prepared_faces = tuple(
        dict.fromkeys(
            face_id
            for source_face in source_faces
            for face_id in source_to_prepared_faces[source_face]
        )
    )
    prepared_beams = tuple(
        dict.fromkeys(
            edge_id
            for source_edge in source_beams
            for edge_id in source_to_prepared_edges[source_edge]
        )
    )
    prepared_overrides = _remap_edge_divisions(
        source_geometry,
        geometry,
        source_to_prepared_edges,
        overrides,
    )
    if seeding is not None and any(
        len(source_to_prepared_edges[edge_id]) != 1
        for edge_id in seeding.divisions
        if edge_id in source_to_prepared_edges
    ):
        raise MeshError(
            "a precomputed Seeding cannot be reused after immutable structural "
            "preparation splits a source edge; retain the edge pins and regenerate"
        )

    for face_id in prepared_faces:
        refuse_single_rim(geometry, face_id)
    structured_report: StructuredLayoutReport | None = None
    if structured_options is not None and strategy is MeshingStrategy.NATIVE:
        raise MeshError(
            "structured_options cannot be combined with strategy='native'; "
            "choose 'auto' for quality-gated structured fallback or 'mapped' "
            "to require mapped blocks"
        )
    if structured_options is not None and prepared_faces:
        structured_started = perf_counter()
        plan = plan_structured_layout(
            geometry,
            target_size=target_size,
            face_ids=prepared_faces,
            options=structured_options,
            explicit_seeding=seeding is not None,
            overrides=prepared_overrides,
            protected_edge_ids=prepared_beams,
            allowed_non_manifold_edge_ids=tuple(
                sorted(
                    set(_geometry_plate_junction_edge_ids(geometry))
                    | (
                        set()
                        if preparation_report is None
                        else set(preparation_report.declared_face_connection_edges)
                    )
                )
            ),
            cancellation_check=cancellation_check,
        )
        if strategy is MeshingStrategy.MAPPED:
            residual = [item for item in plan.faces if not item.structured]
            if residual:
                detail = "; ".join(
                    f"face {item.source_face_id}: {item.reason}"
                    for item in residual[:8]
                )
                raise MeshError(
                    "explicit mapped strategy cannot create mapped blocks for "
                    f"every selected face: {detail}"
                )
        geometry, structured_report = apply_structured_layout(
            geometry,
            plan,
            cancellation_check=cancellation_check,
        )
        phase_seconds["structured_planning_and_application"] = (
            perf_counter() - structured_started
        )

    def triangle_descendants(mapping):
        if not _triangle_faces:
            return frozenset()
        native = frozenset(child for f in _triangle_faces for child in mapping[f])
        if any(child in native for f in source_faces if f not in _triangle_faces
               for child in mapping[f]):
            raise MeshError("structural preparation merged faces with incompatible element policies")
        return native

    prepared_triangles = triangle_descendants(source_to_prepared_faces)
    if structured_report is None:
        prepared_face_strategies = {
            face_id: (
                "mapped"
                if strategy is MeshingStrategy.MAPPED
                or (
                    strategy is MeshingStrategy.AUTO
                    and face_id not in prepared_triangles
                    and _mappable(geometry, face_id)
                )
                else "native"
            )
            for face_id in prepared_faces
        }
        prepared_to_final_faces = {
            prepared_face: (prepared_face,)
            for descendants in source_to_prepared_faces.values()
            for prepared_face in descendants
        }
        prepared_to_final_edges = {
            edge_id: (edge_id,) for edge_id in geometry.edges
        }
    else:
        decisions = {
            item.source_face_id: item for item in structured_report.plan.faces
        }
        prepared_face_strategies = {
            prepared_face: (
                "mapped" if decisions[prepared_face].structured else "native"
            )
            for prepared_face in prepared_faces
        }
        prepared_to_final_faces = dict(
            structured_report.source_to_working_faces
        )
        prepared_to_final_edges = dict(
            structured_report.source_to_working_edges
        )

    source_to_final_faces = _compose_descendants(
        source_to_prepared_faces,
        prepared_to_final_faces,
    )
    _triangle_faces = triangle_descendants(source_to_final_faces)
    source_to_final_edges = _compose_descendants(
        source_to_prepared_edges,
        prepared_to_final_edges,
    )
    faces = tuple(
        dict.fromkeys(
            final_face
            for source_face in source_faces
            for final_face in source_to_final_faces[source_face]
        )
    )
    beams = tuple(
        dict.fromkeys(
            final_edge
            for source_edge in source_beams
            for final_edge in source_to_final_edges[source_edge]
        )
    )
    source_strategies: dict[int, str] = {}
    for source_face in source_faces:
        strategies = {
            prepared_face_strategies[prepared_face]
            for prepared_face in source_to_prepared_faces[source_face]
        }
        source_strategies[source_face] = (
            next(iter(strategies)) if len(strategies) == 1 else "mixed"
        )
    mapped_faces = tuple(
        final_face
        for prepared_face in prepared_faces
        if prepared_face_strategies[prepared_face] == "mapped"
        for final_face in prepared_to_final_faces[prepared_face]
    )
    native_faces = tuple(
        final_face
        for prepared_face in prepared_faces
        if prepared_face_strategies[prepared_face] == "native"
        for final_face in prepared_to_final_faces[prepared_face]
    )
    final_overrides = _remap_edge_divisions(
        source_geometry,
        geometry,
        source_to_final_edges,
        overrides,
    )
    final_beam_offsets = _remap_edge_values(
        source_geometry,
        source_to_final_edges,
        beam_offsets,
        label="beam offset",
    )
    refinements = (
        tuple(_remap_refinements(
            geometry,
            source_to_final_faces,
            source_to_final_edges,
            tuple(item for item in refinements if item.mode != "override"),
        ))
        + _remap_entity_overrides(
            tuple(item for item in refinements if item.mode == "override"),
            source_to_final_faces,
            source_to_final_edges,
        )
    )

    view = GeometryMeshingView(geometry)
    def finish_publication(stage: str, mesh: Mesh, boundary_registry, cancellation_check) -> None:
        # Internal working-copy preparation may advance the source revision.
        # A user callback may not change either publication authority afterward.
        owners = (source_geometry,) if geometry is source_geometry else (source_geometry, geometry)
        bindings = tuple(
            (owner, owner.model_id, owner.revision, owner.tolerance)
            for owner in owners
        )
        curvilinear = tuple(binding for binding in
            {id(item): item for item in material_region_bindings.values()}.values()
            if binding.requires_curvilinear)
        if curvilinear:
            # These are generation-owned authorities captured by this closure;
            # mutable deferred-candidate selections/reports cannot grant transfer.
            if geometry is not source_geometry:
                from .material_source_transfer import _validate_identity_source_publication
                _validate_identity_source_publication(source_geometry, geometry, mesh, boundary_registry)
            from ._authored_component_stage import _mesh_digest
            from ._material_region_binding import boundary_registry_pin
            entry_mesh = _mesh_digest(mesh)
            entry_registry = boundary_registry_pin(boundary_registry)
            if getattr(mesh, 'boundary_registry', None) is not boundary_registry:
                raise MeshError('NURBS final mesh has another boundary registry')
            registry_owner = boundary_registry.view.source
            if not any(registry_owner is owner for owner in owners):
                raise MeshError('NURBS final registry has another geometry owner')
            boundary_registry.view.assert_current(registry_owner)
        if material_beams:
            from ._joint_coverage import require_boundary_beam_coverage
            require_boundary_beam_coverage(
                source_geometry, mesh, source_beams, source_faces, cancellation_check,
                quadratic=order == "quadratic", independent_stations=material_beam_stations,
                beam_offsets=final_beam_offsets,
            )
        _check_cancellation(cancellation_check, stage)
        if curvilinear and (_mesh_digest(mesh) != entry_mesh
                or boundary_registry_pin(boundary_registry) != entry_registry
                or getattr(mesh, 'boundary_registry', None) is not boundary_registry):
            raise MeshError('NURBS final mesh or registry changed during publication callback')
        if not reuse_prepared_working_copy:
            source_view.assert_current()
        view.assert_current()
        for owner, model_id, revision, tolerance in bindings:
            if getattr(owner, "_transaction_journal", None) is not None:
                raise MeshError("cannot publish a mesh during an open geometry transaction")
            if (owner.model_id, owner.revision, owner.tolerance) != (model_id, revision, tolerance):
                raise MeshError("cannot publish a stale geometry-bound mesh after the final callback")
        for binding in {id(item): item for item in material_region_bindings.values()}.values():
            if binding.requires_curvilinear and binding.geometry_approximation_error != geometry_approximation_error:
                raise MeshError('NURBS publication differs from requested approximation limit')
            binding.validate_curvilinear_publication(mesh)
        if curvilinear and geometry is not source_geometry:
            _validate_identity_source_publication(source_geometry, geometry, mesh, boundary_registry)
    active_sheets, active_members = _active_structural_owners(view, faces, beams)
    pipeline = StructuralMeshingPipeline(
        view,
        overlap_policy=overlap_policy,
        mutation_policy=mutation_policy,
        active_sheet_ids=active_sheets,
        active_member_ids=active_members,
    )
    preflight = tuple(pipeline.preflight())
    blocked = _blocked_preflight(preflight)
    if blocked:
        detail = "; ".join(str(item) for item in blocked[:5])
        raise MeshError(
            f"prepared structural meshing preflight blocked generation: {detail}"
        )
    phase_seconds["geometry_and_preflight"] = perf_counter() - preflight_started

    seeding_started = perf_counter()
    seeding_release = None
    imprint_sizing = None
    supplied_seeding = seeding is not None
    size_field = (
        seeding.size_field
        if seeding is not None and seeding.size_field is not None
        else SizeField(geometry, target_size, refinements, active_faces=faces)
    )
    edges = _active_edges(geometry, faces, beams)
    plate_regions, plate_owners = {}, {}
    plate_minima = {}
    web_regions = {}
    if (_policy_front == "auto" and strategy is MeshingStrategy.AUTO
            and preparation_report is not None and preparation_report.face_connections
            and structured_report is None and _native_surface_options is None
            and seeding is None and not final_overrides and not size_field.has_entity_sizes
            and not qualified_s3 and native_options.point_placement == "legacy_lattice"
            and geometry_approximation_error is None and not nurbs_selected):
        from ._planar_imprint import planar_regions, free_edge_minima

        plate_regions, seams = planar_regions(
            source_geometry, geometry, source_faces, source_to_final_faces,
            source_to_final_edges, set(preparation_report.declared_face_connection_edges),
            beams, cancellation_check)
        if plate_regions:
            from ._planar_imprint import release_crossed_webs
            web_regions = release_crossed_webs(
                geometry, plate_regions, source_faces, source_to_final_faces,
                set(preparation_report.declared_face_connection_edges), target_size)
            plate_regions.update(web_regions)
        plate_owners = {f: rep for rep, region in plate_regions.items() for f in region.faces}
        if plate_owners:
            plate_minima = free_edge_minima(geometry, plate_regions, beams, target_size)
            mapped_faces = tuple(f for f in mapped_faces if f not in plate_owners)
            native_faces = tuple(
                sorted(set(native_faces).union(plate_owners)))
            edges = tuple(e for e in edges if e not in seams)
            for f in source_faces:
                if source_to_final_faces[f][0] in plate_owners:
                    source_strategies[f] = "native"
    if seeding is None:
        effective_overrides = dict(final_overrides or {})
        if (order == "linear" and native_options.point_placement == "frontal_delaunay"
                and _native_surface_options is not None and structured_report is None
                and not effective_overrides and size_field.is_uniform and not requested_refinements
                and len(native_faces) == len(faces) and len(faces) > 1
                and any(geometry.faces[f].holes for f in faces)):
            from .quad.opening_sizes import native_strip_minima
            plate_minima = native_strip_minima(
                geometry, faces, size_field.target_size,
                _native_surface_options.max_element_growth, cancellation_check)
        if structured_report is not None:
            mapped_edge_ids = set(_active_edges(geometry, mapped_faces, ()))
            for edge_id, divisions in structured_report.seed_solution.items():
                if edge_id not in mapped_edge_ids:
                    continue
                previous = effective_overrides.setdefault(edge_id, divisions)
                if previous != divisions:
                    raise MeshError(
                        f"structured seed solution for edge {edge_id} ({divisions}) "
                        f"conflicts with explicit override {previous}"
                    )
        released = (native_faces if
            order == "linear" and native_options.point_placement == "frontal_delaunay"
            else (tuple(face_id for face_id in native_faces
                        if _native_planar_support(geometry, face_id) is not None)
                  if not size_field.zones else tuple(plate_owners)))
        solve = partial(
            solve_seeding,
            geometry,
            size_field=size_field,
            overrides=effective_overrides,
            **({"minimum_divisions": plate_minima} if plate_minima else {}),
            edge_ids=edges,
            maximum_adjacent_growth=(None if structured_report is not None else
                (_native_surface_options.max_element_growth
                 if _native_surface_options is not None else None)),
            cancellation_check=cancellation_check,
        )
        try:
            seeding = solve(unstructured_face_ids=released)
        except SeedingInfeasible as refusal:
            # Only a request that would be refused gets here.  Unstructured planar
            # faces need no opposite-side equations, so an explicit native
            # request may drop theirs and try once more.
            planar = tuple(face_id for face_id in native_faces
                           if face_id not in released
                           and _native_planar_support(geometry, face_id) is not None)
            if not (may_release and planar):
                raise
            try:
                seeding = solve(unstructured_face_ids=(*released, *planar))
            except SeedingConflict as retry_error:
                raise refusal from retry_error
            seeding_release = {"released_faces": list(planar), "reason": str(refusal)}
        if (_policy_front == "auto" and mapped_faces and strategy is MeshingStrategy.AUTO
                and preparation_report is not None and preparation_report.face_connections
                and any(len(children) > 1 for children in source_to_final_faces.values())
                and structured_report is None and seeding_release is None
                and _native_surface_options is None and size_field.is_uniform
                and geometry_approximation_error is None and not nurbs_selected):
            from ._imprint_seeding import localize_imprint_seeds

            seeding, imprint_sizing = localize_imprint_seeds(
                geometry, mapped_faces, seeding, solve, released=released,
                protected=set(effective_overrides).union(beams),
                cancellation_check=cancellation_check)
    hard_plates = {plate_owners[f] for source in _all_quad_faces
                   for f in source_to_final_faces.get(source, ()) if f in plate_owners}
    joint_parameters = {}
    if web_regions and size_field.is_uniform:
        from ._planar_imprint import grade_joint_ports
        seeding, joint_parameters = grade_joint_ports(
            geometry, plate_regions, seeding, beams, cancellation_check,
            solve, released, plate_minima)
    if hard_plates:
        from ._planar_imprint import refine_component
        seeding = refine_component(
            geometry, mapped_faces, seeding, [plate_regions[f] for f in sorted(hard_plates)],
            cancellation_check)
    phase_seconds["seeding"] = perf_counter() - seeding_started
    _check_cancellation(cancellation_check, "hybrid seeding complete")

    # A material edge gets its canonical stations from the owner. Building a
    # second beam chain first would freeze the shell at the mapped seed count.
    material_beams = False
    material_beam_stations = {}
    # A face target also populates derived edge sizes. Only the explicit
    # controls distinguish that case from a separate edge-size request.
    material_beam_sizes = {
        item.ref.id for item in _remaining_overrides
        if item.ref.kind == "edge" and _independent_beams
    }
    if material_beam_sizes:
        material_beam_sizes.intersection_update(source_beams)
    material_sizes = bool(_remaining_overrides) and all(
        item.ref.kind == "face" or (item.ref.kind == "edge" and item.ref.id in material_beam_sizes)
        for item in _remaining_overrides
    )
    if (beams and nurbs_selected and _policy_front == "prepared" and not mapped_faces
            and (not _remaining_overrides or material_sizes)
            and not supplied_seeding and not _defer_finalization
            and all(source_to_final_edges[e] == (e,) for e in source_beams)
            and all(source_to_final_faces[f] == (f,) for f in source_faces)
            and set(generation_curvilinear_faces(geometry, native_faces)) == set(native_faces)
            and not any(face_interior_edges(geometry, f) for f in native_faces)):
        from ._boundary_b3 import all_boundary_beams
        material_beams = all_boundary_beams(geometry, beams, native_faces, quadratic=False)
    if mapped_faces or (beams and not material_beams):
        mapped_started = perf_counter()
        _check_cancellation(cancellation_check, "mapped generation start")
        mesh = generate_mapped_mesh(
            geometry,
            target_size=target_size,
            overrides=final_overrides,
            beam_edges=beams,
            beam_offsets=final_beam_offsets,
            face_ids=mapped_faces,
            seeding=seeding,
            refinements=refinements,
            order=order,
            # Own-size beams are built after the native faces, on the final
            # canonical chains.
            _independent_beams=False,
            _beam_shell=_beam_shell,
        )
        _check_cancellation(cancellation_check, "mapped generation complete")
        phase_seconds["mapped_generation"] = perf_counter() - mapped_started
    else:
        mesh = Mesh(
            geometry_model_id=geometry.model_id,
            geometry_revision=geometry.revision,
            seeding=seeding,
            order=order,
        )

    from ._material_region_binding import prepare_material_regions
    quadratic_material = order == "quadratic" and nurbs_selected
    material_region_bindings = prepare_material_regions(
        geometry, native_faces, source_to_final_faces, order="linear" if quadratic_material else order,
        quadratic_material=quadratic_material,
        native_options=native_options, supplied_seeding=supplied_seeding,
        edge_overrides=final_overrides or {}, cancellation_check=cancellation_check,
        geometry_approximation_error=geometry_approximation_error)
    for source in _connected_extrusions:
        children = set(source_to_final_faces[source])
        if (not preparation_report or not preparation_report.face_connections
                or not children or not children.issubset(material_region_bindings)
                or any(not material_region_bindings[f].face_ids.issubset(children)
                       for f in children)
                or not any(material_region_bindings[f].region.interior_constraints
                           for f in children)):
            raise MeshError("connected extrusion requires a complete prepared material region")
    cancelled_region_edges = {handle.id for binding in material_region_bindings.values()
                              for handle in binding.region.cancelled_seams}
    boundary_registry = GlobalEdgeBoundaryRegistry(view)
    triangulation_backend_by_face: dict[int, Mapping[str, Any]] = {
        int(face_id): {
            "requested_backend": "mapped",
            "selected_backend": "mapped",
            "actual_backend": "mapped",
            "fallback_reason": None,
            "phase_seconds": {},
        }
        for face_id in mapped_faces
    }
    owner_stations = {}
    curvilinear_bindings = tuple(binding for binding in
        {id(item): item for item in material_region_bindings.values()}.values()
        if binding.requires_curvilinear)
    if quadratic_material and (not curvilinear_bindings or mapped_faces
            or set(native_faces) != {b.representative for b in curvilinear_bindings}
            or any(b.region.interior_constraints for b in curvilinear_bindings)):
        raise MeshError("Quadratic material cells require complete source regions without internal traces")
    # Source parameters are identities, not a grading hint. Refine the actual
    # FE stations through the owner, then authenticate their shared-edge union
    # on every incident material region before allocating any mesh nodes.
    from ._material_region_binding import _balanced_station_union, _prepare_curvilinear_station_union
    material_gradation = (
        (native_options.metric_field.maximum_gradation if native_options.metric_field is not None else 1.5)
        if curvilinear_bindings and native_options.point_placement == 'frontal_delaunay'
        and native_options.metric_mode == 'isotropic_spatial'
        and native_options.experimental_metric_provider is None else None)
    if (len(curvilinear_bindings) == len(faces) == 1 and not mapped_faces and not beams
            and strategy is MeshingStrategy.NATIVE and _nurbs_tensor is None
            and default_native_controls and order == "linear" and recombine
            and not supplied_seeding and not final_overrides and not requested_refinements
            and size_field.is_uniform and structured_report is None):
        # A straight edge can still border a twisted patch. Interior-only
        # retries cannot shorten those edges once the owner freezes stations.
        proposed = curvilinear_bindings[0].bilinear_seed_size(size_field.target_size, cancellation_check)
        if proposed < size_field.target_size:
            size_field = SizeField(geometry, proposed, active_faces=faces)
            seeding = solve(size_field=size_field, unstructured_face_ids=released)
            mesh.seeding = seeding
    if (len(curvilinear_bindings) == len(faces) == 1 and not mapped_faces and not beams
            and strategy is MeshingStrategy.NATIVE and _nurbs_tensor is None
            and order == "linear" and not recombine and not supplied_seeding
            and not final_overrides and not requested_refinements
            and size_field.is_uniform and structured_report is None
            and material_gradation is not None and native_options.metric_field is None
            and min(native_options.max_insertions, native_options.max_topology_operations) > 0):
        binding = curvilinear_bindings[0]
        if binding._local_allocation() is not None and binding._quadratic_extrusion_front():
            # This attempt alone can use the matched ruling proposal, both
            # when sampling the boundary and later in the frontal queue.
            binding._curvilinear_state['extrusion_front'] = True
    material_seed = seeding
    policy_material = (_policy_front == "prepared" and not mapped_faces
                       and set(native_faces) == {b.representative for b in curvilinear_bindings}
                       and not any(b.region.interior_constraints for b in curvilinear_bindings))
    if material_beams:
        if (set(native_faces) != {b.representative for b in curvilinear_bindings}
                or any(b.region.interior_constraints for b in curvilinear_bindings)
                or not set(beams).issubset({
                    p.source_edge for b in curvilinear_bindings
                    for loop in b.region.boundaries for p in loop})):
            raise MeshError("boundary beam requires a complete owner material chain")
        # These options are consumed by final boundary assembly. All other
        # controls still have to pass the tensor request contract.
        shell_request = dict(corner_request, beam_edges=(), member_ids=(), beam_offsets=None)
        if material_beam_sizes:
            # Independent beam targets are consumed after shell promotion.
            # Keep every face target and spatial control in the shell gate.
            shell_request["refinements"] = tuple(
                item for item in requested_refinements
                if not (item.mode == "override" and item.ref.kind == "edge"
                        and item.ref.id in material_beam_sizes)
            )
        _nurbs_tensor_refusal = request_refusal(shell_request, native_options, _quad_normalized)
        spatial_cut_grid = bool(_nurbs_tensor_refusal and requested_refinements
            and request_refusal(shell_request, native_options, _quad_normalized,
                                spatial_cut_grid=True, triangle_grid=triangle_grid_request) is None)
    cut_stations = {}
    triangle_grids = set()
    ring_plans = {}
    free_material = ((quadratic_material or policy_material) and _nurbs_tensor
                     and material_gradation is not None and not supplied_seeding
                     and not final_overrides and (not beams or material_beams)
                     and (recombine or (triangle_grid_request and spatial_cut_grid)))
    if (free_material and (not _nurbs_tensor_refusal or spatial_cut_grid)
            and (not size_field.edge_sizes or material_sizes)):
        from ._material_cut_grid import coordinate_grids, cut_parameters, extend_cut_charts, share_triangle_rims
        from ._material_region_binding import straight_material_plane
        cut_charts, ring_frames = {}, {}
        for binding in curvilinear_bindings:
            face = binding.representative
            if spatial_cut_grid or (face not in _triangle_faces and (
                    len(binding.region.boundaries) > 1 or straight_material_plane(geometry, face))):
                layout = cut_parameters(binding, size_field, cancellation_check, material_gradation,
                                        charts=cut_charts)
                if layout:
                    cut_stations[face] = layout
                elif len(binding.region.boundaries) > 1 and _nurbs_tensor == "allowed":
                    from ._material_rings import ring_frame
                    quality = (_native_surface_options if _native_surface_options is not None
                               else structured_report.plan.options if structured_report is not None else None)
                    if _annular_growth_limit < 1.5:
                        quality = quality or StructuredMeshingOptions()
                        quality = replace(quality, max_element_growth=min(
                            quality.max_element_growth, _annular_growth_limit))
                    frame = ring_frame(binding, size_field, cancellation_check, material_gradation,
                                       cut_charts, quality)
                    if frame is not None:
                        ring_frames[face] = frame
        if _nurbs_tensor == "allowed" and not spatial_cut_grid:
            # Extend from trimmed owners to otherwise unplanned neighbors.
            extend_cut_charts(curvilinear_bindings, cut_charts, size_field,
                              cancellation_check, material_gradation)
        coordinate_grids(geometry, cut_charts, cut_stations, cancellation_check, material_gradation,
                         rings=ring_frames, plans=ring_plans)
        if spatial_cut_grid and _nurbs_tensor == "allowed":
            triangle_grids = cut_stations.keys() & _triangle_faces
        del cut_charts, ring_frames
        share_triangle_rims(curvilinear_bindings, cut_stations, _triangle_faces)
    if free_material and not _nurbs_tensor_refusal and size_field.is_uniform:
        from ._material_tensor_sizing import tensor_divisions
        proposal = tensor_divisions(geometry, curvilinear_bindings, seeding,
                                    material_gradation, cancellation_check)
        if proposal:
            material_seed = {**seeding.divisions, **proposal}
    station_options = dict(cut_stations=cut_stations,
        quadratic_free=quadratic_material and not supplied_seeding and not final_overrides)
    station_gradation = {}
    if material_gradation is not None and native_options.metric_field is None:
        # The default gradation, not one that was asked for.
        owner_stations = _balanced_station_union(
            geometry, curvilinear_bindings, material_seed, size_field, cancellation_check,
            report=station_gradation, **station_options)
    else:
        owner_stations = _prepare_curvilinear_station_union(
            geometry, curvilinear_bindings, material_seed, size_field, cancellation_check,
            maximum_gradation=material_gradation, **station_options)
    grid_faces = (cut_stations.keys() - _triangle_faces) | triangle_grids
    del cut_stations, station_options
    _ensure_edge_registry(
        geometry,
        view,
        mesh,
        boundary_registry,
        tuple(edge for edge in edges if edge not in cancelled_region_edges),
        seeding,
        size_field,
        order,
        owner_stations=owner_stations, joint_parameters=joint_parameters,
        shared_quadratic_edges=frozenset(
            edge for edge in _shared_quadratic_edges if order == "quadratic"
            and tuple(source_to_final_edges.get(edge, ())) == (edge,)
        ),
    )
    for binding in {id(item): item for item in material_region_bindings.values()}.values():
        binding.prepare_curvilinear_chords(mesh, boundary_registry, cancellation_check)
    # Every canonical NURBS face requires the receipt route, including direct
    # native requests whose controls are outside its admitted linear scope.
    missing_nurbs = [face for face in generation_curvilinear_faces(geometry, native_faces)
                     if face not in material_region_bindings]
    if missing_nurbs:
        raise MeshError('NURBS approximation requires linear owner-bound frontal material regions')
    prepared_declared_junction_edges = set(
        _geometry_plate_junction_edge_ids(geometry)
    ) | (
        set()
        if preparation_report is None
        else set(preparation_report.declared_face_connection_edges)
    )
    native_face_set = set(native_faces)
    edge_faces: dict[int, set[int]] = {}
    for selected_face in faces:
        selected = geometry.faces[selected_face]
        for loop in (selected.loop, *selected.holes):
            for oriented in loop:
                edge_faces.setdefault(int(oriented.edge), set()).add(int(selected_face))
    automatically_seeded_shared_edges = frozenset(
        edge_id
        for edge_id, incident_faces in edge_faces.items()
        if (len(incident_faces) > 1 or all(
            isinstance(geometry.faces[face_id].surface, Cone)
            or isinstance(geometry.faces[face_id].surface, ExtrudedSurface)
            for face_id in incident_faces))
        and incident_faces.issubset(native_face_set)
        and edge_id not in set(final_overrides or {})
        and edge_id not in set(beams)
        and isinstance(geometry.edges[edge_id].curve, Straight)
        and not supplied_seeding
        and order == "linear"
    )
    protected_region_constraints = {
        int(path.source_edge) for binding in material_region_bindings.values()
        for path in binding.region.interior_constraints}
    # Physical intervals inside a union have two local incident cells. The
    # boundary-only shared-split propagator cannot represent such a split.
    automatically_seeded_shared_edges = automatically_seeded_shared_edges - protected_region_constraints
    shared_node_reservations = ComponentNodeReservationPool(mesh)
    component_seed_registry = ComponentSeedRegistry(
        _next_identifier(mesh.nodes),
        reservation_pool=shared_node_reservations,
    )
    component_seed_registry._material_region_representatives = {
        face: binding.representative for face, binding in material_region_bindings.items()}
    final_declared_junction_edges = frozenset(
        final_edge
        for prepared_edge in prepared_declared_junction_edges
        for final_edge in prepared_to_final_edges.get(
            int(prepared_edge), (int(prepared_edge),)
        )
    )
    from ._cylindrical_public import component_local_split_edges, prepare_bindings

    cylindrical_bindings = prepare_bindings(
        geometry, native_faces, native_options, cancellation_check
    )
    automatically_seeded_shared_edges = component_local_split_edges(
        geometry, automatically_seeded_shared_edges, cylindrical_bindings
    )
    material_input_eligibility = None
    if material_region_bindings:
        material_edges = {
            int(path.source_edge) for binding in material_region_bindings.values()
            for paths in binding.region.boundaries for path in paths
        } | protected_region_constraints
        edge_terms = {}
        for edge_id in sorted(material_edges):
            incident = edge_faces.get(edge_id, set())
            terms = {
                'shared_or_analytic_supports': bool(incident) and (
                    len(incident) > 1 or all(
                        isinstance(geometry.faces[face].surface, Cone)
                        or isinstance(geometry.faces[face].surface, ExtrudedSurface)
                        for face in incident)),
                'all_native_faces': bool(incident) and incident.issubset(native_face_set),
                'not_overridden': edge_id not in set(final_overrides or {}),
                'no_beam': edge_id not in set(beams),
                'straight_curve': isinstance(geometry.edges[edge_id].curve, Straight),
                'default_seeding': not supplied_seeding,
                'linear_order': order == 'linear',
                'not_region_interior': edge_id not in protected_region_constraints,
            }
            prior_eligible = all(terms.values())
            terms['component_local_allowed'] = (
                edge_id in automatically_seeded_shared_edges if prior_eligible else True)
            terms['selected'] = all(terms.values())
            if terms['selected'] != (edge_id in automatically_seeded_shared_edges):
                raise MeshError('material input eligibility differs from the selected route')
            edge_terms[edge_id] = terms
        material_input_eligibility = {
            'model_id': str(geometry.model_id), 'revision': geometry.revision,
            'edges': edge_terms,
        }
    for face_id in native_faces:
        if plate_owners.get(face_id, face_id) != face_id:
            continue
        material_region_binding = material_region_bindings.get(face_id)
        if material_region_binding is not None and face_id != material_region_binding.representative:
            continue
        quadratic_cylinder = order == "quadratic" and face_id in cylindrical_bindings
        face_diagnostics = _mesh_native_face(
            geometry,
            mesh,
            face_id,
            order="linear" if quadratic_material else order,
            recombine=bool(recombine) and not quadratic_cylinder and face_id not in _triangle_faces,
            native_backend=native_backend,
            native_options=NativeMeshingOptions() if quadratic_cylinder else native_options,
            # Each plate is meshed at its own target; with no entity sizes this
            # is the same field object as before.
            size_field=size_field.face_view(face_id),
            metric_model_uuid=str(source_geometry.model_id),
            metric_geometry_revision=int(source_geometry.revision),
            boundary_registry=boundary_registry,
            automatically_seeded_shared_edges=automatically_seeded_shared_edges,
            component_seed_registry=component_seed_registry,
            quality_options=(
                _native_surface_options
                if _native_surface_options is not None
                else (
                    None
                    if structured_report is None
                    else structured_report.plan.options
                )
            ),
            declared_junction_edges=final_declared_junction_edges,
            evaluate_declared_junction_alignment=(
                _evaluate_declared_junction_alignment
            ),
            refine_declared_junction_transition=(
                _refine_declared_junction_transition
            ),
            cancellation_check=cancellation_check,
            _cylindrical_binding=None if quadratic_cylinder else cylindrical_bindings.get(face_id),
            _plate_loops=plate_regions[face_id].loops if face_id in plate_regions else (),
            _plate_all_quad=face_id in hard_plates,
            _material_region_binding=material_region_binding,
            _material_input_eligibility=material_input_eligibility,
            _quadratic_material_count=len(curvilinear_bindings) if quadratic_material else 0,
            _respect_growth_limit=_respect_native_growth_limit,
            _nurbs_tensor=None if face_id in _triangle_faces and face_id not in triangle_grids else _nurbs_tensor,
            _triangle_grid=face_id in triangle_grids,
            _nurbs_tensor_refusal=(None if spatial_cut_grid and face_id in grid_faces
                                   else _nurbs_tensor_refusal),
            _graded_cut=face_id in grid_faces and (
                spatial_cut_grid or not geometry.faces[face_id].holes or straight_material_plane(geometry, face_id)),
            _ring_plan=ring_plans.get(face_id),
        )
        triangulation_backend_by_face[int(face_id)] = face_diagnostics
        if face_id in plate_regions:
            # One record and one elapsed time per generated component.
            face_diagnostics["plate_region_faces"] = list(plate_regions[face_id].faces)
        if material_region_binding is not None:
            for consumed in material_region_binding.face_ids:
                triangulation_backend_by_face[consumed] = face_diagnostics
        _check_cancellation(cancellation_check, f"native face {face_id} complete")

    if quadratic_material and len(curvilinear_bindings) > 1:
        from ._quadratic_material import promote_material
        promote_material(mesh, boundary_registry, curvilinear_bindings,
                         set(component_seed_registry.assigned_node_ids), cancellation_check)

    final_cylindrical_repairs = {}
    if order == "linear" and native_faces and cylindrical_bindings:
        from ._shared_triangle_split import repair_all_completed_cylindrical_neighbours
        final_cylindrical_repairs = repair_all_completed_cylindrical_neighbours(
            mesh,geometry,cylindrical_bindings,component_seed_registry,
            cancellation_check=cancellation_check,
            refinement_options=native_options or NativeMeshingOptions())

    if getattr(component_seed_registry, "_deferred_cylindrical_components", None):
        from ._cylindrical_recombine import finalize_components

        finalize_components(geometry, mesh, component_seed_registry, cancellation_check)

    if order == "quadratic" and native_faces and cylindrical_bindings:
        from ._cylindrical_public import finish_quadratic_components

        mesh = finish_quadratic_components(
            geometry, mesh, cylindrical_bindings, boundary_registry,
            native_options=native_options, size_field=size_field,
            quality_options=(_native_surface_options if _native_surface_options is not None
                             else None if structured_report is None else structured_report.plan.options),
            recombine=recombine, backend=native_backend, triangle_faces=_triangle_faces,
            pinned_edges=final_overrides or (), beam_edges=beams,
            declared_junction_edges=final_declared_junction_edges,
            supplied_seeding=supplied_seeding,
            metric_model_uuid=str(source_geometry.model_id),
            metric_geometry_revision=int(source_geometry.revision),
            face_diagnostics=triangulation_backend_by_face,
            cancellation_check=cancellation_check,
        )

    for representative, settings in getattr(component_seed_registry, '_material_region_quality_settings', {}).items():
        _check_cancellation(cancellation_check, f'material region {representative} final quality')
        binding = material_region_bindings[representative]
        triangulation_backend_by_face[representative]['material_region_final_physical_quality'] = (
            binding.certify_published(mesh, boundary_registry, settings, cancellation_check))

    if material_beams:
        from ._boundary_b3 import build_boundary_beams
        build_boundary_beams(geometry, mesh, beams, final_beam_offsets or {},
                             cancellation_check, material=True)
        _rebuild_member_groups(geometry, mesh)
    if _independent_beams and beams:
        from ._independent_beams import apply_independent_beams

        apply_independent_beams(
            geometry,
            mesh,
            beams,
            size_field,
            final_beam_offsets,
            {
                int(use.edge)
                for face in geometry.faces.values()
                for loop in (face.loop, *face.holes)
                for use in loop
            },
            cancellation_check=cancellation_check,
            station_plans=material_beam_stations if material_beams else None,
        )
        _check_cancellation(cancellation_check, "independent beams complete")

    for sheet_id, sheet in geometry.sheets.items():
        element_ids = {
            int(element_id)
            for face_use_id in sheet.face_use_ids
            for element_id in mesh.elements_of_face.get(
                geometry.face_uses[face_use_id].face_id, ()
            )
        }
        mesh.elements_of_sheet[int(sheet_id)] = sorted(element_ids)

    # Qualified-S3 topology admission needs the same explicit junction authority
    # as the later whole-mesh quality gate.  Publish it before S3 preparation;
    # the post-remap assignment below remains the final canonicalization step.
    prepared_mesh_junction_edges = (
        set()
        if preparation_report is None
        else set(
            _prepared_plate_junction_edges(
                mesh,
                preparation_report,
                prepared_to_final_edges,
            )
        )
    )
    mesh.declared_plate_junction_edges = tuple(
        sorted(
            prepared_mesh_junction_edges
            | set(_topology_plate_junction_edges(mesh, geometry))
        )
    )

    qualified_s3_record: dict[str, Any] | None = None
    # Structured/hybrid generation has an established quality fallback below.
    # Do not ask the bounded S3 repairer to qualify a candidate that the
    # mesher already knows it will discard: complex junction transitions can
    # contain hundreds of poor triangles while the deterministic native
    # fallback is admissible without repair.  The recursive fallback has no
    # structured report and therefore reaches the S3 gate normally.
    selection_quality: dict[str, Any] | None = None
    if structured_report is not None:
        selection_quality = _structured_quality_report(
            mesh, structured_report.plan.options
        )
    defer_qualified_s3 = bool(
        qualified_s3
        and structured_report is not None
        and not selection_quality["accepted"]
    )
    def retain_material_cells():
        from ._material_region_binding import retain_curvilinear_reference_candidates
        retain_curvilinear_reference_candidates(mesh, tuple(
            (binding.geometry, binding.collection, binding._curvilinear_state['chords'],
             binding._curvilinear_state['cells'])
            for binding in {id(item): item for item in material_region_bindings.values()}.values()
            if binding.requires_curvilinear), boundary_registry=boundary_registry)
    if qualified_s3 and not defer_qualified_s3:
        retain_material_cells()
        qualified_s3_started = perf_counter()
        _check_cancellation(
            cancellation_check, "qualified S3 production preparation start"
        )
        mesh, qualified_s3_record = prepare_qualified_s3_mesh(mesh, geometry)
        qualified_s3_record["authority_model"].update(
            {
                "source_model_id": str(source_geometry.model_id),
                "source_revision": int(source_geometry.revision),
            }
        )
        _check_cancellation(
            cancellation_check, "qualified S3 production preparation complete"
        )
        phase_seconds["qualified_s3_preparation"] = (
            perf_counter() - qualified_s3_started
        )

    # External identity cache preserves canonical Mesh schema. Copies and
    # serialization acquire no authority; all use requires fresh owner checks.
    retain_material_cells()
    candidate_runtime = new_candidate_runtime()
    candidate_runtime["operation_counts"] = operation_counts
    if _nurbs_tensor == 'mapped':
        source_strategies = {face: 'mapped' for face in source_faces}
        mapped_faces = tuple(faces)
    candidate = _HybridCandidateContext(
        source_geometry=source_geometry,
        working_geometry=geometry,
        view=view,
        pipeline=pipeline,
        publication_guard=finish_publication,
        mesh=mesh,
        preflight=preflight,
        preparation_report=preparation_report,
        structured_report=structured_report,
        source_faces=source_faces,
        faces=faces,
        mapped_faces=mapped_faces,
        source_to_final_faces=source_to_final_faces,
        source_to_final_edges=source_to_final_edges,
        prepared_to_final_edges=prepared_to_final_edges,
        source_strategies=source_strategies,
        triangulation_backend_by_face=triangulation_backend_by_face,
        boundary_registry=boundary_registry,
        final_declared_junction_edges=final_declared_junction_edges,
        final_cylindrical_repairs=final_cylindrical_repairs,
        target_size=target_size,
        certification_mode=certification_mode,
        change_set=change_set,
        audit_policy=audit_policy,
        qualified_s3_record=qualified_s3_record,
        defer_qualified_s3=defer_qualified_s3,
        reuse_prepared_working_copy=reuse_prepared_working_copy,
        phase_seconds=phase_seconds,
        runtime=candidate_runtime,
    )
    if geometry_approximation_error is not None:
        candidate.extra_diagnostics['geometry_approximation_error'] = geometry_approximation_error
    if material_beams:
        for key in ("boundary_beam_edges", "curved_beam_b3"):
            if key in mesh.hybrid_diagnostics:
                candidate.extra_diagnostics[key] = mesh.hybrid_diagnostics[key]
    candidate.region_owners = dict(plate_owners)
    candidate.region_owners.update({
        f: binding.representative for f, binding in material_region_bindings.items()
        if len(binding.face_ids) > 1})
    candidate.region_interior = frozenset(
        (binding.representative, path.source_edge)
        for binding in material_region_bindings.values()
        for path in binding.region.interior_constraints)
    candidate.pipeline._region_owners = candidate.region_owners
    if plate_owners:
        candidate.extra_diagnostics["planar_imprint"] = {
            "regions": len(plate_regions) - len(web_regions), "web_faces": len(web_regions),
            "prepared_faces": len(plate_owners), "graded_chains": len(joint_parameters),
            "cancelled_seams": len(seams), "subdivided_regions": len(hard_plates)}
    if imprint_sizing is not None:
        candidate.extra_diagnostics["imprint_sizing"] = imprint_sizing
    if seeding_release is not None:
        candidate.extra_diagnostics['seeding_release'] = seeding_release
    if station_gradation:
        candidate.extra_diagnostics['boundary_station_gradation'] = station_gradation
    if _defer_finalization:
        # Deferred candidate generation: the caller owns candidate selection
        # and applies connectivity exactly once, to the selected candidate
        # only.  The carrier propagates this candidate's own working
        # geometry, view, pipeline, ownership maps, and diagnostics even
        # though its structured_report is None.
        return candidate

    if structured_report is None:
        # Standalone native/mapped routes stay eager: one candidate is
        # generated and finalized immediately.
        return _finalize_hybrid_candidate(
            candidate, cancellation_check=cancellation_check
        )

    if qualified_s3 and not defer_qualified_s3:
        # Qualified-S3 preparation may have repaired the candidate, so the
        # selection gate must judge the prepared mesh.  Without preparation
        # the mesh is unchanged and the selection report is already exact.
        gate_quality = _structured_quality_report(
            mesh, structured_report.plan.options
        )
    else:
        gate_quality = selection_quality
    assert gate_quality is not None
    if gate_quality["accepted"]:
        return _finalize_hybrid_candidate(
            candidate, cancellation_check=cancellation_check
        )

    # The structured candidate was rejected.  Search the established
    # structured -> native -> refined -> conservative chain with deferred
    # candidates; connectivity is applied once, after a candidate is
    # selected and all of its shell repairs are complete.
    message = _quality_rejection_message(gate_quality)
    from ._growth_point_repair import best_stage, repair_growth_by_moving_points

    def moved_points(context, quality, stage):
        # Automatic's last step: the one candidate it asked for, repaired or refused.
        repaired, accepted, record = repair_growth_by_moving_points(
            context.working_geometry, context.mesh, quality, structured_report.plan.options,
            cancellation_check=cancellation_check)
        if repaired is None:
            raise StructuredQualityRejected(
                f"{_quality_rejection_message(quality)}; moving points beside uneven neighbours did not repair it")
        made = context.with_mesh(repaired)
        made.extra_diagnostics["growth_point_repair"] = {**record, "candidate": stage}
        return made, accepted

    if _growth_repair == "structured":
        repaired, _quality = moved_points(candidate, gate_quality, "structured")
        # Any admission given before the points moved is gone: ask for it on the final mesh.
        repaired.defer_qualified_s3 = qualified_s3
        return _finalize_hybrid_candidate(repaired, cancellation_check=cancellation_check)
    if strategy is MeshingStrategy.MAPPED:
        raise MeshError(
            f"explicit mapped strategy rejected: {message}. "
            "Relax the documented quality policy only after reviewing "
            "the reported stable element IDs."
        )
    _check_cancellation(
        cancellation_check,
        "structured quality rejected; native fallback start",
    )
    mapped_working_elements = {
        int(element_id)
        for face_id in mapped_faces
        for element_id in mesh.elements_of_face.get(face_id, ())
    }
    metrics = regularity_metrics(
        mesh,
        target_size=target_size,
        minimum_size_ratio=(
            structured_report.plan.options.minimum_size_ratio
        ),
        maximum_size_ratio=(
            structured_report.plan.options.maximum_size_ratio
        ),
        mapped_element_ids=mapped_working_elements,
    )
    chain_phase_sources: list[dict] = [phase_seconds]
    chain_candidate_count = 1
    chain_operation_counts: dict[str, int] = dict(
        candidate.runtime.get("operation_counts") or {}
    )

    def _adopt(child: _HybridCandidateContext) -> _HybridCandidateContext:
        nonlocal chain_candidate_count
        chain_candidate_count += int(child.runtime.get("candidate_count", 1))
        merge_operation_counts(
            chain_operation_counts, child.runtime.get("operation_counts") or {}
        )
        chain_phase_sources.append(child.phase_seconds)
        child_runtime_phases = dict(child.runtime.get("phase_seconds") or {})
        if child_runtime_phases:
            chain_phase_sources.append(child_runtime_phases)
        return child

    fallback = _adopt(generate_hybrid_mesh_result(
        source_geometry,
        _release_planar_on_infeasible=may_release,
        geometry_approximation_error=geometry_approximation_error,
        target_size=target_size,
        strategy=MeshingStrategy.AUTO,
        native_options=native_options,
        overrides=overrides,
        beam_edges=requested_beam_edges,
        beam_offsets=beam_offsets,
        member_ids=requested_member_ids,
        face_ids=requested_face_ids,
        seeding=requested_seeding,
        refinements=requested_refinements,
        order=order,
        recombine=recombine,
        native_backend=native_backend,
        structured_options=None,
        structural_preparation=structural_preparation,
        qualified_s3=qualified_s3,
        overlap_policy=overlap_policy,
        mutation_policy=mutation_policy,
        certification_mode=certification_mode,
        change_set=change_set,
        audit_policy=audit_policy,
        cancellation_check=cancellation_check,
        _native_surface_options=structured_report.plan.options,
        _defer_finalization=True,
    ))
    fallback_quality = _structured_quality_report(
        fallback.mesh,
        structured_report.plan.options,
    )
    if (
        not fallback_quality["accepted"]
        and _growth_repair is None
        and _evaluate_declared_junction_alignment
        and fallback.mesh.declared_plate_junction_edges
    ):
        aligned_quality = fallback_quality
        fallback_source_diagnostics = _source_backend_diagnostics(
            {
                face_id: fallback.source_to_final_faces[face_id]
                for face_id in fallback.source_faces
            },
            fallback.source_strategies,
            fallback.triangulation_backend_by_face,
        )
        aligned_strategies = {
            str(working_face_id): working_values.get(
                "quality_optimization", {}
            ).get("selected_strategy")
            for _face_id, values in sorted(
                fallback_source_diagnostics.items()
            )
            if isinstance(values, Mapping)
            for working_face_id, working_values in zip(
                values.get("working_face_ids", ()),
                values.get("working_face_diagnostics", ()),
            )
        }
        repaired_mesh, repaired_quality, repair_diagnostics = (
            _junction_growth_repair(
                fallback.working_geometry,
                fallback.mesh,
                aligned_quality,
                structured_report.plan.options,
            )
        )
        if repaired_mesh is not None:
            # with_mesh invalidates any earlier qualified-S3 record:
            # the repair moved candidate nodes, so the record no longer
            # describes the repaired shell.
            fallback = fallback.with_mesh(repaired_mesh)
            fallback.extra_diagnostics[
                "alignment_candidate_repaired"
            ] = {
                "reason": "declared_junction_growth_transition",
                "aligned_selected_strategy_by_face": aligned_strategies,
                "initial_quality": aligned_quality,
                "accepted_quality": repaired_quality,
                "repair": dict(repair_diagnostics),
            }
            fallback.extra_diagnostics[
                "junction_growth_repair"
            ] = dict(repair_diagnostics)
            fallback_quality = repaired_quality
        else:
            refined = _adopt(generate_hybrid_mesh_result(
                source_geometry,
                _release_planar_on_infeasible=may_release,
                geometry_approximation_error=geometry_approximation_error,
                target_size=target_size,
                strategy=MeshingStrategy.AUTO,
                native_options=native_options,
                overrides=overrides,
                beam_edges=requested_beam_edges,
                beam_offsets=beam_offsets,
                member_ids=requested_member_ids,
                face_ids=requested_face_ids,
                seeding=requested_seeding,
                refinements=requested_refinements,
                order=order,
                recombine=recombine,
                native_backend=native_backend,
                structured_options=None,
                structural_preparation=structural_preparation,
                overlap_policy=overlap_policy,
                mutation_policy=mutation_policy,
                certification_mode=certification_mode,
                change_set=change_set,
                audit_policy=audit_policy,
                cancellation_check=cancellation_check,
                _native_surface_options=structured_report.plan.options,
                _refine_declared_junction_transition=True,
                _defer_finalization=True,
            ))
            refined_quality = _structured_quality_report(
                refined.mesh,
                structured_report.plan.options,
            )
            if refined_quality["accepted"]:
                refined.extra_diagnostics[
                    "alignment_candidate_repaired"
                ] = {
                    "reason": "local_collar_transition_refinement",
                    "aligned_selected_strategy_by_face": aligned_strategies,
                    "initial_quality": aligned_quality,
                    "accepted_quality": refined_quality,
                }
                fallback = refined
                fallback_quality = refined_quality
            else:
                conservative = _adopt(generate_hybrid_mesh_result(
                    source_geometry,
                    _release_planar_on_infeasible=may_release,
                    geometry_approximation_error=geometry_approximation_error,
                    target_size=target_size,
                    strategy=MeshingStrategy.AUTO,
                    native_options=native_options,
                    overrides=overrides,
                    beam_edges=requested_beam_edges,
                    beam_offsets=beam_offsets,
                    member_ids=requested_member_ids,
                    face_ids=requested_face_ids,
                    seeding=requested_seeding,
                    refinements=requested_refinements,
                    order=order,
                    recombine=recombine,
                    native_backend=native_backend,
                    structured_options=None,
                    structural_preparation=structural_preparation,
                    overlap_policy=overlap_policy,
                    mutation_policy=mutation_policy,
                    certification_mode=certification_mode,
                    change_set=change_set,
                    audit_policy=audit_policy,
                    cancellation_check=cancellation_check,
                    _native_surface_options=structured_report.plan.options,
                    _evaluate_declared_junction_alignment=False,
                    _defer_finalization=True,
                ))
                conservative_quality = _structured_quality_report(
                    conservative.mesh,
                    structured_report.plan.options,
                )
                if conservative_quality["accepted"]:
                    conservative.extra_diagnostics[
                        "alignment_candidate_rejected"
                    ] = {
                        "reason": "whole_mesh_quality_regression",
                        "aligned_selected_strategy_by_face": (
                            aligned_strategies
                        ),
                        "aligned_quality": aligned_quality,
                        "refined_aligned_quality": refined_quality,
                        "accepted_baseline_quality": conservative_quality,
                        "comparison": _quality_rejection_details(
                            refined_quality, conservative_quality
                        ),
                        "repair": dict(repair_diagnostics),
                    }
                    fallback = conservative
                    fallback_quality = conservative_quality
    if not fallback_quality["accepted"] and _growth_repair == "fallback":
        fallback, fallback_quality = moved_points(fallback, fallback_quality, "fallback")
    if not fallback_quality["accepted"]:
        repaired_mesh, repaired_quality, repair_diagnostics = (
            _junction_growth_repair(
                fallback.working_geometry,
                fallback.mesh,
                fallback_quality,
                structured_report.plan.options,
            )
        )
        if repaired_mesh is None:
            repaired_mesh, repaired_quality, repair_diagnostics = _planar_growth_fan_repair(
                fallback.working_geometry, fallback.mesh, fallback_quality,
                structured_report.plan.options,
                native_face_ids=set(fallback.faces) - set(fallback.mapped_faces),
                cancellation_check=cancellation_check,
            )
        if repaired_mesh is None:
            fallback_message = _quality_rejection_message(fallback_quality)
            rejection = (
                f"{message}; automatic native fallback also rejected: "
                f"{fallback_message}; declared-junction transition repair "
                "did not produce an accepted candidate"
            )
            if not fallback_quality["growth_violation_count"]:
                raise StructuredQualityRejected(rejection)
            # Native selection prefers boundary-collar candidates for their
            # alignment even when their recombined cells break the growth
            # limit this gate enforces. As the last candidate, let selection
            # respect that limit; like the other alternates it is qualified
            # for S3 only once selected, below.
            growth_limited = _adopt(generate_hybrid_mesh_result(
                source_geometry,
                _release_planar_on_infeasible=may_release,
                geometry_approximation_error=geometry_approximation_error,
                target_size=target_size,
                strategy=MeshingStrategy.AUTO,
                native_options=native_options,
                overrides=overrides,
                beam_edges=requested_beam_edges,
                beam_offsets=beam_offsets,
                member_ids=requested_member_ids,
                face_ids=requested_face_ids,
                seeding=requested_seeding,
                refinements=requested_refinements,
                order=order,
                recombine=recombine,
                native_backend=native_backend,
                structured_options=None,
                structural_preparation=structural_preparation,
                overlap_policy=overlap_policy,
                mutation_policy=mutation_policy,
                certification_mode=certification_mode,
                change_set=change_set,
                audit_policy=audit_policy,
                cancellation_check=cancellation_check,
                _native_surface_options=structured_report.plan.options,
                _defer_finalization=True,
                _respect_native_growth_limit=True,
            ))
            growth_limited_quality = _structured_quality_report(
                growth_limited.mesh,
                structured_report.plan.options,
            )
            if not growth_limited_quality["accepted"] and _growth_repair == "growth_limited":
                growth_limited, growth_limited_quality = moved_points(
                    growth_limited, growth_limited_quality, "growth_limited")
            if not growth_limited_quality["accepted"]:
                refused = StructuredQualityRejected(
                    f"{rejection}; growth-limited native candidate also "
                    f"rejected: {_quality_rejection_message(growth_limited_quality)}"
                )
                # Automatic may ask for this one again, once every method is refused.
                refused._growth_repair = best_stage((
                    ("structured", mesh, gate_quality),
                    ("fallback", fallback.mesh, fallback_quality),
                    ("growth_limited", growth_limited.mesh, growth_limited_quality)))
                raise refused
            growth_limited.extra_diagnostics["growth_limited_native_candidate"] = {
                "reason": "native_fallback_element_growth",
                "rejected_fallback_quality": fallback_quality,
                "accepted_quality": growth_limited_quality,
            }
            fallback = growth_limited
            fallback_quality = growth_limited_quality
            _check_cancellation(
                cancellation_check,
                "growth-limited native candidate accepted",
            )
        else:
            # with_mesh invalidates any earlier qualified-S3 record: the
            # repair moved candidate nodes, so the record no longer describes
            # the repaired shell.
            fallback = fallback.with_mesh(repaired_mesh)
            repair_key = ("planar_growth_fan_repair" if repair_diagnostics.get("kind") == "planar_growth_fan"
                          else "junction_growth_repair")
            fallback.extra_diagnostics[repair_key] = dict(
                repair_diagnostics
            )
            fallback_quality = repaired_quality
            _check_cancellation(
                cancellation_check,
                "declared-junction transition repair accepted",
            )
    fallback_metrics = regularity_metrics(
        fallback.mesh,
        target_size=target_size,
        minimum_size_ratio=(
            structured_report.plan.options.minimum_size_ratio
        ),
        maximum_size_ratio=(
            structured_report.plan.options.maximum_size_ratio
        ),
        mapped_element_ids=(),
    )
    structured_report = replace(
        structured_report,
        diagnostics=(*structured_report.diagnostics, message),
        metrics={
            "rejected_candidate": dict(metrics),
            "accepted_fallback": fallback_metrics,
        },
        quality={
            "accepted": True,
            "selected_mesh": "native_fallback",
            "rejected_candidate": gate_quality,
            "accepted_fallback": fallback_quality,
        },
        status="rejected_fallback",
    )
    fallback_qualified_s3 = fallback.qualified_s3_record
    if (
        qualified_s3
        and fallback_qualified_s3 is not None
        and _candidate_s3_record_is_stale(
            fallback_qualified_s3, fallback.mesh, source_geometry
        )
    ):
        # Never publish an accepted fallback with a candidate-stale
        # solver admission record; re-qualify the selected mesh.
        fallback.qualified_s3_record = None
        fallback_qualified_s3 = None
    if qualified_s3 and fallback_qualified_s3 is None:
        # Alignment/refinement is allowed to replace the first native
        # fallback.  Those candidates are intentionally generated
        # without qualified-S3 preparation so they can be compared by
        # the whole-mesh policy first.  Qualify the candidate that was
        # actually selected; never publish an accepted fallback with
        # a missing (or candidate-stale) solver admission record.
        qualified_s3_started = perf_counter()
        _check_cancellation(
            cancellation_check,
            "selected fallback qualified S3 preparation start",
        )
        selected_seeding = fallback.mesh.seeding
        qualifying_mesh = mesh_from_dict(mesh_to_dict(fallback.mesh))
        fallback_mesh, fallback_qualified_s3 = prepare_qualified_s3_mesh(
            qualifying_mesh,
            fallback.working_geometry,
        )
        fallback_mesh.seeding = selected_seeding
        fallback_qualified_s3["authority_model"].update(
            {
                "source_model_id": str(source_geometry.model_id),
                "source_revision": int(source_geometry.revision),
            }
        )
        _check_cancellation(
            cancellation_check,
            "selected fallback qualified S3 policy validation start",
        )
        repaired_fallback_quality = _structured_quality_report(
            fallback_mesh, structured_report.plan.options
        )
        if not repaired_fallback_quality["accepted"]:
            raise MeshError(
                "native fallback violates structured quality policy "
                "after qualified S3 preparation: "
                f"{repaired_fallback_quality}"
            )
        repaired_fallback_metrics = regularity_metrics(
            fallback_mesh,
            target_size=target_size,
            minimum_size_ratio=(
                structured_report.plan.options.minimum_size_ratio
            ),
            maximum_size_ratio=(
                structured_report.plan.options.maximum_size_ratio
            ),
            mapped_element_ids=(),
        )
        _check_cancellation(
            cancellation_check,
            "selected fallback qualified S3 policy validation complete",
        )
        structured_report = replace(
            structured_report,
            metrics={
                **dict(structured_report.metrics),
                "pre_s3_fallback": fallback_metrics,
                "accepted_fallback": repaired_fallback_metrics,
            },
            quality={
                **dict(structured_report.quality),
                "pre_s3_fallback": fallback_quality,
                "accepted_fallback": repaired_fallback_quality,
            },
        )
        fallback = fallback.with_mesh(
            fallback_mesh, qualified_s3_record=fallback_qualified_s3
        )
        fallback.extra_diagnostics[
            "qualified_s3_preparation"
        ] = True
        fallback.phase_seconds["qualified_s3_preparation"] = (
            perf_counter() - qualified_s3_started
        )
        _check_cancellation(
            cancellation_check,
            "selected fallback qualified S3 preparation complete",
        )
    return _finalize_hybrid_candidate(
        fallback,
        structured_layout=structured_report,
        structured_options=structured_report.plan.options,
        publication_stage="structured quality fallback accepted",
        runtime={
            "candidate_count": chain_candidate_count,
            "connectivity_application_count": 0,
            "operation_counts": chain_operation_counts,
            "phase_seconds": {},
        },
        phase_sources=tuple(chain_phase_sources),
        cancellation_check=cancellation_check,
    )


def generate_hybrid_mesh(geometry: GeometryModel, **options: Any) -> Mesh:
    """Return only the neutral mesh from :func:`generate_hybrid_mesh_result`."""

    return generate_hybrid_mesh_result(geometry, **options).mesh
