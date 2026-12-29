"""Bounded, solver-aware recovery over the public hybrid mesh engines.

This opt-in controller does not change the meaning of explicit hybrid calls.
Each recipe owns a detached geometry copy, so a rejected candidate cannot
change the source or the next attempt's boundary identities.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from time import monotonic
from collections.abc import Iterator
from typing import Any, Mapping

import numpy as np
from anygeometry import GeometryModel, clone_prepared_geometry
try:
    from anygeometry.surfaces import ExtrudedSurface
except ImportError:  # Older supported ANYgeometry builds predate schema 6.
    ExtrudedSurface = ()

from ._joint_coverage import require_joint_coverage
from .errors import MeshError, StructuredQualityRejected, NativeSurfaceUnsupported
from .quad.validate import QuadQualityRejected
from .hybrid import (HybridMeshResult, _geometry_plate_junction_edge_ids, _requested_quality, generate_hybrid_mesh_result,
                     validate_mesh_quality)
from .quality import verify_mesh_quality
from .quad.front import FrontNoCandidate, FrontRejected
from .quad.public_integration import QuadCapabilityMissing, QuadPublicUnsupported
from .s3_production import owner_pass_where
from .s3_quality import DEFAULT_S3_QUALITY_POLICY, S3QualityError, _evaluate_s3_admission
from .s3_repair import S3RepairError
from .seeding import SeedingConflict, SeedingInfeasible
from ._stage_cancellation import _StageCancelled


try:
    from anygeometry.nurbs import NurbsSurface
except ImportError:
    NurbsSurface = ()


AUTOMATION_CONTRACT_ID = "ANYMESHER_AUTOMATIC_RECOVERY_V1"


class MeshRecoveryIncomplete(MeshError):
    """The shared operation budget expired before a candidate was accepted."""


@dataclass(frozen=True, slots=True)
class MeshAutomationOptions:
    """An explicit choice between strict and recoverable method selection."""

    strict_method: bool = False
    allow_inspection: bool = True
    max_seconds: float | None = None

    def __post_init__(self) -> None:
        if type(self.strict_method) is not bool or type(self.allow_inspection) is not bool:
            raise TypeError("automation switches must be Boolean")
        if self.max_seconds is not None:
            if isinstance(self.max_seconds, bool) or not isinstance(self.max_seconds, (int, float)):
                raise TypeError("max_seconds must be numeric")
            if not isfinite(float(self.max_seconds)) or float(self.max_seconds) <= 0.0:
                raise ValueError("max_seconds must be finite and positive")

    def to_dict(self) -> dict[str, object]:
        return {
            "contract_id": AUTOMATION_CONTRACT_ID,
            "strict_method": self.strict_method,
            "allow_inspection": self.allow_inspection,
            "max_seconds": self.max_seconds,
        }


@dataclass(frozen=True, slots=True)
class AutomaticMeshResult:
    result: HybridMeshResult
    selected_method: str
    status: str
    attempts: tuple[Mapping[str, object], ...]

    @property
    def mesh(self):
        return self.result.mesh

    def to_dict(self) -> dict[str, object]:
        quality = verify_mesh_quality(self.mesh)
        return {
            "contract_id": AUTOMATION_CONTRACT_ID,
            "status": self.status,
            "mesh_validity": "VALID",
            "selected_method": self.selected_method,
            "element_families": {
                "quads": len(self.mesh.quads),
                "triangles": len(self.mesh.tris),
                "beams": len(self.mesh.beams),
                "couplings": len(self.mesh.couplings),
            },
            "quality_warnings": list(quality.warnings),
            "attempts": [dict(attempt) for attempt in self.attempts],
            "solver_admission": "ADMITTED" if self.status == "ready" else "BLOCKED",
        }


_RECOVERABLE = (
    NativeSurfaceUnsupported,
    S3QualityError,
    QuadQualityRejected,
    StructuredQualityRejected,
    FrontNoCandidate,
    FrontRejected,
    QuadPublicUnsupported,
    QuadCapabilityMissing,
)


def _entry_quality(options: Mapping[str, Any]) -> dict[str, Any]:
    """The requested quality policies, copied before any mesher or callback runs."""

    from .structured import StructuredMeshingOptions

    copies = {}
    for name in ("quality_options", "structured_options"):
        value = options.get(name)
        try:
            copies[name] = None if value is None else StructuredMeshingOptions.create(value)
        except Exception:  # invalid options are the mesher's to refuse, where it always did
            copies[name] = value
    return copies


def _candidate_quality(entry: Mapping[str, Any], recipe: Mapping[str, Any]) -> Any:
    """The policy the recipe's finished mesh must meet, as it was given at entry."""

    given = {name: entry[name] if recipe.get(name) is not None else None for name in entry}
    return _requested_quality(given["quality_options"], recipe.get("quad_options"), given["structured_options"])


def _seeding_infeasibility(error: BaseException) -> bool:
    """Whether a refusal is a proven contradiction in mapped-face seeding."""

    return isinstance(error, SeedingInfeasible) or isinstance(error.__cause__, SeedingInfeasible)


def _requested_route(options: Mapping[str, Any]) -> str:
    """``_route_name`` spelled as the hybrid mesher reads it (it ignores case and blanks)."""

    return _route_name(options).strip().lower()


# Request controls the quad-first recipe honours, or that carry no result contract.
# ``structured_options`` and ``_native_surface_options`` are dropped, as by every
# other recovery recipe.  Owner decision 2026-12-04: Automatic's
# ``layout_policy="existing"`` is no choice, so quad-first takes its adaptive
# layout; and the fallback runs only where no native backend is required, because
# quad-first uses the Python one.
# Any control not listed or judged below keeps the refusal.
_FALLBACK_NEUTRAL = frozenset({
    "target_size", "strategy", "overrides", "beam_edges", "beam_offsets", "member_ids",
    "face_ids", "refinements", "order", "quality_options",
    "structural_preparation", "qualified_s3", "overlap_policy", "mutation_policy",
    "cancellation_check", "structured_options", "_native_surface_options",
    "quad_t3_minimum_angle", "quad_t3_angle_action",
})


def _exact_request_value(value: Any) -> bool:
    """Whether a value can be read again unchanged (decision 2026-12-04).

    Only exact built-in types and the library's own option classes, containers
    included; subclasses, iterators, NumPy values and any other object do not
    qualify, so such a request keeps its refusal.
    """

    from .hybrid import CertificationMode, GeometryMutationPolicy, MeshingStrategy, OverlapPolicy
    from .native_v2 import NativeMeshingOptions
    from .preparation import StructuralPreparationOptions
    from .refinement import Refinement
    from .structured import StructuredMeshingOptions

    kind = type(value)
    if kind in (type(None), bool, int, float, str):
        return True
    if kind in (tuple, list, set, frozenset):
        return all(_exact_request_value(item) for item in value)
    if kind is dict:
        return all(_exact_request_value(item) for pair in value.items() for item in pair)
    return kind in (CertificationMode, GeometryMutationPolicy, MeshingStrategy, OverlapPolicy,
                    NativeMeshingOptions, StructuralPreparationOptions, Refinement, StructuredMeshingOptions)


_NUMPY_INTEGERS = tuple(np.dtype(code).type for code in np.typecodes["AllInteger"])
_NUMPY_NUMBERS = _NUMPY_INTEGERS + tuple(np.dtype(code).type for code in "?" + np.typecodes["Float"])


def _own_limits(value: Any) -> Any:
    """Checked limits as an own copy of plain numbers; a caller's class is a ``TypeError``."""

    from .structured import MeshQualityPolicy, StructuredMeshingOptions

    if value is None:
        return None
    if (type(value) is not StructuredMeshingOptions or type(value.quality_policy) is not MeshQualityPolicy
            or not _is_one_of(type(value.allow_detached_partition), (bool, np.bool_))):
        raise TypeError("the limits are not plain")
    return replace(value, allow_detached_partition=bool(value.allow_detached_partition),
                   quality_policy=replace(value.quality_policy))


def _is_one_of(kind: type, kinds: tuple[type, ...]) -> bool:
    """Identity membership: a caller's class has no say in it."""

    return any(kind is candidate for candidate in kinds)


def _readable_again(value: Any) -> bool:
    """Whether the last repair may read a value of the request once more.

    As ``_exact_request_value``, and also plain NumPy numbers, ranges and limits.
    """

    from .hybrid import CertificationMode, GeometryMutationPolicy, MeshingStrategy, OverlapPolicy
    from .native_v2 import NativeMeshingOptions
    from .preparation import StructuralPreparationOptions
    from .refinement import Refinement
    from .structured import MeshQualityPolicy, StructuredMeshingOptions, StructurePreference

    plain = {id(kind) for kind in (
        type(None), bool, int, float, str, range, *_NUMPY_NUMBERS, CertificationMode, GeometryMutationPolicy,
        MeshingStrategy, OverlapPolicy, NativeMeshingOptions, StructuralPreparationOptions, Refinement,
        MeshQualityPolicy, StructuredMeshingOptions, StructurePreference)}

    def read(item: Any) -> bool:
        kind = type(item)
        if id(kind) in plain:
            return True
        if _is_one_of(kind, (tuple, list, set, frozenset)):
            return all(map(read, item))
        return kind is dict and all(map(read, item)) and all(map(read, item.values()))

    try:
        return read(value)
    except Exception:  # a list that holds itself
        return False


def _repeat_limits(entry: Mapping[str, Any], fallback: Any) -> dict[str, Any] | None:
    """Own copies of the limits for a last repair, or ``None`` where they are not plain.

    Called before any callback, with the ``_entry_quality`` of the request. It
    looks at the kind of each limit only, so it takes no time worth mentioning.
    """

    from .structured import MeshQualityPolicy, StructuredMeshingOptions

    if type(fallback) is dict:
        policy = fallback.get("quality_policy")
        if not _is_one_of(type(policy), (type(None), dict, MeshQualityPolicy)):
            return None
    elif fallback is not None and type(fallback) is not StructuredMeshingOptions:
        return None
    try:
        limits = {name: _own_limits(value) for name, value in entry.items()}
        limits["fallback"] = _own_limits(_entry_quality({"structured_options": fallback})["structured_options"])
        return limits
    except Exception:  # an invalid control is the mesher's to refuse, where it always did
        return None


def _seeding_fallback_applies(first: Mapping[str, Any]) -> bool:
    """Whether Automatic may hand this request to quad_first without losing part of it."""

    try:
        return _quad_first_honours(first)
    except Exception:  # an invalid control is the mesher's to refuse, where it always did
        return False


def _quad_first_honours(first: Mapping[str, Any]) -> bool:

    from .native_v2 import NativeMeshingOptions
    from .preparation import StructuralPreparationOptions

    if _requested_route(first) != "auto" or first.get("order", "linear") != "linear":
        return False
    # A value the first attempt could use up or change must not be handed on.
    # The callback is called, not read.
    if not all(_exact_request_value(value) for name, value in first.items() if name != "cancellation_check"):
        return False
    judged = {
        # No quad-first geometry audit exists.
        "certification_mode": lambda value: str(getattr(value, "value", value)).strip().lower()
                                            in ("none", "interactive"),
        "recombine": lambda value: value is True,
        "layout_policy": lambda value: value in (None, "existing"),
        "native_backend": lambda value: value is None or (
            isinstance(value, str) and value.strip().lower() in ("auto", "python")),
        "native_options": lambda value: NativeMeshingOptions.coerce(value) == NativeMeshingOptions.coerce(None),
    }
    for name, value in first.items():
        if name in _FALLBACK_NEUTRAL:
            continue
        if name in judged:
            if not judged[name](value):
                return False
        elif value is not None:  # seeding, change_set, audit_policy, quad and approximation controls
            return False
    # The quad pipeline makes no automatic connections, so none may be asked for.
    # Leaving the option out asks for all of them.
    preparation = StructuralPreparationOptions.create(first.get("structural_preparation"))
    return not (preparation.automatic_face_connections
                or preparation.automatic_member_connections
                or preparation.automatic_member_sheet_connections)


def _local_panel_rejection(geometry, first, error):
    """Limit the extra Automatic handoff to measured failures on refined panels."""
    if not ((getattr(error, "_requested_quality_rejection", False)
             and getattr(error, "_quality_report", None)) or isinstance(error, S3RepairError)):
        return False
    return _is_refined_panel(geometry, first)


def _is_refined_panel(geometry, first):
    from anygeometry.surfaces import Cylinder, Plane
    from .quad._polygon_chart import MAX_PANEL_EDGES
    from .refinement import Refinement
    controls = first.get("refinements")
    if (not controls or first.get("quality_options") is None or first.get("overrides")
            or geometry.attachments or first.get("beam_edges") or first.get("member_ids")
            or any(not isinstance(r, Refinement) or (r.mode == "override"
                   and r.ref.kind != "face") for r in controls)):
        return False
    selected = first.get("face_ids")
    ids = tuple(geometry.faces) if selected is None else selected
    if not ids:
        return False
    edges = set()
    for key in ids:
        face = geometry.faces[key]
        if (face.holes or not 4 <= len(face.loop) <= MAX_PANEL_EDGES or face.parameterization is not None
                or (isinstance(face.surface, Cylinder) and len(face.loop) != 4)
                or not isinstance(face.surface, (Cylinder, Plane))):
            return False
        edges.update(use.edge for use in face.loop)
    if len(ids) == 1:
        return len(edges) > 4
    return len(edges) < sum(len(geometry.faces[key].loop) for key in ids)


def _seeding_fallback_recipe(first: Mapping[str, Any]) -> dict[str, Any]:
    """The adaptive quad-first request tried after an eligible Automatic refusal."""

    from .quad.options import QuadMeshingOptions

    recipe = dict(first)
    recipe.pop("_native_surface_options", None)
    recipe.update(
        strategy="native",
        quad_options=QuadMeshingOptions(quality_model="shape_jacobian"),
        layout_policy="adaptive",
        structured_options=None,
        native_backend="python",
    )
    return recipe


def _route_name(options: Mapping[str, Any]) -> str:
    strategy = str(getattr(options.get("strategy", "auto"), "value", options.get("strategy", "auto")))
    if strategy == "smart_mapped":
        return strategy
    if options.get("quad_options") is not None:
        return "quad_first"
    return strategy


def _missing_extruded_quadratic_certificate(
    geometry: GeometryModel, options: Mapping[str, Any], result: HybridMeshResult,
) -> bool:
    """Do not admit a new exact owner through an uncertified legacy fallback."""
    if options.get("order", "linear") != "quadratic":
        return False
    selected = options.get("face_ids")
    face_ids = geometry.faces if selected is None else selected
    if not any(
        face_id in geometry.faces
        and isinstance(geometry.faces[face_id].surface, ExtrudedSurface)
        for face_id in face_ids
    ):
        return False
    certificate = result.mesh.hybrid_diagnostics.get("high_order_geometry")
    return not (
        isinstance(certificate, Mapping)
        and certificate.get("status") == "CERTIFIED_POSITIVE"
    )


def _attempt_options(
    first: Mapping[str, Any], fallback_structured_options: Any | None
) -> tuple[tuple[str, dict[str, Any]], ...]:
    preferred = _route_name(first)
    base = dict(first)
    routes: list[tuple[str, dict[str, Any]]] = [(preferred, base)]
    if preferred != "auto":
        automatic = dict(base)
        automatic.update(
            strategy="auto", quad_options=None, layout_policy="existing",
            structured_options=fallback_structured_options,
        )
        routes.append(("auto", automatic))
    if preferred != "native" or base.get("quad_options") is not None:
        native = dict(base)
        native.update(
            strategy="native", quad_options=None, layout_policy="existing",
            structured_options=None, recombine=False,
        )
        if all(route != "native" or options.get("quad_options") is not None for route, options in routes):
            routes.append(("native", native))
    for _method, options in routes[1:]:
        if options.get("quad_options") is None:
            # These controls belong to the preferred quad pipeline (quad-first
            # or SmartMapped). Legacy recovery keeps its own unchanged quality
            # policy and admission, and the engine refuses the controls there.
            options.pop("quad_t3_minimum_angle", None)
            options.pop("quad_t3_angle_action", None)
    return tuple(routes[:3])


_PLAIN_CONTAINERS = (str, bytes, tuple, list, range, frozenset, Mapping)


def _plain_request_value(value: Any) -> bool:
    """Whether reading a request value can not use it up (contract D1).

    Non-iterable values (None, numbers, enums, options objects, callables, signals)
    and the plain containers above or numpy arrays qualify. An iterator, or any other
    iterable, could be consumed by the speculative attempt; such a request keeps the
    previous recipe order exactly.
    """
    if isinstance(value, Iterator):
        return False
    if not hasattr(type(value), "__iter__"):
        return True
    import numpy as np
    return isinstance(value, (_PLAIN_CONTAINERS, np.ndarray))


def _speculates_explicit_quad_first(policy, first, original_recipes, recipes) -> bool:
    """Whether an explicit quad-first request is attempted once before the recipe list (R1/C1).

    Only when the analytic-trim hint put an executable quad-first request (quad_options
    given and valid) behind its native recipe, and the request is not strict. The
    recipe list itself is never changed.
    """
    if (policy.strict_method or recipes is original_recipes or len(recipes) < 2
            or recipes[0][0] != "native" or original_recipes[0][0] != "quad_first"
            or first.get("quad_options") is None
            or not any(recipe is original_recipes[0][1] for _method, recipe in recipes)
            or not all(_plain_request_value(value) for value in first.values())):
        return False
    from .quad.options import QuadMeshingOptions
    try:
        return QuadMeshingOptions.coerce(first["quad_options"]) is not None
    except Exception:  # invalid options keep the b16ac98 order, which clears them for native
        return False


def _straight_sided_coons_faces(geometry, selected):
    """Whether the selection consists entirely of explicit bilinear, untrimmed panels."""
    from anygeometry import CoonsSurface
    from anygeometry.curves import Straight
    if selected is not None and any(f not in geometry.faces for f in selected):
        return False
    faces = [geometry.faces[f] for f in (geometry.faces if selected is None else selected)]
    return bool(faces) and all(
        type(face.surface) is CoonsSurface and face.surface.has_boundaries
        and all(len(side) == 2 for side in (face.surface.bottom, face.surface.right,
                                           face.surface.top, face.surface.left))
        and face.parameterization is None and not face.holes and len(face.loop) == 4
        and all(type(geometry.edges[u.edge].curve) is Straight for u in face.loop)
        for face in faces)


def _prefer_analytic_trim_recipe(geometry, first, recipes):
    """Select an existing native recipe for automatic analytic material cuts.

    This selects discretization only. Hybrid generation must still obtain the
    owner's revision-bound material charts and pass unchanged admission gates.
    Explicit native/mapped requests, spatial controls and strict requests retain
    their route. Historical circular cylinder patches retain their route too.
    """
    if (_route_name(first) not in {'auto','quad_first'}
            or first.get('order','linear')!='linear'):
        return recipes
    import anygeometry as owner
    types=tuple(kind for name in ('EllipticArc','CylinderIntersectionCurve',
                                  'QuadricIntersectionCurve','BezierQuadricCurve','PlaneNurbsCurve')
                if isinstance((kind:=getattr(owner,name,None)),type))
    selected = first.get('face_ids')
    faces = geometry.faces if selected is None else selected
    # Authored swept profiles remain topology-backed Coons faces until owner
    # preparation recognizes their exact support. This is a routing hint only;
    # the owner still qualifies every material chart after preparation.
    region_candidates = tuple(kind for name in ('ExtrudedSurface', 'CoonsSurface')
                              if isinstance((kind := getattr(owner, name, None)), type))
    if isinstance(NurbsSurface, type):
        region_candidates += (NurbsSurface,)
    authored_regions = (bool(region_candidates)
        and callable(getattr(owner, 'query_material_surface_regions', None))
        and any(face in geometry.faces
                and isinstance(geometry.faces[face].surface, region_candidates)
                and geometry.faces[face].parameterization is None for face in faces))
    authored_regions = authored_regions or any(
        face in geometry.faces and isinstance(geometry.faces[face].parameterization,
            NurbsSurface) for face in faces)
    analytic_curves = types and any(isinstance(edge.curve,types) for edge in geometry.edges.values())
    if not authored_regions and not analytic_curves:
        return recipes
    from .native_v2 import NativeMeshingOptions
    options=NativeMeshingOptions.coerce(first.get('native_options'))
    if options.point_placement!='legacy_lattice':
        return recipes
    native=next((dict(recipe) for method,recipe in recipes if method=='native'),None)
    if native is None:
        return recipes
    # The automatic analytic route must carry the existing automatic quality
    # policy rather than silently adopting the direct surface API's preference.
    from .structured import StructuredMeshingOptions
    native.setdefault('_native_surface_options',
                      StructuredMeshingOptions.create(first.get('structured_options')))
    native['native_options']=replace(options,point_placement='frontal_delaunay',
                                     metric_mode='isotropic_spatial')
    return (('native',native),*(item for item in recipes if item[0]!='native'))


def select_curvilinear_recovery_policy(
    geometry, *, requested_strategy, order, certification_mode,
    geometry_approximation_error, explicit_controls, automation=None,
    face_ids=None, cancellation_check=None,
):
    """Select existing recovery only for new, owner-qualified curved domains.

    Application intent is explicit input; constructed legacy controls do not
    establish user intent. This selection grants no geometric cell authority.
    """
    if (automation is not None or explicit_controls or order != 'linear'
            or str(getattr(certification_mode, 'value', certification_mode)) != 'interactive'
            or str(getattr(requested_strategy, 'value', requested_strategy)) not in
                ('auto', 'automatic', 'quad_first')
            or geometry_approximation_error is None):
        return automation, None
    import anygeometry as owner
    from ._material_region_binding import (checked_geometry_approximation_error,
        face_requires_curvilinear, polynomial_tensor_chart, region_requires_curvilinear)
    error = checked_geometry_approximation_error(geometry_approximation_error)
    selected = tuple(geometry.faces if face_ids is None else face_ids)
    candidates = tuple(face for face in selected
        if face_requires_curvilinear(geometry, face))
    if not candidates:
        return automation, None
    # A raw NURBS/display type is merely a query hint. Exact-Coons provenance
    # and canonical material chart qualification remain with the owner.
    tensor_options = ({'source_tensors': True} if any(
        polynomial_tensor_chart(geometry, face) is not None for face in candidates) else {})
    regions = owner.query_material_surface_regions(
        geometry, candidates, expected_revision=geometry.revision,
        cancellation_check=cancellation_check, **tensor_options)
    owner.validate_material_surface_regions_binding(
        geometry, regions, cancellation_check=cancellation_check)
    admitted = {face.id for region in regions.regions
                if region_requires_curvilinear(region) for face in region.faces}
    if admitted != set(candidates):
        raise MeshError('new curved recovery lacks complete owner material charts')
    from ._parametric_tensor import nurbs_tensor_admission
    tensor_faces = sorted(face for face in admitted if nurbs_tensor_admission(geometry, face).eligible)
    reason = ('new owner-qualified NURBS material uses existing automatic native recipe'
              if not tensor_faces else
              'tensor-eligible NURBS faces use the quad-first tensor route; every other face and any '
              'tensor refusal use the existing automatic native recipe')
    return MeshAutomationOptions(strict_method=False, allow_inspection=False), {
        'requested_strategy': str(getattr(requested_strategy, 'value', requested_strategy)),
        'reason': reason,
        'geometry_approximation_error': error,
        'source_faces': sorted(admitted),
        'nurbs_tensor_faces': tensor_faces,
    }


def _record_curvilinear_recovery(result, selection, method, recipe):
    if selection is None:
        return
    from dataclasses import asdict, is_dataclass
    def literal(value):
        serializer = getattr(value, 'to_dict', None)
        if callable(serializer):
            return serializer()
        return asdict(value) if is_dataclass(value) else value
    record = dict(selection)
    record.update(selected_method=method, effective_strategy=recipe.get('strategy'),
                  native_options=literal(recipe.get('native_options')),
                  native_surface_options=literal(recipe.get('_native_surface_options')),
                  recombine=recipe.get('recombine'),
                  structured_options=literal(recipe.get('structured_options')))
    result.mesh.hybrid_diagnostics['curvilinear_recovery'] = record


def _refused_triangles(mesh, refusal) -> set[int]:
    """The triangles of ``mesh`` that qualified S3 refuses, in the numbers of ``mesh``.

    The refusal counted the triangles of another state: of another method, before
    a regeneration, or after repair had replaced some.  So they are measured here,
    and refused ones that measure well (their normal) are found by their corners.
    """

    if refusal is None:
        return set()
    policy = replace(getattr(refusal, "quality_policy", None) or DEFAULT_S3_QUALITY_POLICY,
                     require_authoritative_normals=False)
    linear = [element for element, nodes in mesh.tris.items() if len(nodes) == 3]
    report = _evaluate_s3_admission(mesh, element_ids=linear, policy=policy, _check_topology=False)
    corners = {frozenset(triangle) for triangle in getattr(refusal, "refused_corners", ())}
    return {item.element_id for item in report.elements if not item.admitted} | {
        int(element) for element in (linear if corners else ())
        if frozenset(tuple(map(float, mesh.nodes[node])) for node in mesh.tris[element]) in corners}


def generate_automatic_mesh_result(
    geometry: GeometryModel,
    *,
    automation: MeshAutomationOptions | None = None,
    fallback_structured_options: Any | None = None,
    curvilinear_recovery_selection: Mapping[str, Any] | None = None,
    **meshing_options: Any,
) -> AutomaticMeshResult:
    """Try bounded methods and retain a valid inspect-only mesh if needed.

    Solver admission is requested through the established ``qualified_s3``
    switch. No weaker profile is inferred or selected by this function.
    """

    policy = MeshAutomationOptions() if automation is None else automation
    if not isinstance(policy, MeshAutomationOptions):
        raise TypeError("automation must be MeshAutomationOptions")
    deadline = (
        None if policy.max_seconds is None else monotonic() + policy.max_seconds
    )

    entry_quality = _entry_quality(meshing_options)
    # The last repair reads the request once more, with the limits as given here.
    repeat_limits = None if policy.strict_method else _repeat_limits(entry_quality, fallback_structured_options)
    original_callback = meshing_options.get("cancellation_check")
    callback_error = None
    from anygeometry import is_cancellation_signal
    passive_signal = is_cancellation_signal(original_callback)

    def check_budget(phase: str, *, invoke_callback=True) -> None:
        nonlocal callback_error
        if deadline is not None and monotonic() >= deadline:
            raise MeshRecoveryIncomplete(
                f"automatic meshing time budget expired during {phase}"
            )
        if passive_signal:
            if original_callback(phase):
                raise MeshError(f"automatic meshing cancelled during {phase}")
        elif invoke_callback and original_callback is not None:
            try:
                original_callback(phase)
            except MeshError as error:
                callback_error = error
                raise

    check_budget("source geometry validation")
    problems = geometry.validate_topology()
    if problems:
        raise MeshError("invalid source geometry: " + "; ".join(problems))
    first = dict(meshing_options)
    if first.get('face_ids') is not None:
        first['face_ids'] = tuple(first['face_ids'])

    from ._joint_coverage import guard_selected_owners
    guard_selected_owners(geometry, first.get("face_ids"), first)

    def ready(result, method, attempts):
        require_joint_coverage(geometry, result.mesh, _geometry_plate_junction_edge_ids(geometry),
                               first.get("face_ids"))
        check_budget("automatic joint coverage complete", invoke_callback=False)
        selected = AutomaticMeshResult(result, method, "ready", tuple(attempts))
        result.mesh.hybrid_diagnostics["automation"] = selected.to_dict()
        return selected

    original_recipes = _attempt_options(first, fallback_structured_options)
    by_face = (first.get("element_policy") is not None
               or first.get("face_element_policies") is not None)
    if policy.strict_method or by_face:
        # Policy dispatch owns its own retries. Legacy recipes clear controls.
        recipes = original_recipes[:1]
    else:
        recipes = _prefer_analytic_trim_recipe(geometry, first, original_recipes)
    # Only an explicit, non-strict native request may drop mapped equations; a
    # native recipe inside another request's chain keeps refusing.
    if policy.strict_method or _requested_route(first) != "native":
        for _method, recipe in recipes:
            if _requested_route(recipe) == "native":
                recipe["_release_planar_on_infeasible"] = False
    # Judged on the caller's own values: ``first`` already holds face_ids as a tuple.
    seeding_fallback_allowed = not policy.strict_method and _seeding_fallback_applies(meshing_options)
    seeding_refusal: Exception | None = None
    fallback_recipe: dict[str, Any] | None = None
    speculate = _speculates_explicit_quad_first(policy, first, original_recipes, recipes)
    native_hint = (not policy.strict_method and curvilinear_recovery_selection is None
                   and recipes[0][0] == "native" and original_recipes[0][0] == "auto")
    if curvilinear_recovery_selection is not None:
        tensor_mode = 'allowed' if curvilinear_recovery_selection.get('nurbs_tensor_faces') else None
        recipes = tuple((method, dict(recipe, recombine=first.get('recombine', True),
                                      **({} if tensor_mode is None else {'_nurbs_tensor': tensor_mode})))
                        if method == 'native' else (method, recipe)
                        for method, recipe in recipes)
    attempts: list[Mapping[str, object]] = []
    # Speculative explicit quad-first attempt (owner decision R1, 2026-11-29). When the
    # analytic-trim hint put an executable quad-first request (quad_options given)
    # behind its native recipe, that request is attempted once first. On success it is
    # the result. Otherwise the recipe list and bookkeeping below run exactly as before,
    # and the list's own quad-first step replays the memoized outcome instead of
    # generating again; only the published attempts gain one leading entry.
    leading: list[Mapping[str, object]] = []
    speculative_recipe = original_recipes[0][1] if speculate else None
    speculative_error: Exception | None = None
    if speculative_recipe is not None:
        check_budget("automatic meshing: quad_first")
        speculative_recipe["cancellation_check"] = (original_callback
            if deadline is None and (original_callback is None or passive_signal)
            else check_budget)
        try:
            result = generate_hybrid_mesh_result(clone_prepared_geometry(geometry), **speculative_recipe)
            check_budget("automatic meshing candidate complete", invoke_callback=False)
        except Exception as error:  # noqa: BLE001 - memoized and replayed where the recipe list reaches it
            if error is callback_error or isinstance(error, (MeshRecoveryIncomplete, _StageCancelled)):
                raise
            speculative_error = error
            leading.append({
                "method": "quad_first",
                "status": "rejected",
                "speculative": True,
                "error_type": type(error).__name__,
                "reason": str(error),
                "problem_element_ids": [],
            })
        else:
            attempts.append({"method": "quad_first", "status": "selected"})
            selected = ready(result, "quad_first", attempts)
            _record_curvilinear_recovery(result, curvilinear_recovery_selection, "quad_first",
                                         speculative_recipe)
            return selected
    first_recoverable: Exception | None = None
    admission_error: S3QualityError | None = None
    inspectable_result: HybridMeshResult | None = None
    inspectable_method: str | None = None
    inspectable_recipe: Mapping[str, Any] | None = None
    inspection_reason: str | None = None
    if native_hint and _straight_sided_coons_faces(geometry, first.get("face_ids")):
        # The speculative recipe targets analytic trims and topology-backed sweeps.
        # A plain bilinear panel goes directly to its independently certified Auto recipe.
        check_budget("automatic meshing: native")
        first_recoverable = NativeSurfaceUnsupported(
            "native analytic-trim preflight found only untrimmed straight-sided Coons panels")
        attempts.append({"method": "native", "status": "rejected", "error_type": "NativeSurfaceUnsupported",
                         "reason": str(first_recoverable), "problem_element_ids": []})
        recipes = recipes[1:]
    growth_repair: tuple[str, Mapping[str, Any]] | None = None

    def repeatable() -> bool:
        # Read only once every method is refused: a request may name very many members.
        return (all(_is_one_of(type(item), (int, *_NUMPY_INTEGERS)) for item in first.get("face_ids") or ())
                and all(_readable_again(value) for name, value in meshing_options.items()
                        if name not in ("cancellation_check", "face_ids", *entry_quality)))

    def repair_uneven_neighbours(*refused: Mapping[str, object]) -> AutomaticMeshResult | None:
        # Every method is refused. Make the best candidate refused only for the
        # size of neighbouring elements once more, with a few points moved. It
        # passes the same gates as any other mesh, or the refusal stands.
        if growth_repair is None or curvilinear_recovery_selection is not None or not repeatable():
            return None
        method, recipe = growth_repair
        check_budget("automatic meshing: uneven neighbour repair")
        try:
            result = generate_hybrid_mesh_result(clone_prepared_geometry(geometry), **recipe)
            check_budget("automatic meshing candidate complete", invoke_callback=False)
        except MeshError as error:
            if error is callback_error or isinstance(error, (MeshRecoveryIncomplete, _StageCancelled)):
                raise
            check_budget("uneven neighbour repair refused", invoke_callback=False)
            return None
        if "growth_point_repair" not in result.mesh.hybrid_diagnostics:
            return None  # nothing was repaired: the refusal stands
        return ready(result, method, leading + attempts + [*refused,
            {"method": method, "status": "selected", "repair": "growth_points"}])

    pending = list(recipes)
    while pending:
        method, recipe = pending.pop(0)
        check_budget(f"automatic meshing: {method}")
        # No deadline adds no executable callback to owner proofs. Only the
        # owner's exact live signal is passive; arbitrary callables retain the
        # guarded callback route even if they advertise passive attributes.
        recipe["cancellation_check"] = (original_callback
            if deadline is None and (original_callback is None or passive_signal)
            else check_budget)
        try:
            if speculative_error is not None and recipe is speculative_recipe:
                # Same recipe on the same input: replay the speculative outcome.
                raise speculative_error
            # On a refined panel a failed repair goes on to quad-first and an owner refusal does not.
            with owner_pass_where(lambda: seeding_fallback_allowed and method == "auto"
                                  and _is_refined_panel(geometry, first)):
                result = generate_hybrid_mesh_result(clone_prepared_geometry(geometry), **recipe)
            # Check elapsed time/passive state after work without executing
            # arbitrary caller code after the engine's final proof frontier.
            check_budget("automatic meshing candidate complete", invoke_callback=False)
        except (MeshError, SeedingConflict) as error:
            if error is callback_error:
                raise
            if seeding_fallback_allowed and (_seeding_infeasibility(error) or (
                    method == "auto" and _local_panel_rejection(geometry, first, error))):
                # Automatic has no quad-first step of its own.  Its native
                # recipe is skipped: it would publish an all-triangle mesh.
                seeding_refusal = error
                seeding_fallback_allowed = False
                attempts.append({
                    "method": method,
                    "status": "rejected",
                    "error_type": type(error).__name__,
                    "reason": str(error),
                    "problem_element_ids": [],
                })
                fallback_recipe = _seeding_fallback_recipe(first)
                if fallback_recipe.get("quality_options") is not None:
                    # The caller's mapping may have changed since the request was made.
                    fallback_recipe["quality_options"] = entry_quality["quality_options"]
                pending = [("quad_first", fallback_recipe)]
                continue
            if recipe is fallback_recipe:
                note = f"Automatic tried quad_first after: {seeding_refusal}"
                if not isinstance(error, MeshError):
                    seeding_refusal.add_note(f"Automatic also tried quad_first, which refused: {error}")
                    raise seeding_refusal from error
                if not isinstance(error, _RECOVERABLE):
                    # Could be a cancellation: it keeps its own type.
                    error.add_note(note)
                    raise
            elif not isinstance(error, MeshError):
                raise
            mapped_rejection = (
                method == "mapped"
                and str(error).startswith("explicit mapped strategy")
            )
            stage = getattr(error, "_growth_repair", None)
            if stage is not None and growth_repair is None and repeat_limits is not None and not by_face:
                growth_repair = method, dict(recipe, _growth_repair=stage)
                # The caller's mappings may have changed since the request was made.
                for name in entry_quality:
                    if recipe.get(name) is not None:
                        growth_repair[1][name] = repeat_limits[
                            name if recipe[name] is first.get(name) else "fallback"]
            if policy.strict_method or (
                not isinstance(error, _RECOVERABLE) and not mapped_rejection
            ):
                if not pending and getattr(error, "_requested_quality_rejection", False):
                    repaired = repair_uneven_neighbours({
                        "method": method, "status": "rejected", "error_type": type(error).__name__,
                        "reason": str(error), "problem_element_ids": []})
                    if repaired is not None:
                        return repaired
                raise
            if first_recoverable is None:
                first_recoverable = error
            if isinstance(error, S3QualityError) and admission_error is None:
                admission_error = error
            candidate = getattr(error, "inspectable_result", None)
            if inspectable_result is None and isinstance(candidate, HybridMeshResult):
                inspectable_result = candidate
                inspectable_method = method
                inspectable_recipe = recipe
            admission = getattr(error, "admission", None)
            failing_ids = (
                [] if admission is None else [
                    int(item.element_id) for item in admission.elements
                    if not item.admitted
                ]
            )
            attempts.append({
                "method": method,
                "status": "rejected",
                "error_type": type(error).__name__,
                "reason": str(error),
                "problem_element_ids": failing_ids,
            })
            continue
        if method != "quad_first" and _missing_extruded_quadratic_certificate(
            geometry, first, result
        ):
            reason = (
                "quadratic exact-extrusion fallback lacks a CERTIFIED_POSITIVE "
                "high-order geometry certificate"
            )
            attempts.append({
                "method": method,
                "status": "rejected",
                "error_type": "MissingHighOrderCertificate",
                "reason": reason,
                "problem_element_ids": [],
            })
            if inspectable_result is None:
                inspectable_result = result
                inspectable_method = method
                inspectable_recipe = recipe
                inspection_reason = reason
            if first_recoverable is None:
                first_recoverable = MeshError(reason)
            continue
        attempts.append({"method": method, "status": "selected"})
        selected = ready(result, method, leading + attempts)
        _record_curvilinear_recovery(result, curvilinear_recovery_selection, method, recipe)
        return selected

    repaired = repair_uneven_neighbours()
    if repaired is not None:
        return repaired
    if policy.allow_inspection and (
        admission_error is not None or inspection_reason is not None
    ):
        # An admission failure happens after mesh construction. Regenerate the
        # preferred recipe without solver admission, then publish it only as an
        # inspection artifact. This path is deliberately last, not a fallback
        # solver route.
        method, recipe = (recipes[0] if fallback_recipe is None
                          else ("quad_first", fallback_recipe))
        candidate_recipe = recipe if inspectable_recipe is None or inspectable_result is None else inspectable_recipe
        candidate = inspectable_result
        if candidate is not None and inspectable_method is not None:
            method = inspectable_method
        if candidate is None:
            candidate_options = dict(recipe)
            candidate_options["qualified_s3"] = False
            check_budget("inspection candidate")
            try:
                candidate = generate_hybrid_mesh_result(
                    clone_prepared_geometry(geometry), **candidate_options
                )
                check_budget("inspection candidate complete", invoke_callback=False)
            except _RECOVERABLE:
                candidate = None
            except (MeshError, SeedingConflict) as error:
                if getattr(error, "_requested_quality_rejection", False):
                    check_budget("inspection candidate complete", invoke_callback=False)
                    refusal = seeding_refusal or first_recoverable
                    refusal.add_note(f"No inspection mesh was published: {error}")
                    raise refusal
                if seeding_refusal is not None:
                    error.add_note(f"Automatic tried quad_first after: {seeding_refusal}")
                raise
        if candidate is not None:
            check_budget("inspection publication start", invoke_callback=False)
            # A carried mesh left its recipe by a refusal, before the final
            # quality gate; every candidate is held to the request as given.
            try:
                validate_mesh_quality(
                    None, candidate.mesh, quality_options=_candidate_quality(entry_quality, candidate_recipe))
            except MeshError as error:
                if not getattr(error, "_requested_quality_rejection", False):
                    raise
                check_budget("inspection publication start", invoke_callback=False)
                refusal = seeding_refusal or first_recoverable
                refusal.add_note(f"No inspection mesh was published: {error}")
                raise refusal
            require_joint_coverage(geometry, candidate.mesh, _geometry_plate_junction_edge_ids(geometry),
                                   first.get("face_ids"))
            candidate = replace(candidate, certifiable=False)
            candidate.mesh.hybrid_diagnostics["certifiable"] = False
            quality = verify_mesh_quality(candidate.mesh)
            check_budget("inspection quality complete", invoke_callback=False)
            attempts.append({
                "method": method,
                "status": "inspection_only",
                "problem_element_ids": sorted(
                    set(quality.poor_element_ids) | _refused_triangles(candidate.mesh, admission_error)),
                "numbering": "published",
                "quality_warnings": list(quality.warnings),
                "reason": (
                    attempts[-1]["reason"] if fallback_recipe is not None
                    else str(admission_error) if admission_error is not None
                    else inspection_reason
                ),
            })
            selected = AutomaticMeshResult(
                candidate, method, "inspection_only", tuple(leading + attempts)
            )
            candidate.mesh.hybrid_diagnostics["automation"] = selected.to_dict()
            return selected
    if seeding_refusal is not None:
        seeding_refusal.add_note(
            f"Automatic also tried quad_first, which refused: {attempts[-1].get('reason')}")
        raise seeding_refusal
    if first_recoverable is not None:
        raise first_recoverable
    raise MeshError("automatic meshing exhausted all supported routes")
