"""Surface and beam meshing for models described by ANYgeometry.

Use generate_mesh for backend selection or generate_hybrid_mesh_result for
element policies, source associations and certification diagnostics. The
public import index and runnable example live in docs/API.md.

A neutral mesh contains nodes, quadrilaterals, triangles, beams,
coupling records, and the association back to the ANYgeometry entities that made
them. Historical geometry imports below are exact owner aliases during migration.

Elements, materials, assembly and solution live elsewhere.  A mesh here knows
that a beam node stands off the plating by an eccentricity and which shell
element it lands in with what shape weights; it does not know what an MPC is.
The consuming solver turns that record into a constraint.

``generate_mesh`` exported here dispatches on ``backend=`` and defaults to the
native hybrid selector. ``backend='mapped'`` and
``anymesher.mapped.generate_mesh`` preserve the mapped-only compatibility path.

The package deliberately does not import ANYfeSolver.  Meshes are produced here
and consumed there, never the other way round, so the dependency stays acyclic
and a mesh can be generated and inspected without a solver present.

``anymesher.gui`` is not imported here, so importing the package never requires a
display or a tkinter build.
"""

from __future__ import annotations

from .backends import (
    DEFAULT_BACKEND,
    MeshBackend,
    available_backends,
    generate_mesh,
    resolve_backend,
)
from .coupling import (
    StructuredShellGrid,
    build_structured_shell_grid,
    locate_shell_element_at_xy,
    shape_functions_4node,
    shape_functions_8node,
)
from .boundary_orientation import (
    BOUNDARY_ORIENTATION_CONTRACT,
    BoundaryOrientationError,
    BoundaryOrientationResult,
    generate_displacement_boundary_mesh_result,
    orient_displacement_boundary,
)
from .errors import GeometryError, MeshError
from .material_source_transfer import (validate_material_source_transfer_for_mesh,
    publish_model_closure_mesh_to_source, requires_material_source_transfer,
    qualify_model_closure_source_publication)
from .geometry import (
    Arc,
    ArcFrame,
    CurveShape,
    DegenerateArcError,
    Edge,
    EntityKind,
    EntityRef,
    Face,
    GeometryModel,
    MappabilityReport,
    OrientedEdge,
    Spline,
    Straight,
    Vertex,
    arc_frame,
    chain_breaks,
    chain_point,
    check_mappable,
    punch_circular_hole,
    sample_chain,
    split_face_at,
    split_face_between,
    strip_face,
    surface_point,
    triangle_to_quads,
)
from .mapped import ELEMENT_ORDERS, coons_grid, nodal_normals
from .component_parallel import (
    ParallelOptions,
    ParallelPoolLease,
    create_parallel_pool,
    generate_hybrid_mesh_parallel,
    generate_hybrid_mesh_result_parallel,
)
from .hybrid import (
    CertificationMode,
    HybridMeshResult,
    MeshingStrategy,
    generate_hybrid_mesh,
    generate_hybrid_mesh_result,
)
from .recovery import (
    AUTOMATION_CONTRACT_ID,
    AutomaticMeshResult,
    MeshAutomationOptions,
    MeshRecoveryIncomplete,
    generate_automatic_mesh_result,
)
from .mesh import Coupling, Mesh
from .volume import (
    VolumeMesh, VolumeMeshError, VolumeBackendUnavailable,
    UnsupportedVolumeGeometry, InvalidVolumeMesh, VolumeMeshingTimeout,
    VolumeMeshingCancelled, generate_volume_mesh, validate_volume_mesh, JointSurface,
)
from .plate_joint import PlateJointRefused, mesh_plate_joint, validate_plate_joint_mesh
from .structured_box import generate_structured_box_mesh
from .prepared_current_associations import (
    PREPARED_CURRENT_ASSOCIATIONS_CREATED_UV_SCHEMA,
    PREPARED_CURRENT_ASSOCIATIONS_SCHEMA,
    PreparedCurrentAssociationReceipt,
    query_prepared_current_component_associations,
    validate_prepared_current_component_associations,
)
from .structural_pipeline import GeometryMutationPolicy, OverlapPolicy
from .preparation import (
    StructuralPreparationOptions,
    StructuralPreparationReport,
    prepare_structural_closure,
)
from .charts import (
    ChartProjection,
    FaceChart,
    MetricField,
    metric_edge_lengths,
    metric_tensors,
)
from .optimization import (
    EdgeFlipResult,
    SmoothingResult,
    constrained_smoothing,
    local_edge_flip,
)
from .metric import (
    ExperimentalMetricProvider,
    FeatureDistanceMetricControl,
    ImportedMetricSamples,
    IsotropicMetricControl,
    MetricFieldSpec,
    SpatialMetricField,
    limit_metric_gradation,
    metric_length,
    pullback_metric,
)
from .native_v2 import ComponentSeedRegistry, MutableT3Topology, NativeMeshingOptions
from .quad import QUAD_MESHING_OPTIONS_SCHEMA, QuadMeshingOptions, QuadQualityRejected
from .primitives import (
    PANEL_EDGE_IDS,
    PANEL_FACE_ID,
    STIFFENER_EDGE_ID_BASE,
    PanelMeshConfig,
    StiffenedPanel,
    StiffenerCrossSection,
    beam_mesh,
    panel_edge_nodes,
    simple_panel_mesh,
    stiffened_panel_mesh,
)
from .quality import ASPECT_RATIO_LIMIT, WARP_LIMIT, MeshQuality, verify_mesh_quality
from .s3_quality import (
    DEFAULT_S3_QUALITY_POLICY,
    S3_ADMISSION_FLOOR_POLICY,
    S3_QUALITY_CONTRACT_ID,
    S3_TARGET_QUALITY_POLICY,
    S3AdmissionReport,
    S3ElementQuality,
    S3QualityError,
    S3QualityPolicy,
    assert_s3_admissible,
    evaluate_s3_admission,
)
from .s3_production import (
    QUALIFIED_S3_FORMULATION_ID,
    QUALIFIED_S3_PRODUCTION_CONTRACT_ID,
    S3OwnerAuthorityError,
    prepare_qualified_s3_mesh,
    prepare_source_bound_qualified_s3_mesh,
)
from .s3_repair import (
    DEFAULT_S3_REPAIR_POLICY,
    S3_REPAIR_CONTRACT_ID,
    S3RepairAttempt,
    S3RepairError,
    S3RepairPolicy,
    S3RepairResult,
    repair_s3_admission,
)
from .refinement import Refinement, SizeField, refine_around, refine_at
from .seeding import (
    Seeding, SeedingConflict, SeedingInfeasible, edge_demand, edge_distribution, solve_seeding,
)
from .structured import (
    MeshQualityPolicy,
    SeedEquation,
    StructurePreference,
    StructuredBlock,
    StructuredFacePlan,
    StructuredInterface,
    StructuredLayoutPlan,
    StructuredLayoutReport,
    StructuredMeshingOptions,
    apply_structured_layout,
    commit_structured_layout,
    plan_structured_layout,
    regularity_metrics,
)
from .intersections import (
    apply_intersection_mutation,
    generate_mesh_with_intersections,
    generate_mesh_with_legacy_imprint,
    plan_intersection_mutation,
)
from .beam_connections import connect_beam_mesh, connect_shell_boundaries
from .serialize import load_mesh, mesh_from_dict, mesh_to_dict, save_mesh
from .automation import (
    MeshApplyResult,
    MeshAutomationSession,
    MeshCommand,
    MeshCommandBatch,
    MeshPlan,
)
from .approximation_policy import (
    GeometryApproximationPolicy,
    GeometryApproximationResolution,
    resolve_geometry_approximation,
    validate_geometry_approximation_binding,
)

__version__ = "0.5.1"

__all__ = [
    "ASPECT_RATIO_LIMIT",
    "Arc",
    "ArcFrame",
    "Coupling",
    "CertificationMode",
    "ChartProjection",
    "CurveShape",
    "DEFAULT_S3_QUALITY_POLICY",
    "DEFAULT_S3_REPAIR_POLICY",
    "DEFAULT_BACKEND",
    "DegenerateArcError",
    "ELEMENT_ORDERS",
    "Edge",
    "EntityKind",
    "EntityRef",
    "Face",
    "FaceChart",
    "FeatureDistanceMetricControl",
    "GeometryError",
    "GeometryModel",
    "HybridMeshResult",
    "MappabilityReport",
    "Mesh",
    "MeshApplyResult",
    "MeshAutomationSession",
    "MeshBackend",
    "MeshCommand",
    "MeshCommandBatch",
    "MeshError",
    "MeshPlan",
    "MeshQuality",
    "MeshQualityPolicy",
    "MetricField",
    "MetricFieldSpec",
    "IsotropicMetricControl",
    "ImportedMetricSamples",
    "ExperimentalMetricProvider",
    "SpatialMetricField",
    "NativeMeshingOptions",
    "MutableT3Topology",
    "ComponentSeedRegistry",
    "QuadMeshingOptions",
    "QuadQualityRejected",
    "PREPARED_CURRENT_ASSOCIATIONS_SCHEMA",
    "PREPARED_CURRENT_ASSOCIATIONS_CREATED_UV_SCHEMA",
    "PreparedCurrentAssociationReceipt",
    "QUAD_MESHING_OPTIONS_SCHEMA",
    "MeshingStrategy",
    "OrientedEdge",
    "EdgeFlipResult",
    "PANEL_EDGE_IDS",
    "PANEL_FACE_ID",
    "PanelMeshConfig",
    "Refinement",
    "QUALIFIED_S3_PRODUCTION_CONTRACT_ID",
    "QUALIFIED_S3_FORMULATION_ID",
    "S3AdmissionReport",
    "S3ElementQuality",
    "S3OwnerAuthorityError",
    "S3QualityError",
    "S3QualityPolicy",
    "S3_ADMISSION_FLOOR_POLICY",
    "S3_QUALITY_CONTRACT_ID",
    "S3_REPAIR_CONTRACT_ID",
    "S3_TARGET_QUALITY_POLICY",
    "S3RepairAttempt",
    "S3RepairError",
    "S3RepairPolicy",
    "S3RepairResult",
    "STIFFENER_EDGE_ID_BASE",
    "Seeding",
    "SeedingConflict",
    "SeedingInfeasible",
    "SeedEquation",
    "SmoothingResult",
    "SizeField",
    "StiffenedPanel",
    "Spline",
    "StiffenerCrossSection",
    "Straight",
    "StructurePreference",
    "StructuredBlock",
    "StructuredFacePlan",
    "StructuredInterface",
    "StructuredLayoutPlan",
    "StructuredLayoutReport",
    "StructuredMeshingOptions",
    "StructuredShellGrid",
    "GeometryMutationPolicy",
    "OverlapPolicy",
    "StructuralPreparationOptions",
    "StructuralPreparationReport",
    "Vertex",
    "WARP_LIMIT",
    "arc_frame",
    "available_backends",
    "assert_s3_admissible",
    "apply_intersection_mutation",
    "apply_structured_layout",
    "beam_mesh",
    "build_structured_shell_grid",
    "chain_breaks",
    "chain_point",
    "check_mappable",
    "connect_beam_mesh",
    "connect_shell_boundaries",
    "commit_structured_layout",
    "coons_grid",
    "constrained_smoothing",
    "edge_demand",
    "edge_distribution",
    "evaluate_s3_admission",
    "generate_mesh",
    "generate_hybrid_mesh",
    "generate_hybrid_mesh_result",
    "generate_hybrid_mesh_result_parallel",
    "generate_hybrid_mesh_parallel",
    "ParallelOptions",
    "ParallelPoolLease",
    "create_parallel_pool",
    "generate_automatic_mesh_result",
    "MeshAutomationOptions",
    "MeshRecoveryIncomplete",
    "AutomaticMeshResult",
    "AUTOMATION_CONTRACT_ID",
    "load_mesh",
    "locate_shell_element_at_xy",
    "local_edge_flip",
    "mesh_from_dict",
    "mesh_to_dict",
    "metric_edge_lengths",
    "metric_tensors",
    "metric_length",
    "pullback_metric",
    "limit_metric_gradation",
    "nodal_normals",
    "panel_edge_nodes",
    "punch_circular_hole",
    "plan_intersection_mutation",
    "plan_structured_layout",
    "prepare_structural_closure",
    "prepare_qualified_s3_mesh",
    "prepare_source_bound_qualified_s3_mesh",
    "query_prepared_current_component_associations",
    "refine_around",
    "refine_at",
    "repair_s3_admission",
    "resolve_backend",
    "regularity_metrics",
    "sample_chain",
    "save_mesh",
    "shape_functions_4node",
    "shape_functions_8node",
    "simple_panel_mesh",
    "solve_seeding",
    "generate_mesh_with_intersections",
    "generate_mesh_with_legacy_imprint",
    "split_face_at",
    "split_face_between",
    "stiffened_panel_mesh",
    "strip_face",
    "surface_point",
    "triangle_to_quads",
    "verify_mesh_quality",
    "VolumeMesh", "VolumeMeshError", "VolumeBackendUnavailable",
    "UnsupportedVolumeGeometry", "InvalidVolumeMesh", "VolumeMeshingTimeout",
    "VolumeMeshingCancelled", "generate_volume_mesh", "validate_volume_mesh",
    "generate_structured_box_mesh",
    "JointSurface", "PlateJointRefused", "mesh_plate_joint", "validate_plate_joint_mesh",
    "validate_prepared_current_component_associations",
    "validate_material_source_transfer_for_mesh",
    "publish_model_closure_mesh_to_source",
    "qualify_model_closure_source_publication",
    "requires_material_source_transfer",
    "BOUNDARY_ORIENTATION_CONTRACT",
    "BoundaryOrientationError",
    "BoundaryOrientationResult",
    "generate_displacement_boundary_mesh_result",
    "orient_displacement_boundary",
    "GeometryApproximationPolicy",
    "GeometryApproximationResolution",
    "resolve_geometry_approximation",
    "validate_geometry_approximation_binding",
]

# Keep regional editing optional at import time. Discovery and resolution
# share the same inventory so a lazy public name cannot silently disappear.
_LAZY_EXPORTS = {
    "CrossRevisionAuthority": "regional_update",
    "OwnerBaselineReceipt": "regional_update",
    "RegionalAssembly": "regional_update",
    "RegionalQualityLimits": "regional_update",
    "STRUCTURED_QUALITY_COUNT_FIELDS": "regional_update",
    "assemble_regional_replacement": "regional_update",
    "remap_mesh_ids": "regional_update",
    "remap_source_mesh_ids": "regional_source_numbering",
    "remesh_mapped_region": "regional_mapped",
    "remesh_region": "regional_patch",
    "validate_numbered_source_mesh": "regional_source_numbering",
}
__all__ += sorted(_LAZY_EXPORTS)


def __dir__() -> list[str]:
    return sorted(set(globals()).union(_LAZY_EXPORTS))


def __getattr__(name: str):
    from importlib import import_module

    module = _LAZY_EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(import_module(f".{module}", __name__), name)
