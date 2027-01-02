# ANYmesher Python API

This guide targets the current source checkout. Published versions may lack
the new package aliases. Use Python 3.14 or later. Install the `ANYmesher`
distribution and import `anymesher`. Construct geometry with `anygeometry`.
The [README](../README.md) covers installation, the CLI and optional backends.

## Choose an entry point

| Call | Returns | When to use it |
| --- | --- | --- |
| `generate_mesh(model, backend="auto", **options)` | `Mesh` | Select a backend. Use `available_backends()` to inspect local choices. |
| `generate_hybrid_mesh(model, target_size=..., **options)` | `Mesh` | Use the hybrid selector when only mesh data is needed. |
| `generate_hybrid_mesh_result(model, target_size=..., **options)` | `HybridMeshResult` | Inspect face strategies, ownership, audit and certification. |
| `verify_mesh_quality(mesh)` | `MeshQuality` | Inspect element quality separately from source certification. |

## Generate and inspect a surface

```python
import anygeometry as ag
import anymesher as am

model = ag.GeometryModel()
corners = model.add_points([(0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)])
face = model.add_face(model.add_polyline(corners, close=True))
result = am.generate_hybrid_mesh_result(
    model,
    face_ids=(face,),
    target_size=0.25,
    order="quadratic",
    element_policy="quad-first",
    mutation_policy=am.GeometryMutationPolicy.READ_ONLY,
    certification_mode=am.CertificationMode.STRICT,
)
mesh = result.mesh
policy = mesh.hybrid_diagnostics["element_policy"]
face_report = policy["faces"][face]
quality = am.verify_mesh_quality(mesh)
print(result.certifiable, face_report["method"], policy["fallback_faces"])
```

Inspect `result.strategy_by_face`, `result.connectivity` and `result.audit_report`
for the generation record. Optional reports may be absent. The policy report
exists for policy requests and includes per-face counts, quad area fraction
and a fallback reason where applicable. An entirely triangular face can be
a valid quad-first fallback.

## Request controls

| Decision | Keywords and behavior |
| --- | --- |
| Scope and size | Supply a positive `target_size` in model coordinate units (metres in this example). Use `face_ids`, `beam_edges` or `member_ids` to select entities. See [sizing](ENTITY_MESH_SIZES.md) for overrides. |
| Family | Use `element_policy` and optional `face_element_policies` with automatic strategy selection. Choices are `quad-first`, `all-quad` and `triangle-only`. Overrides alone default other selected faces to quad-first. Omit both to keep normal strategy selection. |
| Order | `linear` uses Q4/T3 shells and B2 beams. `quadratic` uses Q8/T6 and B3 where supported. [Material certification](QUADRATIC_MATERIAL_CONTRACT.md) requires current evidence for the final cells. |
| Geometry | `mutation_policy` defaults to `GeometryMutationPolicy.READ_ONLY`. Use `WORKING_COPY` only for a disposable isolated closure. `overlap_policy` defaults to `OverlapPolicy.CONNECT_DECLARED`. |
| Quality | `quality_options` controls final admission. SmartMapped and Quad First can respond to rejected linear planar meshes with [one recovery attempt](QUALITY_TARGETS.md#recovery-after-explicit-quality-rejection). For linear planar openings this can change unpinned edge counts and local face sizes. Inspect `mesh.hybrid_diagnostics["q5"].get("planned_face_sizes", {})` for proposed face targets. The [angle and growth rules](QUALITY_TARGETS.md) apply independently of the requested quad fraction. |
| Audit | `certification_mode` defaults to `CertificationMode.NONE`. Use `INTERACTIVE` for interactive auditing or `STRICT` when a failed source audit must stop publication. Check `result.certifiable`. |
| Cancellation | `cancellation_check(phase)` can request cancellation by returning true at a cooperative checkpoint. Discard the interrupted attempt. |

## Errors and compatibility

Catch `QuadQualityRejected` before its base class `MeshError` if shape failures
need a separate diagnostic. Geometry-owner refusals can raise `GeometryError`.
A missing owner proof cannot be supplied by editing mesh diagnostics or
reusing a certificate from a different geometry revision.

Use [surface policies](GENERAL_SURFACE_POLICIES.md) for selection and fallback.
The lower-level `quad_options` route has additional method constraints.
Do not combine `quad_face_ids` with element policies. A warning-only residual
triangle rule is incompatible with strict certification.

## Public import index

The names below are available from `anymesher`. Geometry aliases support
existing callers during [migration](../MIGRATION.md). Regional editing
modules load on first access. Optional backends and [volume generation](volume_mesh.md)
have separate runtime requirements. Parameters beginning with an underscore
are internal.

| Area | Exports |
| --- | --- |
| Generation | `CertificationMode`, `DEFAULT_BACKEND`, `HybridMeshResult`, `MeshBackend`, `MeshingStrategy`, `available_backends`, `generate_hybrid_mesh`, `generate_hybrid_mesh_result`, `generate_mesh`, `resolve_backend` |
| Mesh and persistence | `Coupling`, `Mesh`, `load_mesh`, `mesh_from_dict`, `mesh_to_dict`, `save_mesh` |
| Errors and quality | `ASPECT_RATIO_LIMIT`, `GeometryError`, `MeshError`, `MeshQuality`, `WARP_LIMIT`, `verify_mesh_quality` |
| Element controls | `ComponentSeedRegistry`, `MeshQualityPolicy`, `MutableT3Topology`, `NativeMeshingOptions`, `QUAD_MESHING_OPTIONS_SCHEMA`, `QuadMeshingOptions`, `QuadQualityRejected`, `SeedEquation`, `StructurePreference`, `StructuredBlock`, `StructuredFacePlan`, `StructuredInterface`, `StructuredLayoutPlan`, `StructuredLayoutReport`, `StructuredMeshingOptions`, `apply_structured_layout`, `commit_structured_layout`, `plan_structured_layout`, `regularity_metrics` |
| Seeding and refinement | `Refinement`, `Seeding`, `SeedingConflict`, `SeedingInfeasible`, `SizeField`, `edge_demand`, `edge_distribution`, `refine_around`, `refine_at`, `solve_seeding` |
| Surface evaluation | `ChartProjection`, `ELEMENT_ORDERS`, `ExperimentalMetricProvider`, `FaceChart`, `FeatureDistanceMetricControl`, `ImportedMetricSamples`, `IsotropicMetricControl`, `MetricField`, `MetricFieldSpec`, `SpatialMetricField`, `coons_grid`, `limit_metric_gradation`, `metric_edge_lengths`, `metric_length`, `metric_tensors`, `nodal_normals`, `pullback_metric` |
| Approximation and source transfer | `GeometryApproximationPolicy`, `GeometryApproximationResolution`, `publish_model_closure_mesh_to_source`, `qualify_model_closure_source_publication`, `requires_material_source_transfer`, `resolve_geometry_approximation`, `validate_geometry_approximation_binding`, `validate_material_source_transfer_for_mesh` |
| Structural preparation | `GeometryMutationPolicy`, `OverlapPolicy`, `PREPARED_CURRENT_ASSOCIATIONS_CREATED_UV_SCHEMA`, `PREPARED_CURRENT_ASSOCIATIONS_SCHEMA`, `PreparedCurrentAssociationReceipt`, `StructuralPreparationOptions`, `StructuralPreparationReport`, `prepare_structural_closure`, `query_prepared_current_component_associations`, `validate_prepared_current_component_associations` |
| Connections and orientation | `BOUNDARY_ORIENTATION_CONTRACT`, `BoundaryOrientationError`, `BoundaryOrientationResult`, `StructuredShellGrid`, `build_structured_shell_grid`, `connect_beam_mesh`, `connect_shell_boundaries`, `generate_displacement_boundary_mesh_result`, `locate_shell_element_at_xy`, `orient_displacement_boundary`, `shape_functions_4node`, `shape_functions_8node` |
| Primitives | `PANEL_EDGE_IDS`, `PANEL_FACE_ID`, `PanelMeshConfig`, `STIFFENER_EDGE_ID_BASE`, `StiffenedPanel`, `StiffenerCrossSection`, `beam_mesh`, `panel_edge_nodes`, `simple_panel_mesh`, `stiffened_panel_mesh` |
| Intersections | `apply_intersection_mutation`, `generate_mesh_with_intersections`, `generate_mesh_with_legacy_imprint`, `plan_intersection_mutation` |
| Triangle quality | `DEFAULT_S3_QUALITY_POLICY`, `DEFAULT_S3_REPAIR_POLICY`, `QUALIFIED_S3_FORMULATION_ID`, `QUALIFIED_S3_PRODUCTION_CONTRACT_ID`, `S3AdmissionReport`, `S3ElementQuality`, `S3OwnerAuthorityError`, `S3QualityError`, `S3QualityPolicy`, `S3RepairAttempt`, `S3RepairError`, `S3RepairPolicy`, `S3RepairResult`, `S3_ADMISSION_FLOOR_POLICY`, `S3_QUALITY_CONTRACT_ID`, `S3_REPAIR_CONTRACT_ID`, `S3_TARGET_QUALITY_POLICY`, `assert_s3_admissible`, `evaluate_s3_admission`, `prepare_qualified_s3_mesh`, `prepare_source_bound_qualified_s3_mesh`, `repair_s3_admission` |
| Optimization | `EdgeFlipResult`, `SmoothingResult`, `constrained_smoothing`, `local_edge_flip` |
| Automation and recovery | `AUTOMATION_CONTRACT_ID`, `AutomaticMeshResult`, `MeshApplyResult`, `MeshAutomationOptions`, `MeshAutomationSession`, `MeshCommand`, `MeshCommandBatch`, `MeshPlan`, `MeshRecoveryIncomplete`, `generate_automatic_mesh_result` |
| Parallel generation | `ParallelOptions`, `ParallelPoolLease`, `create_parallel_pool`, `generate_hybrid_mesh_parallel`, `generate_hybrid_mesh_result_parallel` |
| Regional updates | `CrossRevisionAuthority`, `OwnerBaselineReceipt`, `RegionalAssembly`, `RegionalQualityLimits`, `STRUCTURED_QUALITY_COUNT_FIELDS`, `assemble_regional_replacement`, `remap_mesh_ids`, `remap_source_mesh_ids`, `remesh_mapped_region`, `remesh_region`, `validate_numbered_source_mesh` |
| Volume | `InvalidVolumeMesh`, `JointSurface`, `PlateJointRefused`, `UnsupportedVolumeGeometry`, `VolumeBackendUnavailable`, `VolumeMesh`, `VolumeMeshError`, `VolumeMeshingCancelled`, `VolumeMeshingTimeout`, `generate_structured_box_mesh`, `generate_volume_mesh`, `mesh_plate_joint`, `validate_plate_joint_mesh`, `validate_volume_mesh` |
| Geometry aliases | `Arc`, `ArcFrame`, `CurveShape`, `DegenerateArcError`, `Edge`, `EntityKind`, `EntityRef`, `Face`, `GeometryModel`, `MappabilityReport`, `OrientedEdge`, `Spline`, `Straight`, `Vertex`, `arc_frame`, `chain_breaks`, `chain_point`, `check_mappable`, `punch_circular_hole`, `sample_chain`, `split_face_at`, `split_face_between`, `strip_face`, `surface_point`, `triangle_to_quads` |
