"""Resolve source-face element contracts and admit only completed meshes."""
from dataclasses import replace
from math import degrees, fsum
from numbers import Integral

import numpy as np

from .errors import MeshError
from .quad.front import FrontNoCandidate, FrontRejected
from .quad.options import QuadMeshingOptions
from .quad.validate import QuadQualityRejected

_POLICIES = ("all-quad", "quad-first", "triangle-only")


def _corner_summary(mesh, elements, check):
    """Area and advisory corner statistics on final element IDs in bounded blocks."""
    from ._stage_cancellation import check_stage
    from .quality import ASPECT_RATIO_LIMIT

    if not elements:
        return 0., None
    summary = dict(aspect_limit=ASPECT_RATIO_LIMIT, above_aspect_limit=0)

    def areas():
        for start in range(0, len(elements), 4096):
            check_stage(check, "element policy area")
            points = np.asarray([
                [mesh.nodes[node] for node in mesh.corners_of(element)]
                for element in elements[start:start + 4096]
            ], dtype=float)
            spokes = points[:, 1:] - points[:, :1]
            crosses = np.cross(spokes[:, :-1], spokes[:, 1:])
            # Keep the same chordal diagonal and aspect convention as the
            # shell report. These unsigned angles do not certify orientation.
            edges = np.roll(points, -1, axis=1) - points
            lengths = np.linalg.norm(edges, axis=2)
            ratios = lengths.max(axis=1) / np.maximum(lengths.min(axis=1), 1.e-15)
            following = np.roll(edges, -1, axis=1)
            angles = np.degrees(np.arctan2(
                np.linalg.norm(np.cross(edges, following), axis=2),
                -np.sum(edges * following, axis=2)))
            if not np.isfinite(ratios).all() or not np.isfinite(angles).all():
                raise MeshError("nonfinite shell corner statistics")
            summary["above_aspect_limit"] += int(np.count_nonzero(ratios > ASPECT_RATIO_LIMIT))
            row = int(np.argmax(ratios))
            if ratios[row] > summary.get("max_aspect_ratio", -1.):
                summary.update(max_aspect_ratio=float(ratios[row]),
                               max_aspect_element=int(elements[start + row]))
            row, corner = np.unravel_index(np.argmin(angles), angles.shape)
            if angles[row, corner] < summary.get("min_angle", 181.):
                summary.update(min_angle=float(angles[row, corner]),
                               min_angle_element=int(elements[start + row]))
            yield from (np.linalg.norm(crosses, axis=2).sum(axis=1) * .5)

    return fsum(areas()), summary


def _check_fallback_angles(result, faces, options):
    """Apply the original residual-T3 rule to the final native retry IDs."""
    from .quad.quality_gate import validate_triangle_angle_rule

    mesh = result.mesh
    minimum, action = validate_triangle_angle_rule(
        options.get("quad_t3_minimum_angle", 15.), options.get("quad_t3_angle_action", "error"))
    diagnostics = mesh.hybrid_diagnostics
    for face in faces:
        count = 0
        cells = []
        for element in mesh.elements_of_face.get(face, ()):
            if element not in mesh.tris:
                raise MeshError(f"triangle retry produced a quad on face {face}")
            points = np.asarray([mesh.nodes[n] for n in mesh.corners_of(element)])
            sides = np.roll(points, -1, axis=0) - points
            opposite = -np.roll(sides, 1, axis=0)
            sine = np.linalg.norm(np.cross(sides, opposite), axis=1)
            cosine = np.sum(sides * opposite, axis=1)
            angle = degrees(float(np.min(np.arctan2(sine, cosine))))
            if not np.isfinite(angle) or angle <= 0 or (angle < minimum and action == "error"):
                raise MeshError(f"triangle retry on face {face} failed angle admission at element {element}")
            if angle < minimum:
                count += 1
                if len(cells) < 20:
                    cells.append(element)
        if action == "warning":
            records = diagnostics.setdefault("validation", {}).setdefault("faces", {})
            records.setdefault(face, {}).update(t3_angle_warning_count=count,
                                                 t3_angle_warning_cells=cells)
    if action == "warning":
        total = sum(record.get("t3_angle_warning_count", 0)
                    for record in diagnostics["validation"]["faces"].values())
        diagnostics["t3_angle_rule"] = dict(minimum_angle=minimum, action=action,
                                            warning_count=total)
        if total:
            diagnostics["certifiable"] = False
            return replace(result, certifiable=False)
    return result


def _record(mesh, policies, reasons, *, constrained=False, material=False, strategies=None, check=None):
    records = {}
    fallback = []
    for face, requested in policies.items():
        cells = mesh.elements_of_face.get(face, ())
        quads = [e for e in cells if e in mesh.quads]
        tris = [e for e in cells if e in mesh.tris]
        if not cells or len(cells) != len(quads) + len(tris):
            raise MeshError(f"missing shell coverage on face {face}")
        if requested == "all-quad" and tris:
            raise MeshError(f"all-quad search exhausted on face {face}: {len(tris)} triangles remain")
        if requested == "triangle-only" and quads:
            raise MeshError(f"triangle-only face {face} contains quads")
        reason = reasons.get(face)
        if requested == "quad-first" and not quads:
            fallback.append(face)
            reason = reason or "no acceptable quad survived final assembly"
        qa, quad_stats = _corner_summary(mesh, quads, check)
        ta, tri_stats = _corner_summary(mesh, tris, check)
        if not np.isfinite(qa + ta) or qa + ta <= 0:
            raise MeshError(f"invalid element area on face {face}")
        quad_method = "constrained-recombination" if constrained else "quad-first"
        if strategies and strategies.get(face) in ("mapped", "native", "mixed"):
            quad_method = {"mapped": "mapped", "native": "constrained-recombination",
                           "mixed": "mapped-and-native"}[strategies[face]]
        attempted = [] if requested == "triangle-only" else [quad_method]
        if material and requested != "triangle-only":
            routes = mesh.hybrid_diagnostics.get("triangulation_backend_by_face", {})
            proof = routes.get(face, routes.get(str(face), {}))
            attempted = []
            if "parametric_tensor" in proof or "parametric_tensor_refusal" in proof:
                attempted.append("parametric-tensor")
            if "parametric_tensor" not in proof:
                attempted.append("constrained-recombination")
                reason = proof.get("parametric_tensor_refusal", reason)
        if requested == "triangle-only" or face in reasons:
            shared = strategies and strategies.get(face) == "chart_triangles"
            if material and requested == "triangle-only":
                routes = mesh.hybrid_diagnostics.get("triangulation_backend_by_face", {})
                proof = routes.get(face, routes.get(str(face), {}))
                shared = "parametric_tensor" in proof
                if "parametric_tensor_refusal" in proof:
                    attempted.append("chart-triangles")
                    reason = proof["parametric_tensor_refusal"]
            attempted.append("chart-triangles" if shared else "native-triangles")
        records[face] = dict(source_face=face, requested=requested, attempted=attempted,
                             method=attempted[-1], reason=reason, quads=len(quads),
                             triangles=len(tris), quad_area_fraction=qa / (qa + ta),
                             corner_quality={"quads": quad_stats, "triangles": tri_stats})
    mesh.hybrid_diagnostics["element_policy"] = dict(faces=records, fallback_faces=fallback)


def generate_with_policy(generate, geometry, *, element_policy=None, face_element_policies=None,
                         **options):
    from .hybrid import MeshingStrategy, _face_ids, _is_stage_cancellation, _admit_quad_result
    from ._joint_coverage import guard_selected_owners

    default = "quad-first" if element_policy is None else element_policy
    faces = _face_ids(geometry, options.get("face_ids"))
    overrides = dict(face_element_policies or {})
    if set(overrides).difference(faces):
        raise MeshError("element policies require selected faces and only selected face overrides")
    if any(value not in _POLICIES for value in (default, *overrides.values())):
        raise MeshError(f"element policy must be one of {_POLICIES}")
    policies = {face: overrides.get(face, default) for face in faces}
    if options.get("quad_face_ids") is not None:
        raise MeshError("use face_element_policies instead of quad_face_ids with element_policy")
    strategy = MeshingStrategy(options.get("strategy", "auto"))
    if strategy != MeshingStrategy.AUTO:
        raise MeshError("element policies require automatic strategy selection")
    for key in ("refinements", "beam_edges", "member_ids"):
        if options.get(key) is not None:
            options[key] = tuple(options[key])
    options["face_ids"] = faces
    if not faces:
        result = generate(geometry, **options)
        _record(result.mesh, {}, {})
        return result
    active = {face for face in faces if policies[face] != "triangle-only"}
    interior = guard_selected_owners(geometry, faces, options)
    hard = frozenset(f for f in faces if policies[f] == "all-quad")
    fixed = options.get("overrides") or {}
    if any(isinstance(n, bool) or not isinstance(n, Integral) or n < 1 for n in fixed.values()):
        raise MeshError("edge overrides must be positive integer division counts")
    for face in sorted(hard):
        definition = geometry.faces[face]
        edges = [u.edge for loop in (definition.loop, *definition.holes) for u in loop]
        # 4Q = 2E_internal + E_boundary for every conforming quadrangulation.
        if edges and all(e in fixed for e in edges) and sum(fixed[e] for e in edges) % 2:
            raise MeshError(f"all-quad face {face} has an odd fixed boundary count")
    if hard:
        options["_all_quad_faces"] = hard
    quad = options.pop("quad_options", None)
    if not active and quad is not None:
        raise MeshError("triangle-only selection conflicts with quad_options")
    if active and options.get("recombine") is False:
        raise MeshError("recombine=False conflicts with requested quad elements")
    from ._material_region_binding import _existing_curvilinear_face
    material = quad is None and any(_existing_curvilinear_face(geometry, f) for f in faces)
    revision = geometry.revision
    # Bare cylinders require a FaceUse for chart qualification. Let the
    # structural pipeline declare missing owners on its detached working copy.
    from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, RuledSurface
    cylinders = {f for f in active if isinstance(geometry.faces[f].surface, Cylinder)}
    missing_owner = (quad is None and options.get("structural_preparation") is not False
                     and cylinders and cylinders.difference(
                         use.face_id for use in geometry.face_uses.values()))
    if interior or material or missing_owner:
        # Keep all trace owners in a single registry. Splitting the request
        # into quad and native calls would lose interior station identity.
        triangles = frozenset(set(faces) - active)
        strategy = "native" if interior or material else "auto"
        material_grid = material and (active or options.get("refinements"))
        result = generate(geometry, **dict(options, strategy=strategy, recombine=bool(active),
                                           _triangle_faces=triangles, _policy_front="prepared",
                                           _nurbs_tensor="allowed" if material_grid else None))
        result = _admit_quad_result(geometry, revision, result, options)
        _record(result.mesh, policies, {}, constrained=True, material=material,
                strategies=result.strategy_by_face, check=options.get("cancellation_check"))
        if geometry.revision != revision:
            raise MeshError("geometry changed during element policy selection")
        return result
    from .quad._graded_grid import SharedGridUnavailable
    from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc

    # Grading, trims and changes in surface metric can all require
    # coordinated stations, including on uniformly sized assemblies.
    shared = (len(active) < len(faces)
              and set(faces) <= {use.face_id for use in geometry.face_uses.values()}
              and (options.get("order") == "quadratic" or all(
                  set(faces).intersection(geometry.faces_using_edge(e))
                  for e in options.get("beam_edges") or ()))
              and quad is None and options.get("layout_policy") is None
              and not fixed and options.get("seeding") is None
              and options.get("native_options") is None
              and options.get("native_backend", "auto") == "auto"
              and all(isinstance(geometry.faces[f].surface,
                                 (Cone, CoonsSurface, Cylinder, ExtrudedSurface, RuledSurface))
                      for f in faces)
              and (bool(options.get("refinements")) or any(
                  geometry.faces[f].holes or (len(faces) > 1 and (
                      len(geometry.faces[f].loop) > 4 or
                      not isinstance(geometry.faces[f].surface, Cylinder)))
                  for f in faces) or any(
                  isinstance(geometry.edges[u.edge].curve, (EllipticArc, CylinderIntersectionCurve))
                  for f in faces for u in geometry.faces[f].loop)))
    reasons = {}
    while True:
        recipe = options.copy()
        recipe["_triangle_faces"] = frozenset(set(faces) - active)
        recipe["_policy_front"] = (
            "explicit" if quad is not None or options.get("layout_policy") is not None
            or options.get("quad_t3_minimum_angle", 15.) != 15.
            or options.get("quad_t3_angle_action", "error") != "error" else "auto"
        )
        if active or shared:
            recipe["quad_options"] = QuadMeshingOptions() if quad is None else quad
            if not shared and len(active) != len(faces):
                recipe["quad_face_ids"] = tuple(sorted(active))
        elif reasons:
            # The native route has no residual-T3 controls. Apply the original
            # angle floor to its published triangles below.
            recipe.pop("quad_t3_minimum_angle", None)
            recipe.pop("quad_t3_angle_action", None)
        if not shared and len(active) != len(faces):
            recipe.update(strategy="native", recombine=False)
        try:
            result = generate(geometry, **recipe)
        except SharedGridUnavailable as error:
            if not shared or _is_stage_cancellation(error) or geometry.revision != revision:
                raise
            shared = False
            continue
        except (FrontNoCandidate, FrontRejected, QuadQualityRejected) as error:
            if (not getattr(error, "quad_generation_failure", False)
                    or _is_stage_cancellation(error) or geometry.revision != revision):
                raise
            failed = getattr(error, "quad_first_face", None)
            retry = {failed} if failed is not None else active.copy()
            if not retry or not retry <= active or any(policies[f] != "quad-first" for f in retry):
                raise
            for face in retry:
                reasons[face] = str(error)
            shared = False
            active -= retry
            continue
        if not active and not shared:
            result = _admit_quad_result(geometry, revision, result, options)
        if geometry.revision != revision:
            raise MeshError("geometry changed during element policy selection")
        if reasons:
            result = _check_fallback_angles(result, reasons, options)
        _record(result.mesh, policies, reasons, strategies=result.strategy_by_face, check=options.get("cancellation_check"))
        if geometry.revision != revision:
            raise MeshError("geometry changed during element policy selection")
        return result
