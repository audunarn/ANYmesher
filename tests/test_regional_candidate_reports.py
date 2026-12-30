"""Permanent numbers for meshes that carry records of candidates, repairs and per-face routes.

A project gives every later mesh new, permanent numbers, and a local update may only build on a
mesh whose records can all be renumbered. No record is dropped: what names the published mesh is
translated, what a refused candidate said about its own elements is kept as written.
"""
import json
from copy import deepcopy

import numpy as np
import pytest

from anygeometry import GeometryModel, Plane
from anymesher import (FeatureDistanceMetricControl, IsotropicMetricControl, MetricFieldSpec, NativeMeshingOptions,
                       QuadMeshingOptions, generate_hybrid_mesh, mesh_from_dict, mesh_to_dict)
from anymesher.errors import MeshError
from anymesher.recovery import MeshAutomationOptions, generate_automatic_mesh_result
from anymesher.regional_update import (MESH_ID_BEARING_METADATA, SPLICE_RECOMPUTE_METADATA, _shared_stations,
                                       remap_mesh_ids)

from _renumbering import check_renumbering
from test_cylindrical_atlas_binding import _sector_model
from test_planar_imprint import _ring
from test_structural_preparation_hybrid import _crossing_faces
from test_regional_update import EM, NM, _production_diagnostics, _tri_mesh

# Quad 1, beam 2, coupling 3; triangles 4 to 7 stand where one quad was, and 8 is on another face.
TRI_NM, TRI_EM = {**NM, 7: 107}, {**EM, 4: 14, 5: 15, 6: 16, 7: 17, 8: 18}


def _mesh():
    mesh = _tri_mesh()
    mesh.tris = {4: (1, 2, 7), 5: (2, 3, 7), 6: (3, 4, 7), 7: (4, 1, 7), 8: (2, 1, 7)}
    mesh.elements_of_face = {30: [1, 4, 5, 6, 7], 31: [8]}
    return mesh


def quality(pairs=(), poor=(), accepted=False):
    limits = {"minimum_scaled_jacobian": 0.05, "maximum_aspect_ratio": 20.0, "minimum_angle": 15.0,
              "maximum_angle": 150.0, "maximum_warpage": 0.5}
    return {
        "accepted": accepted, "policy": limits, "violation_counts": {**dict.fromkeys(limits, 0), "minimum_angle": len(poor)},
        "poor_element_ids": list(poor), "minimum_scaled_jacobian": 0.4, "maximum_aspect_ratio": 2.0,
        "minimum_angle": 14.0, "maximum_angle": 120.0, "maximum_warpage": 0.0,
        "maximum_adjacent_element_growth": 1.9, "growth_limit": 1.5, "growth_relative_tolerance": 0.01,
        "effective_growth_limit": 1.515, "growth_violation_count": len(pairs),
        "growth_violation_pairs": [list(pair) for pair in pairs],
    }


def junction(committed=True):
    three = {"growth_violation_count": 1, "maximum_adjacent_element_growth": 1.6, "maximum_aspect_ratio": 2.0}
    return {"attempted": True, "committed": committed, "junction_node_pairs": [[1, 2]], "face_ids": [30],
            "moved_node_ids": [4, 7] if committed else [], "relaxation": 0.01, "initial_quality": three,
            "final_quality": dict(three, growth_violation_count=0)}


JUNCTION_MOVED = dict(junction(), junction_node_pairs=[[101, 102]], moved_node_ids=[104, 107])
STRATEGIES = {"30": "outer_boundary_collar", "31": None}


def _with(records):
    mesh = _mesh()
    mesh.hybrid_diagnostics = {**_production_diagnostics(), **records}
    return mesh


def renumbered(records, mesh=None):
    mesh = mesh or _mesh()
    mesh.hybrid_diagnostics = {**_production_diagnostics(), **deepcopy(records)}
    before = deepcopy(mesh.hybrid_diagnostics)
    made = remap_mesh_ids(mesh, dict(TRI_NM), dict(TRI_EM))
    assert mesh.hybrid_diagnostics == before and set(made.hybrid_diagnostics) == set(before)
    check_renumbering(mesh)
    return made.hybrid_diagnostics


# Numbers 1 and 4 are elements of the published mesh and 77 is not. In a refused candidate
# neither says anything about the published mesh.
REFUSED = quality(pairs=[(1, 77, 1.9)], poor=[4, 77])


def test_the_quality_of_a_refused_layout_keeps_its_own_numbers():
    accepted = quality(pairs=[(1, 4, 1.4)], poor=[4], accepted=True)
    selected = {"accepted": True, "selected_mesh": "native_fallback", "rejected_candidate": REFUSED,
                "pre_s3_fallback": accepted, "accepted_fallback": accepted}
    mesh = _mesh()
    mesh.structural_preparation = {"status": "applied", "structured_layout": {
        "status": "rejected_fallback", "quality": deepcopy(selected)}}
    made = renumbered({"structured_quality": selected}, mesh)["structured_quality"]
    for record in (made, remap_mesh_ids(mesh, TRI_NM, TRI_EM).structural_preparation["structured_layout"]["quality"]):
        assert record["rejected_candidate"] == REFUSED
        for name in ("pre_s3_fallback", "accepted_fallback"):
            assert record[name]["growth_violation_pairs"] == [[11, 14, 1.4]]
            assert record[name]["poor_element_ids"] == [14]
    # The same number twice over does not make a stale published record acceptable.
    selected["accepted_fallback"] = REFUSED
    with pytest.raises(MeshError, match="stale"):
        renumbered({"structured_quality": selected})


def test_the_selection_of_a_fallback_is_exactly_the_documented_record():
    selected = {"accepted": True, "selected_mesh": "native_fallback", "rejected_candidate": REFUSED,
                "accepted_fallback": quality(accepted=True)}
    renumbered({"structured_quality": selected})
    renumbered({"structured_quality": {**selected, "pre_s3_fallback": quality(accepted=True)}})
    for name in selected:
        with pytest.raises(MeshError):
            renumbered({"structured_quality": {key: item for key, item in selected.items() if key != name}})
    unknown = {**quality(accepted=True), "unknown_scalar": 2.5}
    for wrong in ({"unknown_scalar": 2.5}, {"accepted_fallback": unknown}, {"pre_s3_fallback": unknown},
                  {"selected_mesh": 1}):
        with pytest.raises(MeshError):
            renumbered({"structured_quality": {**selected, **wrong}})


def test_a_refused_attempt_keeps_the_numbers_of_its_own_mesh():
    rejected = {"method": "structured", "status": "rejected", "error_type": "S3QualityError", "reason": "angles",
                "problem_element_ids": [4, 77]}
    record = {"contract_id": "ANYMESHER_AUTOMATIC_RECOVERY_V1", "status": "ready", "mesh_validity": "VALID",
              "selected_method": "native", "solver_admission": "READY", "quality_warnings": [],
              "element_families": {"quads": 1, "triangles": 1, "beams": 1, "couplings": 1},
              "attempts": [rejected, {"method": "native", "status": "selected"}]}
    assert renumbered({"automation": record})["automation"] == record
    # Quad-first can be tried first, and its refusal kept until its turn comes.
    record["attempts"].insert(0, {**rejected, "method": "quad_first", "speculative": True, "problem_element_ids": []})
    assert renumbered({"automation": record})["automation"] == record
    # A mesh published for inspection was refused too, but only its own attempt names it.
    inspected = {**record, "status": "inspection_only", "solver_admission": "BLOCKED", "attempts": [
        {**rejected, "problem_element_ids": [4]},
        {"method": "structured", "status": "inspection_only", "reason": "angles", "quality_warnings": [],
         "problem_element_ids": [1, 4], "numbering": "published"}]}
    made = renumbered({"automation": inspected})["automation"]["attempts"]
    assert [attempt["problem_element_ids"] for attempt in made] == [[4], [11, 14]]
    twice = deepcopy(record)
    twice["attempts"][-1]["repair"] = np.array(["growth_points", "growth_points"])
    with pytest.raises(MeshError):
        remap_mesh_ids(_with({"automation": twice}), dict(TRI_NM), dict(TRI_EM))
    beam = deepcopy(inspected)
    beam["attempts"][-1]["problem_element_ids"] = [2]
    with pytest.raises(MeshError, match="not a shell"):
        renumbered({"automation": beam})
    first, _, chosen = record["attempts"]
    for wrong in ([{**first, "speculative": 1}, chosen], [{**chosen, "speculative": True}], [first],
                  [chosen, first], [chosen, chosen], [], [{"speculative": True}, chosen], [inspected["attempts"][-1]]):
        with pytest.raises(MeshError):
            renumbered({"automation": {**record, "attempts": wrong}})
    rejected["problem_element_ids"] = ["77"]
    with pytest.raises(MeshError):
        renumbered({"automation": record})


def test_a_candidate_repaired_in_place_is_renumbered_with_the_mesh():
    record = {"reason": "declared_junction_growth_transition", "aligned_selected_strategy_by_face": STRATEGIES,
              "initial_quality": quality(pairs=[(1, 4, 1.6)]), "accepted_quality": quality(accepted=True),
              "repair": junction()}
    made = renumbered({"alignment_candidate_repaired": record, "junction_growth_repair": junction()})
    assert made["junction_growth_repair"] == JUNCTION_MOVED
    assert made["alignment_candidate_repaired"] == {
        **record, "initial_quality": quality(pairs=[(11, 14, 1.6)]), "repair": JUNCTION_MOVED}


def test_a_candidate_made_again_keeps_the_numbers_of_the_first_one():
    record = {"reason": "local_collar_transition_refinement", "aligned_selected_strategy_by_face": STRATEGIES,
              "initial_quality": REFUSED, "accepted_quality": quality(pairs=[(1, 4, 1.4)], accepted=True)}
    made = renumbered({"alignment_candidate_repaired": record})["alignment_candidate_repaired"]
    assert made == {**record, "accepted_quality": quality(pairs=[(11, 14, 1.4)], accepted=True)}


REJECTED = {
    "reason": "whole_mesh_quality_regression", "aligned_selected_strategy_by_face": STRATEGIES,
    "aligned_quality": REFUSED, "refined_aligned_quality": REFUSED,
    "accepted_baseline_quality": quality(pairs=[(1, 4, 1.4)], accepted=True),
    "comparison": {
        "rejection_metrics": ["element_growth"], "aligned_violation_counts": quality()["violation_counts"],
        "baseline_violation_counts": quality()["violation_counts"], "aligned_growth_violation_count": 1,
        "baseline_growth_violation_count": 0, "aligned_maximum_adjacent_element_growth": 1.6,
        "baseline_maximum_adjacent_element_growth": 1.4},
    # The attempt on the refused candidate: nodes 1 and 2 here are its own.
    "repair": junction(committed=False),
}
GROWTH_LIMITED = {"reason": "native_fallback_element_growth", "rejected_fallback_quality": REFUSED,
                  "accepted_quality": quality(poor=[4], accepted=True)}
FAN = {"kind": "planar_growth_fan", "attempted": True, "committed": True, "replaced_quads": {4: [4, 5, 6, 7]},
       "new_node_ids": [7], "iterations": 1, "initial_growth_violation_count": 2,
       "final_quality": quality(accepted=True)}


def test_the_records_of_a_replaced_candidate_are_carried():
    made = renumbered({"alignment_candidate_rejected": REJECTED, "growth_limited_native_candidate": GROWTH_LIMITED,
                       "planar_growth_fan_repair": FAN})
    assert made["alignment_candidate_rejected"] == {
        **REJECTED, "accepted_baseline_quality": quality(pairs=[(11, 14, 1.4)], accepted=True)}
    assert made["growth_limited_native_candidate"] == {
        **GROWTH_LIMITED, "accepted_quality": quality(poor=[14], accepted=True)}
    assert made["planar_growth_fan_repair"] == {**FAN, "replaced_quads": {14: [14, 15, 16, 17]}, "new_node_ids": [107]}
    # Reopened from a file, the keys are text and stay text.
    text = renumbered({"planar_growth_fan_repair": {**FAN, "replaced_quads": {"4": [4, 5, 6, 7]}}})
    assert text["planar_growth_fan_repair"]["replaced_quads"] == {"14": [14, 15, 16, 17]}


CORNERS = {"aspect_limit": 5.0, "above_aspect_limit": 0, "max_aspect_ratio": 1.4, "max_aspect_element": 4,
           "min_angle": 45.0, "min_angle_element": 4}
POLICY = {"fallback_faces": [30], "faces": {30: {
    "source_face": 30, "requested": "triangle-only", "attempted": ["native-triangles"], "method": "native-triangles",
    "reason": None, "quads": 1, "triangles": 4, "quad_area_fraction": 0.5,
    "corner_quality": {"quads": {**CORNERS, "max_aspect_element": 1, "min_angle_element": 1},
                       "triangles": CORNERS}}}}
STRICT = {"num_shell_elements": 2, "max_aspect_ratio": 1.4, "mean_aspect_ratio": 1.2, "max_warp": 0.0,
          "min_scaled_jacobian": 0.9, "min_angle": 45.0, "max_angle": 90.0, "poor_element_ids": [4, 5], "warnings": []}
NEIGHBOUR = {"1": {
    "selected": True, "flips": 1, "attempted_flips": 1, "queue_visits": 9, "initial_score": (0, 3, 2.0, -0.4),
    "final_score": (0, 0, 1.5, -0.6), "coordinates_changed": False, "moved_nodes": 0, "smoothing_iterations": 0,
    "attempted_smoothing_iterations": 3, "protected_coordinates_changed": False}}
# Geometry entities, counts and text; number 1 names no node or element in any of them.
KEPT = {
    "geometry_approximation_error": 0.01, "ring_stations_fallback": "refused with rings",
    "boundary_beam_edges": [1, 20],
    "curved_beam_b3": {"contract": "straight_sided_b3_chord_midside", "edges": [1], "shell_midsides": "source_arc",
                       "beam_midsides": "chord_midpoint_of_beam_end_nodes"},
    "planar_imprint": {"regions": 1, "web_faces": 0, "prepared_faces": 1, "graded_chains": 0, "cancelled_seams": 1,
                       "subdivided_regions": 0},
    "imprint_sizing": {"mapped_elements_before": 4, "mapped_elements_after": 1, "changed_edges": 1,
                       "compatibility_sweeps": 1},
    "seeding_release": {"released_faces": [1], "reason": "no solution"},
    "boundary_station_gradation": {"requested": 1.5, "used": 2.0, "reason": "not settled"},
    "cylindrical_shared_boundary_final_repair": NEIGHBOUR,
    "automatic_fallback": {"requested": "auto", "selected": "quad_first", "reason": "too many", "estimated": 10,
                           "maximum": 4, "refusal_seconds": 0.1, "seam_policy": None},
}


def test_element_statistics_name_the_mesh_and_geometry_records_do_not():
    made = renumbered({"element_policy": POLICY, "strict_shell_quality": STRICT, **KEPT})
    assert made["element_policy"]["faces"][30]["corner_quality"]["triangles"] == {
        **CORNERS, "max_aspect_element": 14, "min_angle_element": 14}
    assert made["strict_shell_quality"] == {**STRICT, "poor_element_ids": [14, 15]}
    assert {name: made[name] for name in KEPT} == KEPT


SCOPE = {"outer_boundary": "evaluated", "hole_boundary": "skipped_declared_junction_interface"}
FACE = {
    "requested_backend": "auto", "selected_backend": "python", "actual_backend": "python", "fallback_reason": None,
    "declared_junction_alignment_scope": SCOPE, "complex_geometry": {"alignment_scope": SCOPE},
    "boundary_collar_skip_reason": "declared_junction_only_boundary", "plate_region_faces": [30, 1],
    "chart_fallback": {"from": "physical_metric", "to": "parameter", "reason": "missed"},
    "cylindrical_material_chart": {
        "chart": "owner_certified_patch_physical_lengths", "circumferential_length": 2.0, "axial_length": 1.0,
        "protected_seeds": "existing_global_edge_registry", "periodic_topology": "nonperiodic_owner_patch",
        "owner_contract": "patch"},
    "cylindrical_shared_boundary_repair": NEIGHBOUR,
}


def test_what_a_face_says_about_its_own_candidates_is_kept():
    faces = {30: {**FACE, "structured_action": "native", "working_face_ids": [1], "working_face_diagnostics": [FACE]}}
    assert renumbered({"triangulation_backend_by_face": faces})["triangulation_backend_by_face"] == faces
    # A face number of the geometry is no permanent mesh number: it may exceed an int64.
    for large in (10 ** 19, str(10 ** 19)):
        assert renumbered({"triangulation_backend_by_face": {large: FACE}})["triangulation_backend_by_face"] == {large: FACE}
    faces[30]["working_face_diagnostics"] = (FACE,)
    assert renumbered({"triangulation_backend_by_face": faces})["triangulation_backend_by_face"] == faces


def _change(path, value):
    def edit(records):
        for key in path[:-1]:
            records = records[key]
        if value is KeyError:
            del records[path[-1]]
        else:
            records[path[-1]] = value
    return edit


ALL = {"alignment_candidate_rejected": REJECTED, "growth_limited_native_candidate": GROWTH_LIMITED,
       "planar_growth_fan_repair": FAN, "junction_growth_repair": junction(), "element_policy": POLICY,
       "strict_shell_quality": STRICT, **KEPT, "triangulation_backend_by_face": {30: FACE},
       "alignment_candidate_repaired": {
           "reason": "declared_junction_growth_transition", "aligned_selected_strategy_by_face": STRATEGIES,
           "initial_quality": quality(), "accepted_quality": quality(accepted=True), "repair": junction()}}
MALFORMED = {
    # An unknown field may name nodes or elements, so it is refused wherever it stands.
    **{f"unknown field in {name}": _change((*name.split("/"), "patch_node_ids"), [1]) for name in (
        "alignment_candidate_rejected", "alignment_candidate_rejected/aligned_quality",
        "alignment_candidate_rejected/comparison", "alignment_candidate_rejected/repair",
        "alignment_candidate_repaired", "alignment_candidate_repaired/repair",
        "growth_limited_native_candidate", "growth_limited_native_candidate/rejected_fallback_quality",
        "planar_growth_fan_repair", "junction_growth_repair", "element_policy", "strict_shell_quality",
        "curved_beam_b3", "planar_imprint", "imprint_sizing", "seeding_release", "boundary_station_gradation",
        "automatic_fallback",
        "cylindrical_shared_boundary_final_repair/1")},
    **{f"unknown field in the face's {name}": _change(
        ("triangulation_backend_by_face", 30, *name.split("/"), "patch_node_ids"), [1]) for name in (
            "complex_geometry", "declared_junction_alignment_scope", "chart_fallback", "cylindrical_material_chart")},
    "unknown face field": _change(("triangulation_backend_by_face", 30, "patch_node_ids"), [1]),
    "material region of a face without its source": _change(
        ("triangulation_backend_by_face", 30, "material_region"), {"source_faces": [1]}),
    "subdivided plate without the report of its seed": _change(("triangulation_backend_by_face", 30, "plate_subdivision"), {
        "quads": 1, "seed": {name: FACE[name] for name in (
            "requested_backend", "selected_backend", "actual_backend", "fallback_reason")}}),
    # A record of the published mesh must name it.
    "stale repair node": _change(("junction_growth_repair", "moved_node_ids"), [77]),
    "stale junction pair": _change(("junction_growth_repair", "junction_node_pairs"), [[1, 77]]),
    "junction pair of three": _change(("junction_growth_repair", "junction_node_pairs"), [[1, 2, 3]]),
    "stale fan triangle": _change(("planar_growth_fan_repair", "replaced_quads"), {4: [4, 5, 6, 77]}),
    "fan without its centre": _change(("planar_growth_fan_repair", "new_node_ids"), []),
    "endless face key": _change(("element_policy", "faces"), {"9" * 5000: {}}),
    "fan with some other node as its centre": _change(("planar_growth_fan_repair", "new_node_ids"), [1]),
    "junction of a node with itself": _change(("junction_growth_repair", "junction_node_pairs"), [[1, 1]]),
    "two fans with one triangle": _change(("planar_growth_fan_repair", "replaced_quads"), {
        4: [4, 5, 6, 7], 8: [8, 5, 6, 7]}),
    "fan without triangles": _change(("planar_growth_fan_repair", "replaced_quads"), {4: []}),
    "fan that lost the number of its quad": _change(("planar_growth_fan_repair", "replaced_quads"), {4: [5, 4, 6, 7]}),
    "fan with a triangle twice": _change(("planar_growth_fan_repair", "replaced_quads"), {4: [4, 5, 6, 6]}),
    "endless fan key": _change(("planar_growth_fan_repair", "replaced_quads"), {"9" * 5000: [4, 5, 6, 7]}),
    "beam as a poor shell": _change(
        ("growth_limited_native_candidate", "accepted_quality", "poor_element_ids"), [2]),
    "beam beside a shell": _change(
        ("growth_limited_native_candidate", "accepted_quality", "growth_violation_pairs"), [[2, 4, 1.9]]),
    "worst corner on another face": _change(
        ("element_policy", "faces", 30, "corner_quality", "triangles", "min_angle_element"), 8),
    "no statistics of the triangles": _change(("element_policy", "faces", 30, "corner_quality", "triangles"), None),
    "statistics of a face without shells": _change(("element_policy", "faces", 999), {
        **POLICY["faces"][30], "source_face": 999, "quads": 0, "triangles": 0,
        "corner_quality": {"quads": None, "triangles": None}}),
    "fallback of a face without statistics": _change(("element_policy", "fallback_faces"), [30, 999]),
    "statistics of another face": _change(("element_policy", "faces", 30, "source_face"), 31),
    "statistics with another count": _change(("element_policy", "faces", 30, "triangles"), 5),
    "one fan twice": _change(("planar_growth_fan_repair", "replaced_quads"), {"4": [4, 5, 6, 7], "04": []}),
    "fan key with a leading zero": _change(("planar_growth_fan_repair", "replaced_quads"), {"04": [4, 5, 6, 7]}),
    "fan key as text and number": _change(("planar_growth_fan_repair", "replaced_quads"), {"4": [4, 5, 6, 7], 4: [4, 5, 6, 7]}),
    "fan key that is no number": _change(("planar_growth_fan_repair", "replaced_quads"), {"\u00b2": [4, 5, 6, 7]}),
    "fan of a remaining quad": _change(("planar_growth_fan_repair", "replaced_quads"), {1: [4, 5, 6, 7]}),
    "stale fan node": _change(("planar_growth_fan_repair", "new_node_ids"), [77]),
    "stale accepted quality": _change(("growth_limited_native_candidate", "accepted_quality"), REFUSED),
    "stale accepted baseline": _change(("alignment_candidate_rejected", "accepted_baseline_quality"), REFUSED),
    "anything as the accepted record": _change(
        ("growth_limited_native_candidate", "accepted_quality"), {"node_id": 77.0}),
    "anything as a count": _change(
        ("alignment_candidate_rejected", "comparison", "aligned_violation_counts"), {"node_id": 77}),
    "quad as the worst triangle": _change(
        ("element_policy", "faces", 30, "corner_quality", "triangles", "min_angle_element"), 1),
    "triangle as the worst quad": _change(
        ("element_policy", "faces", 30, "corner_quality"), {"quads": CORNERS, "triangles": None}),
    "stale quality before moving points": _change(("alignment_candidate_repaired", "initial_quality"), REFUSED),
    "stale poor element": _change(("strict_shell_quality", "poor_element_ids"), [77]),
    "beam as the worst corner": _change(
        ("element_policy", "faces", 30, "corner_quality", "triangles", "min_angle_element"), 2),
    # A refused candidate's record is kept, not trusted blindly.
    "malformed refused pair": _change(
        ("alignment_candidate_rejected", "aligned_quality", "growth_violation_pairs"), [[1, 2]]),
    "negative refused element": _change(
        ("alignment_candidate_rejected", "aligned_quality", "poor_element_ids"), [-1]),
    "unknown count in a refused record": _change(
        ("growth_limited_native_candidate", "rejected_fallback_quality", "worst_element"), 1),
    "anything as a refused record": _change(
        ("alignment_candidate_rejected", "aligned_quality"), {"unknown": {"node_id": 77.0}}),
    "unknown fraction in a refused record": _change(
        ("alignment_candidate_rejected", "aligned_quality", "policy", "node_id"), 77.0),
    "refused record with a missing limit": _change(
        ("alignment_candidate_rejected", "aligned_quality", "growth_limit"), KeyError),
    "uncommitted junction repair": _change(("junction_growth_repair", "committed"), False),
    "uncommitted fan": _change(("planar_growth_fan_repair", "committed"), False),
    "another kind of fan": _change(("planar_growth_fan_repair", "kind"), "curved_growth_fan"),
    "unknown reason": _change(("alignment_candidate_repaired", "reason"), "something else"),
    "moved points without their repair": _change(("alignment_candidate_repaired", "repair"), KeyError),
    "made again with a repair": _change(("alignment_candidate_repaired", "reason"), "local_collar_transition_refinement"),
    "missing comparison": _change(("alignment_candidate_rejected", "comparison"), KeyError),
    "list for the neighbour repair": _change(("cylindrical_shared_boundary_final_repair",), [{"nodes": [1]}]),
    "not a number": _change(("geometry_approximation_error",), float("nan")),
    "beyond every number": _change(("geometry_approximation_error",), 10 ** 400),
}


def test_the_records_that_malformed_ones_start_from_are_accepted():
    assert set(renumbered(ALL)) >= set(ALL)


@pytest.mark.parametrize("change", MALFORMED.values(), ids=MALFORMED)
def test_stale_malformed_and_unknown_records_are_still_refused(change):
    records = deepcopy(ALL)
    change(records)
    mesh = _mesh()
    mesh.hybrid_diagnostics = {**_production_diagnostics(), **records}
    for nodes, elements in ((TRI_NM, TRI_EM), ({n: n for n in TRI_NM}, {e: e for e in TRI_EM})):
        with pytest.raises(MeshError):
            remap_mesh_ids(mesh, dict(nodes), dict(elements))


def test_shared_stations_of_a_frontal_face_name_nodes_of_the_mesh():
    geometry = GeometryModel()
    face = geometry.add_plate(geometry.add_points(((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0))))
    mesh = generate_hybrid_mesh(geometry, target_size=.4, strategy="native", recombine=False,
                                native_options=NativeMeshingOptions(point_placement="frontal_delaunay"))
    report = mesh.hybrid_diagnostics["triangulation_backend_by_face"][face]
    check_renumbering(mesh)
    edge, chain = next((edge, chain) for edge, chain in mesh.nodes_of_edge.items() if len(chain) > 2)
    node = int(chain[1])
    station = {"local_node_id": 0, "node_id": node, "edge_id": edge, "station": (1, 2)}
    for owner in (report, report["native_diagnostics"]):
        owner["native_v2"] = {**owner["native_v2"], "shared_nodes": [station]}
    nodes, elements = {n: n + 500 for n in mesh.nodes}, {e: e + 900 for e in mesh.tris}
    made = remap_mesh_ids(mesh, nodes, elements).hybrid_diagnostics["triangulation_backend_by_face"][face]
    for owner in (made, made["native_diagnostics"]):
        assert owner["native_v2"]["shared_nodes"] == [{**station, "node_id": node + 500}]
    for owner in (report, report["native_diagnostics"]):
        for wrong in ({"node_id": 10 ** 6}, {"node_id": int(chain[0])}, {"station": (1, 0)}, {"more": 1}):
            owner["native_v2"]["shared_nodes"] = [{**station, **wrong}]
            with pytest.raises(MeshError):
                remap_mesh_ids(mesh, nodes, elements)
        owner["native_v2"]["shared_nodes"] = [station]
    settings = report["quality_optimization"]
    settings["published_alignment"] = np.array([1, 2])
    with pytest.raises(MeshError):
        remap_mesh_ids(mesh, nodes, elements)
    settings["published_alignment"] = None
    report["phase_seconds"] = {"shared_nodes": .1, "native_v2": .2}  # names of phases, not of records
    remap_mesh_ids(mesh, nodes, elements)


def _two_plates_sized_at_their_seam(against=False):
    """``against``: the first plate runs along the seam backwards."""
    geometry = GeometryModel()
    p = geometry.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (2, 0, 0), (2, 1, 0)))
    seam = geometry.add_line(p[2], p[1]) if against else geometry.add_line(p[1], p[2])
    line = geometry.add_line
    faces = [
        geometry.add_face([line(p[0], p[1]), seam, line(p[2], p[3]), line(p[3], p[0])],
                          surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0))),
        geometry.add_face([line(p[1], p[4]), line(p[4], p[5]), line(p[5], p[2]), seam],
                          surface=Plane((1, 0, 0), (1, 0, 0), (0, 1, 0)))]
    field = MetricFieldSpec(IsotropicMetricControl(.4), feature_controls=(
        FeatureDistanceMetricControl(((.83, .5, 0.),), .05, .35, 1.5, "seam"),))
    options = NativeMeshingOptions(point_placement="frontal_delaunay", metric_mode="isotropic_spatial",
                                   metric_field=field, max_insertions=128, max_topology_operations=20000)
    return geometry, seam, faces, options


@pytest.mark.parametrize("against", [False, True])
def test_misplaced_stations_and_misshapen_tensors_of_a_frontal_mesh_are_refused(against):
    """The rows of a mesh that was never merged must lie on their edge as well."""
    geometry, _, _, options = _two_plates_sized_at_their_seam(against)
    mesh = generate_hybrid_mesh(geometry, target_size=.4, strategy="native", recombine=False, native_backend="python",
                                native_options=options)
    reports = mesh.hybrid_diagnostics["triangulation_backend_by_face"]
    rows = list(_shared_stations(reports))
    _refuses_misplaced_stations(mesh, rows)
    # An edge of the other face, with a node that does lie on it.
    face, report = next((face, report) for face, report in reports.items() if list(_shared_stations(report)))
    corners = {**mesh.quads, **mesh.tris}
    own = {node for element in mesh.elements_of_face[int(face)] for node in corners[element]}
    edge, node = next((edge, int(node)) for edge, chain in mesh.nodes_of_edge.items() for node in chain[1:-1]
                      if node not in own)
    row = next(_shared_stations(report))
    kept = dict(row)
    row.update(edge_id=edge, node_id=node)
    with pytest.raises(MeshError, match="shared station"):
        remap_mesh_ids(mesh, {n: n + 10 for n in mesh.nodes}, {e: e + 10 for e in mesh.tris})
    row.update(kept)
    rows[0]["station"] = tuple(map(np.int64, rows[0]["station"]))
    report = next(row for row in reports.values() if "metric_tensor" in row)
    for wrong in ([], [[1.]], [[1., 0.], [0.]], [[1., 0.], [0., float("nan")]]):
        kept, report["metric_tensor"] = report["metric_tensor"], wrong
        with pytest.raises(MeshError, match="metric_tensor"):
            remap_mesh_ids(mesh, {n: n + 10 for n in mesh.nodes}, {e: e + 10 for e in mesh.tris})
        report["metric_tensor"] = kept
    check_renumbering(mesh)


def test_a_recombined_plate_saved_before_triangles_could_be_kept_is_renumbered():
    """Native recombined meshes of October 2026 lack three fields."""
    geometry = GeometryModel()
    p = geometry.add_points(((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0)))
    face = geometry.add_plate(p)
    mesh = generate_hybrid_mesh(geometry, target_size=.4, strategy="native", recombine=True, native_backend="python")
    check_renumbering(mesh)
    saved = json.loads(json.dumps(mesh_to_dict(mesh)))
    check_renumbering(mesh_from_dict(saved))
    report = saved["hybrid_diagnostics"]["triangulation_backend_by_face"][str(face)]
    candidates = report["quality_optimization"]["candidates"]
    assert candidates and report["quality_optimization"]["boundary_collars"]
    kept, candidates[0]["score"] = candidates[0]["score"], []
    with pytest.raises(MeshError, match="score"):
        check_renumbering(mesh_from_dict(saved))
    candidates[0]["score"] = kept
    del report["recombination"]["physical_triangle_retention"]
    for name in ("mandatory_physical_quality", "physical_admissible", "physical_triangle_retention"):
        for candidate in candidates:
            del candidate[name]
        if name != "physical_triangle_retention":  # not a mixture of the two forms
            with pytest.raises(MeshError):
                check_renumbering(mesh_from_dict(saved))
    check_renumbering(mesh_from_dict(saved))


def test_a_mesh_merged_with_quad_first_names_its_shared_stations():
    """The merge gives the Native nodes other numbers, and its receipts have to follow."""
    geometry, seam, faces, options = _two_plates_sized_at_their_seam()
    quad = geometry.add_plate(geometry.add_points(((3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 1, 0))))
    mesh = generate_hybrid_mesh(
        geometry, target_size=.4, strategy="native", recombine=False, native_backend="python",
        native_options=options, quad_options=QuadMeshingOptions(), quad_face_ids=[quad])

    def stations(made):
        return [row for face in faces for owner in (made.hybrid_diagnostics[str(face)],
                                                    made.hybrid_diagnostics[str(face)]["native_diagnostics"])
                for row in owner.get("native_v2", {}).get("shared_nodes", ())]

    assert stations(mesh)
    made = remap_mesh_ids(mesh, {n: 90_000 - n for n in mesh.nodes},
                          {e: e + 500 for e in (*mesh.quads, *mesh.tris, *mesh.beams)})
    for checked in (mesh, made):
        ends = [checked.nodes[checked.nodes_of_edge[seam][i]] for i in (0, -1)]
        for row in stations(checked):
            assert row["edge_id"] == seam and row["node_id"] in checked.nodes_of_edge[seam]
            along = row["station"][0] / row["station"][1]
            assert checked.nodes[row["node_id"]] == pytest.approx(ends[0] + along * (ends[1] - ends[0]))
    assert any("shared_nodes" in path for path in check_renumbering(mesh))
    # Meshes merged before still carry the old numbers; they can be other nodes of the mesh or the edge.
    elements = [*mesh.quads, *mesh.tris, *mesh.beams]
    row = stations(mesh)[0]
    for wrong in ({"node_id": min(set(mesh.nodes) - set(mesh.nodes_of_edge[seam]))},
                  {"node_id": mesh.nodes_of_edge[seam][0]},
                  {"node_id": next(n for n in mesh.nodes_of_edge[seam][1:-1] if n != row["node_id"])},
                  {"station": (0, 1)}, {"numbering": None}, {"numbering": "native"}):
        kept = dict(row)
        row.update(wrong)
        if row["numbering"] is None:
            del row["numbering"]
        with pytest.raises(MeshError, match="station"):
            remap_mesh_ids(mesh, {n: n + 10 for n in mesh.nodes}, {e: e + 10 for e in elements})
        row.update(kept)
    _refuses_misplaced_stations(mesh, stations(mesh))


@pytest.mark.parametrize("near", [(.3, .12, 0.), (5.83, .5, 0.)], ids=["joint", "source edge"])
@pytest.mark.parametrize("merged", [False, True])
def test_stations_of_prepared_geometry_name_its_own_edges(near, merged):
    """The joint of two crossing plates is an edge of the prepared copy only; other edges are found by the map."""
    geometry, *_ = _crossing_faces()
    p = geometry.add_points(((5, 0, 0), (6, 0, 0), (6, 1, 0), (5, 1, 0), (7, 0, 0), (7, 1, 0)))
    line = geometry.add_line
    seam = line(p[1], p[2])
    geometry.add_face([line(p[0], p[1]), seam, line(p[2], p[3]), line(p[3], p[0])],
                      surface=Plane((5, 0, 0), (1, 0, 0), (0, 1, 0)))
    geometry.add_face([line(p[1], p[4]), line(p[4], p[5]), line(p[5], p[2]), seam],
                      surface=Plane((6, 0, 0), (1, 0, 0), (0, 1, 0)))
    quad = geometry.add_plate(geometry.add_points(((3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 1, 0))))
    field = MetricFieldSpec(IsotropicMetricControl(.4), feature_controls=(
        FeatureDistanceMetricControl((near,), .05, .35, 1.5, "near"),))
    mesh = generate_hybrid_mesh(
        geometry, target_size=.4, strategy="native", recombine=False, native_backend="python",
        structural_preparation=True, native_options=NativeMeshingOptions(
            point_placement="frontal_delaunay", metric_mode="isotropic_spatial", metric_field=field,
            max_insertions=128, max_topology_operations=20000),
        **({"quad_options": QuadMeshingOptions(), "quad_face_ids": [quad]} if merged else {}))
    rows = list(_shared_stations(mesh.hybrid_diagnostics))
    source = {piece: int(edge) for edge, pieces in mesh.structural_preparation["source_to_working_edges"].items()
              for piece in pieces}
    assert (None if near[0] < 1 else seam) in {source.get(row["edge_id"]) for row in rows}
    check_renumbering(mesh)
    check_renumbering(mesh_from_dict(json.loads(json.dumps(mesh_to_dict(mesh)))))
    if near[0] > 1:
        _refuses_misplaced_stations(mesh, rows)


def _refuses_misplaced_stations(mesh, rows):
    """Every copy of a station on the same wrong node, and one copy on another station's node."""
    edge = next(edge for edge in sorted({row["edge_id"] for row in rows})
                if len({row["node_id"] for row in rows if row["edge_id"] == edge}) > 1)
    rows = [row for row in rows if row["edge_id"] == edge]
    chain, kept = [int(n) for n in mesh.nodes_of_edge[edge]], [row["node_id"] for row in rows]
    other = next(node for node in kept if node != kept[0])
    for wrong in ([min(set(mesh.nodes) - set(chain))] * len(kept), [chain[-1]] * len(kept), [other, *kept[1:]]):
        for row, node in zip(rows, wrong):
            row["node_id"] = node
        with pytest.raises(MeshError, match="shared station"):
            remap_mesh_ids(mesh, {n: n + 10 for n in mesh.nodes},
                           {e: e + 10 for e in (*mesh.quads, *mesh.tris, *mesh.beams)})
    for row, node in zip(rows, kept):
        row["node_id"] = node


@pytest.mark.parametrize("metric", ["legacy", "isotropic_spatial"])
def test_a_linear_cylinder_from_the_frontal_route(metric):
    model, _ = _sector_model()
    face = min(model.faces)
    mesh = generate_hybrid_mesh(
        model, target_size=.4, strategy="native", recombine=False, face_ids=[face],
        native_options=NativeMeshingOptions(point_placement="frontal_delaunay", metric_mode=metric))
    report = mesh.hybrid_diagnostics["triangulation_backend_by_face"][face]["quality_optimization"]
    assert "violation_counts" in report["initial_quality"]
    check_renumbering(mesh)


def test_an_inspection_mesh_beside_the_refusal_of_another_method():
    for strategy, expected in (("auto", [("auto", [2]), ("native", [5]), ("auto", [2])]),
                               ("native", [("native", [5]), ("auto", [2]), ("native", [5])])):
        geometry = GeometryModel()
        geometry.add_plate(geometry.add_points(((3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 1, 0))))
        p = geometry.add_points(((0, 0, 0), (1, 0, 0), (0, .1, 0)))
        geometry.add_face([geometry.add_line(p[i], p[(i + 1) % 3]) for i in range(3)],
                          surface=Plane((0, 0, 0), (1, 0, 0), (0, .1, 0)))
        mesh = generate_automatic_mesh_result(
            geometry, target_size=1., strategy=strategy, recombine=False, native_backend="python", qualified_s3=True,
            automation=MeshAutomationOptions(allow_inspection=True)).mesh
        attempts = mesh.hybrid_diagnostics["automation"]["attempts"]
        assert [(attempt["method"], attempt["problem_element_ids"]) for attempt in attempts] == expected
        assert "problem_element_ids" in "".join(check_renumbering(mesh))


def test_an_inspection_record_measures_the_mesh_that_is_published():
    """The refused mesh was thrown away; the regenerated one numbers its triangles otherwise."""
    geometry, _ = _ring()
    p = geometry.add_points(((7, 0, 0), (8, 0, 0), (7, .07, 0)))
    skinny = geometry.add_face([geometry.add_line(p[i], p[(i + 1) % 3]) for i in range(3)],
                               surface=Plane((7, 0, 0), (1, 0, 0), (0, .07, 0)))
    made = generate_automatic_mesh_result(
        geometry, strategy="auto", target_size=.85, native_backend="python", qualified_s3=True, recombine=False,
        _policy_front="auto", automation=MeshAutomationOptions(allow_inspection=True))
    assert "planar_imprint" in made.mesh.hybrid_diagnostics
    refused = made.attempts[0]["problem_element_ids"]
    assert refused and not set(refused) & set(made.mesh.elements_of_face[skinny])
    assert made.attempts[-1]["problem_element_ids"] == sorted(made.mesh.elements_of_face[skinny])
    check_renumbering(made.mesh)
    saved = json.loads(json.dumps(mesh_to_dict(made.mesh)))
    check_renumbering(mesh_from_dict(saved))
    # Saved before the list was marked: kept if the mesh shows every problem in it, else its numbers may be stale.
    numbers = {n: n for n in made.mesh.nodes}, {
        e: e for e in (*made.mesh.quads, *made.mesh.tris, *made.mesh.beams, *made.mesh.couplings)}
    old = mesh_from_dict(saved)
    attempt = old.hybrid_diagnostics["automation"]["attempts"][-1]
    del attempt["numbering"]
    check_renumbering(old)
    # Once renumbered it is marked: its numbers may now coincide with those that a refused attempt keeps.
    first, *others = attempt["problem_element_ids"]
    onto = next(number for number in refused if number not in attempt["problem_element_ids"])
    elements = {e: e + 1000 for e in numbers[1]}
    elements[first] = onto
    again = remap_mesh_ids(old, dict(numbers[0]), elements)
    assert onto in again.hybrid_diagnostics["automation"]["attempts"][-1]["problem_element_ids"]
    check_renumbering(again)
    for wrong in ({"problem_element_ids": sorted({*attempt["problem_element_ids"], *refused})},
                  {"numbering": "native"}, {"numbering": np.array(["published", "published"])}):
        kept = dict(attempt)
        attempt.update(wrong)
        with pytest.raises(MeshError, match="problem_element_ids repeats|numbering"):
            remap_mesh_ids(old, *map(dict, numbers))
        attempt.clear(), attempt.update(kept)


def test_every_record_that_names_the_mesh_is_recomputed_after_a_splice():
    for name in ("alignment_candidate_repaired", "alignment_candidate_rejected", "growth_limited_native_candidate",
                 "junction_growth_repair", "planar_growth_fan_repair", "growth_point_repair", "element_policy",
                 "strict_shell_quality", "triangulation_backend_by_face"):
        assert f"hybrid_diagnostics.{name}" in MESH_ID_BEARING_METADATA
        assert f"hybrid_diagnostics.{name}" in SPLICE_RECOMPUTE_METADATA
