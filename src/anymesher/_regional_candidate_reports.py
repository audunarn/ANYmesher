"""Records the generator keeps about candidate meshes, sizing and per-face routes.

Three different numberings occur in them, and only the first one is renumbered:

* the published mesh: records of an accepted candidate or a committed repair;
* another candidate's own numbering: quality records of a candidate that was
  refused.  Its element numbers are not elements of the published mesh, even
  where the same integer occurs in both, so they are checked and kept as written;
* geometry entities and counts, which a renumbering never touches.

Every field is listed; an unknown one is refused like everywhere else in
:mod:`anymesher.regional_update`.
"""
from copy import deepcopy

from .errors import MeshError
from . import regional_update as _regional
from .regional_update import (_as_int, _boolean, _count, _finite, _geometry_face_key, _list, _mapping,
                              _nullable, _quality_walk, _report_fields, _string, _validate_report)


class _OwnNumbers:
    """The numbering of a candidate that is not the published mesh: checked, never translated."""

    def node(self, value, what):
        return _count(value, what)

    element = node


OWN_NUMBERS = _OwnNumbers()


class _ShellNumbers:
    """The published mesh, for records that measure its shells only."""

    def __init__(self, ids):
        self.element = ids.shell


_LIMITS = _report_fields("minimum_scaled_jacobian maximum_aspect_ratio minimum_angle maximum_angle maximum_warpage", _finite)
_QUALITY = {
    "accepted": _boolean, "policy": _LIMITS, **_LIMITS,
    "violation_counts": {name: _count for name in _LIMITS}, "poor_element_ids": [_count],
    **_report_fields("maximum_adjacent_element_growth growth_limit growth_relative_tolerance "
                     "effective_growth_limit", _finite),
    "growth_violation_count": _count, "growth_violation_pairs": [lambda pair, path: _pair(pair, path)],
}


def _pair(value, path):
    if len(_list(value, path)) != 3:
        raise MeshError(f"{path} must be [element, element, ratio]")
    _count(value[0], path), _count(value[1], path), _finite(value[2], path)


def kept_quality(value, path):
    """Exactly the record of ``hybrid._structured_quality_report``, in another candidate's numbering."""
    _validate_report(value, path, _QUALITY)
    return deepcopy(value)


def _quality(value, ids, path):
    """The same record about the published mesh: translated."""
    _validate_report(value, path, _QUALITY)
    return _quality_walk(value, _ShellNumbers(ids), path)


def _by_face(check):
    def validate(value, path):
        for face, row in _mapping(value, path).items():
            _geometry_face_key(face, path)
            _validate_report(row, f"{path}[{face}]", check)
    return validate


def _with_optional(required, optional):
    def validate(value, path):
        row = _mapping(value, path)
        _validate_report(row, path, {**required, **{k: v for k, v in optional.items() if k in row}})
    return validate


# ---- one face: sizes, scopes and routes; written before the face has project numbers

_SCOPE = _report_fields("outer_boundary hole_boundary", _string)
_CYLINDER_CHART = {**_report_fields("chart protected_seeds periodic_topology owner_contract", _string),
                   **_report_fields("circumferential_length axial_length", _finite)}


def _score(value, path):
    # (invalid, refused shapes, worst aspect ratio, negated worst scaled Jacobian)
    if len(_list(value, path)) != 4:
        raise MeshError(f"{path} must be four numbers")
    _count(value[0], path), _count(value[1], path), _finite(value[2], path), _finite(value[3], path)


NEIGHBOUR_REPAIR = _by_face(_with_optional({
    **_report_fields("selected coordinates_changed protected_coordinates_changed", _boolean),
    **_report_fields("flips attempted_flips queue_visits moved_nodes smoothing_iterations "
                     "attempted_smoothing_iterations", _count),
    **_report_fields("initial_score final_score", _score),
}, {"interior_refinement": {**_report_fields("insertions relocated_nodes added_elements work", _count),
                            "protected_coordinates_changed": _boolean}}))

FACE_EXTRAS = {
    "declared_junction_alignment_scope": _SCOPE,
    "complex_geometry": _with_optional({"alignment_scope": _SCOPE}, {"alignment_evaluation": _string}),
    "boundary_collar_skip_reason": _string,
    "chart_fallback": _report_fields("from to reason", _string),
    "physical_quality_policy": _regional._NATIVE_FACE_REPORT["quality_policy"],
    "cylindrical_material_chart": _CYLINDER_CHART,
    "cylindrical_frontal_delaunay": _CYLINDER_CHART,
    "cylindrical_shared_boundary_repair": NEIGHBOUR_REPAIR,
    "plate_region_faces": [_count],
}
# Written by the grid routes of curved material faces, which are renumbered together with their source.
SOURCE_FACE_EXTRAS = {
    **FACE_EXTRAS,
    "parametric_tensor_refusal_kind": _string,
    "material_grid_candidate": _string,
    "plate_junction_triangle_pairs": {"segments": _count, "maximum_normal_error_degrees": _finite},
    "plate_junction_alignment": _regional._LOCAL_ALIGNMENT,
}

_NATIVE_V2 = {
    **_report_fields("selected_route metric_mode", _string),
    **_report_fields("insertions topology_operations geometry_limited_regions rejection_cache_entries "
                     "stale_queue_entries shared_segment_splits gradation_iterations insertion_budget "
                     "topology_budget", _count),
    **_report_fields("metric_target_minimum metric_target_maximum", _nullable(_finite)),
    "cancelled": _boolean,
}
_NATIVE_V2_OPTIONAL = _report_fields("metric_cavity_insertions near_duplicate_rejections published_insertions", _count)


def _station(value, path):
    if len(_list(value, path)) != 2 or _as_int(value[1], path) <= 0:
        raise MeshError(f"{path} must be a fraction")
    _as_int(value[0], path)


def native_v2(value, ids, path):
    """The frontal route's report: only its shared stations name nodes of the published mesh."""
    record = deepcopy(dict(_mapping(value, path)))
    stations = _list(record.pop("shared_nodes", None), f"{path}.shared_nodes")
    _with_optional(_NATIVE_V2, _NATIVE_V2_OPTIONAL)(record, path)
    rows = []
    for row in stations:
        merged = {"numbering": _string} if "numbering" in _mapping(row, f"{path}.shared_nodes item") else {}
        _validate_report(row, f"{path}.shared_nodes item", {
            "local_node_id": _count, "node_id": _as_int, "edge_id": _as_int, "station": _station, **merged})
        rows.append({**row, "node_id": ids.node(row["node_id"], f"{path}.shared_nodes node_id")})
    record["shared_nodes"] = rows
    return record


# ---- the whole mesh

_THREE = {"growth_violation_count": _count, "maximum_adjacent_element_growth": _finite, "maximum_aspect_ratio": _finite}


def _junction_repair(value, ids, path):
    record = deepcopy(dict(_mapping(value, path)))
    _validate_report(record, path, {
        "attempted": _boolean, "committed": _boolean, "junction_node_pairs": [[_as_int]], "face_ids": [_as_int],
        "moved_node_ids": [_as_int], "relaxation": _finite, "initial_quality": _THREE, "final_quality": _THREE})
    pairs = []
    for pair in record["junction_node_pairs"]:
        if len(set(pair)) != 2 or len(pair) != 2:
            raise MeshError(f"{path}.junction_node_pairs item must be a node pair")
        pairs.append(sorted(ids.node(node, f"{path}.junction_node_pairs node") for node in pair))
    record["junction_node_pairs"] = sorted(pairs)
    record["moved_node_ids"] = sorted(ids.node(node, f"{path}.moved_node_ids item") for node in record["moved_node_ids"])
    return record


def _committed(record, path):
    if record["committed"] is not True:
        raise MeshError(f"{path} is not a committed repair")
    return record


def _x_junction_growth_repair(value, ids):
    path = "hybrid_diagnostics.junction_growth_repair"
    return _committed(_junction_repair(value, ids, path), path)


def _x_planar_growth_fan_repair(value, ids):
    path = "hybrid_diagnostics.planar_growth_fan_repair"
    record = deepcopy(dict(_mapping(value, path)))
    quality, replaced = record.pop("final_quality", None), record.pop("replaced_quads", None)
    _validate_report(record, path, {
        "kind": _string, "attempted": _boolean, "committed": _boolean, "new_node_ids": [_as_int],
        "iterations": _count, "initial_growth_violation_count": _count})
    _committed(record, path)
    if record["kind"] != "planar_growth_fan":
        raise MeshError(f"{path} is not a planar growth fan")
    centres = record["new_node_ids"]
    record["new_node_ids"] = [ids.node(node, f"{path}.new_node_ids item") for node in centres]
    # Qualified-S3 repair runs after the fan and may flip one of its edges; the centre stays in the fan.
    common = set.union if "qualified_s3" in (getattr(ids.mesh, "structural_preparation", None) or {}) else set.intersection
    made, found = {}, []
    for quad, triangles in _mapping(replaced, f"{path}.replaced_quads").items():
        # The first triangle carries on the number of the quad it replaced.
        number = ids.element(_regional._idkey(quad), f"{path}.replaced_quads key", True)
        if isinstance(quad, str) and quad != str(int(quad)) or str(number) in map(str, made):
            raise MeshError(f"{path}.replaced_quads key {quad!r} is not one element")
        cells = [ids.element(item, f"{path}.replaced_quads item", True)
                 for item in _list(triangles, f"{path}.replaced_quads[{quad}]")]
        if len(cells) != 4 or len(set(cells)) != 4 or cells[0] != number:
            raise MeshError(f"{path}.replaced_quads[{quad}] is not a quad split into four triangles")
        made[str(number) if isinstance(quad, str) else number] = cells
        found.append(common(*(set(ids.mesh.tris[item]) for item in triangles)) & set(centres))
    children = [item for cells in made.values() for item in cells]
    if len(set(children)) != len(children):
        raise MeshError(f"{path}.replaced_quads names a triangle twice")
    if len(set(centres)) != len(centres) or len(centres) != len(made) or any(not inside for inside in found):
        raise MeshError(f"{path}.new_node_ids is not the centre node of each replaced quad")
    record["replaced_quads"] = made
    record["final_quality"] = _quality(quality, ids, f"{path}.final_quality")
    return record


def _fields(value, path, required, optional=frozenset()):
    record = _mapping(value, path)
    keys = set(record)
    if not required <= keys or keys - required - optional:
        raise MeshError(f"{path} has unknown or missing fields "
                        f"{sorted((keys - required - optional) | (required - keys), key=str)}")
    return record


def _face_strategies(value, path):
    _validate_report(value, path, _by_face(_nullable(_string)))
    return deepcopy(value)


def _x_alignment_repaired(value, ids):
    path = "hybrid_diagnostics.alignment_candidate_repaired"
    record = _fields(value, path, {"reason", "aligned_selected_strategy_by_face", "initial_quality",
                                   "accepted_quality"}, {"repair"})
    moved = record["reason"] == "declared_junction_growth_transition"
    if moved is not ("repair" in record) or not moved and record["reason"] != "local_collar_transition_refinement":
        raise MeshError(f"{path} is not a documented repair")
    where = f"{path}.initial_quality"
    out = {
        "reason": record["reason"],
        "aligned_selected_strategy_by_face": _face_strategies(
            record["aligned_selected_strategy_by_face"], f"{path}.aligned_selected_strategy_by_face"),
        # Moving points keeps every number of the aligned candidate; making the mesh
        # again does not, and then the first quality record belongs to the refused one.
        "initial_quality": (_quality(record["initial_quality"], ids, where) if moved
                            else kept_quality(record["initial_quality"], where)),
        "accepted_quality": _quality(record["accepted_quality"], ids, f"{path}.accepted_quality"),
    }
    if moved:
        out["repair"] = _committed(_junction_repair(record["repair"], ids, f"{path}.repair"), f"{path}.repair")
    return out


def _x_alignment_rejected(value, ids):
    path = "hybrid_diagnostics.alignment_candidate_rejected"
    record = _fields(value, path, {"reason", "aligned_selected_strategy_by_face", "aligned_quality",
                                   "refined_aligned_quality", "accepted_baseline_quality", "comparison", "repair"})
    _string(record["reason"], f"{path}.reason")
    _validate_report(record["comparison"], f"{path}.comparison", {
        "rejection_metrics": [_string], "aligned_violation_counts": _QUALITY["violation_counts"],
        "baseline_violation_counts": _QUALITY["violation_counts"],
        **_report_fields("aligned_growth_violation_count baseline_growth_violation_count", _count),
        **_report_fields("aligned_maximum_adjacent_element_growth baseline_maximum_adjacent_element_growth", _finite)})
    _junction_repair(record["repair"], OWN_NUMBERS, f"{path}.repair")
    where = f"{path}.accepted_baseline_quality"
    return {
        "reason": record["reason"],
        "aligned_selected_strategy_by_face": _face_strategies(
            record["aligned_selected_strategy_by_face"], f"{path}.aligned_selected_strategy_by_face"),
        "aligned_quality": kept_quality(record["aligned_quality"], f"{path}.aligned_quality"),
        "refined_aligned_quality": kept_quality(record["refined_aligned_quality"], f"{path}.refined_aligned_quality"),
        "accepted_baseline_quality": _quality(record["accepted_baseline_quality"], ids, where),
        "comparison": deepcopy(record["comparison"]),
        "repair": deepcopy(record["repair"]),  # the attempt on the refused candidate
    }


def _x_growth_limited(value, ids):
    path = "hybrid_diagnostics.growth_limited_native_candidate"
    record = _fields(value, path, {"reason", "rejected_fallback_quality", "accepted_quality"})
    _string(record["reason"], f"{path}.reason")
    where = f"{path}.accepted_quality"
    return {
        "reason": record["reason"],
        "rejected_fallback_quality": kept_quality(record["rejected_fallback_quality"], f"{path}.rejected_fallback_quality"),
        "accepted_quality": _quality(record["accepted_quality"], ids, where),
    }


def _x_strict_quality(value, ids):
    path = "hybrid_diagnostics.strict_shell_quality"
    _validate_report(value, path, {
        "num_shell_elements": _count, "poor_element_ids": [_as_int], "warnings": [_string],
        **_report_fields("max_aspect_ratio mean_aspect_ratio max_warp min_scaled_jacobian min_angle max_angle", _finite)})
    return {**deepcopy(dict(value)), "poor_element_ids": sorted(
        ids.shell(item, f"{path}.poor_element_ids item") for item in value["poor_element_ids"])}


_CORNERS = {**_report_fields("aspect_limit max_aspect_ratio min_angle", _finite), "above_aspect_limit": _count,
            **_report_fields("max_aspect_element min_angle_element", _as_int)}


def _x_element_policy(value, ids):
    path = "hybrid_diagnostics.element_policy"
    _validate_report(value, path, {"fallback_faces": [_as_int], "faces": _by_face({
        **_report_fields("requested method", _string), "attempted": [_string], "reason": _nullable(_string),
        "source_face": _as_int, "quads": _count, "triangles": _count, "quad_area_fraction": _finite,
        "corner_quality": {"quads": _nullable(lambda v, p: _validate_report(v, p, _CORNERS)),
                           "triangles": _nullable(lambda v, p: _validate_report(v, p, _CORNERS))}})})
    out = deepcopy(dict(value))
    owned = {int(face): set(elements) for face, elements in ids.mesh.elements_of_face.items()}
    if not set(out["fallback_faces"]) <= set(map(_regional._idkey, out["faces"])):
        raise MeshError(f"{path}.fallback_faces names a face without a row")
    for face, row in out["faces"].items():
        cells = owned.get(_regional._idkey(face), set())
        triangles = len(cells & set(ids.tris))
        if not cells or (row["source_face"], row["quads"], row["triangles"]) != (
                _regional._idkey(face), len(cells) - triangles, triangles):
            raise MeshError(f"{path}.faces[{face}] does not describe the shells of that face; metadata is stale")
        for family, corners in row["corner_quality"].items():
            if (corners is None) is not (row[family] == 0):
                raise MeshError(f"{path}.faces[{face}] has no statistics of its {family}, or of none")
            for name in ("max_aspect_element", "min_angle_element") if corners else ():
                here = f"{path}.faces[{face}].{name}"
                if ((corners[name] in ids.tris) is not (family == "triangles")
                        or corners[name] not in cells):
                    raise MeshError(f"{here} {corners[name]} is not one of the {family} of the face")
                corners[name] = ids.shell(corners[name], here)
    return out


def _x_approximation(value, ids):
    from .regional_source_numbering import _approximation_report
    return _approximation_report(value)


def _verbatim(name, schema):
    def carry(value, ids):
        _validate_report(value, f"hybrid_diagnostics.{name}", schema)
        return deepcopy(value)
    return carry


MESH_RECORDS = {
    "alignment_candidate_repaired": _x_alignment_repaired,
    "alignment_candidate_rejected": _x_alignment_rejected,
    "growth_limited_native_candidate": _x_growth_limited,
    "junction_growth_repair": _x_junction_growth_repair,
    "planar_growth_fan_repair": _x_planar_growth_fan_repair,
    "strict_shell_quality": _x_strict_quality,
    "element_policy": _x_element_policy,
    "geometry_approximation": _x_approximation,
    **{name: _verbatim(name, schema) for name, schema in {
        "geometry_approximation_error": _finite,
        "cylindrical_shared_boundary_final_repair": NEIGHBOUR_REPAIR,
        "ring_stations_fallback": _string,
        # Edge numbers below are geometry edges.
        "boundary_beam_edges": [_as_int],
        "curved_beam_b3": {**_report_fields("contract shell_midsides beam_midsides", _string), "edges": [_as_int]},
        "planar_imprint": _with_optional(
            _report_fields("regions web_faces prepared_faces graded_chains cancelled_seams subdivided_regions", _count),
            {"positive_mappings": _count}),
        "imprint_sizing": _report_fields("mapped_elements_before mapped_elements_after changed_edges "
                                         "compatibility_sweeps", _count),
        "seeding_release": {"released_faces": [_as_int], "reason": _string},
        "boundary_station_gradation": {**_report_fields("requested used", _finite), "reason": _string},
    }.items()},
}
