"""An independent check that a published mesh can be given other numbers without losing a record."""
from copy import deepcopy
import re

import numpy as np

from anymesher.regional_update import remap_mesh_ids

# Where the records name the published mesh. Everything else must come back unchanged, above all the
# quality of refused candidates, whose numbers can coincide with those of the published mesh.
_ELEMENTS = re.compile(r"""(
    (structural_preparation\.structured_layout\.quality|hybrid_diagnostics\.structured_quality)
        (\.accepted_fallback|\.pre_s3_fallback)?\.(poor_element_ids\[\]|growth_violation_pairs\[\]\[[01]\])
  | hybrid_diagnostics\.(alignment_candidate_repaired\.accepted_quality
                        |alignment_candidate_rejected\.accepted_baseline_quality
                        |growth_limited_native_candidate\.accepted_quality
                        |planar_growth_fan_repair\.final_quality)
        \.(poor_element_ids\[\]|growth_violation_pairs\[\]\[[01]\])
  | hybrid_diagnostics\.planar_growth_fan_repair\.replaced_quads\.\{\d+\}(\[\d+\])?
  | hybrid_diagnostics\.element_policy\.faces\.\{\d+\}\.corner_quality\.\w+\.(max_aspect|min_angle)_element
  | hybrid_diagnostics\.strict_shell_quality\.poor_element_ids\[\]
  | hybrid_diagnostics\.automation\.attempts\[\]\.problem_element_ids\[\]
)""", re.X)
_NODES = re.compile(r"""hybrid_diagnostics\.(
    (junction_growth_repair|alignment_candidate_repaired\.repair)\.(moved_node_ids\[\]|junction_node_pairs\[\]\[[01]\])
  | growth_point_repair\.moved_node_ids\[\]
  | planar_growth_fan_repair\.new_node_ids\[\]
  | (triangulation_backend_by_face\.)?\{\d+\}\..*\.shared_nodes\[\]\.node_id
)""", re.X)


_ORDERED = ("poor_element_ids", "problem_element_ids", "moved_node_ids", "junction_node_pairs")


# Points moved in place keep the numbers of the mesh; a mesh made again does not.
_REPAIRED = "hybrid_diagnostics.alignment_candidate_repaired"


def _compare(old, new, path, nodes, elements, seen):
    if path == _REPAIRED and old["reason"] == "declared_junction_growth_transition":
        accepted = path + ".accepted_quality"
        _compare(old["initial_quality"], new["initial_quality"], accepted, nodes, elements, seen)
        old, new = ({k: v for k, v in record.items() if k != "initial_quality"} for record in (old, new))
    if path == "hybrid_diagnostics.automation.attempts[]" and old["status"] == "rejected":
        assert old == new  # it speaks of its own mesh, not of the published one
        return
    if path == "hybrid_diagnostics.automation.attempts[]" and old["status"] == "inspection_only":
        old = {**old, "numbering": "published"}  # older records gain this when they are renumbered
    if isinstance(old, dict):
        keys = {key: key for key in old}
        if path.endswith("replaced_quads"):
            keys = {key: type(key)(elements[int(key)]) for key in old}
            seen.update(f"{path}.{{0}}" for _ in old)
        assert set(new) == set(keys.values()), path
        for key, made in keys.items():
            name = f"{{{key}}}" if isinstance(key, int) or str(key).isdigit() else key
            _compare(old[key], new[made], f"{path}.{name}", nodes, elements, seen)
    elif path.endswith(_ORDERED):
        # Written in increasing order, whatever the numbers are.
        pairs = path.endswith("pairs")
        item = path + ("[][0]" if pairs else "[]")
        label = nodes if _NODES.fullmatch(item) else elements if _ELEMENTS.fullmatch(item) else None
        if label is None:
            assert new == old, path
            return
        assert new == (sorted(sorted(label[node] for node in pair) for pair in old) if pairs
                       else sorted(label[number] for number in old)), path
        seen.update([item] if old else [])
    elif isinstance(old, (list, tuple)):
        assert len(old) == len(new), path
        # The items of a pair have different meanings, so their place counts.
        pair = path.endswith("[]") or path.endswith("}")
        for index, (first, second) in enumerate(zip(old, new)):
            _compare(first, second, f"{path}[{index if pair else ''}]", nodes, elements, seen)
    else:
        label = nodes if _NODES.fullmatch(path) else elements if _ELEMENTS.fullmatch(path) else None
        if label is not None:
            seen.add(path)
        assert new == (old if label is None else label[old]), f"{path}: {old!r} became {new!r}"


def _compare_records(mesh, made, nodes, elements):
    seen = set()
    for name in ("structural_preparation", "hybrid_diagnostics"):
        old, new = dict(getattr(mesh, name) or {}), dict(getattr(made, name) or {})
        for own_test in ("qualified_s3", "quad_first", "quad_quality_repair", "q5", "high_order_geometry",
                         "quadratic_promotion", "validation"):
            old.pop(own_test, None), new.pop(own_test, None)
        _compare(old, new, name, nodes, elements, seen)
    return seen


def _scattered(number):
    return number % 3, -number  # out of order even among two or three numbers


def check_renumbering(mesh):
    """Renumber ``mesh`` far away from its numbers and back; return the paths that named the mesh."""
    old_nodes, old_elements = sorted(mesh.nodes), sorted((*mesh.quads, *mesh.tris, *mesh.beams, *mesh.couplings))
    nodes = {node: 1_000_000 + 7 * index for index, node in enumerate(old_nodes)}
    elements = {element: 3_000_000 + 3 * index for index, element in enumerate(old_elements)}
    before = deepcopy((mesh.structural_preparation, mesh.hybrid_diagnostics))
    made = remap_mesh_ids(mesh, nodes, elements)
    assert (mesh.structural_preparation, mesh.hybrid_diagnostics) == before
    seen = _compare_records(mesh, made, nodes, elements)
    for node, number in nodes.items():
        assert np.array_equal(mesh.nodes[node], made.nodes[number])
    # A generator may count from 0, a permanent number may not: go back to the numbers plus one.
    # Pass numbers in another order on the way, so nothing can lean on the order of the old ones.
    turned_nodes = dict(zip(nodes.values(), sorted(range(5_000_000, 5_000_000 + len(nodes)), key=_scattered)))
    turned_elements = dict(zip(elements.values(), sorted(range(7_000_000, 7_000_000 + len(elements)), key=_scattered)))
    turned = remap_mesh_ids(made, turned_nodes, turned_elements)
    _compare_records(made, turned, turned_nodes, turned_elements)
    back = remap_mesh_ids(turned, {turned_nodes[v]: k + 1 for k, v in nodes.items()},
                          {turned_elements[v]: k + 1 for k, v in elements.items()})
    direct = remap_mesh_ids(mesh, {k: k + 1 for k in nodes}, {k: k + 1 for k in elements})
    assert back.hybrid_diagnostics == direct.hybrid_diagnostics
    assert back.structural_preparation == direct.structural_preparation
    assert back.quads == direct.quads and back.tris == direct.tris
    return seen
