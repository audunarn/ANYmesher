"""Automatic's last step: move a few points beside uneven neighbours, never past an ordinary limit."""
from copy import deepcopy

import numpy as np
import pytest

from anygeometry import GeometryModel, to_dict
from anygeometry.generators import cylinder
from anymesher import _growth_point_repair as growth
from anymesher import recovery
from anymesher.errors import MeshError, StructuredQualityRejected
from anymesher.hybrid import _structured_quality_report, generate_hybrid_mesh_result
from anymesher.mesh import Coupling, Mesh
from anymesher.recovery import MeshAutomationOptions, generate_automatic_mesh_result
from anymesher.serialize import mesh_to_dict
from anymesher.structured import StructuredMeshingOptions

OPTIONS = StructuredMeshingOptions()


def panel():
    """Six by three unit cells on one plate."""
    xs = np.arange(7.)
    geometry = GeometryModel()
    corners = geometry.add_points(((0., 0., 0.), (xs[-1], 0., 0.), (xs[-1], 3., 0.), (0., 3., 0.)))
    face = geometry.add_plate(corners)
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision, order="linear")
    node = lambda i, j: 1 + i + 7 * j
    for j in range(4):
        for i, x in enumerate(xs):
            mesh.nodes[node(i, j)] = np.array([x, float(j), 0.])
    element = 100
    for j in range(3):
        for i in range(6):
            mesh.quads[element] = (node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1))
            element += 1
    loops = {(0., None): [node(0, j) for j in range(4)], (xs[-1], None): [node(6, j) for j in range(4)],
             (None, 0.): [node(i, 0) for i in range(7)], (None, 3.): [node(i, 3) for i in range(7)]}
    for (edge, body), nodes in zip(sorted(geometry.edges.items()), (
            loops[None, 0.], loops[xs[-1], None], loops[None, 3.], loops[0., None])):
        mesh.nodes_of_edge[edge] = nodes
    mesh.elements_of_face = {face: list(mesh.quads)}
    return geometry, mesh, face


def uneven():
    """Four interior points out of place: two neighbours differ by 1.82, every shape passes."""
    geometry, mesh, face = panel()
    for node, step in {10: (0.39, -0.21), 16: (-0.24, 0.04), 17: (0.3, -0.23), 18: (-0.25, -0.4)}.items():
        mesh.nodes[node] = mesh.nodes[node] + [*step, 0.]
    return geometry, mesh, face


def repair(geometry, mesh, **kwargs):
    quality = _structured_quality_report(mesh, OPTIONS)
    assert not quality["accepted"] and not any(quality["violation_counts"].values())
    return growth.repair_growth_by_moving_points(geometry, mesh, quality, OPTIONS, **kwargs)


def test_uneven_neighbours_are_repaired_within_the_unchanged_limits():
    geometry, mesh, face = uneven()
    before, source = mesh_to_dict(mesh), to_dict(geometry)
    result, quality, record = repair(geometry, mesh)
    assert result is not None and quality["accepted"] and record["committed"]
    assert _structured_quality_report(result, OPTIONS)["accepted"]
    assert mesh_to_dict(mesh) == before and to_dict(geometry) == source
    # Connectivity, ownership and every boundary point are kept.
    assert result.quads == mesh.quads and result.tris == mesh.tris
    assert result.elements_of_face == mesh.elements_of_face and result.nodes_of_edge == mesh.nodes_of_edge
    held = {node for nodes in mesh.nodes_of_edge.values() for node in nodes}
    changed = {node for node in mesh.nodes if not np.array_equal(mesh.nodes[node], result.nodes[node])}
    assert changed == set(record["moved_node_ids"]) and changed and not changed & held
    assert all(result.nodes[node][2] == 0. for node in changed)
    assert record["largest_move"] == max(
        float(np.linalg.norm(result.nodes[n] - mesh.nodes[n])) for n in changed)


def test_the_repair_is_deterministic():
    first, second = repair(*uneven()[:2]), repair(*uneven()[:2])
    assert first[2] == second[2]
    assert {n: tuple(p) for n, p in first[0].nodes.items()} == {n: tuple(p) for n, p in second[0].nodes.items()}


@pytest.mark.parametrize("kind", ["beam", "coupling", "member", "junction", "mapped_grid", "other_surface"])
def test_points_with_another_meaning_never_move(kind):
    geometry, mesh, face = uneven()
    free = [node for node in mesh.nodes if node not in {n for ns in mesh.nodes_of_edge.values() for n in ns}]
    if kind == "beam":
        mesh.beams = {900 + i: pair for i, pair in enumerate(zip(free, free[1:]))}
    elif kind == "coupling":
        mesh.couplings = {900 + n: Coupling.node_to_node(beam_node=n, plate_node=n, eccentricity=(0., 0., 0.))
                          for n in free}
    elif kind == "member":
        mesh.nodes_of_member = {7: list(free)}
    elif kind == "junction":
        mesh.declared_plate_junction_edges = tuple(zip(free, free[1:]))
    elif kind == "mapped_grid":
        mesh.grid_of_face[face] = np.arange(1, 29).reshape(4, 7)
    else:
        mesh.elements_of_face = {face + 50: mesh.elements_of_face[face]}
    patch = growth._Patch(mesh, OPTIONS)
    assert not set(growth._movable(geometry, mesh, patch.incident)) & set(free)


def test_a_mesh_with_another_fault_is_not_touched():
    geometry, mesh, _face = uneven()
    quality = dict(_structured_quality_report(mesh, OPTIONS))
    for change in ({"violation_counts": {"minimum_angle": 1}}, {"accepted": True}, {"growth_violation_count": 0},
                   {"growth_violation_count": growth.MAXIMUM_PAIRS + 1}):
        assert not growth.growth_only(mesh, {**quality, **change})
    assert growth.growth_only(mesh, quality)
    quadratic = deepcopy(mesh)
    quadratic.order = "quadratic"
    assert not growth.growth_only(quadratic, quality)


def test_without_a_free_point_the_mesh_is_refused_as_before():
    geometry, mesh, _face = uneven()
    mesh.nodes_of_member = {7: list(mesh.nodes)}
    result, quality, record = repair(geometry, mesh)
    assert result is None and not quality["accepted"]
    assert not record["committed"] and record["moved_node_ids"] == []


def test_a_trial_that_folds_a_cell_is_turned_down():
    _geometry, mesh, _face = uneven()
    patch = growth._Patch(mesh, OPTIONS)
    assert patch.shapes_pass(patch.incident[11])
    patch.place(11, (0.5, 2.5, 0.))
    assert not patch.shapes_pass(patch.incident[11])


def test_cancellation_is_seen_between_pairs():
    def stop(phase):
        assert phase == "uneven neighbour repair"
        return True
    with pytest.raises(MeshError, match="cancelled"):
        repair(*uneven()[:2], cancellation_check=stop)


def test_points_on_a_cylinder_stay_on_it():
    geometry = cylinder(1.0, 4.0)
    surface = next(iter(geometry.faces.values())).surface
    start = surface.evaluate(0.3, 0.4)
    for first, second in ((0.02, 0.), (0., -0.03), (0.02, 0.02)):
        moved = growth._moved(surface, start, first, second)
        offset = moved - surface.origin
        radial = offset - (offset @ surface.axis) * surface.axis
        assert np.linalg.norm(radial) == pytest.approx(surface.radius, rel=1e-14)
        assert np.linalg.norm(moved - start) == pytest.approx(np.hypot(first, second), rel=1e-3)


def test_the_candidate_with_the_fewest_pairs_is_chosen(monkeypatch):
    monkeypatch.setattr(growth, "growth_only", lambda mesh, quality: quality["growth_violation_count"] > 0)
    q = lambda count: {"growth_violation_count": count}
    assert growth.best_stage((("a", 0, q(9)), ("b", 0, q(2)), ("c", 0, q(2)))) == "b"
    assert growth.best_stage((("a", 0, q(0)),)) is None


# --- Automatic -------------------------------------------------------------------------------------------------

def refused(stage="structured"):
    error = StructuredQualityRejected("uneven neighbours")
    error._growth_repair = stage
    return error


def scripted(monkeypatch, outcomes):
    calls = []

    def generate(geometry, **options):
        calls.append(options)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", generate)
    return calls


def plate():
    geometry = GeometryModel()
    geometry.add_plate(geometry.add_points(((0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (0., 1., 0.))))
    return geometry


def quality_refusal():
    error = MeshError("explicit mesh quality policy failed")
    error._requested_quality_rejection = True
    return error


@pytest.mark.parametrize("last", [StructuredQualityRejected("no native mesh"), quality_refusal()])
def test_automatic_asks_for_the_repair_only_after_every_method(monkeypatch, last):
    geometry = plate()
    made = generate_hybrid_mesh_result(plate(), target_size=0.5)
    calls = scripted(monkeypatch, [refused("fallback"), last, made])
    result = generate_automatic_mesh_result(geometry, target_size=0.5)
    assert result.status == "ready" and len(calls) == 3
    assert [call.get("_growth_repair") for call in calls] == [None, None, "fallback"]
    assert result.attempts[-1] == {"method": "auto", "status": "selected", "repair": "growth_points"}


def test_a_method_that_works_leaves_the_repair_unused(monkeypatch):
    made = generate_hybrid_mesh_result(plate(), target_size=0.5)
    calls = scripted(monkeypatch, [refused(), made])
    result = generate_automatic_mesh_result(plate(), target_size=0.5)
    assert result.status == "ready" and len(calls) == 2
    assert all("repair" not in attempt for attempt in result.attempts)


@pytest.mark.parametrize("last", [StructuredQualityRejected("no native mesh"), quality_refusal()])
@pytest.mark.parametrize("outcome", [StructuredQualityRejected("still uneven"), MeshError("bad after repair")])
def test_a_failed_repair_keeps_the_refusal_of_today(monkeypatch, last, outcome):
    first = refused()
    scripted(monkeypatch, [first, last, outcome])
    with pytest.raises(MeshError) as caught:
        generate_automatic_mesh_result(plate(), target_size=0.5)
    assert caught.value is (first if isinstance(last, StructuredQualityRejected) else last)


def test_strict_automatic_never_repairs(monkeypatch):
    calls = scripted(monkeypatch, [refused()])
    with pytest.raises(StructuredQualityRejected):
        generate_automatic_mesh_result(plate(), target_size=0.5, automation=MeshAutomationOptions(strict_method=True))
    assert len(calls) == 1


def test_cancelling_during_the_repair_is_reported_as_such(monkeypatch):
    from anymesher._stage_cancellation import _StageCancelled
    scripted(monkeypatch, [refused(), StructuredQualityRejected("no native mesh"), _StageCancelled("stopped")])
    with pytest.raises(_StageCancelled):
        generate_automatic_mesh_result(plate(), target_size=0.5)


# --- Whole meshes, with a tighter growth limit so that small plates need the repair ------------------------------

def ell():
    geometry = GeometryModel()
    geometry.add_plate(geometry.add_points(
        ((0., 0., 0.), (3., 0., 0.), (3., .7, 0.), (1.1, .7, 0.), (1.1, 3., 0.), (0., 3., 0.))))
    return geometry


def crossed():
    geometry = GeometryModel()
    geometry.add_plate(geometry.add_points(((0., 0., 0.), (3., 0., 0.), (2.4, 1.7, 0.), (.3, 2., 0.))))
    geometry.add_plate(geometry.add_points(((1., 0., 0.), (1.7, 1.2, 0.), (1.7, 1.2, 1.), (1., 0., 1.))))
    return geometry


@pytest.mark.parametrize("size, stage", [(0.25, "structured"), (0.4, "growth_limited")])
def test_a_refused_mesh_is_made_again_within_every_limit(size, stage):
    options = {"max_element_growth": 1.2}
    with pytest.raises(StructuredQualityRejected) as caught:
        generate_hybrid_mesh_result(ell(), target_size=size, structured_options=options)
    assert caught.value._growth_repair == stage
    result = generate_hybrid_mesh_result(ell(), target_size=size, structured_options=options, _growth_repair=stage)
    record = result.mesh.hybrid_diagnostics["growth_point_repair"]
    assert record["committed"] and record["candidate"] == stage and record["moved_node_ids"]
    assert _structured_quality_report(result.mesh, StructuredMeshingOptions.create(options))["accepted"]
    assert len(result.mesh.quads) > len(result.mesh.tris)


def test_a_repair_that_does_not_reach_the_limits_is_refused():
    options = {"max_element_growth": 1.3}
    with pytest.raises(StructuredQualityRejected, match="did not repair it"):
        generate_hybrid_mesh_result(crossed(), target_size=0.4, structured_options=options,
                                    _growth_repair="structured")


def test_automatic_keeps_the_mesh_of_another_method():
    result = generate_automatic_mesh_result(ell(), target_size=0.25, structured_options={"max_element_growth": 1.2})
    assert result.attempts[-1] == {"method": "native", "status": "selected"}
    assert "growth_point_repair" not in result.result.mesh.hybrid_diagnostics
