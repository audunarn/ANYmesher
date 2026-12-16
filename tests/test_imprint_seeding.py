"""Automatic localization must preserve physical intersections and edge pins."""
import pytest
from anygeometry import GeometryModel, to_dict

from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality


def _offset_crossing():
    model = GeometryModel()
    deck = model.add_plate(model.add_points(
        ((0, 0, 0), (4, 0, 0), (4, 2, 0), (0, 2, 0))))
    web = model.add_plate(model.add_points(
        ((0, .1, -1), (4, .1, -1), (4, .1, 1), (0, .1, 1))))
    return model, deck, web


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("policy", ["quad-first", "all-quad"])
def test_local_spacing_preserves_all_intersection_stations(order, policy):
    model, deck, web = _offset_crossing()
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.5, order=order, element_policy=policy)
    mesh = result.mesh
    assert not mesh.tris and not result.connectivity.issues
    assert to_dict(model) == before
    report = mesh.hybrid_diagnostics["imprint_sizing"]
    assert report["mapped_elements_before"] > len(mesh.quads) == report["mapped_elements_after"]
    assert verify_mesh_quality(mesh).ok
    deck_nodes, web_nodes = [
        {n for e in mesh.elements_of_face[f] for n in mesh.quads[e]} for f in (deck, web)]
    joint = {n for n in deck_nodes | web_nodes
             if abs(mesh.nodes[n][1] - .1) < 1.e-10 and abs(mesh.nodes[n][2]) < 1.e-10}
    assert joint == deck_nodes & web_nodes
    assert len(joint) >= (17 if order == "quadratic" else 9)


def test_cancellation_preserves_original_model():
    model, _, _ = _offset_crossing()
    before = to_dict(model)
    stop = RuntimeError("stop at compatibility")

    def cancel(phase):
        if phase == "imprint seed compatibility":
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(model, target_size=.5, element_policy="quad-first",
                                    cancellation_check=cancel)
    assert caught.value is stop
    assert to_dict(model) == before


def test_edge_pins_and_reversed_selection_agree():
    model, deck, web = _offset_crossing()
    edge = model.faces[deck].loop[0].edge
    results = []
    for faces in ((deck, web), (web, deck)):
        mesh = generate_hybrid_mesh_result(
            model, face_ids=faces, target_size=.5, order="quadratic",
            element_policy="quad-first", overrides={edge: 17}).mesh
        assert len(mesh.nodes_of_edge[edge]) == 35
        results.append({e: len(chain) for e, chain in mesh.nodes_of_edge.items()})
    assert results[0] == results[1]


def test_graded_request_retains_field_owned_seeding():
    from anymesher.refinement import Refinement

    model, _, _ = _offset_crossing()
    mesh = generate_hybrid_mesh_result(
        model, target_size=.5, element_policy="quad-first",
        refinements=[Refinement(size=.2, radius=.4, center=(2., .1, 0.))]).mesh
    assert "imprint_sizing" not in mesh.hybrid_diagnostics


def test_infeasible_optional_sizing_keeps_baseline_and_callback_identity():
    from anymesher._imprint_seeding import localize_imprint_seeds
    from anymesher._stage_cancellation import stage_scope
    from anymesher.seeding import solve_seeding, SeedingConflict

    model, deck, web = _offset_crossing()
    baseline = solve_seeding(model, target_size=.5)
    original = baseline.divisions.copy()
    stop = SeedingConflict("stop during local solve")

    def refuse(**kwargs):
        kwargs["cancellation_check"]("during solve")
        raise SeedingConflict("optional candidate refused")

    @stage_scope
    def attempt(check):
        return localize_imprint_seeds(model, [deck, web], baseline, refuse,
                                     released=(), protected=(), cancellation_check=check)

    assert attempt(None) == (baseline, None)

    def cancel(phase):
        if phase == "during solve":
            raise stop

    with pytest.raises(SeedingConflict) as caught:
        attempt(cancel)
    assert caught.value is stop
    assert baseline.divisions == original


def test_working_copy_policy_retains_authored_source_for_selection():
    model, deck, web = _offset_crossing()
    before = to_dict(model)
    mesh = generate_hybrid_mesh_result(
        model, target_size=.5, mutation_policy="working_copy", element_policy="quad-first",
        face_element_policies={web: "triangle-only"}).mesh
    assert to_dict(model) == before
    assert set(mesh.elements_of_face[web]) <= mesh.tris.keys()
    assert set(mesh.elements_of_face[deck]) <= mesh.quads.keys()


def test_legacy_working_copy_detects_mutation_before_restore():
    from anymesher.meshing_view import StaleMeshingViewError

    model, _, _ = _offset_crossing()
    added = []

    def mutate(phase):
        if phase == "structural preparation complete":
            added.append(model.add_point(20, 20, 20))

    with pytest.raises(StaleMeshingViewError):
        generate_hybrid_mesh_result(model, target_size=.5, mutation_policy="working_copy",
                                    cancellation_check=mutate)
    assert len(added) == 1 and tuple(model.vertex_position(added[0])) == (20., 20., 20.)


def test_face_corner_reports_match_final_family_ids():
    from anymesher.mesh import Mesh

    model, deck, web = _offset_crossing()
    mesh = generate_hybrid_mesh_result(
        model, target_size=.5, element_policy="quad-first", order="quadratic",
        face_element_policies={web: "triangle-only"}).mesh
    faces = mesh.hybrid_diagnostics["element_policy"]["faces"]
    for owner in (deck, web):
        for family, group in (("triangles", mesh.tris), ("quads", mesh.quads)):
            stats = faces[owner]["corner_quality"][family]
            rows = {e: group[e] for e in mesh.elements_of_face[owner] if e in group}
            if not rows:
                assert stats is None
                continue

            def report(elements):
                return verify_mesh_quality(Mesh(
                    nodes=mesh.nodes, tris=elements if family == "triangles" else {},
                    quads=elements if family == "quads" else {}))

            expected = report(rows)
            assert stats["max_aspect_ratio"] == pytest.approx(expected.max_aspect_ratio)
            assert stats["min_angle"] == pytest.approx(expected.min_angle)
            worst = stats["max_aspect_element"]
            sharp = stats["min_angle_element"]
            assert report({worst: rows[worst]}).max_aspect_ratio == pytest.approx(expected.max_aspect_ratio)
            assert report({sharp: rows[sharp]}).min_angle == pytest.approx(expected.min_angle)
            assert stats["above_aspect_limit"] == sum(
                report({e: row}).max_aspect_ratio > stats["aspect_limit"] for e, row in rows.items())
