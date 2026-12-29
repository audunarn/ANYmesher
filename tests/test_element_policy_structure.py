"""Policy requests must retain the complete structural closure."""
import pytest
from anygeometry import GeometryModel, to_dict
from anymesher import generate_hybrid_mesh_result
from _renumbering import check_renumbering
from test_structural_preparation_hybrid import _crossing_faces


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("second_policy", ["triangle-only", "quad-first", "all-quad"])
def test_crossing_policies_follow_split_faces(order, second_policy):
    model, first, second = _crossing_faces()
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.5, element_policy="all-quad", order=order,
        face_element_policies={second: second_policy})
    assert to_dict(model) == before
    mesh = result.mesh
    assert result.structural_preparation.face_connections == 1
    assert set(mesh.elements_of_face[first]) <= mesh.quads.keys()
    if second_policy == "triangle-only":
        assert set(mesh.elements_of_face[second]) <= mesh.tris.keys()
    if second_policy == "all-quad":
        assert not mesh.tris
    a, b = [{node for eid in mesh.elements_of_face[face] for node in mesh.shells[eid]}
            for face in (first, second)]
    assert len(a & b) == (9 if mesh.is_quadratic else 5)
    assert not result.connectivity.issues
    assert any("corner_quality" in path for path in check_renumbering(mesh))


@pytest.mark.parametrize("policy", ["quad-first", "triangle-only", "all-quad"])
def test_declared_beam_crossing_is_connected(policy):
    model = GeometryModel()
    plate = model.add_plate(model.add_points([(-1,-1,0),(1,-1,0),(1,1,0),(-1,1,0)]))
    beam = model.add_line(*model.add_points([(0,0,-1),(0,0,1)]))
    result = generate_hybrid_mesh_result(model, target_size=.5, element_policy=policy,
                                         beam_edges=[beam])
    mesh = result.mesh
    endpoints = {n for e in mesh.elements_of_edge[beam] for n in mesh.beams[e]}
    corners = {n for e in mesh.elements_of_face[plate] for n in mesh.corners_of(e)}
    assert len(endpoints & corners) == 1
    assert not result.connectivity.issues


@pytest.mark.parametrize("policy", ["quad-first", "triangle-only", "all-quad"])
def test_beam_only_selection_keeps_member_closure(policy):
    model = GeometryModel()
    beams = [model.add_line(*model.add_points(pair)) for pair in (
        ((-1,0,0), (1,0,0)), ((0,-1,0), (0,1,0)))]
    result = generate_hybrid_mesh_result(model, target_size=.25, beam_edges=iter(beams),
                                         element_policy=policy)
    assert result.structural_preparation.member_connections == 1
    assert result.mesh.hybrid_diagnostics["element_policy"]["faces"] == {}
    nodes = [{n for e in result.mesh.elements_of_edge[b] for n in result.mesh.beams[e]}
             for b in beams]
    assert len(nodes[0] & nodes[1]) == 1


@pytest.mark.parametrize("policy", ["quad-first", "triangle-only", "all-quad"])
def test_eccentric_stiffener_preserves_couplings(policy):
    model = GeometryModel()
    face = model.add_plate(model.add_points([(0,0,0),(2,0,0),(2,1,0),(0,1,0)]))
    beam = model.add_line(*model.add_points([(0,.5,0),(2,.5,0)]))
    result = generate_hybrid_mesh_result(model, target_size=.25, beam_edges=[beam],
                                         beam_offsets={beam: .1}, element_policy=policy)
    mesh = result.mesh
    assert mesh.couplings and len(mesh.offset_nodes_of_edge[beam]) == len(mesh.nodes_of_edge[beam])
    assert not result.connectivity.issues
    record = mesh.hybrid_diagnostics["element_policy"]["faces"][face]
    assert record["requested"] == policy
    if policy == "all-quad":
        assert record["quads"] and not record["triangles"]


def test_explicit_front_controls_cannot_silently_bypass_connections():
    from anymesher import MeshError
    from anymesher.quad.options import QuadMeshingOptions
    model, *_ = _crossing_faces()
    before = to_dict(model)
    with pytest.raises(MeshError, match="structural connections"):
        generate_hybrid_mesh_result(model, target_size=.5, element_policy="quad-first",
                                    quad_options=QuadMeshingOptions())
    assert to_dict(model) == before


@pytest.mark.parametrize("owners", [(1,), (2,)])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_saved_contact_with_default_preparation(owners, order):
    import json
    from pathlib import Path
    from anygeometry import from_dict
    if not hasattr(GeometryModel, "interior_edges_for_face"):
        pytest.skip("geometry provider predates persistent interior joints")
    model = from_dict(json.loads(Path(__file__).with_name("r4_interior_joint.json").read_text()))
    before = to_dict(model)
    from anymesher import MeshError
    options = dict(target_size=.65, face_ids=owners, order=order, element_policy="quad-first",
                   face_element_policies={owners[0]: "triangle-only"})
    if owners == (1,) and order == "quadratic":
        # This shifted cylinder's projected trace cuts a registered boundary
        # segment. Publishing a T6 with an unrelated midside is forbidden.
        with pytest.raises(MeshError, match="lost a quadratic boundary segment"):
            generate_hybrid_mesh_result(model, **options)
        assert to_dict(model) == before
        return
    result = generate_hybrid_mesh_result(model, **options)
    assert to_dict(model) == before
    mesh = result.mesh
    assert set(mesh.elements_of_face[owners[0]]) <= mesh.tris.keys()
    for owner in owners:
        nodes = {n for e in mesh.elements_of_face[owner] for n in mesh.shells[e]}
        assert set(mesh.nodes_of_edge[9]) <= nodes


def test_saved_pair_never_silently_bypasses_preparation():
    import json
    from pathlib import Path
    from anygeometry import from_dict
    from anymesher import MeshError
    if not hasattr(GeometryModel, "interior_edges_for_face"):
        pytest.skip("geometry provider predates persistent interior joints")
    model = from_dict(json.loads(Path(__file__).with_name("r4_interior_joint.json").read_text()))
    before = to_dict(model)
    options = dict(element_policy="quad-first", target_size=.65,
                   face_element_policies={2: "triangle-only"})
    try:
        result = generate_hybrid_mesh_result(model, **options)
    except MeshError as exc:
        # The incoming provider can reject reapplying a saved interior junction.
        assert "no attachment qualified on sheet" in str(exc)
        assert to_dict(model) == before
        result = generate_hybrid_mesh_result(model, structural_preparation=False, **options)
    assert to_dict(model) == before
    mesh = result.mesh
    assert set(mesh.elements_of_face[2]) <= mesh.tris.keys()
    for owner in (1, 2):
        nodes = {n for e in mesh.elements_of_face[owner] for n in mesh.shells[e]}
        assert set(mesh.nodes_of_edge[9]) <= nodes


def test_automatic_preserves_mixed_crossing_and_reports_the_actual_route():
    from anymesher import generate_automatic_mesh_result
    model, a, b = _crossing_faces()
    result = generate_automatic_mesh_result(model, target_size=.5, element_policy="quad-first",
                                            face_element_policies={b: "triangle-only"})
    assert result.status == "ready"
    mesh = result.mesh
    records = mesh.hybrid_diagnostics["element_policy"]["faces"]
    assert records[a]["method"] == "mapped"
    assert records[b]["method"] == "native-triangles"
    assert mesh.automatic_intersections == 1
    assert records[a]["quads"] and records[b]["triangles"]


def test_cancel_during_whole_selection_preparation():
    model, *_ = _crossing_faces()
    before = to_dict(model)

    def cancel(stage):
        if "structural preparation" in stage:
            raise RuntimeError("stop structural preparation")

    with pytest.raises(RuntimeError, match="stop structural preparation"):
        generate_hybrid_mesh_result(model, target_size=.5, element_policy="quad-first",
                                    cancellation_check=cancel)
    assert to_dict(model) == before
