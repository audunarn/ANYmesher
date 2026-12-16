"""Shell sizing stays local to each face. Only the joint stations are shared."""
import pytest
from anygeometry import to_dict
from anymesher import EntityRef, generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher._joint_coverage import require_joint_coverage
from anymesher.refinement import size_override
from test_trimmed_reducer import _transition
from test_curved_native_qualification import _model_face


@pytest.mark.parametrize("size", [.2, .48])
@pytest.mark.parametrize("policy", ["all-quad", "triangle-only"])
def test_reducer_size(size, policy):
    model, reducer, pipe, seam = _transition(False)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.32, order="quadratic", element_policy="all-quad",
        face_element_policies={pipe: policy},
        refinements=[size_override(EntityRef("face", reducer), size)],
    )
    mesh = result.mesh
    assert before == to_dict(model)
    assert verify_mesh_quality(mesh).ok
    require_joint_coverage(model, mesh, [seam], [reducer, pipe], exact=True)
    assert set(mesh.elements_of_face[reducer]) <= mesh.quads.keys()
    expected = mesh.quads if policy == "all-quad" else mesh.tris
    assert set(mesh.elements_of_face[pipe]) <= expected.keys()
    for owner in (reducer, pipe):
        nodes = {n for e in mesh.elements_of_face[owner] for n in mesh.shells[e]}
        assert set(mesh.nodes_of_edge[seam]) <= nodes
    # These generator directions are independent across the circular seam.
    for owner, h in ((reducer, size), (pipe, .32)):
        edge = model.faces[owner].loop[1].edge
        count = (len(mesh.nodes_of_edge[edge])-1)//2
        assert model.edge_length(edge)/h - .01 <= count <= model.edge_length(edge)/h + 1.01


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_independent_beam_preserves_shell(order):
    model, face, _ = _model_face("cone")
    model.add_sheet((face,))
    beam = model.faces[face].loop[1].edge
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.32, order=order, element_policy="all-quad",
        beam_edges=[beam], refinements=[size_override(EntityRef("edge", beam), .14)],
    )
    mesh = result.mesh
    assert before == to_dict(model)
    assert verify_mesh_quality(mesh).ok and not result.connectivity.issues
    assert mesh.quads and not mesh.tris
    assert len(mesh.elements_of_edge[beam]) == round(model.edge_length(beam)/.14)
    assert len(mesh.nodes_of_edge[beam]) == 1 + (2 if order == "quadratic" else 1)*10


@pytest.mark.parametrize("opening", [False, True])
def test_periodic_sizing(opening):
    from test_cylindrical_atlas_binding import _sector_model
    from test_policy_boundary_b3 import _member

    model, _ = _sector_model(opening)
    face = 3
    beam = model.faces[face].loop[1].edge
    member = _member(model, beam, reverse=True)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.35, order="quadratic", element_policy="all-quad",
        face_element_policies={4: "triangle-only", 5: "quad-first"},
        beam_offsets={beam: (.05, .02, 0.)},
        refinements=[size_override(EntityRef("face", face), .18),
                     size_override(EntityRef("edge", beam), .25)],
    )
    mesh = result.mesh
    assert before == to_dict(model)
    assert verify_mesh_quality(mesh).ok and not result.connectivity.issues
    assert len(mesh.elements_of_edge[beam]) == 8
    assert mesh.elements_of_member[member] == mesh.elements_of_edge[beam][::-1]
    assert len(mesh.nodes_of_edge[beam]) >= 25
    assert set(mesh.elements_of_face[4]) <= mesh.tris.keys()
    for owner in set(model.faces) - {4}:
        assert set(mesh.elements_of_face[owner]) <= mesh.quads.keys()
    require_joint_coverage(model, mesh, model.edges, model.faces, exact=True)
    assert len(mesh.nodes_of_edge[model.faces[face].loop[0].edge]) > len(
        mesh.nodes_of_edge[model.faces[6].loop[0].edge])


def _sized_beam():
    model, face, _ = _model_face("cone")
    model.add_sheet((face,))
    edge = model.faces[face].loop[1].edge
    options = dict(target_size=.5, order="quadratic", element_policy="all-quad",
                   beam_edges=[edge], refinements=[size_override(EntityRef("edge", edge), .23)])
    return model, edge, options


def test_strict_sized_beam():
    from anymesher import generate_automatic_mesh_result

    model, beam, options = _sized_beam()
    before = to_dict(model)
    result = generate_automatic_mesh_result(model, certification_mode="strict", **options)
    assert result.status == "ready"
    assert result.mesh.hybrid_diagnostics["certifiable"]
    assert len(result.mesh.elements_of_edge[beam]) == round(model.edge_length(beam)/.23)
    assert before == to_dict(model)


def test_reject_damaged_interpolation(monkeypatch):
    from dataclasses import replace
    from anymesher import MeshError
    import anymesher._joint_coverage as coverage

    model, edge, options = _sized_beam()
    before = to_dict(model)
    validate = coverage.require_boundary_beam_coverage

    def damage(geometry, mesh, *args, **kwargs):
        assert edge in kwargs["independent_stations"]
        key, record = next((k, r) for k, r in mesh.couplings.items() if len(r.weights) == 3)
        mesh.couplings[key] = replace(record, weights=(.25, .5, .25))
        validate(geometry, mesh, *args, **kwargs)

    monkeypatch.setattr(coverage, "require_boundary_beam_coverage", damage)
    with pytest.raises(MeshError, match="invalid station coverage"):
        generate_hybrid_mesh_result(model, **options)
    assert before == to_dict(model)


def test_cancel_independent_beam():
    model, _, options = _sized_beam()
    before = to_dict(model)

    def cancel(stage):
        if stage.startswith("independent beams: edge"):
            raise RuntimeError("stop independent beam")

    with pytest.raises(RuntimeError, match="stop independent beam"):
        generate_hybrid_mesh_result(model, cancellation_check=cancel, **options)
    assert before == to_dict(model)


def test_independent_line_and_shell_spaced_arc():
    from test_policy_boundary_b3 import _assert_chain

    model, beam, options = _sized_beam()
    arc = next(iter(model.faces.values())).loop[0].edge
    options["beam_edges"].append(arc)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(model, **options)
    mesh = result.mesh
    assert not result.connectivity.issues and to_dict(model) == before
    assert len(mesh.elements_of_edge[beam]) == round(model.edge_length(beam)/.23)
    _assert_chain(model, mesh, arc)
