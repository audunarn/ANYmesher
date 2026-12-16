"""Face sizes on a mixed material assembly must reach the actual source cells."""

from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import to_dict
from anymesher import EntityRef, generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import size_override
from anymesher.material_source_transfer import _validated_curvilinear_reference_uv
from test_material_plate_assembly import folded_assembly
from test_qf_nurbs_s2_route import request


@pytest.mark.parametrize("beam", [False, True])
@pytest.mark.parametrize("coarse", [False, True])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_material_face_targets(beam, coarse, order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    stride = 2 if order == "quadratic" else 1
    m, patch, plate, web, seam = folded_assembly()
    before = to_dict(m)
    h = .26 if coarse else .125
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.18, geometry_approximation_error=.04, element_policy="all-quad",
        beam_edges=[seam] if beam else [],
        refinements=[size_override(EntityRef("face", plate), h),
                     size_override(EntityRef("face", patch), h)],
    ))
    mesh = result.mesh
    assert to_dict(m) == before and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    for face in (plate, web, patch):
        assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    assert len(mesh.nodes_of_edge[seam])-1 == stride*(6 if coarse else 8)
    assert all(len(body) == 4*stride for body in mesh.quads.values())
    assert len(mesh.elements_of_face[patch]) == (16 if coarse else 81)
    for face in (plate, web):
        assert set(mesh.nodes_of_edge[seam]) <= {
            n for e in mesh.elements_of_face[face] for n in mesh.quads[e]
        }
    # The common seam is finer than a coarse plate. Its corner grading
    # can require an additional transverse interval.
    assert len(mesh.elements_of_face[plate]) in ((24, 30) if coarse else (64,))
    assert len(mesh.elements_of_face[web]) == (36 if coarse else 48)
    if beam:
        spans = mesh.elements_of_edge[seam]
        assert len(spans) == 6
        nodes = [n for e in spans for n in mesh.beams[e][:-1]] + [mesh.beams[spans[-1]][-1]]
        expected = m.sample_edge(seam, np.linspace(0., 1., stride*6+1))
        np.testing.assert_allclose([mesh.nodes[n] for n in nodes], expected, atol=1.e-12, rtol=0.)
        ties = {c.beam_node: c for c in mesh.couplings.values()}
        independent = set(nodes)-set(mesh.nodes_of_edge[seam])
        assert bool(independent) == (not coarse)
        for node in independent:
            tie = ties[node]
            assert set(tie.plate_nodes) <= set(mesh.nodes_of_edge[seam])
            projected = sum(w*mesh.nodes[n] for n, w in zip(tie.plate_nodes, tie.weights, strict=True))
            np.testing.assert_allclose(projected, mesh.nodes[node], atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_independent_rational_beam(order):
    from nurbs_patch_fixtures import patch_model
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, face = patch_model("quarter_cone_rational")
    edge = m.faces[face].loop[0].edge
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.6, geometry_approximation_error=.04,
        beam_edges=[edge], element_policy="all-quad", certification_mode="strict",
        refinements=[size_override(EntityRef("face", face), .28)],
    ))
    mesh = result.mesh
    assert before == to_dict(m) and result.certifiable and not result.connectivity.issues
    assert verify_mesh_quality(mesh).ok and not mesh.tris
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    spans = mesh.elements_of_edge[edge]
    assert len(spans) == round(m.edge_length(edge)/.6)
    stride = 2 if order == "quadratic" else 1
    assert len(mesh.nodes_of_edge[edge]) > stride*len(spans)+1
    ties = {c.beam_node: c for c in mesh.couplings.values()}
    for e in spans:
        body = mesh.beams[e]
        if stride == 2:
            a, mid, b = body
            np.testing.assert_allclose(mesh.nodes[mid], .5*(mesh.nodes[a]+mesh.nodes[b]),
                                       rtol=0., atol=1.e-12)
        for n in set(body)-set(mesh.nodes_of_edge[edge]):
            tie = ties[n]
            assert set(tie.plate_nodes) <= set(mesh.nodes_of_edge[edge])
            foot = sum(w*mesh.nodes[k] for k, w in zip(tie.plate_nodes, tie.weights, strict=True))
            np.testing.assert_allclose(foot+tie.eccentricity, mesh.nodes[n], rtol=0., atol=1.e-12)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_material_beam_override_leaves_shell_intact(order):
    from nurbs_patch_fixtures import patch_model
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    model, face = patch_model("quarter_cone_rational")
    edge = model.faces[face].loop[0].edge
    before = to_dict(model)
    options = request(target_size=.6, order=order, beam_edges=[edge],
                      geometry_approximation_error=.04, element_policy="all-quad",
                      certification_mode="strict")
    default = generate_hybrid_mesh_result(model, **options).mesh
    size = .17
    result = generate_hybrid_mesh_result(model, **options, refinements=[
        size_override(EntityRef("edge", edge), size)])
    mesh = result.mesh
    assert result.certifiable and not result.connectivity.issues and before == to_dict(model)
    assert mesh.quads == default.quads and mesh.nodes_of_edge == default.nodes_of_edge
    for node in {n for cell in mesh.quads.values() for n in cell}:
        np.testing.assert_array_equal(mesh.nodes[node], default.nodes[node])
    assert len(mesh.elements_of_edge[edge]) == round(model.edge_length(edge)/size)
    assert len(mesh.elements_of_edge[edge]) > len(default.elements_of_edge[edge])
    assert set(_validated_curvilinear_reference_uv(model, mesh)) == set(mesh.shells)
    assert verify_mesh_quality(mesh).ok


def test_material_size_contract_is_scoped():
    from anymesher._tensor_contract import request_refusal

    face = size_override(EntityRef("face", 1), .14)
    edge = size_override(EntityRef("edge", 1), .11)
    assert "refinements" in request_refusal({"refinements": [face]}, None, None)
    assert request_refusal({"refinements": [face]}, None, None, spatial_cut_grid=True) is None
    assert "refinements" in request_refusal({"refinements": [face, edge]}, None, None,
                                            spatial_cut_grid=True)


@pytest.mark.parametrize("cancel", [False, True])
def test_material_beam_plan_failure(monkeypatch, cancel):
    from anymesher import MeshError, _independent_beams
    from nurbs_patch_fixtures import patch_model

    m, face = patch_model("warp_0.1")
    edge = m.faces[face].loop[0].edge
    before = to_dict(m)
    stop = MeshError("cancel independent stations")
    original = _independent_beams.apply_independent_beams

    def check(stage):
        if cancel and stage == "independent beams: start":
            raise stop

    def damage(geometry, mesh, *args, **kwargs):
        changed = original(geometry, mesh, *args, **kwargs)
        assert edge in changed
        mesh.elements_of_edge[edge].pop()
        return changed

    monkeypatch.setattr(_independent_beams, "apply_independent_beams", damage)
    with pytest.raises(MeshError, match="cancel independent stations" if cancel else
                       "invalid station coverage") as caught:
        generate_hybrid_mesh_result(m, **request(
            target_size=.3, element_policy="all-quad", beam_edges=[edge],
            refinements=[size_override(EntityRef("edge", edge), .11)],
            cancellation_check=check))
    assert before == to_dict(m)
    if cancel:
        assert caught.value is stop
