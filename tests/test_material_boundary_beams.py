"""Material beams must consume the final owner-issued shell chains."""
from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import to_dict
from anymesher import MeshError, generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from nurbs_patch_fixtures import patch_model
from test_qf_nurbs_s2_route import request


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_material_beam(order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, face = patch_model("warp_0.5")
    edges = [use.edge for use in m.faces[face].loop]
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        target_size=.6, element_policy="all-quad", geometry_approximation_error=.04,
        order=order, beam_edges=edges, certification_mode="strict"))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues and result.certifiable
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    step = 2 if order == "quadratic" else 1
    for edge in edges:
        chain = mesh.nodes_of_edge[edge]
        assert len(chain) == step*len(mesh.elements_of_edge[edge])+1
        for i, e in enumerate(mesh.elements_of_edge[edge]):
            assert mesh.beams[e] == tuple(chain[i*step:i*step+step+1])
            if step == 2:
                a, mid, b = (mesh.nodes[n] for n in mesh.beams[e])
                assert np.allclose(mid, (a+b)*.5, atol=1.e-14, rtol=0.)
    assert set(mesh.beams).isdisjoint(mesh.shells)


@pytest.mark.skipif(find_spec("anygeometry._quadratic_source_cells") is None,
                    reason="geometry provider lacks quadratic source cells")
@pytest.mark.parametrize("offset", [None, (.03, .04, .05)])
def test_material_curved_beam(offset):
    m, face = patch_model("quarter_cone_rational")
    edge = m.faces[face].loop[0].edge
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        target_size=.6, element_policy="all-quad", geometry_approximation_error=.04,
        order="quadratic", beam_edges=[edge], beam_offsets={edge: offset} if offset else None,
        certification_mode="strict"))
    mesh = result.mesh
    assert before == to_dict(m) and result.certifiable and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.hybrid_diagnostics["boundary_beam_edges"] == [edge]
    assert mesh.hybrid_diagnostics["curved_beam_b3"]["shell_midsides"] == "source_material"
    chain, shell = mesh.offset_nodes_of_edge[edge], mesh.nodes_of_edge[edge]
    assert len(chain) == len(shell) == 2*len(mesh.elements_of_edge[edge])+1
    ties = {c.beam_node: c for c in mesh.couplings.values()}
    assert set(ties) == set(chain).difference(shell)
    for i, (node, master) in enumerate(zip(chain, shell, strict=True)):
        if i%2 or offset:
            c = ties[node]
            assert c.plate_nodes == (master,) and c.weights == (1.,)
            assert np.array_equal(c.eccentricity, mesh.nodes[node]-mesh.nodes[master])
        else:
            assert node == master
        if i%2:
            assert np.array_equal(mesh.nodes[node], .5*(mesh.nodes[chain[i-1]]+mesh.nodes[chain[i+1]]))
            assert np.linalg.norm(mesh.nodes[node]-mesh.nodes[master]) > 1.e-5


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_material_reversed_member(order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    from anygeometry import OrientedEdge

    m, face = patch_model("warp_0.1")
    edge = m.faces[face].loop[0].edge
    member = m.add_member((OrientedEdge(edge, False),), part_id=next(iter(m.parts)))
    before = to_dict(m)
    result = generate_hybrid_mesh_result(
        m, target_size=.3, native_backend="python", geometry_approximation_error=.04,
        order=order, member_ids=[member], element_policy="all-quad", certification_mode="strict",
        structural_preparation=False)
    mesh = result.mesh
    assert before == to_dict(m) and result.certifiable and not result.connectivity.issues
    assert mesh.beams and mesh.quads and not mesh.tris
    assert mesh.nodes_of_member[member] == list(reversed(mesh.nodes_of_edge[edge]))
    assert mesh.elements_of_member[member] == list(reversed(mesh.elements_of_edge[edge]))


@pytest.mark.parametrize("stage", [
    "quad-first:boundary-beam-generation", "quad-first:boundary-beam-validation"])
def test_cancel_boundary_assembly(stage):
    m, face = patch_model("warp_0.1")
    before = to_dict(m)
    stop = RuntimeError("cancel material beam")

    def cancel(name):
        if name == stage:
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, **request(
            target_size=.3, element_policy="all-quad", cancellation_check=cancel,
            beam_edges=[m.faces[face].loop[0].edge]))
    assert caught.value is stop and before == to_dict(m)


def test_midpoint_alone_does_not_prove_a_straight_beam():
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
    from anymesher._boundary_b3 import _affine_source
    from fractions import Fraction
    from nurbs_patch_fixtures import K1

    knots = (0., 0., .25, .5, .75, 1., 1.)
    controls = tuple(((i/4., 0., z), (i/4., 1., z))
                     for i, z in enumerate((0., .125, 0., -.125, 0.)))
    surface = NurbsSurface(1, 1, knots, K1, controls)
    edge = CurveOnSurface(surface, NurbsCurve(1, K1, ((0., 0.), (1., 0.))))
    assert edge.exact_point(Fraction(1, 2)) == (Fraction(1, 2), 0, 0)
    assert not _affine_source(edge, None)


@pytest.mark.parametrize("preparation", [None, False], ids=["automatic", "disabled"])
def test_member_preparation_respects_owner_audit(preparation):
    from anygeometry import OrientedEdge
    from anymesher.hybrid import prepare_structural_closure

    m, face = patch_model("warp_0.1")
    edge = m.faces[face].loop[0].edge
    member = m.add_member((OrientedEdge(edge, False),), part_id=next(iter(m.parts)))
    before = to_dict(m)
    prepared, _ = prepare_structural_closure(
        m, face_ids=[face], beam_edges=[edge], options=preparation)
    audit = prepared.strict_audit()
    issues = audit.issues
    options = dict(target_size=.3, native_backend="python", geometry_approximation_error=.04,
                   order="linear", member_ids=[member], element_policy="all-quad",
                   certification_mode="strict", structural_preparation=preparation)
    if issues:
        with pytest.raises(MeshError) as caught:
            generate_hybrid_mesh_result(m, **options)
        assert str(caught.value) == f"strict geometry certification found {len(issues)} issue(s)"
        assert preparation is None
        for issue in issues:
            if issue.code.value == "attachment_inconsistent":
                assert issue.classification == "boundary"
                assert {("member", member), ("face", face), ("edge", edge)} <= {
                    (entity.kind, entity.id) for entity in issue.entities}
            else:
                assert issue.code.value == "unclassified_candidate"
    else:
        assert audit.certifiable
        assert generate_hybrid_mesh_result(m, **options).certifiable
    assert before == to_dict(m)


@pytest.mark.skipif(find_spec("anygeometry._quadratic_source_cells") is None,
                    reason="geometry provider lacks quadratic source cells")
def test_graded_opening_boundary_b3():
    from anymesher.refinement import Refinement
    from test_material_holes import holes_model, _check_coverage

    boxes = [(.25, .25, .5, .5)]
    m, f = holes_model(boxes)
    edges = [use.edge for use in m.faces[f].holes[0]]
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order="quadratic", target_size=.18, element_policy="all-quad", beam_edges=edges,
        geometry_approximation_error=.04, refinements=[
            Refinement(size=.1, radius=.24, center=(0., 0., 0.))]))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    _check_coverage(m, f, mesh, boxes, "quadratic")
    for edge in edges:
        chain = mesh.nodes_of_edge[edge]
        assert [mesh.beams[e] for e in mesh.elements_of_edge[edge]] == [
            tuple(chain[i:i+3]) for i in range(0, len(chain)-1, 2)]
    assert not mesh.couplings


def test_missing_station_cannot_publish(monkeypatch):
    from anymesher import _boundary_b3

    m, f = patch_model("warp_0.1")
    edge = m.faces[f].loop[0].edge
    original = _boundary_b3.build_boundary_beams
    before = to_dict(m)

    def remove_beam(geometry, mesh, *args, **kw):
        original(geometry, mesh, *args, **kw)
        mesh.elements_of_edge[edge].pop()

    monkeypatch.setattr(_boundary_b3, "build_boundary_beams", remove_beam)
    with pytest.raises(MeshError, match="incomplete B2 coverage"):
        generate_hybrid_mesh_result(m, **request(
            target_size=.3, element_policy="all-quad", beam_edges=[edge]))
    assert before == to_dict(m)
