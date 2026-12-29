"""Analytic trims shared between shell cells and straight-sided beams."""
import numpy as np
import pytest

from anygeometry import to_dict
from anygeometry.exact_curves import EllipticArc
from anymesher import EntityRef, MeshError, generate_hybrid_mesh_result
from anymesher.meshing_view import GeometryMeshingView
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import size_override
from anymesher.serialize import mesh_from_dict, mesh_to_dict
from anymesher.structural_pipeline import StructuralMeshingPipeline
from test_oblique_strip import _oblique_shell
from test_policy_boundary_b3 import _member


@pytest.mark.parametrize("saddle", [False, True])
@pytest.mark.parametrize("independent", [False, True])
def test_cut_beam(saddle, independent):
    model, _ = _oblique_shell(saddle=saddle, closed=False)
    face = next(iter(model.faces))
    edge = model.faces[face].loop[2].edge
    member = _member(model, edge, reverse=True)
    before = to_dict(model)
    controls = [size_override(EntityRef("edge", edge), .105)] if independent else []
    result = generate_hybrid_mesh_result(
        model, target_size=.32, element_policy="all-quad", order="quadratic",
        refinements=controls,
    )
    assert before == to_dict(model)
    assert not result.connectivity.issues
    mesh = mesh_from_dict(mesh_to_dict(result.mesh))
    assert verify_mesh_quality(mesh).ok and mesh.quads and not mesh.tris
    axis = mesh.nodes_of_edge[edge]
    elements = mesh.elements_of_edge[edge]
    assert mesh.elements_of_member[member] == elements[::-1]
    assert edge in mesh.hybrid_diagnostics["curved_beam_b3"]["edges"]
    from _renumbering import check_renumbering
    check_renumbering(mesh)
    mesh.hybrid_diagnostics.clear()
    stations = [mesh.beams[e][0] for e in elements] + [mesh.beams[elements[-1]][-1]]
    if independent:
        assert len(elements) == round(model.edge_length(edge)/.105)
        pipeline = StructuralMeshingPipeline(GeometryMeshingView(model), overlap_policy="connect_declared",
                                             mutation_policy="working_copy")
        recovered = pipeline._independent_axis(mesh, edge)
        assert [node for t, node in recovered[::2]] == stations
        params = np.array([t for t, node in recovered])
        np.testing.assert_allclose(params[1::2], .5*(params[:-1:2]+params[2::2]), atol=1.e-10, rtol=0.)
        np.testing.assert_allclose([mesh.nodes[n] for n in stations], model.sample_edge(edge, params[::2]),
                                   atol=1.e-10, rtol=0.)
    else:
        assert stations == list(axis[::2])
    ties = {v.beam_node: v for v in mesh.couplings.values()}
    for i, e in enumerate(elements):
        a, mid, b = mesh.beams[e]
        assert (a, b) == tuple(stations[i:i+2])
        assert mid not in axis
        np.testing.assert_allclose(mesh.nodes[mid], .5*(mesh.nodes[a]+mesh.nodes[b]), atol=1.e-12, rtol=0.)
        if not independent:
            assert ties[mid].plate_nodes == (axis[2*i+1],)
    for node in set(mesh.nodes_of_member[member])-set(axis):
        tie = ties[node]
        assert set(tie.plate_nodes) <= set(axis)
        foot = sum(mesh.nodes[n]*w for n, w in zip(tie.plate_nodes, tie.weights, strict=True))
        np.testing.assert_allclose(foot+tie.eccentricity, mesh.nodes[node], atol=1.e-12, rtol=0.)


@pytest.mark.parametrize("independent", [False, True])
def test_spline_window_member(independent):
    from test_surface_ring_grid import window

    model, face, _ = window("ruled")
    edge = model.faces[face].holes[0][0].edge
    member = _member(model, edge, reverse=True)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.115, order="quadratic", element_policy="all-quad",
        structural_preparation=False,
        refinements=[size_override(EntityRef("edge", edge), .037)] if independent else [],
    )
    mesh = result.mesh
    assert to_dict(model) == before and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.elements_of_member[member] == mesh.elements_of_edge[edge][::-1]
    assert mesh.hybrid_diagnostics["curved_beam_b3"]["shell_midsides"] == "source_curve"
    if independent:
        assert len(mesh.elements_of_edge[edge]) == round(model.edge_length(edge)/.037)
    shell = mesh.nodes_of_edge[edge]
    ties = {v.beam_node: v for v in mesh.couplings.values()}
    for i, e in enumerate(mesh.elements_of_edge[edge]):
        a, mid, b = mesh.beams[e]
        np.testing.assert_allclose(mesh.nodes[mid], .5*(mesh.nodes[a]+mesh.nodes[b]), atol=1.e-12, rtol=0.)
        assert mid not in shell and set(ties[mid].plate_nodes) <= set(shell)
        if not independent:
            assert (a, b) == (shell[2*i], shell[2*i+2])
            assert ties[mid].plate_nodes == (shell[2*i+1],)


def test_periodic_cut_members():
    model, lines = _oblique_shell()
    before = to_dict(model)
    rim = [e for e, edge in model.edges.items() if isinstance(edge.curve, EllipticArc)
           and model.sample_edge(e, [.5])[0][2] > 1.]
    assert len(rim) == 8
    result = generate_hybrid_mesh_result(
        model, target_size=.32, element_policy="all-quad", order="quadratic",
        beam_edges=[*rim, lines[0]], face_element_policies={2: "triangle-only", 5: "quad-first"},
        refinements=[size_override(EntityRef("edge", rim[0]), .12)],
    )
    mesh = result.mesh
    assert not result.connectivity.issues and to_dict(model) == before
    assert verify_mesh_quality(mesh).ok
    assert set(mesh.elements_of_face[2]) <= mesh.tris.keys()
    assert len(mesh.elements_of_edge[rim[0]]) == round(model.edge_length(rim[0])/.12)
    ties = {c.beam_node: c for c in mesh.couplings.values()}
    for index, edge in enumerate(rim):
        beam = mesh.elements_of_edge[edge]
        previous = mesh.elements_of_edge[rim[index-1]]
        assert mesh.beams[previous[-1]][-1] == mesh.beams[beam[0]][0]
        for e in beam:
            a, m, b = mesh.beams[e]
            assert m not in mesh.nodes_of_edge[edge]
            assert set(ties[m].plate_nodes) <= set(mesh.nodes_of_edge[edge])
            np.testing.assert_allclose(mesh.nodes[m], .5*(mesh.nodes[a]+mesh.nodes[b]), atol=1.e-12, rtol=0.)



def test_reject_displaced_source_midside(monkeypatch):
    import anymesher._boundary_b3 as builder

    model, _ = _oblique_shell(closed=False)
    face = next(iter(model.faces))
    edge = model.faces[face].loop[2].edge
    before = to_dict(model)
    original = builder.build_boundary_beams

    def change(model, mesh, *args, **kwargs):
        # Leave the node on its exact source and inside its own interval.
        # The source half-parameter still has to be verified.
        chain = mesh.nodes_of_edge[edge]
        end = model.closest_edge_point(edge, mesh.nodes[chain[2]])[1]
        mesh.nodes[chain[1]] = model.sample_edge(edge, [.4*end])[0]
        original(model, mesh, *args, **kwargs)

    monkeypatch.setattr(builder, "build_boundary_beams", change)
    with pytest.raises(MeshError, match="inconsistent quadratic source stations"):
        generate_hybrid_mesh_result(model, target_size=.32, element_policy="all-quad",
                                    order="quadratic", beam_edges=[edge])
    assert before == to_dict(model)


def test_reject_inconsistent_incident_vertex(monkeypatch):
    from dataclasses import replace
    import anymesher.hybrid as hybrid
    from test_curved_native_qualification import _model_face

    model, face, _ = _model_face("cylinder")
    model.add_sheet((face,))
    before = to_dict(model)
    original = hybrid.build_planar_quad_seed

    def corrupt(*args, **kwargs):
        sources, rows = kwargs["_rim_projections"]
        records = dict(sources)
        key = next(k for k in records if k.kind == "vertex")
        records[key] = replace(records[key], position=(8., 9., 10.))
        kwargs["_rim_projections"] = records, rows
        return original(*args, **kwargs)

    monkeypatch.setattr(hybrid, "build_planar_quad_seed", corrupt)
    with pytest.raises(MeshError, match="inconsistent source positions"):
        generate_hybrid_mesh_result(model, target_size=.3, element_policy="all-quad",
                                    order="quadratic")
    assert before == to_dict(model)
