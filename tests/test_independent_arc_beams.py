"""Independent stations on circular members of a curved shell."""
import numpy as np
import pytest
from anygeometry import to_dict
from anymesher import EntityRef, generate_hybrid_mesh_result
from anymesher.meshing_view import GeometryMeshingView
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import size_override
from anymesher.serialize import mesh_from_dict, mesh_to_dict
from anymesher.structural_pipeline import StructuralMeshingPipeline
from test_curved_native_qualification import _model_face
from test_policy_boundary_b3 import _member


def _arc_case(order="quadratic", offset=None, size=.27):
    model, face, _ = _model_face("cone")
    model.add_sheet((face,))
    edge = model.faces[face].loop[0].edge
    member = _member(model, edge, reverse=True)
    options = dict(
        target_size=.5, order=order, element_policy="all-quad",
        beam_offsets={} if offset is None else {edge: offset},
        refinements=[size_override(EntityRef("edge", edge), size)],
    )
    return model, member, edge, options


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("offset,size", [(None, .27), ((.03, .02, .06), .8)])
def test_arc_stations(order, offset, size):
    model, member, edge, options = _arc_case(order, offset, size)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(model, **options)
    assert before == to_dict(model)
    assert not result.connectivity.issues and verify_mesh_quality(result.mesh).ok
    mesh = mesh_from_dict(mesh_to_dict(result.mesh))
    mesh.hybrid_diagnostics.clear()
    count = round(model.edge_length(edge)/size)
    elements = mesh.elements_of_edge[edge]
    assert len(elements) == count
    assert mesh.elements_of_member[member] == elements[::-1]
    stride = 2 if order == "quadratic" else 1
    chain = [mesh.beams[e][0] for e in elements] + [mesh.beams[elements[-1]][-1]]
    expected = model.sample_edge(edge, np.linspace(0., 1., count+1))
    if offset:
        expected += offset
    np.testing.assert_allclose([mesh.nodes[n] for n in chain], expected, atol=1.e-12, rtol=0.)
    if stride == 2:
        for e in elements:
            a, m, b = mesh.beams[e]
            assert m not in mesh.nodes_of_edge[edge]
            np.testing.assert_allclose(mesh.nodes[m], .5*(mesh.nodes[a]+mesh.nodes[b]), atol=1.e-12, rtol=0.)
    pipeline = StructuralMeshingPipeline(GeometryMeshingView(model), overlap_policy="connect_declared",
                                         mutation_policy="working_copy")
    axis = pipeline._independent_axis(mesh, edge)
    ids = [n for e in elements for n in mesh.beams[e][:-1]] + [chain[-1]]
    assert [node for t, node in axis] == ids
    np.testing.assert_allclose([t for t, node in axis], np.linspace(0., 1., len(ids)), atol=1.e-12, rtol=0.)
    ties = {c.beam_node: c for c in mesh.couplings.values()}
    for node in set(ids)-set(mesh.nodes_of_edge[edge]):
        c = ties[node]
        assert set(c.plate_nodes) <= set(mesh.nodes_of_edge[edge])
        projected = sum(w*mesh.nodes[n] for n, w in zip(c.plate_nodes, c.weights, strict=True))
        np.testing.assert_allclose(projected+c.eccentricity, mesh.nodes[node], atol=1.e-12, rtol=0.)


def test_strict_arc_with_normal_offset():
    from anymesher import generate_automatic_mesh_result

    model, face, _ = _model_face("cone")
    model.add_sheet((face,))
    edge = model.faces[face].loop[0].edge
    before = to_dict(model)
    result = generate_automatic_mesh_result(
        model, certification_mode="strict", target_size=.5, order="quadratic",
        element_policy="all-quad", beam_edges=[edge], beam_offsets={edge: .08},
        refinements=[size_override(EntityRef("edge", edge), .27)],
    )
    assert result.status == "ready"
    mesh = result.mesh
    assert mesh.hybrid_diagnostics["certifiable"]
    assert to_dict(model) == before
    assert len(mesh.elements_of_edge[edge]) == round(model.edge_length(edge)/.27)
    for e in mesh.elements_of_edge[edge]:
        a, m, b = mesh.beams[e]
        np.testing.assert_allclose(mesh.nodes[m], .5*(mesh.nodes[a]+mesh.nodes[b]), atol=1.e-12, rtol=0.)


def test_strict_refuses_unverified_arc_attachment():
    from anymesher import generate_automatic_mesh_result, MeshError

    model, _, _, options = _arc_case(offset=.08)
    before = to_dict(model)
    assert any(i.classification == "unverified_attachment" for i in model.strict_audit().issues)
    with pytest.raises(MeshError, match="strict geometry certification"):
        generate_automatic_mesh_result(model, certification_mode="strict", **options)
    assert to_dict(model) == before


def test_declared_reversed_arc_station():
    from anygeometry.structural import AttachmentKind, AttachmentTargetKind, ParameterRange

    model, member, edge, options = _arc_case(size=.8)
    model.add_attachment(
        member, AttachmentKind.MEMBER_ON_FACE_BOUNDARY, AttachmentTargetKind.EDGE,
        edge, ParameterRange.point(.37), (ParameterRange.point(.63),),
    )
    before = to_dict(model)
    result = generate_hybrid_mesh_result(model, structural_preparation=False, **options)
    assert not result.connectivity.issues
    assert before == to_dict(model)
    mesh = result.mesh
    assert len(mesh.elements_of_edge[edge]) == 5
    pipeline = StructuralMeshingPipeline(GeometryMeshingView(model), overlap_policy="connect_declared",
                                         mutation_policy="working_copy")
    node = pipeline._member_node(mesh, member, .37)
    assert node in {mesh.beams[e][0] for e in mesh.elements_of_edge[edge]}
    np.testing.assert_allclose(mesh.nodes[node], model.sample_edge(edge, [.63])[0], atol=1.e-12, rtol=0.)


def test_shared_arc_on_two_supports():
    from anymesher._joint_coverage import require_joint_coverage
    from test_trimmed_reducer import _transition

    model, reducer, pipe, seam = _transition(False)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.32, order="quadratic", element_policy="all-quad",
        face_element_policies={pipe: "triangle-only"}, beam_edges=[seam],
        refinements=[size_override(EntityRef("edge", seam), .18)],
    )
    mesh = result.mesh
    assert to_dict(model) == before and not result.connectivity.issues
    assert verify_mesh_quality(mesh).ok
    assert set(mesh.elements_of_face[pipe]) <= mesh.tris.keys()
    assert set(mesh.elements_of_face[reducer]) <= mesh.quads.keys()
    assert len(mesh.elements_of_edge[seam]) == round(model.edge_length(seam)/.18)
    require_joint_coverage(model, mesh, [seam], [pipe, reducer], exact=True)


@pytest.mark.parametrize("damage", ["weights", "chord"])
def test_refuse_corruption(monkeypatch, damage):
    from dataclasses import replace
    from anymesher import MeshError
    import anymesher._joint_coverage as coverage

    model, _, edge, options = _arc_case()
    original = coverage.require_boundary_beam_coverage

    def corrupt(geometry, mesh, *args, **kwargs):
        mid = mesh.beams[mesh.elements_of_edge[edge][0]][1]
        key, c = next((k, v) for k, v in mesh.couplings.items() if v.beam_node == mid)
        if damage == "weights":
            mesh.couplings[key] = replace(c, weights=(.25, .5, .25))
        else:
            delta = np.array([.01, 0., 0.])
            mesh.nodes[mid] += delta
            mesh.couplings[key] = replace(c, eccentricity=tuple(c.eccentricity+delta))
        original(geometry, mesh, *args, **kwargs)

    monkeypatch.setattr(coverage, "require_boundary_beam_coverage", corrupt)
    with pytest.raises(MeshError, match="invalid station coverage|not straight-sided"):
        generate_hybrid_mesh_result(model, **options)


def test_cancel_arc_chord():
    model, _, _, options = _arc_case()
    before = to_dict(model)

    def cancel(stage):
        if stage.startswith("independent beams:") and " chord " in stage:
            raise RuntimeError("cancel arc")

    with pytest.raises(RuntimeError, match="cancel arc"):
        generate_hybrid_mesh_result(model, cancellation_check=cancel, **options)
    assert before == to_dict(model)


def test_graded_arc_reconstructs_only_canonical_master_sides():
    from dataclasses import replace
    from anymesher import MeshError
    from anymesher.refinement import Refinement

    model, _, edge, options = _arc_case(offset=.04, size=.12)
    options["refinements"].append(Refinement(size=.17, radius=.36, center=(2., 0., 0.)))
    result = generate_hybrid_mesh_result(model, **options)
    assert not result.connectivity.issues and verify_mesh_quality(result.mesh).ok
    mesh = mesh_from_dict(mesh_to_dict(result.mesh))
    mesh.hybrid_diagnostics.clear()
    params = [model.closest_edge_point(edge, mesh.nodes[n])[1] for n in mesh.nodes_of_edge[edge]]
    assert np.ptp(np.diff(params)) > .01
    pipeline = StructuralMeshingPipeline(GeometryMeshingView(model), overlap_policy="connect_declared",
                                         mutation_policy="working_copy")
    axis = pipeline._independent_axis(mesh, edge)
    count = round(model.edge_length(edge)/.12)
    np.testing.assert_allclose([t for t, node in axis], np.linspace(0., 1., 2*count+1),
                               atol=1.e-12, rtol=0.)
    # Preserve the actual coupling displacement, but change the interpolation
    # to span separate shell sides. A coordinate check alone would miss it.
    key, record = next((k, c) for k, c in mesh.couplings.items() if len(c.weights) == 3)
    masters = (record.plate_nodes[0], record.plate_nodes[1], mesh.nodes_of_edge[edge][-1])
    if masters == record.plate_nodes:
        masters = (mesh.nodes_of_edge[edge][0], *record.plate_nodes[1:])
    foot = sum(w*mesh.nodes[n] for n, w in zip(masters, record.weights, strict=True))
    mesh.couplings[key] = replace(record, plate_nodes=masters,
                                  eccentricity=tuple(mesh.nodes[record.beam_node]-foot))
    with pytest.raises(MeshError, match="independent arc"):
        pipeline._independent_axis(mesh, edge)


@pytest.mark.parametrize("size", [.15, .12, .09])
def test_strong_grading_limits_long_sides_without_overrefining_short_sides(size):
    from anymesher.refinement import Refinement

    model, _, edge, options = _arc_case(order="linear", size=.12)
    options["refinements"].append(Refinement(size=size, radius=.36, center=(2., 0., 0.)))
    before = to_dict(model)
    stages = set()
    result = generate_hybrid_mesh_result(model, cancellation_check=stages.add, **options)
    mesh = result.mesh
    assert to_dict(model) == before and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert "quad-first:surface-quality-refinement" in stages
    assert len(mesh.elements_of_edge[edge]) == round(model.edge_length(edge)/.12)
    params = [model.closest_edge_point(edge, mesh.nodes[n])[1] for n in mesh.nodes_of_edge[edge]]
    spans = np.diff(params)*model.edge_length(edge)
    assert min(spans) <= size and max(spans) > 1.5*min(spans)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("size", [None, .45])
@pytest.mark.parametrize("station", [.37, .5])
def test_matching_count_still_requires_member_corner(order, size, station):
    from anygeometry.structural import AttachmentKind, AttachmentTargetKind, ParameterRange

    model, member, edge, options = _arc_case(order=order, size=size or .45)
    if size is None:
        options.pop("refinements")
    options["structural_preparation"] = False
    original = generate_hybrid_mesh_result(model, **options).mesh
    chain = original.nodes_of_edge[edge]
    corners = chain[::2] if original.is_quadratic else chain
    assert len(corners) == 8
    model.add_attachment(
        member, AttachmentKind.MEMBER_ON_FACE_BOUNDARY, AttachmentTargetKind.EDGE,
        edge, ParameterRange.point(station), (ParameterRange.point(1.-station),),
    )
    before = to_dict(model)
    result = generate_hybrid_mesh_result(model, **options)
    assert before == to_dict(model)
    assert not result.connectivity.issues
    mesh = result.mesh
    assert mesh.nodes_of_edge[edge] == chain
    elements = mesh.elements_of_edge[edge]
    actual = [mesh.beams[e][0] for e in elements] + [mesh.beams[elements[-1]][-1]]
    assert len(actual) == len(corners) + 1
    pipeline = StructuralMeshingPipeline(GeometryMeshingView(model), overlap_policy="connect_declared",
                                         mutation_policy="working_copy")
    node = pipeline._member_node(mesh, member, station)
    assert node in actual
    assert [n for n in actual if n != node] == list(corners)
    np.testing.assert_allclose(mesh.nodes[node], model.sample_edge(edge, [1.-station])[0],
                               atol=1.e-12, rtol=0.)
