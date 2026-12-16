"""End-to-end B3 connectivity on shared quadratic shell boundaries."""
from copy import deepcopy

import numpy as np
import pytest

from anygeometry import to_dict
from anygeometry.curves import Arc
from anygeometry.structural import AttachmentKind, AttachmentTargetKind, ParameterRange
from anymesher import MeshError, generate_hybrid_mesh_result
from anymesher._joint_coverage import require_quadratic_beam_coverage
from anymesher.refinement import Refinement
from anymesher.serialize import mesh_from_dict, mesh_to_dict
from test_curved_native_qualification import _model_face
from test_cylindrical_atlas_binding import _sector_model


def _member(model, edge, *, reverse=False, attach=True):
    member = model.add_member([edge], part_id=next(iter(model.parts), None))
    if reverse:
        model.reverse_member(member)
    if attach:
        model.add_attachment(
            member, AttachmentKind.MEMBER_ON_FACE_BOUNDARY, AttachmentTargetKind.EDGE, edge,
            ParameterRange(0., 1.), (ParameterRange(0., 1.),))
    return member


def _assert_chain(model, mesh, edge):
    axis = mesh.nodes_of_edge[edge]
    actual = mesh.offset_nodes_of_edge.get(edge, axis)
    assert len(axis) == len(actual) == 2*len(mesh.elements_of_edge[edge])+1
    for face in model.faces_using_edge(edge):
        incident = set()
        for element in mesh.elements_of_face[face]:
            corners = mesh.corners_of(element)
            mids = mesh.shells[element][len(corners):]
            for i, start in enumerate(corners):
                incident.add((start, mids[i], corners[(i+1) % len(corners)]))
        for i in range(0, len(axis)-1, 2):
            side = tuple(axis[i:i+3])
            assert (side in incident) != (side[::-1] in incident)
    ties = {record.beam_node: record for record in mesh.couplings.values()}
    for i, element in enumerate(mesh.elements_of_edge[edge]):
        start, middle, end = mesh.beams[element]
        assert (start, middle, end) == tuple(actual[2*i:2*i+3])
        np.testing.assert_allclose(mesh.nodes[middle], .5*(mesh.nodes[start]+mesh.nodes[end]),
                                   rtol=0., atol=1.e-12)
        if isinstance(model.edges[edge].curve, Arc):
            assert middle != axis[2*i+1]
            assert model.closest_edge_point(edge, mesh.nodes[axis[2*i+1]])[2] < 1.e-10
    for master, node in zip(axis, actual):
        if node != master:
            assert ties[node].plate_nodes == (master,) and ties[node].weights == (1.,)
            np.testing.assert_allclose(ties[node].eccentricity, mesh.nodes[node]-mesh.nodes[master],
                                       rtol=0., atol=1.e-12)


@pytest.mark.parametrize("scenario", ["reversed", "mixed", "graded", "offset", "triangle-only"])
def test_periodic_beam_network(scenario):
    model, _ = _sector_model(False)
    edges = tuple(model.edges)
    members = {e: _member(model, e, reverse=scenario == "reversed") for e in edges}
    before = to_dict(model)
    options = dict(target_size=.5, order="quadratic", element_policy="all-quad")
    if scenario == "mixed":
        options["face_element_policies"] = {2:"triangle-only", 3:"quad-first"}
    if scenario == "graded":
        options["refinements"] = [Refinement(size=.2, radius=.35, center=(1,0,1))]
    if scenario == "offset":
        options["beam_offsets"] = {e: .1 for e in edges}
    if scenario == "triangle-only":
        options["element_policy"] = scenario
    result = generate_hybrid_mesh_result(model, **options)
    assert before == to_dict(model)
    assert not result.connectivity.issues
    assert result.structural_preparation is not None
    mesh = result.mesh
    assert set(mesh.beams) == {e for edge in edges for e in mesh.elements_of_edge[edge]}
    assert bool(mesh.tris) == (scenario in ("mixed", "triangle-only"))
    assert bool(mesh.quads) == (scenario != "triangle-only")
    assert all(mesh.activity[e] == 1. for e in mesh.beams)
    for edge, member in members.items():
        _assert_chain(model, mesh, edge)
        elements = mesh.elements_of_edge[edge]
        assert mesh.elements_of_member[member] == (
            elements[::-1] if scenario == "reversed" else elements)
        if scenario == "offset":
            axis = mesh.nodes_of_edge[edge]
            beam = mesh.offset_nodes_of_edge[edge]
            for a, b in zip(axis[::2], beam[::2]):
                assert np.linalg.norm(mesh.nodes[a]-mesh.nodes[b]) == pytest.approx(.1)
    restored = mesh_from_dict(mesh_to_dict(mesh))
    require_quadratic_beam_coverage(model, restored, edges, model.faces)


@pytest.mark.parametrize("family", ["cone", "coons", "ruled"])
def test_curved_owner_with_predeclared_beams(family):
    model, face, _ = _model_face(family)
    model.add_sheet([face])
    for edge in model.edges:
        _member(model, edge)
    result = generate_hybrid_mesh_result(
        model, target_size=.5, order="quadratic", element_policy="all-quad",
        structural_preparation=False, overrides={edge:4 for edge in model.edges})
    assert not result.mesh.tris and len(result.mesh.quads) == 16
    for edge in model.edges:
        _assert_chain(model, result.mesh, edge)


def _cone(attach=True):
    model, face, _ = _model_face("cone")
    model.add_sheet([face])
    edge = next(e for e in model.edges if isinstance(model.edges[e].curve, Arc))
    _member(model, edge, attach=attach)
    options = dict(target_size=.5, order="quadratic", element_policy="all-quad",
                   overrides={e:4 for e in model.edges})
    return model, edge, options


def test_chord_midpoint_needs_source_or_prepared_attachment():
    model, edge, options = _cone(attach=False)
    before = to_dict(model)
    with pytest.raises(MeshError, match="declared boundary attachment"):
        generate_hybrid_mesh_result(model, structural_preparation=False, **options)
    result = generate_hybrid_mesh_result(model, **options)
    assert not model.attachments and before == to_dict(model)
    assert len(result.mesh.couplings) == len(result.mesh.elements_of_edge[edge])
    assert any(a.kind == "attachment-coupling" for a in result.connectivity.actions)
    _assert_chain(model, result.mesh, edge)


def test_damage_detected_after_assembly():
    model, edge, options = _cone()
    mesh = generate_hybrid_mesh_result(model, **options).mesh
    for problem, message in (("count", "incomplete B3"), ("middle", "straight-sided"),
                             ("tie", "attachment"), ("shell", "shell sides"),
                             ("order", "connectivity")):
        damaged = deepcopy(mesh)
        if problem == "count":
            damaged.elements_of_edge[edge].pop()
        if problem == "middle":
            damaged.nodes[mesh.offset_nodes_of_edge[edge][1]] += [.1, 0., 0.]
        if problem == "tie":
            damaged.couplings.clear()
        if problem == "shell":
            damaged.elements_of_face[next(iter(model.faces))].clear()
        if problem == "order":
            damaged.elements_of_edge[edge].reverse()
        with pytest.raises(MeshError, match=message):
            require_quadratic_beam_coverage(model, damaged, [edge], model.faces)


@pytest.mark.parametrize("phase", ["boundary-beam-generation", "quadratic-boundary-beam-validation"])
def test_cancel_boundary_assembly(phase):
    model, _, options = _cone()
    before = to_dict(model)
    stop = RuntimeError("stop boundary assembly")

    def cancel(stage):
        if stage == "quad-first:" + phase:
            raise stop

    with pytest.raises(RuntimeError) as exc:
        generate_hybrid_mesh_result(model, cancellation_check=cancel, **options)
    assert exc.value is stop
    assert before == to_dict(model)


def test_automatic_strict_uses_prepared_attachment_and_current_source():
    from anymesher import generate_automatic_mesh_result

    model, _ = _sector_model(False)
    edge = next(e for e in model.edges if isinstance(model.edges[e].curve, Arc))
    before = to_dict(model)
    result = generate_automatic_mesh_result(
        model, target_size=.5, beam_edges=iter([edge]), order="quadratic",
        element_policy="all-quad", certification_mode="strict")
    assert result.status == "ready"
    assert result.mesh.hybrid_diagnostics["certifiable"]
    assert to_dict(model) == before and not model.members
    _assert_chain(model, result.mesh, edge)


def test_source_change_during_final_station_check_blocks_publication():
    model, _, options = _cone()

    def mutate(stage):
        if stage == "quad-first:quadratic-boundary-beam-validation":
            model.add_point(14., 15., 16.)

    with pytest.raises((MeshError, RuntimeError), match="changed|stale|revision"):
        generate_hybrid_mesh_result(model, cancellation_check=mutate, **options)
