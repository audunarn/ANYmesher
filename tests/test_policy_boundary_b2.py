"""Linear beam chains on curved structural shell assemblies."""
import pytest
import numpy as np

from anygeometry import to_dict
from anymesher import generate_hybrid_mesh_result, generate_automatic_mesh_result, MeshError
from anymesher._joint_coverage import require_boundary_beam_coverage
from anymesher.refinement import Refinement
from test_policy_boundary_b3 import _sector_model, _member, _model_face


@pytest.mark.parametrize("policy", ["all-quad", "quad-first", "triangle-only"])
def test_mixed_linear_members(policy):
    m, _ = _sector_model(False)
    members = {e: _member(m, e, reverse=True) for e in m.edges}
    before = to_dict(m)
    result = generate_hybrid_mesh_result(
        m, target_size=.5, element_policy=policy, face_element_policies={2: "triangle-only", 3: "all-quad"},
        refinements=[Refinement(size=.21, radius=.44, center=(1., 0., 1.))],
        beam_offsets={e: .08 for e in members})
    assert before == to_dict(m) and not result.connectivity.issues
    mesh = result.mesh
    require_boundary_beam_coverage(m, mesh, members, m.faces, quadratic=False)
    assert set(mesh.elements_of_face[2]) <= mesh.tris.keys()
    assert set(mesh.elements_of_face[3]) <= mesh.quads.keys()
    for edge, member in members.items():
        assert mesh.elements_of_member[member] == mesh.elements_of_edge[edge][::-1]
        assert mesh.nodes_of_member[member] == mesh.offset_nodes_of_edge[edge][::-1]
        for a, b in zip(mesh.nodes_of_edge[edge], mesh.offset_nodes_of_edge[edge], strict=True):
            assert np.linalg.norm(mesh.nodes[a]-mesh.nodes[b]) == pytest.approx(.08)


@pytest.mark.parametrize("family", ["cone", "coons", "ruled"])
def test_curved_linear_members(family):
    m, face, _ = _model_face(family)
    m.add_sheet([face])
    for edge in m.edges:
        _member(m, edge)
    result = generate_hybrid_mesh_result(
        m, target_size=.5, element_policy="all-quad", structural_preparation=False,
        overrides={edge: 4 for edge in m.edges})
    mesh = result.mesh
    assert not result.connectivity.issues and len(mesh.quads) == 16
    require_boundary_beam_coverage(m, mesh, m.edges, [face], quadratic=False)
    assert all(len(mesh.elements_of_edge[e]) == 4 for e in m.edges)


def test_linear_strict_and_stale():
    m, _ = _sector_model(False)
    options = dict(target_size=.5, beam_edges=list(m.edges), element_policy="all-quad",
                   certification_mode="strict")
    before = to_dict(m)
    result = generate_automatic_mesh_result(m, **options)
    assert result.status == "ready" and result.mesh.hybrid_diagnostics["certifiable"]
    assert before == to_dict(m)
    require_boundary_beam_coverage(m, result.mesh, m.edges, m.faces, quadratic=False)

    def mutate(stage):
        if stage == "quad-first:boundary-beam-validation":
            m.add_point(21., 12., 32.)

    with pytest.raises((MeshError, RuntimeError), match="changed|stale|revision"):
        generate_hybrid_mesh_result(m, **options, cancellation_check=mutate)
