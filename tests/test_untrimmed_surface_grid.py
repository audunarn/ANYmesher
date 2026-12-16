"""Untrimmed surface grids across constant and variable sizing fields."""
import pytest
from anygeometry import to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement
from test_curved_native_qualification import _model_face, _support_residual
from test_policy_boundary_b3 import _assert_chain, _member
from test_trimmed_reducer import _transition


@pytest.mark.parametrize("policy", ["all-quad", "triangle-only", "quad-first"])
def test_uniform_transition(policy):
    model, reducer, tube, seam = _transition(False)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.32, element_policy="all-quad", order="quadratic",
        beam_edges=[seam], face_element_policies={tube: policy},
    )
    mesh = result.mesh
    assert to_dict(model) == before
    assert verify_mesh_quality(mesh).ok and not result.connectivity.issues
    assert set(mesh.elements_of_face[reducer]) <= mesh.quads.keys()
    expected = mesh.tris if policy == "triangle-only" else mesh.quads
    assert set(mesh.elements_of_face[tube]) <= expected.keys()
    _assert_chain(model, mesh, seam)


@pytest.mark.parametrize("kind", ["ruled", "coons"])
@pytest.mark.parametrize("graded", [False, True])
def test_warped_sheet(kind, graded):
    model, face, surface = _model_face(kind)
    model.add_sheet((face,))
    before = to_dict(model)
    zones = [Refinement(size=.09, radius=.32, center=tuple(surface.evaluate(.2, .5)))]
    stages = set()
    mesh = generate_hybrid_mesh_result(
        model, target_size=.23, element_policy="all-quad", order="quadratic",
        refinements=zones if graded else [], cancellation_check=stages.add,
    ).mesh
    assert to_dict(model) == before
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert _support_residual(mesh, surface) < 1.e-9
    if not graded:
        assert "quad-first:surface-quality-refinement" in stages
    else:
        edge = model.faces[face].loop[0].edge
        x = [mesh.nodes[n][0] for n in mesh.nodes_of_edge[edge][::2]]
        spans = [abs(a-b) for a, b in zip(x, x[1:])]
        assert min(spans) < .75*max(spans)


def test_warp_refinement_cancellation():
    model, face, _ = _model_face("ruled")
    model.add_sheet((face,))
    before = to_dict(model)

    def cancel(stage):
        if stage == "quad-first:surface-quality-refinement":
            raise RuntimeError("stop grid refinement")

    with pytest.raises(RuntimeError, match="stop grid refinement"):
        generate_hybrid_mesh_result(
            model, target_size=.23, element_policy="all-quad", order="quadratic",
            cancellation_check=cancel,
        )
    assert to_dict(model) == before


@pytest.mark.parametrize("policy", ["triangle-only", "all-quad"])
def test_warp_refinement_reaches_adjacent_member(policy):
    import numpy as np
    from anygeometry import OrientedEdge, RuledSurface

    model, face, first = _model_face("coons")
    model.add_sheet((face,))
    seam = model.faces[face].loop[1].edge
    edge = model.edges[seam]
    a, b = first.evaluate(1., 0.), first.evaluate(1., 1.)
    c, d = np.array([3., 0., .05]), np.array([3., 1., .45])
    i, j = model.add_points([c, d])
    # Exchange the axes at the joint. Increasing U on the neighbour
    # follows the original patch's decreasing V direction.
    patch = RuledSurface(np.array([b, a]), np.array([d, c]))
    uses = (OrientedEdge(seam, False), OrientedEdge(model.add_line(edge.start, i), True),
            OrientedEdge(model.add_line(i, j), True), OrientedEdge(model.add_line(j, edge.end), True))
    other = model.add_face_from_loop(uses, surface=patch)
    model.add_sheet((other,))
    _member(model, seam)
    before = to_dict(model)
    stages = set()
    result = generate_hybrid_mesh_result(
        model, target_size=.23, element_policy="all-quad", order="quadratic",
        structural_preparation=False, face_element_policies={other: policy},
        cancellation_check=stages.add,
    )
    mesh = result.mesh
    assert before == to_dict(model)
    assert "quad-first:surface-quality-refinement" in stages
    assert verify_mesh_quality(mesh).ok and not result.connectivity.issues
    assert set(mesh.elements_of_face[face]) <= mesh.quads.keys()
    expected = mesh.tris if policy == "triangle-only" else mesh.quads
    assert set(mesh.elements_of_face[other]) <= expected.keys()
    for owner in (face, other):
        nodes = {n for e in mesh.elements_of_face[owner] for n in mesh.shells[e]}
        assert set(mesh.nodes_of_edge[seam]) <= nodes
    _assert_chain(model, mesh, seam)


def test_failed_neighbour_discards_whole_grid(monkeypatch):
    import anymesher.quad._surface_grid as grids

    model, _, _, _ = _transition(False)
    before = to_dict(model)
    original = grids.physical_quads_ok
    propose = grids.surface_grid
    pipe_checks = []

    def refuse_pipe(xyz):
        if xyz[..., 2].min() >= 3.:
            pipe_checks.append(len(xyz))
            return False
        return original(xyz)

    class ProposalObserved(Exception):
        pass

    def observe(*args, **kwargs):
        stations, layouts = propose(*args, **kwargs)
        assert not stations and not layouts
        raise ProposalObserved

    monkeypatch.setattr(grids, "physical_quads_ok", refuse_pipe)
    monkeypatch.setattr(grids, "surface_grid", observe)
    with pytest.raises(ProposalObserved):
        generate_hybrid_mesh_result(model, target_size=.32, element_policy="all-quad")
    assert len(pipe_checks) == 4
    assert to_dict(model) == before
