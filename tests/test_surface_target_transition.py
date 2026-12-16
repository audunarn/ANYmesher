"""Growth along shared seams with different face targets."""

import numpy as np
import pytest
from anygeometry import to_dict
from anymesher import EntityRef, generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import size_override
from test_trimmed_reducer import _transition


def _growth(mesh, seam):
    step = 2 if mesh.is_quadratic else 1
    chain = mesh.nodes_of_edge[seam][::step]
    pending = {tuple(sorted(pair)): [] for pair in zip(chain, chain[1:])}
    ratios = []
    sizes = {}
    for cell in mesh.quads.values():
        corners = cell[:4]
        xyz = np.asarray([mesh.nodes[n] for n in corners])
        size = np.linalg.norm(xyz-np.roll(xyz, 1, axis=0), axis=1).mean()
        for a, b in zip(corners, corners[1:]+corners[:1]):
            pair = tuple(sorted((a, b)))
            if pair in pending:
                pending[pair].append(size)
            if pair in sizes:
                other = sizes[pair]
                ratios.append(max(other, size)/min(other, size))
            sizes[pair] = size
    assert pending and all(len(v) == 2 for v in pending.values())
    return max(max(v)/min(v) for v in pending.values()), max(ratios)


@pytest.mark.parametrize("fine_pipe", [False, True])
@pytest.mark.parametrize("opening", [False, True])
def test_grade_reducer(fine_pipe, opening):
    model, reducer, pipe, seam = _transition(opening)
    before = to_dict(model)
    fine, coarse = (pipe, reducer) if fine_pipe else (reducer, pipe)
    result = generate_hybrid_mesh_result(
        model, target_size=.42, element_policy="all-quad", order="quadratic",
        beam_edges=[seam], refinements=[size_override(EntityRef("face", fine), .12)],
    )
    mesh = result.mesh
    assert before == to_dict(model) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    across, worst = _growth(mesh, seam)
    assert across <= 1.5
    assert worst <= 1.5
    assert mesh.elements_of_edge[seam]
    edge = model.faces[coarse].loop[1].edge
    xyz = np.asarray([mesh.nodes[n] for n in mesh.nodes_of_edge[edge][::2]])
    steps = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    assert steps.max() > .2


def _short_patch_chain(shear=0.):
    from anygeometry import OrientedEdge, RuledSurface
    from test_curved_native_qualification import _model_face

    model, fine, first = _model_face("coons")
    model.add_sheet((fine,))
    seam = model.faces[fine].loop[1].edge
    top, bottom = first.evaluate(1., 1.), first.evaluate(1., 0.)
    joints = []
    for x in (2.18, 3.6):
        edge = model.edges[seam]
        shift = (x-2.)*shear
        a = np.array([x, shift, .5*shift])
        b = a + np.array([0., 1., .5])
        i, j = model.add_points([a, b])
        next_seam = model.add_line(i, j)
        # The first U direction on the ruled patch follows decreasing
        # V on the Coons patch. The next joint lies one short patch away.
        surface = RuledSurface(np.array([top, bottom]), np.array([b, a]))
        uses = (OrientedEdge(seam, False), OrientedEdge(model.add_line(edge.start, i), True),
                OrientedEdge(next_seam, True), OrientedEdge(model.add_line(j, edge.end), True))
        face = model.add_face_from_loop(uses, surface=surface)
        model.add_sheet((face,))
        joints.append(seam)
        top, bottom, seam = b, a, next_seam
    return model, fine, joints, face


def test_transition_crosses_short_patch():
    model, fine, joints, last = _short_patch_chain()
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.38, element_policy="all-quad", order="linear",
        beam_edges=joints, structural_preparation=False,
        refinements=[size_override(EntityRef("face", fine), .10)],
    )
    mesh = result.mesh
    assert before == to_dict(model) and not result.connectivity.issues
    assert verify_mesh_quality(mesh).ok and not mesh.tris
    for seam in joints:
        assert mesh.elements_of_edge[seam]
        across, worst = _growth(mesh, seam)
        assert across <= 1.5
        assert worst <= 1.5
    side = model.faces[last].loop[1].edge
    xyz = np.asarray([mesh.nodes[n] for n in mesh.nodes_of_edge[side]])
    assert np.linalg.norm(np.diff(xyz, axis=0), axis=1).max() > .25


@pytest.mark.parametrize("policy", ["all-quad", "quad-first", "triangle-only"])
def test_skew_patch_joint(policy):
    model, fine, joints, last = _short_patch_chain(shear=.16)
    before = to_dict(model)
    stages = set()
    result = generate_hybrid_mesh_result(
        model, target_size=.38, element_policy="all-quad", order="quadratic",
        face_element_policies={last: policy}, cancellation_check=stages.add,
        beam_edges=joints, structural_preparation=False,
        refinements=[size_override(EntityRef("face", fine), .10)],
    )
    mesh = result.mesh
    assert before == to_dict(model) and not result.connectivity.issues
    assert "quad-first:surface-transition" in stages
    assert verify_mesh_quality(mesh).ok
    expected = mesh.tris if policy == "triangle-only" else mesh.quads
    assert set(mesh.elements_of_face[last]) <= expected.keys()
    for edge in joints:
        chain = mesh.nodes_of_edge[edge]
        assert mesh.elements_of_edge[edge]
        for face in model.faces_using_edge(edge):
            sides = set()
            for eid in mesh.elements_of_face[face]:
                nodes = mesh.shells[eid]
                k = len(nodes)//2
                sides.update((nodes[i], nodes[k+i], nodes[(i+1)%k]) for i in range(k))
            for i in range(0, len(chain)-1, 2):
                segment = tuple(chain[i:i+3])
                assert segment in sides or segment[::-1] in sides


def test_cancel_surface_transition():
    from anymesher import MeshError

    model, fine, joints, _ = _short_patch_chain()
    before = to_dict(model)
    stop = MeshError("stop before grading")

    def cancel(stage):
        if stage == "quad-first:surface-transition":
            raise stop

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(
            model, target_size=.38, element_policy="all-quad", order="linear",
            beam_edges=joints, structural_preparation=False, cancellation_check=cancel,
            refinements=[size_override(EntityRef("face", fine), .10)],
        )
    assert before == to_dict(model) and caught.value is stop
