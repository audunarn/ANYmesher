"""Local face targets on connected and periodically closed cut cylinders."""

import pytest
from anygeometry import to_dict
from anymesher import EntityRef, generate_hybrid_mesh_result
from anymesher.refinement import size_override
from test_oblique_openings import _assert_shell, _windows
from test_oblique_strip import _oblique_shell


@pytest.mark.parametrize("opening", [False, True])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_periodic_cut_face_targets(order, opening):
    model, lines = _windows(closed=True, inclined=True) if opening else _oblique_shell()
    before = to_dict(model)
    fine, coarse = sorted(model.faces)[-2:]
    result = generate_hybrid_mesh_result(
        model, target_size=.2, order=order, element_policy="all-quad",
        refinements=[size_override(EntityRef("face", fine), .115)],
        beam_edges=[lines[0]],
    )
    assert before == to_dict(model) and not result.connectivity.issues
    mesh = result.mesh
    _assert_shell(model, mesh, order)
    stride = 2 if order == "quadratic" else 1
    counts = []
    for face in (fine, coarse):
        spans = [(len(mesh.nodes_of_edge[u.edge])-1)//stride
                 for u in model.faces[face].loop if u.edge not in lines]
        assert len(spans) == 2 and spans[0] == spans[1]
        counts.append(spans[0])
    assert counts[0] >= 7 and counts[1] < counts[0]
    assert set(mesh.nodes_of_edge[lines[0]]) == {
        n for e in mesh.elements_of_edge[lines[0]] for n in mesh.beams[e]
    }


def test_periodic_coarse_sector_and_mixed_policy():
    from anymesher.quality import verify_mesh_quality
    from anymesher.refinement import Refinement

    model, lines = _windows(closed=True, inclined=True)
    first, second, *_, normal, coarse = sorted(model.faces)
    result = generate_hybrid_mesh_result(
        model, target_size=.15, order="quadratic", element_policy="all-quad",
        face_element_policies={second: "triangle-only", normal: "quad-first"},
        refinements=[size_override(EntityRef("face", coarse), .24),
                     Refinement(size=.115, radius=.2, center=(.92, .38, 1.6))],
        beam_edges=[lines[1]],
    )
    mesh = result.mesh
    assert not result.connectivity.issues and verify_mesh_quality(mesh).ok
    assert set(mesh.elements_of_face[second]) <= mesh.tris.keys()
    assert set(mesh.elements_of_face[first]) <= mesh.quads.keys()
    assert set(mesh.elements_of_face[coarse]) <= mesh.quads.keys()
    for face, expected in ((normal, 6), (coarse, 4)):
        spans = [(len(mesh.nodes_of_edge[u.edge])-1)//2
                 for u in model.faces[face].loop if u.edge not in lines]
        assert spans == [expected, expected]
    for face in (first, second):
        nodes = {n for e in mesh.elements_of_face[face] for n in mesh.shells[e]}
        assert set(mesh.nodes_of_edge[lines[1]]) <= nodes


def test_periodic_slot_with_independent_face_size():
    from anymesher.quality import WARP_LIMIT
    from test_graded_slots import _slots, LONG, _options

    model, lines = _slots(LONG, closed=True)
    fine, other = sorted(model.faces)[3:5]
    opts = _options(.065)
    opts["refinements"].append(size_override(EntityRef("face", fine), .105))
    opts["order"] = "linear"
    stages = set()
    # All eight sectors already share their source generators. R4 cannot
    # prepare intersections against a partial material loop on the first.
    result = generate_hybrid_mesh_result(model, **opts, beam_edges=[lines[0]],
                                         structural_preparation=False, cancellation_check=stages.add)
    assert "quad-first:annular-row" in stages
    assert not result.connectivity.issues
    mesh = result.mesh
    _assert_shell(model, mesh, "linear", warp_limit=WARP_LIMIT)
    def counts(face):
        return [len(mesh.nodes_of_edge[u.edge])-1
                for u in model.faces[face].loop if u.edge not in lines]
    assert min(counts(fine)) >= 8 and max(counts(other)) < min(counts(fine))


@pytest.mark.parametrize("opening", [False, True])
def test_abrupt_sector_targets_grade_across_periodic_seam(opening):
    import numpy as np

    model, lines = _windows(closed=True, inclined=True) if opening else _oblique_shell()
    fine = max(model.faces)
    mesh = generate_hybrid_mesh_result(
        model, target_size=.28, order="linear", element_policy="all-quad",
        refinements=[size_override(EntityRef("face", fine), .08)],
    ).mesh
    _assert_shell(model, mesh, "linear")
    sizes = {}
    pairs = 0
    for cell in mesh.quads.values():
        xyz = np.asarray([mesh.nodes[n] for n in cell])
        size = np.linalg.norm(xyz-np.roll(xyz, 1, axis=0), axis=1).mean()
        for a, b in zip(cell, cell[1:]+cell[:1]):
            edge = tuple(sorted((a, b)))
            if edge in sizes:
                other = sizes[edge]
                assert max(size, other) <= 1.5*min(size, other)
                pairs += 1
            sizes[edge] = size
    assert pairs > len(mesh.quads)
    # A distant sector retains coarser station spacing.
    far = sorted(model.faces)[3]
    def counts(face):
        return [len(mesh.nodes_of_edge[u.edge])-1
                for u in model.faces[face].loop if u.edge not in lines]
    assert min(counts(fine)) >= 10 and max(counts(far)) <= 4


@pytest.mark.parametrize("phase", ["quad-first:generator-sizing", "quad-first:cut-grid-columns"])
def test_cancel_sector_sizing(phase):
    from anymesher import MeshError

    model, _ = _windows(closed=True, inclined=True)
    before = to_dict(model)
    stop = MeshError("cancel sector sizing")

    def cancel(stage):
        if stage == phase:
            raise stop

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(
            model, target_size=.28, order="linear", element_policy="all-quad",
            refinements=[size_override(EntityRef("face", max(model.faces)), .08)],
            structural_preparation=False, cancellation_check=cancel,
        )
    assert caught.value is stop and before == to_dict(model)
