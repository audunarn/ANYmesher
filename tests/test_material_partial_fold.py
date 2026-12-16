"""A trimmed web occupying only part of a longer flange in a material model."""
from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import OrientedEdge, Plane, to_dict, trim_face
from anymesher import generate_hybrid_mesh_result
from anymesher.material_source_transfer import _validated_curvilinear_reference_uv
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement
from nurbs_patch_fixtures import patch_model
from test_qf_nurbs_s2_route import request


def partial_fold(reverse):
    m, _ = patch_model("warp_0.1")
    pts = m.add_points(((3, 0, 0), (4, 0, 0), (4, .5, 0), (4, 1.5, 0), (4, 2, 0), (3, 2, 0)))
    rim = [m.add_line(pts[i], pts[(i+1)%6]) for i in range(6)]
    plate = m.add_face(rim, corners=(0, 1, 4, 5), surface=Plane((3, 0, 0), (1, 0, 0), (0, 1, 0)))
    m.add_sheet((plate,))
    a, b = m.add_points(((4, .5, 1), (4, 1.5, 1)))
    support = (Plane((4, 1.5, 1), (0, -1, 0), (0, 0, -1)) if reverse else
               Plane((4, .5, 0), (0, 1, 0), (0, 0, 1)))
    web = m.add_face([rim[2], m.add_line(pts[3], b), m.add_line(a, b), m.add_line(a, pts[2])],
                     surface=support)
    points = m.add_points(((4, .75, .25), (4, .75, .75), (4, 1.25, .75), (4, 1.25, .25)))
    hole = tuple(OrientedEdge(m.add_line(points[i], points[(i+1)%4]), True) for i in range(4))
    trim_face(m, web, (hole,))
    m.add_sheet((web,))
    return m, plate, web, rim[2], rim[5]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_trimmed_partial_fold(order, reverse):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, plate, web, joint, far = partial_fold(reverse)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.18, geometry_approximation_error=.04,
        refinements=[Refinement(size=.1, radius=.24, center=(4., .5, 1.))],
        certification_mode="strict", beam_edges=[joint], element_policy="all-quad"))
    mesh = result.mesh
    assert before == to_dict(m) and result.certifiable and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    sides = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (plate, web)]
    assert mesh.beams and sides[0] & sides[1] == {n for c in mesh.beams.values() for n in c}
    far_y = [mesh.nodes[n][1] for n in mesh.nodes_of_edge[far]]
    assert all(y in far_y for y in (.5, .75, 1.25, 1.5))
    for f, expected, axes in ((plate, 2., [0, 1]), (web, .75, [1, 2])):
        assert mesh.hybrid_diagnostics["element_policy"]["faces"][f]["method"] == "parametric-tensor"
        area = 0.
        for e in mesh.elements_of_face[f]:
            cell = mesh.quads[e]
            assert len(cell) == (8 if order == "quadratic" else 4)
            x, y = np.array([mesh.nodes[n] for n in cell[:4]]).T[axes]
            signed = .5*(x @ np.roll(y, -1) - y @ np.roll(x, -1))
            assert signed > 0.
            area += signed
        assert area == pytest.approx(expected, abs=1.e-12, rel=0.)


def test_cancel_split_plate_partition():
    m, _, _, joint, _ = partial_fold(True)
    before = to_dict(m)
    stop = RuntimeError("stop")

    def cancel(phase):
        if phase == "quad-first:surface-partition":
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, **request(
            target_size=.18, geometry_approximation_error=.04, beam_edges=[joint],
            element_policy="all-quad", cancellation_check=cancel))
    assert caught.value is stop and before == to_dict(m)


def test_subinterval_plan_does_not_discard_close_trim_levels():
    from anymesher._material_cut_grid import _interval_layout

    def chart(ys):
        uv = np.column_stack((np.zeros(len(ys)), ys))
        return {}, uv, np.zeros(2), np.ones(2), [np.ones(3), np.ones(3)]

    charts = {1: chart([0., .25, .5, .5+2.**-43, .75, 1.]), 2: chart([0., 1.])}
    links = {(1, 1): [((2, 1), .25, .75, 0., 1.)],
             (2, 1): [((1, 1), 0., 1., .25, .75)]}
    assert not _interval_layout(charts, links, {1: {}, 2: {}}, None)
