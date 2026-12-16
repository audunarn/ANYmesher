"""The automatic policy can fit a spatial field on an orthogonal source chart."""
from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement
from anymesher._tensor_contract import request_refusal
from nurbs_patch_fixtures import patch_model
from test_material_holes import _check_coverage, holes_model
from test_qf_nurbs_s2_route import request


def zone():
    return Refinement(size=.1, radius=.24, center=(0., 0., 0.))


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("opening", [True, False])
def test_graded_material(order, opening):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    boxes = [(.25, .25, .5, .5)] if opening else []
    m, f = holes_model(boxes) if opening else patch_model("warp_0.1")
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        target_size=.18, geometry_approximation_error=.04, order=order,
        certification_mode="none" if opening else "strict",
        element_policy="all-quad", refinements=[zone()]))
    mesh = result.mesh
    assert to_dict(m) == before and not result.connectivity.issues
    assert opening or result.certifiable
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][f]["method"] == "parametric-tensor"
    _check_coverage(m, f, mesh, boxes, order)
    chain = mesh.nodes_of_edge[m.faces[f].loop[0].edge]
    stride = 2 if order == "quadratic" else 1
    steps = np.diff([mesh.nodes[n][0] for n in chain[::stride]])
    assert np.all(steps > 0.) and steps[0] <= .1 and steps.max() > .12
    assert np.max(steps[1:]/steps[:-1]) <= 1.5
    assert np.max(steps[:-1]/steps[1:]) <= 1.5


def test_spatial_grid_keeps_other_request_guards():
    values = dict(refinements=[zone()])
    assert "refinements" in request_refusal(values, None, None)
    assert request_refusal(values, None, None, spatial_cut_grid=True) is None
    assert "beam_edges" in request_refusal(dict(values, beam_edges=[1]), None, None,
                                            spatial_cut_grid=True)
    assert "refinements" in request_refusal(dict(refinements=[object()]), None, None,
                                             spatial_cut_grid=True)
