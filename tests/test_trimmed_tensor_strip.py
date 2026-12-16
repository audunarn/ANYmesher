"""Adjacent rectangular trims on a single curved support."""
from importlib.util import find_spec

from math import ulp

import pytest
from anygeometry import GeometryModel, to_dict
from anygeometry.nurbs import CurveOnSurface, NurbsCurve
from anymesher import MeshError, generate_hybrid_mesh_result
from anymesher._parametric_tensor import nurbs_tensor_admission
from anymesher.quality import verify_mesh_quality
from nurbs_patch_fixtures import K1, PATCHES
from test_qf_nurbs_s2_route import request


def strip(*, single=False):
    model = GeometryModel()
    surface = PATCHES["warp_0.5"]()
    uv = [(u, v) for v in (.125, .875) for u in (.125, .5, .875)]
    points = {i: model.add_point(*surface.evaluate(*p)) for i, p in enumerate(uv)
              if not single or i not in (2, 5)}

    def edge(i, j):
        curve = CurveOnSurface(surface, NurbsCurve(1, K1, (uv[i], uv[j])))
        return model.add_curve(points[i], points[j], curve)

    seam = edge(1, 4)
    left = model.add_face([edge(0, 1), seam, edge(4, 3), edge(3, 0)], surface=surface)
    if single:
        model.add_sheet((left,))
        return model, left
    right = model.add_face([edge(1, 2), edge(2, 5), edge(5, 4), seam], surface=surface)
    model.add_sheet((left, right))
    return model, left, right, seam


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_shared_trimmed_tensor(order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, left, right, seam = strip()
    before = to_dict(m)
    for face in (left, right):
        assert nurbs_tensor_admission(m, face, allow_trim=True).eligible
    options = request(target_size=.5, geometry_approximation_error=.04, order=order,
                      element_policy="all-quad")
    result = generate_hybrid_mesh_result(m, **options)
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    chains = []
    for face in (left, right):
        assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
        chains.append({n for e in mesh.elements_of_face[face] for n in mesh.quads[e]})
    assert chains[0] & chains[1] == set(mesh.nodes_of_edge[seam])
    assert all(len(q) == (4 if order == "linear" else 8) for q in mesh.quads.values())


def test_strict_trim_pair_respects_owner_audit():
    m, *_ = strip()
    before = to_dict(m)
    options = request(target_size=.5, geometry_approximation_error=.04,
                      element_policy="all-quad", certification_mode="strict")
    issues = m.strict_audit().issues
    if issues:
        assert {issue.code.value for issue in issues} <= {
            "unclassified_candidate", "unverified_classification"}
        with pytest.raises(MeshError, match=f"strict geometry certification found {len(issues)} issue"):
            generate_hybrid_mesh_result(m, **options)
    else:
        assert generate_hybrid_mesh_result(m, **options).certifiable
    assert before == to_dict(m)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_isolated_trim_strict(order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, face = strip(single=True)
    result = generate_hybrid_mesh_result(m, **request(
        target_size=.5, geometry_approximation_error=.04, order=order,
        element_policy="all-quad", certification_mode="strict"))
    assert result.certifiable and not result.connectivity.issues
    mesh = result.mesh
    assert verify_mesh_quality(mesh).ok and mesh.quads and not mesh.tris
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    for x, y, z in mesh.nodes.values():
        # Lifted Cartesian points include rounding in the basis evaluation.
        eps = 8*ulp(1.)
        assert .125-eps <= x <= .5+eps and .125-eps <= y <= .875+eps
        assert z == pytest.approx(.5*x*y, abs=1.e-12, rel=0.)
