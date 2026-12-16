"""Owner-bound quadrilateral grids with non-affine trim sides."""
from importlib.util import find_spec

import pytest
from anygeometry import GeometryError, GeometryModel, to_dict
from anygeometry.nurbs import CurveOnSurface, NurbsCurve
from nurbs_patch_fixtures import K1, K2, PATCHES
from anymesher import MeshError, generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from test_qf_nurbs_s2_route import request
from test_qf_nurbs_s7_option_guards import wavy_edge_face


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_curved_trim_grid(order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    model, face = wavy_edge_face(.08)
    before = to_dict(model)
    try:
        result = generate_hybrid_mesh_result(model, **request(
            target_size=.27, geometry_approximation_error=.04, order=order,
            element_policy="all-quad"))
    except GeometryError as error:
        # Older provider proofs require literal collinear half sides.
        assert order == "quadratic" and before == to_dict(model)
        assert "quadratic cells require straight source-uv boundary sides" in str(error)
        return
    mesh = result.mesh
    assert before == to_dict(model) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    assert all(len(q) == (4 if order == "linear" else 8) for q in mesh.quads.values())
    curved = model.faces[face].loop[0].edge
    chain = mesh.nodes_of_edge[curved]
    assert max(mesh.nodes[n][1] for n in chain) > .03
    for n in chain:
        x, y, _ = mesh.nodes[n]
        t = 2*x if x <= .5 else 2*x-1.
        assert y == pytest.approx(.16*t*(1.-t), abs=1.e-12, rel=0.)


def smooth():
    m = GeometryModel()
    support = PATCHES["warp_0.1"]()
    uv = ((.125, .125), (.875, .125), (.875, .875), (.125, .875))
    pcurves = [NurbsCurve(2, K2, (uv[0], (.5, .25), uv[1]))]
    pcurves.extend(NurbsCurve(1, K1, (uv[i], uv[(i+1)%4])) for i in (1, 2, 3))
    curves = [CurveOnSurface(support, c) for c in pcurves]
    points = m.add_points(c.exact_point(0.) for c in curves)
    edges = [m.add_curve(points[i], points[(i+1)%4], c) for i, c in enumerate(curves)]
    face = m.add_face(edges, surface=support)
    m.add_sheet((face,))
    return m, face

def test_smooth_trim_on_warped_surface():
    m, face = smooth()
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        target_size=.21, geometry_approximation_error=.04, element_policy="quad-first"))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    for x, y, z in mesh.nodes.values():
        assert z == pytest.approx(.1*x*y, abs=1.e-12, rel=0.)
    for n in mesh.nodes_of_edge[m.faces[face].loop[0].edge]:
        x, y, _ = mesh.nodes[n]
        t = (x-.125)/.75
        assert y == pytest.approx(.125+.25*t*(1.-t), abs=1.e-12, rel=0.)


def test_curved_trim_strict_respects_audit():
    m, _ = wavy_edge_face(.08)
    before = to_dict(m)
    options = request(target_size=.27, geometry_approximation_error=.04,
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


def test_cancel_curved_station_trial():
    m, _ = smooth()
    before = to_dict(m)
    stop = RuntimeError("stop")

    def check(stage):
        if stage == "NURBS curved side sizing":
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, **request(target_size=.21, element_policy="all-quad",
                                                 cancellation_check=check))
    assert caught.value is stop and before == to_dict(m)
