"""Failure of optional sizing on one sheet preserves other sheets' quality."""
import pytest
from anygeometry import to_dict
from anygeometry.nurbs import CurveOnSurface, NurbsCurve
from anymesher import _material_tensor_sizing as sizing, generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from nurbs_patch_fixtures import K1, bilinear, patch_model
from test_qf_nurbs_s2_route import request


@pytest.mark.parametrize("reverse", [False, True])
def test_independent_sheet_fallback(monkeypatch, reverse):
    model, warped = patch_model("warp_0.5")
    mild = bilinear((3., 0., 0.), (3., 1., 0.), (4., 0., 0.), (4., 1., .04))
    uv = [(0., 0.), (1., 0.), (1., 1.), (0., 1.)]
    curves = [CurveOnSurface(mild, NurbsCurve(1, K1, (a, b))) for a, b in zip(uv, uv[1:]+uv[:1])]
    points = model.add_points(c.exact_point(0) for c in curves)
    edges = [model.add_curve(points[i], points[(i+1)%4], c) for i, c in enumerate(curves)]
    second = model.add_face(edges, surface=mild)
    model.add_sheet((second,))
    before = to_dict(model)
    propose = sizing._proposal
    declined = []

    def decline_mild(surface, counts, gradation, check):
        if surface.evaluate(0., 0.)[0] > 2.:
            declined.append(tuple(counts))
            return None
        return propose(surface, counts, gradation, check)

    monkeypatch.setattr(sizing, "_proposal", decline_mild)
    faces = [second, warped] if reverse else [warped, second]
    result = generate_hybrid_mesh_result(model, **request(
        face_ids=faces, target_size=.6, geometry_approximation_error=.04,
        element_policy="all-quad", certification_mode="strict"))
    mesh = result.mesh
    assert declined and before == to_dict(model)
    assert result.certifiable and not result.connectivity.issues
    assert verify_mesh_quality(mesh).ok and not mesh.tris
    assert len(mesh.elements_of_face[warped]) >= 100
    assert mesh.elements_of_face[second]
