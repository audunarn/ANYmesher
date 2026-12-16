"""A trim level on one material chart must cross the seam of its neighbor."""
from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import OrientedEdge, trim_face, to_dict
from anygeometry.nurbs import CurveOnSurface, NurbsCurve
from anymesher import generate_hybrid_mesh_result
from anymesher.material_source_transfer import _validated_curvilinear_reference_uv
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement
from nurbs_patch_fixtures import K1
from test_trimmed_tensor_strip import strip
from test_qf_nurbs_s2_route import request


def perforated_strip():
    m, left, right, seam = strip()
    surface = m.faces[left].surface
    uv = [(.25, .3125), (.25, .625), (.375, .625), (.375, .3125)]
    curves = [CurveOnSurface(surface, NurbsCurve(1, K1, (a, b))) for a, b in zip(uv, uv[1:]+uv[:1])]
    ids = m.add_points(c.exact_point(0.) for c in curves)
    edges = [m.add_curve(ids[i], ids[(i+1)%4], c) for i, c in enumerate(curves)]
    trim_face(m, left, (tuple(OrientedEdge(e, True) for e in edges),))
    return m, left, right, seam


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("graded", [True, False])
def test_opening_at_material_seam(order, graded):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, left, right, seam = perforated_strip()
    before = to_dict(m)
    extra = {}
    if graded:
        extra["refinements"] = [Refinement(size=.065, radius=.18, center=(.875, .875, .3828125))]
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.12, geometry_approximation_error=.04,
        beam_edges=[seam], element_policy="all-quad", **extra))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    nodes = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (left, right)]
    assert mesh.beams and nodes[0] & nodes[1] == {n for beam in mesh.beams.values() for n in beam}
    for face in (left, right):
        area = 0.
        for e in mesh.elements_of_face[face]:
            body = mesh.quads[e]
            assert len(body) == (8 if order == "quadratic" else 4)
            x, y, z = np.asarray([mesh.nodes[n] for n in body[:4]]).T
            assert np.allclose(z, .5*x*y, rtol=0., atol=1.e-12)
            signed = .5*(x @ np.roll(y, -1) - y @ np.roll(x, -1))
            assert signed > 0.
            area += signed
        expected = .375*.75 - (.125*.3125 if face == left else 0.)
        assert area == pytest.approx(expected, abs=1.e-12, rel=0.)
        assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    for y in (.3125, .625):
        assert any(np.allclose(mesh.nodes[n][:2], (.875, y), rtol=0., atol=1.e-14) for n in nodes[1])


def test_cancel_material_seam_extension():
    m, _, _, seam = perforated_strip()
    before = to_dict(m)
    stop = RuntimeError("stop")

    def cancel(stage):
        if stage == "material seam grid extension":
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, **request(
            target_size=.12, geometry_approximation_error=.04, beam_edges=[seam],
            element_policy="all-quad", cancellation_check=cancel))
    assert caught.value is stop and before == to_dict(m)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("graded", [False, True])
def test_triangle_neighbor_keeps_its_policy(order, graded):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, left, right, seam = perforated_strip()
    before = to_dict(m)
    extra = {}
    if graded:
        extra["refinements"] = [Refinement(size=.065, radius=.18, center=(.875, .875, .3828125))]
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.12, geometry_approximation_error=.04, **extra,
        beam_edges=[seam], element_policy="all-quad", face_element_policies={right: "triangle-only"}))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and mesh.tris and verify_mesh_quality(mesh).ok
    assert set(mesh.elements_of_face[left]) == mesh.quads.keys()
    assert set(mesh.elements_of_face[right]) == mesh.tris.keys()
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    nodes = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (left, right)]
    assert mesh.beams and nodes[0] & nodes[1] == {n for beam in mesh.beams.values() for n in beam}


def test_fractional_affine_trim():
    if find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    from anygeometry import GeometryModel
    from nurbs_patch_fixtures import PATCHES

    m = GeometryModel()
    surface = PATCHES["warp_0.5"]()
    high = .75+1./1024
    uv = [(.125, .5), (.5, .5), (.5, high), (.125, high)]
    pts = m.add_points(surface.evaluate(*p) for p in uv)
    edges = [m.add_curve(pts[i], pts[(i+1)%4],
                         CurveOnSurface(surface, NurbsCurve(1, K1, (uv[i], uv[(i+1)%4]))))
             for i in range(4)]
    face = m.add_face(edges, surface=surface)
    m.add_sheet((face,))
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order="quadratic", target_size=.09, geometry_approximation_error=.04,
        certification_mode="strict", element_policy="all-quad"))
    assert result.certifiable and before == to_dict(m) and not result.connectivity.issues
    assert result.mesh.quads and not result.mesh.tris and verify_mesh_quality(result.mesh).ok
    assert set(_validated_curvilinear_reference_uv(m, result.mesh)) == set(result.mesh.shells)
