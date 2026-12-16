"""A 15-degree default admission floor and a separate repair target."""

from math import cos, radians, sin

import numpy as np
import pytest

from anymesher import generate_hybrid_mesh_result
from anymesher.quad.quality_gate import QUAD_FIRST_Q4_POLICY, QUAD_FIRST_T3_MIN_ANGLE, quad_violation
from anymesher.recombine import recombine_triangles_with_report
from anymesher.structured import MeshQualityPolicy
from anymesher.surface_mesh import SurfaceMeshOptions
from anymesher.quality import verify_mesh_quality
from anymesher.material_source_transfer import _validated_curvilinear_reference_uv
from test_material_plate_rings import folded_opening, request, to_dict, Refinement


def test_angle_defaults():
    assert QUAD_FIRST_Q4_POLICY.minimum_angle == QUAD_FIRST_T3_MIN_ANGLE == 15.
    assert MeshQualityPolicy().minimum_angle == SurfaceMeshOptions.for_admission().min_angle == 15.
    assert SurfaceMeshOptions.for_admission(min_angle=28.).min_angle == 28.
    assert SurfaceMeshOptions().min_angle == 30.


@pytest.mark.parametrize("angle,accepted", [(14., False), (17., True)])
def test_quad_admission_and_pairing(angle, accepted):
    theta = radians(angle)
    points = [(0., 0.), (1., 0.), (1.25*cos(theta/2), 1.25*sin(theta/2)),
              (cos(theta), sin(theta))]
    assert (quad_violation(points) is None) == accepted
    for limits, expected in (({}, accepted), ({"min_angle": 24.}, False)):
        report = recombine_triangles_with_report(
            points, [(0, 1, 2), (0, 2, 3)], _use_native=False, **limits)
        assert report.mesh.quad_active.sum() == int(expected)


def test_strict_diamond_triangle_material():
    m, plate, web, joint = folded_opening(True)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order="linear", target_size=.13, geometry_approximation_error=.04, certification_mode="strict",
        beam_edges=[joint], element_policy="all-quad", face_element_policies={plate: "triangle-only"},
        refinements=[Refinement(size=.095, radius=.2, center=(4., 0., 1.))]))
    mesh = result.mesh
    assert result.certifiable and before == to_dict(m) and not result.connectivity.issues
    assert verify_mesh_quality(mesh).ok
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    record = mesh.hybrid_diagnostics["element_policy"]["faces"][plate]
    assert record["method"] == "chart-triangles"
    assert 15. <= record["corner_quality"]["triangles"]["min_angle"] < 30.
    assert set(mesh.elements_of_face[web]) <= mesh.quads.keys()
    assert set(mesh.elements_of_face[plate]) == mesh.tris.keys()
    area = 0.
    for body in mesh.tris.values():
        x, y, z = np.asarray([mesh.nodes[n] for n in body]).T
        assert np.all(z == 0.) and abs(x.mean()-3.5)+abs(y.mean()-.5) > .25
        signed = .5*(x @ np.roll(y, -1)-y @ np.roll(x, -1))
        assert signed > 0.
        area += signed
    assert area == pytest.approx(.875, rel=0., abs=1.e-12)
