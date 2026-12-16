"""Per-face policies on separate material regions of different topology."""
from importlib.util import find_spec

import pytest
from anygeometry import to_dict
from anygeometry.nurbs import CurveOnSurface, NurbsCurve
from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from nurbs_patch_fixtures import K1, bilinear, patch_model
from test_qf_nurbs_s2_route import request


def _assembly():
    m, first = patch_model("warp_0.5")
    surface = bilinear((3., 0., 0.), (3., 1., 0.), (4., 0., 0.), (4., 1., .04))
    uv = [(0., 0.), (1., 0.), (0., 1.)]
    curves = [CurveOnSurface(surface, NurbsCurve(1, K1, (a, b))) for a, b in zip(uv, uv[1:]+uv[:1])]
    vertices = m.add_points(curve.exact_point(0) for curve in curves)
    edges = [m.add_curve(vertices[i], vertices[(i+1)%3], curve) for i, curve in enumerate(curves)]
    second = m.add_face(edges, surface=surface)
    m.add_sheet((second,))
    return m, first, second


@pytest.mark.skipif(find_spec("anygeometry._quadratic_source_cells") is None,
                    reason="geometry provider lacks quadratic source cells")
def test_material_mix():
    m, first, second = _assembly()
    before = to_dict(m)
    mesh = generate_hybrid_mesh_result(m, **request(
        order="quadratic", target_size=.6, geometry_approximation_error=.04,
        element_policy="all-quad", face_element_policies={second: "triangle-only"})).mesh
    assert before == to_dict(m)
    assert verify_mesh_quality(mesh).ok
    assert mesh.quads and mesh.tris
    assert set(mesh.elements_of_face[first]) == mesh.quads.keys()
    assert set(mesh.elements_of_face[second]) == mesh.tris.keys()
    assert all(len(c) == 8 for c in mesh.quads.values())
    assert all(len(c) == 6 for c in mesh.tris.values())
    from anymesher._material_region_binding import curvilinear_reference_candidates
    proofs = curvilinear_reference_candidates(mesh)
    assert len(proofs) == 2
    assert {c.node_ids for *_, receipt in proofs for c in receipt.cells} == set(mesh.shells.values())
    diagonal = m.faces[second].loop[1].edge
    for node in mesh.nodes_of_edge[diagonal]:
        x, y, _ = mesh.nodes[node]
        assert x + y == pytest.approx(4., abs=1.e-12, rel=0.)
