"""One beam on a shared edge between two distinct NURBS trim regions."""
from importlib.util import find_spec

import pytest
from anygeometry import to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from test_qf_nurbs_s2_route import request
from test_trimmed_tensor_strip import strip


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("right_policy", ["triangle-only", "quad-first"])
def test_material_seam(order, right_policy):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, left, right, edge = strip()
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        target_size=.5, geometry_approximation_error=.04, order=order,
        element_policy="all-quad", face_element_policies={right: right_policy}, beam_edges=[edge]))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.beams and mesh.quads and verify_mesh_quality(mesh).ok
    assert set(mesh.elements_of_face[left]) <= mesh.quads.keys()
    if right_policy == "triangle-only":
        assert set(mesh.elements_of_face[right]) == mesh.tris.keys()
    chains = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (left, right)]
    assert chains[0] & chains[1] == set(mesh.nodes_of_edge[edge])
    for beam in mesh.beams.values():
        for face in (left, right):
            sides = []
            for e in mesh.elements_of_face[face]:
                body = mesh.shells[e]
                corners = mesh.corners_of(e)
                for i, a in enumerate(corners):
                    b = corners[(i+1)%len(corners)]
                    sides.append((a, body[len(corners)+i], b) if order == "quadratic" else (a, b))
            assert sides.count(beam)+sides.count(beam[::-1]) == 1
