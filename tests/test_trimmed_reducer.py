"""Graded reducer and pipe using one shared circular interface."""
from math import pi

import pytest
from anygeometry import Cylinder, OrientedEdge, to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement
from test_curved_native_qualification import _model_face
from test_policy_boundary_b3 import _assert_chain
from test_trimmed_surface_grid import _trimmed


def _transition(opening):
    if opening:
        m, reducer, _ = _trimmed("cone")
    else:
        m, reducer, _ = _model_face("cone")
        m.add_sheet((reducer,))
    pipe = Cylinder((0., 0., 3.), (0., 0., 1.), (1., 0.,0.), 1., 1., 0., pi/2)
    seam = m.faces[reducer].loop[2].edge
    edge = m.edges[seam]
    upper = m.add_points([pipe.evaluate(u, 1.) for u in (0., .5, 1.)])
    uses = (OrientedEdge(seam, False), OrientedEdge(m.add_line(edge.start, upper[2]), True),
            OrientedEdge(m.add_arc(upper[2], upper[1], upper[0]), True),
            OrientedEdge(m.add_line(upper[0], edge.end), True))
    tube = m.add_face_from_loop(uses, surface=pipe)
    m.add_sheet((tube,))
    return m, reducer, tube, seam


@pytest.mark.parametrize("opening", [False, True])
@pytest.mark.parametrize("policy", ["all-quad", "triangle-only", "quad-first"])
def test_transition(policy, opening):
    m, reducer, tube, seam = _transition(opening)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, target_size=.27, element_policy="all-quad",
        order="quadratic", beam_edges=[seam], face_element_policies={tube: policy},
        refinements=[Refinement(size=.14, radius=.4, center=(.7, .7, 3.1))])
    assert before == to_dict(m)
    mesh = result.mesh
    assert verify_mesh_quality(mesh).ok and not result.connectivity.issues
    assert set(mesh.elements_of_face[reducer]) <= mesh.quads.keys()
    assert set(mesh.elements_of_face[tube]) <= (mesh.tris if policy == "triangle-only" else mesh.quads).keys()
    assert mesh.elements_of_edge[seam]
    _assert_chain(m, mesh, seam)
