"""Mixed shell families sharing a quadratic beam alongside a nonplanar opening."""
from math import pi, cos, sin

import pytest
from anygeometry import GeometryError, plan_intersections, to_dict
from anymesher import MeshError, generate_hybrid_mesh_result
from anymesher.refinement import Refinement
from anymesher.quality import verify_mesh_quality
from test_nonplanar_openings import _branch_window, _pierced


@pytest.mark.parametrize("penetration", [True, False])
def test_mixed_nonplanar_seam(penetration):
    if penetration:
        m, _ = _pierced(closed=True)
        zone = Refinement(size=.08, radius=.24, center=(cos(pi/8), sin(pi/8), 1.6))
    else:
        m, _, _ = _branch_window(closed=True)
        zone = Refinement(size=.1, radius=.3, center=(.96, .24, .8))
    first, second, *_, last = sorted(m.faces)
    seam = m.faces[first].loop[1].edge
    before = to_dict(m)
    options = dict(target_size=.17 if penetration else .22, order="quadratic",
                   element_policy="all-quad", beam_edges=[seam], refinements=[zone],
                   face_element_policies={first: "triangle-only", last: "quad-first"})
    try:
        plan_intersections(m, tuple(m.faces), policy="connect")
    except GeometryError as refusal:
        assert "partial_trim_source" in str(refusal)
        with pytest.raises(MeshError, match="partial_trim_source") as caught:
            generate_hybrid_mesh_result(m, **options)
        assert str(caught.value.__cause__) == str(refusal) and before == to_dict(m)
        return

    result = generate_hybrid_mesh_result(m, **options)
    mesh = result.mesh
    assert to_dict(m) == before
    assert verify_mesh_quality(mesh).ok and not result.connectivity.issues
    assert set(mesh.elements_of_face[first]) <= mesh.tris.keys()
    assert set(mesh.elements_of_face[second]) <= mesh.quads.keys()
    assert set(mesh.elements_of_face[last]) <= mesh.quads.keys()
    chain = mesh.nodes_of_edge[seam]
    assert set(chain) == {n for e in mesh.elements_of_edge[seam] for n in mesh.beams[e]}
    for face in (first, second):
        sides = set()
        for e in mesh.elements_of_face[face]:
            q = mesh.shells[e]
            k = len(q)//2
            sides.update((q[i], q[k+i], q[(i+1)%k]) for i in range(k))
        for i in range(0, len(chain)-1, 2):
            side = tuple(chain[i:i+3])
            assert side in sides or side[::-1] in sides
