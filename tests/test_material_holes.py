"""All-quad publication on NURBS supports with inner trim loops."""
from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import OrientedEdge, trim_face, to_dict
from anygeometry.nurbs import CurveOnSurface, NurbsCurve
from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from nurbs_patch_fixtures import K1, patch_model
from test_qf_nurbs_s2_route import request


def holes_model(boxes):
    m, face = patch_model("warp_0.1")
    surface = m.faces[face].surface
    loops = []
    for x, y, w, h in boxes:
        uv = [(x, y), (x, y+h), (x+w, y+h), (x+w, y)]
        curves = [CurveOnSurface(surface, NurbsCurve(1, K1, (a, b))) for a, b in zip(uv, uv[1:]+uv[:1])]
        ids = m.add_points(c.exact_point(0.) for c in curves)
        edges = [m.add_curve(ids[i], ids[(i+1)%4], c) for i, c in enumerate(curves)]
        loops.append(tuple(OrientedEdge(e, True) for e in edges))
    trim_face(m, face, tuple(loops))
    return m, face


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("boxes", [
    [(.25, .25, .5, .5)],
    [(.23, .21, .38, .46)],
    [(.125, .25, .25, .5), (.625, .25, .25, .5)],
], ids=["center", "offset", "paired"])
def test_material_opening(order, boxes):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, face = holes_model(boxes)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.26 if boxes[0][0] == .25 else .18, geometry_approximation_error=.04,
        element_policy="all-quad"))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert all(len(c) == (4 if order == "linear" else 8) for c in mesh.quads.values())
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    _check_coverage(m, face, mesh, boxes, order)


def _check_coverage(m, face, mesh, boxes, order, *, plane=False):
    area = 0.
    incidence = {}
    for element in mesh.elements_of_face[face]:
        body = mesh.quads[element]
        xyz = np.asarray([mesh.nodes[n] for n in body[:4]])
        x, y, z = xyz.T
        assert np.allclose(z, 0. if plane else .1*x*y, atol=1.e-12, rtol=0.)
        signed = .5*(x @ np.roll(y, -1) - y @ np.roll(x, -1))
        assert signed > 0.
        area += signed
        for a, b, w, h in boxes:
            assert not (a < x.mean() < a+w and b < y.mean() < b+h)
        for i in range(4):
            a, b = body[i], body[(i+1)%4]
            mid = body[4+i] if order == "quadratic" else None
            incidence.setdefault(tuple(sorted((a, b))), []).append((a, mid, b))
    assert area == pytest.approx(1.-sum(w*h for _, _, w, h in boxes), abs=1.e-12, rel=0.)
    step = 2 if order == "quadratic" else 1
    for loop in (m.faces[face].loop, *m.faces[face].holes):
        for use in loop:
            chain = mesh.nodes_of_edge[use.edge]
            for i in range(0, len(chain)-1, step):
                a, b = chain[i], chain[i+step]
                mid = chain[i+1] if step == 2 else None
                rows = incidence.pop(tuple(sorted((a, b))))
                assert rows in ([(a, mid, b)], [(b, mid, a)])
    for rows in incidence.values():
        assert len(rows) == 2 and rows[0] == rows[1][::-1]


def test_cancel_material_opening_layout():
    m, _ = holes_model([(.23, .21, .38, .46)])
    before = to_dict(m)
    stop = RuntimeError("stop")

    def cancel(stage):
        if stage == "NURBS opening station layout":
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, **request(
            target_size=.18, element_policy="all-quad", cancellation_check=cancel))
    assert caught.value is stop and before == to_dict(m)
