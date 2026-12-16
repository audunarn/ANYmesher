"""Physical station grids on trimmed conical and parametric surfaces."""
import numpy as np
import pytest
from anygeometry import trim_face, OrientedEdge, to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement
from test_curved_native_qualification import _model_face, _support_residual


def _trimmed(kind):
    m, face, s = _model_face(kind)
    uv = [(.28,.27),(.28,.73),(.72,.73),(.72,.27)]
    ids = [m.add_point(*s.evaluate(*p)) for p in uv]
    uses = []
    for i, (u, v) in enumerate(uv):
        j = (i+1) % len(ids)
        a, b = ids[i], ids[j]
        if i % 2:
            a, b = b, a
        if kind == "cone" and v == uv[j][1]:
            mid = m.add_point(*s.evaluate((u+uv[j][0])/2, v))
            edge = m.add_arc(a, mid, b)
        else:
            edge = m.add_line(a, b)
        uses.append(OrientedEdge(edge, not i % 2))
    trim_face(m, face, (tuple(uses),))
    m.add_sheet((face,))
    return m, face, s


@pytest.mark.parametrize("kind", ["cone", "ruled", "coons"])
@pytest.mark.parametrize("graded", [False, True])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_trimmed(kind, graded, order):
    m, face, s = _trimmed(kind)
    before = to_dict(m)
    stages = set()
    result = generate_hybrid_mesh_result(
        m, target_size=.2, element_policy="all-quad", order=order, cancellation_check=stages.add,
        refinements=[Refinement(size=.1, radius=.35, center=tuple(s.evaluate(.2,.5)))] if graded else [])
    mesh = result.mesh
    assert before == to_dict(m)
    assert not mesh.tris and mesh.quads
    assert verify_mesh_quality(mesh).ok
    assert _support_residual(mesh, s) < 1.e-9
    assert "quad-first:surface-quality" in stages
    assert mesh.hybrid_diagnostics["front"]["faces"][face]["seed_triangulation_backend"] == "chart-grid"
    _check_material(m, mesh, face, s, order)


def _check_material(m, mesh, face, s, order):
    # Verify the opening and the ordered incidence independently in UV.
    uv = {n: np.asarray(s.local_uv(p)) for n, p in mesh.nodes.items()}
    area = 0.
    sides = {}
    for element in mesh.elements_of_face[face]:
        body = mesh.shells[element]
        corners = mesh.corners_of(element)
        polygon = np.asarray([uv[n] for n in corners])
        u, v = polygon.mean(axis=0)
        assert not (.28 < u < .72 and .27 < v < .73)
        x, y = polygon.T
        signed = .5*(x @ np.roll(y, -1) - y @ np.roll(x, -1))
        assert signed > 0.
        area += signed
        for i, a in enumerate(corners):
            b = corners[(i+1) % len(corners)]
            mid = body[len(corners)+i] if order == "quadratic" else None
            sides.setdefault(tuple(sorted((a, b))), []).append((a, b, mid))
    assert area == pytest.approx(1.-.44*.46, abs=1.e-9, rel=0.)
    step = 2 if order == "quadratic" else 1
    for loop in (m.faces[face].loop, *m.faces[face].holes):
        for use in loop:
            chain = mesh.nodes_of_edge[use.edge]
            for i in range(0, len(chain)-1, step):
                a, b = chain[i], chain[i+step]
                side, = sides.pop(tuple(sorted((a, b))))
                if step == 2:
                    assert side[2] == chain[i+1]
                    np.testing.assert_allclose(uv[side[2]], .5*(uv[a]+uv[b]), rtol=0., atol=1.e-9)
    for first, second in sides.values():
        assert first == (second[1], second[0], second[2])


@pytest.mark.parametrize("kind", ["cone", "coons", "ruled"])
def test_uv_triangle_only(kind):
    m, face, s = _trimmed(kind)
    result = generate_hybrid_mesh_result(m, target_size=.2, order="linear",
                                         element_policy="triangle-only")
    mesh = result.mesh
    assert mesh.tris and not mesh.quads and verify_mesh_quality(mesh).ok
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "chart-triangles"
    _check_material(m, mesh, face, s, "linear")


@pytest.mark.parametrize("stage", ["surface-sizing", "surface-quality", "surface-stations"])
def test_uv_cancel(stage):
    m, _, _ = _trimmed("cone")
    before = to_dict(m)
    stop = RuntimeError("stop")

    def cancel(phase):
        if phase == "quad-first:"+stage:
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, target_size=.2, element_policy="all-quad",
                                    cancellation_check=cancel)
    assert caught.value is stop and before == to_dict(m)
