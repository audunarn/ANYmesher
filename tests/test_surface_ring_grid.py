"""Oblique plane cuts and non-isoparametric openings on curved supports."""
from math import atan2, cos, pi, sin, sqrt

import numpy as np
import pytest
from anygeometry import OrientedEdge, to_dict, trim_face
from anygeometry.exact_curves import EllipticArc
from anygeometry.nurbs import NurbsCurve
from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from test_curved_native_qualification import _model_face, _support_residual


def window(kind):
    m, face, surface = _model_face(kind)
    if kind == "cone":
        # In radial and tangential coordinates x,y the cone radius is 2-z/3.
        # Intersect z=h+k*y by completing the square in y.
        axis = np.array([cos(pi/4), sin(pi/4), 0.])
        tangent = np.array([-sin(pi/4), cos(pi/4), 0.])
        z = np.array([0., 0., 1.])
        k = .25

        def arc(h):
            r = 2.-h/3
            a = 1.-(k/3)**2
            center = h*z - (r*k/3/a)*(tangent+k*z)
            u = r/sqrt(a)*axis
            v = r/a*(tangent+k*z)

            def angle(t):
                y = r*sin(t)/(1.+k/3*sin(t))
                x = r*cos(t)/(1.+k/3*sin(t))
                return atan2((y-center@tangent)*a/r, x*sqrt(a)/r)

            start, end = angle(-.29), angle(.29)
            return EllipticArc(tuple(center), tuple(u), tuple(v), start, end-start)

        low, high = arc(1.), arc(2.)
        p, q, r, t = m.add_points([low.evaluate(0.), high.evaluate(0.),
                                   high.evaluate(1.), low.evaluate(1.)])
        uses = [(m.add_line(p, q), True), (m.add_curve(q, r, high), True),
                (m.add_line(r, t), True), (m.add_curve(p, t, low), False)]
    else:
        # A straight UV segment lifts to a quadratic on this bilinear patch.
        uv = np.array([(.28, .5), (.5, .72), (.72, .5), (.5, .28)])
        xyz = [surface.evaluate(*p) for p in uv]
        ids = m.add_points(xyz)
        uses = []
        for i in range(4):
            j = (i+1)%4
            mid = surface.evaluate(*((uv[i]+uv[j])/2))
            ctrl = 2*mid-.5*(xyz[i]+xyz[j])
            curve = NurbsCurve(2, (0., 0., 0., 1., 1., 1.), (xyz[i], ctrl, xyz[j]))
            uses.append((m.add_curve(ids[i], ids[j], curve), True))
    trim_face(m, face, (tuple(OrientedEdge(e, b) for e, b in uses),))
    m.add_sheet((face,))
    return m, face, surface


@pytest.mark.parametrize("kind", ["cone", "ruled"])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_skew(kind, order):
    m, face, surface = window(kind)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(
        m, target_size=.21 if kind == "cone" else .115, order=order,
        element_policy="all-quad")
    mesh = result.mesh
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert to_dict(m) == before and _support_residual(mesh, surface) < 1.e-9
    assert mesh.hybrid_diagnostics["front"]["faces"][face]["seed_triangulation_backend"] == "annular-grid"
    uv = {n: surface.local_uv(p) for n, p in mesh.nodes.items()}
    step = 2 if order == "quadratic" else 1
    sides = {}
    area = 0.
    for cell in mesh.quads.values():
        assert len(cell) == 4*step
        x, y = np.asarray([uv[n] for n in cell[:4]]).T
        signed = .5*(x @ np.roll(y, -1)-y @ np.roll(x, -1))
        assert signed > 0.
        area += signed
        for i in range(4):
            a, b = cell[i], cell[(i+1)%4]
            mid = cell[i+4] if step == 2 else None
            sides.setdefault(tuple(sorted((a, b))), []).append((a, mid, b))
    expected = 0.
    for index, loop in enumerate((m.faces[face].loop, *m.faces[face].holes)):
        ring = []
        for use in loop:
            chain = mesh.nodes_of_edge[use.edge]
            if not use.forward:
                chain = chain[::-1]
            ring.extend(chain[:-1:step])
            for j in range(0, len(chain)-1, step):
                a, b = chain[j], chain[j+step]
                mid = chain[j+1] if step == 2 else None
                assert sides.pop(tuple(sorted((a, b)))) == [(a, mid, b)]
        x, y = np.asarray([uv[n] for n in ring]).T
        expected += (-1 if index else 1)*abs(x @ np.roll(y, -1)-y @ np.roll(x, -1))/2
    assert area == pytest.approx(expected, rel=0., abs=1.e-9)
    assert all(len(pair) == 2 and pair[0] == pair[1][::-1] for pair in sides.values())
    if kind == "ruled":
        for use in m.faces[face].holes[0][::2]:
            tip = mesh.nodes_of_edge[use.edge][0]
            assert sum(tip in cell[:4] for cell in mesh.quads.values()) == 3


@pytest.mark.parametrize("kind,phase", [("ruled", "quad-first:annular-tip"),
                                         ("cone", "quad-first:surface-ring-refinement")])
def test_cancel(kind, phase):
    m, _, _ = window(kind)
    before = to_dict(m)
    stop = RuntimeError("cancel fitted trim")

    def cancel(stage):
        if stage == phase:
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, target_size=.21 if kind == "cone" else .115,
                                    element_policy="all-quad", cancellation_check=cancel)
    assert caught.value is stop and to_dict(m) == before
