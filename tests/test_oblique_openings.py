from test_oblique_strip import _oblique_shell
from math import cos, sin, hypot, atan2
from statistics import median

import numpy as np
from anygeometry import trim_face, OrientedEdge, to_dict
from anygeometry.exact_curves import EllipticArc
from anymesher import generate_hybrid_mesh_result, MeshError
from anymesher.refinement import Refinement
from anymesher.quality import verify_mesh_quality
import pytest


def _windows(closed=False, inclined=False):
    m, lines = _oblique_shell(closed=closed)
    f = min(m.faces)

    def window(z):
        a, b = .21, .57
        slope = .18 if inclined else 0.
        points = m.add_points([(cos(t), sin(t), h+slope*sin(t))
                               for t, h in ((a,z), (a,z+.47), (b,z+.47), (b,z))])

        def rim(i, j, h, start, end):
            if inclined:
                return m.add_curve(points[i], points[j], EllipticArc(
                    (0., 0., h), (1., 0., 0.), (0., 1., slope), start, end-start))
            mid = m.add_point(cos((a+b)/2), sin((a+b)/2), h)
            return m.add_arc(points[i], mid, points[j])
        return tuple(OrientedEdge(e, True) for e in (
            m.add_line(points[0], points[1]), rim(1, 2, z+.47, a, b),
            m.add_line(points[2], points[3]), rim(3, 0, z, b, a)))
    trim_face(m, f, tuple(window(z) for z in (.7, 1.95)))
    return m, lines


def _assert_shell(m, mesh, order, *, warp_limit=1.e-10):
    assert mesh.quads and not mesh.tris
    quality = verify_mesh_quality(mesh)
    assert quality.ok and quality.max_warp < warp_limit and quality.min_angle > 20.
    assert all(abs(hypot(x, y)-1.) < 1.e-10 for x, y, z in mesh.nodes.values())
    step = 2 if order == "quadratic" else 1
    for face_id, face in m.faces.items():
        sides = {}
        area = 0.
        for e in mesh.elements_of_face[face_id]:
            q = mesh.quads[e]
            points = [mesh.nodes[n] for n in q[:4]]
            theta = np.unwrap([atan2(y, x) for x, y, _ in points])
            z = np.array([p[2] for p in points])
            signed = .5*(theta @ np.roll(z, -1) - z @ np.roll(theta, -1))
            assert signed > 0.
            area += signed
            for i in range(4):
                a, b = q[i], q[(i+1)%4]
                mid = q[i+4] if step == 2 else None
                sides.setdefault(tuple(sorted((a, b))), []).append((a, b, mid))
        expected = 0.
        for index, loop in enumerate((face.loop, *face.holes)):
            rim = []
            for use in loop:
                chain = mesh.nodes_of_edge[use.edge]
                if not use.forward:
                    chain = chain[::-1]
                rim.extend(chain[:-1:step])
                for k in range(0, len(chain)-1, step):
                    a, b = chain[k], chain[k+step]
                    side, = sides.pop(tuple(sorted((a, b))))
                    assert side[2] == (chain[k+1] if step == 2 else None)
            theta = np.unwrap([atan2(mesh.nodes[n][1], mesh.nodes[n][0]) for n in rim])
            z = np.array([mesh.nodes[n][2] for n in rim])
            expected += (1 if not index else -1)*abs(theta @ np.roll(z, -1) - z @ np.roll(theta, -1))/2
        assert area == pytest.approx(expected, rel=0, abs=1.e-10)
        for first, second in sides.values():
            assert first == (second[1], second[0], second[2])


@pytest.mark.parametrize("inclined", [False, True])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_oblique_multiple_openings(inclined, order):
    m, _ = _windows(inclined=inclined)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(
        m, target_size=.2, order=order, element_policy="all-quad",
        refinements=[Refinement(size=.09, radius=.23, center=(.92,.38,1.6))])
    assert to_dict(m) == before
    mesh = result.mesh
    _assert_shell(m, mesh, order)
    near, far = [], []
    for q in mesh.quads.values():
        xyz = np.array([mesh.nodes[n] for n in q[:4]])
        x, y, z = xyz.mean(axis=0)
        angle = atan2(y, x)
        if .21 < angle < .57:
            elevation = z - (.18*y if inclined else 0.)
            assert not any(h < elevation < h+.47 for h in (.7, 1.95))
        size = np.linalg.norm(xyz - np.roll(xyz, -1, axis=0), axis=1).mean()
        if abs(z-1.6) < .2:
            near.append(size)
        elif abs(z-1.6) > 1.:
            far.append(size)
    assert near and far and median(near) < median(far)


def test_periodic_oblique_openings_with_seam_beam():
    m, lines = _windows(closed=True, inclined=True)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(
        m, target_size=.25, order="quadratic", element_policy="all-quad",
        beam_edges=[lines[0]], refinements=[
            Refinement(size=.12, radius=.23, center=(.92,.38,1.6))])
    assert to_dict(m) == before
    mesh = result.mesh
    _assert_shell(m, mesh, "quadratic")
    assert not result.connectivity.issues
    assert {n for e in mesh.elements_of_edge[lines[0]] for n in mesh.beams[e]} == set(
        mesh.nodes_of_edge[lines[0]])


@pytest.mark.parametrize("phase", ["quad-first:cut-grid-sizing", "quad-first:cut-grid-stations"])
def test_cancel_cut_grid(phase):
    m, _ = _windows(inclined=True)
    before = to_dict(m)
    stop = MeshError("stop cut grid")

    def cancel(stage):
        if stage == phase:
            raise stop

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(m, target_size=.2, element_policy="all-quad",
                                    cancellation_check=cancel)
    assert caught.value is stop and to_dict(m) == before


@pytest.mark.parametrize("policy", ["triangle-only", "quad-first"])
def test_graded_opening_model_policy(policy):
    m, _ = _windows(inclined=True)
    before = to_dict(m)
    mesh = generate_hybrid_mesh_result(
        m, target_size=.2, order="quadratic", element_policy=policy,
        refinements=[Refinement(size=.09, radius=.23, center=(.92,.38,1.6))]).mesh
    assert to_dict(m) == before and verify_mesh_quality(mesh).ok
    record = mesh.hybrid_diagnostics["element_policy"]["faces"][min(m.faces)]
    if policy == "triangle-only":
        assert record["method"] == "chart-triangles"
        assert mesh.tris and not mesh.quads and all(len(t) == 6 for t in mesh.tris.values())
    else:
        assert record["method"] == "quad-first" and mesh.quads


def test_graded_openings_mixed_policy_exact_station_ownership():
    m, lines = _windows(closed=True, inclined=True)
    before = to_dict(m)
    first, second, *_, last = sorted(m.faces)
    result = generate_hybrid_mesh_result(
        m, target_size=.25, order="quadratic", element_policy="all-quad",
        face_element_policies={second: "triangle-only", last: "quad-first"},
        beam_edges=[lines[1]], refinements=[
            Refinement(size=.12, radius=.23, center=(.92,.38,1.6))])
    mesh = result.mesh
    assert to_dict(m) == before and verify_mesh_quality(mesh).ok
    assert not result.connectivity.issues
    assert set(mesh.elements_of_face[first]) <= mesh.quads.keys()
    assert set(mesh.elements_of_face[second]) <= mesh.tris.keys()
    assert set(mesh.elements_of_face[last]) <= mesh.quads.keys()
    records = mesh.hybrid_diagnostics["element_policy"]["faces"]
    assert records[second]["method"] == "chart-triangles"
    chain = mesh.nodes_of_edge[lines[1]]
    assert set(chain) == {n for e in mesh.elements_of_edge[lines[1]] for n in mesh.beams[e]}
    for face in (first, second):
        sides = set()
        for e in mesh.elements_of_face[face]:
            q = mesh.shells[e]
            k = len(q)//2
            sides.update((q[i], q[k+i], q[(i+1)%k]) for i in range(k))
        for i in range(0, len(chain)-1, 2):
            side = tuple(chain[i:i+3])
            assert side in sides or side[::-1] in sides


def _notched():
    from math import pi
    from anygeometry import Cylinder, GeometryModel

    m = GeometryModel()
    points, lines = {}, {}
    pitch = pi/4
    levels = [(0., 0., .25), (1., .1, .12), (1.7, .1, .12), (3., .5, 0.)]

    def vertex(i, k):
        key = (i%8, k)
        if key not in points:
            z, x, y = levels[k]
            a = (i%8)*pitch
            points[key] = m.add_point(cos(a), sin(a), z+x*cos(a)+y*sin(a))
        return points[key]

    def edge(a, b):
        i, k = a
        j, l = b
        p, q = vertex(i, k), vertex(j, l)
        if i == j:
            key = tuple(sorted((p, q)))
            if key not in lines:
                lines[key] = m.add_line(p, q)
            e = lines[key]
            return OrientedEdge(e, m.edges[e].start == p)
        z, x, y = levels[k]
        return OrientedEdge(m.add_curve(p, q, EllipticArc(
            (0., 0., z), (1., 0., x), (0., 1., y), i*pitch, (j-i)*pitch)), True)

    faces = []
    for i in range(8):
        j = i+1
        path = [(i,0), (j,0), (j,3), (i,3)]
        if i == 0:
            path.extend([(0,2), (.375,2), (.375,1), (0,1)])
        elif i == 7:
            path[2:2] = [(8,1), (7.625,1), (7.625,2), (8,2)]
        loop = tuple(edge(a, b) for a, b in zip(path, path[1:]+path[:1]))
        surface = Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 5., i*pitch, pitch)
        faces.append(m.add_face_from_loop(loop, surface=surface))
    m.add_sheet(tuple(faces))
    return m


def test_inclined_opening_across_periodic_seam():
    m = _notched()
    before = to_dict(m)
    mesh = generate_hybrid_mesh_result(
        m, target_size=.27, order="quadratic", element_policy="all-quad",
        refinements=[Refinement(size=.13, radius=.42, center=(1, 0, 1.5))]).mesh
    assert to_dict(m) == before
    _assert_shell(m, mesh, "quadratic")
    seam = [z for x, y, z in mesh.nodes.values() if abs(y) < 1.e-12 and x > 0.]
    assert min(seam) < 1.1 and max(seam) > 1.8
    assert all(z <= 1.1+1.e-10 or z >= 1.8-1.e-10 for z in seam)


@pytest.mark.parametrize("change", [False, True])
def test_triangle_grid_stop(change):
    m, _ = _windows(inclined=True)
    before = to_dict(m)
    seen = []
    err = MeshError("stop requested")

    def cancel(phase):
        if phase == "quad-first:triangle-grid":
            seen.append(phase)
            if change:
                m.add_point(12, 13, 14)
            else:
                raise err

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(
            m, target_size=.2, element_policy="triangle-only", cancellation_check=cancel)
    assert len(seen) == 1
    if change:
        assert "changed" in str(caught.value) or "stale" in str(caught.value)
    else:
        assert caught.value is err and before == to_dict(m)


def test_triangle_angle_floor_applies_after_grid():
    m, _ = _windows(inclined=True)
    before = to_dict(m)
    with pytest.raises(MeshError, match="angle"):
        generate_hybrid_mesh_result(
            m, target_size=.2, element_policy="triangle-only", quad_t3_minimum_angle=58.)
    assert before == to_dict(m)
