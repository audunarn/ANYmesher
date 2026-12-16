"""Nonplanar trim ownership on cylindrical material patches."""
from math import asin, cos, sin, pi, sqrt
import pytest
from anymesher.quality import WARP_LIMIT, verify_mesh_quality
from anygeometry import Cylinder, GeometryError, OrientedEdge, plan_intersections, trim_face, to_dict
from anygeometry.exact_curves import CylinderIntersectionCurve
from anymesher import generate_hybrid_mesh_result, MeshError
from anymesher.refinement import Refinement
from test_oblique_strip import _oblique_shell
from test_oblique_openings import _assert_shell


def _branch_window(*, saddle=False, closed=False):
    model, lines = _oblique_shell(saddle=saddle, closed=closed)
    face = min(model.faces)
    support = model.faces[face].surface
    tool = Cylinder((-2., 0., 1.6), (1., 0., 0.), (0., 1., 0.), .85, 4., 0., 2*pi)
    a, b = .18, .59
    p, q, r, s = model.add_points([
        (cos(t), sin(t), 1.6+sign*sqrt(.85**2-sin(t)**2))
        for t, sign in ((a, -1), (a, 1), (b, 1), (b, -1))])
    edges = (model.add_line(p, q), model.add_curve(q, r, CylinderIntersectionCurve(
        support, tool, a, b-a, 1)), model.add_line(r, s),
        model.add_curve(s, p, CylinderIntersectionCurve(support, tool, b, a-b, -1)))
    trim_face(model, face, (tuple(OrientedEdge(e, True) for e in edges),))
    return model, lines, edges


@pytest.mark.parametrize("saddle", [False, True])
def test_branch_window(saddle):
    m, lines, edges = _branch_window(saddle=saddle)
    before = to_dict(m)
    mesh = generate_hybrid_mesh_result(
        m, target_size=.22, order="quadratic", element_policy="all-quad",
        refinements=[Refinement(size=.1, radius=.3, center=(.96,.24,.8))]).mesh
    assert to_dict(m) == before
    _assert_shell(m, mesh, "quadratic")
    for edge, sign in ((edges[1], 1), (edges[3], -1)):
        for n in mesh.nodes_of_edge[edge]:
            x, y, z = mesh.nodes[n]
            assert sign*(z-1.6) > 0 and abs(y*y+(z-1.6)**2-.85**2) < 1.e-10


def _pierced(*, closed=False):
    m, _ = _oblique_shell(closed=closed)
    return m, _pierce_sector(m, min(m.faces), pi/8, 1.6, .22)


def _pierce_sector(m, face, center, z, radius):
    main = m.faces[face].surface
    a, b = center-asin(radius), center+asin(radius)
    axis = (cos(center), sin(center), 0.)
    cross = Cylinder((0.,0.,z), axis, (-sin(center),cos(center),0.), radius, 2., 0., 2*pi)
    p = m.add_points([(cos(t),sin(t),z+h) for t,h in
                      ((a,0.),(center,radius),(b,0.),(center,-radius))])
    angles = [a,center,b,center,a]
    edges = []
    for i in range(4):
        arc = CylinderIntersectionCurve(main,cross,angles[i],angles[i+1]-angles[i],
            1 if i<2 else -1,"right_square" if i%2 else "left_square")
        edges.append(m.add_curve(p[i],p[(i+1)%4],arc))
    trim_face(m,face,(tuple(OrientedEdge(e,True) for e in edges),))
    return edges


@pytest.mark.parametrize("policy", ["all-quad", "quad-first", "triangle-only"])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_pierced(policy, order):
    m, edges = _pierced()
    before = to_dict(m)
    options = dict(target_size=.17, order=order, element_policy=policy,
                   refinements=[Refinement(size=.08, radius=.24, center=(cos(pi/8), sin(pi/8), 1.6))])
    if order == "quadratic":
        try:
            # Independent interior material query away from the aperture.
            m.project_to_face_many(min(m.faces), [(cos(pi/8), sin(pi/8), 1.)])
        except GeometryError as refusal:
            assert "partial_trim_source" in str(refusal)
            with pytest.raises(GeometryError) as caught:
                generate_hybrid_mesh_result(m, **options)
            assert str(caught.value) == str(refusal) and before == to_dict(m)
            return
    mesh = generate_hybrid_mesh_result(m, **options).mesh
    assert before == to_dict(m)
    if policy == "triangle-only":
        assert mesh.tris and not mesh.quads and verify_mesh_quality(mesh).ok
    else:
        _assert_shell(m, mesh, order, warp_limit=WARP_LIMIT)
    for edge in edges:
        for node in mesh.nodes_of_edge[edge]:
            x, y, z = mesh.nodes[node]
            transverse = y*cos(pi/8)-x*sin(pi/8)
            assert abs(transverse**2+(z-1.6)**2-.22**2) < 1.e-10


@pytest.mark.parametrize("phase", ["quad-first:section-graph", "quad-first:annular-grid",
                                   "quad-first:annular-quality", "quad-first:annular-row"])
def test_stop_proposal(phase):
    m, _ = _pierced()
    before = to_dict(m)
    stop = MeshError("cancel")

    def cancel(stage):
        if stage == phase:
            raise stop

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(
            m, target_size=.17, element_policy="all-quad", cancellation_check=cancel,
            refinements=[Refinement(size=.08, radius=.24, center=(cos(pi/8), sin(pi/8), 1.6))])
    assert caught.value is stop and before == to_dict(m)


@pytest.mark.parametrize("neighbor,limit", [
    (None, None), ((1.6, .22), None), ((.9, .18), None), (None, 1.45), ((.9, .18), 1.45),
], ids=["single", "aligned", "offset", "tight", "offset-tight"])
def test_pierced_growth_including_periodic_seams(neighbor, limit):
    import numpy as np

    m, _ = _pierced(closed=True)
    if neighbor is not None:
        _pierce_sector(m, sorted(m.faces)[1], 3*pi/8, *neighbor)
    before = to_dict(m)
    zone = Refinement(size=.08, radius=.24, center=(cos(pi/8), sin(pi/8), 1.6))
    quality = None if limit is None else {"max_element_growth": limit}
    result = generate_hybrid_mesh_result(
        m, target_size=.17, order="linear", element_policy="all-quad", refinements=[zone],
        ring_growth_target=limit or 1.5, quality_options=quality)
    mesh = result.mesh
    assert before == to_dict(m)
    _assert_shell(m, mesh, "linear", warp_limit=WARP_LIMIT)

    # Use the published coordinates and shared node IDs across all sectors.
    # No face-local search metric can establish the cross-sector bound.
    seen = {}
    seams = set()
    shared = {tuple(sorted((a, b))) for edge in m.edges if len(m.faces_using_edge(edge)) == 2
              for chain in [mesh.nodes_of_edge[edge]] for a, b in zip(chain, chain[1:])}
    for face in m.faces:
        for element in mesh.elements_of_face[face]:
            cell = mesh.quads[element]
            xyz = np.array([mesh.nodes[n] for n in cell])
            size = np.linalg.norm(xyz-np.roll(xyz, 1, axis=0), axis=1).mean()
            for a, b in zip(cell, (*cell[1:], cell[0])):
                other, owner = seen.setdefault(tuple(sorted((a, b))), (size, face))
                if owner != face:
                    shared.remove(tuple(sorted((a, b))))
                    seams.add(tuple(sorted((owner, face))))
                assert max(size, other) <= (limit or 1.5)*min(size, other)
    assert not shared and len(seams) == len(m.faces)


@pytest.mark.parametrize("phase", ["quad-first:annular-neighbors", "quad-first:annular-perimeter",
                                   "quad-first:annular-opening-size"])
def test_cancel_periodic_neighbor_sizing(phase):
    m, _ = _pierced(closed=True)
    if phase != "quad-first:annular-neighbors":
        _pierce_sector(m, sorted(m.faces)[1], 3*pi/8, .9, .18)
    before = to_dict(m)
    stop = RuntimeError("stop neighbor sizing")

    def cancel(stage):
        if stage == phase:
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(
            m, target_size=.17, order="linear", element_policy="all-quad", cancellation_check=cancel,
            refinements=[Refinement(size=.08, radius=.24, center=(cos(pi/8), sin(pi/8), 1.6))])
    assert caught.value is stop and to_dict(m) == before


@pytest.mark.parametrize("paired", [False, True], ids=["single", "paired"])
def test_pierced_assembly(paired):
    m, edges = _pierced(closed=True)
    seam = m.faces[min(m.faces)].loop[-1].edge
    if paired:
        first, second = sorted(m.faces)[:2]
        edges += _pierce_sector(m, second, 3*pi/8, .9, .18)
        seam, = (u.edge for u in m.faces[first].loop if second in m.faces_using_edge(u.edge))
    before = to_dict(m)
    options = dict(target_size=.17, order="quadratic", element_policy="all-quad",
                   beam_edges=[seam], refinements=[
                       Refinement(size=.08, radius=.24, center=(cos(pi/8), sin(pi/8), 1.6))])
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
    assert before == to_dict(m)
    _assert_shell(m, mesh, "quadratic", warp_limit=WARP_LIMIT)
    assert not result.connectivity.issues
    assert {n for e in mesh.elements_of_edge[seam] for n in mesh.beams[e]} == set(
        mesh.nodes_of_edge[seam])
    assert all(mesh.nodes_of_edge[e] for e in edges)
    if paired:
        shells = [{n for e in mesh.elements_of_face[f] for n in mesh.quads[e]} for f in (first, second)]
        assert shells[0] & shells[1] == set(mesh.nodes_of_edge[seam])
        assert all(len(mesh.beams[e]) == 3 for e in mesh.elements_of_edge[seam])


def test_graded_strip_preserves_checked_rows():
    m, lines = _oblique_shell()
    result = generate_hybrid_mesh_result(
        m, target_size=.17, order="quadratic", element_policy="all-quad",
        beam_edges=[lines[0]], refinements=[
            Refinement(size=.08, radius=.24, center=(cos(pi/8), sin(pi/8), 1.6))])
    quality = verify_mesh_quality(result.mesh)
    assert quality.ok and quality.max_warp < 1.e-10
    assert not result.connectivity.issues


def test_mutation_during_ring_construction():
    m, _ = _pierced()
    seen = []

    def mutate(stage):
        if stage == "quad-first:annular-grid" and not seen:
            seen.append(stage)
            m.add_point(9., 11., 13.)

    with pytest.raises(MeshError, match="changed|stale"):
        generate_hybrid_mesh_result(
            m, target_size=.17, element_policy="all-quad", cancellation_check=mutate,
            refinements=[Refinement(size=.08, radius=.24, center=(cos(pi/8), sin(pi/8), 1.6))])
    assert seen


def test_intersection_regularization_round_trip():
    import numpy as np
    from anymesher.quad._section_graph import angular_parameters

    model, edges = _pierced()
    for edge in edges:
        curve = model.edges[edge].curve
        t = np.array([0., .03, .21, .5, .85, .99, 1.])
        xyz = model.sample_edge(edge, t)
        theta = np.arctan2(xyz[:, 1], xyz[:, 0])
        fraction = (theta-curve.start_angle)/curve.sweep_angle
        # Use the exact known limits at the singular ends of the inverse.
        fraction[0], fraction[-1] = 0., 1.
        np.testing.assert_allclose(angular_parameters(curve, fraction), t, atol=1.e-12, rtol=0.)
