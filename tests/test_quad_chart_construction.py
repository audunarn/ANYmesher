"""Physical sizing and assembly checks for all-quad owner charts."""
from math import hypot
from statistics import median

import pytest
from anygeometry import GeometryModel, to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher.refinement import Refinement
from test_cylindrical_atlas_binding import _sector_model
from test_curved_native_qualification import _model_face


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("kind", ["square", "triangle"])
def test_local_size_controls_interior_quad_spacing(order, kind):
    model = GeometryModel()
    outline = [(0,0,0),(4,0,0),(4,4,0),(0,4,0)] if kind == "square" else [
        (0,0,0),(4,0,0),(2,4,0)]
    model.add_plate(model.add_points(outline))
    before = to_dict(model)
    mesh = generate_hybrid_mesh_result(
        model, target_size=.5, order=order, element_policy="all-quad",
        refinements=[Refinement(size=.18, radius=.7, center=(2,1.5,0))]).mesh
    assert to_dict(model) == before
    assert mesh.quads and not mesh.tris
    near, far = [], []
    for e in mesh.quads:
        corners = mesh.corners_of(e)
        for a, b in zip(corners, corners[1:]+corners[:1]):
            p, q = mesh.nodes[a], mesh.nodes[b]
            r = hypot((p[0]+q[0])/2-2, (p[1]+q[1])/2-1.5)
            length = hypot(p[0]-q[0], p[1]-q[1])
            if r < .55:
                near.append(length)
            if r > 1.5:
                far.append(length)
    assert near and far and median(near) < .7 * median(far)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("hole", [False, True])
def test_periodic_sector_assembly(order, hole):
    model, _ = _sector_model(hole, rotation=.23)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(model, target_size=.25, order=order,
                                         element_policy="all-quad", certification_mode="strict")
    assert result.certifiable and result.audit_report.certifiable
    mesh = result.mesh
    assert to_dict(model) == before
    assert not mesh.tris and mesh.quads
    assert set(mesh.elements_of_face) == set(model.faces)
    for edge in model.edges:
        owners = model.faces_using_edge(edge)
        for face in owners:
            nodes = {n for e in mesh.elements_of_face[face] for n in mesh.shells[e]}
            assert set(mesh.nodes_of_edge[edge]) <= nodes
    assert max(abs(hypot(p[0],p[1])-1) for p in mesh.nodes.values()) < 1.e-9


@pytest.mark.parametrize("kind", ["cylinder", "cone"])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_four_sided_developed_chart(order, kind):
    model, face, _ = _model_face(kind)
    fixed = {u.edge: 6 for u in model.faces[face].loop}
    mesh = generate_hybrid_mesh_result(model, target_size=.3, order=order, overrides=fixed,
                                       element_policy="all-quad").mesh
    assert not mesh.tris and len(mesh.quads) == 36
    assert all(len(mesh.nodes_of_edge[e]) == (13 if order == "quadratic" else 7) for e in fixed)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("graded", [False, True])
def test_multiple_trimmed_cylinder_openings(order, graded):
    from math import pi
    import numpy as np
    from anygeometry import Cylinder, OrientedEdge, trim_face

    model = GeometryModel()
    surface = Cylinder((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 1., 3., 0., pi/2)

    def loop(coords):
        vertices = model.add_points([surface.evaluate(*p) for p in coords])
        edges = []
        for i, (a, b) in enumerate(zip(coords, coords[1:]+coords[:1])):
            x, y = vertices[i], vertices[(i+1) % len(vertices)]
            if a[1] == b[1]:
                mid = model.add_point(*surface.evaluate((a[0]+b[0])/2, a[1]))
                edge = model.add_arc(x, mid, y)
            else:
                edge = model.add_line(x, y)
            edges.append(OrientedEdge(edge, True))
        return tuple(edges)

    face = model.add_face_from_loop(loop([(0,0),(1,0),(1,1),(0,1)]), surface=surface)
    trim_face(model, face, tuple(loop([(.3,v),(.3,v+.2),(.7,v+.2),(.7,v)])
                                 for v in (.15, .65)))
    model.add_sheet((face,))
    before = to_dict(model)
    controls = [Refinement(size=.12, radius=.3,
                           center=tuple(surface.evaluate(.5, .5)))] if graded else []
    mesh = generate_hybrid_mesh_result(model, target_size=.25, order=order,
                                       refinements=controls, element_policy="all-quad").mesh
    assert to_dict(model) == before
    assert not mesh.tris
    if graded:
        from anymesher.quality import verify_mesh_quality
        assert verify_mesh_quality(mesh).ok
    area = 0.
    for e in mesh.quads:
        xyz = np.array([mesh.nodes[n] for n in mesh.corners_of(e)])
        angle = np.arctan2(xyz[:,1], xyz[:,0])
        z = xyz[:,2]
        area += abs(angle @ np.roll(z, -1) - z @ np.roll(angle, -1))/2
    assert area == pytest.approx(1.5*pi*.84, abs=1.e-10, rel=0)
    assert mesh.hybrid_diagnostics["front"]["faces"][face]["seed_triangulation_backend"] == "chart-grid"
    assert max(abs(hypot(p[0],p[1])-1) for p in mesh.nodes.values()) < 1.e-9


def test_cancel_graded_construction_preserves_model():
    model = GeometryModel()
    model.add_plate(model.add_points([(0,0,0),(4,0,0),(4,4,0),(0,4,0)]))
    before = to_dict(model)

    def cancel(stage):
        if stage == "quad-first:graded-relaxation":
            raise RuntimeError("stop relaxation")

    with pytest.raises(RuntimeError, match="stop relaxation"):
        generate_hybrid_mesh_result(
            model, target_size=.5, element_policy="all-quad", cancellation_check=cancel,
            refinements=[Refinement(size=.18, radius=.7, center=(2,1.5,0))])
    assert to_dict(model) == before


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_crossing_shell_policies_with_coincident_beam(order):
    from anymesher import MeshError
    from test_structural_preparation_hybrid import _crossing_faces

    model, deck, web = _crossing_faces()
    beam = model.add_line(*model.add_points([(-1,0,0), (1,0,0)]))
    options = dict(target_size=.5, order=order, element_policy="all-quad",
                   face_element_policies={web:"triangle-only"}, beam_edges=[beam])
    before = to_dict(model)
    # A successful assembly cannot override a failed audit of the source.
    with pytest.raises(MeshError, match="strict geometry certification"):
        generate_hybrid_mesh_result(model, certification_mode="strict", **options)
    result = generate_hybrid_mesh_result(model, **options)
    mesh = result.mesh
    assert to_dict(model) == before
    assert not result.connectivity.issues
    assert set(mesh.elements_of_face[deck]) <= mesh.quads.keys()
    assert set(mesh.elements_of_face[web]) <= mesh.tris.keys()
    beam_nodes = {n for e in mesh.elements_of_edge[beam] for n in mesh.beams[e]}
    assert len(beam_nodes) == (9 if order == "quadratic" else 5)
    for face in (deck, web):
        assert beam_nodes <= {n for e in mesh.elements_of_face[face] for n in mesh.shells[e]}


def test_periodic_mixed_policy_includes_shared_midsides():
    model, _ = _sector_model(True)
    faces = sorted(model.faces)
    triangle, front = faces[2:4]
    shared, = set(u.edge for u in model.faces[triangle].loop) & {
        u.edge for u in model.faces[front].loop}
    result = generate_hybrid_mesh_result(
        model, order="quadratic", target_size=.25, element_policy="all-quad",
        face_element_policies={triangle:"triangle-only", front:"quad-first"})
    mesh = result.mesh
    assert set(mesh.elements_of_face[triangle]) <= mesh.tris.keys()
    for face in set(faces) - {triangle, front}:
        assert set(mesh.elements_of_face[face]) <= mesh.quads.keys()
    chain = set(mesh.nodes_of_edge[shared])
    for face in (triangle, front):
        assert chain <= {n for e in mesh.elements_of_face[face] for n in mesh.shells[e]}


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_graded_developed_cylinder_keeps_the_seam(order):
    from math import cos, sin
    model, _ = _sector_model(False)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=.25, order=order, element_policy="all-quad",
        refinements=[Refinement(size=.12, radius=.28, center=(cos(.38),sin(.38),1))])
    mesh = result.mesh
    assert not mesh.tris and mesh.quads and to_dict(model) == before
    for edge in model.edges:
        for owner in model.faces_using_edge(edge):
            assert set(mesh.nodes_of_edge[edge]) <= {
                n for e in mesh.elements_of_face[owner] for n in mesh.shells[e]}
    assert max(abs(hypot(p[0],p[1])-1) for p in mesh.nodes.values()) < 1.e-9



@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("kind", ["cone", "ruled", "coons"])
def test_graded_curved_split_respects_physical_size_and_owner(kind, order):
    _check_graded_curved_mesh(kind, order, "triangle-split")


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("kind", ["cone", "ruled", "coons"])
def test_graded_curved_grid_respects_physical_size_and_owner(kind, order):
    _check_graded_curved_mesh(kind, order, "chart-grid")


def _check_graded_curved_mesh(kind, order, backend):
    import numpy as np
    from test_curved_native_qualification import _support_residual

    model, face, surface = _model_face(kind)
    before = to_dict(model)
    center = surface.evaluate(.5, .5)
    # The aligned loop admits a fitted grid until we fix a source chain.
    overrides = {model.faces[face].loop[0].edge: 12} if backend == "triangle-split" else {}
    result = generate_hybrid_mesh_result(
        model, target_size=.3, order=order, element_policy="all-quad",
        overrides=overrides,
        refinements=[Refinement(size=.135, radius=.45, center=tuple(center))])
    mesh = result.mesh
    assert to_dict(model) == before
    assert mesh.quads and not mesh.tris
    assert _support_residual(mesh, surface) < 1.e-9
    assert mesh.hybrid_diagnostics["front"]["faces"][face]["seed_triangulation_backend"] == backend
    near, far = [], []
    for e in mesh.quads:
        corners = mesh.corners_of(e)
        for a, b in zip(corners, corners[1:] + corners[:1]):
            p, q = mesh.nodes[a], mesh.nodes[b]
            distance = np.linalg.norm(.5 * (p + q) - center)
            if distance < .35:
                near.append(np.linalg.norm(p - q))
            if distance > .8:
                far.append(np.linalg.norm(p - q))
    assert near and far and median(near) < median(far)
    sides = {}
    for quad in mesh.quads.values():
        for i in range(4):
            a, b = quad[i], quad[(i + 1) % 4]
            mid = quad[4 + i] if order == "quadratic" else None
            sides.setdefault(tuple(sorted((a, b))), []).append((a, b, mid))
    for edge in model.edges:
        chain = mesh.nodes_of_edge[edge]
        step = 2 if order == "quadratic" else 1
        stride = 2 * step if backend == "triangle-split" else step
        assert (len(chain) - 1) % stride == 0
        for i in range(0, len(chain) - 1, step):
            side, = sides.pop(tuple(sorted((chain[i], chain[i + step]))))
            assert side[2] == (chain[i + 1] if step == 2 else None)
    for first, second in sides.values():
        assert first == (second[1], second[0], second[2])


def _round_opening(direction):
    from math import cos, pi, sin
    from anygeometry import OrientedEdge, trim_face

    model = GeometryModel()
    face = model.add_plate(model.add_points([(0,0,0),(4,0,0),(4,4,0),(0,4,0)]))
    points = model.add_points([(2 + .8*cos(i*pi/4), 2 + direction*.8*sin(i*pi/4), 0.)
                               for i in range(8)])
    edges = [model.add_arc(points[i], points[i+1], points[(i+2) % 8])
             for i in range(0, 8, 2)]
    trim_face(model, face, (tuple(OrientedEdge(e, True) for e in edges),))
    return model, face, edges


@pytest.mark.parametrize("direction", [-1, 1])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("graded", [False, True])
def test_round_opening_keeps_registered_arc_stations(direction, order, graded):
    import numpy as np

    model, face, edges = _round_opening(direction)
    before = to_dict(model)
    controls = [Refinement(size=.2, radius=.6, center=(1.2,2,0))] if graded else []
    mesh = generate_hybrid_mesh_result(model, target_size=.4, order=order,
                                       element_policy="all-quad", refinements=controls).mesh
    assert to_dict(model) == before and mesh.quads and not mesh.tris
    assert mesh.hybrid_diagnostics["front"]["faces"][face]["seed_triangulation_backend"] == "triangle-split"

    def area(nodes):
        x, y = np.array([mesh.nodes[n][:2] for n in nodes]).T
        return .5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))

    step = 2 if order == "quadratic" else 1
    hole = []
    for edge in edges:
        chain = mesh.nodes_of_edge[edge]
        hole.extend(chain[:-1:step])
        assert all(abs(np.linalg.norm(mesh.nodes[n][:2] - 2) - .8) < 1.e-10 for n in chain)
        for i in range(0, len(chain) - 1, step):
            a, b = chain[i], chain[i+step]
            matches = [(cell, j) for cell in mesh.quads.values() for j in range(4)
                       if {cell[j], cell[(j+1) % 4]} == {a, b}]
            (cell, j), = matches
            if step == 2:
                assert cell[j+4] == chain[i+1]
    areas = [area(mesh.corners_of(e)) for e in mesh.quads]
    assert min(areas) > 0
    assert sum(areas) == pytest.approx(16 - abs(area(hole)), abs=1.e-10, rel=0)


def test_cancel_curved_seed_preserves_source():
    model, _, _ = _round_opening(-1)
    before = to_dict(model)
    stop = RuntimeError("stop curved seed")

    def cancel(stage):
        if stage == "quad-first:curved-boundary-seed":
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(model, target_size=.4, element_policy="all-quad",
                                    cancellation_check=cancel)
    assert caught.value is stop and before == to_dict(model)


@pytest.mark.parametrize("order,h", [("linear", .25), ("quadratic", .35)])
def test_graded_periodic_opening_quality(order, h):
    from math import cos, sin, pi
    import numpy as np
    from anymesher.quality import verify_mesh_quality

    angle = .23
    model, _ = _sector_model(True, rotation=angle)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(
        model, target_size=h, order=order, element_policy="all-quad",
        certification_mode="strict", refinements=[
            Refinement(size=.11, radius=.38, center=(cos(angle), sin(angle), 1))])
    assert result.certifiable and result.audit_report.certifiable
    mesh = result.mesh
    assert to_dict(model) == before and mesh.quads and not mesh.tris
    quality = verify_mesh_quality(mesh)
    assert quality.ok and quality.max_warp < 1.e-10
    assert quality.min_angle > 89.99
    for edge in model.edges:
        for owner in model.faces_using_edge(edge):
            assert set(mesh.nodes_of_edge[edge]) <= {
                n for e in mesh.elements_of_face[owner] for n in mesh.shells[e]}
    area = 0.
    near, far = [], []
    for e in mesh.quads:
        xyz = np.array([mesh.nodes[n] for n in mesh.corners_of(e)])
        theta = np.unwrap(np.arctan2(xyz[:, 1], xyz[:, 0]))
        z = xyz[:, 2]
        area += np.ptp(theta)*np.ptp(z)
        (near if abs(z.mean()-1) < .3 else far).append(np.ptp(z))
    assert area == pytest.approx(4*pi-pi/16, abs=1.e-10, rel=0)
    assert median(near) < .8*median(far)


def _graded_split_options(model, face, surface):
    # Fixed source divisions exercise the coarse triangle subdivision on
    # both parametric supports. These counts produce a failed interior star.
    return dict(
        target_size=.4, order="quadratic", element_policy="all-quad",
        overrides={use.edge: count for use, count in
                   zip(model.faces[face].loop, (6, 8, 6, 8), strict=True)},
        refinements=[Refinement(size=.1, radius=.43, center=tuple(surface.evaluate(.32, .7)))])


@pytest.mark.parametrize("kind", ["coons", "ruled"])
def test_graded_split_repairs_interior_stars(kind, monkeypatch):
    import numpy as np
    from anymesher import _child_quality
    from test_curved_native_qualification import _support_residual
    from anymesher.quality import verify_mesh_quality

    repair = _child_quality.repair_children
    moved_interior = []

    def observe_repair(points, quads, fixed, check, *, stage):
        original = np.array(points)
        remaining = repair(points, quads, fixed, check, stage=stage)
        if stage == "quad-first:split" and remaining == 0:
            assert np.array_equal(points[:fixed], original[:fixed])
            moved_interior.append(not np.array_equal(points[fixed:], original[fixed:]))
        return remaining

    monkeypatch.setattr(_child_quality, "repair_children", observe_repair)
    model, face, surface = _model_face(kind)
    before = to_dict(model)
    stages = set()
    mesh = generate_hybrid_mesh_result(
        model, cancellation_check=stages.add, **_graded_split_options(model, face, surface)).mesh
    assert mesh.hybrid_diagnostics["front"]["faces"][face]["seed_triangulation_backend"] == "triangle-split"
    assert any(moved_interior)
    assert "quad-first:split quality repair" in stages
    assert mesh.quads and not mesh.tris and to_dict(model) == before
    assert _support_residual(mesh, surface) < 1.e-9
    assert verify_mesh_quality(mesh).ok


@pytest.mark.parametrize("phase", ["quad-first:graded-grid", "quad-first:split quality repair"])
def test_cancel_graded_chart_work(phase):
    from anymesher import MeshError
    if phase == "quad-first:graded-grid":
        model, _ = _sector_model(True)
        options = dict(target_size=.4, element_policy="all-quad",
                       refinements=[Refinement(size=.1, radius=.43, center=(1, 0, 1))])
    else:
        model, face, surface = _model_face("coons")
        options = _graded_split_options(model, face, surface)
    before = to_dict(model)
    error = MeshError("stop graded chart")

    def cancel(stage):
        if stage == phase:
            raise error

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(model, cancellation_check=cancel, **options)
    assert caught.value is error
    assert to_dict(model) == before
