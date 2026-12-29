"""Automatic's last step: move a few points beside uneven neighbours, never past an ordinary limit."""
from copy import deepcopy
from dataclasses import replace

from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import GeometryModel, to_dict
from anygeometry.generators import cylinder
from anygeometry.surfaces import Plane as PlaneSurface
from anymesher import _growth_point_repair as growth
from anymesher import recovery
from anymesher.errors import MeshError, StructuredQualityRejected
from anymesher.hybrid import _structured_quality_report, generate_hybrid_mesh_result
from anymesher.mesh import Coupling, Mesh
from anymesher.recovery import MeshAutomationOptions, generate_automatic_mesh_result
from anymesher.serialize import mesh_to_dict
from anymesher.structured import StructuredMeshingOptions

OPTIONS = StructuredMeshingOptions()


def panel():
    """Six by three unit cells on one plate."""
    xs = np.arange(7.)
    geometry = GeometryModel()
    corners = geometry.add_points(((0., 0., 0.), (xs[-1], 0., 0.), (xs[-1], 3., 0.), (0., 3., 0.)))
    face = geometry.add_plate(corners)
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision, order="linear")
    node = lambda i, j: 1 + i + 7 * j
    for j in range(4):
        for i, x in enumerate(xs):
            mesh.nodes[node(i, j)] = np.array([x, float(j), 0.])
    element = 100
    for j in range(3):
        for i in range(6):
            mesh.quads[element] = (node(i, j), node(i + 1, j), node(i + 1, j + 1), node(i, j + 1))
            element += 1
    loops = {(0., None): [node(0, j) for j in range(4)], (xs[-1], None): [node(6, j) for j in range(4)],
             (None, 0.): [node(i, 0) for i in range(7)], (None, 3.): [node(i, 3) for i in range(7)]}
    for (edge, body), nodes in zip(sorted(geometry.edges.items()), (
            loops[None, 0.], loops[xs[-1], None], loops[None, 3.], loops[0., None])):
        mesh.nodes_of_edge[edge] = nodes
    mesh.elements_of_face = {face: list(mesh.quads)}
    return geometry, mesh, face


def uneven():
    """Four interior points out of place: two neighbours differ by 1.82, every shape passes."""
    geometry, mesh, face = panel()
    for node, step in {10: (0.39, -0.21), 16: (-0.24, 0.04), 17: (0.3, -0.23), 18: (-0.25, -0.4)}.items():
        mesh.nodes[node] = mesh.nodes[node] + [*step, 0.]
    return geometry, mesh, face


def repair(geometry, mesh, **kwargs):
    quality = _structured_quality_report(mesh, OPTIONS)
    assert not quality["accepted"] and not any(quality["violation_counts"].values())
    return growth.repair_growth_by_moving_points(geometry, mesh, quality, OPTIONS, **kwargs)


def test_uneven_neighbours_are_repaired_within_the_unchanged_limits():
    geometry, mesh, face = uneven()
    before, source = mesh_to_dict(mesh), to_dict(geometry)
    result, quality, record = repair(geometry, mesh)
    assert result is not None and quality["accepted"] and record["committed"]
    assert _structured_quality_report(result, OPTIONS)["accepted"]
    assert mesh_to_dict(mesh) == before and to_dict(geometry) == source
    # Connectivity, ownership and every boundary point are kept.
    assert result.quads == mesh.quads and result.tris == mesh.tris
    assert result.elements_of_face == mesh.elements_of_face and result.nodes_of_edge == mesh.nodes_of_edge
    held = {node for nodes in mesh.nodes_of_edge.values() for node in nodes}
    changed = {node for node in mesh.nodes if not np.array_equal(mesh.nodes[node], result.nodes[node])}
    assert changed == set(record["moved_node_ids"]) and changed and not changed & held
    assert all(result.nodes[node][2] == 0. for node in changed)
    assert record["largest_move"] == max(
        float(np.linalg.norm(result.nodes[n] - mesh.nodes[n])) for n in changed)


def test_the_repair_is_deterministic():
    first, second = repair(*uneven()[:2]), repair(*uneven()[:2])
    assert first[2] == second[2]
    assert {n: tuple(p) for n, p in first[0].nodes.items()} == {n: tuple(p) for n, p in second[0].nodes.items()}


@pytest.mark.parametrize("kind", ["beam", "coupling", "member", "junction", "mapped_grid", "other_surface"])
def test_points_with_another_meaning_never_move(kind):
    geometry, mesh, face = uneven()
    free = [node for node in mesh.nodes if node not in {n for ns in mesh.nodes_of_edge.values() for n in ns}]
    if kind == "beam":
        mesh.beams = {900 + i: pair for i, pair in enumerate(zip(free, free[1:]))}
    elif kind == "coupling":
        mesh.couplings = {900 + n: Coupling.node_to_node(beam_node=n, plate_node=n, eccentricity=(0., 0., 0.))
                          for n in free}
    elif kind == "member":
        mesh.nodes_of_member = {7: list(free)}
    elif kind == "junction":
        mesh.declared_plate_junction_edges = tuple(zip(free, free[1:]))
    elif kind == "mapped_grid":
        mesh.grid_of_face[face] = np.arange(1, 29).reshape(4, 7)
    else:
        mesh.elements_of_face = {face + 50: mesh.elements_of_face[face]}
    patch = growth._Patch(mesh, OPTIONS)
    assert not set(growth._movable(geometry, mesh, patch.incident)) & set(free)


def test_a_mesh_with_another_fault_is_not_touched():
    geometry, mesh, _face = uneven()
    quality = dict(_structured_quality_report(mesh, OPTIONS))
    for change in ({"violation_counts": {"minimum_angle": 1}}, {"accepted": True}, {"growth_violation_count": 0},
                   {"growth_violation_count": growth.MAXIMUM_PAIRS + 1}):
        assert not growth.growth_only(mesh, {**quality, **change})
    assert growth.growth_only(mesh, quality)
    quadratic = deepcopy(mesh)
    quadratic.order = "quadratic"
    assert not growth.growth_only(quadratic, quality)


def test_without_a_free_point_the_mesh_is_refused_as_before():
    geometry, mesh, _face = uneven()
    mesh.nodes_of_member = {7: list(mesh.nodes)}
    result, quality, record = repair(geometry, mesh)
    assert result is None and not quality["accepted"]
    assert not record["committed"] and record["moved_node_ids"] == []


def test_a_trial_that_folds_a_cell_is_turned_down():
    geometry, mesh, _face = uneven()
    patch = growth._Patch(mesh, OPTIONS)
    surface = growth._movable(geometry, mesh, patch.incident)[11][1]
    assert patch.shapes_pass(patch.incident[11]) and patch.hold_sides(11, surface) and patch.sides_kept(11, surface)
    patch.place(11, (0.5, 2.5, 0.))
    assert not patch.shapes_pass(patch.incident[11]) and not patch.sides_kept(11, surface)


def sector(turn=np.pi / 3, at=.25):
    """Part of a short tube: the free point P sits just above the lower rim."""
    from anygeometry.curves import EllipticArc
    from anygeometry.surfaces import Cylinder
    geometry = GeometryModel()
    surface = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., .2, 0., turn)
    a, b, c, d = corners = [geometry.add_point(*surface.evaluate(u, v)) for u, v in ((0, 0), (1, 0), (1, 1), (0, 1))]
    arc = lambda p, q, z: geometry.add_curve(p, q, EllipticArc((0., 0., z), (1., 0., 0.), (0., 1., 0.), 0., turn))
    loop = (arc(a, b, 0.), geometry.add_line(b, c), arc(d, c, .2), geometry.add_line(a, d))
    face = geometry.add_face(loop, corners=(0, 1, 2, 3), surface=surface)
    p, q = 11, 12
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision, order="linear",
                nodes={**{v: np.array(geometry.vertex_position(v)) for v in corners},
                       p: surface.evaluate(at, .01), q: surface.evaluate(at, 1.)},
                quads={20: (a, p, q, d), 21: (p, b, c, q)}, tris={22: (a, b, p)},
                node_of_vertex={v: v for v in corners}, elements_of_face={face: [20, 21, 22]},
                nodes_of_edge={loop[0]: [a, b], loop[1]: [b, c], loop[2]: [d, q, c], loop[3]: [a, d]})
    return geometry, mesh, p, surface


LOOSE = dict(minimum_scaled_jacobian=.001, maximum_aspect_ratio=100., minimum_angle=.5, maximum_angle=179.5,
             maximum_warpage=1.)


def test_a_point_never_leaves_a_curved_face_either():
    """Every way of moving P over the lower rim is turned down, and up is allowed."""
    geometry, mesh, p, surface = sector()
    patch = growth._Patch(mesh, StructuredMeshingOptions(quality_policy=LOOSE))
    movable = growth._movable(geometry, mesh, patch.incident)
    assert list(movable) == [p] and patch.hold_sides(p, surface)
    for v, kept in ((.02, True), (.5, True), (0., False), (-.01, False), (-.45, False)):
        patch.place(p, tuple(surface.evaluate(.29, v)))
        assert patch.sides_kept(p, surface) is kept


@pytest.mark.parametrize("at, limit", [(.25, 3.07), (.4, 2.4)])
def test_a_point_beside_a_cell_wider_than_a_quarter_turn_stays(at, limit):
    geometry, mesh, p, surface = sector(2 * np.pi / 3, at)
    options = StructuredMeshingOptions(max_element_growth=limit, quality_policy=LOOSE)
    quality = _structured_quality_report(mesh, options)
    assert growth.growth_only(mesh, quality)
    assert not growth._Patch(mesh, options).hold_sides(p, surface)
    result, _quality, record = growth.repair_growth_by_moving_points(geometry, mesh, quality, options)
    assert result is None and record["moved_node_ids"] == []


def test_the_geometry_decides_whether_a_moved_point_is_on_the_face(monkeypatch):
    geometry, mesh, p, surface = sector()
    face = next(iter(geometry.faces))
    assert growth._inside(geometry, mesh, face, surface.evaluate(.4, .5), {})
    assert not growth._inside(geometry, mesh, face, surface.evaluate(.4, -.05), {})
    geometry, mesh, _face = uneven()
    monkeypatch.setattr(growth, "_inside", lambda *args: False)
    assert repair(geometry, mesh)[0] is None


def bowed(curve=None):
    """A plate whose lower edge bows up into it: the free point P sits just above the top of the bow."""
    geometry = GeometryModel()
    a, b, c, d = corners = geometry.add_points(((0., 0., 0.), (2., 0., 0.), (2., .7, 0.), (0., .7, 0.)))
    bow = geometry.add_arc(a, geometry.add_point(1., .14, 0.), b) if curve is None else geometry.add_curve(a, b, curve)
    loop = (bow, geometry.add_line(b, c),
            geometry.add_line(c, d), geometry.add_line(d, a))
    face = geometry.add_face(loop, corners=(0, 1, 2, 3), surface=PlaneSurface((0., 0., 0.), (2., 0., 0.), (0., .7, 0.)))
    p, q = 11, 12
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision, order="linear",
                nodes={**{v: np.array(geometry.vertex_position(v)) for v in corners},
                       p: np.array((1., .16, 0.)), q: np.array((1., .7, 0.))},
                quads={20: (a, p, q, d), 21: (p, b, c, q)}, tris={22: (a, b, p)},
                node_of_vertex={v: v for v in corners}, elements_of_face={face: [20, 21, 22]},
                nodes_of_edge={loop[0]: [a, b], loop[1]: [b, c], loop[2]: [c, q, d], loop[3]: [d, a]})
    return geometry, mesh, face, p


def test_a_point_never_slips_between_the_mesh_and_a_curved_edge():
    geometry, mesh, _face, p = bowed()
    options = StructuredMeshingOptions(max_element_growth=1.6, quality_policy=LOOSE)
    quality = _structured_quality_report(mesh, options)
    assert growth.growth_only(mesh, quality)
    result, _quality, _record = growth.repair_growth_by_moving_points(geometry, mesh, quality, options)
    point = (mesh if result is None else result).nodes[p]
    middle = .14 - (1. + .14 ** 2) / .28  # the centre of the bow
    assert np.hypot(point[0] - 1., point[1] - middle) > .14 - middle


def test_a_point_in_line_with_a_corner_is_not_lost_between_two_edges():
    """The upper edge is split at Q, straight to the left and an arc to the right that ends one digit beside Q."""
    geometry = GeometryModel()
    a, b, c, q, d = corners = geometry.add_points(
        ((0., 0., 0.), (2., 0., 0.), (2., .7, 0.), (1., .7, 0.), (0., .7, 0.)))
    loop = (geometry.add_arc(a, geometry.add_point(1., .14, 0.), b), geometry.add_line(b, c),
            geometry.add_arc(c, geometry.add_point(1.25, .705, 0.), q), geometry.add_line(q, d), geometry.add_line(d, a))
    face = geometry.add_face(loop, corners=(0, 1, 2, 4), surface=PlaneSurface((0., 0., 0.), (2., 0., 0.), (0., .7, 0.)))
    p = 101
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision, order="linear",
                nodes={**{v: np.array(geometry.vertex_position(v)) for v in corners}, p: np.array((1., .16, 0.))},
                quads={20: (a, p, q, d), 21: (p, b, c, q)}, tris={22: (a, b, p)},
                node_of_vertex={v: v for v in corners}, elements_of_face={face: [20, 21, 22]},
                nodes_of_edge={loop[0]: [a, b], loop[1]: [b, c], loop[2]: [c, q], loop[3]: [q, d], loop[4]: [d, a]})
    outlines = {}
    for y, on in ((.03, False), (.13, False), (.4, True), (.8, False)):
        assert growth._inside(geometry, mesh, face, (1., y, 0.), outlines) is on, y
    options = StructuredMeshingOptions(max_element_growth=1.6, quality_policy=LOOSE)
    quality = _structured_quality_report(mesh, options)
    assert growth.growth_only(mesh, quality)
    result, _quality, _record = growth.repair_growth_by_moving_points(geometry, mesh, quality, options)
    assert result is None or result.nodes[p][1] > .14


def test_a_point_in_line_with_a_corner_of_a_pipe_rim_is_on_it():
    from anygeometry.curves import EllipticArc
    from anygeometry.surfaces import Cylinder
    geometry = GeometryModel()
    surface = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 4., 0., .8)
    a, b, c, m, d = [geometry.add_point(*surface.evaluate(x, y)) for x, y in ((0, 0), (1, 0), (1, 1), (.5, 1), (0, 1))]
    arc = lambda p, q, z, start, sweep: geometry.add_curve(p, q, EllipticArc(
        (0., 0., z), (1., 0., 0.), (0., 1., 0.), start, sweep))
    loop = (arc(a, b, 0., 0., .8), geometry.add_line(b, c), arc(m, c, 4., .4, .4), arc(d, m, 4., 0., .4), geometry.add_line(a, d))
    face = geometry.add_face(loop, corners=(0, 1, 2, 4), surface=surface)
    outlines = {}
    for angle in (.4, np.nextafter(.4, 0.), np.nextafter(.4, 1.), .3, .5):
        point = lambda z: (np.cos(angle), np.sin(angle), z)
        assert growth._inside(geometry, Mesh(), face, point(2.), outlines)
        assert not growth._inside(geometry, Mesh(), face, point(4.5), outlines)
        assert not growth._inside(geometry, Mesh(), face, point(-.5), outlines)


def test_two_edges_that_meet_above_a_point_meet_at_one_height():
    geometry = GeometryModel()
    a, b, c = geometry.add_points(((10., 100., 0.), (0., .1, 0.), (10., -10., 0.)))
    edges = geometry.add_line(a, b), geometry.add_line(b, c), geometry.add_arc(c, geometry.add_points(((10.2, 45., 0.),))[0], a)
    face = geometry.add_face(edges, surface=PlaneSurface((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision, order="linear")
    outline = growth._Outline(geometry, mesh, face)
    for below in (np.nextafter(.1, 0.), .05):
        assert not outline.holds(np.array([0., below, 0.]))
    assert outline.holds(np.array([5., 10., 0.]))


def test_no_point_moves_on_a_face_with_an_edge_that_samples_can_miss():
    """A notch in a free-form edge, narrower than the samples; a point went .066 below its top."""
    from anygeometry.nurbs import NurbsCurve
    notch = NurbsCurve(1, (0., 0., .508, .512, .516, 1., 1.),
                       ((0., 0., 0.), (.99, 0., 0.), (1., .14, 0.), (1.01, 0., 0.), (2., 0., 0.)))
    geometry, mesh, _face, _p = bowed(notch)
    options = StructuredMeshingOptions(max_element_growth=1.6, quality_policy=LOOSE)
    quality = _structured_quality_report(mesh, options)
    assert growth.growth_only(mesh, quality)
    result, _quality, record = growth.repair_growth_by_moving_points(geometry, mesh, quality, options)
    assert result is None and record["moved_node_ids"] == []


def test_only_curves_that_follow_their_samples_are_judged():
    """The bend between two samples is under half the distance between them, up to the flattest ellipse allowed."""
    from anygeometry.curves import EllipticArc
    for flat in (1., .3, .1, .06, .05, .01):
        curve = EllipticArc((0., 0., 0.), (1., .2, 0.), (0., flat, 0.))
        allowed = growth._follows(curve, 32)
        t = np.linspace(0., 1., 32 * 64 + 1)
        fine = curve.evaluate(t)
        worst = 0.
        for k in range(32):
            piece = fine[64 * k:64 * (k + 1) + 1]
            along = piece[-1] - piece[0]
            away = np.cross(piece - piece[0], along) / np.linalg.norm(along)
            worst = max(worst, np.max(np.linalg.norm(away, axis=1)) / np.linalg.norm(along))
        assert allowed is (flat >= .06)
        assert not allowed or worst < .5
    assert not growth._follows(object(), 32)


def test_the_true_edges_of_a_plate_decide_what_is_on_it():
    geometry, mesh, face, _p = bowed()
    # Closer to the curve than a thirty-second of an element side is too close to tell.
    outlines = {}
    for x, y, on in ((1., .21, True), (1., .16, False), (1., .13, False), (1., .04, False), (.1, .3, True), (1.9, .69, True),
                     (1., .8, False), (-.1, .3, False), (.05, .012, False), (.05, .1, True)):
        assert growth._inside(geometry, mesh, face, (x, y, 0.), outlines) is on, (x, y)
    # Away from the unit patch of its Plane as well, and around a round hole.
    geometry = GeometryModel()
    corners = geometry.add_points(((0., 0., 0.), (6., 0., 0.), (6., 4., 0.), (0., 4., 0.)))
    ring = geometry.add_points(((3., 2., 0.), (4., 2., 0.)))
    over, under = geometry.add_point(3.5, 2.5, 0.), geometry.add_point(3.5, 1.5, 0.)
    outer = [geometry.add_line(p, q) for p, q in zip(corners, corners[1:] + corners[:1])]
    hole = [geometry.add_arc(ring[0], over, ring[1]), geometry.add_arc(ring[1], under, ring[0])]
    loops = [tuple(SimpleNamespace(edge=edge) for edge in loop) for loop in (outer, hole)]
    plate = SimpleNamespace(loop=loops[0], holes=loops[1:], surface=PlaneSurface((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    geometry = SimpleNamespace(faces={1: plate}, edges=geometry.edges, vertices=geometry.vertices,
                               sample_edge=geometry.sample_edge)
    outlines = {}
    for x, y, on in ((3.5, 2., False), (3.5, 2.49, False), (3.5, 2.6, True), (5.9, 3.9, True), (.1, .1, True), (6.1, 2., False)):
        assert growth._inside(geometry, Mesh(), 1, (x, y, 0.), outlines) is on, (x, y)


@pytest.mark.parametrize("start", [0., 1., -np.pi])
def test_the_true_edges_of_a_tube_decide_what_is_on_it(start):
    """Rims, a hole and the seam anywhere around it: straight up an odd number of edges is crossed."""
    from anygeometry.surfaces import Cylinder
    surface = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 4., start, 2 * np.pi)
    at = lambda angle, z: np.array((np.cos(angle), np.sin(angle), z))
    around = np.linspace(0., 2 * np.pi, 400)
    hole = np.arcsin(.3 * np.cos(around))
    loops = [np.array([at(a, 0.) for a in around]), np.array([at(a, 4.) for a in around]),
             np.array([at(h, 2. + .3 * np.sin(a)) for h, a in zip(hole, around)])]
    outline = object.__new__(growth._Outline)
    outline.surface = surface
    ends = [np.concatenate([loop[:-1] for loop in loops]), np.concatenate([loop[1:] for loop in loops])]
    outline.bent, outline.flat = ends, [np.array([surface.local_uv(p) for p in part]) for part in ends]
    for angle, z, on in ((0., 2., False), (0., 1., True), (0., 3., True), (.2, 2., False), (.5, 2., True), (3., 2., True),
                         (-3., .2, True), (0., 2.28, False), (0., 2.35, True), (1., 4.1, False), (1., -.1, False),
                         (start, 1., True), (np.pi, 3., True), (0., 2.3, False), (1., 3.999, False)):
        assert outline.holds(at(angle, z)) is on, (angle, z)


def test_the_seam_of_a_full_tube_is_no_edge():
    geometry = cylinder(1.0, 4.0)
    surface = next(iter(geometry.faces.values())).surface
    turn = 2 * np.pi / abs(surface.sweep_angle)
    mesh = Mesh(order="linear", quads={1: (1, 2, 3, 4)},
                nodes={n: surface.evaluate(u * turn, v) for n, u, v in ((1, .98, .1), (2, .02, .1), (3, .02, .2), (4, .98, .2))})
    patch = growth._Patch(mesh, OPTIONS)
    assert patch.hold_sides(1, surface) and patch.sides_kept(1, surface)


def test_cancellation_is_seen_between_pairs():
    def stop(phase):
        assert phase == "uneven neighbour repair"
        return True
    with pytest.raises(MeshError, match="cancelled"):
        repair(*uneven()[:2], cancellation_check=stop)


def test_points_on_a_cylinder_stay_on_it():
    geometry = cylinder(1.0, 4.0)
    surface = next(iter(geometry.faces.values())).surface
    start = surface.evaluate(0.3, 0.4)
    for first, second in ((0.02, 0.), (0., -0.03), (0.02, 0.02)):
        moved = growth._moved(surface, start, first, second)
        offset = moved - surface.origin
        radial = offset - (offset @ surface.axis) * surface.axis
        assert np.linalg.norm(radial) == pytest.approx(surface.radius, rel=1e-14)
        assert np.linalg.norm(moved - start) == pytest.approx(np.hypot(first, second), rel=1e-3)


def test_the_candidate_with_the_fewest_pairs_is_chosen(monkeypatch):
    monkeypatch.setattr(growth, "growth_only", lambda mesh, quality: quality["growth_violation_count"] > 0)
    q = lambda count: {"growth_violation_count": count}
    assert growth.best_stage((("a", 0, q(9)), ("b", 0, q(2)), ("c", 0, q(2)))) == "b"
    assert growth.best_stage((("a", 0, q(0)),)) is None


def test_a_point_never_leaves_the_plate_however_loose_the_shape_limits():
    """Moving P below the lower edge would even out the sizes and turn the triangle over."""
    geometry = GeometryModel()
    corners = geometry.add_points(((0., 0., 0.), (2., 0., 0.), (2., .7, 0.), (0., .7, 0.)))
    face = geometry.add_plate(corners)
    a, b, c, d = corners
    p, q = 11, 12
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision, order="linear",
                nodes={**{v: np.array(geometry.vertex_position(v)) for v in corners},
                       p: np.array([1., .03, 0.]), q: np.array([1., .7, 0.])},
                quads={20: (a, p, q, d), 21: (p, b, c, q)}, tris={22: (a, b, p)},
                node_of_vertex={v: v for v in corners}, elements_of_face={face: [20, 21, 22]})
    for edge, body in geometry.edges.items():
        ends = [body.start, body.end]
        mesh.nodes_of_edge[edge] = [ends[0], q, ends[1]] if set(ends) == {c, d} else ends
    options = StructuredMeshingOptions(max_element_growth=1.5, quality_policy=dict(
        minimum_scaled_jacobian=.001, maximum_aspect_ratio=100., minimum_angle=.5, maximum_angle=179.5,
        maximum_warpage=.1))
    quality = _structured_quality_report(mesh, options)
    assert growth.growth_only(mesh, quality)
    patch, movable = growth._Patch(mesh, options), None
    movable = growth._movable(geometry, mesh, patch.incident)
    assert list(movable) == [p]
    for pair in quality["growth_violation_pairs"]:
        growth._relax(patch, movable, tuple(pair[:2]), lambda node, point: True)
    assert patch.nodes[p][1] > 0.
    result, _quality, _record = growth.repair_growth_by_moving_points(geometry, mesh, quality, options)
    assert result is None or result.nodes[p][1] > 0.


def test_pairs_the_report_accepts_do_not_crowd_out_the_repair():
    """Ratios within the report's own rounding margin are no pairs to repair."""
    geometry, mesh, face = uneven()
    corners = geometry.add_points(((10., 0., 0.), (500., 0., 0.), (500., 1., 0.), (10., 1., 0.)))
    strip = geometry.add_plate(corners)
    xs = 10. + np.concatenate(([0.], np.cumsum([1., 2.] * 131)))
    mesh.quads = {**{500 + e: body for e, body in mesh.quads.items()}}
    mesh.elements_of_face[face] = list(mesh.quads)
    for i, x in enumerate(xs):
        mesh.nodes[1000 + i], mesh.nodes[2000 + i] = np.array([x, 0., 0.]), np.array([x, 1., 0.])
    added = {1 + i: (1000 + i, 1001 + i, 2001 + i, 2000 + i) for i in range(len(xs) - 1)}
    mesh.quads = {**added, **mesh.quads}
    mesh.elements_of_face[strip] = list(added)
    mesh.nodes_of_edge[max(geometry.edges)] = [n for n in mesh.nodes if n >= 1000]
    options = StructuredMeshingOptions(max_element_growth=float(np.nextafter(1.5, 0.)) / 1.01)
    quality = _structured_quality_report(mesh, options)
    assert growth.growth_only(mesh, quality) and quality["growth_violation_count"] < 10
    assert growth.repair_growth_by_moving_points(geometry, mesh, quality, options)[0] is not None


def test_the_work_of_a_round_is_bounded_by_the_reported_pairs(monkeypatch):
    """Many pairs between the plain and the effective limit are allowed and stay out of the queue."""
    widths = [1., 2.01] * 70
    widths[71] = 2.04
    xs = np.concatenate(([0.], np.cumsum(widths)))
    n = len(xs)
    geometry = GeometryModel()
    corners = geometry.add_points(((0., 0., 0.), (xs[-1], 0., 0.), (xs[-1], 3., 0.), (0., 3., 0.)))
    face = geometry.add_plate(corners)
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision, order="linear")
    mesh.nodes = {1 + i + n * j: np.array([x, float(j), 0.]) for j in range(4) for i, x in enumerate(xs)}
    mesh.quads = {1 + i + (n - 1) * j: (1 + i + n * j, 2 + i + n * j, 2 + i + n * (j + 1), 1 + i + n * (j + 1))
                  for j in range(3) for i in range(n - 1)}
    mesh.elements_of_face = {face: list(mesh.quads)}
    mesh.nodes_of_edge = {edge: [node for node in mesh.nodes if (node - 1) // n in (0, 3) or (node - 1) % n in (0, n - 1)]
                          for edge in geometry.edges}
    quality = _structured_quality_report(mesh, OPTIONS)
    assert quality["growth_violation_count"] == 6
    queued, relax = [], growth._relax
    monkeypatch.setattr(growth, "_relax", lambda *args: queued.append(args[2]) or relax(*args))
    growth.repair_growth_by_moving_points(geometry, mesh, quality, OPTIONS)
    assert set(queued[:6]) == {tuple(pair[:2]) for pair in quality["growth_violation_pairs"]}
    assert len(queued) <= 6 * growth.MAXIMUM_ROUNDS


# --- Automatic -------------------------------------------------------------------------------------------------

def refused(stage="structured"):
    error = StructuredQualityRejected("uneven neighbours")
    error._growth_repair = stage
    return error


def scripted(monkeypatch, outcomes):
    calls = []

    def generate(geometry, **options):
        calls.append(options)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", generate)
    return calls


def plate():
    geometry = GeometryModel()
    geometry.add_plate(geometry.add_points(((0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (0., 1., 0.))))
    return geometry


def quality_refusal():
    error = MeshError("explicit mesh quality policy failed")
    error._requested_quality_rejection = True
    return error


@pytest.mark.parametrize("last", [StructuredQualityRejected("no native mesh"), quality_refusal()])
def test_automatic_asks_for_the_repair_only_after_every_method(monkeypatch, last):
    geometry = plate()
    made = generate_hybrid_mesh_result(plate(), target_size=0.5)
    made.mesh.hybrid_diagnostics["growth_point_repair"] = {"committed": True}
    calls = scripted(monkeypatch, [refused("fallback"), last, made])
    result = generate_automatic_mesh_result(geometry, target_size=0.5)
    assert result.status == "ready" and len(calls) == 3
    assert [call.get("_growth_repair") for call in calls] == [None, None, "fallback"]
    assert result.attempts[-1] == {"method": "auto", "status": "selected", "repair": "growth_points"}
    assert [(item["method"], item["status"]) for item in result.attempts] == [
        ("auto", "rejected"), ("native", "rejected"), ("auto", "selected")]
    assert result.attempts[1]["reason"] == str(last)


def test_a_mesh_without_a_repair_is_not_published_as_one(monkeypatch):
    first = refused()
    scripted(monkeypatch, [first, StructuredQualityRejected("no native mesh"),
                           generate_hybrid_mesh_result(plate(), target_size=0.5)])
    with pytest.raises(StructuredQualityRejected) as caught:
        generate_automatic_mesh_result(plate(), target_size=0.5)
    assert caught.value is first


def test_limits_tightened_on_the_way_keep_the_refusal():
    structured = {"max_element_growth": 1.6}

    def tighten(phase):
        if phase == "source geometry validation":
            structured["max_element_growth"] = 1.4

    with pytest.raises(MeshError, match="explicit mesh quality policy failed"):
        generate_automatic_mesh_result(
            big_ell(), target_size=.85, structured_options=structured, quality_options={"max_element_growth": 1.4},
            structural_preparation={"declare_missing_owners": True}, cancellation_check=tighten)


def test_a_method_that_works_leaves_the_repair_unused(monkeypatch):
    made = generate_hybrid_mesh_result(plate(), target_size=0.5)
    calls = scripted(monkeypatch, [refused(), made])
    result = generate_automatic_mesh_result(plate(), target_size=0.5)
    assert result.status == "ready" and len(calls) == 2
    assert all("repair" not in attempt for attempt in result.attempts)


@pytest.mark.parametrize("last", [StructuredQualityRejected("no native mesh"), quality_refusal()])
@pytest.mark.parametrize("outcome", [StructuredQualityRejected("still uneven"), MeshError("bad after repair")])
def test_a_failed_repair_keeps_the_refusal_of_today(monkeypatch, last, outcome):
    first = refused()
    scripted(monkeypatch, [first, last, outcome])
    with pytest.raises(MeshError) as caught:
        generate_automatic_mesh_result(plate(), target_size=0.5)
    assert caught.value is (first if isinstance(last, StructuredQualityRejected) else last)


def test_strict_automatic_never_repairs(monkeypatch):
    calls = scripted(monkeypatch, [refused()])
    with pytest.raises(StructuredQualityRejected):
        generate_automatic_mesh_result(plate(), target_size=0.5, automation=MeshAutomationOptions(strict_method=True))
    assert len(calls) == 1


def test_cancelling_during_the_repair_is_reported_as_such(monkeypatch):
    from anymesher._stage_cancellation import _StageCancelled
    scripted(monkeypatch, [refused(), StructuredQualityRejected("no native mesh"), _StageCancelled("stopped")])
    with pytest.raises(_StageCancelled):
        generate_automatic_mesh_result(plate(), target_size=0.5)


# --- Whole meshes, with a tighter growth limit so that small plates need the repair ------------------------------

def ell():
    geometry = GeometryModel()
    geometry.add_plate(geometry.add_points(
        ((0., 0., 0.), (3., 0., 0.), (3., .7, 0.), (1.1, .7, 0.), (1.1, 3., 0.), (0., 3., 0.))))
    return geometry


def crossed():
    geometry = GeometryModel()
    geometry.add_plate(geometry.add_points(((0., 0., 0.), (3., 0., 0.), (2.4, 1.7, 0.), (.3, 2., 0.))))
    geometry.add_plate(geometry.add_points(((1., 0., 0.), (1.7, 1.2, 0.), (1.7, 1.2, 1.), (1., 0., 1.))))
    return geometry


@pytest.mark.parametrize("size, stage", [(0.25, "structured"), (0.4, "growth_limited")])
def test_a_refused_mesh_is_made_again_within_every_limit(size, stage):
    options = {"max_element_growth": 1.2}
    with pytest.raises(StructuredQualityRejected) as caught:
        generate_hybrid_mesh_result(ell(), target_size=size, structured_options=options)
    assert caught.value._growth_repair == stage
    result = generate_hybrid_mesh_result(ell(), target_size=size, structured_options=options, _growth_repair=stage)
    record = result.mesh.hybrid_diagnostics["growth_point_repair"]
    assert record["committed"] and record["candidate"] == stage and record["moved_node_ids"]
    assert _structured_quality_report(result.mesh, StructuredMeshingOptions.create(options))["accepted"]
    assert len(result.mesh.quads) > len(result.mesh.tris)
    refused_layout = result.mesh.structural_preparation["structured_layout"]["quality"].get("rejected_candidate")
    assert (refused_layout is not None) == (stage == "growth_limited")
    assert refused_layout is None or refused_layout["growth_violation_pairs"]
    from _renumbering import check_renumbering
    assert "hybrid_diagnostics.growth_point_repair.moved_node_ids[]" in check_renumbering(result.mesh)


def test_a_repair_that_does_not_reach_the_limits_is_refused():
    options = {"max_element_growth": 1.3}
    with pytest.raises(StructuredQualityRejected, match="did not repair it"):
        generate_hybrid_mesh_result(crossed(), target_size=0.4, structured_options=options,
                                    _growth_repair="structured")


def test_automatic_keeps_the_mesh_of_another_method():
    result = generate_automatic_mesh_result(ell(), target_size=0.25, structured_options={"max_element_growth": 1.2})
    assert result.attempts[-1] == {"method": "native", "status": "selected"}
    assert "growth_point_repair" not in result.result.mesh.hybrid_diagnostics


def big_ell():
    geometry = GeometryModel()
    geometry.add_plate(geometry.add_points(
        ((0., 0., 0.), (5., 0., 0.), (5., 2., 0.), (2., 2., 0.), (2., 4., 0.), (0., 4., 0.))))
    return geometry


@pytest.mark.parametrize("qualified", [False, True])
def test_automatic_publishes_the_repaired_mesh_with_every_admission(qualified):
    limits = {"max_element_growth": 1.4}
    result = generate_automatic_mesh_result(
        big_ell(), target_size=.85, structured_options=limits, quality_options=dict(limits), qualified_s3=qualified,
        structural_preparation={"declare_missing_owners": True})
    assert result.status == "ready" and result.attempts[-1].get("repair") == "growth_points"
    mesh = result.result.mesh
    assert _structured_quality_report(mesh, StructuredMeshingOptions.create(limits))["accepted"]
    if qualified:
        assert mesh.structural_preparation["qualified_s3"]["status"] in ("ADMITTED", "NOT_APPLICABLE_NO_TRIANGLES")


@pytest.mark.parametrize("stage", ["structured", "fallback", "growth_limited"])
def test_a_repaired_mesh_is_admitted_anew_when_it_was_admitted_early(monkeypatch, stage):
    """S3 preparation itself may leave the uneven neighbours that the repair then removes."""
    from anymesher import hybrid
    judge, options, calls = hybrid._structured_quality_report, {"max_element_growth": 1.4}, []

    def first_look_is_fine(mesh, limits):
        calls.append(limits)
        return judge(mesh, replace(limits, max_element_growth=9.) if len(calls) == 1 else limits)

    monkeypatch.setattr(hybrid, "_structured_quality_report", first_look_is_fine)
    mesh = generate_hybrid_mesh_result(big_ell(), target_size=.85, structured_options=options, qualified_s3=True,
                                       structural_preparation={"declare_missing_owners": True},
                                       _growth_repair=stage).mesh
    assert mesh.tris and "growth_point_repair" in mesh.hybrid_diagnostics
    record = mesh.structural_preparation["qualified_s3"]
    assert record["status"] == "ADMITTED" and sorted(record["element_ids"]) == sorted(mesh.tris)
    assert judge(mesh, StructuredMeshingOptions.create(options))["accepted"]


def test_a_repaired_mesh_can_be_given_permanent_numbers():
    from anymesher.regional_update import remap_mesh_ids
    limits, geometry = {"max_element_growth": 1.2}, GeometryModel()
    geometry.add_plate(geometry.add_points(
        ((0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (1., 1., 0.), (1., 2., 0.), (0., 2., 0.))))
    result = generate_automatic_mesh_result(geometry, target_size=.4, structured_options=limits,
                                            quality_options=dict(limits),
                                            structural_preparation={"declare_missing_owners": True})
    mesh = result.result.mesh
    record = mesh.hybrid_diagnostics["growth_point_repair"]
    assert record["candidate"] == "structured" and record["moved_node_ids"]
    nodes = {node: 5000 - node for node in mesh.nodes}
    elements = {element: 9000 - element for element in (*mesh.quads, *mesh.tris, *mesh.beams)}
    made = remap_mesh_ids(mesh, nodes, elements)
    moved = made.hybrid_diagnostics["growth_point_repair"]["moved_node_ids"]
    assert moved == sorted(nodes[node] for node in record["moved_node_ids"])
    assert made.hybrid_diagnostics["automation"]["attempts"][-1]["repair"] == "growth_points"
    good = mesh.hybrid_diagnostics

    def refused_with(change):
        mesh.hybrid_diagnostics = {**good, "growth_point_repair": deepcopy(good["growth_point_repair"]),
                                   "automation": deepcopy(good["automation"])}
        change(mesh.hybrid_diagnostics)
        with pytest.raises(MeshError):
            remap_mesh_ids(mesh, nodes, elements)

    for wrong in ({"moved_node_ids": [10 ** 6]}, {"committed": False}, {"candidate": "other"}, {"more": 1},
                  {"largest_move": float("nan")}):
        refused_with(lambda diagnostics: diagnostics["growth_point_repair"].update(wrong))
    for index, repair in ((-1, "other"), (0, "growth_points")):
        refused_with(lambda diagnostics: diagnostics["automation"]["attempts"][index].update(repair=repair))


@pytest.mark.parametrize("faces", [lambda: range(1, 2), lambda: iter([1]), lambda: np.array([1])])
def test_the_form_of_a_face_selection_does_not_matter(faces):
    limits = {"max_element_growth": 1.4}
    result = generate_automatic_mesh_result(
        big_ell(), target_size=.85, structured_options=limits, quality_options=dict(limits), face_ids=faces(),
        structural_preparation={"declare_missing_owners": True})
    assert result.attempts[-1].get("repair") == "growth_points"


class SwitchingID(int):
    """An ID that names another face when it is read once more."""

    reads = 0

    def __int__(self):
        type(self).reads += 1
        return 1 if type(self).reads <= 4 else 2


def test_only_plain_face_numbers_are_read_once_more():
    SwitchingID.reads = 0
    limits = {"max_element_growth": 1.4}
    with pytest.raises(MeshError):
        generate_automatic_mesh_result(
            big_ell(), target_size=.85, structured_options=limits, quality_options=dict(limits),
            face_ids=(SwitchingID(1),), structural_preparation={"declare_missing_owners": True})


def test_the_copied_limits_may_come_in_any_accepted_form():
    from anymesher.structured import StructurePreference
    limits = {"max_element_growth": 1.4}
    result = generate_automatic_mesh_result(
        big_ell(), target_size=.85, structured_options={**limits, "preference": StructurePreference.BALANCED},
        quality_options={**limits, "allow_detached_partition": np.bool_(True)},
        structural_preparation={"declare_missing_owners": True})
    assert result.attempts[-1].get("repair") == "growth_points"


class LiveLimits(StructuredMeshingOptions):
    """Limits that keep following what their maker changes."""

    now = {}

    def __getattribute__(self, name):
        return LiveLimits.now[name] if name in LiveLimits.now else super().__getattribute__(name)


@pytest.mark.parametrize("live", ["quality_options", "structured_options"])
def test_limits_of_another_class_keep_the_refusal(monkeypatch, live):
    monkeypatch.setattr(LiveLimits, "now", {})
    limits = {"quality_options": {"max_element_growth": 1.4}, "structured_options": {"max_element_growth": 1.4}}
    limits[live] = LiveLimits(max_element_growth=1.35)
    LiveLimits.now["max_element_growth"] = 1.35

    def loosen(phase):
        if phase == "automatic meshing: uneven neighbour repair":
            LiveLimits.now["max_element_growth"] = 1.4

    with pytest.raises(MeshError):
        generate_automatic_mesh_result(big_ell(), target_size=.85, cancellation_check=loosen, **limits,
                                       structural_preparation={"declare_missing_owners": True})


class SaysNumPy(type):
    def __eq__(cls, other):
        return other is np.int64

    __hash__ = type.__hash__


def test_a_class_has_no_say_in_whether_it_is_plain():
    from anymesher import recovery
    pretender = SaysNumPy("Pretender", (int,), {})(1)
    assert type(pretender) in (np.int64,)
    assert not recovery._readable_again(pretender)
    assert recovery._readable_again(np.float64(.5))
    assert recovery._repeat_limits({}, None) == {"fallback": None}
    with pytest.raises(MeshError):
        generate_automatic_mesh_result(
            big_ell(), target_size=.85, face_ids=(pretender,), structured_options={"max_element_growth": 1.4},
            quality_options={"max_element_growth": 1.4}, structural_preparation={"declare_missing_owners": True})


def test_fallback_limits_may_come_in_any_accepted_form():
    from anymesher.structured import MeshQualityPolicy, StructurePreference
    result = generate_automatic_mesh_result(
        big_ell(), target_size=np.float64(.85), strategy="AUTO", quality_options={"max_element_growth": 1.4},
        structured_options={"quality_policy": {"maximum_aspect_ratio": 1.01}},
        fallback_structured_options={"max_element_growth": np.float64(1.4), "preference": StructurePreference.BALANCED,
                                     "quality_policy": MeshQualityPolicy()},
        structural_preparation={"declare_missing_owners": True})
    assert result.attempts[-1].get("repair") == "growth_points"


def with_beam():
    geometry = big_ell()
    edge = geometry.add_line(*geometry.add_points(((10., 0., 0.), (11., 0., 0.))))
    return geometry, edge


def test_a_straight_edge_of_another_kind_is_as_straight():
    """ANYgeometry gives the cut of a plate along a pipe a ``LineRange``."""
    from anygeometry.line_ranges import LineRange
    corners = (0., 0., 0.), (5., 0., 0.), (5., 2., 0.), (2., 2., 0.), (2., 4., 0.), (0., 4., 0.)
    geometry = GeometryModel()
    points = geometry.add_points(corners)
    edges = [geometry.add_curve(points[0], points[1], LineRange(*corners[:2]))]
    edges += [geometry.add_line(a, b) for a, b in zip(points[1:], points[2:] + points[:1])]
    geometry.add_face(edges, surface=PlaneSurface((0., 0., 0.), (5., 0., 0.), (0., 4., 0.)))
    assert not geometry.validate_topology()
    result = generate_automatic_mesh_result(
        geometry, target_size=.85, structured_options={"max_element_growth": 1.4},
        quality_options={"max_element_growth": 1.4}, structural_preparation={"declare_missing_owners": True})
    assert result.attempts[-1].get("repair") == "growth_points"


def test_a_range_of_members_can_be_read_again():
    geometry, edge = with_beam()
    result = generate_automatic_mesh_result(
        geometry, beam_edges=range(edge, edge + 1), target_size=.85, structured_options={"max_element_growth": 1.4},
        quality_options={"max_element_growth": 1.4}, structural_preparation={"declare_missing_owners": True})
    assert result.attempts[-1].get("repair") == "growth_points" and len(result.result.mesh.beams) == 1


@pytest.mark.parametrize("automation", [None, MeshAutomationOptions(strict_method=True)])
def test_a_request_is_not_read_through_unless_a_repair_is_wanted(monkeypatch, automation):
    read = []
    monkeypatch.setattr(recovery, "_readable_again", lambda value: read.append(value) or True)
    geometry, edge = with_beam()
    generate_automatic_mesh_result(geometry, beam_edges=(edge,), target_size=.85, automation=automation,
                                   structural_preparation={"declare_missing_owners": True})
    assert (edge,) not in read


def test_a_request_is_not_read_through_while_another_method_is_left(monkeypatch):
    monkeypatch.setattr(recovery, "_readable_again", lambda value: value is None or pytest.fail("read too early"))
    geometry = ell()
    edge = geometry.add_line(*geometry.add_points(((10., 0., 0.), (11., 0., 0.))))
    result = generate_automatic_mesh_result(geometry, beam_edges=(np.int64(edge),), target_size=.25,
                                            structured_options={"max_element_growth": 1.2})
    assert [item["status"] for item in result.attempts] == ["rejected", "selected"]


def test_a_long_list_is_judged_by_every_kind_in_it():
    readable = recovery._readable_again
    assert readable((np.int64(1),) * 5 + (2, 2.5, (np.int64(3), 4), "a", None, 1))
    for odd in (iter(()), object(), (1, object()), {"a": object()}, np.array([1])):
        assert not readable((1, np.int64(1), np.int64(1), odd)) and not readable([(1,), odd, 1])


def test_nothing_is_read_through_at_entry(monkeypatch):
    monkeypatch.setattr(recovery, "_readable_again", lambda value: pytest.fail("read too early"))
    geometry, edge = with_beam()
    fallback = {"allow_detached_partition": (True, .5) * 1000}
    result = generate_automatic_mesh_result(geometry, target_size=.85, fallback_structured_options=fallback)
    assert result.status == "ready"
    assert recovery._repeat_limits({}, fallback) is None
    assert recovery._repeat_limits({}, {"quality_policy": iter(())}) is None


def test_a_miss_of_stricter_final_limits_alone_is_refused_as_before():
    with pytest.raises(MeshError, match="explicit mesh quality policy failed"):
        generate_automatic_mesh_result(big_ell(), target_size=.85, structured_options={"max_element_growth": 1.6},
                                       quality_options={"max_element_growth": 1.25},
                                       structural_preparation={"declare_missing_owners": True})


def test_a_request_that_can_be_read_only_once_is_not_repaired():
    options = dict(target_size=.85, structured_options={"max_element_growth": 1.4},
                   quality_options={"max_element_growth": 1.4},
                   structural_preparation={"declare_missing_owners": True})
    geometry, edge = with_beam()
    assert len(generate_automatic_mesh_result(geometry, beam_edges=(edge,), **options).result.mesh.beams) == 1
    geometry, edge = with_beam()
    with pytest.raises(MeshError):
        generate_automatic_mesh_result(geometry, beam_edges=iter([edge]), **options)


def test_the_repair_keeps_the_limits_given_at_entry():
    quality = {"max_element_growth": 1.35}
    entry = StructuredMeshingOptions.create(dict(quality))

    def loosen(phase):
        if phase == "automatic meshing: uneven neighbour repair":
            quality["max_element_growth"] = 1.4

    try:
        result = generate_automatic_mesh_result(
            big_ell(), target_size=.85, structured_options={"max_element_growth": 1.4}, quality_options=quality,
            structural_preparation={"declare_missing_owners": True}, cancellation_check=loosen)
    except MeshError:
        pass
    else:
        assert _structured_quality_report(result.result.mesh, entry)["accepted"]
    assert quality["max_element_growth"] == 1.4, "the repair was reached"


def test_the_repaired_mesh_keeps_the_seeding_of_other_faces():
    geometry = ell()
    square = geometry.add_plate(geometry.add_points(((5., 0., 0.), (6., 0., 0.), (6., 1., 0.), (5., 1., 0.))))
    limits = {"max_element_growth": 1.2}
    result = generate_hybrid_mesh_result(geometry, target_size=.25, structured_options=limits,
                                         _growth_repair="structured")
    seeding = result.mesh.seeding
    edges = [use.edge for use in geometry.faces[square].loop]
    assert seeding.classes[edges[0]] == seeding.classes[edges[2]] != seeding.classes[edges[1]]
    assert seeding.size_field is not None and seeding.sweeps > 0


@pytest.mark.parametrize("when", ["source geometry validation", "automatic meshing: uneven neighbour repair"])
def test_the_repair_keeps_the_fallback_limits_given_at_entry(when):
    fallback = {"max_element_growth": 1.35}
    entry = StructuredMeshingOptions.create(dict(fallback))
    reached = []

    def loosen(phase):
        if phase == when:
            reached.append(phase)
            fallback["max_element_growth"] = 1.4

    try:
        result = generate_automatic_mesh_result(
            big_ell(), target_size=.85, strategy="AUTO", quality_options={"max_element_growth": 1.4},
            structured_options={"quality_policy": {"maximum_aspect_ratio": 1.01}}, fallback_structured_options=fallback,
            structural_preparation={"declare_missing_owners": True}, cancellation_check=loosen)
    except MeshError:
        pass
    else:
        assert _structured_quality_report(result.result.mesh, entry)["accepted"]
    assert reached


def test_an_unreadable_request_is_only_not_repaired():
    cycle = []
    cycle.append(cycle)
    assert not recovery._readable_again(cycle) and not recovery._readable_again(iter(()))
    assert recovery._readable_again((1, 2)) and recovery._readable_again(range(1, 2))
    assert recovery._repeat_limits({}, iter(())) is None
    limits = recovery._repeat_limits({}, {"max_element_growth": 1.4})
    assert limits["fallback"].max_element_growth == 1.4
