"""A mapped mesh has its inner nodes on the face's cylinder, cone or extrusion.

The mapped route fills a face from its four sides. Where an end is cut aslant,
or divided in two by another member, that filling is a little off the surface.
"""
from __future__ import annotations

import itertools
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import GeometryModel, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import BezierDirectrix, EllipseDirectrix
from anygeometry.surfaces import Cone, Cylinder, ExtrudedSurface, Plane

from anymesher import _mapped_cpp, mapped, native_cpp
from anymesher.hybrid import generate_hybrid_mesh_result
from anymesher.mapped import generate_mesh

UP, EAST = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
TURN = 0.5


def _panel(surface, reach, slope=0.0, split=None, length=3.0, top=1.0, away=(0.0, 0.0, 0.0)):
    """A panel between two straight sides; its upper end may be aslant, and in two edges that meet at ``split``."""
    model, away = GeometryModel(), np.asarray(away, dtype=float)
    a, b = reach

    def end(height, size, rise, turns):
        arcs = [EllipticArc(tuple(away + (0.0, 0.0, height)), (a * size, 0.0, rise), (0.0, b * size, 0.0), s, e - s)
                for s, e in zip(turns, turns[1:])]
        points = model.add_points([tuple(arcs[0].evaluate(0.0)), *(tuple(arc.evaluate(1.0)) for arc in arcs)])
        return points, [model.add_curve(p, q, arc) for p, q, arc in zip(points, points[1:], arcs)]

    low, lower = end(0.0, 1.0, 0.0, (0.0, TURN))
    high, upper = end(length, top, slope * a, (0.0, TURN) if split is None else (0.0, split * TURN, TURN))
    loop = [OrientedEdge(lower[0], True), OrientedEdge(model.add_line(low[1], high[-1]), True),
            *(OrientedEdge(edge, False) for edge in reversed(upper)),
            OrientedEdge(model.add_line(low[0], high[0]), False)]
    return model, model.add_face_from_loop(tuple(loop), (0, 1, 2, len(loop) - 1), surface=surface)


def _pipe(slope=0.0, split=None, away=(0.0, 0.0, 0.0)):
    start = tuple(np.asarray(away) + (0.0, 0.0, -3.0))
    surface = Cylinder(start, UP, EAST, 2.0, 9.0, start_angle=-0.3, sweep_angle=math.tau)
    return _panel(surface, (2.0, 2.0), slope, split, away=away)


def _cone(split=None):
    return _panel(Cone((0.0, 0.0, 0.0), UP, EAST, 2.0, 1.0, 3.0), (2.0, 2.0), 0.0, split, top=0.5)


def _oval(slope=0.0, split=None):
    wall = ExtrudedSurface(EllipseDirectrix((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (0.0, 0.0, 9.0))
    return _panel(wall, (2.0, 1.0), slope, split)


def _off_round(points, lower=2.0, upper=2.0, length=3.0):
    """Distance from a cylinder or cone about the z axis."""
    slope = (upper - lower) / length
    return np.abs(np.hypot(points[:, 0], points[:, 1]) - lower - slope * points[:, 2]) / math.hypot(1.0, slope)


def _inside(mesh, face):
    on = {node for chain in mesh.nodes_of_edge.values() for node in chain}
    return [int(node) for node in np.unique(mesh.grid_of_face[face]) if node and int(node) not in on]


def _places(mesh, nodes):
    return np.array([mesh.nodes[node] for node in nodes])


def _same(first, second):
    assert {n: np.asarray(p).tobytes() for n, p in first.nodes.items()} == {
        n: np.asarray(p).tobytes() for n, p in second.nodes.items()}
    assert first.quads == second.quads


@pytest.fixture
def unfitted(monkeypatch):
    """Meshes as they were before the inside was put on the surface."""
    def make(model, **options):
        with monkeypatch.context() as patch:
            patch.setattr(mapped, "fit_to_surface", lambda geometry, face, grid, *rest: grid, raising=False)
            return generate_mesh(model, **options)
    return make


@pytest.mark.parametrize("order", ("linear", "quadratic"))
@pytest.mark.parametrize("split", (None, 0.5, 0.3))
@pytest.mark.parametrize("slope", (0.0, 0.5, 1.0))
def test_every_node_of_a_pipe_panel_is_on_the_cylinder(slope, split, order):
    model, face = _pipe(slope, split)
    mesh = generate_mesh(model, target_size=0.2, order=order)
    assert _inside(mesh, face)
    assert _off_round(_places(mesh, mesh.nodes)).max() < 1.0e-14


@pytest.mark.parametrize("order", ("linear", "quadratic"))
@pytest.mark.parametrize("strategy", ("automatic", "mapped"))
def test_the_strategies_that_map_give_nodes_on_the_cylinder(strategy, order):
    model, face = _pipe(0.0, 0.5)
    options = {} if strategy == "automatic" else {"strategy": strategy}
    mesh = generate_hybrid_mesh_result(model, target_size=0.2, order=order, **options).mesh
    assert face in mesh.grid_of_face
    assert _off_round(_places(mesh, mesh.nodes)).max() < 1.0e-14


@pytest.mark.parametrize("order", ("linear", "quadratic"))
def test_every_node_of_a_divided_cone_panel_is_on_the_cone(order):
    model, face = _cone(0.3)
    mesh = generate_mesh(model, target_size=0.2, order=order)
    assert _off_round(_places(mesh, mesh.nodes), 2.0, 1.0).max() < 1.0e-14


@pytest.mark.parametrize("order", ("linear", "quadratic"))
@pytest.mark.parametrize("slope,split", ((0.0, 0.3), (1.0, None)))
def test_every_node_of_an_oval_panel_is_on_the_extrusion(slope, split, order):
    model, face = _oval(slope, split)
    points = _places(mesh := generate_mesh(model, target_size=0.2, order=order), mesh.nodes)
    assert np.abs((points[:, 0] / 2.0) ** 2 + points[:, 1] ** 2 - 1.0).max() < 1.0e-14


@pytest.mark.parametrize("order", ("linear", "quadratic"))
def test_only_inner_nodes_move_and_by_no_more_than_they_were_off(unfitted, order):
    model, face = _pipe(0.0, 0.5)
    before, after = unfitted(model, target_size=0.2, order=order), generate_mesh(model, target_size=0.2, order=order)
    inner = set(_inside(after, face))
    assert before.quads == after.quads and list(before.nodes) == list(after.nodes)
    for node, place in before.nodes.items():
        if node not in inner:
            assert place.tobytes() == after.nodes[node].tobytes()
    nodes = sorted(inner)
    old, new = _places(before, nodes), _places(after, nodes)
    assert 6.0e-4 < _off_round(old).max() < 6.5e-4
    np.testing.assert_allclose(np.linalg.norm(new - old, axis=1), _off_round(old), rtol=0.0, atol=1.0e-14)


@pytest.mark.parametrize("order", ("linear", "quadratic"))
@pytest.mark.parametrize("panel", (_pipe, _cone, _oval, lambda: _pipe(away=(300.0, -200.0, 50.0))))
def test_a_panel_between_straight_ends_is_bit_identical(unfitted, panel, order):
    model, face = panel()
    _same(unfitted(model, target_size=0.2, order=order), generate_mesh(model, target_size=0.2, order=order))


@pytest.mark.parametrize("order", ("linear", "quadratic"))
def test_a_flat_face_with_a_divided_side_is_bit_identical(unfitted, order):
    model = GeometryModel()
    points = model.add_points([(0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (2.0, 1.0, 0.0), (0.7, 1.2, 0.0), (0.0, 1.0, 0.0)])
    loop = tuple(OrientedEdge(model.add_line(points[i], points[(i + 1) % 5]), True) for i in range(5))
    model.add_face_from_loop(loop, (0, 1, 2, 4), surface=Plane((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0)))
    _same(unfitted(model, target_size=0.2, order=order), generate_mesh(model, target_size=0.2, order=order))


@pytest.mark.parametrize("order", ("linear", "quadratic"))
def test_the_compiled_kernels_put_nodes_on_the_cylinder_too(order):
    if native_cpp._compiled is None:
        pytest.skip("requires compiled mapped kernels")
    _mapped_cpp.require()
    model, face = _pipe(1.0, 0.3)
    mesh = generate_mesh(model, target_size=0.2, order=order, mapped_kernel="native")
    assert _off_round(_places(mesh, mesh.nodes)).max() < 1.0e-14


@pytest.mark.parametrize("order", ("linear", "quadratic"))
def test_a_cone_sector_that_ends_in_its_tip_is_on_the_cone(order):
    """One side goes down to the tip and is two mapped sides, as a triangle has only three."""
    model = GeometryModel()
    arc = EllipticArc((0.0, 0.0, 3.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.0, 0.8)
    a, b = (np.asarray(arc.evaluate(t)) for t in (0.0, 1.0))
    tip, half, first, second = model.add_points([(0.0, 0.0, 0.0), tuple(0.5 * a), tuple(a), tuple(b)])
    edges = [model.add_line(tip, half), model.add_line(half, first), model.add_curve(first, second, arc),
             model.add_line(second, tip)]
    face = model.add_face(edges, surface=Cone((0.0, 0.0, 0.0), UP, EAST, 0.0, 1.0, 3.0))
    mesh = generate_mesh(model, target_size=0.2, order=order)
    assert _inside(mesh, face)
    assert _off_round(_places(mesh, mesh.nodes), 0.0, 1.0).max() < 1.0e-14


def test_a_pipe_far_along_its_axis_is_still_fitted():
    """Only coordinates across the surface have to do with how far off it a point is."""
    model, face = _pipe(0.1, away=(0.0, 0.0, 1.0e7))
    points = _places(mesh := generate_mesh(model, target_size=0.2), mesh.nodes)
    assert np.abs(np.hypot(points[:, 0], points[:, 1]) - 2.0).max() < 1.0e-14


def _wall(directrix, vector, first, last, split=0.5, across=8, along=6):
    """``(surface, grid)``: a filled piece of an extrusion between two profiles, the upper one divided at ``split``."""
    surface, vector = ExtrudedSurface(directrix, vector), np.asarray(vector, dtype=float)
    u, v = np.linspace(0.0, 1.0, across + 1), np.linspace(0.0, 1.0, along + 1)
    upper = np.where(u <= 0.5, 2.0 * u * split, split + (2.0 * u - 1.0) * (1.0 - split))

    def line(t, s):
        t, s = np.broadcast_arrays(np.asarray(t, dtype=float), np.asarray(s, dtype=float))
        return directrix.point(first + (last - first) * t) + s[:, None] * vector

    return surface, mapped.coons_grid(line(u, 0.0), line(1.0, v), line(upper, 1.0), line(0.0, v))


def _fit(surface, grid, *options):
    from anymesher._surface_fit import fit_to_surface

    geometry = SimpleNamespace(faces={1: SimpleNamespace(surface=surface, parameterization=None)},
                               tolerance=GeometryModel().tolerance)
    return fit_to_surface(geometry, 1, grid, *options)


def _off_profile(directrix, vector, points, first, last):
    """Distance from the piece of an extrusion between two parameters, by ever finer samples."""
    line = np.asarray(vector, dtype=float) / np.linalg.norm(vector)
    low, high = min(first, last), max(first, last)
    found = []
    for point in points.reshape(-1, 3):
        a, b = low, high
        for _ in range(8):
            t = np.linspace(a, b, 201)
            gap = directrix.point(t) - point
            distance = np.linalg.norm(gap - (gap @ line)[:, None] * line, axis=1)
            k = int(distance.argmin())
            a, b = max(low, t[k] - (t[1] - t[0])), min(high, t[k] + (t[1] - t[0]))
        found.append(distance.min())
    return np.array(found)


def _hairpin(gap):
    return BezierDirectrix(((0.0, 1.0, 0.0), (-1.0, 0.2, 0.0), (0.0, -1.0, 0.0), (gap, -1.0, 0.0),
                            (gap - 1.0, 0.2, 0.0), (gap, 1.0, 0.0)))


PROFILES = {
    "hairpin": (_hairpin(0.012), (0.0, 0.0, 2.0), 0.05, 0.40),
    "hairpin other leg": (_hairpin(0.03), (0.0, 0.0, 2.0), 0.95, 0.70),
    "oblique": (_hairpin(0.5), (0.3, 0.2, 2.0), 0.1, 0.9),
    "oval over its start": (EllipseDirectrix((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (0.0, 0.0, 3.0), 0.9, 1.1),
    "oblique oval": (EllipseDirectrix((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0), 1.0, -2.0), (1.0, 0.5, 3.0), 0.0, 1.0),
}


@pytest.mark.parametrize("name", PROFILES)
def test_an_extrusion_is_met_nearby_on_its_own_piece(name):
    directrix, vector, first, last = PROFILES[name]
    surface, grid = _wall(directrix, vector, first, last, 0.35, across=16)
    fitted = _fit(surface, grid)
    before = _off_profile(directrix, vector, grid[1:-1, 1:-1], first, last)
    assert before.max() > 1.0e-4
    assert _off_profile(directrix, vector, fitted[1:-1, 1:-1], first, last).max() < 1.0e-13
    moved = np.linalg.norm(fitted - grid, axis=2)[1:-1, 1:-1].ravel()
    if vector[0]:       # in the plane of the profile, which is not square to the way the wall runs
        assert np.all(moved < 1.1 * before + 1.0e-12)
    else:
        np.testing.assert_allclose(moved, before, atol=1.0e-8)
    for k in (0, -1):
        assert fitted[k].tobytes() == grid[k].tobytes() and fitted[:, k].tobytes() == grid[:, k].tobytes()
    surface, even = _wall(directrix, vector, first, last)
    assert _fit(surface, even) is even


def test_a_profile_that_stands_still_at_its_end_is_met():
    directrix = BezierDirectrix(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.8, 0.0), (2.0, 0.0, 0.0)))
    surface, grid = _wall(directrix, (0.0, 0.0, 3.0), 0.0, 1.0, 0.35)
    fitted = _fit(surface, grid)
    assert _off_profile(directrix, (0.0, 0.0, 3.0), grid[1:-1, 1:-1], 0.0, 1.0).max() > 1.0e-4
    assert _off_profile(directrix, (0.0, 0.0, 3.0), fitted[1:-1, 1:-1], 0.0, 1.0).max() < 1.0e-13


@pytest.mark.parametrize("turned", (False, True))
def test_a_wall_between_straight_ends_is_known_from_its_sides(monkeypatch, turned):
    """Whichever side its loop begins with, no point inside is looked up."""
    surface, grid = _wall(_hairpin(0.5), (0.0, 0.0, 2.0), 0.1, 0.9)
    grid = np.swapaxes(grid, 0, 1)[::-1] if turned else grid
    monkeypatch.setattr(BezierDirectrix, "point", None)
    assert _fit(surface, grid) is grid


@pytest.mark.parametrize("quadratic", (False, True))
@pytest.mark.parametrize("height", (0.0, 10.0, 1000.0))
def test_a_wall_swept_aslant_between_undivided_ends_is_bit_identical(height, quadratic):
    """The rounding of its sides counts for more the less the wall rises from the plane of its profile."""
    for vector, start, turn in itertools.product(
            ((1.0, 0.75, 0.1), (1.0, 0.75, 0.04), (0.3, 0.2, 2.0)), (-0.5, -0.6, -0.1), (1.2, 0.9, 0.8)):
        oval = EllipseDirectrix((0.0, 0.0, height), (1.0, 0.0, 0.0), (0.0, 1.5, 0.0), start, turn)
        surface, grid = _wall(oval, vector, 0.0, 1.0, across=16, along=12)
        # The upper edge is a curve of its own.
        upper = EllipticArc(tuple(oval.origin + vector), (1.0, 0.0, 0.0), (0.0, 1.5, 0.0), start, turn)
        v = np.linspace(0.0, 1.0, 13)[:, None]
        lower, upper = grid[:, 0], upper.evaluate(np.linspace(0.0, 1.0, 17))
        grid = mapped.coons_grid(
            lower, lower[-1] + v * (upper[-1] - lower[-1]), upper, lower[0] + v * (upper[0] - lower[0]))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert _fit(surface, grid, quadratic) is grid


def test_the_middle_of_a_single_quadratic_element_is_no_node():
    surface, grid = _wall(_hairpin(0.05), (0.0, 0.0, 2.0), 0.05, 0.3, 0.35, across=2, along=2)
    assert _fit(surface, grid) is not grid
    grid[1, 1] *= 1.5
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _fit(surface, grid, True) is grid


CLOSED = BezierDirectrix(((0.0, 0.0, 0.0), (2.0, 2.0, 0.0), (-2.0, 2.0, 0.0), (0.0, 0.0, 0.0)))


@pytest.mark.parametrize("quadratic", (False, True))
@pytest.mark.parametrize("profile,first,last,split,across", (
    (CLOSED, 0.0, 0.3, 0.35, 8), (CLOSED, 0.7, 1.0, 0.35, 8), (CLOSED, 1.0, 0.7, 0.35, 8), (CLOSED, 0.0, 1.0, 0.45, 16),
    (EllipseDirectrix((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.4, 0.0), 0.0, math.pi), 0.0, 1.0, 0.45, 6),
), ids=("closed, start", "closed, end", "closed, end backwards", "closed, whole", "coarse oval"))
def test_closed_and_coarse_profiles_are_met(profile, first, last, split, across, quadratic):
    _met(profile, first, last, split, across, quadratic)


def test_three_quadratic_elements_round_an_oval_are_met():
    """Neighbouring elements meet at a sharp angle, and each is sound."""
    oval = EllipseDirectrix((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.63, 0.0), -0.5 * math.pi, math.pi)
    _met(oval, 0.0, 1.0, 0.3, 6, True, along=4)


def test_one_quadratic_element_round_a_deep_parabola_is_met():
    profile = BezierDirectrix(((-1.0, 0.0, 0.0), (0.0, 4.0, 0.0), (1.0, 0.0, 0.0)))
    _met(profile, 0.0, 1.0, 0.53, 2, True)


def _met(profile, first, last, split, across, quadratic, along=6):
    surface, grid = _wall(profile, (0.0, 0.0, 2.0), first, last, split, across, along)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = _fit(surface, grid, quadratic)
    assert fitted is not grid
    assert _off_profile(profile, (0.0, 0.0, 2.0), _nodes(fitted, quadratic), first, last).max() < 1.0e-13


def _nodes(grid, quadratic):
    """The inner points that become nodes; the middle of a quadratic element does not."""
    nodes = np.zeros(grid.shape[:2], dtype=bool)
    nodes[1:-1, 1:-1] = True
    if quadratic:
        nodes[1::2, 1::2] = False
    return grid[nodes]


def test_a_coarse_oval_wall_is_not_taken_for_one_that_turns_back():
    oval = EllipseDirectrix((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.32, 0.0), math.radians(-114.0), math.radians(228.0))
    surface, grid = _wall(oval, (0.0, 0.0, 1.0), 0.0, 1.0, 0.49, across=3, along=4)   # one goes round the narrow end
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = _fit(surface, grid)
    assert fitted is not grid
    assert _off_profile(oval, (0.0, 0.0, 1.0), fitted[1:-1, 1:-1], 0.0, 1.0).max() < 1.0e-14


@pytest.mark.parametrize("quadratic", (False, True))
@pytest.mark.parametrize("reach,vector,turns,split", (
    (2.0, (1.0, 0.0, 0.5), (0.13, 0.38), 0.08), (2.0, (1.0, 0.75, 0.4), (0.13, 0.38), 0.92),
    (0.25, (1.0, 0.75, 0.4), (0.9, 1.1), 0.08), (1.0, (1.0, 0.0, 0.2), (0.13, 0.38), 0.92)))
@pytest.mark.parametrize("across,along", ((8, 4), (16, 12)))
def test_a_wall_swept_far_aslant_is_met(reach, vector, turns, split, across, along, quadratic):
    """Every node is on the surface, and no element that was sound before is turned over."""
    oval = EllipseDirectrix((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, reach, 0.0),
                            turns[0] * math.tau, (turns[1] - turns[0]) * math.tau)
    surface, grid = _wall(oval, vector, 0.0, 1.0, split, across, along)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = _fit(surface, grid, quadratic)
    assert _off_profile(oval, vector, _nodes(fitted, quadratic), 0.0, 1.0).max() < 1.0e-14
    assert np.abs(_nodes(fitted - grid, quadratic)[:, 2]).max() < 1.0e-14        # none goes along the extrusion
    assert _least(oval, vector, grid, quadratic) < 0.0 or _least(oval, vector, fitted, quadratic) > 0.0


@pytest.mark.parametrize("surface", ("pipe", "oval"))
def test_the_middles_of_quadratic_elements_have_no_say(surface):
    if surface == "pipe":
        profile = EllipseDirectrix((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.3, 1.5)
        _, grid = _wall(profile, (0.0, 0.0, 2.0), 0.0, 1.0, 0.3)
        surface = Cylinder((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0, 2.0)
    else:
        profile = BezierDirectrix(((0.0, 0.0, 0.0), (1.0, 1.9, 0.0), (2.0, 0.0, 0.0)))
        surface, grid = _wall(profile, (0.0, 0.0, 2.0), 0.0, 1.0, 0.3)
    other = grid.copy()
    other[1::2, 1::2] = other[1::2, 1::2] * 0.5 + 0.4
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first, second = _fit(surface, grid, True), _fit(surface, other, True)
    assert first is not grid and second is not other
    assert np.array_equal(_nodes(first, True), _nodes(second, True))


def _least(oval, vector, grid, quadratic):
    """The least area an element covers, signed by the normal of the oval wall there, at 17 x 17 places of each."""
    def place(x, y):
        at = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        if not quadratic:
            return sum(0.25 * (1 + a * x) * (1 + b * y) * nodes[(a + 1) // 2][(b + 1) // 2] for a, b in at)
        corners = sum(0.25 * (1 + a * x) * (1 + b * y) * (a * x + b * y - 1) * nodes[a + 1][b + 1] for a, b in at)
        return corners + 0.5 * (1 - x * x) * ((1 - y) * nodes[1][0] + (1 + y) * nodes[1][2]) + 0.5 * (1 - y * y) * (
            (1 - x) * nodes[0][1] + (1 + x) * nodes[2][1])

    step = 2 if quadratic else 1
    nu, nv = (size - step for size in grid.shape[:2])
    nodes = [[grid[i:nu + i:step, j:nv + j:step] for j in range(step + 1)] for i in range(step + 1)]
    (wide, _, _), (_, high, _), (*_, up) = oval.u_vector, oval.v_vector, vector
    h, least = 1.0e-5, []
    for x in np.linspace(-1.0, 1.0, 17):
        for y in np.linspace(-1.0, 1.0, 17):
            area = np.cross(place(x + h, y) - place(x - h, y), place(x, y + h) - place(x, y - h)) / (4.0 * h * h)
            at = place(x, y)
            at = at - at[..., 2:] / up * np.asarray(vector)
            along = np.stack((-wide / high * at[..., 1], high / wide * at[..., 0], 0.0 * at[..., 0]), axis=-1)
            outward = np.cross(along, vector)
            least.append(np.sum(area * outward, axis=-1) / np.linalg.norm(outward, axis=-1))
    return np.min(least)


def _leaning_wall(high, start, turn, split, vector, lift, across, along, before, quadratic):
    """A wall of few elements between two ends that are cut aslant, the upper one divided after ``before``."""
    oval = EllipseDirectrix((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, high, 0.0), start, turn)
    step, vector = 2 if quadratic else 1, np.asarray(vector)

    def piece(low, top, count, end):
        def at(t):
            return oval.point(t) + (end + lift[end] * np.cos(start + turn * t))[:, None] * vector

        t = np.linspace(low, top, 65)
        length = np.append(0.0, np.cumsum(np.linalg.norm(np.diff(at(t), axis=0), axis=1)))
        return at(np.interp(np.linspace(0.0, length[-1], step * count + 1), length, t))

    lower = piece(0.0, 1.0, across, 0)
    upper = np.concatenate((piece(0.0, split, before, 1), piece(split, 1.0, across - before, 1)[1:]))
    v = np.linspace(0.0, 1.0, step * along + 1)[:, None]
    grid = mapped.coons_grid(lower, lower[-1] + v * (upper[-1] - lower[-1]), upper, lower[0] + v * (upper[0] - lower[0]))
    return oval, ExtrudedSurface(oval, vector, v_range=(-0.5, 1.5)), grid


@pytest.mark.parametrize("quadratic", (False, True))
@pytest.mark.parametrize("away", (0.0, 1.0e4, 1.0e5))
@pytest.mark.parametrize("across,along", ((6, 4), (16, 12)))
def test_a_curved_wall_far_from_the_origin_is_met(away, across, along, quadratic):
    """The steps end at the rounding of the coordinates, and the middle of a quadratic element is not looked for."""
    at = np.array((away, -away, 0.0))
    for middle in ((0.9, 0.5, 0.0), (1.0, 1.9, 0.0)):
        profile = BezierDirectrix(tuple(tuple(at + p) for p in ((0.0, 0.0, 0.0), middle, (2.0, 0.0, 0.0))))
        surface, grid = _wall(profile, (0.0, 0.0, 2.0), 0.0, 1.0, 0.3, across, along)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            fitted = _fit(surface, grid, quadratic)
        assert fitted is not grid
        assert _off_profile(profile, (0.0, 0.0, 2.0), _nodes(fitted, quadratic), 0.0, 1.0).max() < 1.0e-14 + 1.0e-15 * away


def test_an_element_that_turns_over_between_its_nodes_is_not_made():
    vector = (2.0, -1.7, 2.3)
    oval, surface, grid = _leaning_wall(0.39, 0.7, 3.6, 0.75, vector, (-0.21, -0.21), 5, 1, 1, True)
    assert _least(oval, vector, grid, True) > 0.0
    with pytest.warns(RuntimeWarning, match="the mesh would fold there"):
        assert _fit(surface, grid, True) is grid


def test_neighbours_at_more_than_a_right_angle_are_met():
    vector = (-0.9, -0.6, 1.9)
    oval, surface, grid = _leaning_wall(0.95, -4.6, 3.2, 0.75, vector, (0.22, -0.09), 2, 3, 1, False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fitted = _fit(surface, grid)
    assert fitted is not grid
    assert _least(oval, vector, fitted, False) > 0.0
    assert _off_profile(oval, vector, _nodes(fitted, False), 0.0, 1.0).max() < 1.0e-14


@pytest.mark.parametrize("quadratic,slight,far", ((True, 0.02, 0.08), (False, 0.1, 0.2)))
def test_an_element_turned_over_by_its_nodes_is_found(quadratic, slight, far):
    from anymesher._surface_fit import _turned_over

    u = np.linspace(0.0, 1.0, 9)
    grid = np.stack((*np.meshgrid(u, u, indexing="ij"), np.zeros((9, 9))), axis=2)
    for normal in ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0)):
        normal = np.broadcast_to(normal, grid.shape)
        assert not _turned_over(grid, grid, normal, quadratic)
        for along, turned in ((slight, False), (far, True)):    # mid-side nodes may go a quarter of a side
            moved = grid.copy()
            moved[3, 4, 0] += along
            assert _turned_over(grid, moved, normal, quadratic) is turned
        assert not _turned_over(moved, moved, normal, quadratic)        # it was so before
        unused = grid.copy()
        unused[3, 3] += 0.3                                     # the middle of a quadratic element
        assert _turned_over(grid, unused, normal, quadratic) is not quadratic


def _grid(model, face, size=0.2):
    mesh = generate_mesh(model, target_size=size)
    return np.array([[mesh.nodes[int(node)] for node in row] for row in mesh.grid_of_face[face]])


def _bulged(grid, size, *where):
    grid = grid.copy()
    grid[where] *= (size, size, 1.0)
    return grid


INSIDE = (slice(1, -1), slice(1, -1))


def test_sides_off_the_surface_leave_the_filling_alone():
    from anymesher._surface_fit import fit_to_surface

    model, face = _pipe()
    grid = _grid(model, face)
    bulged = _bulged(grid, 1.001, *INSIDE)
    np.testing.assert_allclose(fit_to_surface(model, face, bulged), grid, atol=1.0e-14)
    astray = _bulged(bulged, 1.0002, 0)                         # a side that is not on the surface
    with pytest.warns(RuntimeWarning, match=f"face {face}: .* Cylinder, because its sides are up to 0.0004"):
        assert fit_to_surface(model, face, astray) is astray


@pytest.mark.parametrize("share", (0.5, 0.0))
def test_a_point_far_off_or_on_the_axis_leaves_the_filling_alone(share):
    from anymesher._surface_fit import fit_to_surface

    model, face = _pipe()
    grid = _bulged(_grid(model, face), share, 2, 2)
    with pytest.warns(RuntimeWarning, match="off it"):
        assert fit_to_surface(model, face, grid) is grid


def test_sides_taken_for_the_other_leg_of_a_hairpin_leave_the_filling_alone():
    """The legs are 8 mm apart."""
    surface, grid = _wall(BezierDirectrix(((0.0, 1.0, 0.0), (-1.5, 0.2, 0.0), (0.0, -1.0, 0.0), (0.008, -1.0, 0.0),
                                           (-1.492, 0.2, 0.0), (0.008, 1.0, 0.0))), (0.0, 0.0, 2.0), 0.05, 0.40, 0.3)
    with pytest.warns(RuntimeWarning, match="ExtrudedSurface, because their nearest places are far along"):
        assert _fit(surface, grid) is grid
