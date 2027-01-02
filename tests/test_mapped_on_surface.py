"""A mapped mesh has its inner nodes on the face's cylinder, cone or extrusion.

The mapped route fills a face from its four sides. Where an end is cut aslant,
or divided in two by another member, that filling is a little off the surface.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from anygeometry import GeometryModel, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import EllipseDirectrix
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
            patch.setattr(mapped, "fit_to_surface", lambda geometry, face, grid: grid, raising=False)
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


def _grid(model, face, size=0.2):
    mesh = generate_mesh(model, target_size=size)
    return np.array([[mesh.nodes[int(node)] for node in row] for row in mesh.grid_of_face[face]])


def test_sides_off_the_surface_leave_the_filling_alone():
    from anymesher._surface_fit import fit_to_surface

    model, face = _pipe()
    grid = _grid(model, face)
    bulged = grid.copy()
    bulged[1:-1, 1:-1] *= (1.001, 1.001, 1.0)
    assert fit_to_surface(model, face, bulged) is not bulged        # the inside alone is off: it goes back
    np.testing.assert_allclose(fit_to_surface(model, face, bulged)[1:-1, 1:-1], grid[1:-1, 1:-1], atol=1.0e-14)
    bulged[0] *= (1.0002, 1.0002, 1.0)                              # a side that is not on the surface
    assert fit_to_surface(model, face, bulged) is bulged


def test_a_point_far_off_or_on_the_axis_leaves_the_filling_alone():
    from anymesher._surface_fit import fit_to_surface

    model, face = _pipe()
    for share in (0.5, 0.0):
        grid = _grid(model, face)
        grid[2, 2, :2] *= share
        assert fit_to_surface(model, face, grid) is grid
