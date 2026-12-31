"""A mapped face is filled from its sides; the result must lie on the surface.

Through 0.5.0 nothing compared the two. A cone stored as one face, or a
cylinder wall with one of its rims, has a boundary of four edges and was
published as a flat disc across that rim, without a message.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import GeometryModel, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface, cylinder_to_nurbs, nurbs_circular_arc
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, Plane, RuledSurface

from anymesher import QuadMeshingOptions, StructuredMeshingOptions, check_mappable, _support_departure
from anymesher._support_departure import _distance, fill_departure, has_single_rim, leaves_surface
from anymesher._mapped_fold import mapped_face_grid
from anymesher.errors import MeshError
from anymesher.hybrid import generate_hybrid_mesh_result
from anymesher.mapped import generate_mesh
from anymesher.refinement import Refinement

UP, EAST = (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)
CONE = Cone((0.0, 0.0, 0.0), UP, EAST, 2.0, 0.0, 2.0)
SHALLOW = Cone((0.0, 0.0, 0.0), UP, EAST, 2.0, 0.0, 0.02)
WALL = Cylinder((0.0, 0.0, 0.0), UP, EAST, 2.0, 3.0)
OVAL = ExtrudedSurface(EllipseDirectrix((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (0.0, 0.0, 3.0))


def _rim(model, count, second=2.0, height=0.0, turn=1.0):
    step = turn * 2.0 * math.pi / count
    arcs = [EllipticArc((0.0, 0.0, height), (2.0, 0.0, 0.0), (0.0, second, 0.0), i * step, step) for i in range(count)]
    points = model.add_points([tuple(arc.evaluate(0.0)) for arc in arcs])
    return [model.add_curve(points[i], points[(i + 1) % count], arcs[i]) for i in range(count)]


def _one_rim(surface, count=4, turn=1.0):
    model = GeometryModel()
    second = 1.0 if surface is OVAL else 2.0
    return model, model.add_face(_rim(model, count, second, turn=turn), surface=surface)


def _between(model, lower, upper, surface):
    """A panel between two arcs that both run from the first to the second straight side."""
    points = model.add_points([tuple(curve.evaluate(t)) for curve in (lower, upper) for t in (0.0, 1.0)])
    loop = [(model.add_curve(points[0], points[1], lower), True), (model.add_line(points[1], points[3]), True),
            (model.add_curve(points[2], points[3], upper), False), (model.add_line(points[0], points[2]), False)]
    return model.add_face_from_loop([OrientedEdge(*use) for use in loop], (0, 1, 2, 3), surface=surface)


def _pipe_panel(slope=0.0, sweep=math.pi / 2):
    model = GeometryModel()
    arcs = (EllipticArc((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), 0.0, sweep),
            EllipticArc((0.0, 0.0, 8.0), (2.0, 0.0, 2.0 * slope), (0.0, 2.0, 0.0), 0.0, sweep))
    return model, _between(model, *arcs, Cylinder((0.0, 0.0, 0.0), UP, EAST, 2.0, 20.0))


def _cone_panel():
    model = GeometryModel()
    arcs = (EllipticArc((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), 0.0, math.pi / 2),
            EllipticArc((0.0, 0.0, 2.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.0, math.pi / 2))
    return model, _between(model, *arcs, Cone((0.0, 0.0, 0.0), UP, EAST, 2.0, 1.0, 2.0))


def _half_pipe():
    model, t = GeometryModel(), np.linspace(0.0, 1.0, 65)
    arcs = [EllipticArc((0.0, y, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0), 0.0, math.pi) for y in (0.0, 3.0)]
    return model, _between(model, *arcs, RuledSurface(*(arc.evaluate(t) for arc in arcs)))


def _diamond(half, height):
    """Cut out of a pipe wall by four sloping planes: the wall bulges between the four sides."""
    model, slope = GeometryModel(), height / math.sin(half)

    def side(up, sign, first, last):
        return EllipticArc((0.0, 0.0, up * height), (1.0, 0.0, 0.0), (0.0, 1.0, -up * sign * slope), first, last - first)

    curves = (side(-1.0, 1.0, 0.0, half), side(1.0, 1.0, half, 0.0),
              side(1.0, -1.0, 0.0, -half), side(-1.0, -1.0, -half, 0.0))
    points = model.add_points([tuple(curve.evaluate(0.0)) for curve in curves])
    edges = [model.add_curve(points[i], points[(i + 1) % 4], curves[i]) for i in range(4)]
    return model, model.add_face(edges, surface=Cylinder((0.0, 0.0, -3.0), UP, (-1.0, 0.0, 0.0), 1.0, 6.0))


def _shell(height):
    """A 4 x 4 m NURBS shell with flat edges."""
    model, at = GeometryModel(), (0.0, 1.0, 2.0, 3.0, 4.0)
    return model, _whole(model, NurbsSurface(4, 4, (0.0,) * 5 + (1.0,) * 5, (0.0,) * 5 + (1.0,) * 5, tuple(
        tuple((x, y, height if 0.0 < x < 4.0 and 0.0 < y < 4.0 else 0.0) for y in at) for x in at)))


def _whole(model, surface):
    """The whole of a NURBS surface as one face."""
    chart = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
    points = model.add_points([tuple(surface.evaluate(*uv)) for uv in chart])
    edges = [model.add_curve(points[i], points[(i + 1) % 4], CurveOnSurface(
        surface, NurbsCurve(1, (0.0, 0.0, 1.0, 1.0), (chart[i], chart[(i + 1) % 4])))) for i in range(4)]
    return model.add_face(edges, surface=surface)


ROUTES = {
    "automatic": {}, "mapped": {"strategy": "mapped"}, "native": {"strategy": "native"},
    "quadratic": {"order": "quadratic"}, "triangles": {"recombine": False},
    "structured": {"structured_options": StructuredMeshingOptions()},
    "quad first": {"quad_options": QuadMeshingOptions()}, "smart mapped": {"strategy": "smart_mapped"},
}


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("surface", (CONE, SHALLOW, WALL, OVAL), ids=("cone", "shallow", "wall", "oval"))
def test_a_single_rim_is_refused_by_name(surface, route) -> None:
    model, face = _one_rim(surface)
    with pytest.raises(MeshError, match=rf"face {face} has a single rim that goes round its {type(surface).__name__}"):
        generate_hybrid_mesh_result(model, target_size=0.4, **ROUTES[route])


@pytest.mark.parametrize("count", (3, 5, 6, 8))
@pytest.mark.parametrize("turn", (1.0, -1.0))
def test_the_number_and_direction_of_the_rim_edges_do_not_matter(count, turn) -> None:
    for surface in (CONE, WALL):
        model, face = _one_rim(surface, count, turn)
        with pytest.raises(MeshError, match="single rim"):
            generate_hybrid_mesh_result(model, target_size=0.4)


@pytest.mark.parametrize("surface", (CONE, SHALLOW, WALL, OVAL), ids=("cone", "shallow", "wall", "oval"))
def test_the_mapped_function_refuses_a_single_rim(surface) -> None:
    # Also with one element across, where the grid has no inside to compare.
    for size in (0.4, 0.8, 10.0):
        model, face = _one_rim(surface)
        with pytest.raises(MeshError, match="single rim"):
            generate_mesh(model, target_size=size)
        with pytest.raises(MeshError, match="single rim"):
            generate_mesh(_one_rim(surface, 3)[0], target_size=size)
    for count in (3, 4):
        report = check_mappable(*_one_rim(surface, count))
        assert not report.ok and any("Divide it into panels" in message for message in report.messages)


@pytest.mark.parametrize("surface", (CONE, WALL), ids=("cone", "wall"))
def test_a_chart_of_its_own_does_not_hide_the_stored_surface(surface) -> None:
    model, face = _one_rim(surface)
    model.set_face_parameterization(face, CoonsSurface())
    for mesh in (generate_mesh, generate_hybrid_mesh_result):
        with pytest.raises(MeshError, match="single rim"):
            mesh(model, target_size=0.8)
    # The filling of an ordinary panel lies on its surface, whatever chart is laid over it.
    model, face = _pipe_panel()
    model.set_face_parameterization(face, CoonsSurface())
    assert generate_mesh(model, target_size=1.0).quads


def test_the_mapped_function_refuses_a_dome_with_flat_edges() -> None:
    model, face = _shell(1.6)
    with pytest.raises(MeshError, match=rf"face {face}.*NurbsSurface.*bulges between its edges"):
        generate_mesh(model, target_size=0.4)
    report = check_mappable(model, face)
    assert not report.ok and any("bulges" in message for message in report.messages)


def test_a_face_that_bulges_between_its_sides_is_meshed_on_its_surface() -> None:
    model, face = _diamond(math.radians(75.0), 2.0)
    mesh = generate_hybrid_mesh_result(model, target_size=0.4).mesh
    assert mesh.hybrid_diagnostics["strategy_by_face"] == {face: "native"}
    points = np.array(list(mesh.nodes.values()))
    assert np.hypot(points[:, 0], points[:, 1]) == pytest.approx(1.0, abs=1e-9)
    with pytest.raises(MeshError, match="bulges between its edges"):
        generate_hybrid_mesh_result(model, target_size=0.4, strategy="mapped")


@pytest.mark.parametrize("build", (
    _pipe_panel, lambda: _pipe_panel(sweep=math.pi), lambda: _pipe_panel(math.tan(math.radians(60.0))),
    lambda: _pipe_panel(math.tan(math.radians(70.0)), math.pi), _cone_panel, _half_pipe,
), ids=("pipe", "half pipe wall", "cut at 60", "half cut at 70", "cone panel", "ruled half pipe"))
def test_ordinary_curved_panels_stay_mapped(build) -> None:
    model, face = build()
    assert check_mappable(model, face).ok
    mesh = generate_hybrid_mesh_result(model, target_size=0.5).mesh
    assert mesh.hybrid_diagnostics["strategy_by_face"] == {face: "mapped"}


@pytest.mark.parametrize("build", (_pipe_panel, _cone_panel), ids=("pipe", "cone"))
@pytest.mark.parametrize("zone", ({}, {"strategy": "mapped"}), ids=("automatic", "mapped"))
def test_a_refinement_zone_does_not_change_the_decision(build, zone) -> None:
    # Uneven stations take the filling of a round panel off its surface too.
    model, face = build()
    refinement = Refinement(size=0.05, radius=0.05, center=(2.0, 0.0, 0.0))
    mesh = generate_hybrid_mesh_result(model, target_size=0.8, refinements=(refinement,), **zone).mesh
    assert mesh.hybrid_diagnostics["strategy_by_face"] == {face: "mapped"}


def test_a_flat_disc_and_a_flat_nurbs_patch_stay_mapped() -> None:
    model = GeometryModel()
    model.add_face(_rim(model, 4), surface=Plane((0.0, 0.0, 0.0), EAST, (0.0, 1.0, 0.0)))
    assert generate_mesh(model, target_size=0.4).quads
    model, _ = _shell(0.0)
    assert generate_mesh(model, target_size=0.4).quads


def test_the_stored_ends_of_a_round_surface_do_not_count() -> None:
    # A trim may go on past the stored height of its cylinder or cone.
    model, face = _pipe_panel()
    grid = mapped_face_grid(model, face) + (0.0, 0.0, 50.0)
    assert not leaves_surface(model, face, grid)
    assert fill_departure(model, face, grid)[0] < 1e-12


def test_a_filling_that_is_not_a_number_is_not_admitted(monkeypatch) -> None:
    model, face = _pipe_panel()
    grid = mapped_face_grid(model, face)
    grid[3, 3] = np.nan
    monkeypatch.setattr(_support_departure, "mapped_face_grid", lambda *args, **options: grid)
    assert leaves_surface(model, face)


def test_an_unevenly_parameterized_edge_is_not_taken_for_a_rim() -> None:
    # The last eighth of the lower edge goes 240 degrees round the pipe.
    model, sweep = GeometryModel(), math.radians(315.0)
    even = nurbs_circular_arc((0.0, 0.0, 0.0), EAST, (0.0, 1.0, 0.0), 1.0, 0.0, sweep)
    inner = sorted(set(even.knots[3:-3]))
    knots = even.knots[:3] + tuple(k for k, _ in zip((0.92, 0.94, 0.96), inner) for _ in range(2)) + even.knots[-3:]
    assert len(knots) == len(even.knots)
    lower = NurbsCurve(even.degree, knots, even.controls, even.weights)
    upper = EllipticArc((0.0, 0.0, 4.0), EAST, (0.0, 1.0, 0.0), 0.0, sweep)
    face = _between(model, lower, upper, Cylinder((0.0, 0.0, 0.0), UP, EAST, 1.0, 4.0))
    mesh = generate_hybrid_mesh_result(model, target_size=0.4, strategy="mapped", structural_preparation=False).mesh
    points = np.array(list(mesh.nodes.values()))
    assert face in mesh.grid_of_face and np.abs(np.hypot(points[:, 0], points[:, 1]) - 1.0).max() < 0.01


def test_a_turn_that_is_hidden_in_a_long_climb_is_counted() -> None:
    # Weights 50 to 1 put nearly all of the turn of the lower edge into its first eighth, while it climbs 80 radii.
    model, sweep = GeometryModel(), math.radians(315.0)
    wall = cylinder_to_nurbs(Cylinder((0.0, 0.0, 0.0), UP, EAST, 1.0, 100.0, 0.0, sweep))
    line = (0.0, 0.0, 1.0, 1.0)
    lower = CurveOnSurface(wall, NurbsCurve(1, line, ((0.0, 0.0), (1.0, 0.8)), (50.0, 1.0)))
    upper = CurveOnSurface(wall, NurbsCurve(1, line, ((1.0, 1.0), (0.0, 0.2))))
    points = model.add_points([tuple(curve.evaluate(end)) for curve in (lower, upper) for end in (0.0, 1.0)])
    edges = [model.add_curve(points[0], points[1], lower), model.add_line(points[1], points[2]),
             model.add_curve(points[2], points[3], upper), model.add_line(points[3], points[0])]
    face = model.add_face(edges, surface=Cylinder((0.0, 0.0, 0.0), UP, EAST, 1.0, 100.0))
    assert not has_single_rim(model, face)


@pytest.mark.parametrize("weight", (50.0, 5000.0))
def test_a_rim_with_a_very_unevenly_parameterized_edge_is_refused(weight) -> None:
    wall = cylinder_to_nurbs(Cylinder((0.0, 0.0, 0.0), UP, EAST, 2.0, 1.0, 0.0, math.radians(240.0)))
    model, sweep = GeometryModel(), math.radians(40.0)
    curves = [CurveOnSurface(wall, NurbsCurve(1, (0.0, 0.0, 1.0, 1.0), ((0.0, 0.0), (1.0, 0.0)), (weight, 1.0)))]
    curves += [EllipticArc((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), (6 + i) * sweep, sweep) for i in range(3)]
    points = model.add_points([tuple(curve.evaluate(0.0)) for curve in curves])
    edges = [model.add_curve(points[i], points[(i + 1) % 4], curves[i]) for i in range(4)]
    face = model.add_face(edges, surface=SHALLOW)
    assert not check_mappable(model, face).ok
    with pytest.raises(MeshError, match="single rim"):
        generate_mesh(model, target_size=10.0, overrides={edge: 1 for edge in model.edges})


def _patch_far_from_even():
    """A flat skew patch whose weights crowd nearly all of the chart at one side."""
    model = GeometryModel()
    net = (((0.0, 0.0, 0.0), (0.55, 1.0, 0.0)), ((0.45, 0.0, 0.0), (1.0, 1.0, 0.0)))
    surface = NurbsSurface(1, 1, (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), net, ((1.0, 1.0), (1000.0, 1000.0)))
    points = model.add_points([net[0][0], net[1][0], net[1][1], net[0][1]])
    edges = [model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)]
    return model, edges, surface


def test_a_flat_patch_with_very_uneven_weights_is_found_flat() -> None:
    model, edges, surface = _patch_far_from_even()
    face = model.add_face(edges, surface=Plane((0.0, 0.0, 0.0), EAST, (0.0, 1.0, 0.0)))
    model.set_face_parameterization(face, surface)
    assert generate_mesh(model, target_size=0.5).quads
    s, t = np.meshgrid(np.linspace(0.0, 1.0, 11), np.linspace(0.0, 1.0, 11))
    points = np.stack((0.45 * s + 0.55 * t, t, 0.0 * s), axis=-1).reshape(-1, 3)
    assert _distance(surface, points, 1e-4).max() < 1e-9


def _sampled(surface, points, count=1201):
    """Distance to the nearest of very many points of a surface."""
    t = np.linspace(0.0, 1.0, count)
    places = np.array([surface.evaluate(u, v) for u in t[::8] for v in t[::8]])
    return np.array([np.linalg.norm(places - point, axis=1).min() for point in points])


def test_the_distance_agrees_with_many_points_of_the_surface() -> None:
    t = np.linspace(0.0, 1.0, 41)
    arch = np.stack((3.0 * t, 0.0 * t, np.sin(math.pi * t)), axis=1)
    low = np.stack((3.0 * t, 0.0 * t + 2.0, 0.3 * np.sin(math.pi * t)), axis=1)
    side = np.stack((0.0 * t, 2.0 * t, 0.2 * np.sin(math.pi * t)), axis=1)
    dome = _shell(1.6)[0]
    surfaces = (RuledSurface(arch, low), CoonsSurface(arch, side + (3.0, 0.0, 0.0), low, side),
                next(iter(dome.faces.values())).surface)
    points = np.random.default_rng(7).uniform((0.2, 0.2, -0.5), (2.8, 1.8, 1.5), (40, 3))
    for surface in surfaces:
        near, sampled = _distance(surface, points, 1e-4), _sampled(surface, points)
        assert np.all(near <= sampled + 5e-4)
        assert near == pytest.approx(sampled, abs=0.03)


@pytest.mark.parametrize("u_range", ((0.0, 1.0), (1.0, 0.0)), ids=("along", "against"))
def test_a_narrow_bulge_between_the_knots_is_seen(u_range) -> None:
    k = (0.0, 0.0, 0.0, 0.126, 0.142, 0.1705, 0.1865, 1.0, 1.0, 1.0)
    net = [[(0.5 * (k[i + 1] + k[i + 2]), float(j), 0.6 if (i, j) == (3, 1) else 0.0) for j in range(3)] for i in range(7)]
    model = GeometryModel()
    face = _whole(model, replace(NurbsSurface(2, 2, k, (0.0, 0.0, 0.0, 1.0, 1.0, 1.0), net), u_range=u_range))
    assert not check_mappable(model, face).ok
    with pytest.raises(MeshError, match="bulges between its edges"):
        generate_mesh(model, target_size=1.0 / 32.0)


def test_a_wave_inside_one_knot_span_is_seen() -> None:
    # Flat at both ends and in the middle of the span, with a bulge on either side.
    k = (0.0,) * 7 + (0.14,) * 6 + (0.18,) * 6 + (1.0,) * 7
    xs = [*np.linspace(0.0, 0.2, 7), *np.linspace(0.2, 0.36, 7)[1:], *np.linspace(0.36, 1.0, 7)[1:]]
    wave = (0.0, 0.0, 3.2, -4.8, 3.2, 0.0, 0.0)
    net = [[(float(x), float(j), wave[i - 6] if 6 <= i <= 12 and j == 1 else 0.0) for j in range(3)] for i, x in enumerate(xs)]
    model = GeometryModel()
    face = _whole(model, NurbsSurface(6, 2, k, (0.0, 0.0, 0.0, 1.0, 1.0, 1.0), net))
    assert not check_mappable(model, face).ok


def test_a_bulge_after_a_long_span_in_which_the_surface_hardly_travels_is_seen() -> None:
    # Half of the parameters lie on the first thousandth of the patch, a fiftieth of them on a bulge 0.1 wide.
    k = (0.0,) * 7 + (0.56,) * 6 + (0.58,) * 6 + (1.0,) * 7
    xs = [*np.linspace(0.0, 0.001, 7), *np.linspace(0.001, 0.1, 7)[1:], *np.linspace(0.1, 1.0, 7)[1:]]
    net = [[(float(x), float(j), 0.4 if 8 <= i <= 10 and j == 1 else 0.0) for j in range(3)] for i, x in enumerate(xs)]
    model = GeometryModel()
    face = _whole(model, NurbsSurface(6, 2, k, (0.0, 0.0, 0.0, 1.0, 1.0, 1.0), net))
    assert not check_mappable(model, face).ok


@pytest.mark.parametrize("warp", (0.0, 0.25))
def test_a_flat_or_warped_patch_of_uneven_controls_needs_no_facets(warp, monkeypatch) -> None:
    k = (0.0,) * 3 + tuple(np.linspace(0.0, 1.0, 10).tolist()) + (1.0,) * 3
    at = [sum(k[i + 1:i + 4]) / 3.0 for i in range(12)]
    uneven = [[x + 0.13 * math.sin(math.pi * x) * math.sin(2.0 * math.pi * y) for y in at] for x in at]
    net = [[(x, y, warp * x * y) for x, y in zip(line, at)] for line in uneven]
    model = GeometryModel()
    face = _whole(model, NurbsSurface(3, 3, k, k, net))
    monkeypatch.setattr(_support_departure, "_facets", None)
    assert check_mappable(model, face).ok


def test_a_flat_patch_with_very_many_crowded_knots_is_checked_with_few_facets(monkeypatch) -> None:
    t = np.linspace(0.0, 1.0, 129)
    knots, at = (0.0, *t.tolist(), 1.0), (t ** 16).tolist()
    model = GeometryModel()
    face = _whole(model, NurbsSurface(1, 1, knots, knots, [[(x, y, 0.0) for y in at] for x in at]))
    made, facets = [], _support_departure._facets
    monkeypatch.setattr(_support_departure, "_facets", lambda *args: made.append(facets(*args)) or made[-1])
    assert check_mappable(model, face).ok
    assert all(one.shape[2] < 5000 for one in made)


@pytest.mark.parametrize("degrees", (60.0, 90.0, 180.0, 315.0))
def test_an_ordinary_nurbs_panel_of_a_pipe_needs_no_facets(degrees, monkeypatch) -> None:
    model = GeometryModel()
    face = _whole(model, cylinder_to_nurbs(Cylinder((0.0, 0.0, 0.0), UP, EAST, 2.0, 8.0, 0.0, math.radians(degrees))))
    monkeypatch.setattr(_support_departure, "_facets", None)
    assert check_mappable(model, face).ok and generate_mesh(model, target_size=0.5).quads


def test_a_twisted_patch_cut_from_a_larger_one_is_found_right() -> None:
    # Every line of equal parameter is straight; only the twist takes flat facets off the surface.
    lift = [[(a - 1.0 / 32.0) * (b - 1.0 / 32.0) for b in (0.0, 1.0)] for a in (0.0, 1.0)]
    net = [[(float(i), float(j), lift[i][j]) for j in (0, 1)] for i in (0, 1)]
    surface = NurbsSurface(1, 1, (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), net)
    model, chart = GeometryModel(), ((0.0, 0.0), (0.0625, 0.0), (0.0625, 0.0625), (0.0, 0.0625))
    points = model.add_points([tuple(surface.evaluate(*uv)) for uv in chart])
    edges = [model.add_curve(points[i], points[(i + 1) % 4], CurveOnSurface(
        surface, NurbsCurve(1, (0.0, 0.0, 1.0, 1.0), (chart[i], chart[(i + 1) % 4])))) for i in range(4)]
    face = model.add_face(edges, surface=surface)
    distance, size = fill_departure(model, face)
    assert distance <= 0.001 * size and generate_mesh(model, target_size=1.0 / 64.0).quads


@pytest.mark.parametrize("far", (10.0, 1e15, 1e17))
def test_a_face_cut_from_a_surface_that_reaches_very_far_keeps_its_shape(far) -> None:
    # A dent of 0.02 in a face of 1 x 1; the surface goes on to a row of points far away.
    net = [[(x, y, far if x == far else 0.02 if x == y == 0.5 else 0.0) for y in (0.0, 0.5, 1.0)]
           for x in (0.0, 0.5, 1.0, far)]
    surface = NurbsSurface(1, 1, (0.0, 0.0, 0.25, 0.5, 1.0, 1.0), (0.0, 0.0, 0.5, 1.0, 1.0), net)
    model, chart = GeometryModel(), ((0.0, 0.0), (0.5, 0.0), (0.5, 1.0), (0.0, 1.0))
    points = model.add_points([tuple(surface.evaluate(*uv)) for uv in chart])
    edges = [model.add_curve(points[i], points[(i + 1) % 4], CurveOnSurface(
        surface, NurbsCurve(1, (0.0, 0.0, 1.0, 1.0), (chart[i], chart[(i + 1) % 4])))) for i in range(4)]
    distance, _ = fill_departure(model, model.add_face(edges, surface=surface))
    assert distance == pytest.approx(0.02, rel=0.01)
    with pytest.raises(MeshError):
        generate_mesh(model, target_size=0.5)


@pytest.mark.parametrize("size", (1.0, 0.1, 0.001))
def test_a_small_part_of_a_large_surface_is_measured_as_closely(size) -> None:
    wall = cylinder_to_nurbs(Cylinder((0.0, 0.0, 0.0), UP, EAST, 1.0, 2.0, 0.0, 3.0))
    angle, z = np.meshgrid(1.0 + size * np.linspace(0.0, 1.0, 25), 1.0 + size * np.linspace(0.0, 1.0, 25))
    for off in (0.0, 0.02 * size):
        points = np.stack(((1.0 + off) * np.cos(angle), (1.0 + off) * np.sin(angle), z), axis=-1).reshape(-1, 3)
        assert _distance(wall, points, 5e-4 * size) == pytest.approx(off, abs=6e-4 * size)


def test_the_distance_from_a_leaning_extrusion_is_measured_square_to_its_lines() -> None:
    # Swept at 45 degrees along x: a point 0.1 outside the end of the profile is 0.1 / sqrt(2) from the surface.
    surface = ExtrudedSurface(EllipseDirectrix((0.0, 0.0, 0.0), EAST, (0.0, 1.0, 0.0)), (1.0, 0.0, 1.0))
    points = np.array([(1.1, 0.0, 0.0), (0.0, 1.1, 0.0), (3.1, 0.0, 2.0)])
    near = _distance(surface, points, 1e-5)
    assert near[0] == pytest.approx(0.1 / math.sqrt(2.0), abs=2e-5)
    assert np.all(near[1:] <= (0.1 + 2e-5, 0.1 / math.sqrt(2.0) + 2e-5))
    # Almost flat along x, the lines pass close to every point inside the profile.
    surface = ExtrudedSurface(EllipseDirectrix((0.0, 0.0, 0.0), EAST, (0.0, 1.0, 0.0)), (1000.0, 0.0, 1.0))
    assert _distance(surface, np.array([(0.9, 0.0, 0.0)]), 1e-5)[0] < 2e-4


def test_the_distance_past_the_tip_of_a_cone_is_that_to_the_tip() -> None:
    opening = Cone((0.0, 0.0, 0.0), UP, EAST, 0.0, 2.0, 2.0)
    points = np.array([(0.0, 0.0, -1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (2.0, 0.0, 1.0)])
    assert _distance(opening, points, 0.0) == pytest.approx((1.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)), abs=1e-12)
    assert _distance(CONE, points * (1.0, 1.0, -1.0) + (0.0, 0.0, 2.0), 0.0) == pytest.approx(
        (1.0, math.sqrt(0.5), 0.0, math.sqrt(0.5)), abs=1e-12)


def _unit_square(surface):
    model = GeometryModel()
    points = model.add_points([(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)])
    return model, model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)], surface=surface)


@pytest.mark.parametrize("crowd", (1e-2, 1e-4, 1e-6))
def test_a_flat_blend_whose_samples_crowd_at_its_ends_is_found_flat(crowd) -> None:
    # One hundredth of the parameters covers all but the ends of the square.
    t = np.r_[np.linspace(0.0, crowd, 50), np.linspace(1.0 - crowd, 1.0, 51)]
    x, y = np.stack((t, 0.0 * t, 0.0 * t), axis=1), np.stack((0.0 * t, t, 0.0 * t), axis=1)
    surface = CoonsSurface(x, y + EAST, x + (0.0, 1.0, 0.0), y)
    model, face = _unit_square(surface)
    assert check_mappable(model, face).ok and generate_mesh(model, target_size=0.25).quads
    points = np.random.default_rng(3).uniform((0.0, 0.0, 0.1), (1.0, 1.0, 0.1), (200, 3))
    for crowded in (surface, RuledSurface(x, x + (0.0, 1.0, 0.0))):
        assert _distance(crowded, points, 5e-4) == pytest.approx(0.1, abs=1e-9)


@pytest.mark.parametrize("weights", (
    ((1.0, 1.0), (1.0, 0.5)), ((1.0, 1.0), (1.0, 50.0)), ((1.0, 1.0), (1.0, 500.0)), ((1.0, 1000.0), (1000.0, 1.0)),
), ids=str)
def test_a_flat_nurbs_patch_is_found_flat_whatever_its_weights(weights) -> None:
    net = (((0.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ((1.0, 0.0, 0.0), (1.0, 1.0, 0.0)))
    surface = NurbsSurface(1, 1, (0.0, 0.0, 1.0, 1.0), (0.0, 0.0, 1.0, 1.0), net, weights)
    model = GeometryModel()
    assert check_mappable(model, _whole(model, surface)).ok
    if max(map(max, weights)) < 1000.0:     # beyond that the edges themselves are divided too unevenly to be filled
        assert generate_mesh(model, target_size=0.25).quads
    t = np.linspace(0.0, 1.0, 25)
    grid = np.stack((*np.meshgrid(t, t, indexing="ij"), np.zeros((25, 25))), axis=-1)
    assert _distance(surface, grid, 5e-4).max() <= 1e-9


@pytest.mark.parametrize("weight", (100.0, 1000.0, 1e6))
@pytest.mark.parametrize("middle", ((0.5, 0.5, 0.0), (0.08, 0.85, 0.0)), ids=("centred", "aside"))
def test_a_flat_nurbs_patch_with_one_heavy_control_is_found_flat_soon(weight, middle) -> None:
    at, knots = (0.0, 0.5, 1.0), (0.0,) * 3 + (1.0,) * 3
    net = [[(x, y, 0.0) for y in at] for x in at]
    net[1][1] = middle
    model = GeometryModel()
    face = _whole(model, NurbsSurface(2, 2, knots, knots, net, ((1.0, 1.0, 1.0), (1.0, weight, 1.0), (1.0, 1.0, 1.0))))
    asked, evaluate_many = [], NurbsSurface.evaluate_many
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(NurbsSurface, "evaluate_many", lambda self, uv: asked.append(1) or evaluate_many(self, uv))
        assert not leaves_surface(model, face)
    assert len(asked) < 100         # a search with thousands of small rounds took seconds
    assert generate_mesh(model, target_size=0.25).quads


@pytest.mark.parametrize("oval", (
    ExtrudedSurface(EllipseDirectrix((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 0.01, 0.0), 0.0, math.pi), (0.0, 0.0, 3.0), (0.0, 2.0)),
    ExtrudedSurface(EllipseDirectrix((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 0.01, 0.0)), (0.0, 0.0, 3.0)),
    ExtrudedSurface(EllipseDirectrix((0.0, 0.0, 0.0), (2.0, 0.0, 0.0), (0.0, 0.01, 0.0)), (0.0, 0.0, 1e14), v_range=(0.0, 3e-14)),
), ids=("two halves", "whole", "a long vector"))
def test_a_narrow_oval_with_one_rim_is_refused(oval) -> None:
    # So narrow that the filling of the rim is nowhere far from the wall.
    model = GeometryModel()
    model.add_face(_rim(model, 4, second=0.01), surface=oval)
    for mesh in (generate_mesh, generate_hybrid_mesh_result):
        with pytest.raises(MeshError, match="single rim"):
            mesh(model, target_size=10.0)


class _SlantedChart:
    """A quarter of a pipe wall whose chart is a slanted strip; it places no point farther off than ``reach``."""

    def __init__(self, reach):
        self.reach = reach

    def evaluate(self, u, v):
        if not (2.0 <= u <= 3.0 and u - 1e-12 <= v <= u + 1.0 + 1e-12):
            raise ValueError("outside the chart")
        angle = 0.5 * math.pi * (u - 2.0)
        return np.array([2.0 * math.cos(angle), 2.0 * math.sin(angle), 8.0 * (v - u)])

    def local_uv(self, point):
        u = 2.0 + min(max(math.atan2(point[1], point[0]) / (0.5 * math.pi), 0.0), 1.0)
        if abs(math.hypot(point[0], point[1]) - 2.0) > self.reach:
            if self.reach > 1e-11:
                raise RuntimeError("off the surface")
            return (math.nan, math.nan) if self.reach > 1e-13 else (math.inf, point[2])
        return u, u + point[2] / 8.0


@pytest.mark.parametrize("reach", (1.0, 1e-10, 1e-12, 1e-14))
def test_a_surface_of_another_kind_is_not_asked_for_places_outside_its_chart(reach) -> None:
    model = GeometryModel()
    arcs = [EllipticArc((0.0, 0.0, z), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), 0.0, math.pi / 2) for z in (0.0, 8.0)]
    face = _between(model, *arcs, _SlantedChart(reach))
    assert check_mappable(model, face).ok and generate_mesh(model, target_size=0.5).quads


class _NarrowBulge:
    """Flat but for a bulge three stations wide, between those for which the inverse is asked first."""

    def evaluate(self, u, v):
        t = 8.0 * (u - 0.203125)
        return np.array([u, v, 0.56 * math.sin(math.pi * t) ** 2 * v * (1.0 - v) if 0.0 < t < 1.0 else 0.0])

    def local_uv(self, point):
        return float(point[0]), float(point[1])


def test_a_narrow_bulge_of_a_surface_of_another_kind_is_seen() -> None:
    model, face = _unit_square(_NarrowBulge())
    assert not check_mappable(model, face).ok


def test_a_surface_of_very_many_pieces_is_measured_in_lots(monkeypatch) -> None:
    t = np.linspace(0.0, 1.0, 9)
    surface = RuledSurface(np.stack((t, 0.0 * t, 0.1 * np.sin(6.0 * t)), axis=1), np.stack((t, 0.0 * t + 1.0, 0.0 * t), axis=1))
    points = np.stack((t, t, 0.05 * t), axis=1)
    whole = _support_departure._distance(surface, points, 1e-3)
    lots, from_facets = [], _support_departure._from_facets
    monkeypatch.setattr(_support_departure, "_AT_ONCE", 500)
    monkeypatch.setattr(_support_departure, "_from_facets", lambda *args: lots.append(args) or from_facets(*args))
    assert np.array_equal(_support_departure._distance(surface, points, 1e-3), whole)
    assert len(lots) > 1


@pytest.mark.parametrize("n, near, turned", ((24, False, False), (24, False, True), (73, True, False)))
def test_a_net_of_many_tall_spikes_is_measured_with_few_triangles(n, near, turned, monkeypatch) -> None:
    # The filling passes between the spikes. Among 24 it is up to 1.7 % of the size away from them, and is refused;
    # 73 stand so close that no place of it is more than 0.44 % away from the nearest, which is within the limit.
    # Not asked for: 73 turned. The answer is the same, but the search takes some 50 million triangles and 25 s.
    looked = []
    k = (0.0, *np.linspace(0.0, 1.0, n).tolist(), 1.0)
    net = [[(i / (n - 1), j / (n - 1), 2.0 * (-1) ** (i + j) if 0 < i < n - 1 and 0 < j < n - 1 else 0.0)
            for j in range(n)] for i in range(n)]
    if turned:                          # so that the spikes lie along none of the axes
        first, second = np.array((1.0, -1.0, 0.0)) / math.sqrt(2.0), np.array((1.0, 1.0, -2.0)) / math.sqrt(6.0)
        net = (np.array(net) @ np.array((first, second, np.cross(first, second)))).tolist()
    model = GeometryModel()
    face = _whole(model, NurbsSurface(1, 1, k, k, net))
    from_triangles = _support_departure._from_triangles
    monkeypatch.setattr(_support_departure, "_from_triangles",
                        lambda points, corners: looked.append(len(points)) or from_triangles(points, corners))
    assert check_mappable(model, face).ok is near
    assert max(looked) <= 100_000       # at a time, for the memory
    assert sum(looked) <= 1_000_000     # in all, for the time


def test_a_rim_whose_length_cannot_be_found_is_refused_by_name() -> None:
    model, step = GeometryModel(), 2.0 * math.pi / 3.0
    arcs = [EllipticArc((0.0, 0.0, 2000.0), (2.0, 0.0, 2000.0), (0.0, 2.0, 0.0), i * step - 0.23, step) for i in range(3)]
    points = model.add_points([tuple(arc.evaluate(0.0)) for arc in arcs])
    edges = [model.add_curve(points[i], points[(i + 1) % 3], arcs[i]) for i in range(3)]
    face = model.add_face(edges, surface=Cylinder((0.0, 0.0, 0.0), UP, EAST, 2.0, 4000.0))
    assert not check_mappable(model, face).ok
    with pytest.raises(MeshError):
        generate_mesh(model, target_size=1000.0)


class _SkewedPipe:
    """A quarter of a pipe whose lines of equal parameter lean, with an inverse for its own points alone."""

    def __init__(self, lean):
        self.lean = lean

    def evaluate(self, u, v):
        angle = 0.5 * math.pi * u ** (1.0 + self.lean * v * (1.0 - v))
        return np.array([2.0 * math.cos(angle), 2.0 * math.sin(angle), 15.0 * v])

    def local_uv(self, point):
        if abs(math.hypot(point[0], point[1]) - 2.0) > 1e-10:
            raise ValueError("off the surface")
        v = min(max(point[2] / 15.0, 0.0), 1.0)
        angle = min(max(math.atan2(point[1], point[0]), 0.0), 0.5 * math.pi)
        return (angle / (0.5 * math.pi)) ** (1.0 / (1.0 + self.lean * v * (1.0 - v))), v


@pytest.mark.parametrize("lean", (4.0, 4e8))
def test_a_panel_of_another_kind_with_leaning_parameters_stays_mapped(lean) -> None:
    model = GeometryModel()
    face = _between(model, *[EllipticArc((0.0, 0.0, z), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), 0.0, 0.5 * math.pi)
                             for z in (0.0, 15.0)], _SkewedPipe(lean))
    assert check_mappable(model, face).ok
    nodes = np.array([node for node in generate_mesh(model, target_size=0.5).nodes.values()])
    assert np.abs(np.hypot(nodes[:, 0], nodes[:, 1]) - 2.0).max() < 1e-12


def test_a_chart_with_no_places_between_its_neighbouring_numbers_is_refused_by_name() -> None:
    # Half way up, the last number below 1 lies more than 50 degrees from 1.
    model = GeometryModel()
    face = _between(model, *[EllipticArc((0.0, 0.0, z), (2.0, 0.0, 0.0), (0.0, 2.0, 0.0), 0.0, 0.5 * math.pi)
                             for z in (0.0, 15.0)], _SkewedPipe(4e16))
    assert not check_mappable(model, face).ok
    with pytest.raises(MeshError, match="bulges between its edges"):
        generate_mesh(model, target_size=0.5)


class _Sheet:
    """No more than the kernel asks of a surface."""

    def __init__(self, rise, start=0.0):
        self.rise, self.start = rise, start

    def evaluate(self, u, v):
        u, v = u - self.start, v - self.start
        if not (0.0 <= u <= 1.0 and 0.0 <= v <= 1.0):
            raise ValueError("outside the chart")
        return np.array([u, v, 16.0 * self.rise * u * (1.0 - u) * v * (1.0 - v)])

    def local_uv(self, point):
        return float(point[0]) + self.start, float(point[1]) + self.start


class _StrictSheet(_Sheet):
    """Its inverse places its own points alone."""

    def local_uv(self, point):
        uv = super().local_uv(point)
        if abs(self.evaluate(*uv)[2] - point[2]) > 1e-10:
            raise ValueError("off the surface")
        return uv


@pytest.mark.parametrize("start", (0.0, 2.0))
def test_a_surface_of_another_kind_is_compared_through_what_every_surface_offers(start) -> None:
    model, face = _unit_square(_Sheet(0.0, start))
    assert check_mappable(model, face).ok and generate_mesh(model, target_size=0.5).quads
    for kind in (_Sheet, _StrictSheet):
        model, face = _unit_square(kind(0.2, start))
        assert not check_mappable(model, face).ok
        with pytest.raises(MeshError, match="Sheet"):
            generate_mesh(model, target_size=0.5)


def test_a_surface_that_gives_no_place_at_all_is_not_filled() -> None:
    class Silent(_Sheet):
        asked = False

        def evaluate(self, u, v):
            if self.asked:
                raise RuntimeError("no place")
            return super().evaluate(u, v)

    surface = Silent(0.0)
    model, face = _unit_square(surface)
    surface.asked = True
    with pytest.raises(MeshError, match="no places to compare it with"):
        generate_mesh(model, target_size=0.5)
