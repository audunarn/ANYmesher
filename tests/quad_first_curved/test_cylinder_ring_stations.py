"""Trimmed cylinder strips get common rings; square-ended cylinders are untouched."""
from __future__ import annotations

import math

import numpy as np
import pytest
from anygeometry.exact_curves import EllipticArc
from anygeometry.model import GeometryModel
from anygeometry.surfaces import Cylinder

from anymesher.errors import MeshError
from anymesher.hybrid import generate_hybrid_mesh_result
from anymesher.quad.options import QuadMeshingOptions

from _renumbering import check_renumbering

RADIUS = 6.0
PITCH = math.radians(7.5)
SIZE = 0.5


def strips(slope, count=6, length=8.0, shift=0.0):
    """``count`` strips of a z-axis cylinder, cut at z = length + slope * x."""
    g = GeometryModel()
    angles = [k * PITCH for k in range(count + 1)]

    def point(angle, z):
        return (RADIUS * math.cos(angle), RADIUS * math.sin(angle), z + shift)

    bottom = [g.add_point(*point(a, 0.0)) for a in angles]
    top = [g.add_point(*point(a, length + slope * RADIUS * math.cos(a))) for a in angles]
    lines = [g.add_line(b, t) for b, t in zip(bottom, top)]
    faces = []
    for k in range(count):
        low = g.add_curve(bottom[k], bottom[k + 1], EllipticArc(
            (0.0, 0.0, shift), (RADIUS, 0.0, 0.0), (0.0, RADIUS, 0.0), angles[k], PITCH))
        high = g.add_curve(top[k + 1], top[k], EllipticArc(
            (0.0, 0.0, length + shift), (RADIUS, 0.0, slope * RADIUS), (0.0, RADIUS, 0.0),
            angles[k + 1], -PITCH))
        surface = Cylinder((0.0, 0.0, shift - 1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0),
                           RADIUS, length + 20.0, start_angle=-0.1, sweep_angle=2.0)
        faces.append(g.add_face((low, lines[k + 1], high, lines[k]),
                                corners=(0, 1, 2, 3), surface=surface))
    g.add_sheet(tuple(faces))
    return g, faces, lines


def mesh(g, faces):
    return generate_hybrid_mesh_result(
        g, target_size=SIZE, quad_options=QuadMeshingOptions(), layout_policy="adaptive",
        face_ids=tuple(faces)).mesh


def quality(result, low=1.5, high=6.0):
    """Share of axis/hoop aligned quads, and triangles away from both ends."""
    aligned = total = inside = 0
    for body in (*result.quads.values(), *result.tris.values()):
        points = np.array([result.nodes[n] for n in body], dtype=float)
        total += 1
        if len(body) == 3:
            inside += low < points[:, 2].mean() < high
            continue
        edges = np.roll(points, -1, axis=0) - points
        axial = np.abs(edges[:, 2]) / np.linalg.norm(edges, axis=1)
        angle = np.degrees(np.arccos(np.clip(axial, 0.0, 1.0)))
        aligned += bool(np.all(np.minimum(angle, 90.0 - angle) <= 10.0))
    return aligned / total, inside


def axial_stations(result, angle):
    return sorted(round(float(p[2]), 6) for p in map(np.asarray, result.nodes.values())
                  if abs(math.atan2(p[1], p[0]) - angle) < 1e-6)


def test_mitred_strips_carry_common_rings():
    g, faces, _ = strips(slope=1.0)
    result = mesh(g, faces)
    share, inside = quality(result)
    assert share >= 0.85
    assert inside == 0
    rings = [axial_stations(result, k * PITCH) for k in range(7)]
    common = set(rings[0]).intersection(*rings[1:])
    assert {round(SIZE * k, 6) for k in range(1, 20)} <= common


def test_rings_follow_the_model_not_the_global_origin():
    shift = 0.137
    g, faces, _ = strips(slope=1.0, shift=shift)
    moved = axial_stations(mesh(g, faces), 0.0)
    g, faces, _ = strips(slope=1.0)
    base = axial_stations(mesh(g, faces), 0.0)
    assert moved == pytest.approx([z + shift for z in base], abs=2e-6)


def test_square_ended_strips_keep_their_own_division():
    g, faces, lines = strips(slope=0.0, length=8.2)
    result = mesh(g, faces)
    # 8.2 / 0.5 rounds to 16 equal spans, not a 0.5 m grid with a remainder.
    assert axial_stations(result, 0.0)[1] == pytest.approx(8.2 / 16, abs=1e-6)


def test_a_ringed_quality_rejection_falls_back_to_the_unringed_mesh(monkeypatch):
    import anymesher.hybrid as hybrid
    from anymesher.quad.validate import QuadQualityRejected

    original = hybrid.validate_planar_quad_result
    calls = []

    def reject_first(*args, **kwargs):
        calls.append(None)
        if len(calls) == 1:
            raise QuadQualityRejected("forced")
        return original(*args, **kwargs)

    monkeypatch.setattr(hybrid, "validate_planar_quad_result", reject_first)
    g, faces, _ = strips(slope=1.0)
    result = mesh(g, faces)
    assert result.hybrid_diagnostics["ring_stations_fallback"].startswith("forced")
    check_renumbering(result)
    assert quality(result)[0] < 0.5


def test_a_ring_never_crosses_an_inward_dipping_trim():
    """Codex review: the z = 4 ring left the face and the seed refused."""
    theta, phase, amplitude, centre = 1.4 / RADIUS, 0.1, 100.0, 103.9
    g = GeometryModel()
    bottom = [g.add_point(RADIUS * math.cos(a), RADIUS * math.sin(a), 0.0) for a in (0.0, theta)]
    top = [g.add_point(RADIUS * math.cos(a), RADIUS * math.sin(a),
                       centre - amplitude * math.cos(a - phase)) for a in (0.0, theta)]
    lines = [g.add_line(b, t) for b, t in zip(bottom, top)]
    low = g.add_curve(bottom[0], bottom[1], EllipticArc(
        (0, 0, 0), (RADIUS, 0, 0), (0, RADIUS, 0), 0.0, theta))
    high = g.add_curve(top[1], top[0], EllipticArc(
        (0, 0, centre), (RADIUS, 0, -amplitude * math.cos(phase)),
        (0, RADIUS, -amplitude * math.sin(phase)), theta, -theta))
    face = g.add_face((low, lines[1], high, lines[0]), corners=(0, 1, 2, 3), surface=Cylinder(
        (0, 0, -1), (0, 0, 1), (1, 0, 0), RADIUS, 120, start_angle=-0.1, sweep_angle=1.0))
    g.add_sheet((face,))
    result = generate_hybrid_mesh_result(
        g, target_size=1.0, quad_options=QuadMeshingOptions(), layout_policy="adaptive",
        face_ids=(face,)).mesh
    assert result.quads


def test_a_hole_does_not_switch_rings_on_for_a_square_ended_face():
    """Codex review: the hole's interval was compared with the outer sides."""
    import runpy
    from pathlib import Path

    from anymesher.quad.domain import CylindricalQuadDomain
    from anymesher.quad import ring_stations

    helpers = runpy.run_path(str(Path(__file__).parents[1]
                                 / "test_cylinder_support_frame_parameterization.py"))
    model, face = helpers["_rect_patch"](
        False, sweep=0.4, z1=3.2, hole=((0.42, 0.56), (1.1, 1.9)))
    seen = []
    original = ring_stations.ring_station_parameters

    def record(*args, **kwargs):
        seen.append(original(*args, **kwargs))
        return seen[-1]

    import anymesher.quad.boundary as boundary
    saved = boundary.ring_station_parameters
    boundary.ring_station_parameters = record
    try:
        generate_hybrid_mesh_result(
            model, target_size=SIZE, quad_options=QuadMeshingOptions(),
            layout_policy="adaptive", face_ids=(face,))
    finally:
        boundary.ring_station_parameters = saved
    assert seen == [{}]


@pytest.mark.parametrize("neighbour", ("beam", "legacy-plate"))
def test_rings_do_not_break_members_or_legacy_neighbours(neighbour):
    """Codex review: both rebuild the shared line from its division count only."""
    from anygeometry.surfaces import Plane

    g, faces, lines = strips(slope=1.0, count=1, length=8.2)
    options = dict(target_size=SIZE, quad_options=QuadMeshingOptions(), layout_policy="adaptive")
    if neighbour == "beam":
        options.update(face_ids=tuple(faces), beam_edges=(lines[0],))
    else:
        edge = g.edges[lines[0]]
        a, b = (np.asarray(g.vertex_position(v)) for v in (edge.start, edge.end))
        inward = -0.5 * np.array((1.0, 0.0, 0.0))
        c, d = g.add_point(*(b + inward)), g.add_point(*(a + inward))
        plate = g.add_face(
            (lines[0], g.add_line(edge.end, c), g.add_line(c, d), g.add_line(d, edge.start)),
            corners=(0, 1, 2, 3), surface=Plane(tuple(a), tuple(b - a), tuple(inward)))
        g.add_sheet((plate,))
        options.update(face_ids=(*faces, plate), quad_face_ids=tuple(faces))
    assert generate_hybrid_mesh_result(g, **options).mesh.quads


def test_a_stage_cancellation_is_not_retried_without_rings():
    g, faces, _ = strips(slope=1.0)
    fired = []

    def cancel(phase):
        if phase == "quad-first:face-seed" and not fired:
            fired.append(phase)
            return True
        return False

    with pytest.raises(MeshError, match="cancelled"):
        generate_hybrid_mesh_result(
            g, target_size=SIZE, quad_options=QuadMeshingOptions(), layout_policy="adaptive",
            face_ids=tuple(faces), cancellation_check=cancel)


def test_a_ring_through_trim_vertices_is_not_kept():
    from anymesher.quad.ring_stations import ring_constraints

    outline = ((0.0, 0.0), (1.4, 0.0), (1.4, 4.8), (1.1, 4.0), (1.0, 3.8), (0.9, 4.0), (0.0, 4.5))
    ring = ((0.0, 4.0), (1.4, 4.0))
    assert ring_constraints((ring,), np.empty((0, 2)), outline, 0.5) == ()
    square = ((0.0, 0.0), (1.4, 0.0), (1.4, 5.0), (0.0, 5.0))
    assert len(ring_constraints((ring,), np.empty((0, 2)), square, 0.5)) == 1


def test_a_geometry_change_during_meshing_stays_refused():
    g, faces, _ = strips(slope=1.0)
    fired = []

    def mutate(phase):
        if phase == "quad-first:face-seed" and not fired:
            fired.append(g.add_point(100.0, 100.0, 100.0))
        return False

    with pytest.raises(MeshError, match="changed"):
        generate_hybrid_mesh_result(
            g, target_size=SIZE, quad_options=QuadMeshingOptions(), layout_policy="adaptive",
            face_ids=tuple(faces), cancellation_check=mutate)


def test_rings_reach_every_connected_plate():
    """Codex review: a second plate beyond the first web kept its own division."""
    from anygeometry.surfaces import Plane

    g, faces, lines = strips(slope=1.0, count=1, length=8.2)
    line, webs, outer = lines[0], [], []
    for step in (1, 2):
        edge = g.edges[line]
        a, b = (np.asarray(g.vertex_position(v)) for v in (edge.start, edge.end))
        inward = np.array((-0.8, 0.0, 0.0))
        d = g.add_point(a[0] + inward[0], a[1], a[2])
        c = g.add_point(b[0] + inward[0], b[1], b[2] - 0.4)
        far = g.add_line(d, c)
        webs.append(g.add_face(
            (line, g.add_line(edge.end, c), far, g.add_line(d, edge.start)),
            corners=(0, 1, 2, 3),
            surface=Plane(tuple(a), tuple(a + (1.0, 0.0, 0.0) - a), (0.0, 0.0, 1.0))))
        line = far
        outer.append(far)
    g.add_sheet(tuple(webs))
    from anymesher.quad.boundary import BoundaryStationRegistry
    from anymesher.quad import ring_stations

    seen = []
    saved = BoundaryStationRegistry.for_domains.__func__

    def record(cls, *args, **kwargs):
        seen.append(saved(cls, *args, **kwargs))
        return seen[-1]

    BoundaryStationRegistry.for_domains = classmethod(record)
    try:
        generate_hybrid_mesh_result(
            g, target_size=SIZE, quad_options=QuadMeshingOptions(), layout_policy="adaptive",
            face_ids=(*faces, *webs))
    finally:
        BoundaryStationRegistry.for_domains = classmethod(saved)
    assert set(outer) <= seen[0].ring_edges


def test_an_over_budget_strip_builds_no_ring_points(monkeypatch):
    """Codex review: the ring grid was built before the seed budget refused it."""
    import anymesher.quad.seed as seed

    built = []
    original = seed.ring_interior_points

    def record(*args, **kwargs):
        built.append(original(*args, **kwargs))
        return built[-1]

    monkeypatch.setattr(seed, "ring_interior_points", record)
    g, faces, _ = strips(slope=0.5, count=1)
    with pytest.raises(MeshError, match="fine candidate budget"):
        generate_hybrid_mesh_result(
            g, target_size=0.004, quad_options=QuadMeshingOptions(), layout_policy="adaptive",
            face_ids=tuple(faces))
    assert built and all(value is None for value in built)


def _long_outline(count, step=0.5):
    up = [(0.0, k * step) for k in range(count + 1)]
    return tuple([(x + 0.8, y) for x, y in up] + up[::-1]), tuple(
        ((0.0, k * step), (0.8, k * step)) for k in range(1, count))


def test_the_ring_edge_check_is_not_quadratic(monkeypatch):
    from anymesher.quad import ring_stations

    outline, rings = _long_outline(2000)
    calls = []
    original = ring_stations.orient2d
    monkeypatch.setattr(ring_stations, "orient2d",
                        lambda *a: calls.append(None) or original(*a))
    kept = ring_stations.ring_constraints(rings, np.empty((0, 2)), outline, 0.5)
    assert len(kept) == len(rings)
    assert len(calls) <= 60 * len(rings)


def test_long_ring_work_polls_cancellation():
    from anymesher.quad import ring_stations

    outline, rings = _long_outline(2000)
    polls = []
    ring_stations.ring_constraints(
        rings, np.empty((0, 2)), outline, 0.5, lambda phase: polls.append(phase) or False)
    assert len(polls) >= len(rings) // 256 and set(polls) == {"quad-first:rings"}
    with pytest.raises(MeshError, match="cancelled"):
        ring_stations.ring_constraints(rings, np.empty((0, 2)), outline, 0.5, lambda phase: True)


def test_cancelling_in_the_ring_phase_cancels_the_mesh():
    g, faces, _ = strips(slope=1.0)
    fired = []

    def cancel(phase):
        if phase == "quad-first:rings":
            fired.append(phase)
            return True
        return False

    with pytest.raises(MeshError, match="cancelled"):
        generate_hybrid_mesh_result(
            g, target_size=SIZE, quad_options=QuadMeshingOptions(), layout_policy="adaptive",
            face_ids=tuple(faces), cancellation_check=cancel)
    assert len(fired) == 1
