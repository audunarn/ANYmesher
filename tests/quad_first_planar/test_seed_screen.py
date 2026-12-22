"""The batched seed screen must not change one accepted point or poll."""
import math

import numpy as np
import pytest
from anygeometry import Cylinder, GeometryModel, punch_hole
from anygeometry.curves import EllipticArc

from anymesher.errors import MeshError
from anymesher.hybrid import generate_hybrid_mesh_result
from anymesher.quad import _seed_screen as screen
from anymesher.quad import seed
from anymesher.quad.options import QuadMeshingOptions
from anymesher.refinement import refine_at


def _planar(offset=(0.0, 0.0, 0.0), hole=False):
    g = GeometryModel()
    corners = ((0, 0), (9, 1), (11, 7), (4, 8), (-1, 5))
    vertices = g.add_points(tuple(
        (x + offset[0], y + offset[1], offset[2]) for x, y in corners))
    face = g.add_face(g.add_polyline(vertices, close=True), surface=None)
    if hole:
        face, _ = punch_hole(g, face, (5.0 + offset[0], 4.0 + offset[1], offset[2]), 1.2)
    return g, face


def _cylinder():
    g, radius, theta, height, amplitude = GeometryModel(), 2.0, 2.0, 6.0, 1.0
    low = [g.add_point(radius * math.cos(a), radius * math.sin(a), 0.0) for a in (0.0, theta)]
    high = [g.add_point(radius * math.cos(a), radius * math.sin(a),
                        height - amplitude * math.cos(a)) for a in (0.0, theta)]
    sides = [g.add_line(a, b) for a, b in zip(low, high)]
    first = g.add_curve(low[0], low[1], EllipticArc(
        (0, 0, 0), (radius, 0, 0), (0, radius, 0), 0.0, theta))
    last = g.add_curve(high[1], high[0], EllipticArc(
        (0, 0, height), (radius, 0, -amplitude), (0, radius, 0), theta, -theta))
    face = g.add_face((first, sides[1], last, sides[0]), corners=(0, 1, 2, 3), surface=Cylinder(
        (0, 0, -1), (0, 0, 1), (1, 0, 0), radius, 10, start_angle=-0.1, sweep_angle=theta + 0.2))
    g.add_sheet((face,))
    return g, face


CASES = {
    "plane": (_planar, 0.3, ()),
    "hole": (lambda: _planar(hole=True), 0.3, ()),
    "graded": (_planar, 0.5, (refine_at((5.0, 4.0, 0.0), 0.12, 0.3),)),
    "far": (lambda: _planar((1.0e4, -3.0e4, 50.0)), 0.4, ()),
    "cylinder": (_cylinder, 0.3, ()),
}


def _record(monkeypatch, case):
    """Seed arrays, polls and the published mesh of one generation."""
    make, size, refinements = CASES[case]
    geometry, face = make()
    seen = []
    with monkeypatch.context() as patch:
        for name, at in (("_adaptive_interior_points", 4), ("_targeted_reseed", 3)):
            def watched(domain, *args, _original=getattr(seed, name), _name=name, _at=at, **kwargs):
                polls = []
                args = list(args)
                args[_at] = polls.append
                made = _original(domain, *args, **kwargs)
                seen.append((_name, made.shape, made.tobytes(), tuple(polls)))
                return made
            patch.setattr(seed, name, watched)
        mesh = generate_hybrid_mesh_result(
            geometry, target_size=size, face_ids=(face,), refinements=refinements,
            quad_options=QuadMeshingOptions(), layout_policy="adaptive").mesh
    assert {row[0] for row in seen} == {"_adaptive_interior_points", "_targeted_reseed"}
    nodes = {key: np.asarray(value, dtype=float).tobytes() for key, value in mesh.nodes.items()}
    return seen, nodes, dict(mesh.quads), dict(mesh.tris)


@pytest.mark.parametrize("case", CASES)
def test_screen_matches_the_scalar_predicate(monkeypatch, case):
    verdicts = []
    decide = screen.SeedScreen.decide

    def counted(self, row, *, coarse):
        verdicts.append(decide(self, row, coarse=coarse))
        return verdicts[-1]

    monkeypatch.setattr(screen.SeedScreen, "decide", counted)
    screened = _record(monkeypatch, case)
    assert verdicts and verdicts.count(screen.UNDECIDED) < 0.01 * len(verdicts)

    # A wide band sends most decisions through the scalar replay, mixed with
    # screened ones, so both must agree on one shared set of kept points.
    verdicts.clear()
    with monkeypatch.context() as patch:
        patch.setattr(screen, "_RELATIVE_BAND", 5.0e-4)
        assert _record(monkeypatch, case) == screened
    assert screen.UNDECIDED in verdicts and screen.KEEP in verdicts

    # Without the screen every decision is the original scalar one.
    verdicts.clear()
    with monkeypatch.context() as patch:
        patch.setattr(seed, "lift_rows", lambda *_: None)
        patch.setattr(screen, "lift_rows", lambda *_: None)
        assert _record(monkeypatch, case) == screened
    assert not verdicts


def test_screen_failing_midway_keeps_the_points_already_accepted(monkeypatch):
    screened = _record(monkeypatch, "plane")
    prepare, calls = screen.SeedScreen.prepare, []

    def once(self, uv):
        calls.append(len(uv))
        return prepare(self, uv) if len(calls) == 1 else None

    monkeypatch.setattr(screen.SeedScreen, "prepare", once)
    assert _record(monkeypatch, "plane") == screened
    assert len(calls) == 2


def test_rows_near_a_threshold_are_undecided():
    geometry, face = _planar()
    from anymesher.quad.domain import PlanarQuadDomain
    domain = PlanarQuadDomain.from_geometry(geometry, face)
    made = screen.SeedScreen(domain, (domain.outer_chart,), 1.0, None, 1.0, 0.45)
    assert made.ready
    made.keep((0.0, 0.0, 0.0, 1.0, screen.KEEP))
    limit = 0.65
    for x, expected in ((limit - 1e-6, screen.REJECT), (limit, screen.UNDECIDED),
                        (limit + 1e-10, screen.UNDECIDED), (limit + 1e-6, screen.KEEP)):
        assert made.decide((x, 0.0, 0.0, 1.0, screen.KEEP), coarse=True) == expected
    # The size deciding which separation applies is guarded as well.
    assert made.decide((3.0, 0.0, 0.0, 0.999999, screen.KEEP), coarse=False) == screen.UNDECIDED


def test_stale_source_is_refused_after_a_poll(monkeypatch):
    geometry, face = _cylinder()
    polls = []

    def touch(label):
        if "adaptive-fine-seed" in label:
            polls.append(label)
            if len(polls) == 5:
                geometry.add_point(100.0, 0.0, 0.0)

    with pytest.raises(MeshError):
        generate_hybrid_mesh_result(
            geometry, target_size=0.3, face_ids=(face,), quad_options=QuadMeshingOptions(),
            layout_policy="adaptive", cancellation_check=touch)
    assert len(polls) == 5


def test_suspect_triangles_never_miss_a_poor_one():
    rng = np.random.default_rng(7)
    xyz = rng.normal(size=(900, 3)) * (1.0, 1.0, 1.0e-3) + 1.0e3
    triangles = np.arange(900).reshape((-1, 3))
    xyz[triangles[0, 2]] = 0.5 * (xyz[triangles[0, 0]] + xyz[triangles[0, 1]])
    xyz[triangles[1]] = xyz[triangles[1, 0]]
    found = set(screen.suspect_triangles(xyz, triangles, 12.0).tolist())
    for row, (a, b, c) in enumerate(triangles):
        p, q, r = xyz[[a, b, c]]
        longest = max(np.linalg.norm(q - p), np.linalg.norm(r - q), np.linalg.norm(p - r))
        area = np.linalg.norm(np.cross(q - p, r - p))
        if area <= 0 or longest ** 2 / area > 12.0:
            assert row in found
    assert {0, 1} <= found and len(found) < 300
