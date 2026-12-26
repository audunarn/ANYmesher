"""The batched seed screen must not change one accepted point or poll."""
import math
import sys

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


def _direct(domain, outer, size, field=None, **kwargs):
    polls = []
    made = seed._adaptive_interior_points(domain, outer, (), size, field, polls.append, **kwargs)
    return made.shape, made.tobytes(), tuple(polls)


def _square(side_x, side_y=None):
    from anymesher.quad.domain import PlanarQuadDomain
    side_y = side_x if side_y is None else side_y
    g = GeometryModel()
    face = g.add_face(g.add_polyline(g.add_points(
        ((0, 0, 0), (side_x, 0, 0), (side_x, side_y, 0), (0, side_y, 0))), close=True), surface=None)
    return g, PlanarQuadDomain.from_geometry(g, face)


def _scalar(monkeypatch, call):
    with monkeypatch.context() as patch:
        patch.setattr(screen, "lift_rows", lambda *_: None)
        return call()


def test_a_declined_batch_never_resumes_screening(monkeypatch):
    """Three batches with only the second declined: the third must see its points."""
    _, domain = _square(4.0)
    outer = ((0, 0), (2, -.25), (4, 0), (4.25, 2), (4, 4), (2, 4.25), (0, 4), (-.25, 2))

    def call():
        return _direct(domain, outer, 1.0, curved_pairs=True)

    expected = _scalar(monkeypatch, call)
    prepare, calls = screen.SeedScreen.prepare, []

    def second_declines(self, uv):
        calls.append(self.ready)
        return None if len(calls) == 2 else prepare(self, uv)

    monkeypatch.setattr(screen.SeedScreen, "prepare", second_declines)
    assert call() == expected
    assert calls == [True, True, False]


@pytest.mark.parametrize("scale", (1.0e155, 1.0e-160))
def test_extreme_magnitudes_use_the_scalar_code(monkeypatch, scale):
    _, domain = _square(3.0)
    # Same chart axes; only the ring rows and target carry the magnitude.
    outer = tuple((x * scale, y * scale) for x, y in ((0, 0), (1.5, 0), (3, 0), (3, 1), (0, 1)))
    rings = tuple((x * scale, y * scale) for x, y in ((1, .5), (2, .5)))
    made = screen.SeedScreen(domain, (outer,), scale, None, 1.0, 0.45)
    assert not made.ready
    if scale > 1.0:
        with np.errstate(all="ignore"):
            call = lambda: _direct(domain, outer, scale, ring_points=rings)  # noqa: E731
            assert call() == _scalar(monkeypatch, call)


def test_size_errors_and_custom_sizes_stay_scalar():
    from anymesher.refinement import SizeField
    geometry, domain = _square(3.0, 2.0)
    outer = ((0, 0), (1.5, 0), (3, 0), (3, 2), (0, 2))
    field = SizeField(geometry, 1.0, (refine_at((10000.0, 0.0, 0.0), 0.25),))

    class Stop(Exception):
        pass

    def stop(label):
        raise Stop(label)

    with np.errstate(over="raise"), pytest.raises(Stop):
        seed._adaptive_interior_points(domain, outer, (), 1.0, field, stop)
    broken = SizeField(geometry, 1.0, (refine_at((0.0, 0.0, 0.0), 0.25),))
    broken._sources = [np.zeros((1, 2))]
    with pytest.raises(Stop):
        seed._adaptive_interior_points(domain, outer, (), 1.0, broken, stop)
    plain = SizeField(geometry, 1.0, ())
    assert screen.SeedScreen(domain, (outer,), 1.0, plain, 1.0, 0.45).ready
    plain.size_at = lambda points: np.full(1, 1.0)
    assert not screen.SeedScreen(domain, (outer,), 1.0, plain, 1.0, 0.45).ready


def _audit(points, triangles, size, check, domain=None):
    from types import SimpleNamespace
    return seed._targeted_reseed(
        _square(3.0)[1] if domain is None else domain,
        SimpleNamespace(points=np.asarray(points, dtype=float), triangles=np.asarray(triangles)),
        size, None, check)


def test_reseed_audit_keeps_the_scalar_order_and_refusals():
    # Sound triangles: no position is needed after the audit, so no refusal either.
    geometry, domain = _square(3.0)
    polls = []
    assert not len(_audit(((1, 1), (2, 1), (1, 2)), ((0, 1, 2),), 1.0, polls.append, domain))
    assert polls == ["quad-first:adaptive-reseed-audit"]
    # An invalid row index is reported after its audit poll, as before.
    polls.clear()
    with pytest.raises(IndexError):
        _audit(((0, 0), (1, 0), (0, 1)), ((0, 1, 4),), 1.0, polls.append)
    assert polls == ["quad-first:adaptive-reseed-audit"]
    # Neither overflow in the screen nor a malformed row may overtake the scalar code.
    polls.clear()
    with np.errstate(over="raise"), pytest.raises(FloatingPointError):
        _audit(((0, 0), (1e160, 0), (0, 1e160)), ((0, 1, 2),), 1.0, polls.append)
    assert polls == ["quad-first:adaptive-reseed-audit"]

    def stop(label):
        raise KeyboardInterrupt(label)

    with np.errstate(over="raise"), pytest.raises(KeyboardInterrupt):
        _audit(((0, 0), (1e80, 0), (0, 1e80)), ((0, 1, 2),), 1.0, stop)
    polls.clear()
    with pytest.raises(ValueError):
        _audit(((0, 0), (1, 0), (0, 1)), ((0, 1, 2, 0),), 1.0, polls.append)
    assert not polls
    # A leading NaN distance leaves ``min`` undecided, as in the original scan.
    points = ((float("nan"), 0), (0, 0), (3, 0), (0, .05))
    assert len(_audit(points, ((1, 2, 3),), 10.0, None)) == 1


def test_reseed_offers_the_neighbours_of_a_poor_triangle():
    # Row 0 is a sliver, rows 1 and 2 share its long and a short edge, row 3 is apart.
    points = ((0, 0), (2, 0), (1, .05), (1, -1.5), (2, 1.5), (0, 2.5), (1, 2.5), (0, 1.5))
    rows = ((0, 1, 2), (0, 3, 1), (1, 4, 2), (5, 7, 6))
    polls = []
    made = _audit(points, rows, .1, polls.append)
    assert polls == ["quad-first:adaptive-reseed-audit"] + ["quad-first:adaptive-reseed"] * 3
    centres = [np.mean(np.asarray(points, dtype=float)[list(row)], axis=0) for row in rows[:3]]
    assert made.tobytes() == np.asarray(centres).tobytes()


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


def _seed_domain(make):
    """A public mesh run's own domain, boundary and size for its seed call."""
    geometry, face = make()
    seen = []
    original = seed._adaptive_interior_points
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(seed, "_adaptive_interior_points",
                      lambda *args, **kwargs: (seen.append(args), original(*args, **kwargs))[1])
        generate_hybrid_mesh_result(geometry, target_size=0.3, face_ids=(face,),
                                    quad_options=QuadMeshingOptions(), layout_policy="adaptive")
    return geometry, face, seen[0]


def test_original_positions_match_scalar_lifts_bit_for_bit():
    for make in (_planar, _cylinder):
        _, _, (domain, outer, holes, size, field, *_) = _seed_domain(make)
        made = screen.SeedScreen(domain, (outer, *holes), size, field, 1.0, 0.28)
        assert made.ready
        for point in outer:
            assert np.asarray(made.original_lift(point)).tobytes() == np.asarray(domain.lift(point)).tobytes()


@pytest.mark.parametrize("restore", (False, True))
@pytest.mark.parametrize("stage", ("adaptive-coarse-seed", "adaptive-fine-seed"))
def test_a_staged_face_edit_during_a_poll_is_seen_like_the_scalar_code(monkeypatch, stage, restore):
    """The support is replaced without advancing the revision, as a transaction stages it."""
    from dataclasses import replace
    geometry, face, (domain, outer, holes, size, field, *_) = _seed_domain(_cylinder)
    original = geometry.faces[face]
    assert original.surface.height == 10
    staged = replace(original, surface=Cylinder(
        (0, 0, -2), (0, 0, 1), (1, 0, 0), 2.0, 20, start_angle=-0.1, sweep_angle=2.2))

    def call():
        polls = []

        def poll(label):
            polls.append(label)
            here = sum(stage in item for item in polls)
            if here == 3:
                geometry._faces[face] = staged
            elif restore and here == 12:
                geometry._faces[face] = original

        try:
            made = seed._adaptive_interior_points(domain, outer, holes, size, field, poll)
        finally:
            geometry._faces[face] = original
        return made.tobytes(), tuple(polls)

    plain = seed._adaptive_interior_points(domain, outer, holes, size, field, None).tobytes()
    changed = call()
    if not (restore and "fine" in stage):  # there, too few fine points are kept to differ
        assert changed[0] != plain  # the edit matters, so a missed one cannot pass
    assert _scalar(monkeypatch, call) == changed


def test_a_parameterization_present_when_binding_is_not_screened(monkeypatch):
    from dataclasses import replace
    geometry, face, (domain, outer, holes, size, field, *_) = _seed_domain(_cylinder)
    original = geometry.faces[face]
    staged = replace(original, parameterization=Cylinder(
        (0, 0, -3), (0, 0, 1), (1, 0, 0), 2.0, 20, start_angle=-1, sweep_angle=4))
    plain = seed._adaptive_interior_points(domain, outer, holes, size, field, None).tobytes()

    def call():
        polls = []

        def poll(label):
            polls.append(label)
            if "fine" in label:
                geometry._faces[face] = original

        geometry._faces[face] = staged
        try:
            return seed._adaptive_interior_points(
                domain, outer, holes, size, field, poll).tobytes(), tuple(polls)
        finally:
            geometry._faces[face] = original

    made = call()
    assert made[0] != plain
    assert _scalar(monkeypatch, call) == made


def _tilted():
    """Normal coordinates whose products underflow in the scalar distances."""
    from anymesher.quad.domain import PlanarQuadDomain
    e = 2.0 ** -570
    geometry = GeometryModel()
    face = geometry.add_face(geometry.add_polyline(geometry.add_points(tuple(
        (e * (u + v), v + e * u, u) for u, v in ((0, 0), (8, 0), (11, 7), (4, 8), (-1, 5)))),
        close=True), surface=None)
    return PlanarQuadDomain.from_geometry(geometry, face)


def test_error_settings_made_before_the_call_reach_the_scalar_code(monkeypatch):
    from types import SimpleNamespace
    domain = _tilted()

    def outcome(function):
        polls = []

        with np.errstate(under="raise"):
            try:
                made = function(polls.append).tobytes()
            except FloatingPointError:
                made = "refused"
        return made, tuple(polls)

    points = np.asarray([(i, j) for j in range(24) for i in range(24)], dtype=float) / 8 + (1, 1)
    cells = np.asarray([(24*j + i, 24*j + i + 1, 24*j + i + 24)
                        for j in range(23) for i in range(23)])
    for call in (
        lambda: outcome(lambda poll: seed._adaptive_interior_points(
            domain, domain.outer_chart, (), 1.0, None, poll)),
        lambda: outcome(lambda poll: seed._targeted_reseed(
            domain, SimpleNamespace(points=points, triangles=cells), 1.0, None, poll)),
    ):
        made = call()
        if sys.platform != "darwin":   # NumPy does not report this underflow on macOS
            assert made[0] == "refused"
        assert _scalar(monkeypatch, call) == made


def test_ring_stations_are_polled_for():
    # One poll per 256 offered stations, counted here because every other
    # comparison runs both sides through the same loop.
    _, domain = _square(4.0, 3.0)
    outer = ((0, 0), (2, 0), (4, 0), (4, 3), (0, 3))
    stations = [(1 + (i % 20) * .1, 1 + (i // 20) * .05) for i in range(300)]
    _, _, polls = _direct(domain, outer, 1.0, ring_points=stations)
    assert polls == (("quad-first:adaptive-coarse-seed",) * 2 + ("quad-first:adaptive-fine-seed",) * 6)


def test_polls_once_before_every_grid_row():
    _, domain = _square(4.0, 3.0)
    outer = ((0, 0), (2, 0), (4, 0), (4, 3), (0, 3))
    _, _, polls = _direct(domain, outer, 1.0)
    assert polls == (("quad-first:adaptive-coarse-seed",) * 3 + ("quad-first:adaptive-fine-seed",) * 6)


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
