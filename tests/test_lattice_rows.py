"""Target lattice rows preserve strict ray crossings, work and cancellation."""
import numpy as np
import pytest

from anymesher import surface_mesh as surface


OUTER = np.array([(0., 0.), (15., 0.), (15., 8.), (11., 8.), (9., 3.),
                  (7., 8.), (5., 8.), (3., 4.), (2., 8.), (0., 8.)])
HOLES = [np.array([(5., 1.), (7., 1.), (6., 3.)]),
         np.array([(12., 4.), (13., 4.), (13., 6.), (12., 6.)])]
LINES = [np.array([(1., 0.), (1., 8.)])]


@pytest.mark.parametrize("scale", [1., 1.e-200, 1.e200])
def test_even_odd_matches_independent_point_loop_at_vertices(scale):
    ring = OUTER * scale
    xs = np.unique(np.r_[np.linspace(-1., 16., 79) * scale, ring[:, 0]])
    xs = np.r_[xs, np.nextafter(xs, -np.inf), np.nextafter(xs, np.inf)]
    with np.errstate(all="ignore"):
        for y in np.unique(np.r_[ring[:, 1], 5.5 * scale]):
            expected = [surface._inside_scalar((x, y), ring) for x in xs]
            np.testing.assert_array_equal(surface._inside_row(xs, y, ring), expected)


@pytest.mark.parametrize("options", [{}, {"alignment": "dominant_boundary"},
                                    {"metric_tensor": [[4., .5], [.5, 2.]]}])
def test_projected_row_and_pointwise_lattices_are_identical(options, monkeypatch):
    def generate():
        stats, events = {}, []
        points = surface._target_points(
            OUTER, HOLES, LINES, .35, statistics=stats, cancellation_check=events.append,
            **options)
        return points.tobytes(), stats, events

    calls = []
    original = surface._inside_row

    def row(*args):
        calls.append(len(args[0]))
        return original(*args)

    monkeypatch.setattr(surface, "_inside_row", row)
    result = generate()
    assert calls and result[1]["accepted_points"] and result[1]["distance_checks"]
    assert result[2] == ["native target lattice"]
    calls.clear()
    monkeypatch.setattr(surface, "_inside", surface._inside_scalar)
    assert result == generate()
    assert not calls


def test_row_boundary_cancellation_aborts_before_more_work(monkeypatch):
    outer = np.array([(0., 0.), (10., 0.), (10., 300.), (0., 300.)])
    saved = outer.copy()
    phases, rows = [], []
    original = surface._inside_row

    def row(*args):
        rows.append(args[1])
        return original(*args)

    def stop(phase):
        phases.append(phase)
        if len(phases) == 2:
            raise RuntimeError("cancel row")

    monkeypatch.setattr(surface, "_inside_row", row)
    with pytest.raises(RuntimeError, match="cancel row"):
        surface._target_points(outer, (), (), 1., cancellation_check=stop)
    assert phases == ["native target lattice"]*2
    assert len(rows) == 256
    np.testing.assert_array_equal(outer, saved)


def test_many_crossings_at_exact_vertices_and_adjacent_floats():
    # Downward teeth on the upper side of a comb.
    boundary = [(0., 0.), (40., 0.), (40., 4.)]
    for x in range(38, 0, -4):
        boundary.extend([(x, 4.), (x, 2.), (x-1., 2.), (x-1., 4.)])
    ring = np.array([*boundary, (0., 4.)])
    xs = np.arange(-1., 42.)
    xs = np.r_[xs, np.nextafter(xs, -np.inf), np.nextafter(xs, np.inf)]
    assert len(surface._ray_crossings(ring, 3.)) > 8
    for y in (np.nextafter(2., 0.), 2., 3., 4.):
        expected = [surface._inside_scalar((x, y), ring) for x in xs]
        np.testing.assert_array_equal(surface._inside_row(xs, y, ring), expected)


@pytest.mark.parametrize("width", [3.8, 4.2, 4.6])
def test_narrow_shifted_rows_with_strict_numpy_errors(width, monkeypatch):
    outer = np.array([(0., 0.), (width, 0.), (width, 10.), (0., 10.)])
    with np.errstate(all="raise"):
        made = surface._target_points(outer, (), (), 1.)
        monkeypatch.setattr(surface, "_inside", surface._inside_scalar)
        expected = surface._target_points(outer, (), (), 1.)
    assert made.tobytes() == expected.tobytes()


def test_many_holes_limit_crossing_evaluation_to_their_y_extent(monkeypatch):
    holes = [
        np.array([(x, y), (x+.6, y), (x+.6, y+.7), (x, y+.7)])
        for x in range(1, 21) for y in range(1, 51)
    ]
    outer = np.array([(0., 0.), (22., 0.), (22., 52.), (0., 52.)])
    calls = []
    original = surface._inside_row

    def observe(xs, y, ring):
        if ring[:, 0].min() > 0.:
            calls.append(y)
            assert ring[:, 1].min() <= y < ring[:, 1].max()
        return original(xs, y, ring)

    monkeypatch.setattr(surface, "_inside_row", observe)
    made = surface._target_points(outer, holes, (), 1.)
    assert len(made) and 0 < len(calls) <= len(holes)
    # Compare with pointwise admission on a smaller set spanning exact row boundaries.
    first_y = np.sqrt(3.) / 4.
    subset = [holes[i] - (0., 1.-first_y) for i in range(0, 300, 50)]
    batched = surface._target_points(outer, subset, (), 1.)
    monkeypatch.setattr(surface, "_inside", surface._inside_scalar)
    scalar = surface._target_points(outer, subset, (), 1.)
    assert batched.tobytes() == scalar.tobytes()
