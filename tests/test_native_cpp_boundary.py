from __future__ import annotations

import numpy as np
import pytest

from anymesher import native_cpp
from anymesher.triangulation import incircle as adaptive_incircle
from anymesher.triangulation import orient2d as adaptive_orient2d


POINTS = np.array(
    ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)), dtype=np.float64
)
TRIANGLES = np.array(((0, 1, 2), (0, 2, 3)), dtype=np.int64)
EXPECTED_INCIDENCE = np.array(
    ((0, 1, 0, -1), (0, 2, 0, 1), (0, 3, 1, -1),
     (1, 2, 0, -1), (2, 3, 1, -1)),
    dtype=np.int64,
)


def _near_degenerate_predicate_signs() -> tuple[int, int, int, int, int]:
    above = (2.0, np.nextafter(2.0, np.inf))
    below = (2.0, np.nextafter(2.0, -np.inf))
    triangle = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
    inside = (0.0, np.nextafter(-1.0, 0.0))
    outside = (0.0, np.nextafter(-1.0, -np.inf))
    boundary = (0.0, -1.0)
    return tuple(
        int(np.sign(value))
        for value in (
            adaptive_orient2d((0.0, 0.0), (1.0, 1.0), above),
            adaptive_orient2d((0.0, 0.0), (1.0, 1.0), below),
            adaptive_incircle(*triangle, inside),
            adaptive_incircle(*triangle, outside),
            adaptive_incircle(*triangle, boundary),
        )
    )


def _native_predicate_signs() -> tuple[int, int, int, int, int]:
    above = (2.0, np.nextafter(2.0, np.inf))
    below = (2.0, np.nextafter(2.0, -np.inf))
    triangle = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
    inside = (0.0, np.nextafter(-1.0, 0.0))
    outside = (0.0, np.nextafter(-1.0, -np.inf))
    boundary = (0.0, -1.0)
    return tuple(
        int(np.sign(value))
        for value in (
            native_cpp.orient2d((0.0, 0.0), (1.0, 1.0), above),
            native_cpp.orient2d((0.0, 0.0), (1.0, 1.0), below),
            native_cpp.incircle(*triangle, inside),
            native_cpp.incircle(*triangle, outside),
            native_cpp.incircle(*triangle, boundary),
        )
    )


@pytest.mark.parametrize("backend", ["python", "compiled"])
@pytest.mark.parametrize("clockwise", [False, True])
def test_incircle_raw_winding_and_normalized_oracle(monkeypatch, backend, clockwise):
    if backend == "python":
        monkeypatch.setattr(native_cpp, "_compiled", None)
    elif not native_cpp.NATIVE_CPP_AVAILABLE:
        pytest.skip("requires a compiled extension")

    triangle = ((1.0, 0.0), (0.0, 1.0), (-1.0, 0.0))
    if clockwise:
        triangle = triangle[::-1]
    winding = -1 if clockwise else 1
    # Exercise clear decisions and uncertain values one ULP from the circle.
    for y, normalized in (
        (0.0, 1),
        (-2.0, -1),
        (np.nextafter(-1.0, 0.0), 1),
        (-1.0, 0),
        (np.nextafter(-1.0, -np.inf), -1),
    ):
        point = (0.0, y)
        assert np.sign(adaptive_incircle(*triangle, point)) == normalized
        assert np.sign(native_cpp.incircle(*triangle, point)) == winding * normalized


def test_python_fallback_orientation_and_incidence(monkeypatch) -> None:
    monkeypatch.setattr(native_cpp, "_compiled", None)

    np.testing.assert_allclose(
        native_cpp.orient2d_many(POINTS, TRIANGLES), (1.0, 1.0)
    )
    np.testing.assert_array_equal(
        native_cpp.triangle_edge_incidence(TRIANGLES), EXPECTED_INCIDENCE
    )
    assert native_cpp.orient2d(POINTS[0], POINTS[1], POINTS[2]) > 0.0
    assert native_cpp.incircle(POINTS[0], POINTS[1], POINTS[2], (0.5, 0.5)) > 0.0


def test_adaptive_predicates_have_deterministic_near_degenerate_truth_values() -> None:
    assert _near_degenerate_predicate_signs() == (1, -1, 1, -1, 0)
    assert _near_degenerate_predicate_signs() == (1, -1, 1, -1, 0)


def test_python_boundary_fallback_matches_adaptive_near_degenerate_predicates(
    monkeypatch,
) -> None:
    monkeypatch.setattr(native_cpp, "_compiled", None)

    assert _native_predicate_signs() == _near_degenerate_predicate_signs()


@pytest.mark.skipif(
    not native_cpp.NATIVE_CPP_AVAILABLE, reason="optional C++ extension not built"
)
def test_compiled_boundary_matches_adaptive_near_degenerate_predicates() -> None:
    assert _native_predicate_signs() == _near_degenerate_predicate_signs()


@pytest.mark.parametrize("dtype", (np.int32, np.int64, np.uint32, np.uint64))
def test_integer_connectivity_widths_are_equivalent(dtype) -> None:
    actual = native_cpp.triangle_edge_incidence(TRIANGLES.astype(dtype))
    np.testing.assert_array_equal(actual, EXPECTED_INCIDENCE)


def test_nonmanifold_connectivity_fails_closed() -> None:
    triangles = np.array(((0, 1, 2), (1, 0, 3), (0, 1, 4)), dtype=np.int64)
    with pytest.raises(ValueError, match="nonmanifold"):
        native_cpp.triangle_edge_incidence(triangles)


@pytest.mark.skipif(
    not native_cpp.NATIVE_CPP_AVAILABLE, reason="optional C++ extension not built"
)
def test_compiled_batch_matches_scalar_predicate() -> None:
    expected = np.array(
        [native_cpp.orient2d(*(POINTS[index] for index in triangle)) for triangle in TRIANGLES]
    )
    np.testing.assert_allclose(
        native_cpp.orient2d_many(POINTS, TRIANGLES), expected, rtol=0.0, atol=0.0
    )


@pytest.mark.parametrize("backend", ["python", "compiled"])
@pytest.mark.parametrize("invalid", [-1, np.iinfo(np.uint64).max])
def test_negative_or_wrapped_triangle_rows_are_refused(monkeypatch, backend, invalid):
    if backend == "python":
        monkeypatch.setattr(native_cpp, "_compiled", None)
    elif not native_cpp.NATIVE_CPP_AVAILABLE:
        pytest.skip("requires a compiled extension")

    rows = np.array([[0, 1, invalid]], dtype=np.uint64 if invalid > 0 else np.int64)
    before = rows.copy()
    with pytest.raises(IndexError, match="missing point"):
        native_cpp.orient2d_many(POINTS, rows)
    with pytest.raises(ValueError, match="negative index"):
        native_cpp.triangle_edge_incidence(rows)
    np.testing.assert_array_equal(rows, before)

    empty = np.empty((0, 3), dtype=np.int64)
    assert native_cpp.orient2d_many(POINTS, empty).shape == (0,)
    assert native_cpp.triangle_edge_incidence(empty).shape == (0, 4)


@pytest.mark.parametrize("backend", ["python", "compiled"])
def test_batch_orientation_preserves_uncertain_signs_across_chunks(monkeypatch, backend):
    if backend == "python":
        monkeypatch.setattr(native_cpp, "_compiled", None)
    elif not native_cpp.NATIVE_CPP_AVAILABLE:
        pytest.skip("requires a compiled extension")

    # n*n - (n-1)*(n+1) is one. Both products round to n*n in binary64.
    n = 2.0**40
    points = np.array([[0., 0.], [n, n - 1], [n + 1, n], [1., 0.], [0., 1.]])
    special = np.array([[0, 1, 2], [0, 2, 1], [0, 1, 1]], dtype=np.int64)
    expected = [native_cpp.orient2d(*points[row]) for row in special]
    assert expected == [1.0, -1.0, 0.0]
    rows = np.vstack((np.tile([0, 3, 4], (4095, 1)), special))
    actual = native_cpp.orient2d_many(points, rows)
    np.testing.assert_array_equal(actual[:-3], np.ones(4095))
    np.testing.assert_array_equal(actual[-3:], expected)
    if backend == "compiled":
        assert native_cpp._compiled.orient2d_many(points, special) == expected
