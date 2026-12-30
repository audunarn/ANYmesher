"""Direct extension contracts, independent of the public NumPy normalization."""

import numpy as np
import pytest

from anymesher import native_cpp
from anymesher.errors import MeshError

pytestmark = pytest.mark.skipif(
    not native_cpp.NATIVE_CPP_AVAILABLE, reason="requires a compiled extension"
)


def test_unaligned_and_reversed_buffers_preserve_row_order():
    points = np.ndarray((4, 2), dtype=np.float64, buffer=bytearray(65), offset=1)
    points[:] = [[0, 0], [1, 0], [1, 1], [0, 1]]
    rows = np.ndarray((2, 3), dtype=np.int32, buffer=bytearray(25), offset=1)
    rows[:] = [[0, 1, 2], [0, 2, 3]]
    rows = rows[::-1]
    assert native_cpp._compiled.orient2d_many(points, rows) == [1.0, 1.0]
    assert native_cpp._compiled.triangle_adjacency(rows) == [
        (0, 1, 1, -1), (0, 2, 0, 1), (0, 3, 0, -1), (1, 2, 1, -1), (2, 3, 0, -1)
    ]


def test_bad_index_precedes_nonmanifold_and_releases_buffer():
    rows = np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4], [-1, 1, 2]], dtype=np.int64)
    before = rows.copy()
    with pytest.raises(ValueError, match="negative index"):
        native_cpp._compiled.triangle_adjacency(rows)
    np.testing.assert_array_equal(rows, before)
    rows.resize((5, 3))
    with pytest.raises(IndexError, match="missing point"):
        native_cpp._compiled.orient2d_many(np.zeros((1, 2)), rows)
    rows.resize((6, 3))


def test_legacy_repeated_index_and_empty_input():
    rows = np.array([[0, 0, 1]], dtype=np.int64)
    assert native_cpp._compiled.triangle_adjacency(rows) == [(0, 0, 0, -1), (0, 1, 0, 0)]
    assert native_cpp._compiled.triangle_adjacency(rows[:0]) == []
    assert native_cpp._compiled.orient2d_many(np.zeros((0, 2)), rows[:0]) == []


def _unaligned(values, dtype):
    source = np.asarray(values, dtype=dtype)
    result = np.ndarray(source.shape, dtype=dtype, buffer=bytearray(source.nbytes + 1), offset=1)
    result[...] = source
    assert result.flags.c_contiguous and not result.flags.aligned
    return result


@pytest.mark.parametrize("bad_row", [-1, 3])
@pytest.mark.parametrize("wrapped", [False, True])
def test_recombination_checks_node_rows_even_without_a_candidate(bad_row, wrapped):
    points = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
    triangles = np.array([[0, 1, bad_row]], dtype=np.int64)
    before = triangles.copy()
    inputs = (
        points, triangles, np.array([41], dtype=np.int64),
        np.array([21, 80, 35], dtype=np.int64), np.array([0], dtype=np.int64),
        np.empty((0, 2), dtype=np.int64),
    )
    with pytest.raises(MeshError if wrapped else RuntimeError, match="invalid node row"):
        if wrapped:
            native_cpp.native_recombination_decisions(
                *inputs, min_scaled_jacobian=0.0, max_aspect_ratio=10.0,
                min_angle=0.0, max_angle=180.0, max_warpage=1.0, max_exchange_work=10,
            )
        else:
            empty = np.empty(0, dtype=np.int64)
            native_cpp._compiled.recombine_decisions(
                *inputs, empty, empty, 0.0, 10.0, 0.0, 180.0, 1.0, 10,
            )
    np.testing.assert_array_equal(triangles, before)


@pytest.mark.parametrize("dtype", [np.int16, np.uint32, np.int64])
def test_quality_reads_unaligned_strided_matrices(dtype):
    points = _unaligned([[0, 0, 0], [2, 0, 0], [1, 1, 0], [0, 1, 0]], np.float64)
    rows = _unaligned([[0, 1, 2], [0, 2, 3]], dtype)[::-1]
    quality = native_cpp._compiled.element_quality
    expected = quality(points.copy(), rows.copy(), 3)
    assert quality(points, rows, 3) == expected


def test_triangulation_reads_unaligned_vectors_and_matrices():
    points = _unaligned([[0, 0], [1, 0], [0, 1]], np.float64)
    edges = _unaligned([[0, 1], [1, 2], [2, 0]], np.int64)
    loop = _unaligned([0, 1, 2], np.int64)
    offsets = _unaligned([0], np.int64)
    rows, _ = native_cpp._compiled.constrained_triangulate(
        points, edges, loop, np.empty(0, dtype=np.int64), offsets,
    )
    assert len(rows) == 1 and sorted(rows[0]) == [0, 1, 2]


def test_unaligned_surface_inputs_and_flip_row_order():
    points = _unaligned([[0, 0], [1, 0], [0, 1]], np.float64)
    metrics = _unaligned([[1, 0, 0, 1]] * 3, np.float64)
    edges = _unaligned([[0, 1]], np.int64)
    triangles = _unaligned([[0, 2, 1]], np.int64)
    rows, report = native_cpp._compiled.native_v2_local_edge_flip(
        points, triangles, edges, metrics, native_cpp.orient2d, 1,
    )
    assert rows == [(0, 1, 2)]
    assert report["flip_count"] == 0
    np.testing.assert_array_equal(triangles, [[0, 2, 1]])

    cells = _unaligned([[0, 1, 2, -1]], np.int64)
    fixed = _unaligned([[2]], np.int64)
    result, moved, _ = native_cpp._compiled.native_v2_constrained_smoothing(
        points, cells, fixed, edges, metrics, native_cpp.orient2d, 0, 1, 0.5,
    )
    assert moved == []
    np.testing.assert_array_equal(result, points)
