"""Optional C++17 kernels with deterministic NumPy-friendly fallbacks.

The extension is intentionally small.  Packaging can build it when a compiler
is available, while source checkouts retain the exact Python predicates used by
the reference triangulator.  This module is the stable boundary consumed by
benchmarks and higher-level native algorithms.
"""

from __future__ import annotations

from collections.abc import Sequence
from importlib.util import find_spec
from types import TracebackType
from typing import Any

import numpy as np

from ._coordinate_range import require_coordinate_range
from .errors import MeshError
from .native import NativeTriangulation


_extension_spec = find_spec(f"{__package__}._native")
if _extension_spec is None:  # Optional for source/developer installations.
    _compiled = None
else:  # A present but unloadable artifact is a packaging failure, not absence.
    from . import _native as _compiled


NATIVE_CPP_AVAILABLE = _compiled is not None
COMPILED_TRIANGULATION_AVAILABLE = bool(
    _compiled is not None and callable(getattr(_compiled, "constrained_triangulate", None))
)
COMPILED_QUALITY_PIPELINE_AVAILABLE = bool(
    _compiled is not None
    and all(
        callable(getattr(_compiled, name, None))
        for name in (
            "pslg_segment_memberships",
            "pslg_domain_classification",
            "validate_triangulation",
            "recombine_decisions",
            "element_quality",
        )
    )
)
_NATIVE_V2_REQUIRED_SYMBOLS = (
    "native_v2_metric_lengths",
    "native_v2_gradation_limit",
    "native_v2_mutable_t3_insert",
    "native_v2_local_edge_flip",
    "native_v2_constrained_smoothing",
)


def _native_v2_symbol_state() -> tuple[str, ...]:
    if _compiled is None:
        return ()
    return tuple(
        name
        for name in _NATIVE_V2_REQUIRED_SYMBOLS
        if callable(getattr(_compiled, name, None))
    )


def _complete_native_v2_available() -> bool:
    """Return availability while rejecting every loaded incomplete v2 ABI."""

    if _compiled is None:
        return False
    present = _native_v2_symbol_state()
    if len(present) != len(_NATIVE_V2_REQUIRED_SYMBOLS):
        raise RuntimeError(
            "present ANYmesher native-v2 extension has an incomplete ABI: "
            f"present={present!r}, required={_NATIVE_V2_REQUIRED_SYMBOLS!r}"
        )
    return True


COMPILED_NATIVE_V2_AVAILABLE = _complete_native_v2_available()

NATIVE_V2_SIGNAL_CHECK_INTERVAL = 4096
_NATIVE_V2_GEOMETRY_LIMITED_PREFIX = "ANYMESHER_NATIVE_V2_GEOMETRY_LIMITED:"
_NATIVE_V2_PREDICATE_UNCERTAIN_PREFIX = "ANYMESHER_NATIVE_V2_PREDICATE_UNCERTAIN:"


class _CancellationSentinel(BaseException):
    pass


def _strict_float64_matrix(value: Any, columns: int, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array before native dispatch")
    if (
        value.dtype != np.dtype(np.float64)
        or not value.dtype.isnative
        or value.ndim != 2
        or value.shape[1] != columns
        or not value.flags.c_contiguous
        or not value.flags.aligned
        or not np.all(np.isfinite(value))
    ):
        raise TypeError(
            f"{name} must be an aligned C-contiguous native float64 matrix with {columns} columns"
        )
    return value


def _strict_int64_matrix(value: Any, columns: int, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array before native dispatch")
    if (
        value.dtype != np.dtype(np.int64)
        or not value.dtype.isnative
        or value.ndim != 2
        or value.shape[1] != columns
        or not value.flags.c_contiguous
        or not value.flags.aligned
    ):
        raise TypeError(
            f"{name} must be an aligned C-contiguous native int64 matrix with {columns} columns"
        )
    return value


def _strict_int64_vector(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray):
        raise TypeError(f"{name} must be a numpy array before native dispatch")
    if (
        value.dtype != np.dtype(np.int64)
        or not value.dtype.isnative
        or value.ndim != 1
        or not value.flags.c_contiguous
        or not value.flags.aligned
    ):
        raise TypeError(f"{name} must be an aligned C-contiguous native int64 vector")
    return value


class CompiledNativeBoundary:
    """Strict adapter for the built-in C++17 constrained triangulator."""

    name = "anymesher-cpp17"

    def triangulate(
        self,
        points: np.ndarray,
        segments: np.ndarray,
        outer_loop: np.ndarray,
        hole_loops: tuple[np.ndarray, ...],
    ) -> NativeTriangulation:
        return self.triangulate_cancellable(
            points,
            segments,
            outer_loop,
            hole_loops,
            cancellation_check=None,
        )

    def triangulate_cancellable(
        self,
        points: np.ndarray,
        segments: np.ndarray,
        outer_loop: np.ndarray,
        hole_loops: tuple[np.ndarray, ...],
        *,
        cancellation_check: Any = None,
    ) -> NativeTriangulation:
        if not COMPILED_TRIANGULATION_AVAILABLE:
            raise MeshError("compiled triangulation capability is unavailable")
        made_points = _strict_float64_matrix(points, 2, "points")
        require_coordinate_range(made_points)
        made_segments = _strict_int64_matrix(segments, 2, "segments")
        made_outer = _strict_int64_vector(outer_loop, "outer_loop")
        made_holes = tuple(
            _strict_int64_vector(hole, f"hole_loops[{number}]")
            for number, hole in enumerate(hole_loops)
        )
        offsets = np.zeros(len(made_holes) + 1, dtype=np.int64)
        if made_holes:
            offsets[1:] = np.cumsum([len(hole) for hole in made_holes], dtype=np.int64)
            hole_indices = np.ascontiguousarray(np.concatenate(made_holes), dtype=np.int64)
        else:
            hole_indices = np.empty(0, dtype=np.int64)

        captured: list[tuple[BaseException, TracebackType | None]] = []

        def checked(phase: str) -> None:
            if cancellation_check is None:
                return
            try:
                cancellation_check(phase)
            except BaseException as error:
                captured.append((error, error.__traceback__))
                raise _CancellationSentinel from None

        try:
            raw_triangles, diagnostics = _compiled.constrained_triangulate(
                made_points,
                made_segments,
                made_outer,
                hole_indices,
                offsets,
                checked if cancellation_check is not None else None,
            )
        except _CancellationSentinel:
            error, traceback = captured[0]
            raise error.with_traceback(traceback)
        except RuntimeError as error:
            raise MeshError(str(error)) from error
        triangles = np.ascontiguousarray(raw_triangles, dtype=np.int64).reshape((-1, 3))
        return NativeTriangulation(made_points, triangles, diagnostics)


_COMPILED_BOUNDARY = CompiledNativeBoundary()


def compiled_native_boundary() -> CompiledNativeBoundary | None:
    return _COMPILED_BOUNDARY if COMPILED_TRIANGULATION_AVAILABLE else None


def orient2d(
    first: Sequence[float], second: Sequence[float], third: Sequence[float]
) -> float:
    """Signed twice-area using the compiled long-double path when present."""

    a = np.asarray(first, dtype=np.float64)
    b = np.asarray(second, dtype=np.float64)
    c = np.asarray(third, dtype=np.float64)
    if a.shape != (2,) or b.shape != (2,) or c.shape != (2,):
        raise ValueError("orient2d points must be 2-vectors")
    require_coordinate_range((a, b, c))
    if _compiled is not None:
        candidate = float(_compiled.orient2d(*a, *b, *c))
    else:
        candidate = float(
            (b[0] - a[0]) * (c[1] - a[1])
            - (b[1] - a[1]) * (c[0] - a[0])
        )
    # Bound the products of the determinant that was evaluated (anchored at
    # ``a``); another anchoring does not bound its roundoff.
    ax, ay = b - a
    bx, by = c - a
    error = 8.0 * np.finfo(float).eps * (abs(ax * by) + abs(ay * bx))
    if not abs(candidate) > error:
        from .triangulation import orient2d as adaptive_orient2d

        return adaptive_orient2d(a, b, c)
    return candidate


def incircle(
    first: Sequence[float],
    second: Sequence[float],
    third: Sequence[float],
    point: Sequence[float],
) -> float:
    """Return the raw in-circle determinant, with sign set by vertex order.

    For a counterclockwise triangle an interior point gives a positive value
    and an exterior point gives a negative value. Clockwise order reverses
    those signs. A point on the circle gives zero in either order. Use
    ``anymesher.triangulation.incircle`` for an interior-positive predicate
    independent of the winding of a nondegenerate triangle.
    """

    values = [np.asarray(item, dtype=np.float64) for item in (first, second, third, point)]
    if any(item.shape != (2,) for item in values):
        raise ValueError("incircle points must be 2-vectors")
    require_coordinate_range(values)
    a, b, c, d = values
    offsets = np.vstack((a - d, b - d, c - d))
    if _compiled is not None:
        candidate = float(_compiled.incircle(*a, *b, *c, *d))
    else:
        # No bound here covers a pivoted-LU determinant: use the exact path.
        candidate = float("nan")
    first_offset, second_offset, third_offset = offsets
    first_lift, second_lift, third_lift = np.sum(offsets * offsets, axis=1)
    # The permanent: bound the products before the cross products cancel.
    ax, ay = first_offset
    bx, by = second_offset
    cx, cy = third_offset
    scale = (
        first_lift * (abs(bx * cy) + abs(by * cx))
        + second_lift * (abs(ax * cy) + abs(ay * cx))
        + third_lift * (abs(ax * by) + abs(ay * bx))
    )
    if not abs(candidate) > 32.0 * np.finfo(float).eps * scale:
        from .triangulation import incircle as adaptive_incircle
        from .triangulation import orient2d as adaptive_orient2d

        candidate = adaptive_incircle(a, b, c, d)
        if adaptive_orient2d(a, b, c) < 0.0:
            candidate = -candidate
    return candidate


def orient2d_many(points: Any, triangles: Any) -> np.ndarray:
    """Return signed twice-area for dense triangle connectivity."""

    made_points = np.ascontiguousarray(points, dtype=np.float64)
    made_triangles = np.ascontiguousarray(triangles, dtype=np.int64)
    if made_points.ndim != 2 or made_points.shape[1] != 2:
        raise ValueError("points must have shape (n, 2)")
    require_coordinate_range(made_points)
    if made_triangles.ndim != 2 or made_triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (m, 3)")
    if made_triangles.size and (
        made_triangles.min() < 0 or made_triangles.max() >= len(made_points)
    ):
        raise IndexError("triangle connectivity references a missing point")

    # Use the same anchor and certainty test as orient2d. Bound temporary
    # storage and handle older extensions that return unfiltered estimates.
    result = np.empty(len(made_triangles), dtype=np.float64)
    for start in range(0, len(result), 4096):
        rows = made_triangles[start:start + 4096]
        coordinates = made_points[rows]
        first = coordinates[:, 1] - coordinates[:, 0]
        second = coordinates[:, 2] - coordinates[:, 0]
        left = first[:, 0] * second[:, 1]
        right = first[:, 1] * second[:, 0]
        batch = result[start:start + len(rows)]
        if _compiled is None:
            batch[:] = left - right
        else:
            batch[:] = _compiled.orient2d_many(made_points, rows)
        error = 8.0 * np.finfo(float).eps * (np.abs(left) + np.abs(right))
        uncertain = np.flatnonzero(~(np.abs(batch) > error))
        if uncertain.size:
            from .triangulation import orient2d as adaptive_orient2d

            for row in uncertain:
                batch[row] = adaptive_orient2d(*coordinates[row])
    return result


def triangle_edge_incidence(triangles: Any) -> np.ndarray:
    """Return ``(node_a, node_b, left_row, right_row)`` in edge order."""

    made = np.ascontiguousarray(triangles, dtype=np.int64)
    if made.ndim != 2 or made.shape[1] != 3:
        raise ValueError("triangles must have shape (m, 3)")
    if _compiled is not None:
        return np.asarray(_compiled.triangle_adjacency(made), dtype=np.int64).reshape((-1, 4))
    if made.size and made.min() < 0:
        raise ValueError("triangle connectivity contains a negative index")
    incidence: dict[tuple[int, int], list[int]] = {}
    for row, triangle in enumerate(made):
        for index in range(3):
            edge = tuple(sorted((int(triangle[index]), int(triangle[(index + 1) % 3]))))
            incidence.setdefault(edge, []).append(row)
    if any(len(rows) > 2 for rows in incidence.values()):
        raise ValueError("triangle connectivity contains a nonmanifold edge")
    return np.asarray(
        [(*edge, rows[0], rows[1] if len(rows) == 2 else -1) for edge, rows in sorted(incidence.items())],
        dtype=np.int64,
    ).reshape((-1, 4))


def pslg_segment_memberships(
    points: Any, segments: Any, tolerance: float
) -> tuple[tuple[int, ...], ...] | None:
    if not COMPILED_QUALITY_PIPELINE_AVAILABLE:
        return None
    made_points = _strict_float64_matrix(points, 2, "points")
    require_coordinate_range(made_points)
    made_segments = _strict_int64_matrix(segments, 2, "segments")
    try:
        rows = _compiled.pslg_segment_memberships(
            made_points, made_segments, float(tolerance)
        )
    except RuntimeError as error:
        raise MeshError(str(error)) from error
    return tuple(tuple(int(row) for row in item) for item in rows)


def pslg_domain_classification(
    points: Any,
    outer: Any,
    holes: Sequence[Any],
    tolerance: float,
) -> np.ndarray | None:
    if not COMPILED_QUALITY_PIPELINE_AVAILABLE:
        return None
    made_points = _strict_float64_matrix(points, 2, "points")
    require_coordinate_range(made_points)
    made_outer = _strict_int64_vector(outer, "outer")
    made_holes = tuple(
        _strict_int64_vector(hole, f"holes[{number}]")
        for number, hole in enumerate(holes)
    )
    offsets = np.zeros(len(made_holes) + 1, dtype=np.int64)
    if made_holes:
        offsets[1:] = np.cumsum([len(hole) for hole in made_holes], dtype=np.int64)
        indices = np.ascontiguousarray(np.concatenate(made_holes), dtype=np.int64)
    else:
        indices = np.empty(0, dtype=np.int64)
    try:
        return np.asarray(
            _compiled.pslg_domain_classification(
                made_points, made_outer, indices, offsets, float(tolerance)
            ),
            dtype=bool,
        ).reshape((-1, 3))
    except RuntimeError as error:
        raise MeshError(str(error)) from error


def validate_native_triangulation(
    points: Any,
    triangles: Any,
    segments: Any,
    boundary_segments: Any,
    mandatory_segments: Any,
    outer: Any,
    holes: Sequence[Any],
    tolerance: float,
) -> np.ndarray | None:
    if not COMPILED_QUALITY_PIPELINE_AVAILABLE:
        return None
    made_points = _strict_float64_matrix(points, 2, "points")
    require_coordinate_range(made_points)
    made_triangles = _strict_int64_matrix(triangles, 3, "triangles")
    made_segments = _strict_int64_matrix(segments, 2, "segments")
    made_boundary = _strict_int64_matrix(
        boundary_segments, 2, "boundary_segments"
    )
    made_mandatory = _strict_int64_matrix(
        mandatory_segments, 2, "mandatory_segments"
    )
    made_outer = _strict_int64_vector(outer, "outer")
    made_holes = tuple(
        _strict_int64_vector(hole, f"holes[{number}]")
        for number, hole in enumerate(holes)
    )
    offsets = np.zeros(len(made_holes) + 1, dtype=np.int64)
    if made_holes:
        offsets[1:] = np.cumsum([len(hole) for hole in made_holes], dtype=np.int64)
        indices = np.ascontiguousarray(np.concatenate(made_holes), dtype=np.int64)
    else:
        indices = np.empty(0, dtype=np.int64)
    try:
        rows = _compiled.validate_triangulation(
            made_points,
            made_triangles,
            made_segments,
            made_boundary,
            made_mandatory,
            made_outer,
            indices,
            offsets,
            float(tolerance),
        )
    except RuntimeError as error:
        raise MeshError(str(error)) from error
    raw_rows = np.asarray(rows)
    if (
        raw_rows.dtype.kind not in "iu"
        or raw_rows.ndim != 2
        or raw_rows.shape[1:] != (3,)
    ):
        raise MeshError("native triangulation validation returned malformed connectivity")
    return np.ascontiguousarray(raw_rows, dtype=np.int64)


def native_recombination_decisions(
    points: Any,
    triangles: Any,
    triangle_ids: Any,
    node_ids: Any,
    active_rows: Any,
    protected_edges: Any,
    *,
    min_scaled_jacobian: float,
    max_aspect_ratio: float,
    min_angle: float,
    max_angle: float,
    max_warpage: float,
    max_exchange_work: int,
) -> dict[str, Any] | None:
    if not COMPILED_QUALITY_PIPELINE_AVAILABLE:
        return None
    empty = np.empty(0, dtype=np.int64)
    try:
        return dict(
            _compiled.recombine_decisions(
                _strict_float64_matrix(points, 3, "points"),
                _strict_int64_matrix(triangles, 3, "triangles"),
                _strict_int64_vector(triangle_ids, "triangle_ids"),
                _strict_int64_vector(node_ids, "node_ids"),
                _strict_int64_vector(active_rows, "active_rows"),
                _strict_int64_matrix(protected_edges, 2, "protected_edges"),
                empty,
                empty,
                float(min_scaled_jacobian),
                float(max_aspect_ratio),
                float(min_angle),
                float(max_angle),
                float(max_warpage),
                int(max_exchange_work),
            )
        )
    except RuntimeError as error:
        raise MeshError(str(error)) from error


def native_element_quality(
    points: Any, cells: Any, corners: int
) -> np.ndarray | None:
    if not COMPILED_QUALITY_PIPELINE_AVAILABLE:
        return None
    made_points = _strict_float64_matrix(points, 3, "points")
    made_cells = _strict_int64_matrix(cells, int(corners), "cells")
    try:
        return np.asarray(
            _compiled.element_quality(made_points, made_cells, int(corners)),
            dtype=np.float64,
        ).reshape((-1, 6))
    except RuntimeError as error:
        raise MeshError(str(error)) from error


def native_metric_lengths(points: Any, edges: Any, tensors: Any) -> np.ndarray | None:
    if not _complete_native_v2_available():
        return None
    made_tensors = _strict_float64_matrix(tensors, 3, "compressed_tensors")
    try:
        return np.asarray(
            _compiled.native_v2_metric_lengths(
                _strict_float64_matrix(points, 2, "points"),
                _strict_int64_matrix(edges, 2, "edges"),
                made_tensors,
            ),
            dtype=np.float64,
        )
    except RuntimeError as error:
        raise MeshError(str(error)) from error


def native_gradation_limit(
    points: Any,
    edges: Any,
    target_lengths: Any,
    maximum_gradation: float,
    max_iterations: int,
) -> tuple[np.ndarray, int] | None:
    if not _complete_native_v2_available():
        return None
    values = np.ascontiguousarray(target_lengths, dtype=np.float64)
    if values.ndim != 1 or not np.all(np.isfinite(values)):
        raise TypeError("target_lengths must be a contiguous finite float64 vector")
    try:
        limited, iterations = _compiled.native_v2_gradation_limit(
            _strict_float64_matrix(points, 2, "points"),
            _strict_int64_matrix(edges, 2, "edges"),
            values,
            float(maximum_gradation),
            int(max_iterations),
        )
    except RuntimeError as error:
        raise MeshError(str(error)) from error
    return np.ascontiguousarray(limited, dtype=np.float64), int(iterations)


def _native_t3_incidence_available() -> bool:
    if not _complete_native_v2_available():
        return False
    names = ("native_v2_t3_incidence", "native_v2_t3_incidence_check")
    present = tuple(hasattr(_compiled, name) for name in names)
    if not any(present):
        return False
    if not all(present) or not all(callable(getattr(_compiled, name)) for name in names):
        raise RuntimeError("compiled native T3 incidence ABI is incomplete")
    return True


def native_t3_incidence(triangles: Any, previous: Any = None) -> Any:
    """Prepare an owned snapshot, or retain the supported old stateless ABI."""
    if not _native_t3_incidence_available():
        if previous is not None:
            raise MeshError("native T3 incidence state requires its compiled capability")
        return None
    rows = np.ascontiguousarray(tuple(triangles), dtype=np.int64).reshape((-1, 3))
    state = _compiled.native_v2_t3_incidence(rows, previous)
    if _compiled.native_v2_t3_incidence_check(state, rows) is not True:
        raise MeshError("compiled native T3 incidence snapshot validation failed")
    return state


def native_mutable_t3_insert(
    points: Any, triangles: Any, protected_edges: Any, candidate: Any,
    topology_state: Any = None, *, cancellation_check: Any = None,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    if cancellation_check is not None and not callable(cancellation_check):
        raise TypeError("insertion cancellation must be callable")
    if not _complete_native_v2_available():
        return None
    kernel = _compiled.native_v2_mutable_t3_insert
    # Capture the finite origin slice BEFORE the kernel's first callback.
    # Validation keeps its historical late dispatch; changed/opaque services
    # retain their own exception rather than acquiring refusal provenance.
    from . import _t3_insertion_result as insertion_result
    from types import FunctionType
    origin_namespace = vars(insertion_result)
    provenance = origin_namespace['_CAVITY_PROVENANCE']
    declared_validator, declared_codes, origin_helper, origin_code = provenance
    validator_code = declared_codes[0]
    entry_validator = insertion_result.validate_insertion
    entry_code = entry_validator.__code__ if type(entry_validator) is FunctionType else None
    entry_defaults = entry_validator.__defaults__ if type(entry_validator) is FunctionType else None
    entry_keywords = entry_validator.__kwdefaults__ if type(entry_validator) is FunctionType else None
    rejected_type = insertion_result._RejectedInsertionCavity
    callback_error = None

    def checkpoint(phase):
        nonlocal callback_error
        if cancellation_check is not None:
            try:
                cancellation_check(phase)
            except BaseException as error:
                callback_error = error
                raise

    if cancellation_check is not None:
        kernel = getattr(_compiled, "native_v2_mutable_t3_insert_cancellable", None)
        if kernel is None:
            return None  # Supported older extension; keep the cancellable oracle.
        if not callable(kernel):
            raise MeshError("compiled cancellable insertion capability is malformed")
    made_points = _strict_float64_matrix(points, 2, "points")
    made_triangles = _strict_int64_matrix(triangles, 3, "triangles")
    made_protected = _strict_int64_matrix(protected_edges, 2, "protected_edges")
    value = np.asarray(candidate, dtype=np.float64)
    if value.shape != (2,) or not np.all(np.isfinite(value)):
        raise TypeError("candidate must be one finite 2D point")
    require_coordinate_range(made_points)
    require_coordinate_range(value)
    from .triangulation import orient2d as orientation_oracle

    if topology_state is not None and not _native_t3_incidence_available():
        raise MeshError("native T3 incidence state requires its compiled capability")
    state_arguments = () if topology_state is None else (topology_state,)
    if cancellation_check is not None:
        state_arguments = (topology_state, checkpoint)
    try:
        raw_rows, diagnostics = kernel(
            made_points,
            made_triangles,
            made_protected,
            orientation_oracle,
            float(value[0]),
            float(value[1]),
            *state_arguments,
        )
    except RuntimeError as error:
        if error is callback_error:
            raise
        message = str(error)
        if message.startswith(_NATIVE_V2_PREDICATE_UNCERTAIN_PREFIX):
            return None
        if message.startswith(_NATIVE_V2_GEOMETRY_LIMITED_PREFIX):
            return None
        raise
    if (origin_namespace.get('validate_insertion') is not entry_validator
            or type(entry_validator) is FunctionType and (
                entry_validator.__code__ is not entry_code
                or entry_validator.__defaults__ is not entry_defaults
                or entry_validator.__kwdefaults__ is not entry_keywords)):
        raise MeshError("insertion validator service changed during callback")
    validate_insertion = entry_validator
    try:
        return validate_insertion(
            made_points, made_triangles, made_protected, value, raw_rows,
            diagnostics, orientation_oracle, checkpoint,
        )
    except rejected_type as error:
        unchanged = (origin_namespace.get('_CAVITY_PROVENANCE') is provenance
            and origin_namespace.get('_CAVITY_VALIDATOR') is declared_validator
            and origin_namespace.get('_CAVITY_CODES') is declared_codes
            and origin_namespace.get('_genuine_cavity_rejection') is origin_helper
            and origin_namespace.get('_RejectedInsertionCavity') is rejected_type
            and type(declared_validator) is FunctionType
            and validate_insertion is declared_validator
            and origin_namespace.get('validate_insertion') is declared_validator
            and declared_validator.__code__ is validator_code
            and type(origin_helper) is FunctionType and origin_helper.__code__ is origin_code
            and origin_helper.__defaults__ is None and origin_helper.__kwdefaults__ is None)
        if (error is callback_error or not unchanged or not origin_helper(
                error, validate_insertion, made_points, made_triangles, value, raw_rows)):
            raise  # Caller/oracle/opaque-service exceptions are never proposal proof.
        from .native_v2 import _GeometryLimited
        raise _GeometryLimited(str(error)) from error


def _orientation_rows(
    points: np.ndarray,
    rows: np.ndarray,
    oracle: Any,
) -> np.ndarray:
    """Per-row orient2d values with the exact oracle on uncertain rows.

    Reproduces the oracle's own fast-path arithmetic (same operations,
    same order), so decided rows equal the oracle bit for bit and only
    uncertain rows are resolved by the exact fallback.
    """

    if len(rows) == 0:
        return np.zeros(0, dtype=np.float64)
    a = points[rows[:, 0]]
    b = points[rows[:, 1]]
    c = points[rows[:, 2]]
    # Screening only: this mirrors the oracle's Python-float fast path
    # operation for operation, so decided rows match it bit for bit.  Any
    # overflow/underflow/invalid outcome fails the certainty test and is
    # resolved by the exact oracle below; NumPy floating-point errors are
    # ignored so strict np.errstate settings cannot raise first.
    with np.errstate(all="ignore"):
        ax = a[:, 0] - c[:, 0]
        ay = a[:, 1] - c[:, 1]
        bx = b[:, 0] - c[:, 0]
        by = b[:, 1] - c[:, 1]
        left, right = ax * by, ay * bx
        determinant = left - right
        magnitude = np.abs(left) + np.abs(right)
        error = 8.0 * np.finfo(np.float64).eps * magnitude
        # The scalar oracle's trust rule, operation for operation.
        largest = np.maximum(np.maximum(np.abs(ax), np.abs(ay)), np.maximum(np.abs(bx), np.abs(by)))
        trusted = (np.abs(determinant) > error) & (magnitude >= 2.0 ** -800) & (largest <= 2.0 ** 400)
        uncertain = ~trusted
    for index in np.flatnonzero(uncertain):
        determinant[index] = oracle(a[index], b[index], c[index])
    return determinant


def native_local_edge_flip(
    points: Any,
    triangles: Any,
    protected_edges: Any,
    metrics: Any,
    flip_limit: int,
) -> tuple[np.ndarray, dict[str, Any]] | None:
    """Run the optional deterministic local-edge-flip kernel."""

    if not _complete_native_v2_available():
        return None
    made_points = _strict_float64_matrix(points, 2, "points")
    made_triangles = _strict_int64_matrix(triangles, 3, "triangles")
    made_protected = _strict_int64_matrix(protected_edges, 2, "protected_edges")
    made_metrics = np.asarray(metrics, dtype=np.float64)
    if made_metrics.ndim != 3 or made_metrics.shape != (len(made_points), 2, 2):
        raise TypeError("metrics must have shape (n, 2, 2)")
    if not np.all(np.isfinite(made_metrics)):
        raise TypeError("metrics must contain only finite values")
    flattened_metrics = np.ascontiguousarray(made_metrics.reshape((-1, 4)))
    from .triangulation import orient2d as orientation_oracle

    try:
        value = _compiled.native_v2_local_edge_flip(
            made_points,
            made_triangles,
            made_protected,
            flattened_metrics,
            orientation_oracle,
            int(flip_limit),
        )
    except RuntimeError as error:
        if str(error).startswith(_NATIVE_V2_PREDICATE_UNCERTAIN_PREFIX):
            return None
        raise MeshError(str(error)) from error
    if not isinstance(value, tuple) or len(value) != 2:
        raise MeshError("native local-edge-flip result must be a two-item tuple")
    raw_rows, diagnostics = value
    raw_array = np.asarray(raw_rows)
    if raw_array.dtype.kind not in "iu" or raw_array.shape != made_triangles.shape:
        raise MeshError("native local-edge-flip connectivity has an invalid shape or type")
    rows = np.ascontiguousarray(raw_array, dtype=np.int64)
    if len(rows) and (int(rows.min()) < 0 or int(rows.max()) >= len(made_points)):
        raise MeshError("native local-edge-flip connectivity references an invalid node")
    if not isinstance(diagnostics, dict) or set(diagnostics) != {
        "flip_count", "queue_visits", "converged"
    }:
        raise MeshError("native local-edge-flip diagnostics are malformed")
    flip_count = diagnostics["flip_count"]
    queue_visits = diagnostics["queue_visits"]
    converged = diagnostics["converged"]
    if (
        type(flip_count) is not int
        or type(queue_visits) is not int
        or type(converged) is not bool
        or flip_count < 0
        or flip_count > int(flip_limit)
        or queue_visits < flip_count
    ):
        raise MeshError("native local-edge-flip counters are malformed")
    changed_rows = int(np.count_nonzero(np.any(rows != made_triangles, axis=1)))
    if changed_rows > 2 * flip_count:
        raise MeshError("native local-edge-flip row changes exceed its flip count")
    if len(rows):
        ordered_rows = np.sort(rows, axis=1)
        repeated = np.any(ordered_rows[:, 1:] == ordered_rows[:, :-1], axis=1)
        certified = not repeated.any()
        if certified:
            determinants = _orientation_rows(
                made_points, rows, orientation_oracle
            )
            certified = bool(np.all(determinants > 0.0)) and len(
                np.unique(ordered_rows, axis=0)
            ) == len(rows)
        if not certified:
            # Failed screening: the original row loop is the authority for
            # diagnostic precedence (repeats before orientation per row,
            # then the duplicate-triangle check).
            for row, triangle in enumerate(rows):
                if len(set(map(int, triangle))) != 3:
                    raise MeshError(f"native local-edge-flip triangle {row} repeats a node")
                first, second, third = made_points[triangle]
                determinant = float(orientation_oracle(first, second, third))
                if not determinant > 0.0:
                    raise MeshError(f"native local-edge-flip triangle {row} is not strict CCW")
            triangle_keys = [tuple(sorted(map(int, triangle))) for triangle in rows]
            if len(set(triangle_keys)) != len(triangle_keys):
                raise MeshError("native local-edge-flip result contains duplicate triangles")

    def edge_incidence(values: np.ndarray) -> dict[tuple[int, int], int]:
        incidence: dict[tuple[int, int], int] = {}
        for triangle in values:
            for edge_index in range(3):
                edge = tuple(
                    sorted(
                        (
                            int(triangle[edge_index]),
                            int(triangle[(edge_index + 1) % 3]),
                        )
                    )
                )
                incidence[edge] = incidence.get(edge, 0) + 1
        return incidence

    before_incidence = edge_incidence(made_triangles)
    after_incidence = edge_incidence(rows)
    if any(count > 2 for count in after_incidence.values()):
        raise MeshError("native local-edge-flip result is non-manifold")
    before_boundary = {
        edge for edge, count in before_incidence.items() if count == 1
    }
    after_boundary = {edge for edge, count in after_incidence.items() if count == 1}
    if after_boundary != before_boundary:
        raise MeshError("native local-edge-flip result changed the domain boundary")
    before_edges = set(before_incidence)
    after_edges = set(after_incidence)
    if (
        len(before_edges - after_edges) > flip_count
        or len(after_edges - before_edges) > flip_count
    ):
        raise MeshError("native local-edge-flip topology exceeds its flip count")
    before_area = sum(
        float(value)
        for value in _orientation_rows(
            made_points, made_triangles, orientation_oracle
        )
    )
    after_area = sum(
        float(value)
        for value in _orientation_rows(
            made_points, rows, orientation_oracle
        )
    )
    area_scale = max(1.0, abs(before_area), abs(after_area))
    if abs(after_area - before_area) > 1.0e-12 * area_scale:
        raise MeshError("native local-edge-flip result changed domain coverage")
    for edge in map(tuple, made_protected):
        canonical = tuple(sorted(map(int, edge)))
        if canonical in before_edges and canonical not in after_edges:
            raise MeshError("native local-edge-flip result removed a protected edge")
    return rows, {
        "flip_count": flip_count,
        "queue_visits": queue_visits,
        "converged": converged,
    }


def native_constrained_smoothing(
    points: Any,
    cells: Any,
    fixed_nodes: Any,
    constrained_edges: Any,
    preserve_boundary: bool,
    metrics: Any,
    iterations: int,
    relaxation: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]] | None:
    """Run the optional deterministic constrained-smoothing kernel."""

    if not _complete_native_v2_available():
        return None
    made_points = _strict_float64_matrix(points, 2, "points")
    made_cells = _strict_int64_matrix(cells, 4, "cells")
    made_fixed = _strict_int64_matrix(fixed_nodes, 1, "fixed_nodes")
    made_constraints = _strict_int64_matrix(
        constrained_edges, 2, "constrained_edges"
    )
    made_metrics = np.asarray(metrics, dtype=np.float64)
    if made_metrics.ndim != 3 or made_metrics.shape != (len(made_points), 2, 2):
        raise TypeError("metrics must have shape (n, 2, 2)")
    if not np.all(np.isfinite(made_metrics)):
        raise TypeError("metrics must contain only finite values")
    from .triangulation import orient2d as orientation_oracle

    try:
        value = _compiled.native_v2_constrained_smoothing(
            made_points,
            made_cells,
            made_fixed,
            made_constraints,
            np.ascontiguousarray(made_metrics.reshape((-1, 4))),
            orientation_oracle,
            bool(preserve_boundary),
            int(iterations),
            float(relaxation),
        )
    except RuntimeError as error:
        raise MeshError(str(error)) from error
    if not isinstance(value, tuple) or len(value) != 3:
        raise MeshError("native constrained-smoothing result must have three items")
    raw_points, raw_moved, diagnostics = value
    result_points = np.asarray(raw_points)
    if result_points.dtype.kind != "f" or result_points.shape != made_points.shape:
        raise MeshError("native constrained-smoothing points are malformed")
    result_points = np.ascontiguousarray(result_points, dtype=np.float64)
    if not np.all(np.isfinite(result_points)):
        raise MeshError("native constrained-smoothing points are non-finite")
    moved = np.asarray(raw_moved)
    if moved.ndim != 1 or (moved.size and moved.dtype.kind not in "iu"):
        raise MeshError("native constrained-smoothing moved nodes are malformed")
    moved = np.ascontiguousarray(moved, dtype=np.int64)
    if (
        len(moved)
        and (
            int(moved.min()) < 0
            or int(moved.max()) >= len(made_points)
            or not np.array_equal(moved, np.unique(moved))
        )
    ):
        raise MeshError("native constrained-smoothing moved nodes are invalid")
    required = {"iterations", "accepted_moves", "rejected_moves", "converged"}
    if not isinstance(diagnostics, dict) or set(diagnostics) != required:
        raise MeshError("native constrained-smoothing diagnostics are malformed")
    made_diagnostics = dict(diagnostics)
    if (
        type(made_diagnostics["iterations"]) is not int
        or type(made_diagnostics["accepted_moves"]) is not int
        or type(made_diagnostics["rejected_moves"]) is not int
        or type(made_diagnostics["converged"]) is not bool
        or not 0 <= made_diagnostics["iterations"] <= int(iterations)
        or made_diagnostics["accepted_moves"] < len(moved)
        or made_diagnostics["rejected_moves"] < 0
    ):
        raise MeshError("native constrained-smoothing counters are malformed")
    topology = tuple(
        tuple(int(value) for value in row if int(value) >= 0)
        for row in made_cells
    )
    incidence: dict[tuple[int, int], int] = {}
    for cell in topology:
        for index in range(len(cell)):
            edge = tuple(sorted((cell[index], cell[(index + 1) % len(cell)])))
            incidence[edge] = incidence.get(edge, 0) + 1
    boundary_nodes = np.asarray(
        sorted(
            {
                node
                for edge, attached in incidence.items()
                if attached == 1
                for node in edge
            }
        ),
        dtype=np.int64,
    )
    fixed_flat = made_fixed.reshape(-1)
    constrained_flat = made_constraints.reshape(-1)
    immutable_parts = [fixed_flat, constrained_flat]
    if preserve_boundary:
        immutable_parts.append(boundary_nodes)
    immutable = np.unique(np.concatenate(immutable_parts))
    movable_count = len(made_points) - len(immutable)
    maximum_attempts = made_diagnostics["iterations"] * movable_count
    if len(immutable) and not np.array_equal(
        result_points[immutable], made_points[immutable]
    ):
        raise MeshError("native constrained-smoothing moved a fixed node")
    changed = np.flatnonzero(np.any(result_points != made_points, axis=1)).astype(
        np.int64, copy=False
    )
    if not set(map(int, changed)).issubset(set(map(int, moved))):
        raise MeshError("native constrained-smoothing moved-node report is inconsistent")
    if len(np.intersect1d(moved, immutable, assume_unique=True)):
        raise MeshError("native constrained-smoothing reported a fixed node as moved")
    if (
        made_diagnostics["accepted_moves"] + made_diagnostics["rejected_moves"]
        > maximum_attempts
        or (
            made_diagnostics["iterations"] < int(iterations)
            and not made_diagnostics["converged"]
        )
        or (
            made_diagnostics["iterations"] == 0
            and not made_diagnostics["converged"]
        )
    ):
        raise MeshError("native constrained-smoothing counters are inconsistent")
    corner_cells: list[int] = []
    corner_rows: list[tuple[int, int, int]] = []
    for cell_number, cell in enumerate(topology):
        for index in range(len(cell)):
            corner_rows.append(
                (
                    cell[(index - 1) % len(cell)],
                    cell[index],
                    cell[(index + 1) % len(cell)],
                )
            )
            corner_cells.append(cell_number)
    if corner_rows:
        triples = np.asarray(corner_rows, dtype=np.int64)
        before_values = _orientation_rows(
            made_points, triples, orientation_oracle
        )
        after_values = _orientation_rows(
            result_points, triples, orientation_oracle
        )
        # The original decision multiplies Python floats; float64
        # multiply is IEEE-identical, and ignoring errstate here keeps
        # the original no-raise semantics for extreme finite values.
        with np.errstate(all="ignore"):
            inverted = (before_values == 0.0) | (
                before_values * after_values <= 0.0
            )
        if inverted.any():
            raise MeshError(
                f"native constrained-smoothing inverted cell "
                f"{corner_cells[int(np.argmax(inverted))]}"
            )
    return result_points, moved, made_diagnostics


def normalized_native_v2_insert_diagnostics(value: Any) -> dict[str, int]:
    """Return implementation-neutral insertion diagnostics for parity checks."""

    if not isinstance(value, dict):
        raise TypeError("native-v2 insertion diagnostics must be a dictionary")
    return {
        "removed_triangles": int(value["removed_triangles"]),
        "added_triangles": int(value["added_triangles"]),
    }


def native_v2_insert_provenance(value: Any) -> str:
    """Keep implementation provenance separate from parity-bearing counters."""

    if not isinstance(value, dict) or type(value.get("native")) is not bool:
        raise TypeError("native-v2 insertion provenance must be Boolean")
    return "anymesher-cpp17" if value["native"] else "python-reference"


__all__ = [
    "COMPILED_TRIANGULATION_AVAILABLE",
    "COMPILED_QUALITY_PIPELINE_AVAILABLE",
    "COMPILED_NATIVE_V2_AVAILABLE",
    "NATIVE_V2_SIGNAL_CHECK_INTERVAL",
    "CompiledNativeBoundary",
    "NATIVE_CPP_AVAILABLE",
    "compiled_native_boundary",
    "incircle",
    "orient2d",
    "orient2d_many",
    "native_recombination_decisions",
    "native_element_quality",
    "native_gradation_limit",
    "native_metric_lengths",
    "native_constrained_smoothing",
    "native_local_edge_flip",
    "native_mutable_t3_insert",
    "native_v2_insert_provenance",
    "normalized_native_v2_insert_diagnostics",
    "pslg_domain_classification",
    "pslg_segment_memberships",
    "triangle_edge_incidence",
    "validate_native_triangulation",
]
