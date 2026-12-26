"""High-level native planar surface meshing and T6/Q8 enrichment."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import acos, ceil, degrees, sqrt
from numbers import Integral
from types import BuiltinFunctionType
from time import perf_counter
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ._angle_policy import DEFAULT_MINIMUM_ANGLE, PREFERRED_MINIMUM_ANGLE

from . import native_cpp as _native_cpp
from .core import MeshCore, corner_edges
from ._stage_cancellation import (check_stage as _check_cancellation, poll_passive as _poll_passive,
    preserve_stage_cancellation as _preserve_stage_cancellation, stage_scope as _stage_scope)
from .errors import MeshError
from .native import NativeBoundary
from .native_v2 import NativeMeshingOptions, frontal_delaunay_refine
from .optimization import constrained_smoothing, local_edge_flip
from .quality_v2 import MeshQualityV2, assert_valid_mesh, evaluate_quality
from .recombine import recombine_triangles_with_report
from .triangulation import PlanarTriangulation, triangulate_polygon

__all__ = [
    "SurfaceMeshOptions",
    "generate_surface_mesh",
    "insert_midside_nodes",
    "mesh_planar_surface",
    "surface_mesh",
    "to_quadratic",
]


@dataclass(frozen=True)
class SurfaceMeshOptions:
    @classmethod
    def for_admission(cls, **overrides):
        """Apply the general angle floor when no explicit minimum is set."""
        overrides.setdefault("min_angle", DEFAULT_MINIMUM_ANGLE)
        return cls(**overrides)

    recombine: bool = True
    order: str | int = "linear"
    target_size: float | None = None
    backend: str | NativeBoundary | None = "auto"
    min_scaled_jacobian: float = 0.20
    max_aspect_ratio: float = 4.0
    min_angle: float = PREFERRED_MINIMUM_ANGLE
    max_angle: float = 150.0
    max_warpage: float = 0.10
    max_element_growth: float = 1.5
    prefer_quality_policy: bool = False
    lattice_alignment: str = "chart"
    metric_tensor: Any | None = None
    enforce_quality: bool = False
    max_lattice_points: int = 1_000_000
    max_metric_aspect_ratio: float = 25.0
    max_recombination_work: int = 1_000_000
    declared_junction: bool = False
    native_options: NativeMeshingOptions = NativeMeshingOptions()

    @property
    def quadratic(self) -> bool:
        return self.order in (2, "2", "quadratic", "T6/Q8", "t6/q8")

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "native_options", NativeMeshingOptions.coerce(self.native_options)
        )
        if self.order not in (1, 2, "1", "2", "linear", "quadratic", "T3/Q4", "T6/Q8", "t3/q4", "t6/q8"):
            raise MeshError("order must select linear T3/Q4 or quadratic T6/Q8")
        if self.target_size is not None and (not np.isfinite(self.target_size) or self.target_size <= 0.0):
            raise MeshError("target_size must be positive and finite")
        if self.lattice_alignment not in {"chart", "dominant_boundary"}:
            raise MeshError(
                "lattice_alignment must be 'chart' or 'dominant_boundary'"
            )
        for name in ("max_lattice_points", "max_recombination_work"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or int(value) < 1
            ):
                raise MeshError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))
        metric_aspect = float(self.max_metric_aspect_ratio)
        if not np.isfinite(metric_aspect) or metric_aspect < 1.0:
            raise MeshError("max_metric_aspect_ratio must be finite and at least 1")
        object.__setattr__(self, "max_metric_aspect_ratio", metric_aspect)
        growth = float(self.max_element_growth)
        if not np.isfinite(growth) or growth < 1.0:
            raise MeshError("max_element_growth must be finite and at least 1")
        object.__setattr__(self, "max_element_growth", growth)
        if self.metric_tensor is not None:
            tensor = np.asarray(self.metric_tensor, dtype=float)
            if tensor.shape != (2, 2) or not np.all(np.isfinite(tensor)):
                raise MeshError("metric_tensor must be a finite 2-by-2 tensor")
            scale = max(float(np.max(np.abs(tensor))), 1.0)
            if not np.allclose(
                tensor,
                tensor.T,
                rtol=1.0e-12,
                atol=1.0e-14 * scale,
            ):
                raise MeshError("metric_tensor must be symmetric positive definite")
            eigenvalues = np.linalg.eigvalsh(tensor)
            if np.any(eigenvalues <= 0.0):
                raise MeshError("metric_tensor must be symmetric positive definite")
            aspect = sqrt(float(eigenvalues[-1] / eigenvalues[0]))
            if aspect > metric_aspect * (1.0 + 1.0e-12):
                raise MeshError(
                    "metric_tensor requests aspect ratio "
                    f"{aspect:.6g}, above max_metric_aspect_ratio "
                    f"{metric_aspect:.6g}"
                )


def _quality_threshold_report(
    quality: MeshQualityV2,
    settings: SurfaceMeshOptions,
) -> dict[str, Any]:
    groups = (quality.triangles, quality.quadrilaterals)
    values = {
        "scaled_jacobian": np.concatenate(
            [group.scaled_jacobian for group in groups]
        ),
        "aspect_ratio": np.concatenate([group.aspect_ratio for group in groups]),
        "minimum_angle": np.concatenate([group.minimum_angle for group in groups]),
        "maximum_angle": np.concatenate([group.maximum_angle for group in groups]),
        "warpage": np.concatenate([group.warpage for group in groups]),
    }
    element_ids = np.concatenate([group.element_ids for group in groups])
    masks = {
        "scaled_jacobian": values["scaled_jacobian"] < settings.min_scaled_jacobian,
        "aspect_ratio": values["aspect_ratio"] > settings.max_aspect_ratio,
        "minimum_angle": values["minimum_angle"] < settings.min_angle,
        "maximum_angle": values["maximum_angle"] > settings.max_angle,
        "warpage": values["warpage"] > settings.max_warpage,
    }
    failed = np.zeros(len(element_ids), dtype=bool)
    for mask in masks.values():
        failed |= mask
    return {
        "accepted": not bool(np.any(failed)),
        "thresholds": {
            "minimum_scaled_jacobian": settings.min_scaled_jacobian,
            "maximum_aspect_ratio": settings.max_aspect_ratio,
            "minimum_angle": settings.min_angle,
            "maximum_angle": settings.max_angle,
            "maximum_warpage": settings.max_warpage,
        },
        "worst": {
            "minimum_scaled_jacobian": quality.minimum_scaled_jacobian,
            "maximum_aspect_ratio": quality.maximum_aspect_ratio,
            "minimum_angle": quality.minimum_angle,
            "maximum_angle": (
                float(np.max(values["maximum_angle"]))
                if len(element_ids)
                else 90.0
            ),
            "maximum_warpage": quality.maximum_warpage,
        },
        "violation_counts": {
            name: int(np.count_nonzero(mask)) for name, mask in masks.items()
        },
        "poor_element_ids": [int(value) for value in element_ids[failed]],
    }


@dataclass(frozen=True)
class _Plane:
    origin: np.ndarray
    first: np.ndarray
    second: np.ndarray
    dimension: int

    def project(self, values: np.ndarray) -> np.ndarray:
        if self.dimension == 2:
            return np.asarray(values, dtype=np.float64)
        offsets = np.asarray(values, dtype=np.float64) - self.origin
        return np.column_stack((offsets @ self.first, offsets @ self.second))

    def lift(self, values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float64)
        if self.dimension == 2:
            return np.column_stack((values, np.zeros(len(values))))
        return self.origin + values[:, :1] * self.first + values[:, 1:] * self.second


def _plane_from_outer(outer: np.ndarray) -> _Plane:
    if outer.ndim != 2 or outer.shape[1] not in (2, 3):
        raise MeshError("surface loops must have shape (n, 2) or (n, 3)")
    if outer.shape[1] == 2:
        return _Plane(np.zeros(3), np.array((1.0, 0.0, 0.0)), np.array((0.0, 1.0, 0.0)), 2)
    origin = outer[0]
    first_vector = next((point - origin for point in outer[1:] if np.linalg.norm(point - origin) > 0.0), None)
    if first_vector is None:
        raise MeshError("surface outer loop has no extent")
    first = first_vector / np.linalg.norm(first_vector)
    normal = next(
        (
            np.cross(first, point - origin)
            for point in outer[1:]
            if np.linalg.norm(np.cross(first, point - origin)) > 1.0e-14 * max(np.linalg.norm(point - origin), 1.0)
        ),
        None,
    )
    if normal is None:
        raise MeshError("surface outer loop is collinear")
    normal = normal / np.linalg.norm(normal)
    second = np.cross(normal, first)
    return _Plane(origin, first, second, 3)


def _as_loop(value: Any, dimension: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != dimension:
        raise MeshError(f"{name} must have shape (n, {dimension})")
    if not np.all(np.isfinite(array)):
        raise MeshError(f"{name} must be finite")
    return array


def _densify_open(values: np.ndarray, size: float) -> np.ndarray:
    result = [values[0]]
    for first, second in zip(values, values[1:]):
        divisions = max(1, int(ceil(np.linalg.norm(second - first) / size)))
        result.extend(first + (second - first) * index / divisions for index in range(1, divisions))
        result.append(second.copy())
    return np.asarray(result)


def _densify_loop(values: np.ndarray, size: float) -> np.ndarray:
    closed = np.vstack((values, values[0]))
    return _densify_open(closed, size)[:-1]


def _inside_scalar(point: np.ndarray, ring: np.ndarray) -> bool:
    """Original scalar even-odd ray cast; authority for odd ring inputs."""
    inside = False
    x, y = point
    for first, second in zip(ring, np.vstack((ring[1:], ring[:1]))):
        if (first[1] > y) != (second[1] > y):
            crossing = first[0] + (y - first[1]) * (second[0] - first[0]) / (second[1] - first[1])
            if crossing > x:
                inside = not inside
    return inside


def _inside(point: np.ndarray, ring: np.ndarray) -> bool:
    x, y = point
    try:
        array = np.asarray(ring)
    except (ValueError, TypeError):
        return _inside_scalar(point, ring)
    # Conservative eligibility: only float64 rings take the vector path.
    # Every other ring representation keeps the original scalar authority
    # so NumPy promotion rules cannot change any verdict.
    if (
        array.dtype != np.dtype(np.float64)
        or array.ndim != 2
        or array.shape[1] < 2
    ):
        return _inside_scalar(point, ring)
    crossings = _ray_crossings(array, y)
    return bool(len(crossings) and np.count_nonzero(crossings > x) % 2)


def _ray_crossings(array: np.ndarray, y: float) -> np.ndarray:
    """Abscissae of ring crossings on the horizontal line at y."""
    second = np.vstack((array[1:], array[:1]))
    crossing_rows = (array[:, 1] > y) != (second[:, 1] > y)
    if not crossing_rows.any():
        return array[:0, 0]
    # Divisions run only on crossing edges, with the original arithmetic
    # order and the original strict boundary inequalities.
    return (
        array[crossing_rows, 0]
        + (y - array[crossing_rows, 1])
        * (second[crossing_rows, 0] - array[crossing_rows, 0])
        / (second[crossing_rows, 1] - array[crossing_rows, 1])
    )


_LATTICE_INSIDE = _inside


def _inside_row(xs, y, ring):
    """Same strict even-odd test for a row, without a points-by-edges array."""
    crossings = _ray_crossings(ring, y)
    if len(crossings) > 8 and np.isfinite(crossings).all():
        # Count strictly greater crossings. Non-finite values stay on the
        # direct comparison path (NaN would otherwise sort after all x).
        count = len(crossings) - np.searchsorted(np.sort(crossings), xs, side="right")
        return (count & 1).astype(bool)
    mask = np.zeros(len(xs), dtype=bool)
    for crossing in crossings:
        mask ^= crossing > xs
    return mask


def _segment_distance(point: np.ndarray, first: np.ndarray, second: np.ndarray) -> float:
    direction = second - first
    squared = float(direction @ direction)
    if squared == 0.0:
        return float(np.linalg.norm(point - first))
    fraction = float(np.clip(((point - first) @ direction) / squared, 0.0, 1.0))
    return float(np.linalg.norm(point - (first + fraction * direction)))


class _SegmentGrid:
    """Deterministic uniform-grid lookup for protected-segment clearance."""

    def __init__(
        self,
        segments: Sequence[tuple[np.ndarray, np.ndarray]],
        radius: float,
    ) -> None:
        self.segments = tuple(
            (np.asarray(first, dtype=float), np.asarray(second, dtype=float))
            for first, second in segments
        )
        self.cell_size = max(float(radius), np.finfo(float).eps)
        cells: dict[tuple[int, int], list[int]] = {}
        for segment_id, (first, second) in enumerate(self.segments):
            lower = np.floor((np.minimum(first, second) - radius) / self.cell_size).astype(int)
            upper = np.floor((np.maximum(first, second) + radius) / self.cell_size).astype(int)
            for first_cell in range(int(lower[0]), int(upper[0]) + 1):
                for second_cell in range(int(lower[1]), int(upper[1]) + 1):
                    cells.setdefault((first_cell, second_cell), []).append(segment_id)
        self.cells = {
            key: tuple(sorted(set(values))) for key, values in cells.items()
        }

    def within(self, point: np.ndarray, radius: float) -> tuple[bool, int]:
        key = tuple(np.floor(np.asarray(point, dtype=float) / self.cell_size).astype(int))
        checked = 0
        for segment_id in self.cells.get((int(key[0]), int(key[1])), ()):
            checked += 1
            first, second = self.segments[segment_id]
            if _segment_distance(point, first, second) <= radius:
                return True, checked
        return False, checked

    def candidates_for_segment(
        self,
        first: np.ndarray,
        second: np.ndarray,
        padding: float = 0.0,
    ) -> tuple[int, ...]:
        """Return canonical segment IDs whose grid cells overlap one segment AABB."""

        lower = np.floor(
            (np.minimum(first, second) - float(padding)) / self.cell_size
        ).astype(int)
        upper = np.floor(
            (np.maximum(first, second) + float(padding)) / self.cell_size
        ).astype(int)
        candidates: set[int] = set()
        for first_cell in range(int(lower[0]), int(upper[0]) + 1):
            for second_cell in range(int(lower[1]), int(upper[1]) + 1):
                candidates.update(self.cells.get((first_cell, second_cell), ()))
        return tuple(sorted(candidates))


def _canonical_segments(
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
    constraints: Sequence[np.ndarray],
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    raw = [
        (ring[index], ring[(index + 1) % len(ring)])
        for ring in (outer, *holes)
        for index in range(len(ring))
    ]
    raw.extend((segment[0], segment[1]) for segment in constraints)

    def key(item: tuple[np.ndarray, np.ndarray]) -> tuple[float, ...]:
        first = tuple(float(value) for value in item[0])
        second = tuple(float(value) for value in item[1])
        return (*min(first, second), *max(first, second))

    return tuple(sorted(raw, key=key))


def _protected_diametral_seed_filter(points, outer, holes, constraints, *,
        cancellation_check=None):
    """Keep free seeds compatible with native protected-segment insertion.

    Native frontal insertion refuses strict diametral encroachment of fixed
    segments. Apply that same predicate to generated seeds before the initial
    CDT, so reducing interior spacing does not bypass its boundary transition.
    Mandatory input rows are deliberately not accepted by this helper.
    """
    points = np.asarray(points, dtype=float).reshape((-1, 2))
    segments = _canonical_segments(outer, holes, constraints)
    if not len(points) or not segments:
        return points.copy()
    radius = max(float(np.linalg.norm(b-a)) for a, b in segments) * .5
    grid = _SegmentGrid(segments, radius)
    retained = []
    for index, point in enumerate(points):
        if cancellation_check is not None and index % 256 == 0:
            _check_cancellation(cancellation_check, 'native protected free-seed clearance')
        key = tuple(np.floor(point / grid.cell_size).astype(int))
        if any(float((point-first) @ (point-second)) < 0.
               for first, second in (grid.segments[segment]
                   for segment in grid.cells.get(key, ()))):
            continue
        retained.append(index)
    return points[retained].copy()


def _domain_contains(
    point: np.ndarray,
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
) -> bool:
    return _inside(point, outer) and not any(_inside(point, hole) for hole in holes)


def _determinant(first: np.ndarray, second: np.ndarray) -> float:
    return float(first[0] * second[1] - first[1] * second[0])


def _segments_cross(
    first: np.ndarray,
    second: np.ndarray,
    third: np.ndarray,
    fourth: np.ndarray,
    tolerance: float,
) -> bool:
    first_side = _determinant(second - first, third - first)
    second_side = _determinant(second - first, fourth - first)
    third_side = _determinant(fourth - third, first - third)
    fourth_side = _determinant(fourth - third, second - third)
    return (
        first_side * second_side < -(tolerance * tolerance)
        and third_side * fourth_side < -(tolerance * tolerance)
    )


def _material_edge_normal(
    first: np.ndarray,
    second: np.ndarray,
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
    probe: float,
) -> np.ndarray | None:
    direction = second - first
    length = float(np.linalg.norm(direction))
    if length <= np.finfo(float).eps:
        return None
    tangent = direction / length
    left = np.asarray((-tangent[1], tangent[0]), dtype=float)
    midpoint = 0.5 * (first + second)
    left_inside = _domain_contains(midpoint + probe * left, outer, holes)
    right_inside = _domain_contains(midpoint - probe * left, outer, holes)
    if left_inside == right_inside:
        return None
    return left if left_inside else -left


def _offset_loop(
    loop: np.ndarray,
    distance: float,
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
    forbidden: Sequence[tuple[np.ndarray, np.ndarray]],
    size: float,
) -> tuple[np.ndarray | None, str | None]:
    """Offset one complete seeded loop into material without changing its phase."""

    tolerance = max(float(size) * 1.0e-10, np.finfo(float).eps)
    probe = max(0.10 * float(size), 64.0 * tolerance)
    normals: list[np.ndarray] = []
    for index in range(len(loop)):
        normal = _material_edge_normal(
            loop[index],
            loop[(index + 1) % len(loop)],
            outer,
            holes,
            probe,
        )
        if normal is None:
            return None, "ambiguous_material_side"
        normals.append(normal)

    offset: list[np.ndarray] = []
    for index, point in enumerate(loop):
        previous = normals[index - 1]
        following = normals[index]
        bisector = previous + following
        length = float(np.linalg.norm(bisector))
        if length <= tolerance:
            return None, "opposed_corner_normals"
        bisector /= length
        denominator = min(
            float(bisector @ previous),
            float(bisector @ following),
        )
        if denominator <= 0.40:
            return None, "excessive_corner_miter"
        miter = float(distance) / denominator
        candidate = point + miter * bisector
        if not _domain_contains(candidate, outer, holes):
            return None, "offset_left_material"
        offset.append(candidate)

    ring = np.asarray(offset, dtype=np.float64)
    lengths = np.linalg.norm(np.roll(ring, -1, axis=0) - ring, axis=1)
    if np.any(lengths <= tolerance):
        return None, "collapsed_offset_segment"
    if float(np.max(lengths)) > 1.5 * float(size) * (1.0 + 1.0e-12):
        return None, "offset_station_spacing"

    segments = tuple(
        (ring[index], ring[(index + 1) % len(ring)])
        for index in range(len(ring))
    )
    grid_radius = max(float(size), tolerance)
    segment_grid = _SegmentGrid(segments, grid_radius)
    forbidden_grid = _SegmentGrid(forbidden, grid_radius) if forbidden else None
    for index, (first, second) in enumerate(segments):
        for fraction in (0.25, 0.50, 0.75):
            if not _domain_contains(
                first + fraction * (second - first), outer, holes
            ):
                return None, "offset_segment_left_material"
        for other_index in segment_grid.candidates_for_segment(
            first, second, tolerance
        ):
            if other_index <= index or other_index in {
                (index - 1) % len(segments),
                (index + 1) % len(segments),
            }:
                continue
            third, fourth = segments[other_index]
            if _segments_cross(first, second, third, fourth, tolerance):
                return None, "self_intersecting_offset"
        forbidden_ids = (
            forbidden_grid.candidates_for_segment(first, second, tolerance)
            if forbidden_grid is not None
            else ()
        )
        for forbidden_id in forbidden_ids:
            third, fourth = forbidden[forbidden_id]
            if _segments_cross(first, second, third, fourth, tolerance):
                return None, "offset_crossed_protected_segment"
    return ring, None


def _collar_candidate(
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
    constraints: Sequence[np.ndarray],
    generated: np.ndarray,
    size: float,
    *,
    include_holes: bool,
    max_points: int,
    requested_layers: int = 3,
    preparation_cache: dict[str, Any] | None = None,
) -> tuple[np.ndarray, tuple[np.ndarray, ...], dict[str, Any]] | None:
    """Create protected straight-span collars, with the outer loop first."""

    if requested_layers not in {1, 2, 3}:
        raise ValueError("requested_layers must be one of 1, 2, or 3")

    cache = preparation_cache if preparation_cache is not None else {}
    cached_segments = cache.get("base_segments")
    if cached_segments is None:
        cached_segments = tuple(_canonical_segments(outer, holes, constraints))
        cache["base_segments"] = cached_segments
    base_segments = list(cached_segments)
    accepted_segments: list[tuple[np.ndarray, np.ndarray]] = []
    accepted_rings: list[np.ndarray] = []
    clearance_regions: list[tuple[_SegmentGrid, float]] = []
    diagnostics: dict[str, Any] = {
        "requested_layers": requested_layers,
        "outer": {},
        "holes": [],
        "shortened_rows": 0,
        "transition_regions": 0,
        "preparation_cache_hit": False,
    }

    def add_loop(loop: np.ndarray, label: str) -> dict[str, Any]:
        layers = 0
        reason: str | None = None
        previous_stations = {
            index: np.asarray(point, dtype=np.float64)
            for index, point in enumerate(loop)
        }
        corner_indices: frozenset[int] = frozenset()
        if label == "outer":
            corners: set[int] = set()
            for index, point in enumerate(loop):
                incoming = point - loop[(index - 1) % len(loop)]
                outgoing = loop[(index + 1) % len(loop)] - point
                incoming_norm = float(np.linalg.norm(incoming))
                outgoing_norm = float(np.linalg.norm(outgoing))
                if incoming_norm <= 0.0 or outgoing_norm <= 0.0:
                    corners.add(index)
                    continue
                turn = abs(
                    _determinant(
                        incoming / incoming_norm,
                        outgoing / outgoing_norm,
                    )
                )
                if turn > 1.0e-10:
                    corners.add(index)
            corner_indices = frozenset(corners)
        source_segments = tuple(
            (loop[index], loop[(index + 1) % len(loop)])
            for index in range(len(loop))
        )
        for layer in range(1, requested_layers + 1):
            layer_distance = (float(layer) - 0.5) * float(size)
            station_points: dict[int, np.ndarray]
            if label == "outer" and layer > 1 and corner_indices:
                station_points = {}
                tolerance = max(float(size) * 1.0e-10, np.finfo(float).eps)
                for index, point in enumerate(loop):
                    if index in corner_indices:
                        continue
                    normal = _material_edge_normal(
                        point,
                        loop[(index + 1) % len(loop)],
                        outer,
                        holes,
                        max(0.10 * float(size), 64.0 * tolerance),
                    )
                    if normal is None:
                        station_points = {}
                        reason = "ambiguous_material_side"
                        break
                    candidate = point + layer_distance * normal
                    if not _domain_contains(candidate, outer, holes):
                        station_points = {}
                        reason = "offset_left_material"
                        break
                    station_points[index] = candidate
                if len(station_points) < 2:
                    reason = reason or "shortened_row_empty"
                    break
                made = [
                    (station_points[index], station_points[(index + 1) % len(loop)])
                    for index in sorted(station_points)
                    if (index + 1) % len(loop) in station_points
                ]
                made.extend(
                    (previous_stations[index], point)
                    for index, point in station_points.items()
                    if index in previous_stations
                )
                obstacles = (*base_segments, *accepted_segments)
                obstacle_grid = _SegmentGrid(
                    obstacles, max(float(size), tolerance)
                )
                if any(
                    not _domain_contains(0.5 * (first + second), outer, holes)
                    or any(
                        _segments_cross(
                            first,
                            second,
                            obstacles[obstacle_id][0],
                            obstacles[obstacle_id][1],
                            tolerance,
                        )
                        for obstacle_id in obstacle_grid.candidates_for_segment(
                            first, second, tolerance
                        )
                    )
                    for first, second in made
                ):
                    reason = "shortened_row_crossed_protected_segment"
                    break
                ring = np.asarray(
                    [station_points[index] for index in sorted(station_points)],
                    dtype=np.float64,
                )
            else:
                ring, reason = _offset_loop(
                    loop,
                    layer_distance,
                    outer,
                    holes,
                    (*base_segments, *accepted_segments),
                    size,
                )
                if ring is None:
                    break
                station_points = {
                    index: ring[index] for index in range(len(ring))
                }
                made = [
                    (ring[index], ring[(index + 1) % len(ring)])
                    for index in range(len(ring))
                ]
                if len(previous_stations) == len(ring):
                    made.extend(
                        (previous_stations[index], ring[index])
                        for index in range(len(ring))
                    )
            if sum(len(value) for value in accepted_rings) + len(ring) > max_points:
                reason = "collar_point_budget"
                break
            accepted_rings.append(ring)
            accepted_segments.extend(made)
            previous_stations = station_points
            layers += 1
        if layers:
            reach = layers * float(size) - 0.25 * float(size)
            clearance_regions.append((_SegmentGrid(source_segments, reach), reach))
        skipped = requested_layers - layers
        diagnostics["shortened_rows"] += skipped
        if skipped:
            diagnostics["transition_regions"] += 1
        return {
            "loop": label,
            "accepted_layers": layers,
            "skipped_layers": skipped,
            "stop_reason": reason,
            "released_corner_stations": 0,
        }

    outer_cache_key = f"outer_collar_{requested_layers}"
    cached_outer = cache.get(outer_cache_key)
    if cached_outer is None:
        diagnostics["outer"] = add_loop(outer, "outer")
        cache[outer_cache_key] = {
            "rings": tuple(accepted_rings),
            "segments": tuple(accepted_segments),
            "clearance_regions": tuple(clearance_regions),
            "diagnostics": dict(diagnostics["outer"]),
            "shortened_rows": int(diagnostics["shortened_rows"]),
            "transition_regions": int(diagnostics["transition_regions"]),
        }
    else:
        accepted_rings.extend(cached_outer["rings"])
        accepted_segments.extend(cached_outer["segments"])
        clearance_regions.extend(cached_outer["clearance_regions"])
        diagnostics["outer"] = dict(cached_outer["diagnostics"])
        diagnostics["shortened_rows"] = int(cached_outer["shortened_rows"])
        diagnostics["transition_regions"] = int(
            cached_outer["transition_regions"]
        )
        diagnostics["preparation_cache_hit"] = True
    if include_holes:
        diagnostics["holes"] = [
            add_loop(hole, f"hole_{index + 1}")
            for index, hole in enumerate(holes)
        ]
    if not accepted_rings:
        return None

    kept: list[np.ndarray] = []
    removed = 0
    for point in generated:
        within_collar = False
        for grid, reach in clearance_regions:
            within, _checks = grid.within(point, reach)
            if within:
                within_collar = True
                break
        if within_collar:
            removed += 1
        else:
            kept.append(point)
    collar_points = np.vstack(accepted_rings)
    kept_points = np.asarray(kept, dtype=np.float64).reshape((-1, 2))
    candidate_points = np.vstack((kept_points, collar_points))
    collar_constraints = tuple(
        np.asarray((first, second), dtype=np.float64)
        for first, second in accepted_segments
    )
    diagnostics.update(
        {
            "collar_points": len(collar_points),
            "collar_segments": len(collar_constraints),
            "removed_lattice_points": removed,
            "transition_points": 0,
            "accepted_points": len(candidate_points),
        }
    )
    return candidate_points, collar_constraints, diagnostics


def _edge_guided_points(
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
    constraints: Sequence[np.ndarray],
    size: float,
    existing: np.ndarray,
    *,
    max_points: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Create soft, seed-phased rows beside topology-owned straight segments."""

    segments = tuple(
        sorted(
            _canonical_segments(outer, holes, constraints),
            key=lambda item: (
                -float(np.linalg.norm(item[1] - item[0])),
                tuple(float(value) for value in np.concatenate(item)),
            ),
        )
    )
    clearance = 0.25 * float(size)
    offset = sqrt(3.0) * 0.5 * float(size)
    segment_grid = _SegmentGrid(segments, clearance)
    tolerance = max(float(size) * 1.0e-10, np.finfo(float).eps)
    accepted: list[np.ndarray] = []
    skipped = 0
    distance_checks = 0
    for first, second in segments:
        direction = second - first
        length = float(np.linalg.norm(direction))
        if length <= tolerance:
            skipped += 1
            continue
        tangent = direction / length
        normal = np.asarray((-tangent[1], tangent[0]), dtype=float)
        station_count = max(1, int(ceil(length / float(size))))
        pair: list[np.ndarray] = []
        for station in range(station_count):
            phase = (float(station) + 0.5) / float(station_count)
            center = first + phase * direction
            for sign in (-1.0, 1.0):
                point = center + sign * offset * normal
                if not _inside(point, outer) or any(
                    _inside(point, hole) for hole in holes
                ):
                    continue
                too_close, checks = segment_grid.within(point, clearance)
                distance_checks += checks
                if too_close:
                    continue
                if len(existing) and np.any(
                    np.linalg.norm(existing - point, axis=1) <= tolerance
                ):
                    continue
                if any(
                    float(np.linalg.norm(value - point)) <= tolerance
                    for value in accepted
                ):
                    continue
                pair.append(point)
        if not pair:
            skipped += 1
            continue
        accepted.extend(pair)
        if len(accepted) >= max_points:
            accepted = accepted[:max_points]
            break
    points = np.asarray(accepted, dtype=np.float64).reshape((-1, 2))
    return points, {
        "guide_count": len(segments),
        "guide_ids": list(range(1, len(segments) + 1)),
        "accepted_points": len(points),
        "skipped_guides": skipped,
        "distance_checks": distance_checks,
        "soft_symmetry": True,
    }


def _target_points(
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
    constraints: Sequence[np.ndarray],
    size: float,
    alignment: str = "chart",
    metric_tensor: Any | None = None,
    *,
    max_lattice_points: int = 1_000_000,
    cancellation_check: Callable[[str], None] | None = None,
    statistics: dict[str, Any] | None = None,
) -> np.ndarray:
    """Generate a deterministic triangular lattice away from protected lines."""

    origin = np.zeros(2, dtype=float)
    basis = np.eye(2, dtype=float)
    x_spacing = float(size)
    y_spacing = float(size)
    if metric_tensor is not None:
        tensor = np.asarray(metric_tensor, dtype=float)
        values, vectors = np.linalg.eigh(tensor)
        order = np.argsort(values)
        values = values[order]
        basis = vectors[:, order]
        # Eigenvector signs are mathematically arbitrary.  Anchor the first
        # metric axis to the first non-orthogonal oriented boundary segment so
        # rotating a model rotates the generated lattice instead of mirroring
        # or shifting its staggered rows.
        boundary_segments = np.roll(outer, -1, axis=0) - outer
        tolerance = 1.0e-14 * max(
            float(np.max(np.linalg.norm(boundary_segments, axis=1))), 1.0
        )
        for segment in boundary_segments:
            projection = float(segment @ basis[:, 0])
            if abs(projection) > tolerance:
                if projection < 0.0:
                    basis[:, 0] *= -1.0
                break
        if float(np.linalg.det(basis)) < 0.0:
            basis[:, 1] *= -1.0
        x_spacing, y_spacing = (
            float(1.0 / sqrt(value)) for value in values
        )
        origin = np.mean(outer, axis=0)
    elif alignment == "dominant_boundary":
        segments = np.roll(outer, -1, axis=0) - outer
        lengths = np.linalg.norm(segments, axis=1)
        if len(lengths) and float(np.max(lengths)) > 0.0:
            choices: list[
                tuple[tuple[float, float, tuple[float, ...]], np.ndarray]
            ] = []
            for index, (segment, length) in enumerate(zip(segments, lengths)):
                if float(length) <= 0.0:
                    continue
                axis = np.asarray(segment / length, dtype=float)
                if axis[0] < 0.0 or (
                    abs(float(axis[0])) <= 1.0e-15 and axis[1] < 0.0
                ):
                    axis = -axis
                angle = float(np.arctan2(axis[1], axis[0]))
                endpoints = tuple(
                    np.round(
                        np.sort(
                            np.vstack(
                                (outer[index], outer[(index + 1) % len(outer)])
                            ),
                            axis=0,
                        ).ravel(),
                        14,
                    )
                )
                choices.append(((-float(length), angle, endpoints), axis))
            axis = min(choices, key=lambda item: item[0])[1]
            basis = np.column_stack((axis, np.array((-axis[1], axis[0]))))
            origin = np.mean(outer, axis=0)

    def project(values: np.ndarray) -> np.ndarray:
        return (np.asarray(values, dtype=float) - origin) @ basis

    def lift(values: np.ndarray) -> np.ndarray:
        return origin + np.asarray(values, dtype=float) @ basis.T

    local_outer = project(outer)
    local_holes = [project(hole) for hole in holes]
    local_constraints = [project(segment) for segment in constraints]
    minimum = np.min(local_outer, axis=0)
    maximum = np.max(local_outer, axis=0)
    vertical = sqrt(3.0) * 0.5 * y_spacing
    row_count = max(
        0,
        int(
            ceil(
                max(0.0, float(maximum[1] - minimum[1]))
                / max(vertical, np.finfo(float).tiny)
            )
        ),
    )
    column_count = max(
        0,
        int(
            ceil(
                max(0.0, float(maximum[0] - minimum[0]))
                / max(x_spacing, np.finfo(float).tiny)
            )
        ),
    )
    lattice_budget = row_count * column_count
    if lattice_budget > int(max_lattice_points):
        raise MeshError(
            "target lattice would inspect "
            f"{lattice_budget} points, above max_lattice_points "
            f"{int(max_lattice_points)}; increase target size or the explicit budget"
        )
    ys = np.arange(minimum[1] + 0.5 * vertical, maximum[1], vertical)
    protected_coordinates = _canonical_segments(
        local_outer, local_holes, local_constraints
    )
    clearance = 0.25 * min(x_spacing, y_spacing)
    segment_grid = _SegmentGrid(protected_coordinates, clearance)
    values: list[np.ndarray] = []
    inspected = 0
    distance_checks = 0
    plain_rings = all(type(ring) is np.ndarray and ring.dtype == np.float64
                      and ring.ndim == 2 and ring.shape[1] == 2
                      for ring in (local_outer, *local_holes))
    hole_bounds = None
    if (plain_rings and len(local_holes) >= 4
            and all(len(hole) and np.isfinite(hole).all() for hole in local_holes)):
        # A ring can straddle y only for min_y <= y < max_y. Keep the
        # original order of the holes whose rays can reach this row.
        hole_bounds = np.asarray([(hole[:, 1].min(), hole[:, 1].max())
                                  for hole in local_holes]).T
    for row, y in enumerate(ys):
        if cancellation_check is not None and row % 256 == 0:
            _check_cancellation(cancellation_check, "native target lattice")
        offset = 0.5 * x_spacing if row % 2 else 0.0
        xs = np.arange(
            minimum[0] + 0.5 * x_spacing + offset,
            maximum[0],
            x_spacing,
        )
        inspected += len(xs)
        # All points in a row have the same crossing abscissae. Keep row
        # order, cancellation checkpoints and every clearance test unchanged.
        batch = (_inside is _LATTICE_INSIDE and len(xs) >= 4
                 and type(xs) is np.ndarray and xs.dtype == np.float64
                 and type(y) is np.float64 and plain_rings)
        if batch:
            inside = _inside_row(xs, y, local_outer)
            active = local_holes
            if hole_bounds is not None:
                low, high = hole_bounds
                indices = np.flatnonzero((low <= y) & (y < high))
                active = (local_holes[i] for i in indices)
            for hole in active:
                if not inside.any():
                    break
                inside &= ~_inside_row(xs, y, hole)
            xs = xs[inside]
        for x in xs:
            point = np.array((x, y), dtype=float)
            if not batch and (not _inside(point, local_outer) or any(
                    _inside(point, hole) for hole in local_holes)):
                continue
            too_close, checks = segment_grid.within(point, clearance)
            distance_checks += checks
            if too_close:
                continue
            values.append(point)
    local = np.asarray(values, dtype=float).reshape((-1, 2))
    if statistics is not None:
        statistics.update(
            {
                "candidate_points": inspected,
                "accepted_points": len(local),
                "protected_segments": len(protected_coordinates),
                "distance_checks": distance_checks,
                "naive_distance_checks": inspected * len(protected_coordinates),
            }
        )
    return lift(local)


@dataclass(frozen=True)
class _QualityCandidate:
    points: np.ndarray
    triangles: np.ndarray
    report: dict[str, Any]
    score: tuple[int, int, int, float, float, float]
    aspect_ratios: np.ndarray
    flips: int = 0
    moved_nodes: tuple[int, ...] = ()
    added_points: int = 0
    rounds: int = 0



# Patch evidence is invocation-local. Custom quality/incidence services retain
# their original per-trial calls (including callbacks and refusal timing).
_PATCH_INCIDENCE_SERVICE = _native_cpp.triangle_edge_incidence
_PATCH_QUALITY_SERVICE = _native_cpp.native_element_quality
_PATCH_EXTENSION = _native_cpp._compiled
_PATCH_ADJACENCY_KERNEL = getattr(_PATCH_EXTENSION, "triangle_adjacency", None)
_PATCH_QUALITY_KERNEL = getattr(_PATCH_EXTENSION, "element_quality", None)
try:
    from numpy._core._ufunc_config import geterr as _PATCH_GETERR
    from numpy._core.umath import maximum as _PATCH_MAXIMUM, minimum as _PATCH_MINIMUM
except ImportError:  # Unknown NumPy layouts keep scalar growth arithmetic.
    _PATCH_GETERR = _PATCH_MAXIMUM = _PATCH_MINIMUM = None


def _quality_growth_bindings_available() -> bool:
    # Check before geterr() or maximum.at: wrappers supported by the old
    # arithmetic must not acquire a new callback or require a ufunc interface.
    return (
        _PATCH_GETERR is not None and np.geterr is _PATCH_GETERR
        and np.maximum is _PATCH_MAXIMUM and type(_PATCH_MAXIMUM) is np.ufunc
        and np.minimum is _PATCH_MINIMUM and type(_PATCH_MINIMUM) is np.ufunc
    )


def _quality_patch_reuse_available() -> bool:
    return bool(
        _native_cpp.COMPILED_QUALITY_PIPELINE_AVAILABLE
        and _native_cpp.triangle_edge_incidence is _PATCH_INCIDENCE_SERVICE
        and _native_cpp.native_element_quality is _PATCH_QUALITY_SERVICE
        and _native_cpp._compiled is _PATCH_EXTENSION
        and getattr(_PATCH_EXTENSION, "triangle_adjacency", None) is _PATCH_ADJACENCY_KERNEL
        and getattr(_PATCH_EXTENSION, "element_quality", None) is _PATCH_QUALITY_KERNEL
        and type(_PATCH_ADJACENCY_KERNEL) is BuiltinFunctionType
        and type(_PATCH_QUALITY_KERNEL) is BuiltinFunctionType
        and getattr(_PATCH_INCIDENCE_SERVICE, "__module__", None) == _native_cpp.__name__
        and getattr(_PATCH_QUALITY_SERVICE, "__module__", None) == _native_cpp.__name__
        and getattr(getattr(_PATCH_INCIDENCE_SERVICE, "__code__", None), "co_filename", None) == _native_cpp.__file__
        and getattr(getattr(_PATCH_QUALITY_SERVICE, "__code__", None), "co_filename", None) == _native_cpp.__file__
    )


def _triangle_quality(
    points: np.ndarray,
    triangles: np.ndarray,
    settings: SurfaceMeshOptions | None = None,
    *,
    _quality_patch: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], tuple[int, int, float, float, float], np.ndarray]:
    policy = settings or SurfaceMeshOptions()
    if _quality_patch is not None and not _quality_patch_reuse_available():
        _quality_patch = None
    made_points = np.ascontiguousarray(points, dtype=np.float64)
    made_triangles = np.ascontiguousarray(triangles, dtype=np.int64)
    scale = max(float(np.ptp(points, axis=0).max()), 1.0) if len(points) else 1.0
    area_tolerance = np.finfo(np.float64).eps * scale * scale * 32.0
    if _native_cpp.COMPILED_QUALITY_PIPELINE_AVAILABLE:
        coordinates = made_points[made_triangles]
        lengths = np.linalg.norm(
            coordinates[:, (1, 2, 0)] - coordinates,
            axis=2,
        )
        first = coordinates[:, 1] - coordinates[:, 0]
        second = coordinates[:, 2] - coordinates[:, 0]
        double_area = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        minimum_length = np.min(lengths, axis=1)
        aspect_array = np.max(lengths, axis=1) / np.maximum(
            minimum_length, 1.0e-15
        )
        characteristic = np.mean(lengths, axis=1)
        native_points = (
            made_points
            if made_points.shape[1] == 3
            else np.ascontiguousarray(
                np.column_stack((made_points, np.zeros(len(made_points)))),
                dtype=np.float64,
            )
        )
        native_quality = _native_cpp.native_element_quality(
            native_points, made_triangles, 3
        )
        if native_quality is None:
            raise MeshError(
                "present compiled quality pipeline returned no triangle quality"
            )
        native_quality = np.asarray(native_quality)
        if (
            native_quality.shape != (len(made_triangles), 6)
            or native_quality.dtype.kind != "f"
            or not np.all(np.isfinite(native_quality))
        ):
            raise MeshError("compiled triangle quality returned malformed output")
        expected_area = 0.5 * np.abs(double_area)
        regular = minimum_length >= 1.0e-15
        if (
            not np.allclose(
                native_quality[:, 0],
                expected_area,
                rtol=1.0e-12,
                atol=area_tolerance,
            )
            or not np.allclose(
                native_quality[regular, 1],
                aspect_array[regular],
                rtol=1.0e-12,
                atol=1.0e-14,
            )
            or np.any(native_quality[:, 2] < 0.0)
            or np.any(native_quality[:, 3] > 180.0)
            or np.any(native_quality[:, 2] > native_quality[:, 3])
            or np.any(np.abs(native_quality[:, 4]) > 1.0 + 1.0e-12)
        ):
            raise MeshError("compiled triangle quality violated its result contract")
        previous = coordinates[:, (2, 0, 1)] - coordinates
        following = coordinates[:, (1, 2, 0)] - coordinates
        denominators = np.maximum(
            np.linalg.norm(previous, axis=2)
            * np.linalg.norm(following, axis=2),
            1.0e-30,
        )
        dot_products = np.sum(previous * following, axis=2)
        cosines = np.clip(dot_products / denominators, -1.0, 1.0)
        angles = np.degrees(np.arccos(cosines))
        minimum_angle_array = np.min(angles, axis=1)
        maximum_angle_array = np.max(angles, axis=1)
        jacobian_array = np.min(double_area[:, None] / denominators, axis=1)
        scalar_rows: set[int] = set(
            map(
                int,
                np.flatnonzero(
                    (double_area <= area_tolerance)
                    | (minimum_length <= 0.0)
                    | np.any(denominators <= 1.0e-28, axis=1)
                    | (
                        np.abs(minimum_angle_array - policy.min_angle)
                        <= 1.0e-10
                    )
                    | (
                        np.abs(maximum_angle_array - policy.max_angle)
                        <= 1.0e-10
                    )
                    | (
                        np.abs(
                            jacobian_array - policy.min_scaled_jacobian
                        )
                        <= 1.0e-12
                    )
                ),
            )
        )
        if len(made_triangles):
            scalar_rows.update(
                (
                    int(np.argmin(minimum_angle_array)),
                    int(np.argmax(maximum_angle_array)),
                    int(np.argmin(jacobian_array)),
                )
            )
        for row in sorted(scalar_rows):
            triangle_coordinates = coordinates[row]
            angles: list[float] = []
            corner_jacobians: list[float] = []
            for corner in range(3):
                previous = (
                    triangle_coordinates[(corner - 1) % 3]
                    - triangle_coordinates[corner]
                )
                following = (
                    triangle_coordinates[(corner + 1) % 3]
                    - triangle_coordinates[corner]
                )
                denominator = max(
                    float(np.linalg.norm(previous) * np.linalg.norm(following)),
                    1.0e-30,
                )
                cosine = float(
                    np.clip((previous @ following) / denominator, -1.0, 1.0)
                )
                angles.append(float(np.degrees(acos(cosine))))
                corner_jacobians.append(float(double_area[row]) / denominator)
            minimum_angle_array[row] = min(angles)
            maximum_angle_array[row] = max(angles)
            jacobian_array[row] = min(corner_jacobians)
        if (_quality_patch is not None
                and _quality_patch.get("triangles") is triangles
                and _quality_patch.get("point_count") == len(made_points)
                and "adjacent_rows" in _quality_patch
                and np.array_equal(_quality_patch["triangle_snapshot"], made_triangles)):
            adjacent_rows = _quality_patch["adjacent_rows"]
        else:
            native_incidence = _native_cpp.triangle_edge_incidence(made_triangles)
            native_incidence = np.asarray(native_incidence)
            if (
                native_incidence.ndim != 2
                or native_incidence.shape[1:] != (4,)
                or native_incidence.dtype.kind not in "iu"
                or np.any(native_incidence[:, 0] > native_incidence[:, 1])
                or np.any(native_incidence[:, :2] < 0)
                or np.any(native_incidence[:, :2] >= len(made_points))
                or np.any(native_incidence[:, 2] < 0)
                or np.any(native_incidence[:, 2] >= len(made_triangles))
                or np.any(native_incidence[:, 3] < -1)
                or np.any(native_incidence[:, 3] >= len(made_triangles))
                or int(
                    len(native_incidence)
                    + np.count_nonzero(native_incidence[:, 3] >= 0)
                )
                != 3 * len(made_triangles)
            ):
                raise MeshError("compiled triangle incidence returned malformed output")
            if len(native_incidence) > 1:
                previous_edges = native_incidence[:-1, :2]
                following_edges = native_incidence[1:, :2]
                if np.any(
                    (following_edges[:, 0] < previous_edges[:, 0])
                    | (
                        (following_edges[:, 0] == previous_edges[:, 0])
                        & (following_edges[:, 1] <= previous_edges[:, 1])
                    )
                ):
                    raise MeshError(
                        "compiled triangle incidence is not canonically ordered"
                    )
            for column in (2, 3):
                attached = native_incidence[:, column]
                selected = attached >= 0
                if not np.any(selected):
                    continue
                cells = made_triangles[attached[selected]]
                first_present = np.any(
                    cells == native_incidence[selected, 0, None], axis=1
                )
                second_present = np.any(
                    cells == native_incidence[selected, 1, None], axis=1
                )
                if not np.all(first_present & second_present):
                    raise MeshError(
                        "compiled triangle incidence does not match connectivity"
                    )
            paired = native_incidence[:, 3] >= 0
            if np.any(native_incidence[paired, 2] == native_incidence[paired, 3]):
                raise MeshError("compiled triangle incidence repeats an attachment")
            attachments = np.concatenate(
                (
                    native_incidence[:, 2],
                    native_incidence[paired, 3],
                )
            )
            attachment_counts = np.bincount(
                attachments, minlength=len(made_triangles)
            )
            if len(attachment_counts) != len(made_triangles) or np.any(
                attachment_counts != 3
            ):
                raise MeshError(
                    "compiled triangle incidence does not cover three distinct cell edges"
                )
            adjacent_rows = np.ascontiguousarray(
                native_incidence[native_incidence[:, 3] >= 0, 2:4],
                dtype=np.int64,
            )
            if _quality_patch is not None:
                _quality_patch.update(adjacent_rows=adjacent_rows, triangles=triangles,
                                      point_count=len(made_points),
                                      triangle_snapshot=made_triangles.copy())
        invalid = int(
            np.count_nonzero(
                (double_area <= area_tolerance) | (minimum_length <= 0.0)
            )
        )
    else:
        aspects: list[float] = []
        jacobians: list[float] = []
        minimum_angles: list[float] = []
        maximum_angles: list[float] = []
        characteristic_rows: list[float] = []
        incidence: dict[tuple[int, int], list[int]] = {}
        invalid = 0
        for row, triangle in enumerate(made_triangles):
            coordinates = made_points[triangle]
            lengths = np.asarray(
                (
                    np.linalg.norm(coordinates[1] - coordinates[0]),
                    np.linalg.norm(coordinates[2] - coordinates[1]),
                    np.linalg.norm(coordinates[0] - coordinates[2]),
                ),
                dtype=np.float64,
            )
            first = coordinates[1] - coordinates[0]
            second = coordinates[2] - coordinates[0]
            double_area = float(
                first[0] * second[1] - first[1] * second[0]
            )
            if double_area <= area_tolerance or float(np.min(lengths)) <= 0.0:
                invalid += 1
            aspects.append(
                float(
                    np.max(lengths)
                    / max(float(np.min(lengths)), 1.0e-15)
                )
            )
            characteristic_rows.append(float(np.mean(lengths)))
            for index in range(3):
                edge = tuple(
                    sorted(
                        (
                            int(triangle[index]),
                            int(triangle[(index + 1) % 3]),
                        )
                    )
                )
                incidence.setdefault(edge, []).append(row)
            angles = []
            corner_jacobians = []
            for corner in range(3):
                previous = coordinates[(corner - 1) % 3] - coordinates[corner]
                following = coordinates[(corner + 1) % 3] - coordinates[corner]
                denominator = max(
                    float(np.linalg.norm(previous) * np.linalg.norm(following)),
                    1.0e-30,
                )
                cosine = float(
                    np.clip((previous @ following) / denominator, -1.0, 1.0)
                )
                angles.append(float(np.degrees(acos(cosine))))
                corner_jacobians.append(double_area / denominator)
            jacobians.append(min(corner_jacobians))
            minimum_angles.append(min(angles))
            maximum_angles.append(max(angles))
        aspect_array = np.asarray(aspects, dtype=np.float64)
        jacobian_array = np.asarray(jacobians, dtype=np.float64)
        minimum_angle_array = np.asarray(minimum_angles, dtype=np.float64)
        maximum_angle_array = np.asarray(maximum_angles, dtype=np.float64)
        characteristic = np.asarray(characteristic_rows, dtype=np.float64)
        adjacent_rows = np.asarray(
            [rows for rows in incidence.values() if len(rows) == 2],
            dtype=np.int64,
        ).reshape((-1, 2))
    growth_array = np.ones(len(triangles), dtype=np.float64)
    growth_repair_rows: set[int] = set()
    # Each edge uses the same max/min/divide as the scalar loop. Scatter-max
    # changes no reduction arithmetic: finite positive ratios only select values.
    # Keep unusual error policies/extreme characteristics on the original path.
    batched_growth = (
        _quality_patch is not None
        and _quality_growth_bindings_available()
        and np.geterr() == {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
        and np.all(characteristic >= 2.0**-200)
        and np.all(characteristic <= 2.0**200)
    )
    if batched_growth:
        first_rows, second_rows = adjacent_rows.T
        first_lengths = characteristic[first_rows]
        second_lengths = characteristic[second_rows]
        ratios = np.maximum(first_lengths, second_lengths) / np.minimum(first_lengths, second_lengths)
        np.maximum.at(growth_array, first_rows, ratios)
        np.maximum.at(growth_array, second_rows, ratios)
        above = ratios > policy.max_element_growth
        growth_repair_rows.update(map(int, first_rows[above & (first_lengths > second_lengths)]))
        growth_repair_rows.update(map(int, second_rows[above & (second_lengths > first_lengths)]))
    else:
        for first_row, second_row in adjacent_rows:
            small = min(characteristic[first_row], characteristic[second_row])
            ratio = (
                float("inf")
                if small <= 0.0
                else max(characteristic[first_row], characteristic[second_row]) / small
            )
            growth_array[first_row] = max(growth_array[first_row], ratio)
            growth_array[second_row] = max(growth_array[second_row], ratio)
            if ratio > policy.max_element_growth:
                if characteristic[first_row] > characteristic[second_row]:
                    growth_repair_rows.add(first_row)
                elif characteristic[second_row] > characteristic[first_row]:
                    growth_repair_rows.add(second_row)
    aspect_rows = np.flatnonzero(aspect_array > policy.max_aspect_ratio)
    jacobian_rows = np.flatnonzero(jacobian_array < policy.min_scaled_jacobian)
    minimum_angle_rows = np.flatnonzero(minimum_angle_array < policy.min_angle)
    maximum_angle_rows = np.flatnonzero(maximum_angle_array > policy.max_angle)
    growth_rows = np.flatnonzero(growth_array > policy.max_element_growth)
    poor_rows = np.asarray(
        sorted(
            set(map(int, aspect_rows))
            | set(map(int, jacobian_rows))
            | set(map(int, minimum_angle_rows))
            | set(map(int, maximum_angle_rows))
            | set(map(int, growth_rows))
        ),
        dtype=np.int64,
    )
    repair_rows = np.asarray(
        sorted(
            set(map(int, aspect_rows))
            | set(map(int, jacobian_rows))
            | set(map(int, minimum_angle_rows))
            | set(map(int, maximum_angle_rows))
            | growth_repair_rows
        ),
        dtype=np.int64,
    )
    maximum_aspect = float(np.max(aspect_array)) if len(aspect_array) else 1.0
    minimum_jacobian = float(np.min(jacobian_array)) if len(jacobian_array) else 1.0
    minimum_angle = float(np.min(minimum_angle_array)) if len(minimum_angle_array) else 60.0
    maximum_angle = float(np.max(maximum_angle_array)) if len(maximum_angle_array) else 60.0
    report = {
        "invalid_element_count": invalid,
        "elements_above_aspect_ratio_5": int(
            np.count_nonzero(aspect_array > 5.0)
        ),
        "quality_violation_count": int(len(poor_rows)),
        "elements_below_minimum_angle": int(len(minimum_angle_rows)),
        "elements_above_maximum_angle": int(len(maximum_angle_rows)),
        "elements_below_minimum_scaled_jacobian": int(len(jacobian_rows)),
        "elements_above_maximum_growth": int(len(growth_rows)),
        "max_aspect_ratio": maximum_aspect,
        "min_scaled_jacobian": minimum_jacobian,
        "min_angle": minimum_angle,
        "max_angle": maximum_angle,
        "max_element_growth": float(np.max(growth_array)) if len(growth_array) else 1.0,
        "poor_element_ids": [int(row) + 1 for row in poor_rows],
        "repair_element_ids": [int(row) + 1 for row in repair_rows],
    }
    score = (
        invalid,
        int(report["quality_violation_count"])
        if settings is not None and settings.prefer_quality_policy
        else 0,
        int(np.count_nonzero(aspect_array > 5.0)),
        maximum_aspect,
        -minimum_jacobian,
        -minimum_angle,
    )
    return report, score, aspect_array


_REFERENCE_TRIANGLE_QUALITY = _triangle_quality


def _make_candidate(
    points: np.ndarray,
    triangles: np.ndarray,
    *,
    flips: int = 0,
    moved_nodes: tuple[int, ...] = (),
    added_points: int = 0,
    rounds: int = 0,
    settings: SurfaceMeshOptions | None = None,
    statistics: dict[str, int] | None = None,
) -> _QualityCandidate:
    if statistics is not None:
        statistics["quality_evaluations"] = (
            statistics.get("quality_evaluations", 0) + 1
        )
    report, score, aspects = _triangle_quality(points, triangles, settings)
    return _QualityCandidate(
        np.ascontiguousarray(points, dtype=np.float64),
        np.ascontiguousarray(triangles, dtype=np.int64),
        report,
        score,
        aspects,
        flips=flips,
        moved_nodes=moved_nodes,
        added_points=added_points,
        rounds=rounds,
    )


def _fixed_rows(
    points: np.ndarray,
    protected_edges: np.ndarray,
    explicit_points: np.ndarray,
) -> tuple[int, ...]:
    fixed = {int(node) for edge in protected_edges for node in edge}
    for explicit in explicit_points:
        matches = np.flatnonzero(np.all(points == explicit, axis=1))
        fixed.update(int(row) for row in matches)
    return tuple(sorted(fixed))


def _candidate_selection_key(
    candidate: _QualityCandidate,
    *,
    prefer_growth: bool,
) -> tuple[Any, ...]:
    if prefer_growth:
        return (
            int(candidate.report["invalid_element_count"]),
            int(candidate.report["elements_above_maximum_growth"]),
            float(candidate.report["max_element_growth"]),
            *candidate.score,
        )
    return candidate.score


def _published_quality_report(core,settings,quality,threshold_report):
    """Report the actual mixed cells; retain discarded T3 evidence separately."""
    maximum_growth,growth_poor=_published_growth(core,settings.max_element_growth)
    poor=sorted(set(threshold_report['poor_element_ids'])|growth_poor)
    counts=threshold_report['violation_counts'];worst=threshold_report['worst']
    return {'quality_scope':'published_elements','invalid_element_count':0,
        'elements_above_aspect_ratio_5':int(sum(np.count_nonzero(group.aspect_ratio>5.)
            for group in (quality.triangles,quality.quadrilaterals))),
        'quality_violation_count':len(poor),
        'elements_below_minimum_angle':counts['minimum_angle'],
        'elements_above_maximum_angle':counts['maximum_angle'],
        'elements_below_minimum_scaled_jacobian':counts['scaled_jacobian'],
        'elements_above_maximum_growth':len(growth_poor),
        'max_aspect_ratio':worst['maximum_aspect_ratio'],
        'min_scaled_jacobian':worst['minimum_scaled_jacobian'],
        'min_angle':worst['minimum_angle'],'max_angle':worst['maximum_angle'],
        'max_element_growth':maximum_growth,'poor_element_ids':poor,'repair_element_ids':poor}


def _published_growth(core,limit):
    """Largest adjacent mixed-cell size ratio and the cells above ``limit``."""
    # Read contiguous active corner rows once. Dictionary views allocate and
    # resolve stable IDs for each corner, making repeated local scoring costly.
    lengths,edges,owners,identifiers=[],[],[],[]
    offset=0
    for connectivity,active,ids,corners in (
            (core.triangle_connectivity,core.triangle_active,core.triangle_ids,3),
            (core.quad_connectivity,core.quad_active,core.quad_ids,4)):
        rows=connectivity[active,:corners]
        if not len(rows):continue
        xyz=core.node_coordinates[rows]
        lengths.append(np.linalg.norm(np.roll(xyz,-1,axis=1)-xyz,axis=2).mean(axis=1))
        edges.append(np.sort(np.stack((rows,np.roll(rows,-1,axis=1)),axis=2).reshape(-1,2),axis=1))
        owners.append(np.repeat(np.arange(offset,offset+len(rows)),corners))
        identifiers.append(ids[active])
        offset+=len(rows)
    growth_poor=set();maximum_growth=1.
    if lengths:
        lengths=np.concatenate(lengths)
        edges=np.concatenate(edges)
        owners=np.concatenate(owners)
        identifiers=np.concatenate(identifiers)
        order=np.lexsort((edges[:,1],edges[:,0]))
        sorted_edges=edges[order]
        starts=np.r_[0,1+np.flatnonzero(np.any(sorted_edges[1:]!=sorted_edges[:-1],axis=1))]
        counts=np.diff(np.r_[starts,len(order)])
        starts=starts[counts==2]
        first,second=owners[order[starts]],owners[order[starts+1]]
        with np.errstate(divide='ignore',invalid='ignore'):
            ratios=np.where(np.minimum(lengths[first],lengths[second])>0,
                np.maximum(lengths[first]/lengths[second],lengths[second]/lengths[first]),np.inf)
        maximum_growth=max(1.,float(np.max(ratios,initial=1.)))
        failed=ratios>limit
        growth_poor=set(map(int,identifiers[np.r_[first[failed],second[failed]]]))
    return maximum_growth,growth_poor


def _physical_quality_candidate(candidate, settings, evaluate_coordinates):
    """Score a chart candidate using the actual owner surface and cell growth."""
    return _physical_quality_candidate_from_xyz(candidate, settings,
                                                evaluate_coordinates(candidate.points))


def _physical_quality_candidate_from_xyz(candidate, settings, xyz):
    """Score already evaluated coordinates from this exact chart trial."""
    xyz = np.asarray(xyz, dtype=float)
    if xyz.shape != (len(candidate.points), 3) or not np.isfinite(xyz).all():
        raise MeshError("physical candidate evaluator requires finite (n, 3) coordinates")
    core = MeshCore(xyz, candidate.triangles)
    quality = evaluate_quality(core, check_validity=False)
    thresholds = _quality_threshold_report(quality, settings)
    report = _published_quality_report(core, settings, quality, thresholds)
    report['violation_counts'] = dict(thresholds['violation_counts'])
    report['invalid_element_count'] = (candidate.report['invalid_element_count']
                                       + len(quality.validity.errors))
    score = (report['invalid_element_count'], report['quality_violation_count'],
             report['elements_above_aspect_ratio_5'], report['max_aspect_ratio'],
             -report['min_scaled_jacobian'], -report['min_angle'])
    return replace(candidate, report=report, score=score,
                   aspect_ratios=quality.triangles.aspect_ratio)


# Only the canonical, callback-free chart quality implementation can omit work
# whose output the physical scorer immediately replaces. Unknown contexts keep
# the complete original composition, including its diagnostics and failures.
_COMBINED_NUMPY_NAMES=("abs","all","allclose","any","arccos","argmax","argmin",
    "array_equal","asarray","ascontiguousarray","bincount","clip","column_stack",
    "concatenate","count_nonzero","degrees","finfo","flatnonzero","float64",
    "geterr","int64","isfinite","max","maximum","mean","min","minimum",
    "ndarray","ones","ptp","sum","zeros","unique","sort","stack","empty",
    "argsort","searchsorted","dtype","void","lexsort","repeat","roll","arange","where","errstate")


def _physical_full_quality_services():
    from . import quality_v2
    from ._material_region_binding import _boundary_callable_pin
    pins = tuple(_boundary_callable_pin(function) for function in
        (evaluate_quality,quality_v2.validate_mesh,quality_v2.mesh_quality,quality_v2.evaluate_quality,
         quality_v2._certified_linear_validity,quality_v2._validate_mesh_with_triangle_metrics))
    return None if any(pin is None for pin in pins) else pins


def _combined_quality_context():
    functions=tuple(getattr(np,name) for name in _COMBINED_NUMPY_NAMES)+(_make_candidate,_triangle_quality,_native_cpp.native_element_quality,
        _native_cpp.triangle_edge_incidence,np.linalg.norm,acos,
        _quality_patch_reuse_available,_quality_growth_bindings_available,
        _physical_quality_candidate_from_xyz,_physical_chart_invalid_count,
        _combined_quality_context,_physical_full_quality_services,_QualityCandidate.__init__,SurfaceMeshOptions.__getattribute__)
    return (tuple(getattr(np,name) for name in _COMBINED_NUMPY_NAMES),
        np.linalg,_native_cpp.COMPILED_QUALITY_PIPELINE_AVAILABLE,_native_cpp._compiled,getattr(_native_cpp._compiled,'element_quality',None),
        getattr(_native_cpp._compiled,'triangle_adjacency',None),_QualityCandidate,
        tuple((f,getattr(f,'__code__',None),getattr(f,'__defaults__',None),
               tuple(sorted((getattr(f,'__kwdefaults__',None) or {}).items()))) for f in functions))


def _physical_chart_invalid_count(points,triangles):
    """Same signed-area/short-edge law and arithmetic as _triangle_quality."""
    scale=max(float(np.ptp(points,axis=0).max()),1.0) if len(points) else 1.0
    area_tolerance=np.finfo(np.float64).eps*scale*scale*32.0
    if _native_cpp.COMPILED_QUALITY_PIPELINE_AVAILABLE:
        coordinates=points[triangles]
        lengths=np.linalg.norm(coordinates[:,(1,2,0)]-coordinates,axis=2)
        first=coordinates[:,1]-coordinates[:,0]
        second=coordinates[:,2]-coordinates[:,0]
        double_area=first[:,0]*second[:,1]-first[:,1]*second[:,0]
        minimum_length=np.min(lengths,axis=1)
        return int(np.count_nonzero((double_area<=area_tolerance)|(minimum_length<=0.0)))
    invalid=0
    for triangle in triangles:
        coordinates=points[triangle]
        lengths=np.asarray((np.linalg.norm(coordinates[1]-coordinates[0]),
            np.linalg.norm(coordinates[2]-coordinates[1]),
            np.linalg.norm(coordinates[0]-coordinates[2])),dtype=np.float64)
        first=coordinates[1]-coordinates[0];second=coordinates[2]-coordinates[0]
        double_area=float(first[0]*second[1]-first[1]*second[0])
        if double_area<=area_tolerance or float(np.min(lengths))<=0.0:invalid+=1
    return invalid


_COMBINED_QUALITY_CONTEXT=_combined_quality_context()
from .quality_v2 import triangle_quality as _reference_physical_triangle_quality
_REFERENCE_PHYSICAL_TRIANGLE_QUALITY=(_reference_physical_triangle_quality,_reference_physical_triangle_quality.__code__)
_REFERENCE_PHYSICAL_REPORT_SERVICES=tuple((function,function.__code__) for function in
    (_published_quality_report,_quality_threshold_report,_physical_chart_invalid_count))
_REFERENCE_PHYSICAL_FULL_SERVICES = _physical_full_quality_services()


_PAIRING_NO_VALUE=np._NoValue

def _physical_pairing_services():
    """Finite callback-free calculation slice added by physical pairing.

    Admission contract. The returned inventory pins (a) the code, defaults and
    identity of each listed entry-point function and (b) the identity of the
    declared module-level objects (numpy module, selected classes and modules).
    A replaced entry point or declared module object changes the inventory and
    makes the mixed repair ineligible. It is NOT a defence against monkeypatching
    of anything else. Explicitly outside the contract: builtins and shadowing of
    builtins by module globals, numpy functions (np.cross, np.dot, ...), class
    internals (methods, __init__ defaults, __post_init__), and native flags such
    as native_cpp.COMPILED_QUALITY_PIPELINE_AVAILABLE. The same limits already
    applied to triangle_quality and the other pinned helpers.
    """
    from . import _physical_pairing_topology as pairing, _physical_corner_cavity as cavity
    from . import native_v2, _physical_t3_refinement, _physical_mixed_sizing as sizing, quality_v2
    from . import _physical_shape_patches as shape, _physical_mixed_repair as mixed
    from ._analytic_metric_chart import AnalyticMetricChart
    from ._material_region_binding import _boundary_callable_pin
    topology = vars(native_v2).get('MutableT3Topology')
    guard_kind = vars(shape).get('_OriginalStars')
    frozen = vars(quality_v2).get('_frozen')
    if type(frozen) is not type(_physical_pairing_services):return None
    if type(topology) is not type or type(guard_kind) is not type:
        return None
    functions = (vars(pairing).get('repair_two_triangle_fans'),
        vars(pairing).get('repair_active_triangle_flips'),
        vars(cavity).get('_core'), vars(cavity).get('_score'),
        vars(_physical_t3_refinement).get('_alternative_progress'),
        vars(topology).get('__init__'), vars(topology).get('flip_edge'),
        vars(native_v2).get('orient2d'), vars(pairing).get('replace'),
        _quality_threshold_report, _published_quality_report, _physical_chart_invalid_count,
        quality_v2.triangle_quality, quality_v2.quad_candidate_quality, quality_v2._certified_linear_validity, quality_v2.quad_quality, quality_v2._quad_values, quality_v2._corner_data, quality_v2._normal, quality_v2.native_element_quality,
        vars(AnalyticMetricChart).get('evaluate'),
        *(vars(shape).get(name) for name in ('_check_context','_capture_context','_patch','_world_core','_admissible','repair_shape_patches','_eligible_chart','_score','_positive','_closed_mixed_link','_alternative_progress','replace','_STAR_CALL')),
        *(vars(guard_kind).get(name) for name in ('__init__','__call__','__setattr__')),
        *(vars(mixed).get(name) for name in ('_batch_chart','_growth_descent','_project_growth_halfspaces','_constraint_operation_pin','_constraint_numpy_current','_constraint_topology','_prepare_constraint_layout','_constraint_growth_vector','_physical_constraint_values','repair_mixed_core_coordinates','repair_mixed_coordinates')),
        np.abs,np.all,np.any,np.argmax,np.array,np.column_stack,np.frombuffer,np.hypot,np.max,np.min,np.minimum,np.sqrt,np.sum,np.where,np.zeros,np.zeros_like,
        *(vars(sizing).get(name) for name in ('_edges','_boundary','_positive','_eligible_chart','_cover','_frontier','_key','_children','_assemble','_score','_covered_report','_shape_clear','_debt_closure','repair_mixed_sizing','_star_objective','_place_new_rows','_retriangulate_cavity','_neighbour_sizes','_search_order','_score_local','_recompute_rows','_spliced')),
        np.asarray,np.array_equal,np.flatnonzero,np.roll,np.unique,np.linalg.norm,
        np.vstack,np.concatenate,np.arange,np.full,np.ones,np.log,np.maximum,np.isfinite,np.empty)
    def owned_pin(function):
        from types import FunctionType,BuiltinFunctionType
        from ._material_region_binding import _boundary_literal_pin,_BOUNDARY_ARRAY_DISPATCH_TYPE
        def literal(value):
            if value is _PAIRING_NO_VALUE:return ('numpy_no_value',id(_PAIRING_NO_VALUE))
            kind=type(value)
            if not (kind is type(None) or kind is bool or kind is int or kind is str or kind is bytes or kind is float or kind is tuple and not value):return None
            return _boundary_literal_pin(value)
        if (type(function) is BuiltinFunctionType or type(function) is np.ufunc):return ('native',id(function),id(type(function)))
        if type(function) is _BOUNDARY_ARRAY_DISPATCH_TYPE:
            wrapped=object.__getattribute__(function,'__wrapped__')
            if (type(wrapped) is BuiltinFunctionType or type(wrapped) is np.ufunc):return ('dispatch_native',id(function),id(wrapped),id(type(wrapped)))
            if type(wrapped) is not FunctionType:return None
            identity=('dispatch',id(function));function=wrapped
        elif type(function) is FunctionType:identity=('python',)
        else:return None
        defaults=function.__defaults__;keywords=function.__kwdefaults__
        if defaults is not None and type(defaults) is not tuple:return None
        if keywords is not None and type(keywords) is not dict:return None
        positional=tuple(literal(v) for v in defaults) if defaults is not None else ()
        named=tuple((_boundary_literal_pin(k),literal(v)) for k,v in keywords.items()) if keywords is not None else ()
        if any(v is None for v in positional) or any(k is None or v is None for k,v in named):return None
        return identity+(id(function),id(function.__code__),positional,named)
    pins = tuple(owned_pin(function) for function in functions)
    return None if any(pin is None for pin in pins) else (id(topology),id(vars(pairing).get('np')),id(vars(pairing).get('Counter')),id(vars(sizing).get('np')),id(vars(sizing).get('Counter')),id(vars(sizing).get('replace')),id(vars(quality_v2).get('np')),id(vars(quality_v2).get('ElementQuality')),id(vars(quality_v2).get('ValidityReport')),id(vars(quality_v2).get('MeshQualityV2')),id(vars(quality_v2).get('MeshCore')),id(vars(quality_v2).get('corner_edges')),id(frozen),id(frozen.__code__),id(frozen.__defaults__),id(vars(quality_v2).get('MeshError')),id(vars(quality_v2).get('acos')),id(vars(quality_v2).get('atan2')),id(vars(quality_v2).get('degrees')),id(vars(quality_v2).get('pi')),id(vars(shape).get('np')),id(vars(mixed).get('np')),id(vars(mixed).get('Fraction')),id(np.float64),id(np.int64),id(np.ndarray),tuple(id(vars(guard_kind).get(name)) for name in ('_data','__getattribute__','__getattr__','__slots__')),tuple(id(vars(SurfaceMeshOptions).get(name)) for name in ('__getattribute__','__getattr__','min_angle','max_angle','min_scaled_jacobian','max_aspect_ratio','max_warpage','max_element_growth')),pins)


_REFERENCE_PHYSICAL_PAIRING_SERVICES = None  # frozen after all owned functions are defined
_PHYSICAL_FULL_BUILDER_REF = _physical_full_quality_services
_PHYSICAL_FULL_BUILDER_CODE = _physical_full_quality_services.__code__
_PHYSICAL_PAIRING_BUILDER_REF = _physical_pairing_services
_PHYSICAL_PAIRING_BUILDER_CODE = _physical_pairing_services.__code__
_COMBINED_CANDIDATE_MAKER=_make_candidate
_COMBINED_PHYSICAL_SCORER=_physical_quality_candidate_from_xyz


def _make_physical_candidate(points,triangles,settings,xyz,*,flips=0,moved_nodes=(),
                             added_points=0,rounds=0,statistics=None,
                             _candidate_maker=None,_physical_scorer=None):
    """Equivalent final candidate without discarded canonical chart scoring."""
    # Resolve the outer scorer before calling the maker, as in the old
    # nested composition; the observer passes its already captured references.
    scorer=_physical_quality_candidate_from_xyz if _physical_scorer is None else _physical_scorer
    maker=_make_candidate if _candidate_maker is None else _candidate_maker
    def original():
        metadata=dict(flips=flips,moved_nodes=moved_nodes,added_points=added_points,
                      rounds=rounds,settings=settings)
        if statistics is not None:metadata['statistics']=statistics
        return scorer(maker(points,triangles,**metadata),settings,xyz)
    try: known_context=_combined_quality_context()==_COMBINED_QUALITY_CONTEXT
    except (AttributeError,TypeError,ValueError):known_context=False
    if (not known_context or maker is not _COMBINED_CANDIDATE_MAKER
            or scorer is not _COMBINED_PHYSICAL_SCORER
            or type(points) is not np.ndarray or type(triangles) is not np.ndarray
            or type(xyz) is not np.ndarray
            or points.dtype!=np.float64 or triangles.dtype!=np.int64
            or points.ndim!=2 or points.shape[1]!=2
            or triangles.ndim!=2 or triangles.shape[1]!=3
            or xyz.dtype!=np.float64 or xyz.shape!=(len(points),3)
            or not points.flags.c_contiguous or not triangles.flags.c_contiguous
            or not len(triangles) or not len(points)
            or type(settings) is not SurfaceMeshOptions
            or any(type(getattr(settings,name)) not in (int,float) for name in
                ('min_angle','max_angle','min_scaled_jacobian','max_aspect_ratio','max_element_growth'))
            or type(settings.prefer_quality_policy) is not bool
            or (statistics is not None and (type(statistics) is not dict
                or type(statistics.get('quality_evaluations',0)) is not int))
            or np.geterr()!=dict(divide='warn',over='warn',under='ignore',invalid='warn')):
        return original()
    # Extreme/nonfinite operands retain original warning/refusal order. The
    # magnitude ceiling is fast-path eligibility only, never a validity gate.
    if (not np.isfinite(points).all() or not np.isfinite(xyz).all()
            or np.max(np.abs(points))>1.e100
            or np.min(triangles)<0 or np.max(triangles)>=len(points)):
        return original()
    # Nonmanifold connectivity keeps the old native incidence diagnostics.
    edges=np.sort(np.concatenate((triangles[:,(0,1)],triangles[:,(1,2)],triangles[:,(2,0)])),axis=1)
    if np.any(np.unique(edges,axis=0,return_counts=True)[1]>2):return original()
    invalid=_physical_chart_invalid_count(points,triangles)
    if invalid:return original()
    if statistics is not None:statistics['quality_evaluations']=statistics.get('quality_evaluations',0)+1
    candidate=_QualityCandidate(np.ascontiguousarray(points,dtype=np.float64),
        np.ascontiguousarray(triangles,dtype=np.int64),{'invalid_element_count':invalid},
        (),np.empty(0,dtype=np.float64),flips=flips,moved_nodes=moved_nodes,
        added_points=added_points,rounds=rounds)
    return scorer(candidate,settings,xyz)


def _mixed_preview_key(core):
    return tuple(getattr(core, name).tobytes() for name in (
        'node_coordinates', 'node_ids', 'triangle_connectivity', 'quad_connectivity',
        'triangle_ids', 'quad_ids', 'node_active', 'triangle_active', 'quad_active'))


def _analytic_preview_chart(evaluator):
    """Scheduler eligibility is independent of NN-only coordinate batching."""
    from ._analytic_metric_chart import AnalyticMetricChart
    from ._material_region_binding import MaterialRegionBinding
    chart = getattr(evaluator, '__self__', None)
    if (type(chart) is not AnalyticMetricChart
            or getattr(evaluator, '__func__', None) is not AnalyticMetricChart.evaluate
            or type(chart.region_binding) is not MaterialRegionBinding
            or not chart.region_binding.requires_curvilinear):
        return None
    chart._current()
    return chart


def _curvilinear_mixed_preview(best, triangulation, settings, evaluator, explicit, check, *, topology_remaining=None, insertion_remaining=None):
    from types import FunctionType
    # Capture original declarations before any actual operation/callback. A
    # callback cannot renew a replacement builder's authority via module aliases.
    full_builder, full_code = _PHYSICAL_FULL_BUILDER_REF, _PHYSICAL_FULL_BUILDER_CODE
    pairing_builder, pairing_code = _PHYSICAL_PAIRING_BUILDER_REF, _PHYSICAL_PAIRING_BUILDER_CODE
    full_services = _REFERENCE_PHYSICAL_FULL_SERVICES
    pairing_services = _REFERENCE_PHYSICAL_PAIRING_SERVICES
    chart = getattr(evaluator, '__self__', None)
    binding = getattr(chart, 'region_binding', None)
    if not (settings.recombine and binding is not None and binding.requires_curvilinear):
        return None
    from ._physical_mixed_repair import repair_mixed_coordinates
    chart._current()
    xyz = evaluator(best.points)
    pairing_triangles = best.triangles
    fan_work = 0; fan_facts = None
    # General curvilinear owner scheduling; NN-only coordinate batching remains
    # independent. Unknown/callback routes retain their original sequence.
    if (topology_remaining is not None and check is None and chart.check is None
            and _analytic_preview_chart(evaluator) is chart
            and _physical_full_quality_services is full_builder
            and type(full_builder) is FunctionType
            and full_builder.__code__ is full_code
            and full_builder.__defaults__ is None
            and full_builder.__kwdefaults__ is None
            and _physical_pairing_services is pairing_builder
            and type(pairing_builder) is FunctionType
            and pairing_builder.__code__ is pairing_code
            and pairing_builder.__defaults__ is None
            and pairing_builder.__kwdefaults__ is None
            and full_services is not None and pairing_services is not None
            and full_builder() == full_services
            and pairing_builder() == pairing_services):
        from ._physical_pairing_topology import repair_two_triangle_fans
        pinned = _fixed_rows(best.points, triangulation.segments,
            np.empty((0, 2)) if explicit is None else explicit)
        pairing_triangles, fan_work, fan_facts = repair_two_triangle_fans(
            best.points, best.triangles, xyz, settings, pinned,
            triangulation.segments, topology_remaining=topology_remaining)
        if not (_physical_full_quality_services is full_builder
                and type(full_builder) is FunctionType
                and full_builder.__code__ is full_code
                and full_builder.__defaults__ is None
                and full_builder.__kwdefaults__ is None
                and _physical_pairing_services is pairing_builder
                and type(pairing_builder) is FunctionType
                and pairing_builder.__code__ is pairing_code
                and pairing_builder.__defaults__ is None
                and pairing_builder.__kwdefaults__ is None
                and full_services is not None and pairing_services is not None
            and full_builder() == full_services
                and pairing_builder() == pairing_services):
            raise MeshError('physical pairing calculation changed during recovery')
        # No chart/source authority is inferred from a detached numerical pass.
        chart._current()
        fresh = evaluator(best.points)
        if not np.array_equal(fresh, xyz):
            raise MeshError('physical fan recovery owner coordinates changed')
        xyz = fresh
    core = MeshCore(xyz, pairing_triangles)
    report, _ = _qualified_recombination(core, triangulation.segments,
        settings, check, physical_growth=True)
    fixed = _fixed_rows(best.points, triangulation.segments,
                        np.empty((0, 2)) if explicit is None else explicit)
    if fan_facts is not None:
        if not (_physical_full_quality_services is full_builder
                and type(full_builder) is FunctionType
                and full_builder.__code__ is full_code
                and full_builder.__defaults__ is None
                and full_builder.__kwdefaults__ is None
                and _physical_pairing_services is pairing_builder
                and type(pairing_builder) is FunctionType
                and pairing_builder.__code__ is pairing_code
                and pairing_builder.__defaults__ is None
                and pairing_builder.__kwdefaults__ is None
                and full_services is not None and pairing_services is not None
            and full_builder() == full_services
                and pairing_builder() == pairing_services):
            raise MeshError('physical pairing calculation changed before mixed recovery')
        from ._physical_pairing_topology import repair_active_triangle_flips
        report, flip_work, flip_facts = repair_active_triangle_flips(
            best.points, report, settings, triangulation.segments,
            topology_remaining=max(0,topology_remaining-fan_work))
        if not (_physical_full_quality_services is full_builder
                and type(full_builder) is FunctionType
                and full_builder.__code__ is full_code
                and full_builder.__defaults__ is None
                and full_builder.__kwdefaults__ is None
                and _physical_pairing_services is pairing_builder
                and type(pairing_builder) is FunctionType
                and pairing_builder.__code__ is pairing_code
                and pairing_builder.__defaults__ is None
                and pairing_builder.__kwdefaults__ is None
                and full_services is not None and pairing_services is not None
            and full_builder() == full_services
                and pairing_builder() == pairing_services):
            raise MeshError('physical pairing calculation changed during mixed recovery')
        fan_work += flip_work
        fan_facts = dict(two_triangle_fans=fan_facts,active_triangle_flips=flip_facts)
        pairing_triangles = report.mesh.triangle_connectivity
        chart._current()
    points = best.points
    shape_facts=None
    if fan_facts is not None and insertion_remaining is not None:
        # Known owned services already passed the finite entry inventory.
        if not (_physical_full_quality_services is full_builder
                and type(full_builder) is FunctionType
                and full_builder.__code__ is full_code
                and full_builder.__defaults__ is None
                and full_builder.__kwdefaults__ is None
                and _physical_pairing_services is pairing_builder
                and type(pairing_builder) is FunctionType
                and pairing_builder.__code__ is pairing_code
                and pairing_builder.__defaults__ is None
                and pairing_builder.__kwdefaults__ is None
                and full_services is not None and pairing_services is not None
            and full_builder() == full_services
                and pairing_builder() == pairing_services):
            raise MeshError('physical shape calculation changed before dispatch')
        from ._physical_shape_patches import repair_shape_patches
        points,report,shape_facts=repair_shape_patches(points,report,settings,evaluator,fixed,cancellation_check=check)
        pairing_triangles=report.mesh.triangle_connectivity
        if not (_physical_full_quality_services is full_builder
                and type(full_builder) is FunctionType
                and full_builder.__code__ is full_code
                and full_builder.__defaults__ is None
                and full_builder.__kwdefaults__ is None
                and _physical_pairing_services is pairing_builder
                and type(pairing_builder) is FunctionType
                and pairing_builder.__code__ is pairing_code
                and pairing_builder.__defaults__ is None
                and pairing_builder.__kwdefaults__ is None
                and full_services is not None and pairing_services is not None
            and full_builder() == full_services
                and pairing_builder() == pairing_services):
            raise MeshError('physical shape calculation changed after dispatch')
    sizing_work = sizing_nodes = 0; sizing_facts = None
    if fan_facts is not None and insertion_remaining is not None:
        if not (_physical_full_quality_services is full_builder
                and type(full_builder) is FunctionType
                and full_builder.__code__ is full_code
                and full_builder.__defaults__ is None
                and full_builder.__kwdefaults__ is None
                and _physical_pairing_services is pairing_builder
                and type(pairing_builder) is FunctionType
                and pairing_builder.__code__ is pairing_code
                and pairing_builder.__defaults__ is None
                and pairing_builder.__kwdefaults__ is None
                and full_services is not None and pairing_services is not None
            and full_builder() == full_services
                and pairing_builder() == pairing_services):
            raise MeshError('physical pairing calculation changed before published sizing')
        from ._physical_mixed_sizing import repair_mixed_sizing
        points, report, sizing_work, sizing_nodes, sizing_facts = repair_mixed_sizing(
            points, report, settings, evaluator, triangulation.segments,
            topology_remaining=max(0,topology_remaining-fan_work),
            insertion_remaining=insertion_remaining)
        if not (_physical_full_quality_services is full_builder
                and type(full_builder) is FunctionType
                and full_builder.__code__ is full_code
                and full_builder.__defaults__ is None
                and full_builder.__kwdefaults__ is None
                and _physical_pairing_services is pairing_builder
                and type(pairing_builder) is FunctionType
                and pairing_builder.__code__ is pairing_code
                and pairing_builder.__defaults__ is None
                and pairing_builder.__kwdefaults__ is None
                and full_services is not None and pairing_services is not None
            and full_builder() == full_services
                and pairing_builder() == pairing_services):
            raise MeshError('physical pairing calculation changed during published sizing')
        pairing_triangles = report.mesh.triangle_connectivity
    current_quality = _quality_threshold_report(evaluate_quality(report.mesh),settings)
    _, current_growth_poor = _published_growth(report.mesh,settings.max_element_growth)
    if not (current_quality['accepted'] and not current_growth_poor):
        points, report = repair_mixed_coordinates(points, pairing_triangles,
            report, settings, evaluator, fixed, cancellation_check=check)
    xyz = evaluator(points)
    old = report.mesh
    physical = MeshCore(xyz, old.triangle_connectivity, old.quad_connectivity,
        node_ids=old.node_ids, triangle_ids=old.triangle_ids, quad_ids=old.quad_ids,
        node_active=old.node_active, triangle_active=old.triangle_active, quad_active=old.quad_active,
        owner_table=old.owner_table,node_owner_handles=old.node_owner_handles,
        triangle_owner_handles=old.triangle_owner_handles,quad_owner_handles=old.quad_owner_handles)
    report = replace(report, mesh=physical)
    corner_work=fan_work+sizing_work; corner_facts=fan_facts
    if topology_remaining is not None:
        from ._physical_mixed_repair import _batch_chart
        if _batch_chart(evaluator,check) is not None:
            from ._physical_corner_cavity import repair_corner_cavities
            points,report,extra_work,extra_facts=repair_corner_cavities(points,report,settings,
                evaluator,fixed,triangulation.segments,topology_remaining=max(0,topology_remaining-fan_work-sizing_work))
            corner_work+=extra_work
            corner_facts=dict(two_triangle_fans=fan_facts,other=extra_facts)
            physical=report.mesh
    quality = _quality_threshold_report(evaluate_quality(physical), settings)
    growth, poor = _published_growth(physical, settings.max_element_growth)
    chart._current()
    return dict(accepted=quality['accepted'] and not poor,
        growth=growth, growth_poor=tuple(sorted(poor)),
        triangles=physical.triangle_connectivity.copy(),corner_work=corner_work,corner_facts=corner_facts,
        sizing_nodes=sizing_nodes,sizing_facts=sizing_facts,shape_facts=shape_facts,
        points=points.copy(), points_key=points.tobytes(),
        triangles_key=physical.triangle_connectivity.tobytes(), segments_key=triangulation.segments.tobytes(),
        fixed=fixed, fixed_key=best.points[list(fixed)].tobytes(),
        settings=settings, settings_key=repr(settings), report=report,
        mesh_key=_mixed_preview_key(physical), quality=quality)


def _fixed_quality_extrema(points, fixed):
    """Fixed rows witnessing the full domain scale used for area tolerance."""
    if (type(points) is not np.ndarray or points.dtype != np.float64
            or points.ndim != 2 or points.shape[1] != 2 or len(points) < 256
            or not fixed or min(fixed) < 0 or max(fixed) >= len(points)
            or not np.all(np.isfinite(points))):
        return None
    rows = np.asarray(sorted(fixed), dtype=np.int64)
    boundary = points[rows]
    low = rows[boundary.argmin(axis=0)]
    high = rows[boundary.argmax(axis=0)]
    minimum = points.min(axis=0)
    maximum = points.max(axis=0)
    axes = np.arange(2)
    if (not np.array_equal(points[low, axes], minimum)
            or not np.array_equal(points[high, axes], maximum)):
        return None
    return np.concatenate((low, high)), minimum, maximum


def _compact_quality_patch(rows, extrema):
    """Local connectivity plus the extrema, in original point order.

    Each trial changes only the moving node, which is in the patch. Including
    the four fixed extrema therefore preserves the exact global ptp, even for
    a trial beyond those bounds. Sorted remapping preserves edge order too.
    """
    indices = np.unique(np.concatenate((rows.ravel(), extrema)))
    local = np.searchsorted(indices, rows).astype(np.int64, copy=False)
    local.flags.writeable = False
    return indices, local


def _polish_quality_candidate(candidate, protected_edges, explicit_points, settings, statistics):
    """Bounded local target improvement with exact fixed-node preservation.

    Moves stay inside the oriented triangle star, preserving its material and
    topology. Include adjacent stars when scoring growth at the star boundary.
    This supplements Laplacian smoothing, whose objective ignores quality floors.
    """
    if (not candidate.report["poor_element_ids"]
            or (settings is not None and settings.native_options.point_placement != "legacy_lattice")):
        return candidate
    policy = settings or SurfaceMeshOptions()
    points = candidate.points.copy()
    rows = candidate.triangles
    fixed = set(_fixed_rows(points, protected_edges, explicit_points))
    incident = [set() for _ in points]
    for number, triangle in enumerate(rows):
        for node in triangle:
            incident[int(node)].add(number)
    poor = np.asarray(candidate.report["poor_element_ids"], dtype=int) - 1
    movable = sorted(set(map(int, rows[poor].ravel())) - fixed)
    directions = np.asarray(((1,0),(-1,0),(0,1),(0,-1),
                             (1,1),(1,-1),(-1,1),(-1,-1)), dtype=float)
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    work = 0
    moved = set(candidate.moved_nodes)

    def objective(report):
        deficits = (max(0., 1-report["min_angle"]/policy.min_angle),
                    max(0., report["max_angle"]/policy.max_angle-1),
                    max(0., report["max_aspect_ratio"]/policy.max_aspect_ratio-1),
                    max(0., 1-report["min_scaled_jacobian"]/policy.min_scaled_jacobian),
                    max(0., report["max_element_growth"]/policy.max_element_growth-1))
        return (report["invalid_element_count"], report["quality_violation_count"],
                sum(value*value for value in deficits))

    # Avoid lifting the entire mesh to XYZ and rescanning its bounds for
    # every star trial. Retain full reads for callbacks and unknown services.
    bounds = None
    if (movable and _triangle_quality is _REFERENCE_TRIANGLE_QUALITY
            and type(rows) is np.ndarray and rows.dtype == np.int64
            and type(policy) is SurfaceMeshOptions and _quality_patch_reuse_available()
            and _quality_growth_bindings_available()):
        bounds = _fixed_quality_extrema(points, fixed)
    for node in movable:
        star = sorted(incident[node])
        neighbours = sorted(set(map(int, rows[star].ravel())) - {node})
        patch = sorted(set().union(*(incident[other] for other in neighbours), incident[node]))
        radius = .1 * float(np.median(np.linalg.norm(points[neighbours]-points[node], axis=1)))
        quality_patch = {} if (
            _triangle_quality is _REFERENCE_TRIANGLE_QUALITY
            and type(points) is np.ndarray and points.dtype == np.dtype(np.float64)
            and type(rows) is np.ndarray and rows.dtype == np.dtype(np.int64)
            and type(policy) is SurfaceMeshOptions
            and _quality_patch_reuse_available()
        ) else None
        patch_rows = rows[patch] if quality_patch is not None else None
        point_rows = None
        if patch_rows is not None:
            patch_rows.flags.writeable = False
            if bounds is not None and patch_rows.size + 4 < len(points):
                point_rows, patch_rows = _compact_quality_patch(patch_rows, bounds[0])

        def patch_quality():
            if (quality_patch is not None and _triangle_quality is _REFERENCE_TRIANGLE_QUALITY
                    and _quality_patch_reuse_available()):
                trial_points = points if point_rows is None else points[point_rows]
                return _triangle_quality(trial_points, patch_rows, policy, _quality_patch=quality_patch)
            return _triangle_quality(points, rows[patch], policy)

        best_score = objective(patch_quality()[0])
        best_position = points[node].copy()
        original = points[node].copy()
        corners = points[rows[star]]
        first, second = corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]
        signed = first[:, 0]*second[:, 1] - first[:, 1]*second[:, 0]
        for fraction in (1., .5, .25):
            for direction in directions:
                work += len(patch)
                if work > 64*len(rows):
                    break
                points[node] = original + radius*fraction*direction
                corners = points[rows[star]]
                first, second = corners[:, 1]-corners[:, 0], corners[:, 2]-corners[:, 0]
                areas = first[:, 0]*second[:, 1] - first[:, 1]*second[:, 0]
                if np.all(areas*signed > 0.):
                    score = objective(patch_quality()[0])
                    if score < best_score:
                        best_score, best_position = score, points[node].copy()
            if work > 64*len(rows):
                break
        points[node] = best_position
        if not np.array_equal(best_position, original):
            moved.add(node)
            if bounds is not None and not np.all(
                    (bounds[1] <= best_position) & (best_position <= bounds[2])):
                # A newly accepted extremum need not belong to later patches.
                bounds = None
        if work > 64*len(rows):
            break
    if np.array_equal(points, candidate.points):
        return candidate
    polished = _make_candidate(points, rows, flips=candidate.flips,
                              moved_nodes=tuple(sorted(moved)),
                              added_points=candidate.added_points, rounds=candidate.rounds,
                              settings=settings, statistics=statistics)
    # A local objective may omit distant growth constraints: retain a move only
    # if the complete candidate improves and introduces no invalid triangles.
    if (objective(polished.report) < objective(candidate.report)
            and polished.report["invalid_element_count"] == 0
            and polished.report["elements_above_maximum_growth"]
                <= candidate.report["elements_above_maximum_growth"]
            and polished.report["max_element_growth"] <= candidate.report["max_element_growth"]):
        if policy.recombine:
            core = MeshCore(np.column_stack((points, np.zeros(len(points)))), rows)
            report, thresholds = _qualified_recombination(core, protected_edges, policy, None)
            published = _published_quality_report(report.mesh, policy,
                                                   evaluate_quality(report.mesh), thresholds)
            if published["poor_element_ids"]:
                return candidate
        return polished
    return candidate


def _optimize_candidate(
    candidate: _QualityCandidate,
    protected_edges: np.ndarray,
    explicit_points: np.ndarray,
    settings: SurfaceMeshOptions | None = None,
    *,
    prefer_growth: bool = False,
    statistics: dict[str, int] | None = None,
    polish_quality: bool = False,
    protect_free_rows: bool = False,
) -> _QualityCandidate:
    """Run the fixed flip/smooth/flip sequence and publish only improvements."""

    best = candidate
    first_flip = local_edge_flip(
        candidate.points,
        candidate.triangles,
        protected_edges=protected_edges,
    )
    flipped = (
        _make_candidate(
            candidate.points,
            first_flip.triangles,
            flips=first_flip.flip_count,
            added_points=candidate.added_points,
            rounds=candidate.rounds,
            settings=settings,
            statistics=statistics,
        )
        if first_flip.flip_count
        else candidate
    )
    if (
        _candidate_selection_key(flipped, prefer_growth=prefer_growth)
        < _candidate_selection_key(best, prefer_growth=prefer_growth)
        and flipped.score[0] == 0
    ):
        best = flipped
    smoothing = constrained_smoothing(
        candidate.points,
        first_flip.triangles,
        fixed_nodes=_fixed_rows(candidate.points, protected_edges, explicit_points),
        constrained_edges=protected_edges,
        iterations=4,
        relaxation=0.6,
    )
    moved_nodes = tuple(int(row) for row in smoothing.moved_nodes)
    smoothed = (
        _make_candidate(
            smoothing.points,
            first_flip.triangles,
            flips=first_flip.flip_count,
            moved_nodes=moved_nodes,
            added_points=candidate.added_points,
            rounds=candidate.rounds,
            settings=settings,
            statistics=statistics,
        )
        if moved_nodes
        else flipped
    )
    if (
        _candidate_selection_key(smoothed, prefer_growth=prefer_growth)
        < _candidate_selection_key(best, prefer_growth=prefer_growth)
        and smoothed.score[0] == 0
        and (not protect_free_rows or _protected_free_rows_admissible(
            smoothed.points, protected_edges, explicit_points))
    ):
        best = smoothed
    if not moved_nodes and first_flip.converged:
        if statistics is not None:
            statistics["optimization_noop_short_circuits"] = (
                statistics.get("optimization_noop_short_circuits", 0) + 1
            )
        return best
    final_flip = local_edge_flip(
        smoothing.points,
        first_flip.triangles,
        protected_edges=protected_edges,
    )
    finished = (
        _make_candidate(
            smoothing.points,
            final_flip.triangles,
            flips=first_flip.flip_count + final_flip.flip_count,
            moved_nodes=moved_nodes,
            added_points=candidate.added_points,
            rounds=candidate.rounds,
            settings=settings,
            statistics=statistics,
        )
        if final_flip.flip_count
        else smoothed
    )
    if (
        _candidate_selection_key(finished, prefer_growth=prefer_growth)
        < _candidate_selection_key(best, prefer_growth=prefer_growth)
        and finished.score[0] == 0
        and (not protect_free_rows or _protected_free_rows_admissible(
            finished.points, protected_edges, explicit_points))
    ):
        best = finished
    polished = (_polish_quality_candidate(best, protected_edges, explicit_points, settings, statistics)
                if polish_quality else best)
    return (best if protect_free_rows and not _protected_free_rows_admissible(
        polished.points, protected_edges, explicit_points) else polished)


def _protected_free_rows_admissible(points, protected_edges, explicit_points):
    """Mandatory rows stay fixed; only detached movable rows need clearance."""
    fixed = _fixed_rows(points, protected_edges, explicit_points)
    free = np.asarray([row for row in range(len(points)) if row not in fixed], dtype=int)
    retained = _protected_diametral_seed_filter(points[free], np.empty((0, 2)), (),
        tuple(points[np.asarray(edge, dtype=int)] for edge in protected_edges))
    return len(retained) == len(free)


def _refinement_midpoints(
    candidate: _QualityCandidate,
    protected_edges: np.ndarray,
    limit: int,
    *,
    preserve_protected_cells: bool = False,
) -> np.ndarray:
    if limit <= 0:
        return np.empty((0, 2), dtype=np.float64)
    protected = {tuple(sorted(map(int, edge))) for edge in protected_edges}
    poor_rows = [element_id - 1 for element_id in candidate.report["repair_element_ids"]]
    poor_rows.sort(
        key=lambda row: (
            -float(candidate.aspect_ratios[row]),
            tuple(sorted(map(int, candidate.triangles[row]))),
            tuple(map(int, candidate.triangles[row])),
        )
    )
    scale = max(float(np.ptp(candidate.points, axis=0).max()), 1.0)
    tolerance = scale * 1.0e-12
    added: list[np.ndarray] = []
    for row in poor_rows:
        triangle = candidate.triangles[row]
        edges = {
            tuple(sorted((int(triangle[index]), int(triangle[(index + 1) % 3]))))
            for index in range(3)
        }
        if preserve_protected_cells and len(edges & protected) >= 2:
            continue
        available = [edge for edge in edges if edge not in protected]
        if not available:
            continue
        midpoint: np.ndarray | None = None
        for edge in sorted(
            available,
            key=lambda item: (
                -float(
                    np.linalg.norm(
                        candidate.points[item[1]] - candidate.points[item[0]]
                    )
                ),
                item,
            ),
        ):
            proposed = 0.5 * (
                candidate.points[edge[0]] + candidate.points[edge[1]]
            )
            if np.any(
                np.linalg.norm(candidate.points - proposed, axis=1) <= tolerance
            ):
                continue
            if added and any(
                float(np.linalg.norm(value - proposed)) <= tolerance
                for value in added
            ):
                continue
            midpoint = proposed
            break
        if midpoint is None:
            continue
        added.append(midpoint)
        if len(added) == limit:
            break
    return np.asarray(added, dtype=np.float64).reshape((-1, 2))


def _run_quality_path(
    name: str,
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
    constraints: Sequence[np.ndarray],
    explicit_interior: np.ndarray,
    generated: np.ndarray,
    settings: SurfaceMeshOptions,
    cancellation_check: Callable[[str], None] | None,
    *,
    allow_refinement: bool = True,
    preserve_protected_cells: bool = False,
    polish_quality: bool = False,
    protected_node_ids: Mapping[int, int] | None = None,
    protect_generated_seed_disks: bool = False,
) -> dict[str, Any]:
    """Triangulate and optimize one detached deterministic point candidate."""

    work_statistics = {
        "full_triangulations": 1,
        "quality_evaluations": 0,
        "optimization_noop_short_circuits": 0,
    }
    triangulation_started = perf_counter()
    interior = np.vstack((explicit_interior, generated))
    native_protected = protected_node_ids
    if protected_node_ids is not None:
        # The caller names boundary + explicit pins + constraint endpoints.
        # Generated interior rows are inserted before constraints in the PSLG.
        constraint_start = (len(outer) + sum(len(hole) for hole in holes)
                            + len(explicit_interior))
        native_protected = {
            int(row) + (len(generated) if int(row) >= constraint_start else 0): int(node)
            for row, node in protected_node_ids.items()
        }
    triangulation = triangulate_polygon(
        outer,
        holes,
        constraints,
        interior_points=interior,
        backend=settings.backend,
        cancellation_check=cancellation_check,
        protected_node_ids=native_protected,
    )
    triangulation_seconds = perf_counter() - triangulation_started

    optimization_started = perf_counter()
    _check_cancellation(cancellation_check, "native surface triangulation complete")
    if cancellation_check is not None and name == "staggered_chart":
        _check_cancellation(cancellation_check, "native surface quality optimization start")
    initial = _make_candidate(
        triangulation.points,
        triangulation.triangles,
        settings=settings,
        statistics=work_statistics,
    )
    current = _optimize_candidate(
        initial,
        triangulation.segments,
        explicit_interior,
        settings,
        prefer_growth=preserve_protected_cells,
        statistics=work_statistics,
        polish_quality=polish_quality,
        **({'protect_free_rows': True} if protect_generated_seed_disks else {}),
    )
    best = min(
        (initial, current),
        key=lambda value: _candidate_selection_key(
            value, prefer_growth=preserve_protected_cells
        ),
    )
    best_triangulation = triangulation
    attempted_added_points = 0
    attempted_rounds = 0
    point_budget = int(0.5 * len(generated))

    for round_number in (range(1, 3) if allow_refinement else ()):
        if not best.report["poor_element_ids"] or attempted_added_points >= point_budget:
            break
        if cancellation_check is not None:
            _check_cancellation(cancellation_check,
                f"native surface {name} refinement round {round_number} start"
            )
        remaining_budget = point_budget - attempted_added_points
        remaining_rounds = 3 - round_number
        round_budget = max(
            1,
            (remaining_budget + remaining_rounds - 1) // remaining_rounds,
        )
        additions = _refinement_midpoints(
            current,
            triangulation.segments,
            round_budget,
            preserve_protected_cells=preserve_protected_cells,
        )
        if protect_generated_seed_disks:
            additions = _protected_diametral_seed_filter(additions, outer, holes,
                constraints, cancellation_check=cancellation_check)
        if not len(additions):
            break
        protected_nodes = {
            int(node) for edge in triangulation.segments for node in edge
        }
        interior_rows = [
            row for row in range(len(current.points)) if row not in protected_nodes
        ]
        retry_interior = np.vstack((current.points[interior_rows], additions))
        retry_protected = None
        if native_protected is not None:
            from ._row_provenance import retry_input_rows
            retry_protected = retry_input_rows(
                native_protected, triangulation.protected_node_rows,
                len(outer) + sum(len(hole) for hole in holes),
                interior_rows, len(retry_interior), len(constraints))
        retry_started = perf_counter()
        retry_triangulation = triangulate_polygon(
            outer,
            holes,
            constraints,
            interior_points=retry_interior,
            backend=settings.backend,
            cancellation_check=cancellation_check,
            protected_node_ids=retry_protected,
        )
        work_statistics["full_triangulations"] += 1
        triangulation_seconds += perf_counter() - retry_started
        attempted_added_points += len(additions)
        attempted_rounds += 1
        retry = _make_candidate(
            retry_triangulation.points,
            retry_triangulation.triangles,
            added_points=attempted_added_points,
            rounds=attempted_rounds,
            settings=settings,
            statistics=work_statistics,
        )
        retry = _optimize_candidate(
            retry,
            retry_triangulation.segments,
            explicit_interior,
            settings,
            prefer_growth=preserve_protected_cells,
            statistics=work_statistics,
            polish_quality=polish_quality,
            **({'protect_free_rows': True} if protect_generated_seed_disks else {}),
        )
        current = retry
        triangulation = retry_triangulation
        native_protected = retry_protected
        if (
            _candidate_selection_key(
                retry, prefer_growth=preserve_protected_cells
            )
            < _candidate_selection_key(
                best, prefer_growth=preserve_protected_cells
            )
            and retry.score[0] == 0
        ):
            best = retry
            best_triangulation = retry_triangulation
        if cancellation_check is not None:
            _check_cancellation(cancellation_check,
                f"native surface {name} refinement round {round_number} complete"
            )

    if protect_generated_seed_disks:
        # The selected candidate may have smoothed rows or flipped cells.
        # Native refinement must consume that same complete detached state.
        best_triangulation = replace(best_triangulation,
            points=best.points, triangles=best.triangles)
    return {
        "name": name,
        "generated": generated,
        "initial": initial,
        "best": best,
        "triangulation": best_triangulation,
        "attempted_added_points": attempted_added_points,
        "attempted_rounds": attempted_rounds,
        "point_budget": point_budget,
        "target_met": (
            best.report["invalid_element_count"] == 0
            and (
                not best.report["poor_element_ids"]
                if settings.prefer_quality_policy
                else best.report["elements_above_aspect_ratio_5"] == 0
            )
        ),
        "triangulation_seconds": triangulation_seconds,
        "optimization_seconds": perf_counter() - optimization_started,
        "work_statistics": work_statistics,
    }


def _quality_path_key(path: dict[str, Any]) -> tuple[Any, ...]:
    best: _QualityCandidate = path["best"]
    connectivity = tuple(tuple(map(int, row)) for row in best.triangles)
    return (*best.score, connectivity)


def _run_frontal_quality_path(
    baseline: dict[str, Any],
    settings: SurfaceMeshOptions,
    cancellation_check: Callable[[str], None] | None,
    *,
    model_uuid: str | None,
    geometry_revision: int | None,
    metric_to_physical: Callable[[np.ndarray], np.ndarray] | None,
    metric_jacobian: np.ndarray | None,
    automatically_seeded_shared_segments: Mapping[
        tuple[int, int], int | tuple[int, Any, Any]
    ] | None,
    component_seed_registry: Any | None,
    supplemental_metric_field: MetricFieldSpec | None,
    preserve_spatial_refinement: bool = False,
    explicit_points: np.ndarray | None = None,
    coordinate_batch_size: int = 1,
    protect_free_rows: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply native-v2 local insertion to the qualified legacy CDT seed."""

    if settings.target_size is None:
        raise MeshError("frontal_delaunay point placement requires target_size")
    started = perf_counter()
    physical_evaluator = metric_to_physical if preserve_spatial_refinement else None
    from ._physical_mixed_repair import _batch_chart
    early_pair=(settings.recombine and preserve_spatial_refinement
        and settings.native_options.metric_mode == 'isotropic_spatial'
        and _analytic_preview_chart(physical_evaluator) is not None)
    # A canonical mixed repair owns the published-cell growth objective. Other
    # routes retain the existing optional all-T3 native growth queue.
    from types import FunctionType
    from ._material_region_binding import _boundary_callable_pin
    full_builder,full_code=_PHYSICAL_FULL_BUILDER_REF,_PHYSICAL_FULL_BUILDER_CODE
    pairing_builder,pairing_code=_PHYSICAL_PAIRING_BUILDER_REF,_PHYSICAL_PAIRING_BUILDER_CODE
    full_services,pairing_services=_REFERENCE_PHYSICAL_FULL_SERVICES,_REFERENCE_PHYSICAL_PAIRING_SERVICES
    preview_ref,preview_code,preview_pin=_CANONICAL_MIXED_PREVIEW,_CANONICAL_MIXED_PREVIEW_CODE,_CANONICAL_MIXED_PREVIEW_PIN
    qualify_ref,qualify_code,qualify_pin=_CANONICAL_QUALIFIED_RECOMBINATION,_CANONICAL_QUALIFIED_RECOMBINATION_CODE,_CANONICAL_QUALIFIED_RECOMBINATION_PIN
    driver_ref,driver_code,driver_pin=_CANONICAL_FRONTAL_DRIVER,_CANONICAL_FRONTAL_DRIVER_CODE,_CANONICAL_FRONTAL_DRIVER_PIN
    mixed_deferred=False; mixed_chart=None
    if (early_pair and frontal_delaunay_refine is driver_ref and type(driver_ref) is FunctionType
            and driver_ref.__code__ is driver_code and driver_pin is not None and _boundary_callable_pin(driver_ref)==driver_pin
            and cancellation_check is None
            and (automatically_seeded_shared_segments is None or type(automatically_seeded_shared_segments) is dict)
            and _physical_full_quality_services is full_builder and type(full_builder) is FunctionType
            and full_builder.__code__ is full_code and full_builder.__defaults__ is None and full_builder.__kwdefaults__ is None
            and _physical_pairing_services is pairing_builder and type(pairing_builder) is FunctionType
            and pairing_builder.__code__ is pairing_code and pairing_builder.__defaults__ is None and pairing_builder.__kwdefaults__ is None
            and full_services is not None and pairing_services is not None
                and full_builder()==full_services and pairing_builder()==pairing_services
            and _curvilinear_mixed_preview is preview_ref and type(preview_ref) is FunctionType
            and preview_ref.__code__ is preview_code and _boundary_callable_pin(preview_ref)==preview_pin
            and _qualified_recombination is qualify_ref and type(qualify_ref) is FunctionType
            and qualify_ref.__code__ is qualify_code and _boundary_callable_pin(qualify_ref)==qualify_pin):
        from ._physical_mixed_sizing import _eligible_chart
        mixed_chart=_eligible_chart(physical_evaluator)
        mixed_deferred=mixed_chart is not None
    if early_pair:
        carried=baseline.get('_curvilinear_mixed_spent',0)
        if (type(carried) is not int or carried!=0
                or baseline.get('_curvilinear_mixed_preview') is not None):
            raise MeshError('early pair scheduling requires a fresh baseline without carried mixed work')
    if physical_evaluator is not None:
        physical_baseline = _physical_quality_candidate(baseline['best'], settings, physical_evaluator)
        baseline = dict(baseline, best=physical_baseline,
                        target_met=(physical_baseline.report['invalid_element_count'] == 0
                                    and not physical_baseline.report['poor_element_ids']))
    owner_short_edge = False
    if metric_to_physical is not None:
        from ._analytic_metric_chart import AnalyticMetricChart
        owner_short_edge = (isinstance(getattr(metric_to_physical, '__self__', None), AnalyticMetricChart)
                            and getattr(metric_to_physical, '__func__', None) is AnalyticMetricChart.evaluate)
    from ._material_region_binding import _material_native_dispatch_guard
    if (not (_material_native_dispatch_guard is _MATERIAL_NATIVE_DISPATCH_GUARD
            and type(_material_native_dispatch_guard) is FunctionType
            and _material_native_dispatch_guard.__code__ is _MATERIAL_NATIVE_DISPATCH_CODE
            and _material_native_dispatch_guard.__defaults__ is None
            and _material_native_dispatch_guard.__kwdefaults__ is None)):
        raise MeshError('material native dispatch guard changed before invocation')
    _MATERIAL_NATIVE_DISPATCH_GUARD()
    triangulation, report = frontal_delaunay_refine(
        baseline["triangulation"],
        settings.native_options,
        target_size=settings.target_size,
        cancellation_check=cancellation_check,
        model_uuid=model_uuid,
        geometry_revision=geometry_revision,
        metric_to_physical=metric_to_physical,
        metric_jacobian=metric_jacobian,
        automatically_seeded_shared_segments=automatically_seeded_shared_segments,
        component_seed_registry=component_seed_registry,
        supplemental_metric_field=supplemental_metric_field,
        qualified_seed=bool(baseline["target_met"]),
        minimum_angle_target=settings.min_angle,
        short_edge_offcentre=owner_short_edge,
        **({'_physical_growth_limit':None if mixed_deferred else settings.max_element_growth} if owner_short_edge else {}),
    )
    work_statistics = {
        "full_triangulations": 0,
        "quality_evaluations": 0,
        "optimization_noop_short_circuits": 0,
    }
    initial = _make_candidate(
        triangulation.points,
        triangulation.triangles,
        settings=settings,
        statistics=work_statistics,
    )
    optimized = _optimize_candidate(
        initial,
        triangulation.segments,
        np.empty((0, 2), dtype=np.float64) if explicit_points is None else explicit_points,
        settings,
        statistics=work_statistics,
        **({'protect_free_rows': True} if protect_free_rows else {}),
    )
    if physical_evaluator is not None:
        initial = _physical_quality_candidate(initial, settings, physical_evaluator)
        optimized = _physical_quality_candidate(optimized, settings, physical_evaluator)
    best = min(
        (initial, optimized),
        key=lambda candidate: _candidate_selection_key(
            candidate, prefer_growth=False
        ),
    )
    mixed_preview=None; mixed_spent=0; mixed_accepted=False
    if mixed_deferred:
        if not (frontal_delaunay_refine is driver_ref and type(driver_ref) is FunctionType
                and driver_ref.__code__ is driver_code and _boundary_callable_pin(driver_ref)==driver_pin
                and _physical_full_quality_services is full_builder and type(full_builder) is FunctionType
                and full_builder.__code__ is full_code and full_builder.__defaults__ is None and full_builder.__kwdefaults__ is None
                and _physical_pairing_services is pairing_builder and type(pairing_builder) is FunctionType
                and pairing_builder.__code__ is pairing_code and pairing_builder.__defaults__ is None and pairing_builder.__kwdefaults__ is None
                and full_services is not None and pairing_services is not None
                and full_builder()==full_services and pairing_builder()==pairing_services
                and _curvilinear_mixed_preview is preview_ref and type(preview_ref) is FunctionType
                and preview_ref.__code__ is preview_code and _boundary_callable_pin(preview_ref)==preview_pin
                and _qualified_recombination is qualify_ref and type(qualify_ref) is FunctionType
                and qualify_ref.__code__ is qualify_code and _boundary_callable_pin(qualify_ref)==qualify_pin):
            raise MeshError('deferred mixed physical repair changed during native refinement')
        if _eligible_chart(physical_evaluator) is not mixed_chart:
            raise MeshError('deferred mixed physical owner changed during native refinement')
        report=dict(report,physical_growth_deferred_to_mixed=True)
    if early_pair:
        used=report.get('topology_operations',0)
        if type(used) is not int or used<0:
            raise MeshError('early pair preview found invalid topology work receipt')
        remaining_nodes=None
        if mixed_deferred:
            staged=report.get('staged_point_insertions',report.get('insertions',0)+report.get('reserved_node_reuses',0))
            if type(staged) is not int or staged<0 or staged>settings.native_options.max_insertions:
                raise MeshError('mixed physical repair has an invalid consumed insertion receipt')
            remaining_nodes=settings.native_options.max_insertions-staged
        mixed_preview=_curvilinear_mixed_preview(best,triangulation,settings,
            physical_evaluator,explicit_points,cancellation_check,
            topology_remaining=max(0,settings.native_options.max_topology_operations-used),
            insertion_remaining=remaining_nodes)
        mixed_spent=mixed_preview['report'].exchange_work
        new_nodes=mixed_preview.get('sizing_nodes',0)
        if (type(new_nodes) is not int or new_nodes<0
                or remaining_nodes is not None and new_nodes>remaining_nodes):
            raise MeshError('mixed physical repair exceeded its insertion allowance')
        report=dict(report,topology_operations=used+mixed_preview['corner_work'],
            insertions=report.get('insertions',0)+new_nodes,
            early_pair_mixed_preview=dict(accepted=mixed_preview['accepted'],
                exchange_work=mixed_spent,corner=mixed_preview['corner_facts'],mixed_sizing=mixed_preview.get('sizing_facts')))
        if 'staged_point_insertions' in report:
            report['staged_point_insertions']+=new_nodes
        mixed_accepted=mixed_preview['accepted']
    if (not mixed_accepted and preserve_spatial_refinement
            and settings.native_options.metric_mode == "isotropic_spatial"
            and best.report["poor_element_ids"]):
        from ._frontal_transition_quality import repair_frontal_transition
        pinned_rows = _fixed_rows(best.points, np.empty((0, 2), dtype=np.int64),
                                 np.empty((0, 2)) if explicit_points is None else explicit_points)
        previous_best = best
        from ._analytic_metric_chart import AnalyticMetricChart
        owner_transition = (isinstance(getattr(physical_evaluator, '__self__', None), AnalyticMetricChart)
                            and getattr(physical_evaluator, '__func__', None) is AnalyticMetricChart.evaluate)
        best, report = repair_frontal_transition(
            best, triangulation.segments, settings, report, cancellation_check,
            evaluate_coordinates=physical_evaluator,
            coordinate_batch_size=coordinate_batch_size,
            pinned_nodes=pinned_rows,
            allow_partial_progress=owner_transition,
            line_search_admission=owner_transition,
        )
        if pinned_rows and best.points[list(pinned_rows)].tobytes() != previous_best.points[list(pinned_rows)].tobytes():
            # Retain consumed work, but reject an unqualified move of an explicit input.
            best = previous_best
            report = dict(report)
            receipt = dict(report['chart_transition_repair'])
            receipt.update(accepted=False, candidate_adopted=False,
                           quality_satisfied=not best.report['poor_element_ids'] and not best.report['invalid_element_count'],
                           candidate_moved_nodes=[],
                           pinned_input_rejection=True, final_quality=dict(best.report))
            report['chart_transition_repair'] = receipt
    if not mixed_accepted and physical_evaluator is not None:
        remaining=settings.max_recombination_work-mixed_spent
        if remaining>0:
            preview_settings=(settings if mixed_spent==0 else
                replace(settings,max_recombination_work=remaining))
            later=_curvilinear_mixed_preview(best,triangulation,preview_settings,
                physical_evaluator,explicit_points,cancellation_check)
            if later is not None:
                later['report']=replace(later['report'],
                    exchange_work=later['report'].exchange_work+mixed_spent)
                later['settings']=settings; later['settings_key']=repr(settings)
                mixed_spent=later['report'].exchange_work
            mixed_preview=later
        else:
            mixed_preview=None
        mixed_accepted=mixed_preview is not None and mixed_preview['accepted']
    if mixed_accepted:
        points = mixed_preview['points']
        triangles=mixed_preview['triangles']
        best = _physical_quality_candidate(_make_candidate(points, triangles,
            settings=settings), settings, physical_evaluator)
        triangulation = replace(triangulation, points=points,triangles=triangles)
    if physical_evaluator is not None and best.report['poor_element_ids'] and not mixed_accepted:
        from ._physical_t3_refinement import refine_physical_candidate
        from ._analytic_metric_chart import AnalyticMetricChart
        best, triangulation, report = refine_physical_candidate(
            best, triangulation, settings, report, physical_evaluator,
            automatically_seeded_shared_segments, component_seed_registry, cancellation_check,
            allow_physical_flips=(isinstance(getattr(physical_evaluator, '__self__', None), AnalyticMetricChart)
                                  and getattr(physical_evaluator, '__func__', None) is AnalyticMetricChart.evaluate))
    accepted_spatial_refinement = (
        preserve_spatial_refinement
        and settings.native_options.metric_mode == "isotropic_spatial"
        and best.report["invalid_element_count"] == 0
        and (not best.report["poor_element_ids"] or mixed_accepted)
    )
    if not accepted_spatial_refinement and report["shared_segment_splits"] == 0 and _candidate_selection_key(
        best, prefer_growth=False
    ) > _candidate_selection_key(baseline["best"], prefer_growth=False):
        guarded = dict(baseline)
        guarded['_curvilinear_mixed_spent'] = mixed_spent
        guarded["name"] = "frontal_delaunay_quality_guard"
        report = {
            **report,
            "selected_route": "legacy_seed_quality_guard",
            "published_insertions": 0,
            "shared_nodes": [],
        }
        guarded["native_v2"] = report
        guarded["work_statistics"] = {
            key: int(baseline["work_statistics"].get(key, 0))
            + int(work_statistics.get(key, 0))
            for key in set(baseline["work_statistics"]) | set(work_statistics)
        }
        return guarded, report
    target_met = (
        best.report["invalid_element_count"] == 0
        and (
            not best.report["poor_element_ids"]
            if settings.prefer_quality_policy
            else best.report["elements_above_aspect_ratio_5"] == 0
        )
    )
    # Consumed/staged work includes detached proposals that were not retained.
    # Count only retained new chart rows, excluding reused physical identities.
    retained_insertions=max(0,len(best.points)-len(baseline["triangulation"].points)
                            -int(report.get("reserved_node_reuses",0)))
    report = {**report, "published_insertions": retained_insertions}
    return {
        "name": "frontal_delaunay",
        "generated": baseline["generated"],
        "initial": initial,
        "best": best,
        "triangulation": triangulation,
        "attempted_added_points": int(report["insertions"]),
        "attempted_rounds": 0,
        "point_budget": settings.native_options.max_insertions,
        "target_met": target_met or mixed_accepted,
        "_curvilinear_mixed_preview": mixed_preview,
        "_curvilinear_mixed_spent": 0 if mixed_accepted else mixed_spent,
        "triangulation_seconds": baseline["triangulation_seconds"],
        "optimization_seconds": perf_counter() - started,
        "native_v2": report,
        "work_statistics": work_statistics,
    }, report


def _boundary_edge_groups(
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    offset = 0
    outer_edges = tuple(
        (offset + index, offset + (index + 1) % len(outer))
        for index in range(len(outer))
    )
    offset += len(outer)
    hole_edges: list[tuple[int, int]] = []
    for hole in holes:
        hole_edges.extend(
            (offset + index, offset + (index + 1) % len(hole))
            for index in range(len(hole))
        )
        offset += len(hole)
    return outer_edges, tuple(hole_edges)


def _boundary_alignment(
    mesh: MeshCore,
    chart_points: np.ndarray,
    edges: Sequence[tuple[int, int]],
) -> dict[str, float | int]:
    incidence: dict[tuple[int, int], list[tuple[str, np.ndarray]]] = {}
    for row in np.flatnonzero(mesh.triangle_active):
        cell = mesh.triangle_connectivity[row, :3]
        for edge in corner_edges(cell):
            incidence.setdefault(edge, []).append(("triangle", cell))
    for row in np.flatnonzero(mesh.quad_active):
        cell = mesh.quad_connectivity[row, :4]
        for edge in corner_edges(cell):
            incidence.setdefault(edge, []).append(("quad", cell))

    errors: list[float] = []
    quad_edges = 0
    for raw_first, raw_second in edges:
        edge = (min(raw_first, raw_second), max(raw_first, raw_second))
        attached = incidence.get(edge, ())
        if len(attached) != 1 or attached[0][0] != "quad":
            errors.append(90.0)
            continue
        cell = [int(value) for value in attached[0][1][:4]]
        first, second = raw_first, raw_second
        first_index = cell.index(first)
        second_index = cell.index(second)
        if cell[(first_index + 1) % 4] == second:
            first_inner = cell[(first_index - 1) % 4]
            second_inner = cell[(second_index + 1) % 4]
        elif cell[(first_index - 1) % 4] == second:
            first_inner = cell[(first_index + 1) % 4]
            second_inner = cell[(second_index - 1) % 4]
        else:
            errors.append(90.0)
            continue
        tangent = chart_points[second] - chart_points[first]
        tangent_length = float(np.linalg.norm(tangent))
        if tangent_length <= np.finfo(float).eps:
            errors.append(90.0)
            continue
        tangent /= tangent_length
        normal = np.asarray((-tangent[1], tangent[0]), dtype=float)
        local_errors: list[float] = []
        for boundary_node, inner_node in (
            (first, first_inner),
            (second, second_inner),
        ):
            direction = chart_points[inner_node] - chart_points[boundary_node]
            length = float(np.linalg.norm(direction))
            if length <= np.finfo(float).eps:
                local_errors.append(90.0)
                continue
            cosine = float(np.clip(abs((direction / length) @ normal), 0.0, 1.0))
            local_errors.append(degrees(acos(cosine)))
        errors.append(max(local_errors))
        quad_edges += 1
    return {
        "edge_count": len(edges),
        "quad_edge_count": quad_edges,
        "quad_fraction": float(quad_edges / len(edges)) if edges else 1.0,
        "mean_normal_error_degrees": float(np.mean(errors)) if errors else 0.0,
        "maximum_normal_error_degrees": max(errors, default=0.0),
    }


def _published_quality_key(report: dict[str, Any]) -> tuple[Any, ...]:
    violations = int(sum(report["violation_counts"].values()))
    worst = report["worst"]
    return (
        violations,
        float(worst["maximum_aspect_ratio"]),
        -float(worst["minimum_scaled_jacobian"]),
        -float(worst["minimum_angle"]),
        float(worst["maximum_angle"]),
        float(worst["maximum_warpage"]),
    )


def _quality_not_worse(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> bool:
    if baseline["accepted"]:
        return bool(candidate["accepted"])
    candidate_worst = candidate["worst"]
    baseline_worst = baseline["worst"]
    tolerance = 1.0e-12
    return (
        sum(candidate["violation_counts"].values())
        <= sum(baseline["violation_counts"].values())
        and candidate_worst["maximum_aspect_ratio"]
        <= baseline_worst["maximum_aspect_ratio"] * (1.0 + tolerance)
        and candidate_worst["minimum_scaled_jacobian"]
        >= baseline_worst["minimum_scaled_jacobian"] - tolerance
        and candidate_worst["minimum_angle"]
        >= baseline_worst["minimum_angle"] - tolerance
        and candidate_worst["maximum_angle"]
        <= baseline_worst["maximum_angle"] + tolerance
        and candidate_worst["maximum_warpage"]
        <= baseline_worst["maximum_warpage"] + tolerance
    )


def _growth_not_worse(
    candidate: dict[str, Any],
    baseline: dict[str, Any],
) -> bool:
    if not baseline["elements_above_maximum"]:
        return not candidate["elements_above_maximum"]
    return (
        candidate["elements_above_maximum"] <= baseline["elements_above_maximum"]
        and candidate["maximum"] <= baseline["maximum"] * (1.0 + 1.0e-12)
    )


def _active_connectivity_key(mesh: MeshCore) -> tuple[Any, ...]:
    triangles = tuple(
        tuple(map(int, mesh.triangle_connectivity[row, :3]))
        for row in np.flatnonzero(mesh.triangle_active)
    )
    quads = tuple(
        tuple(map(int, mesh.quad_connectivity[row, :4]))
        for row in np.flatnonzero(mesh.quad_active)
    )
    return triangles, quads


def _qualified_recombination(core, protected_edges, settings, cancellation_check,
                            *, physical_growth=False):
    """The existing recombination and qualification operation, without publication."""
    report = recombine_triangles_with_report(
        core,
        protected_edges=protected_edges,
        min_scaled_jacobian=settings.min_scaled_jacobian,
        max_aspect_ratio=settings.max_aspect_ratio,
        min_angle=settings.min_angle,
        max_angle=settings.max_angle,
        max_warpage=settings.max_warpage,
        cancellation_check=cancellation_check,
        max_exchange_work=settings.max_recombination_work,
        **({'_physical_growth_limit': settings.max_element_growth,
            '_use_native': False} if physical_growth else {}),
    )
    assert_valid_mesh(report.mesh)
    quality = _quality_threshold_report(evaluate_quality(report.mesh), settings)
    return report, quality


def _qualified_physical_triangle_retention(points, triangles, report, settings,
                                           evaluate, cancellation_check):
    """Freshly qualify retained T3; recombine=True permits unpaired triangles."""
    before=points.tobytes(),triangles.tobytes()
    settings_entry=repr(settings)
    _check_cancellation(cancellation_check,'physical triangle retention start')
    chart_candidate=_make_candidate(points,triangles,settings=settings)
    xyz=np.asarray(evaluate(points),dtype=float)
    if xyz.shape!=(len(points),3) or not np.isfinite(xyz).all():
        raise MeshError('physical triangle retention requires finite (n, 3) coordinates')
    core=MeshCore(xyz,triangles)
    core_entry=core.node_coordinates.tobytes(),core.triangle_connectivity.tobytes()
    evaluated=evaluate_quality(core,check_validity=False)
    quality=_quality_threshold_report(evaluated,settings)
    growth,poor=_published_growth(core,settings.max_element_growth)
    accepted=(chart_candidate.report['invalid_element_count']==0
        and not evaluated.validity.errors and quality['accepted'] and not poor)
    evidence=dict(retained=bool(accepted),reason='mixed physical quality or growth failed',
        triangle_quality=quality,triangle_growth=float(growth),
        triangle_growth_poor_ids=sorted(poor),triangle_validity_errors=len(evaluated.validity.errors),
        triangle_chart_invalid_count=chart_candidate.report['invalid_element_count'],
        discarded_pair_count=report.pair_count,consumed_exchange_work=report.exchange_work)
    _check_cancellation(cancellation_check,'physical triangle retention complete')
    if (before!=(points.tobytes(),triangles.tobytes()) or settings_entry!=repr(settings)
            or core_entry!=(core.node_coordinates.tobytes(),core.triangle_connectivity.tobytes())):
        raise MeshError('physical triangle retention source rows or policy changed')
    if not accepted:return None,evidence
    pairs=np.empty((0,2),dtype=np.int64);ids=np.empty(0,dtype=np.int64);scores=np.empty(0,dtype=float)
    for values in (pairs,ids,scores):values.setflags(write=False)
    return replace(report,mesh=core,paired_triangle_ids=pairs,created_quad_ids=ids,scores=scores),evidence


def _prepare_recombined_path(
    path: dict[str, Any],
    plane: _Plane,
    outer: np.ndarray,
    holes: Sequence[np.ndarray],
    settings: SurfaceMeshOptions,
    cancellation_check: Callable[[str], None] | None,
    physical_evaluator=None,
    explicit_points=None,
) -> dict[str, Any]:
    best: _QualityCandidate = path["best"]
    triangulation: PlanarTriangulation = path["triangulation"]
    original_best,original_triangulation=best,triangulation
    original_rows=best.points.tobytes(),best.triangles.tobytes(),triangulation.segments.tobytes()
    core = MeshCore(plane.lift(best.points) if physical_evaluator is None
                    else physical_evaluator(best.points), best.triangles)
    started = perf_counter()
    preview = path.get('_curvilinear_mixed_preview')
    reused_preview = preview is not None and preview['accepted']
    if reused_preview:
        chart = getattr(physical_evaluator, '__self__', None)
        if chart is None:
            raise MeshError('curvilinear mixed preview lost its owner evaluator')
        chart._current()
        fixed = _fixed_rows(best.points, triangulation.segments,
            np.empty((0, 2)) if explicit_points is None else explicit_points)
        if (preview['settings'] is not settings or preview['settings_key'] != repr(settings)
                or preview['points_key'] != best.points.tobytes()
                or preview['triangles_key'] != best.triangles.tobytes()
                or preview['segments_key'] != triangulation.segments.tobytes()
                or preview['fixed'] != fixed or preview['fixed_key'] != best.points[list(fixed)].tobytes()
                or preview['mesh_key'] != _mixed_preview_key(preview['report'].mesh)
                or not np.array_equal(core.node_coordinates, preview['report'].mesh.node_coordinates)):
            raise MeshError('curvilinear mixed preview changed before publication')
        report, quality = preview['report'], preview['quality']
        chart._current()
    else:
        spent = path.get('_curvilinear_mixed_spent', 0)
        if spent >= settings.max_recombination_work:
            raise MeshError('curvilinear mixed preview exhausted recombination work')
        remaining_settings = (settings if not spent else replace(settings,
            max_recombination_work=settings.max_recombination_work-spent))
        report, quality = _qualified_recombination(
            core, triangulation.segments, remaining_settings, cancellation_check,
            physical_growth=bool(getattr(getattr(getattr(physical_evaluator,
                '__self__', None), 'region_binding', None), 'requires_curvilinear', False)))
        if spent:
            report = replace(report, exchange_work=report.exchange_work+spent)
    chart = getattr(physical_evaluator, '__self__', None)
    region_binding = getattr(chart, 'region_binding', None)
    if (not reused_preview and physical_evaluator is not None and region_binding is not None
            and region_binding.requires_curvilinear):
        from ._physical_mixed_repair import repair_mixed_coordinates
        fixed = _fixed_rows(best.points, triangulation.segments,
            np.empty((0, 2)) if explicit_points is None else explicit_points)
        points, repaired_report = repair_mixed_coordinates(best.points,
            best.triangles, report, settings, physical_evaluator, fixed,
            cancellation_check=cancellation_check)
        if points is not best.points and not np.array_equal(points, best.points):
            best = _physical_quality_candidate(_make_candidate(points,
                best.triangles, settings=settings), settings, physical_evaluator)
            triangulation = replace(triangulation, points=points)
            path = dict(path, best=best, triangulation=triangulation)
            old = repaired_report.mesh
            physical_core = MeshCore(physical_evaluator(points),
                old.triangle_connectivity, old.quad_connectivity,
                node_ids=old.node_ids, triangle_ids=old.triangle_ids,
                quad_ids=old.quad_ids, node_active=old.node_active,
                triangle_active=old.triangle_active, quad_active=old.quad_active)
            report = replace(repaired_report, mesh=physical_core)
            assert_valid_mesh(report.mesh)
            quality = _quality_threshold_report(evaluate_quality(report.mesh), settings)
        else:
            report = repaired_report
    from ._physical_mixed_repair import _batch_chart
    if not reused_preview and _batch_chart(physical_evaluator,cancellation_check) is not None:
        from ._physical_corner_cavity import repair_corner_cavities
        fixed = _fixed_rows(best.points,triangulation.segments,
            np.empty((0,2)) if explicit_points is None else explicit_points)
        native_report = dict(path.get('native_v2',{}))
        topology_spent = native_report.get('topology_operations',0)
        if type(topology_spent) is not int or topology_spent < 0:
            raise MeshError('corner cavity found an invalid topology work receipt')
        points,corner_report,corner_work,corner_facts = repair_corner_cavities(
            best.points,report,settings,physical_evaluator,fixed,triangulation.segments,
            topology_remaining=max(0,settings.native_options.max_topology_operations-topology_spent),
            cancellation_check=cancellation_check)
        report = corner_report
        if corner_facts['enabled']:
            native_report['topology_operations'] = topology_spent+corner_work
            native_report['physical_corner_cavity'] = corner_facts
            path = dict(path,native_v2=native_report)
        if corner_facts['commits']:
            best = _physical_quality_candidate(_make_candidate(points,
                report.mesh.triangle_connectivity,settings=settings),settings,physical_evaluator)
            triangulation = replace(triangulation,points=points,triangles=report.mesh.triangle_connectivity)
            path = dict(path,best=best,triangulation=triangulation)
            quality = _quality_threshold_report(evaluate_quality(report.mesh),settings)
    published_growth, growth_poor = _published_growth(
        report.mesh, settings.max_element_growth
    )
    from ._analytic_metric_chart import AnalyticMetricChart
    mandatory_physical=(type(chart) is AnalyticMetricChart
        and getattr(physical_evaluator,'__func__',None) is AnalyticMetricChart.evaluate
        and region_binding is not None and region_binding.requires_curvilinear)
    retention=None
    if mandatory_physical and (not quality['accepted'] or growth_poor):
        if original_rows!=(original_best.points.tobytes(),original_best.triangles.tobytes(),original_triangulation.segments.tobytes()):
            raise MeshError('pre-recombination triangle correspondence changed')
        discarded_quality,discarded_growth=quality,float(published_growth)
        retained,retention=_qualified_physical_triangle_retention(original_best.points,
            original_best.triangles,report,settings,physical_evaluator,cancellation_check)
        retention.update(discarded_mixed_quality=discarded_quality,discarded_mixed_growth=discarded_growth)
        if retained is not None:
            report=retained
            best,triangulation=original_best,original_triangulation
            path=dict(path,best=best,triangulation=triangulation)
            quality=retention['triangle_quality']
            published_growth=retention['triangle_growth'];growth_poor=set()
    outer_edges, hole_edges = _boundary_edge_groups(outer, holes)
    published = report.mesh
    if physical_evaluator is not None:
        published = MeshCore(plane.lift(best.points),
            published.triangle_connectivity, published.quad_connectivity,
            node_ids=published.node_ids, triangle_ids=published.triangle_ids,
            quad_ids=published.quad_ids, node_active=published.node_active,
            triangle_active=published.triangle_active, quad_active=published.quad_active)
    return {
        "path": path,
        "core": published,
        "report": report,
        "quality_policy": quality,
        "mandatory_physical_quality": mandatory_physical,
        "physical_admissible": bool(quality["accepted"] and not growth_poor),
        "physical_triangle_retention": retention,
        "outer_alignment": _boundary_alignment(
            published, best.points, outer_edges
        ),
        "hole_alignment": _boundary_alignment(
            published, best.points, hole_edges
        ),
        "max_element_growth": float(best.report["max_element_growth"]),
        "published_growth": {
            "maximum": float(published_growth),
            "elements_above_maximum": len(growth_poor),
        },
        "seconds": perf_counter() - started,
    }


def _recombined_path_key(value: dict[str, Any]) -> tuple[Any, ...]:
    outer = value["outer_alignment"]
    hole = value["hole_alignment"]
    quality = value["quality_policy"]
    collar = value["path"].get("collar")
    collar_layers = (
        int(collar.get("requested_layers", 0))
        if isinstance(collar, dict)
        else 0
    )
    return (
        1 if value.get("mandatory_physical_quality",False) and not value.get("physical_admissible",False) else 0,
        0 if value["quality_eligible"] and value["alignment_qualified"] else 1,
        float(outer["maximum_normal_error_degrees"]),
        float(outer["mean_normal_error_degrees"]),
        -collar_layers,
        int(sum(quality["violation_counts"].values())),
        float(hole["maximum_normal_error_degrees"]),
        float(hole["mean_normal_error_degrees"]),
        *_published_quality_key(quality),
        _active_connectivity_key(value["core"]),
    )


def _alignment_score(value: Mapping[str, Any]) -> tuple[int, float, float]:
    return (
        int(value["edge_count"]) - int(value["quad_edge_count"]),
        float(value["maximum_normal_error_degrees"]),
        float(value["mean_normal_error_degrees"]),
    )


def _collar_alignment_qualified(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any],
) -> bool:
    name = str(candidate["path"]["name"])
    if name == "staggered_chart":
        return True
    candidate_outer = _alignment_score(candidate["outer_alignment"])
    baseline_outer = _alignment_score(baseline["outer_alignment"])
    if name.startswith("outer_boundary_collar"):
        return candidate_outer < baseline_outer
    if name == "outer_hole_collar":
        candidate_hole = _alignment_score(candidate["hole_alignment"])
        baseline_hole = _alignment_score(baseline["hole_alignment"])
        return candidate_outer <= baseline_outer and (
            candidate_outer < baseline_outer or candidate_hole < baseline_hole
        )
    return True


def _next_ids(existing: np.ndarray, count: int) -> np.ndarray:
    used = {int(value) for value in existing}
    candidate = max(used, default=0) + 1
    result: list[int] = []
    while len(result) < count:
        if candidate not in used:
            result.append(candidate)
            used.add(candidate)
        candidate += 1
    return np.asarray(result, dtype=np.int64)


def insert_midside_nodes(
    mesh: MeshCore,
    *,
    projector: Callable[[np.ndarray, int, int], Sequence[float]] | None = None,
) -> MeshCore:
    """Promote every T3/Q4 record to T6/Q8 using one node per shared edge."""

    if mesh.is_quadratic:
        assert_valid_mesh(mesh)
        return mesh
    all_elements: list[tuple[str, int, np.ndarray, bool, int]] = []
    for row, connectivity in enumerate(mesh.triangle_connectivity):
        all_elements.append(("triangle", row, connectivity, bool(mesh.triangle_active[row]), int(mesh.triangle_owner_handles[row])))
    for row, connectivity in enumerate(mesh.quad_connectivity):
        all_elements.append(("quad", row, connectivity, bool(mesh.quad_active[row]), int(mesh.quad_owner_handles[row])))
    edge_data: dict[tuple[int, int], dict[str, Any]] = {}
    for _, _, connectivity, active, owner_handle in all_elements:
        for edge in corner_edges(connectivity):
            data = edge_data.setdefault(edge, {"active": False, "owners": []})
            data["active"] = data["active"] or active
            if active and owner_handle >= 0:
                data["owners"].append(owner_handle)
    ordered_edges = sorted(
        edge_data,
        key=lambda edge: (
            min(int(mesh.node_ids[edge[0]]), int(mesh.node_ids[edge[1]])),
            max(int(mesh.node_ids[edge[0]]), int(mesh.node_ids[edge[1]])),
        ),
    )
    edge_to_row: dict[tuple[int, int], int] = {}
    coordinates: list[np.ndarray] = []
    owner_handles: list[int] = []
    active_nodes: list[bool] = []
    new_ids = _next_ids(mesh.node_ids, len(ordered_edges))
    for offset, edge in enumerate(ordered_edges):
        midpoint = 0.5 * (mesh.node_coordinates[edge[0]] + mesh.node_coordinates[edge[1]])
        if projector is not None:
            midpoint = np.asarray(
                projector(midpoint.copy(), int(mesh.node_ids[edge[0]]), int(mesh.node_ids[edge[1]])),
                dtype=np.float64,
            )
            if midpoint.shape not in ((2,), (3,)) or not np.all(np.isfinite(midpoint)):
                raise MeshError("midside projector must return a finite 2-vector or 3-vector")
            if midpoint.shape == (2,):
                midpoint = np.array((midpoint[0], midpoint[1], 0.0))
        coordinates.append(midpoint)
        data = edge_data[edge]
        owners = data["owners"]
        if owners and all(owner == owners[0] for owner in owners):
            owner_handle = owners[0]
        else:
            first_owner, second_owner = int(mesh.node_owner_handles[edge[0]]), int(mesh.node_owner_handles[edge[1]])
            owner_handle = first_owner if first_owner == second_owner else -1
        owner_handles.append(owner_handle)
        active_nodes.append(bool(data["active"]))
        edge_to_row[edge] = mesh.num_nodes + offset

    triangle_connectivity = np.empty((mesh.num_triangles, 6), dtype=np.int64)
    for row, element in enumerate(mesh.triangle_connectivity):
        triangle_connectivity[row, :3] = element[:3]
        triangle_connectivity[row, 3:] = [edge_to_row[edge] for edge in corner_edges(element)]
    quad_connectivity = np.empty((mesh.num_quads, 8), dtype=np.int64)
    for row, element in enumerate(mesh.quad_connectivity):
        quad_connectivity[row, :4] = element[:4]
        quad_connectivity[row, 4:] = [edge_to_row[edge] for edge in corner_edges(element)]
    appended_coordinates = np.asarray(coordinates, dtype=np.float64).reshape((-1, 3))
    result = MeshCore(
        np.vstack((mesh.node_coordinates, appended_coordinates)),
        triangle_connectivity,
        quad_connectivity,
        node_ids=np.concatenate((mesh.node_ids, new_ids)),
        triangle_ids=mesh.triangle_ids,
        quad_ids=mesh.quad_ids,
        owner_table=mesh.owner_table,
        node_owner_handles=np.concatenate((mesh.node_owner_handles, np.asarray(owner_handles, dtype=np.int32))),
        triangle_owner_handles=mesh.triangle_owner_handles,
        quad_owner_handles=mesh.quad_owner_handles,
        node_active=np.concatenate((mesh.node_active, np.asarray(active_nodes, dtype=bool))),
        triangle_active=mesh.triangle_active,
        quad_active=mesh.quad_active,
    )
    assert_valid_mesh(result)
    return result


to_quadratic = insert_midside_nodes


def _cartesian_rectangle_points(outer, max_points, cancellation_check):
    """Interior station product of four compatible straight rectangular sides.

    Admission uses floating evaluation bounds, not a geometric snapping rule:
    boundary values are never changed. The owner separately certifies straight
    planar geometry. Unsupported station layouts retain the original candidate.
    """
    if type(outer) is not np.ndarray or outer.ndim != 2 or outer.shape[1] != 2:
        return None
    if len(outer) < 4 or not np.isfinite(outer).all():
        return None
    edges = np.roll(outer, -1, axis=0) - outer
    lengths = np.linalg.norm(edges, axis=1)
    if np.any(lengths == 0.):
        return None
    directions = edges / lengths[:, None]
    previous = np.roll(directions, 1, axis=0)
    cross = previous[:, 0]*directions[:, 1] - previous[:, 1]*directions[:, 0]
    bound = 64.*np.finfo(float).eps
    corners = np.flatnonzero(np.abs(cross) > bound)
    if len(corners) != 4:
        return None
    turns = cross[corners]
    if not (np.all(turns > 0.) or np.all(turns < 0.)):
        return None
    ring = np.roll(outer, -int(corners[0]), axis=0)
    indices = (corners - corners[0]) % len(outer)
    vertices = ring[indices]
    axes = np.roll(vertices, -1, axis=0)-vertices
    sizes = np.linalg.norm(axes, axis=1)
    unit = axes/sizes[:, None]
    if (np.any(np.abs(np.sum(unit*np.roll(unit, -1, axis=0), axis=1)) > bound)
            or np.any(np.abs(unit[:2]+unit[2:]) > bound)):
        return None
    parameters = []
    for side in range(4):
        start = int(indices[side])
        end = int(indices[side+1]) if side < 3 else len(ring)
        points = np.vstack((ring[start:end], vertices[(side+1)%4]))
        delta = points-vertices[side]
        t = (delta @ unit[side])/sizes[side]
        transverse = delta[:, 0]*unit[side, 1]-delta[:, 1]*unit[side, 0]
        scale = max(float(np.max(np.abs(outer))), float(sizes[side]), 1.)
        if np.any(np.abs(transverse) > bound*scale) or np.any(np.diff(t) <= 0.):
            return None
        parameters.append(t)
    for first, second in ((0, 2), (1, 3)):
        if (len(parameters[first]) != len(parameters[second]) or
                np.any(np.abs(parameters[first]-(1.-parameters[second][::-1])) > bound)):
            return None
    xs, ys = parameters[0][1:-1], 1.-parameters[3][-2:0:-1]
    if len(xs)*len(ys) > max_points:
        return None
    if not len(xs) or not len(ys):
        # Opposed boundary chains alone define a valid Cartesian point cloud.
        # In a one-interval strip, adding a legacy interior row would defeat
        # the rectangle candidate; native CDT/recombination handles the strip.
        return np.empty((0, 2), dtype=float)
    values = []
    for y in ys:
        if cancellation_check is not None:
            _check_cancellation(cancellation_check, "native Cartesian rectangle row")
        values.extend(vertices[0] + xs[:, None]*axes[0] - y*axes[3])
    return np.asarray(values, dtype=float)


def _cartesian_regularity_better(candidate, baseline):
    """Compare existing quad-angle measures without fitted score weights."""
    new, old = candidate["core"], baseline["core"]
    if not candidate["quality_policy"]["accepted"] or candidate["published_growth"]["elements_above_maximum"]:
        return False
    if not new.num_quads or new.num_quads*old.num_elements < old.num_quads*new.num_elements:
        return False
    new_quality = evaluate_quality(new).quadrilaterals
    old_quality = evaluate_quality(old).quadrilaterals
    def departure(group):
        return max(float(np.max(np.abs(group.minimum_angle-90.))),
                   float(np.max(np.abs(group.maximum_angle-90.)))) if len(group.element_ids) else float("inf")
    return departure(new_quality) < departure(old_quality)


@_stage_scope
def mesh_planar_surface(
    outer: Any,
    holes: Sequence[Any] = (),
    constraints: Sequence[Any] = (),
    *,
    interior_points: Any | None = None,
    recombine: bool = True,
    order: str | int = "linear",
    target_size: float | None = None,
    backend: str | NativeBoundary | None = "auto",
    lattice_alignment: str = "chart",
    native_options: NativeMeshingOptions | Mapping[str, Any] | None = None,
    owner: Any | None = None,
    options: SurfaceMeshOptions | None = None,
    cancellation_check: Callable[[str], None] | None = None,
    diagnostics: dict[str, Any] | None = None,
    _evaluate_boundary_alignment: bool = True,
    _evaluate_hole_alignment: bool = True,
    _refine_boundary_transition: bool = False,
    _metric_model_uuid: str | None = None,
    _metric_geometry_revision: int | None = None,
    _metric_to_physical: Callable[[np.ndarray], np.ndarray] | None = None,
    _coordinate_batch_size: int = 1,
    _metric_jacobian: np.ndarray | None = None,
    _automatically_seeded_shared_segments: Mapping[
        tuple[int, int], int | tuple[int, Any, Any]
    ] | None = None,
    _component_seed_registry: Any | None = None,
    _supplemental_metric_field: MetricFieldSpec | None = None,
    _preserve_spatial_refinement: bool = False,
    _grade_imprint: bool = False,
    _imprint_field=None,
    _boundary_is_seeded: bool = False,
    _polish_quality_candidates: bool = False,
    _protected_node_ids: Mapping[int, int] | None = None,
    _respect_growth_limit: bool = False,
    _cartesian_rectangle_candidate: bool = False,
    _protect_generated_seed_disks: bool = False,
    _mandatory_only_frontal_seed: bool = False,
) -> MeshCore:
    """Build a valid hybrid mesh of a 2D polygon or a planar 3D surface.

    Cancellation phase names are diagnostic. The callback is checked only at
    safe boundaries, so latency is bounded by the current uninterrupted phase.
    ``_respect_growth_limit`` keeps a boundary-collar candidate whose
    recombined cells break ``max_element_growth`` from outranking a baseline
    that meets it.
    """

    if cancellation_check is not None:
        _check_cancellation(cancellation_check, "native surface preprocessing")
    if type(_coordinate_batch_size) is not int or not 1 <= _coordinate_batch_size <= 8:
        raise ValueError("invalid owner coordinate batch size")

    phase_seconds: dict[str, float] = {}
    preparation_started = perf_counter()
    settings = options or SurfaceMeshOptions(
        recombine=recombine,
        order=order,
        target_size=target_size,
        backend=backend,
        lattice_alignment=lattice_alignment,
        native_options=NativeMeshingOptions.coerce(native_options),
    )
    if options is not None and native_options is not None:
        raise MeshError("give native options through options or native_options, not both")
    raw_outer = np.asarray(outer, dtype=np.float64)
    plane = _plane_from_outer(raw_outer)
    dimension = raw_outer.shape[1]
    if dimension == 3 and _metric_to_physical is None:
        _metric_to_physical = lambda points: (
            plane.origin[None, :]
            + np.asarray(points, dtype=np.float64)[:, 0, None] * plane.first[None, :]
            + np.asarray(points, dtype=np.float64)[:, 1, None] * plane.second[None, :]
        )
        _metric_jacobian = np.column_stack((plane.first, plane.second))
    raw_holes = [_as_loop(hole, dimension, f"hole {number}") for number, hole in enumerate(holes)]
    raw_constraints = [np.asarray(segment, dtype=np.float64) for segment in constraints]
    if any(segment.shape != (2, dimension) for segment in raw_constraints):
        raise MeshError(f"each surface constraint must have shape (2, {dimension})")
    raw_interior = np.empty((0, dimension), dtype=float) if interior_points is None else np.asarray(interior_points, dtype=float)
    if raw_interior.ndim == 1 and raw_interior.size == 0:
        raw_interior = np.empty((0, dimension), dtype=float)
    if raw_interior.ndim != 2 or raw_interior.shape[1] != dimension:
        raise MeshError(f"interior_points must have shape (n, {dimension})")
    all_values = [raw_outer, *raw_holes, raw_interior, *(segment for segment in raw_constraints)]
    if dimension == 3:
        scale = max(float(np.ptp(raw_outer, axis=0).max()), 1.0)
        normal = np.cross(plane.first, plane.second)
        for values in all_values:
            if len(values) and np.max(np.abs((values - plane.origin) @ normal)) > scale * 1.0e-10:
                raise MeshError("surface points are not coplanar")
    if type(_mandatory_only_frontal_seed) is not bool:
        raise MeshError("invalid mandatory-only frontal seed option")
    if _mandatory_only_frontal_seed:
        if (not _boundary_is_seeded or _protected_node_ids is None
                or settings.native_options.point_placement != "frontal_delaunay"
                or settings.native_options.metric_mode != "isotropic_spatial"
                or _analytic_preview_chart(_metric_to_physical) is None):
            raise MeshError("mandatory-only frontal seeds require canonical owner input rows")
    planar_outer = plane.project(raw_outer)
    planar_holes = [plane.project(hole) for hole in raw_holes]
    planar_constraints = [plane.project(segment) for segment in raw_constraints]
    planar_interior = plane.project(raw_interior)
    explicit_interior = planar_interior.copy()
    generated = np.empty((0, 2), dtype=np.float64)
    lattice_statistics: dict[str, Any] = {}
    phase_seconds["chart_projection_and_preparation"] = (
        perf_counter() - preparation_started
    )
    if settings.target_size is not None:
        if _protected_node_ids is not None and not _boundary_is_seeded:
            raise MeshError("protected input rows require authoritative preseeded boundaries")
        densification_started = perf_counter()
        if not _boundary_is_seeded:
            planar_outer = _densify_loop(planar_outer, settings.target_size)
            planar_holes = [_densify_loop(hole, settings.target_size) for hole in planar_holes]
            planar_constraints = [_densify_open(segment, settings.target_size)[[0, -1]] for segment in planar_constraints]
        phase_seconds["boundary_densification"] = (
            perf_counter() - densification_started
        )
        target_points_started = perf_counter()
        if _mandatory_only_frontal_seed:
            # Only optional target lattice rows are omitted. Explicit pins,
            # constraint/junction endpoints and shared owner boundaries retain
            # their input positions and IDs; frontal insertion owns free rows.
            lattice_statistics['seed_strategy'] = 'boundary_and_mandatory'
            lattice_statistics['optional_lattice_points'] = 0
        elif settings.native_options.point_placement == "frontal_delaunay":
            frame_origin = planar_outer[0].copy()
            frame_first = planar_outer[1] - frame_origin
            frame_first /= max(float(np.linalg.norm(frame_first)), 1.0e-30)
            frame_second = np.asarray((-frame_first[1], frame_first[0]))
            frame = np.column_stack((frame_first, frame_second))
            local_outer = (planar_outer - frame_origin) @ frame
            local_holes = [(hole - frame_origin) @ frame for hole in planar_holes]
            local_constraints = [
                (segment - frame_origin) @ frame for segment in planar_constraints
            ]
            local_metric = (
                None
                if settings.metric_tensor is None
                else frame.T @ np.asarray(settings.metric_tensor, dtype=float) @ frame
            )
            local_generated = _target_points(
                local_outer,
                local_holes,
                local_constraints,
                settings.target_size,
                "chart",
                local_metric,
                max_lattice_points=settings.max_lattice_points,
                cancellation_check=cancellation_check,
                statistics=lattice_statistics,
            )
            generated = local_generated @ frame.T + frame_origin
        else:
            generated = _target_points(
                planar_outer,
                planar_holes,
                planar_constraints,
                settings.target_size,
                settings.lattice_alignment,
                settings.metric_tensor,
                max_lattice_points=settings.max_lattice_points,
                cancellation_check=cancellation_check,
                statistics=lattice_statistics,
            )
        if _grade_imprint:
            from ._planar_imprint import grade_lattice
            generated = grade_lattice(planar_outer, planar_holes, generated,
                                      settings.target_size, settings.max_lattice_points,
                                      cancellation_check, field=_imprint_field,
                                      lift=_metric_to_physical)
            lattice_statistics["imprint_interior_seeds"] = len(generated)
        if _protect_generated_seed_disks:
            if not _boundary_is_seeded or _protected_node_ids is None:
                raise MeshError('protected free-seed clearance requires authoritative input rows')
            before = len(generated)
            generated = _protected_diametral_seed_filter(generated,
                planar_outer, planar_holes, planar_constraints,
                cancellation_check=cancellation_check)
            lattice_statistics['protected_diametral_removed'] = before-len(generated)
        phase_seconds["target_point_generation"] = (
            perf_counter() - target_points_started
        )
    if cancellation_check is not None:
        _check_cancellation(cancellation_check, "native surface triangulation start")
    else:
        _poll_passive("native surface triangulation start")
    baseline_path = _run_quality_path(
            "staggered_chart",
            planar_outer,
            planar_holes,
            planar_constraints,
            explicit_interior,
            generated,
            settings,
            cancellation_check,
            polish_quality=(_polish_quality_candidates and not _preserve_spatial_refinement and
                            settings.native_options.point_placement == "legacy_lattice"),
            protected_node_ids=_protected_node_ids,
            allow_refinement=not _mandatory_only_frontal_seed,
            **({'protect_generated_seed_disks': True} if _protect_generated_seed_disks else {}),
        )
    candidate_paths = [baseline_path]
    native_v2_report: dict[str, Any] | None = None
    if settings.native_options.point_placement == "frontal_delaunay":
        frontal_path, native_v2_report = _run_frontal_quality_path(
            baseline_path,
            settings,
            cancellation_check,
            model_uuid=_metric_model_uuid,
            geometry_revision=_metric_geometry_revision,
            metric_to_physical=_metric_to_physical,
            metric_jacobian=_metric_jacobian,
            automatically_seeded_shared_segments=_automatically_seeded_shared_segments,
            component_seed_registry=_component_seed_registry,
            supplemental_metric_field=_supplemental_metric_field,
            preserve_spatial_refinement=_preserve_spatial_refinement,
            explicit_points=explicit_interior,
            coordinate_batch_size=_coordinate_batch_size,
            **({'protect_free_rows': True} if _protect_generated_seed_disks else {}),
        )
        candidate_paths = [frontal_path]
    guide_diagnostics: dict[str, Any] = {
        "guide_count": 0,
        "guide_ids": [],
        "accepted_points": 0,
        "skipped_guides": 0,
        "distance_checks": 0,
        "soft_symmetry": True,
    }
    collar_diagnostics: list[dict[str, Any]] = []
    collar_skipped_reason: str | None = None
    candidate_generation_started = perf_counter()
    strict_baseline_complete = (
        settings.native_options.point_placement == "frontal_delaunay"
        or (
            settings.prefer_quality_policy
            and bool(candidate_paths[0]["target_met"])
        )
    )
    if (
        settings.target_size is not None
        and settings.recombine
        and _evaluate_boundary_alignment
        and settings.native_options.point_placement == "legacy_lattice"
        and _protected_node_ids is None
    ):
        collar_preparation_cache: dict[str, Any] = {}
        outer_layer_variants = (3,)
        for requested_layers in outer_layer_variants:
            outer_collar = _collar_candidate(
                planar_outer,
                planar_holes,
                planar_constraints,
                generated,
                settings.target_size,
                include_holes=False,
                max_points=settings.max_lattice_points,
                requested_layers=requested_layers,
                preparation_cache=collar_preparation_cache,
            )
            if outer_collar is None:
                continue
            outer_points, outer_constraints, outer_report = outer_collar
            strategy_name = (
                "outer_boundary_collar"
                if requested_layers == 3
                else f"outer_boundary_collar_{requested_layers}_layer"
            )
            try:
                path = _run_quality_path(
                    strategy_name,
                    planar_outer,
                    planar_holes,
                    (*planar_constraints, *outer_constraints),
                    explicit_interior,
                    outer_points,
                    settings,
                    cancellation_check,
                    allow_refinement=(
                        _refine_boundary_transition
                        or not strict_baseline_complete
                    ),
                    preserve_protected_cells=True,
                    polish_quality=(_polish_quality_candidates and not _preserve_spatial_refinement and
                                    settings.native_options.point_placement == "legacy_lattice"),
                )
            except MeshError as error:
                _preserve_stage_cancellation(error)
                outer_report = {
                    **outer_report,
                    "accepted": False,
                    "fallback_reason": str(error),
                }
                collar_diagnostics.append(outer_report)
            else:
                path["collar"] = outer_report
                candidate_paths.append(path)
                collar_diagnostics.append(outer_report)
        if planar_holes and _evaluate_hole_alignment:
            complete_collar = _collar_candidate(
                planar_outer,
                planar_holes,
                planar_constraints,
                generated,
                settings.target_size,
                include_holes=True,
                max_points=settings.max_lattice_points,
                preparation_cache=collar_preparation_cache,
            )
            if complete_collar is not None:
                complete_points, complete_constraints, complete_report = complete_collar
                try:
                    path = _run_quality_path(
                        "outer_hole_collar",
                        planar_outer,
                        planar_holes,
                        (*planar_constraints, *complete_constraints),
                        explicit_interior,
                        complete_points,
                        settings,
                        cancellation_check,
                        allow_refinement=(
                            _refine_boundary_transition
                            or not strict_baseline_complete
                        ),
                        preserve_protected_cells=True,
                        polish_quality=(_polish_quality_candidates and not _preserve_spatial_refinement and
                                        settings.native_options.point_placement == "legacy_lattice"),
                    )
                except MeshError as error:
                    _preserve_stage_cancellation(error)
                    complete_report = {
                        **complete_report,
                        "accepted": False,
                        "fallback_reason": str(error),
                    }
                    collar_diagnostics.append(complete_report)
                else:
                    path["collar"] = complete_report
                    candidate_paths.append(path)
                    collar_diagnostics.append(complete_report)
    elif settings.target_size is not None and settings.recombine:
        collar_skipped_reason = "whole_mesh_quality_fallback"
    elif (
        settings.target_size is not None
        and settings.native_options.point_placement == "legacy_lattice"
        and not candidate_paths[0]["target_met"]
    ):
        dominant_statistics: dict[str, Any] = {}
        dominant = _target_points(
            planar_outer,
            planar_holes,
            planar_constraints,
            settings.target_size,
            "dominant_boundary",
            settings.metric_tensor,
            max_lattice_points=settings.max_lattice_points,
            cancellation_check=cancellation_check,
            statistics=dominant_statistics,
        )
        dominant_path = _run_quality_path(
            "dominant_edge",
            planar_outer,
            planar_holes,
            planar_constraints,
            explicit_interior,
            dominant,
            settings,
            cancellation_check,
            polish_quality=(_polish_quality_candidates and not _preserve_spatial_refinement and
                            settings.native_options.point_placement == "legacy_lattice"),
            protected_node_ids=_protected_node_ids,
        )
        dominant_path["lattice_statistics"] = dominant_statistics
        candidate_paths.append(dominant_path)
        if not dominant_path["target_met"]:
            guide_points, guide_diagnostics = _edge_guided_points(
                planar_outer,
                planar_holes,
                planar_constraints,
                settings.target_size,
                np.vstack((explicit_interior, dominant)),
                max_points=max(1, int(0.5 * max(len(dominant), 1))),
            )
            combined = np.vstack((dominant, guide_points))
            candidate_paths.append(
                _run_quality_path(
                    "edge_guided_symmetric",
                    planar_outer,
                    planar_holes,
                    planar_constraints,
                    explicit_interior,
                    combined,
                    settings,
                    cancellation_check,
                    polish_quality=(_polish_quality_candidates and not _preserve_spatial_refinement and
                                    settings.native_options.point_placement == "legacy_lattice"),
                    protected_node_ids=_protected_node_ids,
                )
            )
    phase_seconds["alternate_candidate_generation"] = (
        perf_counter() - candidate_generation_started
    )
    published_candidates: list[dict[str, Any]] = []
    selected_published: dict[str, Any] | None = None
    if settings.recombine:
        published_candidates = [
            _prepare_recombined_path(
                path,
                plane,
                planar_outer,
                planar_holes,
                settings,
                cancellation_check,
                physical_evaluator=(_metric_to_physical if _preserve_spatial_refinement else None),
                explicit_points=explicit_interior,
            )
            for path in candidate_paths
        ]
        baseline_policy = published_candidates[0]["quality_policy"]
        baseline_published = published_candidates[0]
        for index, value in enumerate(published_candidates):
            value["alignment_qualified"] = _collar_alignment_qualified(
                value, baseline_published
            )
            value["quality_eligible"] = index == 0 or (
                value["alignment_qualified"]
                and _quality_not_worse(value["quality_policy"], baseline_policy)
                and (
                    not _respect_growth_limit
                    or _growth_not_worse(
                        value["published_growth"],
                        baseline_published["published_growth"],
                    )
                )
            )
        selected_published = min(published_candidates, key=_recombined_path_key)
        selected = selected_published["path"]
        phase_seconds["recombination"] = sum(
            float(value["seconds"]) for value in published_candidates
        )
    else:
        selected = min(candidate_paths, key=_quality_path_key)
    if (_cartesian_rectangle_candidate and selected_published is not None
            and not settings.quadratic and not planar_holes and not planar_constraints
            and not len(explicit_interior) and settings.metric_tensor is None
            and settings.native_options.point_placement == "legacy_lattice"
            and settings.native_options.metric_mode == "legacy"
            and not _preserve_spatial_refinement and _protected_node_ids is None):
        points = _cartesian_rectangle_points(planar_outer, settings.max_lattice_points,
                                             cancellation_check)
        if points is not None:
            # One additional detached candidate. Failures of its actual gates
            # retain the already selected original layout; cancellation escapes.
            cancellation_error = []
            def candidate_cancel(phase):
                if cancellation_check is not None:
                    try:
                        _check_cancellation(cancellation_check, phase)
                    except BaseException as error:
                        cancellation_error.append(error)
                        raise
            try:
                path = _run_quality_path("cartesian_rectangle", planar_outer, (), (),
                    explicit_interior, points, settings, candidate_cancel,
                    allow_refinement=False, preserve_protected_cells=True)
                published = _prepare_recombined_path(path, plane, planar_outer, (),
                    settings, candidate_cancel)
            except MeshError as _stage_error:
                _preserve_stage_cancellation(_stage_error)
                if cancellation_error:
                    raise
                pass
            else:
                candidate_paths.append(path)
                published["alignment_qualified"] = True
                published["quality_eligible"] = _cartesian_regularity_better(published, selected_published)
                published_candidates.append(published)
                phase_seconds["recombination"] += float(published["seconds"])
                if published["quality_eligible"]:
                    selected_published, selected = published, path
    generated = selected["generated"]
    initial_candidate = selected["initial"]
    best = selected["best"]
    triangulation: PlanarTriangulation = selected["triangulation"]
    attempted_added_points = int(selected["attempted_added_points"])
    attempted_rounds = int(selected["attempted_rounds"])
    point_budget = int(selected["point_budget"])
    target_met = bool(selected["target_met"])
    phase_seconds["triangulation_and_strict_qualification"] = sum(
        float(path["triangulation_seconds"]) for path in candidate_paths
    )
    phase_seconds["quality_optimization"] = sum(
        float(path["optimization_seconds"]) for path in candidate_paths
    )
    if cancellation_check is not None:
        _check_cancellation(cancellation_check, "native surface quality candidate selection complete")
    quality_diagnostics = {
        "initial_quality": dict(initial_candidate.report),
        "final_quality": dict(best.report),
        "flips": best.flips,
        "moved_nodes": len(best.moved_nodes),
        "moved_node_rows": list(best.moved_nodes),
        "added_points": best.added_points,
        "rounds": best.rounds,
        "attempted_added_points": attempted_added_points,
        "attempted_rounds": attempted_rounds,
        "initial_generated_points": len(generated),
        "point_budget": point_budget,
        "effective_target_size": (
            None if settings.target_size is None else float(settings.target_size)
        ),
        "target_met": target_met,
        "budget_exhausted": not target_met and attempted_added_points >= point_budget,
        "selected_strategy": str(selected["name"]),
        "candidate_count": len(candidate_paths),
        "work_totals": {
            key: sum(
                int(path.get("work_statistics", {}).get(key, 0))
                for path in candidate_paths
            )
            for key in (
                "full_triangulations",
                "quality_evaluations",
                "optimization_noop_short_circuits",
            )
        },
        "candidates": [
            {
                "strategy": str(path["name"]),
                "generated_points": len(path["generated"]),
                "target_met": bool(path["target_met"]),
                "score": list(path["best"].score),
                "final_quality": dict(path["best"].report),
                "work_statistics": dict(path.get("work_statistics", {})),
            }
            for path in candidate_paths
        ],
        "lattice_statistics": lattice_statistics,
        "edge_guides": guide_diagnostics,
        "boundary_collars": collar_diagnostics,
        "boundary_collar_skip_reason": collar_skipped_reason,
        "complex_geometry": {
            "boundary_segment_count": int(len(planar_outer)),
            "hole_count": int(len(planar_holes)),
            "hole_segment_count": int(sum(len(hole) for hole in planar_holes)),
            "mandatory_segment_count": int(len(planar_constraints)),
            "candidate_budget": 6,
            "candidate_count": int(len(candidate_paths)),
            "declared_junction": bool(settings.declared_junction),
            "alignment_evaluation": (
                "evaluated"
                if settings.recombine and _evaluate_boundary_alignment
                else (
                    "whole_mesh_quality_fallback"
                    if settings.recombine
                    else "not_requested"
                )
            ),
        },
        "published_alignment": (
            None
            if selected_published is None
            else {
                "outer": dict(selected_published["outer_alignment"]),
                "holes": dict(selected_published["hole_alignment"]),
            }
        ),
    }
    if published_candidates:
        for summary, published in zip(
            quality_diagnostics["candidates"], published_candidates
        ):
            summary.update(
                {
                    "quality_eligible": bool(published["quality_eligible"]),
                    "alignment_qualified": bool(
                        published["alignment_qualified"]
                    ),
                    "published_quality": dict(published["quality_policy"]),
                    "outer_alignment": dict(published["outer_alignment"]),
                    "hole_alignment": dict(published["hole_alignment"]),
                    "max_element_growth": float(
                        published["max_element_growth"]
                    ),
                    "published_growth": dict(published["published_growth"]),
                    "mandatory_physical_quality": published.get("mandatory_physical_quality",False),
                    "physical_admissible": published.get("physical_admissible",False),
                    "physical_triangle_retention": published.get("physical_triangle_retention"),
                }
            )
    if cancellation_check is not None:
        _check_cancellation(cancellation_check, "native surface quality optimization complete")
    owner_table = () if owner is None else (owner,)
    owner_handle = -1 if owner is None else 0
    if selected_published is None:
        coordinates = plane.lift(best.points)
        core = MeshCore(
            coordinates,
            best.triangles,
            owner_table=owner_table,
            node_owner_handles=np.full(len(coordinates), owner_handle, dtype=np.int32),
            triangle_owner_handles=np.full(len(best.triangles), owner_handle, dtype=np.int32),
        )
    else:
        published_core: MeshCore = selected_published["core"]
        core = MeshCore(
            published_core.node_coordinates,
            published_core.triangle_connectivity,
            published_core.quad_connectivity,
            node_ids=published_core.node_ids,
            triangle_ids=published_core.triangle_ids,
            quad_ids=published_core.quad_ids,
            owner_table=owner_table,
            node_owner_handles=np.full(published_core.num_nodes, owner_handle, dtype=np.int32),
            triangle_owner_handles=np.full(published_core.num_triangles, owner_handle, dtype=np.int32),
            quad_owner_handles=np.full(published_core.num_quads, owner_handle, dtype=np.int32),
            node_active=published_core.node_active,
            triangle_active=published_core.triangle_active,
            quad_active=published_core.quad_active,
        )
    recombination_diagnostics: dict[str, int | bool] = {
        "candidate_count": 0,
        "rejected_candidate_count": 0,
        "exchange_count": 0,
        "exchange_work": 0,
        "exchange_truncated": False,
        "pair_count": 0,
    }
    if selected_published is not None:
        recombination_report = selected_published["report"]
        recombination_diagnostics = {
            "candidate_count": recombination_report.candidate_count,
            "rejected_candidate_count": (
                recombination_report.rejected_candidate_count
            ),
            "exchange_count": recombination_report.exchange_count,
            "exchange_work": recombination_report.exchange_work,
            "exchange_truncated": recombination_report.exchange_truncated,
            "pair_count": recombination_report.pair_count,
            "physical_triangle_retention": selected_published.get("physical_triangle_retention"),
        }
        if cancellation_check is not None:
            _check_cancellation(cancellation_check, "native surface recombination complete")
    if settings.quadratic:
        promotion_started = perf_counter()
        core = insert_midside_nodes(core)
        phase_seconds["quadratic_promotion"] = perf_counter() - promotion_started
        if cancellation_check is not None:
            _check_cancellation(cancellation_check, "native surface quadratic promotion complete")
    validation_started = perf_counter()
    assert_valid_mesh(core)
    output_origin = None
    output_origin_entry = None
    if _protected_node_ids is not None:
        from ._row_provenance import bind_output_rows
        output_origin = bind_output_rows(
            core, best.points, triangulation,
            set(map(int, _protected_node_ids.values())), plane.lift(best.points))
        output_origin_entry = (output_origin.source_by_row,
                               output_origin.source_to_row)
    quality_core = core
    if _preserve_spatial_refinement and _metric_to_physical is not None:
        parameters = core.node_coordinates[:, :2] if plane.dimension == 2 else plane.project(core.node_coordinates)
        xyz = np.asarray(_metric_to_physical(parameters), dtype=float)
        if xyz.shape != (core.num_nodes, 3) or not np.isfinite(xyz).all():
            raise MeshError("physical publication evaluator requires finite (n, 3) coordinates")
        quality_core = MeshCore(xyz, core.triangle_connectivity, core.quad_connectivity,
            node_ids=core.node_ids, triangle_ids=core.triangle_ids, quad_ids=core.quad_ids,
            node_active=core.node_active, triangle_active=core.triangle_active, quad_active=core.quad_active)
    published_quality=evaluate_quality(quality_core)
    threshold_report = _quality_threshold_report(published_quality, settings)
    if (selected_published is not None and settings.recombine) or quality_core is not core:
        quality_diagnostics["triangulation_quality"] = quality_diagnostics["final_quality"]
        quality_diagnostics["final_quality"] = _published_quality_report(
            quality_core, settings, published_quality, threshold_report
        )
        quality_diagnostics["target_met"] = not quality_diagnostics["final_quality"]["poor_element_ids"]
    if settings.enforce_quality and (not threshold_report["accepted"] or
            (quality_core is not core and quality_diagnostics['final_quality']['poor_element_ids'])):
        counts = ", ".join(
            f"{name}={count}"
            for name, count in threshold_report["violation_counts"].items()
            if count
        )
        poor = threshold_report["poor_element_ids"][:12]
        suffix = "..." if len(threshold_report["poor_element_ids"]) > len(poor) else ""
        raise MeshError(
            "mesh quality policy rejected the generated surface: "
            f"{counts}; poor element IDs {poor}{suffix}. "
            "Refine or partition the face, or relax the explicit quality policy."
        )
    phase_seconds["surface_validation"] = perf_counter() - validation_started
    if diagnostics is not None:
        diagnostics.update(
            {
                "requested_backend": triangulation.requested_backend,
                "selected_backend": triangulation.selected_backend,
                "actual_backend": triangulation.actual_backend,
                "fallback_reason": triangulation.fallback_reason,
                "phase_seconds": phase_seconds,
                "native_diagnostics": dict(triangulation.native_diagnostics),
                "quality_optimization": quality_diagnostics,
                "quality_policy": threshold_report,
                "lattice_alignment": settings.lattice_alignment,
                "metric_tensor": (
                    None
                    if settings.metric_tensor is None
                    else np.asarray(settings.metric_tensor, dtype=float).tolist()
                ),
                "max_lattice_points": settings.max_lattice_points,
                "recombination": recombination_diagnostics,
                **(
                    {"native_v2": native_v2_report}
                    if native_v2_report is not None
                    else {}
                ),
            }
        )
    if cancellation_check is not None:
        _check_cancellation(cancellation_check, "native surface validation complete")
    if output_origin is not None:
        if (getattr(core, "_output_row_provenance", None) is not output_origin
                or (output_origin.source_by_row, output_origin.source_to_row)
                != output_origin_entry):
            raise MeshError("material output origin changed before return")
        output_origin.validate(core)
    return core


surface_mesh = mesh_planar_surface
generate_surface_mesh = mesh_planar_surface


# Complete module initialization precedes every canonical mixed scheduling call.
_REFERENCE_PHYSICAL_PAIRING_SERVICES = _PHYSICAL_PAIRING_BUILDER_REF()
_CANONICAL_MIXED_PREVIEW = _curvilinear_mixed_preview
_CANONICAL_MIXED_PREVIEW_CODE = _curvilinear_mixed_preview.__code__
_CANONICAL_QUALIFIED_RECOMBINATION = _qualified_recombination
_CANONICAL_QUALIFIED_RECOMBINATION_CODE = _qualified_recombination.__code__

from ._material_region_binding import _boundary_callable_pin as _mixed_boundary_pin
_CANONICAL_MIXED_PREVIEW_PIN = _mixed_boundary_pin(_CANONICAL_MIXED_PREVIEW)
_CANONICAL_QUALIFIED_RECOMBINATION_PIN = _mixed_boundary_pin(_CANONICAL_QUALIFIED_RECOMBINATION)

_CANONICAL_FRONTAL_DRIVER = frontal_delaunay_refine
_CANONICAL_FRONTAL_DRIVER_CODE = frontal_delaunay_refine.__code__
_CANONICAL_FRONTAL_DRIVER_PIN = _mixed_boundary_pin(frontal_delaunay_refine)

from ._material_region_binding import _material_native_dispatch_guard as _MATERIAL_NATIVE_DISPATCH_GUARD
_MATERIAL_NATIVE_DISPATCH_CODE = _MATERIAL_NATIVE_DISPATCH_GUARD.__code__
