"""Opt-in native-v2 options, mutable T3 topology and planar front refinement."""

from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction
from hashlib import sha256
import heapq
import json
from math import acos, sqrt, tan, radians
from numbers import Integral, Real
from threading import RLock
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ._coordinate_range import require_coordinate_range
from .errors import MeshError
from ._stage_cancellation import poll_passive
from ._component_reservations import ComponentNodeReservationPool
from ._t3_incidence import T3IncidenceIndex
from ._t3_runtime import TriangleWorkQueue
from .metric import (
    ExperimentalMetricProvider,
    MetricFieldSpec,
    SpatialMetricField,
    _compose_metric_tensors,
    _metric_lengths,
    limit_metric_gradation,
    pullback_metric,
)
from .native_cpp import native_mutable_t3_insert
from .triangulation import PlanarTriangulation, incircle, orient2d

__all__ = [
    "ComponentSeedRegistry",
    "MutableT3Topology",
    "NativeMeshingOptions",
    "frontal_delaunay_refine",
]

_MAXIMUM_METRIC_EDGE_LENGTH = 1.4
# A proposed point closer than this (in units of the local metric target) to a
# vertex of the triangle it refines is a near-duplicate: inserting it can only
# make degenerate triangles. Such a proposal is refused as geometry-limited.
_NEAR_DUPLICATE_METRIC_DISTANCE = 1.0e-3


def _edge(first: int, second: int) -> tuple[int, int]:
    return (first, second) if first < second else (second, first)


from ._t3_correspondence import insertion_correspondence_scope


def _canonical_triangle(values: Sequence[int], points: np.ndarray) -> tuple[int, int, int]:
    triangle = [int(value) for value in values]
    if orient2d(points[triangle[0]], points[triangle[1]], points[triangle[2]]) < 0.0:
        triangle[1], triangle[2] = triangle[2], triangle[1]
    start = min(range(3), key=lambda row: triangle[row])
    return tuple(triangle[start:] + triangle[:start])  # type: ignore[return-value]


def _rotated_to_canonical_start(values: Sequence[int]) -> tuple[int, int, int]:
    """Rotate a triangle row to start at its smallest node id; winding is kept."""
    triangle = [int(value) for value in values]
    start = min(range(3), key=lambda row: triangle[row])
    return tuple(triangle[start:] + triangle[:start])  # type: ignore[return-value]


class _GeometryLimited(MeshError):
    """A deterministic candidate rejection, distinct from an operational failure."""


class _NearDuplicateInsertion(_GeometryLimited):
    """A frontal proposal would join a cavity vertex closer than the near-duplicate distance."""


def _check_near_duplicate(points: np.ndarray, triangles: np.ndarray, tensor: np.ndarray) -> None:
    """Refuse an insertion whose new node is a near-duplicate of a node it would join.

    Runs on the proposed cavity before commit (MutableT3Topology rolls back on
    error), so every vertex the new node joins is checked, not only the corners
    of the triangle that proposed it. Distances use the refining triangle's
    metric, in which the local target length is 1.
    """
    node = len(points) - 1
    rows = triangles[np.any(triangles == node, axis=1)]
    neighbours = np.unique(rows[rows != node])
    deltas = points[neighbours] - points[node]
    if len(deltas) and float(np.min(np.einsum("ij,jk,ik->i", deltas, tensor, deltas))) < (
            _NEAR_DUPLICATE_METRIC_DISTANCE ** 2):
        raise _NearDuplicateInsertion("frontal proposal is a near-duplicate of a cavity vertex")


def _pullback_spatial_metrics(
    physical_tensors, points, jacobian, *, cancellation_check=None,
    cancellation_interval=256,
):
    """Pull back fixed or position-dependent derivatives without a full J cache.

    Constant planar bindings retain their row order and scalar oracle. Internal
    callable bindings receive at most 4096 chart rows at once; they are not a
    serialized/public metric provider interface.
    """
    tensors = np.asarray(physical_tensors, dtype=np.float64)
    if tensors.shape != (len(points), 3, 3):
        raise MeshError("physical spatial metrics must have shape (n, 3, 3)")
    varying = callable(jacobian)
    derivatives = None if varying else np.asarray(jacobian, dtype=np.float64)
    if not varying and derivatives.shape not in ((3, 2), (len(points), 3, 2)):
        raise MeshError("chart derivatives must have shape (3, 2) or (n, 3, 2)")
    result = np.empty((len(tensors), 2, 2), dtype=np.float64)
    batch = None
    batch_start = 0
    for row, tensor in enumerate(tensors):
        if cancellation_check is not None and row % cancellation_interval == 0:
            cancellation_check("native-v2 metric pullback scan")
        if varying:
            if row % 4096 == 0:
                batch_start = row
                stop = min(row + 4096, len(points))
                batch = np.asarray(jacobian(points[row:stop]), dtype=np.float64)
                if batch.shape != (stop - row, 3, 2):
                    raise MeshError("position-dependent chart derivatives must have shape (n, 3, 2)")
            derivative = batch[row - batch_start]
        else:
            derivative = derivatives if derivatives.ndim == 2 else derivatives[row]
        result[row] = pullback_metric(tensor, derivative)
    return result


@dataclass(frozen=True)
class NativeMeshingOptions:
    """Additive native-v2 controls; defaults preserve the legacy byte path."""

    point_placement: str = "legacy_lattice"
    metric_mode: str = "legacy"
    metric_field: MetricFieldSpec | None = None
    experimental_metric_provider: ExperimentalMetricProvider | None = field(
        default=None, repr=False, compare=False
    )
    max_insertions: int = 10_000
    max_topology_operations: int = 1_000_000
    cancellation_interval: int = 256

    def __post_init__(self) -> None:
        if self.point_placement not in {"legacy_lattice", "frontal_delaunay"}:
            raise MeshError("point_placement must be 'legacy_lattice' or 'frontal_delaunay'")
        if self.metric_mode not in {"legacy", "isotropic_spatial"}:
            raise MeshError("metric_mode must be 'legacy' or 'isotropic_spatial'")
        if self.point_placement == "legacy_lattice" and self.metric_mode != "legacy":
            raise MeshError("legacy_lattice cannot carry spatial metric controls")
        if self.metric_mode == "legacy" and (
            self.metric_field is not None or self.experimental_metric_provider is not None
        ):
            raise MeshError("legacy metric mode cannot carry a spatial metric provider")
        if self.metric_field is not None and not isinstance(self.metric_field, MetricFieldSpec):
            if isinstance(self.metric_field, Mapping):
                object.__setattr__(self, "metric_field", MetricFieldSpec.from_dict(self.metric_field))
            else:
                raise MeshError("metric_field must be MetricFieldSpec")
        if self.experimental_metric_provider is not None and not isinstance(
            self.experimental_metric_provider, ExperimentalMetricProvider
        ):
            raise MeshError("runtime metric provider must be ExperimentalMetricProvider")
        if self.metric_field is not None and self.experimental_metric_provider is not None:
            raise MeshError(
                "metric_field and experimental_metric_provider are mutually exclusive"
            )
        for name in ("max_insertions", "max_topology_operations", "cancellation_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or int(value) < 1:
                raise MeshError(f"{name} must be a positive integer")
            object.__setattr__(self, name, int(value))

    @classmethod
    def coerce(cls, value: "NativeMeshingOptions | Mapping[str, Any] | None") -> "NativeMeshingOptions":
        if value is None:
            return cls()
        if isinstance(value, cls):
            return value
        if not isinstance(value, Mapping):
            raise MeshError("native_options must be NativeMeshingOptions or a mapping")
        return cls.from_dict(value)

    def to_dict(self) -> dict[str, Any]:
        if self.experimental_metric_provider is not None:
            raise MeshError("runtime metric providers are not serializable or automation-safe")
        return {
            "schema": "anymesher.native-meshing-options/1",
            "point_placement": self.point_placement,
            "metric_mode": self.metric_mode,
            "metric_field": None if self.metric_field is None else self.metric_field.to_dict(),
            "max_insertions": self.max_insertions,
            "max_topology_operations": self.max_topology_operations,
            "cancellation_interval": self.cancellation_interval,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "NativeMeshingOptions":
        expected = {
            "schema", "point_placement", "metric_mode", "metric_field",
            "max_insertions", "max_topology_operations", "cancellation_interval",
        }
        if set(raw) != expected or raw.get("schema") != "anymesher.native-meshing-options/1":
            raise MeshError("native meshing options contain an unknown field or schema")
        metric = raw["metric_field"]
        return cls(
            point_placement=raw["point_placement"], metric_mode=raw["metric_mode"],
            metric_field=None if metric is None else MetricFieldSpec.from_dict(metric),
            max_insertions=raw["max_insertions"],
            max_topology_operations=raw["max_topology_operations"],
            cancellation_interval=raw["cancellation_interval"],
        )

    @property
    def canonical_digest(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False)
        return sha256(payload.encode("utf-8")).hexdigest()


def _metric_edge_pairs(edges: Any, lengths: Any) -> tuple[tuple[tuple[int, int], float], ...]:
    """Bind evaluated metric lengths to the exact filtered edge rows."""
    edge_rows = np.asarray(edges, dtype=np.int64).reshape((-1, 2))
    length_rows = np.asarray(lengths, dtype=np.float64).reshape((-1,))
    if len(edge_rows) != len(length_rows):
        raise MeshError("splittable edge metric rows are misaligned")
    return tuple(
        ((int(edge[0]), int(edge[1])), float(length))
        for edge, length in zip(edge_rows, length_rows)
    )


class ComponentSeedRegistry:
    """Component-owned deterministic identities for splittable shared seeds."""

    def __init__(
        self,
        first_node_id: int,
        *,
        node_id_allocator: Callable[[], int] | None = None,
        reservation_pool: ComponentNodeReservationPool | None = None,
    ) -> None:
        if reservation_pool is not None and node_id_allocator is not None:
            raise MeshError("component seeds need exactly one node allocator")
        if reservation_pool is not None and not isinstance(reservation_pool, ComponentNodeReservationPool):
            raise MeshError("component seed reservation pool is invalid")
        self._next = int(first_node_id)
        self._values: dict[tuple[int, int, int], int] = {}
        self._reservation_pool = reservation_pool
        self._node_id_allocator = (
            reservation_pool.allocate if reservation_pool is not None else node_id_allocator
        )
        self._resolution_lock = RLock()
        self._resolving = False

    def resolve(self, edge_id: int, numerator: int, denominator: int) -> int:
        return self._resolve_and_publish(
            edge_id, numerator, denominator, lambda node_id: node_id
        )

    def _resolve_and_publish(
        self,
        edge_id: int,
        numerator: int,
        denominator: int,
        publish: Callable[[int], Any],
        *,
        existing_node_id: int | None = None,
    ) -> Any:
        """Publish a prepared split while owning its provisional registration.

        Only this operation's new entry is rolled back. External allocator side
        effects cannot be undone, so callers must finish validation and all
        cancellation checks before entering this synchronous commit section.
        """
        from math import gcd

        if denominator <= 0 or numerator <= 0 or numerator >= denominator:
            raise MeshError("shared-edge split position must be strictly interior")
        # Native binary64 stations can have denominators beyond int64. Reduce
        # their exact rational identities without NumPy integer coercion.
        common = gcd(numerator, denominator)
        key = (int(edge_id), int(numerator // common), int(denominator // common))
        if existing_node_id is not None:
            if (
                isinstance(existing_node_id, (bool, np.bool_))
                or not isinstance(existing_node_id, (int, np.integer))
                or existing_node_id < 1
            ):
                raise MeshError("reserved shared-edge node identity must be a positive integer")
            existing_node_id = int(existing_node_id)
        with self._resolution_lock:
            if self._resolving:
                raise MeshError("component seed resolution is already active")
            existed = key in self._values
            previous_next = self._next
            self._resolving = True
            try:
                if existed and existing_node_id is not None and self._values[key] != existing_node_id:
                    raise MeshError("shared-edge station conflicts with its reserved node identity")
                if not existed:
                    node_id = (
                        existing_node_id
                        if existing_node_id is not None
                        else (
                            self._next
                            if self._node_id_allocator is None
                            else int(self._node_id_allocator())
                        )
                    )
                    if node_id < 1 or node_id in self._values.values():
                        raise MeshError("component seed allocator returned an invalid node identity")
                    self._values[key] = node_id
                    self._next = max(self._next, node_id + 1)
                return publish(self._values[key])
            except BaseException:
                if not existed:
                    self._values.pop(key, None)
                self._next = previous_next
                raise
            finally:
                self._resolving = False

    @property
    def assigned_node_ids(self) -> tuple[int, ...]:
        with self._resolution_lock:
            if self._resolving:
                raise MeshError("component seed resolution is already active")
            return tuple(sorted(self._values.values()))

    def _reserve_unshared_nodes(self, count: int) -> tuple[int, ...]:
        """Reserve staged interior IDs without inventing shared-edge keys.

        Only a detached authored-component stage calls this. A failed stage is
        discarded with its detached reservation pool; the source is untouched.
        """
        if isinstance(count, bool) or not isinstance(count, Integral) or count < 0:
            raise MeshError("staged interior node count must be nonnegative")
        with self._resolution_lock:
            if self._resolving:
                raise MeshError("component seed resolution is already active")
            result = []
            for _ in range(int(count)):
                node_id = (self._next if self._node_id_allocator is None
                           else int(self._node_id_allocator()))
                if node_id < self._next or node_id in self._values.values() or node_id in result:
                    raise MeshError("staged interior node allocator returned a reused identity")
                result.append(node_id)
                self._next = node_id + 1
            return tuple(result)

    @property
    def reservation_pool(self) -> ComponentNodeReservationPool | None:
        return self._reservation_pool

    def committed_snapshot(self):
        """Capture deterministic station assignments before detached work."""
        with self._resolution_lock:
            if self._resolving:
                raise MeshError("component seed resolution is already active")
            return self._next, tuple(sorted(self._values.items()))

    def fork_detached(
        self, first_node_id: int, *,
        reservation_pool: ComponentNodeReservationPool | None = None,
    ) -> "ComponentSeedRegistry":
        """Copy committed station identities without sharing allocator effects.

        Used by an inactive authored-component staging path. The caller must
        choose an ID above every already published or reserved mesh node.
        Deferred cylindrical work has additional mutable state and is refused.
        """
        from copy import deepcopy

        with self._resolution_lock:
            if self._resolving:
                raise MeshError("component seed resolution is already active")
            if self._node_id_allocator is not None and self._reservation_pool is None:
                raise MeshError("external seed reservations need an atomic allocator snapshot")
            if self._reservation_pool is not None and (
                reservation_pool is None or reservation_pool.origin is not self._reservation_pool
            ):
                raise MeshError("detached seeds need the matching reservation fork")
            if self._reservation_pool is None and reservation_pool is not None:
                raise MeshError("detached seeds cannot acquire an unrelated reservation pool")
            if getattr(self, "_deferred_cylindrical_components", None):
                raise MeshError("deferred cylindrical components cannot be staged")
            supported = {"_next", "_values", "_node_id_allocator", "_reservation_pool", "_resolution_lock",
                         "_resolving", "_deferred_cylindrical_components",
                         "_material_region_representatives",
                         "_material_region_quality_settings",
                         "_published_triangle_incidence"}
            if set(vars(self)) - supported:
                raise MeshError("component seed state has no detached staging contract")
            if isinstance(first_node_id, bool) or not isinstance(first_node_id, Integral):
                raise MeshError("detached seed start must be an integer")
            first = int(first_node_id)
            if first <= max((self._next - 1, *self._values.values()), default=0):
                raise MeshError("detached seed start overlaps committed identities")
            fork = ComponentSeedRegistry(first, reservation_pool=reservation_pool)
            fork._values = dict(self._values)
            for name in ("_material_region_representatives",
                         "_material_region_quality_settings",
                         "_published_triangle_incidence"):
                if hasattr(self, name):
                    setattr(fork, name, deepcopy(getattr(self, name)))
            return fork


class MutableT3Topology:
    """Atomic deterministic mutable T3 state used by the frontal queue."""

    def __init__(
        self,
        points: Any,
        triangles: Any,
        protected_edges: Any = (),
        *,
        node_owners: Any | None = None,
        triangle_owners: Any | None = None,
        splittable_edges: Mapping[
            tuple[int, int], int | tuple[int, Any, Any]
        ] | None = None,
        seed_registry: ComponentSeedRegistry | None = None,
        normalize_winding: bool = False,
    ) -> None:
        if type(normalize_winding) is not bool:
            raise MeshError("normalize_winding must be a bool")
        self._points = np.ascontiguousarray(points, dtype=np.float64).copy()
        self._triangles = np.ascontiguousarray(triangles, dtype=np.int64).reshape((-1, 3)).copy()
        self._protected_edges = set(_edge(int(a), int(b)) for a, b in np.asarray(protected_edges, dtype=np.int64).reshape((-1, 2)))
        self._seed_registry = seed_registry
        self._splittable_intervals: dict[
            tuple[int, int], tuple[int, Fraction, Fraction]
        ] = {}
        for edge, raw_interval in dict(splittable_edges or {}).items():
            if isinstance(raw_interval, Integral) and not isinstance(raw_interval, bool):
                edge_id, lower, upper = int(raw_interval), Fraction(0), Fraction(1)
            else:
                try:
                    edge_id, raw_lower, raw_upper = raw_interval  # type: ignore[misc]
                except (TypeError, ValueError) as error:
                    raise MeshError("splittable edge metadata is invalid") from error
                edge_id = int(edge_id)
                lower, upper = Fraction(raw_lower), Fraction(raw_upper)
            if (
                edge_id < 1 or lower == upper
                or not Fraction(0) <= lower <= Fraction(1)
                or not Fraction(0) <= upper <= Fraction(1)
            ):
                raise MeshError("splittable edge interval is invalid")
            if edge[0] > edge[1]:
                lower, upper = upper, lower
            self._splittable_intervals[_edge(*edge)] = (edge_id, lower, upper)
        if self._protected_edges.intersection(self._splittable_intervals):
            raise MeshError("a mutable T3 edge cannot be both protected and splittable")
        self.node_owners = np.full(len(self._points), -1, dtype=np.int64) if node_owners is None else np.ascontiguousarray(node_owners, dtype=np.int64).copy()
        self.triangle_owners = np.full(len(self._triangles), -1, dtype=np.int64) if triangle_owners is None else np.ascontiguousarray(triangle_owners, dtype=np.int64).copy()
        self.epoch = 0
        self.free_triangle_ids: list[int] = []
        self.quality_cache: dict[tuple[int, int, int], tuple[float, ...]] = {}
        self._shared_node_ids: dict[int, tuple[int, int, Fraction]] = {}
        self.validate()
        # The native insertion protocol canonicalizes retained cells as well
        # as new ones. Normalize our owned copy before exact correspondence
        # and incidence snapshots, retaining row order and each row's owner.
        # By default only the start vertex is canonicalized: the winding is the
        # caller's input and is never repaired, so an inverted row stays
        # inverted for every consumer that refuses inverted cells. A trusted
        # caller that owns reversed rows opts in to the winding repair.
        canonicalize = ((lambda row: _canonical_triangle(row, self._points)) if normalize_winding
                        else _rotated_to_canonical_start)
        self._triangles = np.asarray([
            canonicalize(row) for row in self._triangles
        ], dtype=np.int64).reshape((-1, 3))
        self._topology_index = T3IncidenceIndex(self._triangles)

    @property
    def protected_edges(self) -> frozenset[tuple[int, int]]:
        return frozenset(self._protected_edges)

    @property
    def splittable_edges(self) -> tuple[tuple[int, int], ...]:
        return tuple(sorted(self._splittable_intervals))

    @property
    def constraint_edges(self) -> np.ndarray:
        return np.asarray(
            sorted(self._protected_edges | set(self._splittable_intervals)),
            dtype=np.int64,
        ).reshape((-1, 2))

    @property
    def shared_node_ids(self) -> Mapping[int, tuple[int, int, Fraction]]:
        return dict(self._shared_node_ids)

    @property
    def points(self) -> np.ndarray:
        result = self._points.copy()
        result.setflags(write=False)
        return result

    @property
    def triangles(self) -> np.ndarray:
        result = self._triangles.copy()
        result.setflags(write=False)
        return result

    def _incidence(
        self,
        triangles: np.ndarray | None = None,
        cancellation_check: Callable[[str], None] | None = None,
    ) -> dict[tuple[int, int], list[int]]:
        rows = self._triangles if triangles is None else triangles
        result: dict[tuple[int, int], list[int]] = {}
        for row, triangle in enumerate(rows):
            if cancellation_check is not None and row % 4096 == 0:
                cancellation_check("native-v2 incidence scan")
            for index in range(3):
                result.setdefault(_edge(int(triangle[index]), int(triangle[(index + 1) % 3])), []).append(row)
        return result

    def validate(self) -> None:
        if self._points.ndim != 2 or self._points.shape[1] != 2 or not np.all(np.isfinite(self._points)):
            raise MeshError("mutable T3 points must be finite 2D rows")
        if self._triangles.ndim != 2 or self._triangles.shape[1] != 3:
            raise MeshError("mutable T3 connectivity must contain triangle rows")
        if len(self.node_owners) != len(self._points) or len(self.triangle_owners) != len(self._triangles):
            raise MeshError("mutable T3 owner arrays do not match topology")
        if np.any(self._triangles < 0) or np.any(self._triangles >= len(self._points)):
            raise MeshError("mutable T3 connectivity is out of range")
        canonical = [_canonical_triangle(row, self._points) for row in self._triangles]
        if len(canonical) != len(set(canonical)):
            raise MeshError("mutable T3 topology contains duplicate triangles")
        if any(orient2d(self._points[a], self._points[b], self._points[c]) <= 0.0 for a, b, c in canonical):
            raise MeshError("mutable T3 topology contains a non-positive triangle")
        incidence = self._incidence()
        if any(len(rows) > 2 for rows in incidence.values()):
            raise MeshError("mutable T3 topology contains a non-manifold edge")
        missing = sorted(self.protected_edges.difference(incidence))
        if missing:
            raise MeshError(f"mutable T3 topology lost protected edges: {missing[:3]}")
        missing_splittable = sorted(set(self._splittable_intervals).difference(incidence))
        if missing_splittable:
            raise MeshError(
                f"mutable T3 topology lost splittable edges: {missing_splittable[:3]}"
            )

    def locate(
        self,
        point: Sequence[float],
        *,
        cancellation_check: Callable[[str], None] | None = None,
        cancellation_interval: int = 4096,
    ) -> int | None:
        value = np.asarray(point, dtype=np.float64)
        for row, triangle in enumerate(self._triangles):
            if cancellation_check is not None and row % cancellation_interval == 0:
                cancellation_check("native-v2 fallback location scan")
            record = self._topology_index.geometry(self._points, triangle)
            coordinates = record.coordinates
            signs = [orient2d(coordinates[index], coordinates[(index + 1) % 3], value) for index in range(3)]
            if min(signs) >= -record.location_tolerance:
                return row
        return None

    def _admit_candidate(self, candidate, cancellation_check, preserve_splittable):
        """Refuse duplicates and points on a constraint; return the constraints and tolerance."""
        require_coordinate_range(self._points)
        require_coordinate_range(candidate)
        nonremovable = (frozenset(self._protected_edges | set(self._splittable_intervals))
                        if preserve_splittable else self.protected_edges)
        scale = max(float(np.ptp(self._points, axis=0).max()), 1.0)
        tolerance = 64.0 * np.finfo(float).eps * scale
        if np.min(np.linalg.norm(self._points - candidate, axis=1)) <= tolerance:
            raise _GeometryLimited("frontal candidate duplicates an existing point")
        for edge_number, (first, second) in enumerate(nonremovable):
            if cancellation_check is not None and edge_number % 4096 == 0:
                cancellation_check("native-v2 protected-edge scan")
            edge_vector = self._points[second] - self._points[first]
            cross = abs(float(edge_vector[0] * (candidate[1] - self._points[first, 1]) - edge_vector[1] * (candidate[0] - self._points[first, 0])))
            if cross <= tolerance * max(float(np.linalg.norm(edge_vector)), 1.0) and np.all(candidate >= np.minimum(self._points[first], self._points[second]) - tolerance) and np.all(candidate <= np.maximum(self._points[first], self._points[second]) + tolerance):
                raise _GeometryLimited(
                    "frontal candidate lies on a registered constraint" if preserve_splittable else
                    "frontal candidate encroaches an unsplittable protected edge")
        return nonremovable, tolerance

    def _python_insert_with_owners(
        self,
        candidate: np.ndarray,
        *,
        owner: int = -1,
        cancellation_check: Callable[[str], None] | None = None,
        preserve_splittable: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        if type(preserve_splittable) is not bool:
            raise MeshError('invalid constraint-preserving insertion option')
        nonremovable, tolerance = self._admit_candidate(
            candidate, cancellation_check, preserve_splittable)
        bad_triangles = []
        for row, triangle in enumerate(self._triangles):
            if cancellation_check is not None and row % 4096 == 0:
                cancellation_check("native-v2 cavity scan")
            a, b, c = (self._points[int(value)] for value in triangle)
            if incircle(a, b, c, candidate) > tolerance * tolerance:
                bad_triangles.append(row)
        seed = None
        for bad_number, row in enumerate(bad_triangles):
            if cancellation_check is not None and bad_number % 4096 == 0:
                cancellation_check("native-v2 cavity seed scan")
            if min(
                orient2d(
                    self._points[int(self._triangles[row, index])],
                    self._points[int(self._triangles[row, (index + 1) % 3])],
                    candidate,
                )
                for index in range(3)
            ) >= -tolerance:
                seed = row
                break
        if seed is None:
            located = self.locate(
                candidate, cancellation_check=cancellation_check
            )
            if located is None:
                raise _GeometryLimited("frontal candidate lies outside the mutable triangulation")
            cavity = [located]
        else:
            bad_set: set[int] = set()
            for bad_number, row in enumerate(bad_triangles):
                if cancellation_check is not None and bad_number % 4096 == 0:
                    cancellation_check("native-v2 cavity adjacency scan")
                bad_set.add(row)
            selected = {seed}
            frontier = [seed]
            for frontier_number, row in enumerate(frontier):
                if cancellation_check is not None and frontier_number % 4096 == 0:
                    cancellation_check("native-v2 cavity component scan")
                triangle = self._triangles[row]
                adjacent = {
                    other
                    for index in range(3)
                    for other in self._topology_index.attached(
                        _edge(int(triangle[index]), int(triangle[(index + 1) % 3]))
                    )
                    if other in bad_set
                }
                for other in sorted(adjacent.difference(selected)):
                    selected.add(other)
                    frontier.append(other)
            cavity = sorted(selected)
        counts: dict[tuple[int, int], int] = {}
        edge_owners: dict[tuple[int, int], list[int]] = {}
        for row in cavity:
            triangle = self._triangles[row]
            for index in range(3):
                edge = _edge(int(triangle[index]), int(triangle[(index + 1) % 3]))
                counts[edge] = counts.get(edge, 0) + 1
                edge_owners.setdefault(edge, []).append(int(self.triangle_owners[row]))
        if any(count == 2 and edge in nonremovable for edge, count in counts.items()):
            raise _GeometryLimited(
                "frontal cavity would remove a registered constraint" if preserve_splittable else
                "frontal cavity would remove an unsplittable protected edge")
        boundary = sorted(edge for edge, count in counts.items() if count == 1)
        new_id = len(self._points)
        extended = np.vstack((self._points, candidate))
        cavity_set = set(cavity)
        retained = [
            (tuple(map(int, triangle)), int(self.triangle_owners[row]))
            for row, triangle in enumerate(self._triangles)
            if row not in cavity_set
        ]
        retained.extend(
            (
                _canonical_triangle((a, b, new_id), extended),
                int(owner) if int(owner) != -1 else edge_owners[(a, b)][0],
            )
            for a, b in boundary
        )
        ordered = sorted(retained, key=lambda item: item[0])
        result = np.asarray([row for row, _ in ordered], dtype=np.int64).reshape((-1, 3))
        owners = np.asarray([value for _, value in ordered], dtype=np.int64)
        return result, owners, {"removed_triangles": len(cavity), "added_triangles": len(boundary), "native": False}

    def _python_insert(
        self, candidate: np.ndarray
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Return the established two-value Python insertion oracle contract."""

        triangles, _owners, report = self._python_insert_with_owners(candidate)
        return triangles, report

    def _native_insert_owners(
        self,
        triangles: np.ndarray,
        *,
        inserted_node: int,
        owner: int,
    ) -> np.ndarray:
        retained_owners = {
            tuple(map(int, triangle)): int(self.triangle_owners[row])
            for row, triangle in enumerate(self._triangles)
        }
        result_identities = {tuple(map(int, triangle)) for triangle in triangles}
        edge_owners: dict[tuple[int, int], list[int]] = {}
        for row, triangle in enumerate(self._triangles):
            if tuple(map(int, triangle)) in result_identities:
                continue
            triangle_owner = int(self.triangle_owners[row])
            for index in range(3):
                edge = _edge(
                    int(triangle[index]), int(triangle[(index + 1) % 3])
                )
                edge_owners.setdefault(edge, []).append(triangle_owner)
        values: list[int] = []
        for triangle in triangles:
            identity = tuple(map(int, triangle))
            retained = retained_owners.get(identity)
            if retained is not None:
                values.append(retained)
                continue
            if inserted_node not in identity:
                raise MeshError("compiled mutable T3 insertion returned an unknown cell")
            opposite = [value for value in identity if value != inserted_node]
            sources = edge_owners.get(_edge(opposite[0], opposite[1]))
            if not sources:
                raise MeshError(
                    "compiled mutable T3 insertion returned an ownerless cavity cell"
                )
            values.append(int(owner) if int(owner) != -1 else sources[0])
        return np.asarray(values, dtype=np.int64)

    @insertion_correspondence_scope
    def insert_point(
        self,
        point: Sequence[float],
        *,
        owner: int = -1,
        cancellation_check: Callable[[str], None] | None = None,
        preserve_splittable: bool = False,
        _validate_candidate=None,
        _near_duplicate_metric: np.ndarray | None = None,
        _cavity_metric: np.ndarray | None = None,
    ) -> dict[str, Any]:
        if type(preserve_splittable) is not bool:
            raise MeshError('invalid constraint-preserving insertion option')
        candidate = np.asarray(point, dtype=np.float64)
        if candidate.shape != (2,) or not np.all(np.isfinite(candidate)):
            raise MeshError("frontal insertion point must be one finite 2D coordinate")
        if cancellation_check is not None:
            cancellation_check("native-v2 mutable insertion start")
            # Preserve the established cavity-scan cancellation boundary even
            # when the compiled insertion kernel replaces the Python oracle.
            cancellation_check("native-v2 cavity adjacency scan")
        metric_cavity = None
        if _cavity_metric is not None:
            from ._metric_cavity import metric_insertion
            # Registered splittable sides are always kept: only split_segment moves them.
            barrier, _tolerance = self._admit_candidate(candidate, cancellation_check, True)
            metric_cavity = metric_insertion(
                self, candidate, _cavity_metric, owner=owner, barrier=barrier,
                canonical=_canonical_triangle, limited=_GeometryLimited, poll=cancellation_check)
        native = None if metric_cavity is not None else native_mutable_t3_insert(
                self._points,
                self._triangles,
                (self.constraint_edges if preserve_splittable else
                 np.asarray(sorted(self.protected_edges), dtype=np.int64).reshape((-1, 2))),
                candidate,
                *((self._topology_index._native_state,)
                  if self._topology_index._native_state is not None else ()),
                **({"cancellation_check": cancellation_check}
                   if cancellation_check is not None else {}),
            )
        if metric_cavity is not None:
            new_triangles, reference_owners, report = metric_cavity
        elif native is None:
            new_triangles, reference_owners, report = self._python_insert_with_owners(
                candidate, owner=owner, cancellation_check=cancellation_check,
                **({'preserve_splittable': True} if preserve_splittable else {}),
            )
        else:
            new_triangles, report = native
            from ._t3_insertion_result import insertion_owners

            reference_owners = insertion_owners(
                self._triangles, new_triangles, self.triangle_owners,
                self._topology_index,
                inserted_node=len(self._points),
                owner=owner,
                cancellation_check=cancellation_check,
            )
        if cancellation_check is not None:
            cancellation_check("native-v2 mutable insertion commit")
        old_points = self._points
        old_triangles = self._triangles
        old_node_owners = self.node_owners
        old_triangle_owners = self.triangle_owners
        old_index = self._topology_index
        try:
            self._points = np.vstack((self._points, candidate))
            self._triangles = np.ascontiguousarray(new_triangles, dtype=np.int64)
            self.node_owners = np.append(self.node_owners, int(owner))
            self.triangle_owners = reference_owners
            from ._t3_insertion_transaction import validate_insertion_transaction

            if _near_duplicate_metric is not None:
                # Read-only check of the proposed cavity; no snapshot needed.
                _check_near_duplicate(self._points, self._triangles, _near_duplicate_metric)
            candidate_stamp = None
            if _validate_candidate is not None:
                candidate_stamp = (self._points.shape,self._points.dtype.str,self._points.tobytes(),
                    self._triangles.shape,self._triangles.dtype.str,self._triangles.tobytes())
                _validate_candidate(self._points, self._triangles)
            validate_insertion_transaction(
                self._points, self._triangles, self.node_owners,
                self.triangle_owners, old_points, old_triangles,
                old_node_owners, old_triangle_owners, old_index,
                self._protected_edges, self._splittable_intervals, report,
                owner=owner, orientation_oracle=orient2d,
                cancellation_check=cancellation_check,
            )
            self._topology_index = old_index.updated(
                self._triangles, cancellation_check=cancellation_check
            )
            from ._t3_local_validation import bind_qualified_commit

            if candidate_stamp is not None and candidate_stamp != (
                    self._points.shape,self._points.dtype.str,self._points.tobytes(),
                    self._triangles.shape,self._triangles.dtype.str,self._triangles.tobytes()):
                raise MeshError('insertion candidate changed after physical validation')
            bind_qualified_commit(self)
        except BaseException:
            self._points, self._triangles = old_points, old_triangles
            self.node_owners, self.triangle_owners = old_node_owners, old_triangle_owners
            self._topology_index = old_index
            raise
        self.epoch += 1
        self.quality_cache.clear()
        return {**report, "epoch": self.epoch, "point_id": len(self._points) - 1}

    def split_segment(
        self,
        edge: tuple[int, int],
        *,
        owner: int = -1,
        cancellation_check: Callable[[str], None] | None = None,
        _split_proposal: Callable[
            [int, Fraction, Fraction], tuple[Fraction, Any, int | None] | None
        ] | None = None,
        _validate_candidate=None,
    ) -> dict[str, Any]:
        """Split one registry-authorized automatically seeded shared edge."""

        target = _edge(*edge)
        if target in self._protected_edges:
            raise MeshError("protected or mandatory segments are unsplittable")
        interval = self._splittable_intervals.get(target)
        if interval is None or self._seed_registry is None:
            raise MeshError("segment is not an automatically seeded shared edge")
        if cancellation_check is not None:
            cancellation_check("native-v2 incidence scan")
        attached = self._topology_index.attached(target)
        if not attached or len(attached) > 2:
            raise MeshError("shared segment has invalid mutable incidence")
        if cancellation_check is not None:
            cancellation_check("native-v2 shared segment split start")
        edge_id, lower, upper = interval
        existing_node_id = None
        if _split_proposal is None:
            station = (lower + upper) / 2
            candidate = 0.5 * (self._points[target[0]] + self._points[target[1]])
        else:
            # The component owns native-t orientation and reserved identities.
            # A refusal must not silently allocate an ordinary midpoint.
            proposal = _split_proposal(edge_id, lower, upper)
            if proposal is None:
                raise _GeometryLimited("reserved shared-edge split is unavailable")
            if not isinstance(proposal, tuple) or len(proposal) != 3:
                raise MeshError("reserved shared-edge split proposal is malformed")
            station, raw_point, existing_node_id = proposal
            if not isinstance(station, Fraction) or not min(lower, upper) < station < max(lower, upper):
                raise MeshError("reserved shared-edge station must be an exact interior fraction")
            if existing_node_id is not None and (
                isinstance(existing_node_id, (bool, np.bool_))
                or not isinstance(existing_node_id, (int, np.integer))
                or existing_node_id < 1
            ):
                raise MeshError("reserved shared-edge node identity must be a positive integer")
            candidate = np.array(raw_point, dtype=np.float64, copy=True)
            if candidate.shape != (2,) or not np.all(np.isfinite(candidate)):
                raise MeshError("reserved shared-edge point must be a finite chart pair")
            first, last = self._points[list(target)]
            if (
                orient2d(first, last, candidate) != 0.0
                or not np.all(candidate >= np.minimum(first, last))
                or not np.all(candidate <= np.maximum(first, last))
                or np.array_equal(candidate, first)
                or np.array_equal(candidate, last)
            ):
                raise MeshError("reserved shared-edge point must lie strictly on the segment")
        new_id = len(self._points)
        extended = np.vstack((self._points, candidate))
        retained_rows: list[tuple[int, int, int]] = []
        retained_owners: list[int] = []
        attached_set = set(attached)
        for row_id, triangle in enumerate(self._triangles):
            if cancellation_check is not None and row_id % 4096 == 0:
                cancellation_check("native-v2 shared segment reconstruction")
            if row_id not in attached_set:
                retained_rows.append(tuple(map(int, triangle)))
                retained_owners.append(int(self.triangle_owners[row_id]))
                continue
            opposite = next(int(node) for node in triangle if int(node) not in target)
            for values in (
                (target[0], new_id, opposite),
                (new_id, target[1], opposite),
            ):
                retained_rows.append(_canonical_triangle(values, extended))
                retained_owners.append(int(self.triangle_owners[row_id]))
        ordered = sorted(zip(retained_rows, retained_owners), key=lambda item: item[0])
        new_triangles = np.asarray([row for row, _ in ordered], dtype=np.int64)
        new_owners = np.asarray([value for _, value in ordered], dtype=np.int64)
        new_node_owners = np.append(self.node_owners, int(owner))
        new_intervals = dict(self._splittable_intervals)
        del new_intervals[target]
        new_intervals[_edge(target[0], new_id)] = (edge_id, lower, station)
        # new_id is appended, so the canonical second child is (target[1],
        # new_id). Parameters must follow those endpoints, not numeric t order.
        new_intervals[_edge(new_id, target[1])] = (edge_id, upper, station)

        # Reuse the exact validator on detached state, without constructing a
        # second full incidence index or exposing a trial to cancellation hooks.
        trial = object.__new__(MutableT3Topology)
        trial._points = extended
        trial._triangles = new_triangles
        trial.node_owners = new_node_owners
        trial.triangle_owners = new_owners
        trial._protected_edges = self._protected_edges
        trial._splittable_intervals = new_intervals
        trial.validate()
        if _validate_candidate is not None:
            _validate_candidate(extended, new_triangles)
        new_index = self._topology_index.updated(
            new_triangles, cancellation_check=cancellation_check
        )
        new_shared = dict(self._shared_node_ids)
        new_epoch = self.epoch + 1
        new_cache: dict[tuple[int, int, int], tuple[float, ...]] = {}
        report = {
            "epoch": new_epoch,
            "point_id": new_id,
            "shared_node_id": None,
            "edge_id": edge_id,
            "station": (station.numerator, station.denominator),
        }
        if _split_proposal is not None:
            report["reused_node_identity"] = existing_node_id is not None
        if cancellation_check is not None:
            cancellation_check("native-v2 shared segment split commit")
        old_state = (
            self._points,
            self._triangles,
            self.node_owners,
            self.triangle_owners,
            self._splittable_intervals,
            self._shared_node_ids,
            self._topology_index,
            self.epoch,
            self.quality_cache,
        )

        def publish(shared_node_id: int) -> dict[str, Any]:
            new_shared[new_id] = (shared_node_id, edge_id, station)
            report["shared_node_id"] = shared_node_id
            self._points = extended
            self._triangles = new_triangles
            self.node_owners = new_node_owners
            self.triangle_owners = new_owners
            self._splittable_intervals = new_intervals
            self._shared_node_ids = new_shared
            self._topology_index = new_index
            self.epoch = new_epoch
            self.quality_cache = new_cache
            return report

        try:
            if existing_node_id is None:
                return self._seed_registry._resolve_and_publish(
                    edge_id, station.numerator, station.denominator, publish
                )
            return self._seed_registry._resolve_and_publish(
                edge_id, station.numerator, station.denominator, publish,
                existing_node_id=existing_node_id,
            )
        except BaseException:
            (
                self._points,
                self._triangles,
                self.node_owners,
                self.triangle_owners,
                self._splittable_intervals,
                self._shared_node_ids,
                self._topology_index,
                self.epoch,
                self.quality_cache,
            ) = old_state
            raise

    def bisect_interior_edge(self, edge: tuple[int, int], *, cancellation_check=None,
                             _validate_candidate=None):
        """Bisect an unconstrained interior T3 edge with an atomic local split."""
        target = _edge(*edge)
        if target in self._protected_edges or target in self._splittable_intervals:
            raise MeshError("interior bisection cannot split a constrained edge")
        attached = self._topology_index.attached(target)
        if len(attached) != 2:
            raise MeshError("interior bisection requires two incident triangles")
        if cancellation_check is not None:
            cancellation_check("native-v2 interior bisection start")
        node = len(self._points)
        points = np.vstack((self._points, .5*(self._points[target[0]]+self._points[target[1]])))
        pairs = [(tuple(map(int, row)), int(self.triangle_owners[i]))
                 for i,row in enumerate(self._triangles) if i not in attached]
        for i in attached:
            opposite = next(int(n) for n in self._triangles[i] if int(n) not in target)
            for row in ((target[0],node,opposite),(node,target[1],opposite)):
                pairs.append((_canonical_triangle(row,points),int(self.triangle_owners[i])))
        pairs.sort(key=lambda item:item[0])
        triangles = np.asarray([row for row,owner in pairs],dtype=np.int64)
        owners = np.asarray([owner for row,owner in pairs],dtype=np.int64)
        node_owners = np.append(self.node_owners,-1)
        trial = object.__new__(MutableT3Topology)
        trial._points,trial._triangles = points,triangles
        trial.node_owners,trial.triangle_owners = node_owners,owners
        trial._protected_edges,trial._splittable_intervals = self._protected_edges,self._splittable_intervals
        trial.validate()
        if _validate_candidate is not None:
            _validate_candidate(points, triangles)
        index = self._topology_index.updated(triangles,cancellation_check=cancellation_check)
        if cancellation_check is not None:
            cancellation_check("native-v2 interior bisection commit")
        self._points,self._triangles = points,triangles
        self.node_owners,self.triangle_owners = node_owners,owners
        self._topology_index = index
        self.epoch += 1
        self.quality_cache = {}
        return {'point_id':node,'epoch':self.epoch}

    def flip_edge(self, edge: tuple[int, int], *, cancellation_check=None,
                  _validate_candidate=None) -> bool:
        """Stage a strictly convex diagonal replacement before atomic publication."""
        callback_failure = None

        def checkpoint(phase):
            nonlocal callback_failure
            if cancellation_check is not None:
                try:
                    cancellation_check(phase)
                except BaseException as error:
                    callback_failure = error
                    raise

        checkpoint('native-v2 edge flip start')
        target = _edge(*edge)
        if target in self._protected_edges or target in self._splittable_intervals:
            return False
        incidence = self._topology_index
        attached = incidence.attached(target)
        if len(attached) != 2:
            return False
        first, second = (self._triangles[row] for row in attached)
        attached_owners = tuple(int(self.triangle_owners[row]) for row in attached)
        if attached_owners[0] != attached_owners[1]:
            return False
        opposite = [next(int(node) for node in triangle if int(node) not in target) for triangle in (first, second)]
        if len(set(target + tuple(opposite))) != 4:
            return False
        # Compare signs directly: multiplying small robust determinants could
        # underflow and silently change the strict diagonal-separation test.
        for a, b, c, d in ((*target, *opposite), (*opposite, *target)):
            first_sign = orient2d(self._points[a], self._points[b], self._points[c])
            second_sign = orient2d(self._points[a], self._points[b], self._points[d])
            if not ((first_sign > 0 and second_sign < 0)
                    or (first_sign < 0 and second_sign > 0)):
                return False
        replacement_edge = _edge(*opposite)
        if replacement_edge in incidence:
            return False
        candidates = [
            _canonical_triangle((opposite[0], opposite[1], target[0]), self._points),
            _canonical_triangle((opposite[1], opposite[0], target[1]), self._points),
        ]
        if any(orient2d(self._points[a], self._points[b], self._points[c]) <= 0.0 for a, b, c in candidates):
            return False
        trial = [
            (tuple(map(int, row)), int(self.triangle_owners[number]))
            for number, row in enumerate(self._triangles)
            if number not in attached
        ]
        trial.extend((candidate, attached_owners[0]) for candidate in candidates)
        ordered = sorted(trial, key=lambda item: item[0])
        triangles = np.asarray([row for row, _ in ordered], dtype=np.int64)
        owners = np.asarray([value for _, value in ordered], dtype=np.int64)
        if _validate_candidate is not None:
            # A validator gets detached backing; its exception is operational,
            # including MeshError, and must never become a primitive refusal.
            receipt_points, receipt_cells = self._points.copy(), triangles.copy()
            receipt_points.setflags(write=False)
            receipt_cells.setflags(write=False)
            _validate_candidate(receipt_points, receipt_cells)
        try:
            index = self._topology_index.updated(triangles, cancellation_check=checkpoint
                                                if cancellation_check is not None else None)
        except MeshError as error:
            if callback_failure is error:
                raise
            return False
        checkpoint('native-v2 edge flip commit')
        previous, previous_owners = self._triangles, self.triangle_owners
        self._triangles, self.triangle_owners = triangles, owners
        try:
            self.validate()
        except BaseException as error:
            self._triangles, self.triangle_owners = previous, previous_owners
            if isinstance(error, MeshError):
                return False
            raise
        self._topology_index = index
        self.epoch += 1
        self.quality_cache.clear()
        return True

    def canonical_export(self) -> tuple[np.ndarray, np.ndarray]:
        points = np.ascontiguousarray(self._points, dtype=np.float64)
        triangles = np.asarray(sorted(_canonical_triangle(row, points) for row in self._triangles), dtype=np.int64)
        points.setflags(write=False)
        triangles.setflags(write=False)
        return points, triangles


def _inside_ring(point: np.ndarray, points: np.ndarray, ring: np.ndarray) -> bool:
    inside = False
    x, y = float(point[0]), float(point[1])
    for index, first_id in enumerate(ring):
        second_id = ring[(index + 1) % len(ring)]
        first, second = points[int(first_id)], points[int(second_id)]
        if (first[1] > y) != (second[1] > y):
            crossing = float(first[0] + (y - first[1]) * (second[0] - first[0]) / (second[1] - first[1]))
            if crossing > x:
                inside = not inside
    return inside


def _angles(coordinates: np.ndarray) -> tuple[float, float, float]:
    result = []
    for index in range(3):
        first = coordinates[(index - 1) % 3] - coordinates[index]
        second = coordinates[(index + 1) % 3] - coordinates[index]
        denominator = max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1.0e-30)
        result.append(float(np.degrees(acos(float(np.clip(first @ second / denominator, -1.0, 1.0))))))
    return tuple(result)  # type: ignore[return-value]


def _short_edge_metric_frame(coordinates: np.ndarray, tensors: np.ndarray):
    """One base convention for placement and its nearer-circumcentre guard."""
    mean = np.mean(tensors, axis=0)
    mean = .5 * mean + .5 * mean.T
    transform = np.linalg.cholesky(mean)
    whitened = (coordinates-coordinates[0]) @ transform
    lengths = np.linalg.norm(np.roll(whitened, -1, axis=0)-whitened, axis=1)
    edge_index = min(range(3), key=lambda row: (lengths[row], row))
    return mean, transform, whitened, lengths, edge_index


def _metric_segment_mean(endpoint_tensors):
    """Validate the computed mean once, including floating SPD roundoff."""
    from .metric import _validate_spd
    metrics = np.asarray(endpoint_tensors, dtype=np.float64)
    if metrics.shape != (2, 2, 2):
        raise MeshError('metric encroachment requires SPD endpoint tensors')
    for tensor in metrics:
        _validate_spd(tensor, 'metric encroachment endpoint tensor')
    mean = .5 * metrics[0] + .5 * metrics[1]
    mean = .5 * mean + .5 * mean.T
    _validate_spd(mean, 'metric encroachment mean tensor')
    mean.setflags(write=False)
    return mean


def _metric_segment_penetration(candidate, first, second, endpoint_tensors, *, _mean=None):
    """Frozen endpoint ellipse, optionally from this epoch's validated mean."""
    coordinates = np.asarray((candidate, first, second), dtype=np.float64)
    if coordinates.shape != (3, 2) or not np.isfinite(coordinates).all():
        raise MeshError('metric encroachment requires finite endpoints')
    mean = _metric_segment_mean(endpoint_tensors) if _mean is None else np.asarray(_mean,dtype=np.float64)
    if mean.shape != (2, 2) or not np.isfinite(mean).all():
        raise MeshError('metric encroachment requires a finite mean tensor')
    penetration = float((coordinates[0]-coordinates[1]) @ mean @ (coordinates[0]-coordinates[2]))
    if not np.isfinite(penetration):
        raise MeshError('metric encroachment product is not finite')
    return penetration


def _offcentre(coordinates: np.ndarray, tensors: np.ndarray, fallback_size: float, *,
               short_edge_metric: bool = False, _minimum_angle_target: float | None = None,
               _chart_bound: bool = True) -> np.ndarray:
    if type(short_edge_metric) is not bool:
        raise MeshError('invalid short-edge offcentre option')
    if _minimum_angle_target is not None and (
            isinstance(_minimum_angle_target, (bool, np.bool_))
            or not isinstance(_minimum_angle_target, Real)
            or not np.isfinite(_minimum_angle_target) or not 0. < _minimum_angle_target < 90.):
        raise MeshError('short-edge apex angle target must be finite and in (0, 90)')
    if short_edge_metric:
        from .metric import _validate_spd
        coordinates = np.asarray(coordinates, dtype=np.float64)
        tensors = np.asarray(tensors, dtype=np.float64)
        if (coordinates.shape != (3, 2) or not np.isfinite(coordinates).all()
                or tensors.shape != (3, 2, 2) or not np.isfinite(tensors).all()
                or not np.isfinite(fallback_size) or fallback_size <= 0.):
            raise MeshError('short-edge offcentre requires finite coordinates, metrics and size')
        if orient2d(*coordinates) == 0.:
            raise MeshError('short-edge offcentre requires a nondegenerate triangle')
        for tensor in tensors:
            _validate_spd(tensor, 'short-edge offcentre metric')
        try:
            # Row coordinates multiply L, since M=L L.T. L.T would whiten
            # using a different metric whenever M has off-diagonal entries.
            mean, transform, whitened, lengths, edge_index = _short_edge_metric_frame(coordinates, tensors)
            _validate_spd(mean, 'short-edge offcentre mean metric')
            origin = coordinates[0]
            length = float(lengths[edge_index])
            if not np.isfinite(whitened).all() or not np.isfinite(lengths).all() or length <= 0.:
                raise MeshError('short-edge offcentre metric triangle is invalid')
            first = whitened[edge_index]
            second = whitened[(edge_index + 1) % 3]
            opposite = whitened[(edge_index + 2) % 3]
            midpoint = .5 * first + .5 * second
            edge = second-first
            normal = np.asarray((-edge[1], edge[0])) / length
            if float((opposite-midpoint) @ normal) < 0.:
                normal = -normal
            chart_normal = np.linalg.solve(transform.T, normal)
            chart_length = float(np.linalg.norm(chart_normal))
            if not np.isfinite(chart_length) or chart_length <= 0.:
                raise MeshError('short-edge offcentre inverse direction is invalid')
            # Keep the original chart desired-height bound for this edge,
            # converted to a whitened offset along the inverse-mapped normal.
            # The metric already contains h^-2; its desired side length is one.
            chart_edge_length = float(np.linalg.norm(
                coordinates[(edge_index + 1) % 3]-coordinates[edge_index]))
            target = min(fallback_size, 1. / sqrt(float(np.linalg.eigvalsh(mean)[-1])))
            desired_chart_height = sqrt(max(target * target - (.5 * chart_edge_length) ** 2,
                                            (.35 * target) ** 2))
            desired_metric_height = sqrt(max(1. - (.5 * length) ** 2, .35 ** 2))
            # For an isosceles metric triangle alpha=2*atan(b/(2H)).
            # H<=b/(2*tan(theta/2)) permits graded growth while bounding its
            # apex angle. Other size/cavity bounds and final physical gates
            # remain authoritative; this is not a physical-angle certificate.
            angle_height = sqrt(3.) * .5 * length
            if _minimum_angle_target is not None and _minimum_angle_target < 60.:
                half_tangent = tan(.5 * radians(float(_minimum_angle_target)))
                # A subnormal positive angle can round its half-angle to zero;
                # then the apex allowance is nonbinding, not a division error.
                angle_height = (float('inf') if half_tangent == 0. else
                                .5 * length / half_tangent)
            height = min(angle_height, desired_metric_height,
                         desired_chart_height / chart_length) if _chart_bound else min(
                             angle_height, desired_metric_height)
            candidate = origin + np.linalg.solve(transform.T, midpoint + height * normal)
        except (np.linalg.LinAlgError, OverflowError) as error:
            raise MeshError('short-edge offcentre metric is singular') from error
        if not np.isfinite(candidate).all() or height <= 0.:
            raise MeshError('short-edge offcentre candidate is invalid')
        return candidate
    lengths = [float(np.linalg.norm(coordinates[(i + 1) % 3] - coordinates[i])) for i in range(3)]
    edge_index = min(range(3), key=lambda row: (lengths[row], row))
    first = coordinates[edge_index]
    second = coordinates[(edge_index + 1) % 3]
    opposite = coordinates[(edge_index + 2) % 3]
    midpoint = 0.5 * (first + second)
    direction = second - first
    normal = np.asarray((-direction[1], direction[0]), dtype=np.float64)
    normal /= max(float(np.linalg.norm(normal)), 1.0e-30)
    if float((opposite - midpoint) @ normal) < 0.0:
        normal = -normal
    eigenvalue = float(np.max(np.linalg.eigvalsh(np.mean(tensors, axis=0))))
    target = min(fallback_size, 1.0 / sqrt(max(eigenvalue, 1.0e-30)))
    half = 0.5 * lengths[edge_index]
    height = sqrt(max(target * target - half * half, (0.35 * target) ** 2))
    candidate = midpoint + normal * height
    return candidate


def _refusal_key(candidate, target_size, cavity_metric=None) -> tuple:
    """Identity of a refused proposal; on a stretched chart the tensor decides too."""
    key = tuple(np.rint(candidate / max(target_size * 1.0e-8, 1.0e-14)).astype(np.int64))
    return key if cavity_metric is None else (*key, cavity_metric.tobytes())


def _circumcentre(coordinates: np.ndarray) -> np.ndarray | None:
    first, second, third = coordinates
    shifted_second = second - first
    shifted_third = third - first
    determinant = 2.0 * (
        shifted_second[0] * shifted_third[1]
        - shifted_second[1] * shifted_third[0]
    )
    scale = max(float(np.ptp(coordinates, axis=0).max()), 1.0)
    if abs(determinant) <= 64.0 * np.finfo(float).eps * scale * scale:
        return None
    rhs = np.asarray(
        (float(shifted_second @ shifted_second), float(shifted_third @ shifted_third))
    )
    matrix = np.asarray(
        ((shifted_second[0], shifted_second[1]), (shifted_third[0], shifted_third[1]))
    )
    return first + np.linalg.solve(2.0 * matrix, rhs)



def _physical_growth_frontier(cells, xyz, limit, cancellation_check=None):
    """Fresh proposal priorities from actual adjacent physical cell sizes.

    No retained qualification: callers discard the frontier after any topology
    change. This proposes refinement, never certifies final physical quality.
    """
    if cancellation_check is not None:
        cancellation_check('native-v2 physical growth frontier')
    coordinates = xyz[cells]
    lengths = np.linalg.norm(np.roll(coordinates,-1,axis=1)-coordinates,axis=2).mean(axis=1)
    edges = np.sort(np.stack((cells,np.roll(cells,-1,axis=1)),axis=2).reshape(-1,2),axis=1)
    owners = np.repeat(np.arange(len(cells)),3)
    order = np.lexsort((edges[:,1],edges[:,0]))
    sorted_edges = edges[order]
    starts = np.r_[0,1+np.flatnonzero(np.any(sorted_edges[1:]!=sorted_edges[:-1],axis=1))]
    counts = np.diff(np.r_[starts,len(order)])
    starts = starts[counts==2]
    first,second = owners[order[starts]],owners[order[starts+1]]
    with np.errstate(divide='ignore',invalid='ignore'):
        ratios = np.where(np.minimum(lengths[first],lengths[second])>0,
            np.maximum(lengths[first]/lengths[second],lengths[second]/lengths[first]),np.inf)
    failed = ratios>limit
    larger = np.where(lengths[first]>=lengths[second],first,second)
    priority = np.ones(len(cells))
    np.maximum.at(priority,larger[failed],ratios[failed]/limit)
    frontier = [(-float(priority[row]),1,tuple(map(int,cells[row])),0)
                for row in np.flatnonzero(priority>1.)]
    heapq.heapify(frontier)
    if cancellation_check is not None:
        cancellation_check('native-v2 physical growth frontier complete')
    return frontier


def _extrusion_front_candidates(points, budget):
    """Redistribute a limited insertion budget across matched extrusion rulings.

    This is a proposal pool only. Every point still needs a live frontal
    queue entry, metric clearance, CDT admission and final owner proofs.
    """
    if budget < 1 or len(points) > 512 or len(points) < 8:
        return []
    low, high = points.min(axis=0), points.max(axis=0)
    if not np.all(high > low):
        return []
    u, v = points.T
    along = (v == low[1]) | (v == high[1])
    across = (u == low[0]) | (u == high[0])
    if not np.all(along | across):
        return []
    columns = np.sort(u[v == low[1]])
    levels = np.sort(v[u == low[0]])
    if (not np.array_equal(columns, np.sort(u[v == high[1]]))
            or not np.array_equal(levels, np.sort(v[u == high[0]]))
            or np.any(np.diff(columns) <= 0.) or np.any(np.diff(levels) <= 0.)):
        return []
    n = len(columns) - 2
    if n < 1 or budget < n:
        return []
    # Never propose a denser net than the protected side stations.
    # Bound the nearest-point search and leave larger fronts unchanged.
    count = min(budget, n * (len(levels) - 2))
    if count < n or count > 256:
        return []
    rows, extra = divmod(count, n)
    result = []
    for i, x in enumerate(columns[1:-1]):
        # Grade toward the two protected side chains first.
        more = i < (extra + 1) // 2 or n - 1 - i < extra // 2
        for y in np.linspace(low[1], high[1], rows + 2 + int(more))[1:-1]:
            result.append((x, y))
    return result


def frontal_delaunay_refine(
    triangulation: PlanarTriangulation,
    options: NativeMeshingOptions,
    *,
    target_size: float,
    cancellation_check: Any = None,
    model_uuid: str | None = None,
    geometry_revision: int | None = None,
    metric_to_physical: Callable[[np.ndarray], np.ndarray] | None = None,
    metric_jacobian: np.ndarray | Callable[[np.ndarray], np.ndarray] | None = None,
    automatically_seeded_shared_segments: Mapping[
        tuple[int, int], int | tuple[int, Any, Any]
    ] | None = None,
    component_seed_registry: ComponentSeedRegistry | None = None,
    supplemental_metric_field: MetricFieldSpec | None = None,
    qualified_seed: bool = False,
    minimum_angle_target: float = 30.0,
    short_edge_offcentre: bool = False,
    _physical_growth_limit: float | None = None,
    _split_proposal: Callable[
        [int, Fraction, Fraction], tuple[Fraction, Any, int | None] | None
    ] | None = None,
) -> tuple[PlanarTriangulation, dict[str, Any]]:
    """Refine one qualified planar CDT through a deterministic bounded queue."""

    if not np.isfinite(minimum_angle_target) or not 0.0 < minimum_angle_target < 90.0:
        raise MeshError("minimum angle target must be finite and in (0, 90)")
    if type(short_edge_offcentre) is not bool:
        raise MeshError('invalid frontal short-edge offcentre option')
    if _physical_growth_limit is not None and (
            isinstance(_physical_growth_limit,(bool,np.bool_))
            or not isinstance(_physical_growth_limit,Real)
            or not np.isfinite(_physical_growth_limit) or _physical_growth_limit<1.):
        raise MeshError('invalid private physical growth limit')
    if short_edge_offcentre and not callable(metric_to_physical):
        raise MeshError('short-edge offcentre requires owner coordinates')
    if options.point_placement != "frontal_delaunay":
        raise MeshError("frontal refinement requires point_placement='frontal_delaunay'")
    provider: Any
    metric_spec: MetricFieldSpec | None = None
    if supplemental_metric_field is not None and options.experimental_metric_provider is None:
        raise MeshError("supplemental metric field requires an experimental provider")
    if options.metric_mode == "legacy":
        metric_spec = MetricFieldSpec.uniform(target_size)
        provider = SpatialMetricField(metric_spec)
    elif options.experimental_metric_provider is not None:
        provider = options.experimental_metric_provider
        supplemental_metric_field = (
            supplemental_metric_field or MetricFieldSpec.uniform(target_size)
        )
    else:
        metric_spec = options.metric_field or MetricFieldSpec.uniform(target_size)
        provider = SpatialMetricField(
            metric_spec,
            model_uuid=model_uuid,
            geometry_revision=geometry_revision,
        )

    owner_xyz_cache = None
    owner_xyz_eligible = False
    if type(provider) is SpatialMetricField and getattr(metric_to_physical, '__self__', None) is not None:
        from ._analytic_metric_chart import AnalyticMetricChart
        if (isinstance(metric_to_physical.__self__, AnalyticMetricChart)
                and getattr(metric_to_physical, '__func__', None) is AnalyticMetricChart.evaluate):
            owner_xyz_eligible = True
            from ._owner_xyz_cache import OwnerXYZCache
            owner_xyz_cache = OwnerXYZCache(metric_to_physical,
                max_rows=len(triangulation.points)+options.max_insertions,
                batch_rows=min(4096,options.cancellation_interval),
                cancellation_check=cancellation_check)

    # A staged quadratic boundary has registered midpoint stations even
    # with a uniform legacy field. Apply the same geometric proposal checks
    # used for spatial fields without changing metric evaluation or sizing.
    guard_proposals = isinstance(provider, SpatialMetricField) and (
        options.metric_mode == "isotropic_spatial" or _split_proposal is not None
    )
    owner_metric_encroachment = (short_edge_offcentre and owner_xyz_eligible
                                 and options.metric_mode == 'isotropic_spatial')
    # Only faces authored as NURBS: planes and cylinders have even charts, and
    # generic callables keep the reference insertion. So do extrusions, whose
    # region can carry a NURBS support as well.
    stretched_chart = False
    if owner_metric_encroachment:
        from ._analytic_metric_chart import NurbsSurface
        binding = metric_to_physical.__self__.region_binding
        stretched_chart = (binding is not None and isinstance(binding.region.support, NurbsSurface)
                           and isinstance(binding.geometry.faces[binding.representative].surface, NurbsSurface))
    growth_limit = None
    if _physical_growth_limit is not None and owner_metric_encroachment:
        from ._material_region_binding import _material_chart_snapshot
        if _material_chart_snapshot(metric_to_physical.__self__,create=True) is not None:
            growth_limit = float(_physical_growth_limit)
    growth_frontier_rounds = growth_proposals = growth_insertions = 0
    callback_failure = None
    if owner_metric_encroachment and cancellation_check is not None:
        incoming_check = cancellation_check
        def owner_checkpoint(phase):
            nonlocal callback_failure
            try:
                incoming_check(phase)
            except BaseException as error:
                callback_failure = error
                raise
        cancellation_check = owner_checkpoint

    def evaluate_spec(
        specification: MetricFieldSpec,
        field: SpatialMetricField,
        points: np.ndarray,
    ) -> np.ndarray:
        if specification.spatial_dimension == 3 or (
                specification.spatial_dimension is None and metric_to_physical is not None):
            if metric_to_physical is None or metric_jacobian is None:
                raise MeshError("3D metric controls require a physical chart binding")
            physical_points = np.ascontiguousarray(
                owner_xyz_cache.evaluate(points) if owner_xyz_cache is not None else metric_to_physical(points),
                dtype=np.float64)
            physical_tensors = field.evaluate(
                physical_points,
                cancellation_check=cancellation_check,
                cancellation_interval=options.cancellation_interval,
            )
            return _pullback_spatial_metrics(
                physical_tensors, points, metric_jacobian,
                cancellation_check=cancellation_check,
                cancellation_interval=options.cancellation_interval,
            )
        return field.evaluate(
            points,
            cancellation_check=cancellation_check,
            cancellation_interval=options.cancellation_interval,
        )

    supplemental_provider = (
        None
        if supplemental_metric_field is None
        else SpatialMetricField(
            supplemental_metric_field,
            model_uuid=model_uuid,
            geometry_revision=geometry_revision,
        )
    )

    metric_cache = None
    if isinstance(provider, SpatialMetricField) and metric_spec is not None:
        # Uniform and 2D controls are also immutable within this invocation.
        # Cache the exact raw evaluation, never topology-dependent gradation.
        # Experimental providers retain their observable uncached calls.
        from ._point_metric_cache import PointMetricCache
        metric_cache = PointMetricCache(
            lambda rows: evaluate_spec(metric_spec, provider, rows),
            max_rows=len(triangulation.points) + options.max_insertions,
            batch_rows=min(4096, options.cancellation_interval),
            cancellation_check=cancellation_check,
        )

    def evaluate_metric(points: np.ndarray) -> np.ndarray:
        if isinstance(provider, SpatialMetricField):
            assert metric_spec is not None
            if metric_cache is not None:
                return metric_cache.evaluate(points)
            return evaluate_spec(metric_spec, provider, points)
        if cancellation_check is not None:
            cancellation_check("native-v2 experimental metric evaluation start")
        result = provider.evaluate(points)
        if supplemental_provider is not None and supplemental_metric_field is not None:
            supplement = evaluate_spec(
                supplemental_metric_field, supplemental_provider, points
            )
            result = _compose_metric_tensors(
                result,
                supplement,
                cancellation_check=cancellation_check,
                cancellation_interval=options.cancellation_interval,
            )
        if cancellation_check is not None:
            cancellation_check("native-v2 experimental metric evaluation complete")
        return result

    # Endpoint order and native-t order are one binding. The topology
    # constructor canonicalizes both together; normalizing only this key
    # reverses the station interval and corrupts subsequent child splits.
    splittable = dict(automatically_seeded_shared_segments or {})
    splittable_keys = {_edge(*edge) for edge in splittable}
    protected = [
        tuple(map(int, edge))
        for edge in np.asarray(triangulation.segments, dtype=np.int64)
        if _edge(*map(int, edge)) not in splittable_keys
    ]
    topology = MutableT3Topology(
        triangulation.points,
        triangulation.triangles,
        protected,
        splittable_edges=splittable,
        seed_registry=component_seed_registry,
    )
    rejected: set[tuple] = set()
    insertions = 0
    operations = 0
    geometry_limited = 0
    near_duplicate_rejections = 0
    metric_insertions = 0
    geometry_limited_triangles: set[tuple[int, int, int]] = set()
    stale_entries = 0
    shared_segment_splits = 0
    reserved_node_reuses = 0
    refused_shared_edges: set[tuple[int, int]] = set()
    gradation_iterations = 0
    metric_minimum = float("inf")
    metric_maximum = 0.0
    route = "frontal_delaunay"
    queue = TriangleWorkQueue(cancellation_check, options.cancellation_interval)

    def split_shared_edge(edge: tuple[int, int]) -> bool:
        nonlocal insertions, shared_segment_splits, reserved_node_reuses, geometry_limited
        try:
            if _split_proposal is None:
                split = topology.split_segment(edge, cancellation_check=cancellation_check)
            else:
                split = topology.split_segment(
                    edge, cancellation_check=cancellation_check,
                    _split_proposal=_split_proposal,
                )
        except _GeometryLimited as error:
            if owner_metric_encroachment and error is callback_failure:
                raise
            if edge not in refused_shared_edges:
                refused_shared_edges.add(edge)
                geometry_limited += 1
            return False
        shared_segment_splits += 1
        if split.get("reused_node_identity", False):
            # A new chart occurrence of an existing physical midside is not
            # a newly allocated mesh node or evidence of new-point refinement.
            reserved_node_reuses += 1
        else:
            insertions += 1
        return True

    from ._t3_canonical_export import canonical_frontal_export
    from ._t3_local_validation import enable_local_validation
    enable_local_validation(topology, cancellation_check=cancellation_check)

    columns = []
    if (owner_metric_encroachment and guard_proposals and _split_proposal is None
            and not triangulation.hole_loops
            and len(triangulation.points) == len(triangulation.outer_loop)
            and metric_spec is not None):
        binding = metric_to_physical.__self__.region_binding
        if binding is not None and binding._curvilinear_state.get('extrusion_front') is True:
            columns = _extrusion_front_candidates(
                triangulation.points, min(options.max_insertions, options.max_topology_operations))
    while insertions + reserved_node_reuses < options.max_insertions and operations < options.max_topology_operations:
        poll_passive("native-v2 frontal queue")
        if cancellation_check is not None and operations % options.cancellation_interval == 0:
            cancellation_check("native-v2 frontal queue")
        points, triangles = canonical_frontal_export(
            topology, cancellation_check=cancellation_check,
        )
        if owner_xyz_cache is not None:
            owner_xyz_cache.register(points)
        tensors = evaluate_metric(points)
        physical_quality_points = (np.asarray(
            owner_xyz_cache.evaluate(points) if owner_xyz_cache is not None else metric_to_physical(points),dtype=float)
            if metric_to_physical is not None and isinstance(provider, SpatialMetricField)
            else points)
        if physical_quality_points.shape[0] != len(points) or not np.all(np.isfinite(physical_quality_points)):
            raise MeshError("physical quality chart returned invalid points")
        topology_edges = topology._topology_index.canonical_edges(
            cancellation_check=cancellation_check,
        )
        target_lengths = 1.0 / np.sqrt(
            np.maximum(np.linalg.eigvalsh(tensors)[:, -1], 1.0e-30)
        )
        maximum_gradation = 1.5 if metric_spec is None else metric_spec.maximum_gradation
        limited_lengths, limited_iterations = limit_metric_gradation(
            points,
            topology_edges,
            target_lengths,
            maximum_gradation,
            cancellation_check=cancellation_check,
            cancellation_interval=options.cancellation_interval,
        )
        gradation_iterations = max(gradation_iterations, limited_iterations)
        factors = np.square(target_lengths / limited_lengths)
        tensors = tensors * factors[:, None, None]
        metric_minimum = min(metric_minimum, float(np.min(limited_lengths)))
        metric_maximum = max(metric_maximum, float(np.max(limited_lengths)))
        segment_queue: list[tuple[float, tuple[int, int]]] = []
        splittable_edges = np.asarray(
            [edge for edge in topology.splittable_edges if edge not in refused_shared_edges],
            dtype=np.int64,
        ).reshape((-1, 2))
        metric_segment_means = {}
        if owner_metric_encroachment:
            for edge_number, segment in enumerate(splittable_edges):
                if cancellation_check is not None and edge_number % options.cancellation_interval == 0:
                    cancellation_check('native-v2 metric encroachment means')
                edge = _edge(*map(int,segment))
                metric_segment_means[edge] = _metric_segment_mean(tensors[list(edge)])
        splittable_lengths = _metric_lengths(
            points,
            splittable_edges,
            tensors,
            cancellation_check=cancellation_check,
            cancellation_interval=options.cancellation_interval,
        )
        for edge_number, (edge, length) in enumerate(
            _metric_edge_pairs(splittable_edges, splittable_lengths)
        ):
            if cancellation_check is not None and edge_number % options.cancellation_interval == 0:
                cancellation_check("native-v2 segment queue scan")
            if length > _MAXIMUM_METRIC_EDGE_LENGTH * (1.0 + 1.0e-12):
                heapq.heappush(
                    segment_queue, (-length / _MAXIMUM_METRIC_EDGE_LENGTH, edge)
                )
        if segment_queue:
            _, edge = heapq.heappop(segment_queue)
            operations += 1
            split_shared_edge(edge)
            continue
        if qualified_seed and operations == 0 and growth_limit is None:
            qualified_lengths = _metric_lengths(
                points,
                topology_edges,
                tensors,
                cancellation_check=cancellation_check,
                cancellation_interval=options.cancellation_interval,
            )
            if not len(qualified_lengths) or float(
                np.max(qualified_lengths)
            ) <= _MAXIMUM_METRIC_EDGE_LENGTH * (1.0 + 1.0e-12):
                route = "frontal_delaunay_baseline_satisfied"
                break
        if cancellation_check is not None:
            cancellation_check("native-v2 triangle queue scan")
        refresh_triangles = queue.prepare_incremental_round(
            topology._topology_index, points, tensors, topology.protected_edges,
        )
        for triangle_number, triangle in enumerate(refresh_triangles):
            if triangle_number % options.cancellation_interval == 0:
                poll_passive("native-v2 triangle queue scan")
            if cancellation_check is not None and triangle_number % options.cancellation_interval == 0:
                cancellation_check("native-v2 triangle queue scan")
            identity = tuple(map(int, triangle))
            record = topology._topology_index.geometry(points, identity)
            coordinates = record.coordinates
            if record.angles is None:
                record.angles = _angles(physical_quality_points[np.asarray(triangle,dtype=np.int64)])
            angles = record.angles
            minimum_angle = min(angles)
            minimum_angle_index = int(np.argmin(angles))
            corner = int(triangle[minimum_angle_index])
            prior = int(triangle[(minimum_angle_index - 1) % 3])
            following = int(triangle[(minimum_angle_index + 1) % 3])
            fixed_corner_edges = {_edge(corner, prior), _edge(corner, following)}
            protected_corner = fixed_corner_edges.issubset(topology.protected_edges)
            local_metric = tensors[triangle]

            def evaluate_priority():
                center_tensor = np.mean(local_metric, axis=0)
                metric_lengths = []
                for index in range(3):
                    delta = coordinates[(index + 1) % 3] - coordinates[index]
                    metric_lengths.append(sqrt(max(float(delta @ center_tensor @ delta), 0.0)))
                maximum_metric_length = max(metric_lengths)
                limited = (
                    minimum_angle < minimum_angle_target
                    and maximum_metric_length
                    <= _MAXIMUM_METRIC_EDGE_LENGTH * (1.0 + 1.0e-12)
                    and protected_corner
                )
                severity = max(
                    maximum_metric_length / _MAXIMUM_METRIC_EDGE_LENGTH,
                    minimum_angle_target / max(minimum_angle, 1.0e-12),
                )
                return severity, limited

            _, limited = queue.refresh(
                identity, record, local_metric, protected_corner, evaluate_priority
            )
            if limited:
                if identity not in geometry_limited_triangles:
                    geometry_limited_triangles.add(identity)
                    geometry_limited += 1
                continue
        queue.finish_round()
        growth_frontier = []
        growth_scanned = False
        if not queue and growth_limit is not None:
            growth_frontier = _physical_growth_frontier(
                topology._triangles,physical_quality_points,growth_limit,cancellation_check)
            growth_frontier_rounds += 1
            growth_scanned = True
        if not queue and not growth_frontier:
            if geometry_limited:
                route = "frontal_delaunay_geometry_limited"
            break
        accepted = False
        poll_passive("native-v2 triangle lookup scan")
        if cancellation_check is not None:
            cancellation_check("native-v2 triangle lookup scan")
        while (queue or growth_frontier or (growth_limit is not None and not growth_scanned)) and operations < options.max_topology_operations:
            # Ordinary proposals can all be refused without changing topology.
            # They must not suppress the still-unexamined physical growth queue.
            # This frontier is attempted only once for this exact topology;
            # successful insertions/splits restart the outer owner-XYZ refresh.
            if not queue and not growth_frontier and not growth_scanned:
                growth_frontier = _physical_growth_frontier(
                    topology._triangles,physical_quality_points,growth_limit,cancellation_check)
                growth_frontier_rounds += 1
                growth_scanned = True
                if not growth_frontier:
                    break
            poll_passive("native-v2 triangle queue processing")
            if cancellation_check is not None and operations % options.cancellation_interval == 0:
                cancellation_check("native-v2 triangle queue processing")
            growth_only = not queue
            negative_severity, _, identity, generation = (
                heapq.heappop(growth_frontier) if growth_only else queue.pop())
            operations += 1
            growth_proposals += int(growth_only)
            # Experimental providers historically receive a disposable writable array.
            coordinates = topology._topology_index.geometry(points, identity).coordinates.copy()
            # Spatial queue severity and point placement must use the same
            # gradation-limited metric. Re-evaluating the raw field here can
            # propose coarse points in a region the queue correctly refined.
            local_tensors = (
                tensors[np.asarray(identity, dtype=np.int64)]
                if options.metric_mode == "isotropic_spatial"
                and isinstance(provider, SpatialMetricField)
                else evaluate_metric(coordinates)
            )
            near_duplicate_metric = np.mean(local_tensors, axis=0)
            cavity_metric = None
            if stretched_chart:
                from ._metric_cavity import is_stretched, metric_circumcentre
                if is_stretched(near_duplicate_metric):
                    cavity_metric = near_duplicate_metric
            proposals = ([_offcentre(coordinates, local_tensors, target_size, short_edge_metric=True,
                                     _minimum_angle_target=minimum_angle_target,
                                     # The chart bound takes the shortest chart length for every
                                     # direction, far too short along the other one when stretched.
                                     **({'_chart_bound': False} if cavity_metric is not None else {}))]
                         if short_edge_offcentre else [_offcentre(coordinates, local_tensors, target_size)])
            circumcentre = (_circumcentre(coordinates) if cavity_metric is None else
                            metric_circumcentre(coordinates, cavity_metric, _circumcentre))
            if circumcentre is not None and guard_proposals:
                # An off-centre is the nearer alternative to the circumcentre,
                # not a license to jump past it and seed another thin cavity.
                edge_index = (_short_edge_metric_frame(coordinates, local_tensors)[-1]
                    if short_edge_offcentre else min(
                        range(3),
                        key=lambda row: (
                            float(np.linalg.norm(coordinates[(row + 1) % 3] - coordinates[row])),
                            row,
                        ),
                    ))
                midpoint = .5 * (coordinates[edge_index] + coordinates[(edge_index + 1) % 3])
                if float(np.linalg.norm(proposals[0] - midpoint)) >= float(
                    np.linalg.norm(circumcentre - midpoint)
                ):
                    proposals = []
            if circumcentre is not None:
                proposals = ([circumcentre,*proposals] if growth_only else [*proposals,circumcentre])
            if columns and proposals:
                # Try the closest unused ruling station in the same local
                # metric as the front. Keep ordinary proposals on refusal.
                delta = np.asarray(columns) - proposals[0]
                distances = np.einsum('ij,ij->i', delta @ near_duplicate_metric, delta)
                proposals.insert(0, np.asarray(columns.pop(int(np.argmin(distances)))))
            for candidate in proposals:
                key = _refusal_key(candidate, target_size, cavity_metric)
                if key in rejected:
                    continue
                all_points = points
                if not _inside_ring(candidate, all_points, triangulation.outer_loop) or any(
                    _inside_ring(candidate, all_points, ring) for ring in triangulation.hole_loops
                ):
                    rejected.add(key)
                    geometry_limited += 1
                    continue
                if guard_proposals:
                    # A circumcentre/off-centre may encroach a segment even
                    # when that segment already satisfies its metric length.
                    # Resolve splittable constraints before inserting the
                    # point; never split a pinned or mandatory constraint.
                    encroached = []
                    blocked = False
                    for segment_number, segment in enumerate(topology.constraint_edges):
                        if cancellation_check is not None and segment_number % options.cancellation_interval == 0:
                            cancellation_check("native-v2 proposed-point encroachment scan")
                        edge = _edge(*map(int, segment))
                        first, second = points[list(edge)]
                        protected = edge in topology.protected_edges or edge in refused_shared_edges
                        # Frozen, already gradation-limited endpoint tensors.
                        # Protected/refused blockers keep the Euclidean rule
                        # and never join the dimensionless metric ranking.
                        penetration = (_metric_segment_penetration(
                            candidate, first, second, None, _mean=metric_segment_means[edge])
                            if owner_metric_encroachment and not protected else
                            float((candidate - first) @ (candidate - second))
                            if cavity_metric is None else
                            # On a stretched chart the chart circle over a side is
                            # an ellipse in space and blocks far too much or little.
                            _metric_segment_penetration(candidate, first, second, None, _mean=cavity_metric))
                        if penetration < 0.0:
                            if protected:
                                blocked = True
                            else:
                                encroached.append((penetration, edge))
                    if blocked:
                        rejected.add(key)
                        geometry_limited += 1
                        continue
                    if encroached:
                        _, edge = min(encroached)
                        if not split_shared_edge(edge):
                            rejected.add(key)
                            continue
                        accepted = True
                        break
                try:
                    topology.insert_point(
                        candidate,
                        cancellation_check=cancellation_check,
                        _near_duplicate_metric=near_duplicate_metric,
                        **({'preserve_splittable': True} if owner_metric_encroachment else {}),
                        **({'_cavity_metric': cavity_metric} if cavity_metric is not None else {}),
                    )
                except _GeometryLimited as error:
                    if owner_metric_encroachment and error is callback_failure:
                        raise
                    rejected.add(key)
                    geometry_limited += 1
                    near_duplicate_rejections += isinstance(error, _NearDuplicateInsertion)
                    continue
                insertions += 1
                metric_insertions += cavity_metric is not None
                growth_insertions += int(growth_only)
                accepted = True
                break
            if accepted:
                break
        if not accepted:
            route = "frontal_delaunay_geometry_limited"
            break
    if operations >= options.max_topology_operations or insertions + reserved_node_reuses >= options.max_insertions:
        route = "frontal_delaunay_budget_limited"
    elif refused_shared_edges:
        route = "frontal_delaunay_geometry_limited"
    elif insertions == 0 and route == "frontal_delaunay":
        route = "frontal_delaunay_baseline_satisfied"
    points, triangles = topology.canonical_export()
    if triangulation.protected_node_rows and (
        len(points) < len(triangulation.points)
        or points[:len(triangulation.points)].tobytes(order="C")
        != triangulation.points.tobytes(order="C")
    ):
        raise MeshError("frontal refinement changed protected seed point rows")
    native_diagnostics = dict(triangulation.native_diagnostics)
    report = {
        "selected_route": route,
        "metric_mode": options.metric_mode,
        "insertions": insertions,
        "topology_operations": operations,
        "geometry_limited_regions": geometry_limited,
        "rejection_cache_entries": len(rejected),
        "stale_queue_entries": stale_entries,
        "shared_segment_splits": shared_segment_splits,
        "metric_target_minimum": (
            None if not np.isfinite(metric_minimum) else metric_minimum
        ),
        "metric_target_maximum": metric_maximum,
        "gradation_iterations": gradation_iterations,
        "insertion_budget": options.max_insertions,
        "topology_budget": options.max_topology_operations,
        "cancelled": False,
        "shared_nodes": [
            {
                "local_node_id": int(local_node_id),
                "node_id": int(values[0]),
                "edge_id": int(values[1]),
                "station": (int(values[2].numerator), int(values[2].denominator)),
            }
            for local_node_id, values in sorted(topology.shared_node_ids.items())
        ],
    }
    if metric_insertions:
        report["metric_cavity_insertions"] = metric_insertions
    if near_duplicate_rejections:
        report["near_duplicate_rejections"] = near_duplicate_rejections
    if _split_proposal is not None:
        report["reserved_node_reuses"] = reserved_node_reuses
        report["staged_point_insertions"] = insertions + reserved_node_reuses
        report["refused_shared_edges"] = sorted(refused_shared_edges)
    if growth_limit is not None:
        report['physical_growth_frontier'] = dict(limit=growth_limit,
            rounds=growth_frontier_rounds,proposals=growth_proposals,insertions=growth_insertions)
    if short_edge_offcentre:
        report['short_edge_offcentre'] = True
    if owner_xyz_cache is not None:
        report['owner_xyz_cache'] = owner_xyz_cache.receipt()
    if owner_metric_encroachment:
        report['owner_metric_encroachment'] = True
    native_diagnostics["native_v2"] = report
    return PlanarTriangulation(
        points=points, triangles=triangles, segments=topology.constraint_edges,
        boundary_segments=triangulation.boundary_segments,
        mandatory_segments=triangulation.mandatory_segments,
        outer_loop=triangulation.outer_loop, hole_loops=triangulation.hole_loops,
        backend=triangulation.backend, requested_backend=triangulation.requested_backend,
        selected_backend=triangulation.selected_backend, actual_backend=triangulation.actual_backend,
        fallback_reason=triangulation.fallback_reason, native_diagnostics=native_diagnostics,
        protected_node_rows=triangulation.protected_node_rows,
    ), report

