"""Independent O(N+E) validation for PQ-M1 planar quad results."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence, Tuple

import numpy as np

from ..errors import MeshError
from ..triangulation import orient2d
from ._corner_batch import GUARD, corners, quad_margin
from .front import edge_key
from .quality_gate import (RELATIVE_EPS, QUAD_FIRST_Q4_POLICY, QUAD_FIRST_T3_MIN_ANGLE, corner_metrics,
                           policy_record, quad_metrics_violation, triangle_metrics_violation,
                           validate_triangle_angle_rule)
from .seed import PlanarQuadSeed
from .state import QuadMeshState, View

__all__ = ["QuadQualityRejected", "QuadValidationReport", "validate_planar_quad_result"]


class QuadQualityRejected(MeshError):
    """A final quad-first element violates the published shape gates."""


def _cell_refusal(error: MeshError, points: Sequence[Any]) -> MeshError:
    """Attach the failing cell's face-chart corners (``cell_uv``) for caller diagnostics."""
    error.cell_uv = tuple(tuple(float(value) for value in point) for point in points)
    return error


@dataclass(frozen=True)
class QuadValidationReport:
    face: int
    node_count: int
    quad_count: int
    tri_count: int
    q4_count_fraction: float
    q4_area_fraction: float
    n_eq: float
    cell_area_sum: float
    reference_area: float
    area_ratio: float
    min_cell_area: float
    boundary_edge_count: int
    interior_edge_count: int
    min_q4_scaled_jacobian: float | None = None
    max_q4_angle: float | None = None
    min_t3_angle: float | None = None
    t3_angle_warning_count: int = 0
    t3_angle_warning_cells: tuple[int, ...] = ()
    t3_minimum_angle: float = QUAD_FIRST_T3_MIN_ANGLE
    t3_angle_action: str = "error"

    def to_dict(self) -> dict[str, Any]:
        return {
            "face": self.face,
            "node_count": self.node_count,
            "quad_count": self.quad_count,
            "tri_count": self.tri_count,
            "q4_count_fraction": self.q4_count_fraction,
            "q4_area_fraction": self.q4_area_fraction,
            "n_eq": self.n_eq,
            "cell_area_sum": self.cell_area_sum,
            "reference_area": self.reference_area,
            "area_ratio": self.area_ratio,
            "min_cell_area": self.min_cell_area,
            "boundary_edge_count": self.boundary_edge_count,
            "interior_edge_count": self.interior_edge_count,
            "min_q4_scaled_jacobian": self.min_q4_scaled_jacobian,
            "max_q4_angle": self.max_q4_angle,
            "min_t3_angle": self.min_t3_angle,
            "t3_angle_warning_count": self.t3_angle_warning_count,
            "t3_angle_warning_cells": list(self.t3_angle_warning_cells),
            "quality_gates": policy_record(self.t3_minimum_angle, self.t3_angle_action),
        }


def _position(state, node: int) -> tuple[float, float]:
    try:
        pos = state.position(int(node))
    except Exception as exc:
        raise MeshError(f"cell references unknown node {node}") from exc
    if len(pos) != 2:
        raise MeshError(f"node {node} does not have two chart coordinates")
    x, y = float(pos[0]), float(pos[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        raise MeshError(f"node {node} has non-finite coordinates")
    return x, y


def _signed_area(points: Sequence[Tuple[float, float]]) -> float:
    ox, oy = points[0]
    return 0.5 * sum(
        (points[i][0] - ox) * (points[i+1][1] - oy)
        - (points[i+1][0] - ox) * (points[i][1] - oy)
        for i in range(1, len(points)-1)
    )


def _lengths(points: Sequence[Tuple[float, float]]) -> list[float]:
    count = len(points)
    return [
        float(np.hypot(points[(i + 1) % count][0] - points[i][0],
                       points[(i + 1) % count][1] - points[i][1]))
        for i in range(count)
    ]


def _positive_area(points: Sequence[Tuple[float, float]]) -> bool:
    """Scale-free positive-area test (absolute ``EPS`` was unit-dependent)."""
    return _signed_area(points) > RELATIVE_EPS * max(_lengths(points)) ** 2


def _strict_ccw_quad(points: Sequence[Tuple[float, float]]) -> bool:
    if len(points) != 4 or not _positive_area(points):
        return False
    lengths = _lengths(points)
    return all(
        orient2d(points[i], points[(i + 1) % 4], points[(i + 2) % 4])
        > RELATIVE_EPS * lengths[i] * lengths[(i + 1) % 4]
        for i in range(4)
    )


_FEWEST = 32  # cells of one kind for which a batch is worth its overhead
_Point = Tuple[float, float]


class _ClearCells:
    """Cells that pass every shape test by a margin, found in one batch per kind.

    The other cells, and every refusal, warning and tie, are left to the scalar
    code.  ``area`` holds the exact values of :func:`_signed_area`.
    """

    def __init__(self, cells: Sequence[tuple[int, tuple[int, ...], str]],
                 where: dict[int, _Point], t3_minimum_angle: float) -> None:
        self.area: dict[int, float] = {}
        self._near: dict[str, list[Sequence[_Point]]] = {"Q4": [], "T3": []}
        for kind, count in (("Q4", 4), ("T3", 3)):
            chosen = [(cid, body) for cid, body, found in cells
                      if found == kind and len(body) == count and all(n in where for n in body)]
            if len(chosen) >= _FEWEST:
                corner = [[where[node] for node in body] for _cid, body in chosen]
                with np.errstate(all="ignore"):
                    self._decide(kind, [cid for cid, _body in chosen], corner, t3_minimum_angle)

    def _decide(self, kind, ids, corner, t3_minimum_angle) -> None:
        points = np.array(corner, dtype=np.float64)
        found = corners(points)
        x, y = (points - points[:, :1]).transpose(2, 0, 1)
        area = x[:, 1] * y[:, 2] - x[:, 2] * y[:, 1]
        if kind == "Q4":
            area = area + (x[:, 2] * y[:, 3] - x[:, 3] * y[:, 2])
            passed = quad_margin(found, QUAD_FIRST_Q4_POLICY) > GUARD
        else:
            # Smaller sines cost the arc cosine its digits.
            passed = (found.sine > 1.0e-3) & (found.smallest - t3_minimum_angle > 360.0 * GUARD)
        area = 0.5 * area
        # Corners that all turn left by this much imply the tests for area and convexity.
        # Some NumPy builds divide and square the components in ``hypot``; the
        # caller may have asked for an error where the scalar call underflows.
        clear = passed & found.sized & found.quiet
        if not clear.any():
            return
        self.area.update(
            (cid, value) for cid, value, good in zip(ids, area.tolist(), clear.tolist()) if good)
        # The scalar code gives the published extremes, for the cells that can hold them.
        near = found.smallest <= found.smallest[clear].min() + 360.0 * GUARD
        if kind == "Q4":
            near = ((found.sine <= found.sine[clear].min() + GUARD)
                    | (found.largest >= found.largest[clear].max() - 360.0 * GUARD))
        self._near[kind] = [corner[row] for row in np.flatnonzero(clear & near).tolist()]

    def metrics(self, kind: str) -> list[tuple[float, float, float, float]]:
        """Scalar metrics of clear cells, including all that hold a published extreme."""
        return [corner_metrics(points) for points in self._near[kind]]


class _CellSubset:
    """The part of a candidate that a coordinate-only edit can invalidate."""

    def __init__(self, view: View, cells: Sequence[int]) -> None:
        self.cells = cells
        self.nodes = sorted({node for cell in cells for node in view.cell(cell)})
        self.position, self.cell, self.cell_kind = view.position, view.cell, view.cell_kind


class PlanarMoveCheck:
    """Pass or fail of the full validation for successive candidates of one state.

    Every per-cell test reads only that cell's corners, and moving nodes leaves
    connectivity alone.  Once the resident mesh is known to pass, a candidate
    that only moves nodes can therefore fail only at the cells around them.
    Anything else gets the full validation.  Report values are not provided,
    and the first refusal may name another cell than the full validation would.
    """

    def __init__(self, state: Any, *, t3_minimum_angle: float, t3_angle_action: str) -> None:
        self._state = state
        self._rule = dict(t3_minimum_angle=t3_minimum_angle, t3_angle_action=t3_angle_action)
        self._passed: int | None = None  # generation at which the resident mesh passed
        self._checked: int | None = None  # generation under the last passing candidate

    def __call__(self, view: View) -> None:
        """Raise as the full validation does unless the candidate is valid."""
        state = self._state
        self._checked = None
        candidate: Any = view
        if type(state) is QuadMeshState and type(view) is View and view.base is state:
            delta = view.delta
            if self._passed == state.generation and not (
                delta.add_nodes or delta.remove_nodes or delta.add_cells or delta.remove_cells
            ):
                cells = sorted({cell for node in delta.move_nodes for cell in state.cells_at(node)})
                candidate = _CellSubset(view, cells) if cells else None
            if candidate is not None:
                validate_planar_quad_result(candidate, **self._rule)
            self._checked = state.generation
        else:
            validate_planar_quad_result(candidate, **self._rule)

    def committed(self) -> None:
        """Record that the candidate which just passed is now the resident mesh."""
        generation = self._state.generation
        known = self._checked is not None and generation == self._checked + 1
        self._passed = generation if known else None
        self._checked = None


def validate_planar_quad_result(
    state,
    *,
    face: int = 0,
    reference_area: float | None = None,
    seed: PlanarQuadSeed | None = None,
    t3_minimum_angle: float = QUAD_FIRST_T3_MIN_ANGLE,
    t3_angle_action: str = "error",
) -> QuadValidationReport:
    """Validate the resident final state without coordinate welding or O(N^2) scans."""
    t3_minimum_angle, t3_angle_action = validate_triangle_angle_rule(
        t3_minimum_angle, t3_angle_action,
    )
    if reference_area is not None and (
        not np.isfinite(float(reference_area)) or float(reference_area) <= 0.0
    ):
        raise MeshError("reference_area must be positive and finite")

    where = {int(node): _position(state, int(node)) for node in state.nodes}

    seen_bodies: set[tuple[int, ...]] = set()
    incidence: dict[tuple[int, int], int] = {}
    quad_count = tri_count = 0
    quad_area = tri_area = 0.0
    cell_areas: list[float] = []
    q4_metrics: list[tuple[float, float, float, float]] = []
    t3_metrics: list[tuple[float, float, float, float]] = []
    angle_warning_count = 0
    angle_warning_cells: list[int] = []

    cells = [(cid, tuple(int(x) for x in state.cell(cid)), state.cell_kind(cid))
             for cid in sorted(int(item) for item in state.cells)]
    clear = _ClearCells(cells, where, t3_minimum_angle)
    for cid, body, kind in cells:
        expected = 4 if kind == "Q4" else 3 if kind == "T3" else 0
        if expected == 0:
            raise MeshError(f"cell {cid} has unsupported kind {kind!r}")
        if len(body) != expected or len(set(body)) != expected:
            raise MeshError(f"{kind} cell {cid} does not have {expected} distinct nodes")
        signature = tuple(sorted(body))
        if signature in seen_bodies:
            raise MeshError(f"duplicate active cell body at cell {cid}")
        seen_bodies.add(signature)
        points = None  # corners, for a cell that the batch left to the scalar code
        signed = clear.area.get(cid)
        if signed is None:
            points = [where[node] if node in where else _position(state, node) for node in body]
            signed = _signed_area(points)
        if kind == "Q4":
            if points is not None:
                if not _strict_ccw_quad(points):
                    raise _cell_refusal(MeshError(f"Q4 cell {cid} is not a simple strictly-positive quad"), points)
                metrics = corner_metrics(points)
                reason = quad_metrics_violation(metrics)
                if reason is not None:
                    raise _cell_refusal(QuadQualityRejected(f"Q4 cell {cid} {body!r}: {reason}"), points)
                q4_metrics.append(metrics)
            quad_count += 1
            quad_area += signed
        else:
            if points is not None:
                if not _positive_area(points):
                    raise _cell_refusal(MeshError(f"T3 cell {cid} is not positively oriented"), points)
                metrics = corner_metrics(points)
                reason = triangle_metrics_violation(metrics, t3_minimum_angle)
                if reason is not None and (t3_angle_action == "error" or
                                           reason == "triangle is not positively oriented"):
                    raise _cell_refusal(QuadQualityRejected(f"T3 cell {cid} {body!r}: {reason}"), points)
                t3_metrics.append(metrics)
                if reason is not None:
                    angle_warning_count += 1
                    if len(angle_warning_cells) < 20:
                        angle_warning_cells.append(cid)
            tri_count += 1
            tri_area += signed
        cell_areas.append(signed)
        for i in range(len(body)):
            edge = edge_key(body[i], body[(i + 1) % len(body)])
            incidence[edge] = incidence.get(edge, 0) + 1

    if not cell_areas:
        raise MeshError("face has no active cells")
    q4_metrics += clear.metrics("Q4")
    t3_metrics += clear.metrics("T3")
    for edge, count in incidence.items():
        if count not in (1, 2):
            raise MeshError(f"edge {edge} has nonmanifold active incidence {count}")

    expected_boundary: set[tuple[int, int]] | None = None
    if seed is not None:
        expected_boundary = {
            edge_key(int(raw[0]), int(raw[1]))
            for raw in seed.triangulation.boundary_segments
        }
        actual_boundary = {edge for edge, count in incidence.items() if count == 1}
        if actual_boundary != expected_boundary:
            missing = sorted(expected_boundary - actual_boundary)
            extra = sorted(actual_boundary - expected_boundary)
            raise MeshError(
                f"final boundary differs from canonical station boundary; missing={missing!r}, extra={extra!r}"
            )
        expected_interior_features = {
            edge_key(int(raw[0]), int(raw[1]))
            for raw in seed.triangulation.mandatory_segments
        }
        expected_nodes = {int(node) for node in seed.station_to_node.values()}
        expected_nodes.update(
            node for edge in expected_interior_features for node in edge
        )
        if set(state.protected_nodes) != expected_nodes:
            raise MeshError("protected seed-node ownership changed during PQ-M1")
        if set(state.protected_edges) != expected_boundary | expected_interior_features:
            raise MeshError("protected seed-edge ownership changed during PQ-M1")

    total = quad_area + tri_area
    if total <= 0.0:
        raise MeshError("face has no positive cell area")
    if reference_area is None:
        ratio = float("nan")
        reference = float("nan")
    else:
        reference = float(reference_area)
        ratio = total / reference
        tol = 5.0e-10 * reference
        if abs(total - reference) > tol:
            raise MeshError(
                f"cell area sum {total:g} does not match reference area {reference:g}"
            )

    total_cells = quad_count + tri_count
    boundary_count = sum(1 for count in incidence.values() if count == 1)
    return QuadValidationReport(
        face=int(face),
        node_count=len(state.nodes),
        quad_count=quad_count,
        tri_count=tri_count,
        q4_count_fraction=float(quad_count / total_cells),
        q4_area_fraction=float(quad_area / total),
        n_eq=float(quad_count + 0.5 * tri_count),
        cell_area_sum=float(total),
        reference_area=reference,
        area_ratio=float(ratio),
        min_cell_area=float(min(cell_areas)),
        boundary_edge_count=boundary_count,
        interior_edge_count=len(incidence) - boundary_count,
        min_q4_scaled_jacobian=min((found[2] for found in q4_metrics), default=None),
        max_q4_angle=max((found[1] for found in q4_metrics), default=None),
        min_t3_angle=min((found[0] for found in t3_metrics), default=None),
        t3_angle_warning_count=angle_warning_count,
        t3_angle_warning_cells=tuple(angle_warning_cells),
        t3_minimum_angle=t3_minimum_angle,
        t3_angle_action=t3_angle_action,
    )
