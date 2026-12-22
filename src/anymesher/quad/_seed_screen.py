"""Decision-identical screening for the adaptive interior seed.

The seed publishes chart coordinates only.  Physical positions and local sizes
decide whether a candidate is kept, through a few distance thresholds.  The
screen evaluates those distances in batches and settles a candidate only when
every deciding comparison is outside a guard band that covers the rounding
differences between batched and one-row evaluation.  Anything closer is
reported as undecided and the caller replays its original scalar predicate, so
the accepted points and their order do not depend on this module.

The screen declines (and the scalar code runs) for custom domains or size
fields, for magnitudes whose squares could overflow or underflow, and whenever
batched work fails in any way: it runs ahead of the scalar code, which must be
the one to report an error, after its own cancellation polls.

Scope of the guarantee (owner decision, 2026-12-22): identical points, order,
refusals and cancellation polls for well-formed inputs as the public mesher
builds them, including cancellation, source geometry changed by a callback,
extreme magnitudes and NaN.  Not covered: subnormal coordinates with underflow
set to raise, size fields changed during the call or with replaced internals,
overridden geometry methods, malformed point, triangle or ring rows, and
non-numeric sizes.
"""
from __future__ import annotations

from math import floor

import numpy as np
from anygeometry.surfaces import Cylinder, _evaluate_surface_many

from ..errors import MeshError
from ..refinement import SizeField
from .domain import CylindricalQuadDomain, PlanarQuadDomain

_RELATIVE_BAND = 1.0e-9   # of the largest local size
_ABSOLUTE_BAND = 1.0e-12  # of the coordinate scale (several thousand ulps)
_PAIR_CHUNK = 1_000_000
_CELL_LIMIT = 4_000_000
_LARGEST, _SMALLEST = 1.0e100, 1.0e-100  # squares stay normal floats
_SIZE_AT = SizeField.size_at

REJECT, KEEP, UNDECIDED = 0, 1, 2


def _strict_arithmetic():
    """Raise where scalar code could warn; only used under ``_plain_errors``."""
    return np.errstate(divide="raise", over="raise", invalid="raise", under="ignore")


def error_state():
    return np.geterr(), np.geterrcall()


def _plain_errors():
    """Whether skipped scalar arithmetic could not have been noticed by the caller."""
    settings = np.geterr()
    return settings["under"] == "ignore" and all(
        value in ("ignore", "warn") for value in settings.values())


def _bound_face(domain):
    """The live face behind a cylinder chart; raises when its binding is stale."""
    chart = domain.chart
    chart._current()
    geometry = chart.face_chart.geometry
    owner = geometry.source if callable(getattr(geometry, "assert_current", None)) else geometry
    return owner.faces[chart.face_chart.face_id]


def _source_state(domain):
    """Everything a scalar lift or distance reads that a poll could change.

    A staged topology transaction can replace a face without advancing the
    revision, so the (immutable) face and surface objects are compared too.
    """
    errors = error_state()
    if type(domain) is PlanarQuadDomain:
        return errors  # an immutable frame: it never reads the source again
    face = _bound_face(domain)
    return errors, face, face.surface, face.parameterization


def _same_state(first, second):
    if type(first) is not type(second) or len(first) != len(second):
        return False
    if len(first) == 2:
        return first[0] == second[0] and first[1] is second[1]
    return _same_state(first[0], second[0]) and all(
        a is b for a, b in zip(first[1:], second[1:]))


def lift_rows(domain, uv):
    """``(positions, valid, scale)`` for chart rows, or ``None`` when unsupported.

    ``valid`` is false for rows outside a cylinder's bound patch, the only
    lift refusal the seed skips.  Every other refusal returns ``None`` so the
    scalar call reports it.
    """
    uv = np.asarray(uv, dtype=float).reshape((-1, 2))
    if type(domain) is PlanarQuadDomain:
        axes = [np.asarray(row, dtype=float) for row in (domain.origin, domain.x_hat, domain.y_hat)]
        try:
            with _strict_arithmetic():
                xyz = axes[0] + uv[:, :1] * axes[1] + uv[:, 1:] * axes[2]
        except FloatingPointError:
            return None
        valid = np.ones(len(uv), dtype=bool)
        extra = float(np.abs(axes[0]).max()) + (float(np.abs(uv).max()) if len(uv) else 0.0)
    elif type(domain) is CylindricalQuadDomain:
        chart = domain.chart
        try:
            face = _bound_face(domain)
            surface = face.surface
            if (chart.support_view is None and face.parameterization is not None
                    and face.parameterization is not surface):
                return None  # lifts follow the parameterization, not the support
            with _strict_arithmetic():
                parameters = uv / (chart.circumferential_length, chart.axial_length)
            valid = ((parameters >= 0.0) & (parameters <= 1.0)).all(axis=1)
            if type(surface) is not Cylinder:
                return None
            extra = (float(np.abs(surface.origin).max()) + abs(float(surface.radius))
                     + abs(float(surface.height)))
            xyz = np.zeros((len(uv), 3))
            if valid.any():
                with _strict_arithmetic():
                    xyz[valid] = chart.evaluate(uv[valid])
        except (MeshError, AttributeError, KeyError, TypeError, ValueError, FloatingPointError):
            return None
    else:
        return None
    # Written so that NaN fails every comparison.
    if not (extra < _LARGEST and (np.abs(uv) < _LARGEST).all() and (np.abs(xyz) < _LARGEST).all()):
        return None
    return xyz, valid, extra


def bound_lift(domain):
    """``domain.lift`` bit for bit, on the surface as it is now.

    Only for a domain ``lift_rows`` accepted, so a cylinder chart evaluates
    its support surface, which is immutable.
    """
    if type(domain) is PlanarQuadDomain:
        return domain.lift
    surface = _bound_face(domain).surface
    lengths = domain.chart.circumferential_length, domain.chart.axial_length

    def lift(point):
        parameters = np.asarray([[float(point[0]), float(point[1])]], dtype=float) / lengths
        return np.array(_evaluate_surface_many(surface, parameters)[0], dtype=float)

    return lift


def _cells(low, high, base, shape):
    """Flat cell keys of every box, with the box row each belongs to."""
    first = np.clip(low - base, 0, shape - 1)
    last = np.clip(high - base, 0, shape - 1)
    spans = last - first + 1
    counts = spans.prod(axis=1)
    if int(counts.sum()) > _CELL_LIMIT:
        return None
    rows = np.repeat(np.arange(len(low)), counts)
    offset = np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)
    keys = np.zeros(len(rows), dtype=np.int64)
    for axis in range(3):
        span = spans[rows, axis]
        keys = keys * shape[axis] + first[rows, axis] + offset % span
        offset = offset // span
    return keys, rows


class SeedScreen:
    """Boundary clearance in batches, then sequential spacing in plain floats."""

    def __init__(self, domain, rings, target_size, size_field, field_scale, clearance):
        self.domain = domain
        self.target = float(target_size)
        self.field = size_field
        self.field_scale = field_scale
        self.clearance = clearance
        self.cells: dict[tuple[int, int, int], list[tuple[float, float, float, float]]] = {}
        self.ready = False
        try:
            self.state = _source_state(domain)
            if not _plain_errors():
                return
            with _strict_arithmetic():
                self._bind(domain, rings, size_field, field_scale)
        except Exception:  # speculative: the scalar code reports its own error
            self.ready = False

    def _bind(self, domain, rings, size_field, field_scale):
        if size_field is not None and (
                type(size_field) is not SizeField or "size_at" in vars(size_field)
                or SizeField.size_at is not _SIZE_AT):
            return
        rows = [np.asarray(ring, dtype=float).reshape((-1, 2)) for ring in rings]
        made = lift_rows(domain, np.concatenate(rows))
        if made is None or not made[1].all():
            return
        xyz, _, extra = made
        cuts = np.cumsum([len(row) for row in rows])[:-1]
        self.original_lift = bound_lift(domain)
        self.start = xyz
        self.end = np.concatenate([np.roll(ring, -1, axis=0) for ring in np.split(xyz, cuts)])
        self.scale = extra + float(np.abs(xyz).max())
        # Local sizes never exceed this, so one reach serves every candidate.
        self.largest = max(self.target, (field_scale * float(size_field.target_size)
                                         if size_field is not None else 0.0))
        self.band = _RELATIVE_BAND * self.largest + _ABSOLUTE_BAND * self.scale
        # A band that is not small against the sizes would decide nothing.
        self.ready = (_SMALLEST < self.largest < _LARGEST
                      and self.band < 1.0e-3 * self.largest)

    def unchanged(self):
        """Whether the source is still the one every screened position came from."""
        try:
            return _same_state(self.state, _source_state(self.domain))
        except Exception:  # stale binding: the scalar lift refuses it
            return False

    def errors(self):
        """The floating-point settings the screen was bound under."""
        settings = self.state[0] if type(self.domain) is PlanarQuadDomain else self.state[0][0]
        return np.errstate(**settings)

    def prepare(self, uv):
        """Rows ``(x, y, z, size, state)`` for candidates, or ``None``."""
        if not self.ready or not self.unchanged():
            return None
        try:
            with _strict_arithmetic():
                return self._prepare(uv)
        except Exception:  # speculative: the scalar code reports its own error
            return None

    def _prepare(self, uv):
        made = lift_rows(self.domain, uv)
        if made is None:
            return None
        xyz, valid, extra = made
        if len(xyz) and extra + float(np.abs(xyz).max()) > 4.0 * self.scale:
            return None
        sizes = np.full(len(xyz), self.target)
        if self.field is not None and len(xyz):
            for at in range(0, len(xyz), 4096):
                sizes[at:at + 4096] = self.field_scale * self.field.size_at(xyz[at:at + 4096])
        if not ((sizes > _SMALLEST) & (sizes <= self.largest * 1.000001)).all():
            return None
        state = self._boundary_state(xyz, sizes, valid)
        if state is None:
            return None
        return list(zip(*xyz.T.tolist(), sizes.tolist(), state.tolist())) if len(xyz) else []

    def _boundary_state(self, xyz, sizes, valid):
        state = np.where(valid, KEEP, REJECT)
        live = np.flatnonzero(valid)
        if not len(live):
            return state
        reach = 1.000002 * self.clearance * self.largest + 2.0 * self.band
        cell = 2.0 * reach
        points = np.floor(xyz[live] / cell)
        low = np.floor((np.minimum(self.start, self.end) - reach) / cell)
        high = np.floor((np.maximum(self.start, self.end) + reach) / cell)
        base = points.min(axis=0)
        shape = points.max(axis=0) - base + 1
        if float(shape.prod()) > 2.0 ** 60 or max(np.abs(low).max(), np.abs(high).max()) > 2.0 ** 60:
            return None
        base, shape = base.astype(np.int64), shape.astype(np.int64)
        low, high, points = (value.astype(np.int64) for value in (low, high, points))
        # Boxes that miss the candidates' extent altogether cannot matter.
        meets = ((high >= base) & (low < base + shape)).all(axis=1)
        segments = np.flatnonzero(meets)
        if not len(segments):
            return state
        made = _cells(low[segments], high[segments], base, shape)
        if made is None:
            return None
        keys, owner = made
        order = np.argsort(keys, kind="stable")
        keys, owner = keys[order], segments[owner[order]]
        relative = points - base
        wanted = (relative[:, 0] * shape[1] + relative[:, 1]) * shape[2] + relative[:, 2]
        first = np.searchsorted(keys, wanted, side="left")
        counts = np.searchsorted(keys, wanted, side="right") - first
        ends = np.cumsum(counts)
        begin = 0
        while begin < len(live):
            stop = max(begin + 1, int(np.searchsorted(
                ends, (ends[begin - 1] if begin else 0) + _PAIR_CHUNK, side="right")))
            many = counts[begin:stop]
            row = np.repeat(np.arange(begin, stop), many)
            if len(row):
                offset = np.arange(len(row)) - np.repeat(np.cumsum(many) - many, many)
                segment = owner[first[row] + offset]
                candidate = live[row]
                start = self.start[segment]
                direction = self.end[segment] - start
                away = xyz[candidate] - start
                length = np.einsum("ij,ij->i", direction, direction)
                at = np.einsum("ij,ij->i", away, direction)
                at = np.clip(np.divide(at, length, out=np.zeros_like(at), where=length > 0.0), 0.0, 1.0)
                away -= at[:, None] * direction
                gap = np.sqrt(np.einsum("ij,ij->i", away, away)) - self.clearance * sizes[candidate]
                state[candidate[np.abs(gap) <= self.band]] = UNDECIDED
                state[candidate[gap < -self.band]] = REJECT
            begin = stop
        return state

    def decide(self, row, *, coarse):
        """``REJECT``, ``KEEP`` or ``UNDECIDED`` against the points kept so far."""
        x, y, z, size, state = row
        if state == REJECT:
            return REJECT
        separation = 0.65
        if not coarse:
            margin = size - 0.999999 * self.target
            if abs(margin) <= _RELATIVE_BAND * self.target:
                return UNDECIDED
            if margin > 0.0:
                separation = 0.85
        cell, band = 1.75 * self.largest, self.band
        for ox, oy, oz, other in self.cells.get(
                (floor(x / cell), floor(y / cell), floor(z / cell)), ()):
            limit = separation * (size if size < other else other)
            squared = (x - ox) ** 2 + (y - oy) ** 2 + (z - oz) ** 2
            low, high = limit - band, limit + band
            if low > 0.0 and squared < low * low:
                return REJECT
            if squared <= high * high:
                state = UNDECIDED
        return state

    def keep(self, row):
        """Register an accepted candidate in every cell within reach of it."""
        x, y, z, size, _ = row
        cell, reach = 1.75 * self.largest, 0.86 * self.largest
        spans = [range(floor((value - reach) / cell), floor((value + reach) / cell) + 1)
                 for value in (x, y, z)]
        entry = (x, y, z, size)
        for i in spans[0]:
            for j in spans[1]:
                for k in spans[2]:
                    self.cells.setdefault((i, j, k), []).append(entry)


def screen_audit(domain, uv, triangles, target_size, aspect):
    """``(positions, suspect rows, distance band)`` for the reseed audit, or ``None``."""
    if not _plain_errors():
        return None
    try:
        with _strict_arithmetic():
            made = lift_rows(domain, uv)
            if (made is None or not made[1].all() or not _SMALLEST < target_size < _LARGEST
                    or triangles.ndim != 2 or triangles.shape[1] != 3
                    or triangles.min() < 0 or triangles.max() >= len(uv)):
                return None
            xyz, _, extra = made
            band = (_ABSOLUTE_BAND * (extra + float(np.abs(xyz).max()))
                    + _RELATIVE_BAND * float(target_size))
            return xyz, set(suspect_triangles(xyz, triangles, aspect).tolist()), band
    except Exception:  # speculative: the scalar code reports its own error
        return None


def suspect_triangles(xyz, triangles, aspect):
    """Rows whose longest-edge aspect may exceed ``aspect`` (a safe superset)."""
    p, q, r = (xyz[triangles[:, k]] for k in range(3))
    longest = np.max([np.einsum("ij,ij->i", d, d) for d in (q - p, r - q, p - r)], axis=0)
    double_area = np.linalg.norm(np.cross(q - p, r - p), axis=1)
    # The cross product loses up to coordinate-rounding times the edge length.
    slack = 1.0e-12 * (float(np.abs(xyz).max()) * np.sqrt(longest) + longest)
    sound = (longest > _SMALLEST ** 2) & (longest < (1.0 - 1.0e-9) * aspect * (double_area - slack))
    return np.flatnonzero(~sound)
