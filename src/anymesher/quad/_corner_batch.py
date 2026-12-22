"""Corner metrics of many cells at once, for deciding clear cases only.

The scalar :func:`~.quality_gate.corner_metrics` stays the definition.  These
values differ from it by rounding, so callers keep :data:`GUARD` away from
every limit and put the remaining cells to the scalar code.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np

GUARD = 1.0e-9  # relative; both evaluations are within a few units of 1e-16
SHORTEST, LONGEST = 1.0e-100, 1.0e100  # squares stay clear of underflow and overflow


class Corners(NamedTuple):
    sine: np.ndarray  # smallest corner scaled Jacobian of each cell
    smallest: np.ndarray  # corner angles in degrees; a reflex corner shows only in ``sine``
    largest: np.ndarray
    shortest: np.ndarray  # edge lengths
    longest: np.ndarray
    sized: np.ndarray  # lengths and their components are in the range that this module decides


def corners(points: np.ndarray) -> Corners:
    """Metrics of ``(cells, corners, 2)`` points; call with NumPy errors ignored."""
    after = np.roll(points, -1, axis=1) - points
    lengths = np.hypot(after[..., 0], after[..., 1])
    before = np.roll(after, 1, axis=1)
    products = np.roll(lengths, 1, axis=1) * lengths
    sine = (before[..., 0] * after[..., 1] - before[..., 1] * after[..., 0]) / products
    cosine = -(before[..., 0] * after[..., 0] + before[..., 1] * after[..., 1]) / products
    angle = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    shortest, longest = lengths.min(axis=1), lengths.max(axis=1)
    # Some NumPy builds divide and square the components in ``hypot``, which can
    # underflow where the caller's scalar call would report it.
    size = np.abs(after)
    level = ((size == 0.0) | (size > SHORTEST * longest[:, None, None])).all(axis=(1, 2))
    return Corners(sine.min(axis=1), angle.min(axis=1), angle.max(axis=1), shortest, longest,
                   (shortest > SHORTEST) & (longest < LONGEST) & level)


def quad_margin(found: Corners, policy) -> np.ndarray:
    """Distance to the nearest limit, in units of its own scale; positive passes."""
    return np.minimum.reduce((
        found.sine - policy.minimum_scaled_jacobian,
        (policy.maximum_angle - found.largest) / 360.0,
        (found.smallest - policy.minimum_angle) / 360.0,
        1.0 - found.longest / found.shortest / policy.maximum_aspect_ratio,
    ))
