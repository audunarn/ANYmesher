"""Mesh quality metrics.

Two numbers matter for shells: aspect ratio and warp.  A stretched element loses
accuracy in bending along its long direction, and a non-planar quadrilateral has
no single plane for its bending kinematics to refer to, so both show up as
accuracy loss rather than as a failure -- which is why they are worth reporting
before a solve rather than diagnosing after one.

The thresholds are advisory and are stated in the warnings rather than enforced.
A quality metric that refused to produce a mesh would just be worked around.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from typing import Any, Dict, List, Tuple

import numpy as np

from .mesh import Mesh, _NATIVE_MESH_CLASS, _NATIVE_MESH_NAMESPACE

__all__ = ["MeshQuality", "ASPECT_RATIO_LIMIT", "WARP_LIMIT", "verify_mesh_quality"]

# Above this, bending accuracy along the long direction degrades noticeably.
ASPECT_RATIO_LIMIT = 5.0
# Out-of-plane corner deviation, normalized by mean edge length.
WARP_LIMIT = 0.05


@dataclass(frozen=True)
class MeshQuality:
    """Aspect ratio and warp over the shell elements of a mesh."""

    num_shell_elements: int
    max_aspect_ratio: float
    mean_aspect_ratio: float
    max_warp: float
    warnings: Tuple[str, ...] = ()
    min_scaled_jacobian: float = 1.0
    min_angle: float = 90.0
    max_angle: float = 90.0
    poor_element_ids: Tuple[int, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether every metric is inside its advisory limit."""

        return not self.warnings

    def as_dict(self) -> Dict[str, Any]:
        return {
            "num_shell_elements": self.num_shell_elements,
            "max_aspect_ratio": self.max_aspect_ratio,
            "mean_aspect_ratio": self.mean_aspect_ratio,
            "max_warp": self.max_warp,
            "min_scaled_jacobian": self.min_scaled_jacobian,
            "min_angle": self.min_angle,
            "max_angle": self.max_angle,
            "poor_element_ids": list(self.poor_element_ids),
            "warnings": list(self.warnings),
        }


# A scalar 3-vector norm takes the square root of a dot product. Axis
# reductions can round differently on oblique edges and flip a warning at a
# limit. Keep the scalar dot and inverse cosine, batching the cross products,
# differences and divisions that otherwise dispatch once per corner.
def _native_operations():
    # Compare with the implementing functions, not names copied by wrappers
    # installed before import. Unknown NumPy layouts keep scalar evaluation.
    try:
        from numpy._core import fromnumeric, multiarray, numeric, umath
        from numpy.linalg import _linalg

        return ((np.linalg, "norm", _linalg.norm),) + tuple(
            (np, name, getattr(implementation, name))
            for implementation, names in (
                (numeric, ("cross", "roll")),
                (multiarray, ("array", "asarray", "dot", "fromiter", "zeros")),
                (fromnumeric, ("all", "clip")),
                (umath, ("degrees", "arccos", "sqrt", "maximum", "isfinite", "absolute")),
            )
            for name in names
        )
    except (ImportError, AttributeError):
        return ()


_OPERATIONS = _native_operations()


def _batchable(mesh):
    if (not _OPERATIONS or type(mesh) is not _NATIVE_MESH_CLASS
            or Mesh is not _NATIVE_MESH_CLASS
            or len(vars(Mesh)) != len(_NATIVE_MESH_NAMESPACE)
            or any(vars(Mesh).get(k) is not v for k, v in _NATIVE_MESH_NAMESPACE)
            or "corners_of" in vars(mesh)
            or type(mesh.nodes) is not dict or type(mesh.tris) is not dict
            or type(mesh.quads) is not dict or len(mesh.tris) + len(mesh.quads) < 32
            or len(mesh.nodes) > 8 * (len(mesh.tris) + len(mesh.quads))
            or any(getattr(module, name) is not op for module, name, op in _OPERATIONS)):
        return False
    # Leave custom producers, unusual coordinates and invalid inputs on
    # the original path with their original read and exception order.
    if not all(type(k) is int and type(p) is np.ndarray and p.shape == (3,)
               and p.dtype == np.float64 and p.flags.c_contiguous
               for k, p in mesh.nodes.items()):
        return False
    if not all(type(k) is int and type(cell) is tuple and len(cell) in widths
               and all(type(n) is int and n in mesh.nodes for n in cell)
               for elements, widths in ((mesh.quads, (4, 8)), (mesh.tris, (3, 6)))
               for k, cell in elements.items()):
        return False
    if not mesh.tris.keys().isdisjoint(mesh.quads):
        return False
    # Bound the exponents before any subtractions or products. Even the
    # square of a cross product of two adjacent-float differences fits.
    points = iter(mesh.nodes.values())
    while block := tuple(islice(points, 1024)):
        xyz = np.asarray(block)
        if not np.isfinite(xyz).all():
            return False
        xyz = np.absolute(xyz)
        if not np.all((xyz == 0.) | ((xyz >= 2.**-100) & (xyz <= 2.**100))):
            return False
    return True


def _dots(first, second):
    return np.fromiter((a.dot(b) for a, b in zip(first.reshape(-1, 3), second.reshape(-1, 3))),
                       dtype=np.float64, count=first.size // 3).reshape(first.shape[:-1])


def _norms(rows):
    return np.sqrt(_dots(rows, rows))


def _batch_metrics(mesh):
    aspects, warps, jacobians, minima, maxima, element_ids = [], [], [], [], [], []
    for elements, corners in ((mesh.quads, 4), (mesh.tris, 3)):
        keys = iter(elements)
        while ids := tuple(islice(keys, 512)):
            xyz = np.asarray([[mesh.nodes[n] for n in elements[k][:corners]] for k in ids])
            following = np.roll(xyz, -1, axis=1) - xyz
            previous = np.roll(xyz, 1, axis=1) - xyz
            lengths = _norms(following)
            aspect = lengths.max(axis=1) / np.maximum(lengths.min(axis=1), 1.e-15)
            denom = np.maximum(np.roll(lengths, 1, axis=1) * lengths, 1.e-30)
            normals = np.cross(following, previous)
            jac = (_norms(normals) / denom).min(axis=1)
            cosines = np.clip(_dots(previous, following) / denom, -1., 1.)
            angles = np.fromiter((np.degrees(np.arccos(float(c))) for c in cosines.flat),
                                 dtype=np.float64, count=cosines.size).reshape(cosines.shape)
            warp = np.zeros(len(ids))
            if corners == 4:
                raw = np.cross(following[:, 0], xyz[:, 2] - xyz[:, 0])
                norm = _norms(raw)
                valid = norm > 1.e-15
                unit = raw[valid] / norm[valid, None]
                dist = np.absolute(_dots(previous[valid, 0], unit))
                # Python sum of four floats uses compensated summation.
                warp[valid] = dist / [max(sum(row) / 4., 1.e-15)
                                      for row in lengths[valid].tolist()]
            aspects.extend(aspect.tolist())
            warps.extend(warp.tolist())
            jacobians.extend(jac.tolist())
            minima.extend(angles.min(axis=1).tolist())
            maxima.extend(angles.max(axis=1).tolist())
            element_ids.extend(ids)
    return aspects, warps, jacobians, minima, maxima, element_ids


def _scalar_metrics(mesh):
    aspect_ratios: List[float] = []
    warps: List[float] = []
    scaled_jacobians: List[float] = []
    minimum_angles: List[float] = []
    maximum_angles: List[float] = []
    element_ids: List[int] = []

    for element_id in mesh.quads:
        # Corners only: a mid-side node does not describe the element's shape,
        # and including one would report a quadratic element as twice as fine.
        corner_coords = np.array([mesh.nodes[node] for node in mesh.corners_of(element_id)])

        e1 = corner_coords[1] - corner_coords[0]
        e2 = corner_coords[2] - corner_coords[1]
        e3 = corner_coords[3] - corner_coords[2]
        e4 = corner_coords[0] - corner_coords[3]

        lengths = [
            float(np.linalg.norm(e1)),
            float(np.linalg.norm(e2)),
            float(np.linalg.norm(e3)),
            float(np.linalg.norm(e4)),
        ]
        aspect_ratios.append(max(lengths) / max(min(lengths), 1.0e-15))

        # Warp is the fourth corner's distance from the plane of the first three,
        # normalized by mean edge length so it is dimensionless.
        n_raw = np.cross(e1, corner_coords[2] - corner_coords[0])
        n_norm = float(np.linalg.norm(n_raw))
        if n_norm > 1.0e-15:
            n = n_raw / n_norm
            d = abs(float(np.dot(corner_coords[3] - corner_coords[0], n)))
            warps.append(d / max(sum(lengths) / 4.0, 1.0e-15))
        else:
            warps.append(0.0)
        angles = []
        jacobians = []
        for corner in range(4):
            previous = corner_coords[(corner - 1) % 4] - corner_coords[corner]
            following = corner_coords[(corner + 1) % 4] - corner_coords[corner]
            denominator = max(float(np.linalg.norm(previous) * np.linalg.norm(following)), 1.0e-30)
            cosine = float(np.clip(np.dot(previous, following) / denominator, -1.0, 1.0))
            angles.append(float(np.degrees(np.arccos(cosine))))
            jacobians.append(float(np.linalg.norm(np.cross(following, previous))) / denominator)
        scaled_jacobians.append(min(jacobians))
        minimum_angles.append(min(angles))
        maximum_angles.append(max(angles))
        element_ids.append(int(element_id))

    for element_id in mesh.tris:
        corner_coords = np.array([mesh.nodes[node] for node in mesh.corners_of(element_id)])
        lengths = [
            float(np.linalg.norm(corner_coords[1] - corner_coords[0])),
            float(np.linalg.norm(corner_coords[2] - corner_coords[1])),
            float(np.linalg.norm(corner_coords[0] - corner_coords[2])),
        ]
        aspect_ratios.append(max(lengths) / max(min(lengths), 1.0e-15))
        # A triangle is planar by definition, so it contributes no warp.  It is
        # still appended, so the mean is over every shell element rather than
        # over an arbitrary subset.
        warps.append(0.0)
        angles = []
        jacobians = []
        for corner in range(3):
            previous = corner_coords[(corner - 1) % 3] - corner_coords[corner]
            following = corner_coords[(corner + 1) % 3] - corner_coords[corner]
            denominator = max(float(np.linalg.norm(previous) * np.linalg.norm(following)), 1.0e-30)
            cosine = float(np.clip(np.dot(previous, following) / denominator, -1.0, 1.0))
            angles.append(float(np.degrees(np.arccos(cosine))))
            jacobians.append(float(np.linalg.norm(np.cross(following, previous))) / denominator)
        scaled_jacobians.append(min(jacobians))
        minimum_angles.append(min(angles))
        maximum_angles.append(max(angles))
        element_ids.append(int(element_id))

    return aspect_ratios, warps, scaled_jacobians, minimum_angles, maximum_angles, element_ids


def verify_mesh_quality(mesh: Mesh) -> MeshQuality:
    """Measure aspect ratio and warp over every shell element."""

    measure = _batch_metrics if _batchable(mesh) else _scalar_metrics
    (aspect_ratios, warps, scaled_jacobians, minimum_angles,
     maximum_angles, element_ids) = measure(mesh)
    shell_count = len(aspect_ratios)
    warnings: List[str] = []
    max_ar = float(np.max(aspect_ratios)) if aspect_ratios else 1.0
    mean_ar = float(np.mean(aspect_ratios)) if aspect_ratios else 1.0
    max_warp = float(np.max(warps)) if warps else 0.0
    min_jacobian = float(np.min(scaled_jacobians)) if scaled_jacobians else 1.0
    min_angle = float(np.min(minimum_angles)) if minimum_angles else 90.0
    max_angle = float(np.max(maximum_angles)) if maximum_angles else 90.0
    poor_ids = tuple(
        sorted(
            element_id
            for element_id, aspect, warp, jacobian in zip(
                element_ids, aspect_ratios, warps, scaled_jacobians
            )
            if aspect > ASPECT_RATIO_LIMIT or warp > WARP_LIMIT or jacobian <= 0.0
        )
    )

    if max_ar > ASPECT_RATIO_LIMIT:
        warnings.append(
            f"High aspect ratio detected (max AR = {max_ar:.2f}). "
            "Highly stretched elements can reduce solver accuracy. Consider refining the mesh divisions."
        )
    if max_warp > WARP_LIMIT:
        warnings.append(
            f"Significant element warp detected (max warp = {max_warp:.4f}). "
            "Warped shell elements can lose accuracy. Ensure plate geometries are flat or sufficiently refined."
        )

    return MeshQuality(
        num_shell_elements=shell_count,
        max_aspect_ratio=max_ar,
        mean_aspect_ratio=mean_ar,
        max_warp=max_warp,
        warnings=tuple(warnings),
        min_scaled_jacobian=min_jacobian,
        min_angle=min_angle,
        max_angle=max_angle,
        poor_element_ids=poor_ids,
    )
