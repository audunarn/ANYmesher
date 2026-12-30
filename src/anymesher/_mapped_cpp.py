"""Private adapter for the explicitly selected mapped C++ kernels."""

from math import prod

import numpy as np

from .errors import MeshError


def require():
    from . import native_cpp

    module = native_cpp._compiled
    names = ("mapped_demand", "mapped_coons", "mapped_offsets", "mapped_quality")
    if any(not callable(getattr(module, name, None)) for name in names):
        raise MeshError("mapped_kernel='native' requires a current ANYmesher extension. Rebuild it.")
    return module


def _unpack(raw, shape, dtype=np.float64):
    if type(raw) is not bytes or len(raw) != prod(shape) * np.dtype(dtype).itemsize:
        raise MeshError("invalid mapped kernel result size or type")
    values = np.frombuffer(raw, dtype=dtype).reshape(shape)
    if dtype == np.float64 and not np.isfinite(values).all():
        raise MeshError("nonfinite mapped kernel result")
    return values


def cumulative_demand(lengths, sizes):
    lengths = np.asarray(lengths, dtype=np.float64)
    sizes = np.asarray(sizes, dtype=np.float64)
    if lengths.ndim != 1 or lengths.shape != sizes.shape or not lengths.size:
        raise MeshError("inconsistent mapped sizing samples")
    raw = require().mapped_demand(lengths.tobytes(), sizes.tobytes())
    result = _unpack(raw, (len(lengths) + 1,))
    if result[0] != 0.0 or np.any(result[1:] < result[:-1]):
        raise MeshError("invalid mapped cumulative demand")
    return result


def coons_grid(side_a, side_b, side_c, side_d):
    sides = tuple(np.asarray(s, dtype=np.float64) for s in (side_a, side_b, side_c, side_d))
    if any(s.ndim != 2 or s.shape[1] != 3 or len(s) < 2 for s in sides):
        raise MeshError("mapped sides require XYZ stations")
    nu, nv = len(sides[0]), len(sides[1])
    if len(sides[2]) != nu or len(sides[3]) != nv:
        raise MeshError("opposite sides must have the same number of points")
    axes = (np.linspace(0.0, 1.0, nu), np.linspace(0.0, 1.0, nv))
    raw = require().mapped_coons(*(s.tobytes() for s in (*sides, *axes)))
    # Interior nodes are independently writable views into this array.
    return _unpack(raw, (nu, nv, 3)).copy()


def _layout(shape, step):
    if step not in (1, 2) or len(shape) != 2 or any(
        n < 2 or (n - 1) % step for n in shape
    ):
        raise MeshError("invalid mapped grid layout")
    return tuple((n - 1) // step for n in shape)


def connectivity(grid, step, start, stop):
    nu, nv = _layout(grid.shape, step)
    if not 0 <= start <= stop <= nu * nv or stop - start > 2048:
        raise MeshError("invalid mapped cell batch")
    raw = require().mapped_offsets(*grid.shape, step, start, stop - start)
    indices = _unpack(raw, (stop - start, 4 * step), np.int64)
    if np.any(indices < 0) or np.any(indices >= grid.size):
        raise MeshError("mapped offset outside station grid")
    # Check batch origin, winding and serendipity order before resolving IDs.
    rows, cols = np.divmod(np.arange(start, stop, dtype=np.int64), nv)
    stride = grid.shape[1]
    origin = step * (rows * stride + cols)
    delta = [0, step * stride, step * (stride + 1), step]
    if step == 2:
        delta.extend((stride, 2 * stride + 1, stride + 2, 1))
    if not np.array_equal(indices - origin[:, None], np.broadcast_to(delta, indices.shape)):
        raise MeshError("invalid mapped cell order")
    nodes = grid.reshape(-1)[indices]
    if np.any(nodes <= 0):
        raise MeshError("unassigned mapped station")
    return nodes


def corner_quality(grid, step):
    """Return area, aspect, min/max angles, Jacobian and warpage in cell order."""
    grid = np.asarray(grid, dtype=np.float64)
    if grid.ndim != 3 or grid.shape[2] != 3:
        raise MeshError("mapped quality requires an XYZ grid")
    shape = grid.shape[:2]
    nu, nv = _layout(shape, step)
    raw = require().mapped_quality(grid.tobytes(), *shape, step)
    return _unpack(raw, (nu * nv, 6))
