"""Compacting a trial never changes the area floor or neighborhood ordering."""
import numpy as np
import pytest

from anymesher import surface_mesh as surface
from test_native_quality_patch_reuse import bits, compiled, patch


def _padded():
    points, triangles = patch()
    # Start with a real star. Put the scale witnesses outside its connectivity.
    padding = np.tile((1., 1.), (300, 1))
    padding[-2:] = ((-1.e3, -2.), (2., 5.e3))
    points = np.vstack((points, padding))
    fixed = {0, 4, 15, 19, len(points)-1, len(points)-2}
    return points, triangles, fixed


@pytest.mark.parametrize("position", [(1., 1.), (1., 1.e-12), (8.e3, 1.)])
def test_local_report_bits_match_global_including_unused_extrema(position):
    compiled()
    points, triangles, fixed = _padded()
    bounds = surface._fixed_quality_extrema(points, fixed)
    indices, local = surface._compact_quality_patch(triangles, bounds[0])
    assert len(indices) < len(points) and not local.flags.writeable
    assert np.all(np.diff(indices) > 0)
    np.testing.assert_array_equal(indices[local], triangles)
    points[7] = position
    expected = surface._triangle_quality(points, triangles, _quality_patch={})
    actual = surface._triangle_quality(points[indices], local, _quality_patch={})
    assert bits(actual) == bits(expected)


def test_unwitnessed_extreme_does_not_enable_compaction():
    points, _, fixed = _padded()
    points[7] = (-2.e3, 1.)
    assert surface._fixed_quality_extrema(points, fixed) is None


def test_polish_uses_compact_trials_without_changing_result(monkeypatch):
    compiled()
    points, triangles, fixed = _padded()
    settings = surface.SurfaceMeshOptions(recombine=False, max_element_growth=1.1)
    candidate = surface._make_candidate(points, triangles, settings=settings)
    protected = np.array([(i, j) for i, j in zip(sorted(fixed), sorted(fixed)[1:])])
    calls = []
    compact = surface._compact_quality_patch

    def record(rows, extrema):
        indices, local = compact(rows, extrema)
        calls.append(len(indices))
        return indices, local

    monkeypatch.setattr(surface, "_compact_quality_patch", record)
    stats, other = {}, {}
    actual = surface._polish_quality_candidate(candidate, protected, np.empty((0, 2)), settings, stats)
    assert calls and max(calls) < len(points)
    monkeypatch.setattr(surface, "_fixed_quality_extrema", lambda *_: None)
    reference = surface._polish_quality_candidate(candidate, protected, np.empty((0, 2)), settings, other)
    assert stats == other
    assert bits(vars(actual)) == bits(vars(reference))
