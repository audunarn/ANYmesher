"""Broad-phase skips preserve exact intersections, topology and work."""
from fractions import Fraction
from itertools import product

import numpy as np
import pytest

from anymesher import _smart_mapped_prototype as smart
from anymesher.errors import MeshError
from anymesher.triangulation import _proper_intersection


def _exact(a, b, c, d):
    a, b, c, d = (tuple(map(Fraction, p)) for p in (a, b, c, d))

    def det(p, q, r):
        return (q[0]-p[0])*(r[1]-p[1]) - (q[1]-p[1])*(r[0]-p[0])

    def on(p, q, r):
        return (det(p, q, r) == 0
                and all(min(x, y) <= z <= max(x, y) for x, y, z in zip(p, q, r)))

    proper = det(a, b, c)*det(a, b, d) < 0 and det(c, d, a)*det(c, d, b) < 0
    contacts = {r for r in (a, b, c, d) if on(a, b, r) and on(c, d, r)}
    return proper, proper or bool(contacts), len({a, b} & {c, d}) == len(contacts) == 1


def test_closed_boxes_and_shared_endpoints_use_exact_signs():
    # Include reverse, vertical, collapsed, collinear and subnormal segments.
    points = [(0., 0.), (0., 1.), (1., 0.), (2., 0.), (1., 1.), (1., 2.**-1074)]
    for group in product(points, repeat=4):
        proper, intersects, only_shared = _exact(*group)
        assert _proper_intersection(*group) == proper
        assert smart._intersects(*group) == intersects
        assert smart._touch_only_at_shared_endpoint(*group) == only_shared


@pytest.mark.parametrize("band", [True, False])
@pytest.mark.parametrize("oblique", [True, False])
def test_grid_prefilter_matches_full_scan_and_cancellation(monkeypatch, band, oblique):
    outer = ((0., 0.), (8., 0.), (8., 6.), (0., 6.))
    # A rim just outside a grid line still blocks its tolerance-near corners.
    hole = ((2.+1.e-13, 2.), (3., 2.), (3., 4.), (2.+1.e-13, 4.))
    if oblique:
        outer = ((-0., 0.), (8., 0.), (8., 4.), (8., 6.), (0., 6.), (0., 1.))
        inputs = (outer, (), (((0., 1.), (8., 4.)),))
    else:
        inputs = (outer, (hole,), ())
    phases = []
    result = smart.build_smart_mapped(*inputs, target_size=1., _opening_band=band,
                                      cancellation_check=phases.append)
    before = result.diagnostics["geometric_work"]
    # Remove only the broad-phase filter, retaining the original geometry tests.
    original = smart._barrier_bounds

    def always(*args):
        for a, b, *_ in original(*args):
            yield a, b, -np.inf, np.inf, -np.inf, np.inf

    monkeypatch.setattr(smart, "_barrier_bounds", always)
    reference_phases = []
    reference = smart.build_smart_mapped(*inputs, target_size=1., _opening_band=band,
                                         cancellation_check=reference_phases.append)
    assert phases == reference_phases
    assert before == reference.diagnostics["geometric_work"]
    for name in ("points", "quads", "triangles", "constraints", "outer_loop"):
        np.testing.assert_array_equal(getattr(result, name), getattr(reference, name))
    monkeypatch.setattr(smart, "_barrier_bounds", original)
    with pytest.raises(MeshError, match="geometric work budget"):
        smart.build_smart_mapped(*inputs, target_size=1., _opening_band=band,
                                 max_work=before-1)


@pytest.mark.parametrize("tip", [(1., 0.), (0., -0.), (1., -1.e-13)])
def test_native_validation_checks_nonshared_touching_rows(tip):
    from anymesher.triangulation import _PreparedPSLG, _strict_native_triangles

    # Isolate validation of two T3s, with their open edges already accounted for.
    # Independent IDs must still be checked at a T-junction, a duplicate endpoint
    # or a tolerance-near point on the other side of the long edge.
    points = np.array([(0., 0.), (2., 0.), (1., 1.), tip, (.5, -1.), (1.5, -1.),
                       (-1., -2.), (3., -2.), (3., 2.), (-1., 2.)])
    boundary = np.array([(0, 1), (0, 2), (1, 2), (3, 4), (3, 5), (4, 5)])
    prepared = _PreparedPSLG(points, np.arange(6, 10), (), boundary, boundary,
                             np.empty((0, 2), dtype=np.int64), 1.e-12)
    with pytest.raises(MeshError, match="crossing or overlapping edges"):
        _strict_native_triangles(points, np.array([(0, 1, 2), (3, 4, 5)], dtype=np.int64),
                                 prepared)


def test_native_validation_skips_only_shared_rows(monkeypatch):
    from anymesher import triangulation as tri

    points = np.array([(0., 0.), (1., 0.), (2., 0.), (2., 2.), (0., 2.)])
    cells = np.array([(0, 1, 4), (1, 2, 3), (1, 3, 4)], dtype=np.int64)
    prepared = tri._prepare_pslg(points, None, (), (), None)
    original = tri._proper_intersection

    def nonshared(a, b, c, d):
        assert not ({tuple(a), tuple(b)} & {tuple(c), tuple(d)})
        return original(a, b, c, d)

    monkeypatch.setattr(tri, "_proper_intersection", nonshared)
    made = tri._strict_native_triangles(prepared.points, cells, prepared)
    assert {frozenset(c) for c in made} == {frozenset(c) for c in cells}
