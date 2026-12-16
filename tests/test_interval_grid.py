"""Shared-span station invariants independent of support type."""
from collections import defaultdict

import numpy as np

from anymesher.quad._interval_grid import interval_axes


def _connect(links, first, second, a, b, c, d):
    links[first].append((second, a, b, c, d))
    links[second].append((first, c, d, a, b))


def test_reversed_partial_chain():
    links = defaultdict(list)
    _connect(links, 0, 1, .25, .75, 1., 0.)
    _connect(links, 1, 2, .5, 1., 0., 1.)
    _connect(links, 0, 3, .25, .75, 0., 1.)
    cuts = {0: [.25, .75], 1: [.5], 2: [.5]}
    profiles = {k: [np.full(5, 4.)] for k in links}
    profiles[2] = [np.full(8, 12.)]
    axes = interval_axes(links, profiles, cuts, 128, None)
    whole = np.asarray(axes[0])
    # High demand only on the common quarter of owner 0. There should
    # still be one cell on each unshared outer quarter.
    assert whole[1] == .25 and whole[-2] == .75
    assert len(axes[2]) == 13 and .375 in whole
    np.testing.assert_allclose(whole[1:-1], .75-.5*np.asarray(axes[1][::-1]), atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(whole[1:-1], .25+.5*np.asarray(axes[3]), atol=1.e-14, rtol=0.)
    np.testing.assert_allclose(whole[1:14], .5-.25*np.asarray(axes[2][::-1]), atol=1.e-14, rtol=0.)


def test_inconsistent_axis_scale_stops_within_budget():
    links = defaultdict(list)
    _connect(links, 0, 1, 0., 1., 0., 1.)
    _connect(links, 0, 1, 0., 1., 0., .999)
    stages = []
    assert interval_axes(links, {}, {1: [.999]}, 64, stages.append) == {}
    assert 1 <= len(stages) <= 33 and set(stages) == {"quad-first:surface-partition"}


def test_contradictory_orientation_declines_grid():
    links = defaultdict(list)
    _connect(links, 0, 1, 0., 1., 0., 1.)
    _connect(links, 0, 1, 0., 1., 1., 0.)
    assert interval_axes(links, {k: [np.ones(3)] for k in links}, {}, 64, None) == {}
