"""Constraints on physical tensor proposals and free diagonal stations."""
from fractions import Fraction

import numpy as np
import pytest
from anygeometry import to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher._quadratic_material import align_oblique_stations
from nurbs_patch_fixtures import patch_model
from test_qf_nurbs_s0_characterisation import nurbs_patch
from test_qf_nurbs_s2_route import request


def test_oblique_station_representability():
    model, face = nurbs_patch(triangle=True)
    diagonal = model.edges[model.faces[face].loop[1].edge].curve
    raw = np.array([0., 1./3, 2./3, 1.])
    aligned = align_oblique_stations(diagonal, raw)
    assert np.all(np.diff(aligned) > 0.)
    assert len(aligned) == len(raw)
    for a, b in zip(aligned, aligned[1:]):
        for t in (a, .5*(a+b), b):
            assert Fraction(float(t))+Fraction(float(1.-t)) == 1
    adjacent = np.array([0., .5, np.nextafter(.5, 1.), 1.])
    assert align_oblique_stations(diagonal, adjacent) is adjacent
    axis = model.edges[model.faces[face].loop[0].edge].curve
    assert align_oblique_stations(axis, raw) is raw


@pytest.mark.parametrize("stage", ["NURBS tensor physical sizing", "NURBS tensor physical quality",
                                   "NURBS tensor strip sizing", "NURBS tensor component sizing"])
def test_sizing_cancellation(stage):
    m, _ = patch_model("warp_0.5")
    before = to_dict(m)
    stop = RuntimeError(stage)

    def cancel(name):
        if name == stage:
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, **request(
            element_policy="all-quad", target_size=.6, cancellation_check=cancel))
    assert caught.value is stop and before == to_dict(m)


def test_long_strip_counts_are_independent_of_traversal(monkeypatch):
    from types import SimpleNamespace
    from anymesher import _material_tensor_sizing as sizing
    from nurbs_patch_fixtures import bilinear

    plane = bilinear((0., 0., 0.), (0., 1., 0.), (1., 0., 0.), (1., 1., 0.))
    # Alternate local chart directions along a strip with 20 shared seams.
    charts = [(plane, {i: i%2, i+1: i%2, 100+2*i: 1-i%2, 101+2*i: 1-i%2})
              for i in range(21)]
    counts = {e: 3 for _, axes in charts for e in axes}
    counts[21] = 6
    bindings = [SimpleNamespace(chart=data, validate=lambda check: None) for data in charts]
    monkeypatch.setattr(sizing, "_axes", lambda model, b: b.chart)
    for order in (bindings, bindings[::-1]):
        proposed = sizing.tensor_divisions(None, order, counts, 1.5, None)
        assert proposed == {e: 6 if e < 100 else 4 for e in counts}


def test_unresolved_chart_only_discards_connected_proposals(monkeypatch):
    from types import SimpleNamespace
    from anymesher import _material_tensor_sizing as sizing
    from nurbs_patch_fixtures import PATCHES

    warp = PATCHES["warp_0.5"]()
    charts = [(warp, {0: 0, 1: 1, 2: 0, 3: 1}),
              (warp, {4: 0, 5: 1, 6: 0, 7: 1}),
              (warp, {7: 0, 8: 1, 9: 0, 10: 1})]
    seeds = dict.fromkeys(range(11), 2)
    seeds[8] = sizing._CELL_BUDGET
    bindings = [SimpleNamespace(chart=data, validate=lambda check: None) for data in charts]
    monkeypatch.setattr(sizing, "_axes", lambda model, b: b.chart)
    for order in (bindings, bindings[::-1]):
        proposed = sizing.tensor_divisions(None, order, seeds, 1.5, None)
        assert set(proposed) == {0, 1, 2, 3}
        assert min(proposed.values()) >= 10
