"""Refined quad source: strict profile controls, closed box, exact count/area/volume, refusal outside the admitted box."""
import numpy as np
import pytest

from anymesher.floating_quad_source import (FULL_PANEL_CEILING, PROFILE_NAME, QuadSourceError, build_wet_quad_source,
                                            full_panel_count, normalise_profile)

L, B, T = 60., 5., 1.


def plates(L=L, B=B, T=T, x0=0.):
    a, b, y0, y1 = x0, x0 + L, -B / 2, B / 2
    return [dict(label='bottom', polygon=[(a, y0, -T), (a, y1, -T), (b, y1, -T), (b, y0, -T)]),
            dict(label='port', polygon=[(a, y0, -T), (b, y0, -T), (b, y0, 0.), (a, y0, 0.)]),
            dict(label='starboard', polygon=[(a, y1, -T), (a, y1, 0.), (b, y1, 0.), (b, y1, -T)]),
            dict(label='aft', polygon=[(a, y0, -T), (a, y0, 0.), (a, y1, 0.), (a, y1, -T)]),
            dict(label='fore', polygon=[(b, y0, -T), (b, y1, -T), (b, y1, 0.), (b, y0, 0.)])]


def profile(resolution=(4, 3, 2), limit=2500):
    return dict(name=PROFILE_NAME, resolution=list(resolution), full_panel_limit=limit)


def test_exact_case_counts_area_volume_and_winding():
    built = build_wet_quad_source(plates(), profile((48, 32, 4)))
    v, f = built['vertices'], built['faces']
    assert len(f) == full_panel_count((48, 32, 4)) == 2176 == built['provenance']['full_panels']
    assert f.shape == (2176, 4) and all(len(set(row)) == 4 for row in f.tolist())
    from collections import Counter
    assert Counter(built['labels']) == {'bottom': 1536, 'port': 192, 'starboard': 192, 'aft': 128, 'fore': 128}
    a = v[f[:, 2]] - v[f[:, 0]]; b = v[f[:, 3]] - v[f[:, 1]]
    vector = .5 * np.cross(a, b)
    assert np.abs(vector.sum(axis=0)[:2]).max() < 1e-9
    assert np.linalg.norm(vector, axis=1).sum() == pytest.approx(L * B + 2 * L * T + 2 * B * T, rel=1e-13)
    centres = v[f].mean(axis=1)
    assert (centres * vector).sum() / 3 == pytest.approx(L * B * T, rel=1e-13)
    assert (v[:, 2] == 0.).sum() == 2 * (48 + 32) and v[:, 2].max() == 0.


def test_profile_controls_refuse_unknown_mutable_or_excess_values():
    assert normalise_profile(dict(profile(), resolution=(48, 32, 4)))['resolution'] == [48, 32, 4]
    for bad in (dict(profile(), extra=1), {k: v for k, v in profile().items() if k != 'resolution'}, dict(profile(), name='other'),
                dict(profile(), resolution=[4, 3]), dict(profile(), resolution=[4., 3, 2]), dict(profile(), resolution=[True, 3, 2]),
                dict(profile(), resolution=[0, 3, 2]), dict(profile(), full_panel_limit=FULL_PANEL_CEILING + 1),
                dict(profile(), full_panel_limit=2500.), profile((48, 32, 8)), profile((48, 32, 4), 2175), None):
        with pytest.raises(QuadSourceError):
            normalise_profile(bad)


def test_unsupported_hulls_are_refused_never_modified():
    base = plates()
    with pytest.raises(QuadSourceError, match='no wet plates'):
        build_wet_quad_source([], profile())
    with pytest.raises(QuadSourceError, match='exactly one bottom'):
        build_wet_quad_source(base[:-1], profile())
    with pytest.raises(QuadSourceError, match='distinct'):
        build_wet_quad_source(base + base[:1], profile())
    with pytest.raises(QuadSourceError, match='four finite corners'):
        build_wet_quad_source([dict(label='bottom', polygon=base[0]['polygon'][:3]), *base[1:]], profile())
    tilted = [dict(p, polygon=np.asarray(p['polygon']) @ np.array([[1, 0, 1e-4], [0, 1, 0], [-1e-4, 0, 1.]])) for p in base]
    with pytest.raises(QuadSourceError):
        build_wet_quad_source(tilted, profile())
    with pytest.raises(QuadSourceError, match='outward'):
        build_wet_quad_source([dict(base[0], polygon=base[0]['polygon'][::-1]), *base[1:]], profile())
    raised = [dict(p, polygon=np.asarray(p['polygon']) + (0., 0., .1)) for p in base]
    with pytest.raises(QuadSourceError, match='waterplane'):
        build_wet_quad_source(raised, profile())


def test_partial_plate_is_not_a_box_face():
    base = plates()
    short = np.array(base[1]['polygon']); short[short[:, 0] == L, 0] = 30.
    with pytest.raises(QuadSourceError, match='span the full'):
        build_wet_quad_source([base[0], dict(base[1], polygon=short), *base[2:]], profile())


def test_output_is_deterministic_and_keeps_world_position():
    a, b = build_wet_quad_source(plates(x0=7.), profile()), build_wet_quad_source(plates(x0=7.), profile())
    np.testing.assert_array_equal(a['vertices'], b['vertices'])
    np.testing.assert_array_equal(a['faces'], b['faces'])
    assert a['vertices'][:, 0].min() == 7. and a['vertices'][:, 0].max() == 67.
