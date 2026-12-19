"""Regression checks for sign-only UV trial admission."""
from fractions import Fraction
from itertools import permutations
import math

import numpy as np
import pytest

from anymesher import _physical_mixed_repair as repair
from anymesher.errors import MeshError
from test_physical_growth_retention import case
from test_targeted_physical_growth import jacobians


def _exact_sign(points, cell):
    a, b, c = [[Fraction(float(v)) for v in points[node]] for node in cell]
    det = (b[0]-a[0])*(c[1]-a[1]) - (b[1]-a[1])*(c[0]-a[0])
    return (det > 0) - (det < 0)


@pytest.mark.parametrize("scale", [2.**-1074, 2.**-600, 1., 2.**600, 2.**1022])
def test_signed_orientation_matches_rational_arithmetic(scale):
    for y in (scale, math.nextafter(scale, 0.), math.nextafter(scale, math.inf)):
        points = np.array(((-scale, -scale), (0., 0.), (scale, y)))
        with np.errstate(all="raise"):
            for cell in permutations(range(3)):
                assert repair._orientation_sign(points, cell) == _exact_sign(points, cell)


@pytest.mark.parametrize("bad, error", [(np.inf, OverflowError), (np.nan, ValueError)])
def test_nonfinite_trial_keeps_conversion_error(bad, error):
    points = np.array(((1., 0.), (1., 1.), (0., bad)))
    with pytest.raises(error):
        repair._orientation_sign(points, (0, 1, 2))


def test_degenerate_uv_refused_before_evaluating_chart():
    uv, cells, _, report, settings = case()
    uv[1] = uv[0]
    with pytest.raises(MeshError, match="nondegenerate source triangles"):
        repair.repair_mixed_core_coordinates(
            uv, cells, report.mesh, settings, lambda _: pytest.fail("chart evaluated"), ())


def test_trial_decisions_and_evaluation_order_match_exact_reference(monkeypatch):
    uv, cells, evaluate, report, settings = case()
    before = uv.tobytes()

    def run():
        diagnostics = {}
        calls = []

        def chart(rows):
            calls.append(rows.tobytes())
            return evaluate(rows)

        result, used, truncated = repair.repair_mixed_core_coordinates(
            uv, cells, report.mesh, settings, chart, (0, 2, 3, 5),
            evaluate_jacobians=jacobians, _diagnostics=diagnostics)
        assert used > 0 and uv.tobytes() == before
        return result.tobytes(), used, truncated, diagnostics, calls

    actual = run()
    monkeypatch.setattr(repair, "_orientation_sign", _exact_sign)
    assert actual == run()
