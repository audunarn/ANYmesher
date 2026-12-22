"""Batched validation publishes what the scalar loop publishes, refusals included."""
from __future__ import annotations

import math
import random

import numpy as np
import pytest

import anymesher.quad.validate as validate
from anymesher.errors import MeshError
from anymesher.quad.quality_gate import QUAD_FIRST_Q4_POLICY, corner_metrics
from anymesher.quad.state import Delta, QuadMeshState, View


def _decided(state, minimum=15.0):
    """Cells that the batch decides."""
    cells = [(cid, state.cell(cid), state.cell_kind(cid)) for cid in sorted(state.cells)]
    return set(validate._ClearCells(cells, dict(state.nodes), minimum).area)


def _strip(shapes, *, gap=0.0):
    """Separate cells side by side, one per list of corners."""
    nodes, cells = {}, {}
    for index, shape in enumerate(shapes):
        body = []
        for x, y in shape:
            body.append(len(nodes))
            nodes[len(nodes)] = (x + index * gap, y)
        cells[index] = tuple(body)
    return QuadMeshState(nodes, cells)


def _random_shapes(seed, count=120, spread=0.18):
    rng, shapes = random.Random(seed), []
    for _ in range(count):
        corners = [(0, 0), (1, 0), (1, 1), (0, 1)]
        if rng.random() < 0.5:
            corners = corners[:3]
        size, turn = 10 ** rng.uniform(-3, 3), rng.uniform(0, 7)
        moved = [(x + rng.uniform(-spread, spread), y + rng.uniform(-spread, spread))
                 for x, y in corners]
        shapes.append([(size * (x * math.cos(turn) - y * math.sin(turn)),
                        size * (x * math.sin(turn) + y * math.cos(turn))) for x, y in moved])
    return shapes


def _outcome(state, **options):
    try:
        return repr(validate.validate_planar_quad_result(state, **options))
    except MeshError as error:
        return type(error), str(error), getattr(error, "cell_uv", None)


def _both(monkeypatch, state, **options):
    """Outcome of the batched code, after checking it against the scalar loop alone."""
    batched = _outcome(state, **options)
    with monkeypatch.context() as patch:
        patch.setattr(validate, "_FEWEST", 10**9)
        assert _outcome(state, **options) == batched
    return batched


@pytest.fixture
def scalar(monkeypatch):
    """Corners given to the scalar metrics, in order."""
    seen = []

    def spy(points):
        seen.append(tuple(map(tuple, points)))
        return corner_metrics(points)

    monkeypatch.setattr(validate, "corner_metrics", spy)
    return seen


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("spread", (0.05, 0.18, 0.3))
def test_reports_and_refusals_match_the_scalar_loop(monkeypatch, seed, spread):
    state = _strip(_random_shapes(seed, spread=spread))
    for options in ({}, {"t3_angle_action": "warning"},
                    {"t3_angle_action": "warning", "t3_minimum_angle": 40.0}):
        _both(monkeypatch, state, **options)


def test_ordinary_cells_do_not_reach_the_scalar_metrics(scalar):
    state = _strip(_random_shapes(3, count=400, spread=0.08))
    report = validate.validate_planar_quad_result(state)
    assert report.quad_count > 150 and report.tri_count > 150
    assert 2 <= len(scalar) <= 6  # only the cells that can hold a published extreme


def test_equal_cells_all_compete_for_the_extremes(monkeypatch, scalar):
    turn = 0.3
    square = [(x * math.cos(turn) - y * math.sin(turn), x * math.sin(turn) + y * math.cos(turn))
              for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))]
    state = _strip([square] * 50, gap=1.7)
    _both(monkeypatch, state)
    assert len(scalar) == 100


def _rectangle(ratio):
    return [(0, 0), (ratio, 0), (ratio, 1), (0, 1)]


def _rhombus(angle):
    x, y = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return [(0, 0), (1, 0), (1 + x, y), (x, y)]


def _isosceles(angle):
    half = math.radians(angle / 2)
    return [(0, 0), (math.cos(half), -math.sin(half)), (math.cos(half), math.sin(half))]


_POLICY = QUAD_FIRST_Q4_POLICY


@pytest.mark.parametrize("shape, limit", (
    (_rectangle, _POLICY.maximum_aspect_ratio),
    (_rhombus, 180.0 - _POLICY.maximum_angle),
    (_isosceles, 15.0),
))
@pytest.mark.parametrize("step", (0.0, 1e-13, -1e-13, 1e-4, -1e-4))
def test_a_cell_at_a_limit_is_judged_by_the_scalar_code(monkeypatch, shape, limit, step):
    plain = _random_shapes(1, count=200, spread=0.02)
    cell = shape(limit * (1.0 + step))
    state = _strip([*plain[:100], cell, *plain[100:]])
    for action in ("error", "warning"):
        _both(monkeypatch, state, t3_minimum_angle=15.0, t3_angle_action=action)
    inside = step < 0 if shape is _rectangle else step > 0
    assert _decided(state) == set(range(201)) - (set() if inside and abs(step) > 1e-9 else {100})


def test_the_requested_triangle_angle_decides_and_needles_never_do():
    plain = _random_shapes(1, count=200, spread=0.02)
    state = _strip([*plain, _isosceles(20.0), _isosceles(1e-3)])
    triangles = {cid for cid in state.cells if len(state.cell(cid)) == 3}
    assert _decided(state, 19.0) == set(state.cells) - {201}
    assert _decided(state, 21.0) == set(state.cells) - {200, 201}
    assert _decided(state, 59.0) == set(state.cells) - triangles
    assert _decided(state, 1e-9) == set(state.cells) - {201}


def test_areas_are_booked_by_kind():
    square, half = _rectangle(1.0), _rectangle(1.0)[:3]
    report = validate.validate_planar_quad_result(_strip([square, half, half] * 40))
    assert (report.quad_count, report.tri_count, report.cell_area_sum) == (40, 80, 80.0)
    assert (report.q4_area_fraction, report.min_cell_area) == (0.5, 0.5)


@pytest.mark.parametrize("bad", (
    [(0, 0), (0, 1), (1, 1), (1, 0)],  # clockwise
    [(0, 0), (1, 0), (0, 1), (1, 1)],  # crossed
    [(0, 0), (1, 0), (0.2, 0.2), (0, 1)],  # reflex corner
    [(0, 0), (1, 0), (2, 0)],  # no area
    [(0, 0), (0, 0), (0, 0)],
    [(0, 0), (1, 0), (1, 1e-5)],  # needle
))
def test_the_first_refused_cell_is_named_with_its_corners(monkeypatch, bad):
    plain = _random_shapes(2, count=150, spread=0.02)
    state = _strip([*plain[:60], bad, *plain[60:90], _rectangle(30.0), *plain[90:]])
    kind, text, corners = _both(monkeypatch, state)
    assert issubclass(kind, MeshError) and " cell 60 " in text
    assert corners == tuple((float(x), float(y)) for x, y in bad)


@pytest.mark.parametrize("scale", (1e-170, 1e-159, 1e-105, 1e105, 1e160))
@pytest.mark.parametrize("mode", ("ignore", "raise"))
def test_extreme_sizes_end_as_in_the_scalar_loop(monkeypatch, scale, mode):
    shapes = [[(scale * x, scale * y) for x, y in shape] for shape in _random_shapes(4, 80, 0.02)]

    def run():
        with np.errstate(all=mode):
            try:
                return _outcome(_strip(shapes))
            except ArithmeticError as error:
                return type(error), str(error)

    batched = run()
    assert _decided(_strip(shapes)) == set()
    monkeypatch.setattr(validate, "_FEWEST", 10**9)
    assert run() == batched


def test_the_batch_does_not_use_the_callers_error_settings(monkeypatch):
    plain = _random_shapes(5, count=100, spread=0.02)
    calls = []
    with np.errstate(all="call", call=lambda *seen: calls.append(seen)):
        validate.validate_planar_quad_result(_strip(plain))
        with pytest.raises(MeshError, match="cell 100 "):
            validate.validate_planar_quad_result(_strip([*plain, [(0, 0)] * 3, [(1, 1)] * 4]))
    assert calls == []


def _portable_hypot(x, y):
    """NumPy's own fallback, used by builds without a usable C ``hypot``."""
    x, y = np.abs(x, dtype=np.float64), np.abs(y, dtype=np.float64)
    x, y = np.maximum(x, y), np.minimum(x, y)
    ratio = np.divide(y, x, out=np.zeros(np.shape(x)), where=x != 0.0)
    return x * np.sqrt(1.0 + ratio * ratio)


@pytest.mark.parametrize("lift", (0.0, 5e-324, 1e-320, 1e-200, 1e-99, 1e-17))
def test_an_edge_that_can_underflow_in_hypot_is_left_to_the_scalar_code(monkeypatch, lift):
    """The caller may have asked NumPy to raise; some builds underflow for such edges."""
    monkeypatch.setattr(np, "hypot", _portable_hypot)
    state = _strip([[(0, 0), (3, lift), (3, 3), (0, 3)]] * validate._FEWEST)
    safe = lift in (0.0, 1e-99, 1e-17)
    assert _decided(state) == (set(state.cells) if safe else set())
    for fewest in (validate._FEWEST, 10**9):
        monkeypatch.setattr(validate, "_FEWEST", fewest)
        with np.errstate(all="raise"):
            if safe:
                validate.validate_planar_quad_result(state)
            else:
                with pytest.raises(FloatingPointError, match="underflow"):
                    validate.validate_planar_quad_result(state)


def test_refusals_keep_the_order_of_the_cells():
    state = _strip(_random_shapes(7, count=80, spread=0.02))
    delta = Delta(remove_nodes={state.cell(5)[0]})
    delta.add_cells[90] = state.cell(6)
    delta.add_cell_kinds[90] = "Q9"
    with pytest.raises(MeshError, match=f"^cell references unknown node {state.cell(5)[0]}$"):
        validate.validate_planar_quad_result(View(state, delta))
    delta.remove_nodes.clear()
    with pytest.raises(MeshError, match="^cell 90 has unsupported kind 'Q9'$"):
        validate.validate_planar_quad_result(View(state, delta))
    delta.add_cell_kinds[90] = state.cell_kind(6)
    with pytest.raises(MeshError, match="^duplicate active cell body at cell 90$"):
        validate.validate_planar_quad_result(View(state, delta))


def test_few_cells_are_not_worth_a_batch(monkeypatch):
    monkeypatch.setattr(validate, "corners", None)
    shapes = [shape for shape in _random_shapes(6, 200, 0.02)]
    quads = [shape for shape in shapes if len(shape) == 4][:validate._FEWEST - 1]
    validate.validate_planar_quad_result(_strip(quads))
    with pytest.raises(TypeError):
        validate.validate_planar_quad_result(_strip([*quads, quads[0]]))
