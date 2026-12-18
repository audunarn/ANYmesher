"""Explicit recovery aims inside the policy while retaining the publication gates."""
from math import dist

import pytest

from anygeometry import GeometryModel
from anymesher.errors import MeshError
from anymesher.quad.domain import PlanarQuadDomain
from anymesher.quad.quality_gate import corner_metrics
from anymesher.quad.state import QuadMeshState
from anymesher.quad.transition_smoothing import smooth_planar_transitions
from anymesher.structured import StructuredMeshingOptions


def _patch(center=(1.65, 1.2)):
    geometry = GeometryModel()
    face = geometry.add_plate(geometry.add_points(
        ((0., 0., 0.), (2., 0., 0.), (2., 2., 0.), (0., 2., 0.))))
    points = [(0., 0.), (1., 0.), (2., 0.), (2., 1.), (2., 2.),
              (1., 2.), (0., 2.), (0., 1.), center]
    cells = {0: (0, 1, 8, 7), 1: (1, 2, 3, 8), 2: (8, 3, 4, 5), 3: (7, 8, 5, 6)}
    state = QuadMeshState(dict(enumerate(points)), cells, protected_nodes=range(8))
    return state, PlanarQuadDomain.from_geometry(geometry, face)


def _maximum_angle(state):
    return max(corner_metrics([state.position(node) for node in cell])[1]
               for cell in state.cells.values())


def test_margin_is_opt_in_bounded_and_repeatable():
    baseline, domain = _patch()
    ordinary = smooth_planar_transitions(baseline, domain, budget=8)
    assert "recovery_targets" not in ordinary
    assert 145. < _maximum_angle(baseline) <= 150.
    outcomes = []
    for _ in range(2):
        state, domain = _patch()
        before = state.snapshot()
        assert _maximum_angle(state) > 150.
        result = smooth_planar_transitions(state, domain, budget=8,
                                           recovery_policy=StructuredMeshingOptions())
        assert result["status"] == "APPLIED"
        assert result["recovery_targets"] == dict(minimum_angle=20., maximum_angle=145.,
                                                  maximum_aspect_ratio=3.5, growth=1.4)
        assert _maximum_angle(state) <= 145.
        assert result["final_excess"] == 0.
        assert result["evaluations"] <= result["evaluation_budget"] == 4096
        assert state.snapshot()["cells"] == before["cells"]
        assert result["moved_node_ids"] == [8]
        for node in range(8):
            assert state.position(node) == tuple(before["nodes"][node])
        outcomes.append((state.snapshot(), result))
    assert outcomes[0] == outcomes[1]


def test_stricter_request_is_the_target():
    state, domain = _patch()
    options = StructuredMeshingOptions(
        quality_policy=dict(minimum_angle=25., maximum_angle=135., maximum_aspect_ratio=3.),
        max_element_growth=1.3)
    result = smooth_planar_transitions(state, domain, budget=8, recovery_policy=options)
    assert result["recovery_targets"] == dict(minimum_angle=25., maximum_angle=135.,
                                              maximum_aspect_ratio=3., growth=1.3)
    assert result["status"] == "APPLIED"
    assert _maximum_angle(state) <= 135.
    assert result["final_excess"] == 0.


def test_growth_margin_across_a_triangle_and_fixed_quad():
    _, domain = _patch()
    nodes = {0: (0., 0.), 1: (.7, 0.), 2: (.7, .5), 3: (0., .5),
             4: (1.4/3., .25), 5: (1.4, 0.), 6: (1.4, .5)}
    cells = {0: (0, 1, 4), 1: (1, 2, 4), 2: (2, 3, 4), 3: (3, 0, 4), 4: (1, 5, 6, 2)}
    state = QuadMeshState(nodes, cells, protected_nodes=(0, 1, 2, 3, 5, 6))

    def length(cid):
        body = cells[cid]
        return sum(dist(state.position(n), state.position(body[i-1]))
                   for i, n in enumerate(body)) / len(body)

    assert length(4)/length(1) > 1.515
    result = smooth_planar_transitions(state, domain, budget=8,
                                       recovery_policy=StructuredMeshingOptions())
    assert result["status"] == "APPLIED"
    assert result["moved_node_ids"] == [4]
    assert length(4)/length(1) <= 1.4


def test_margin_does_not_authorize_a_move_on_a_passing_face():
    state, domain = _patch((1.55, 1.2))
    before = state.snapshot()
    assert 145. < _maximum_angle(state) < 150.
    report = smooth_planar_transitions(state, domain, budget=8,
                                       recovery_policy=StructuredMeshingOptions())
    assert report["status"] == "NOIMPROVE"
    assert state.snapshot() == before


def test_stricter_request_cannot_bypass_the_common_physical_veto():
    state, domain = _patch((1.55, 1.2))
    before = state.snapshot()
    options = StructuredMeshingOptions(quality_policy=dict(maximum_angle=140.))
    result = smooth_planar_transitions(state, domain, budget=8, recovery_policy=options)
    assert result["status"] == "REJECTED_COMMON_QUALITY"
    assert state.snapshot() == before


def test_recovery_commit_cancellation_is_atomic():
    state, domain = _patch()
    before = state.snapshot()
    marker = MeshError("cancel recovery")

    def check(stage):
        if stage.endswith("-commit"):
            raise marker

    with pytest.raises(MeshError) as caught:
        smooth_planar_transitions(state, domain, budget=8, cancellation_check=check,
                                  recovery_policy=StructuredMeshingOptions())
    assert caught.value is marker
    assert state.snapshot() == before
