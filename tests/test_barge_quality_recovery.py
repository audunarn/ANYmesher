"""Focused 15 m barge regressions for linear, explicit final quality admission."""

import pytest
from anygeometry import GeometryModel, OrientedEdge
from anygeometry.operations import trim_face

from anymesher import hybrid
from anymesher.errors import MeshError
from anymesher.quad.options import QuadMeshingOptions

POLICY = dict(quality_policy=dict(minimum_angle=15., maximum_angle=150.,
                                  maximum_aspect_ratio=4., maximum_warpage=.1))


def _strip():
    g = GeometryModel()
    a, b, c, d, e, f = g.add_points(
        ((0, 0, 0), (3, 0, 0), (3, .7, 0), (0, .7, 0), (3, 1.2, 0), (0, 1.2, 0)))
    plate = g.add_plate((a, b, c, d))
    shared = g.faces[plate].loop[2].edge
    g.add_face((shared, *g.add_polyline((c, e, f, d))))
    return g


def _opening():
    # One bulkhead bay with the split top and bottom rims of the prepared model.
    g = GeometryModel()
    row = [-4.8, -4.1, -3.4, -2.7, -2.]
    face = g.add_plate(g.add_points([(5, y, 0) for y in row] +
                                     [(5, y, 2.5) for y in reversed(row)]))
    corners = g.add_points([(5, y, z) for y, z in (
        (-4.1, .95), (-4.1, 1.55), (-3.85, 1.8), (-2.95, 1.8),
        (-2.7, 1.55), (-2.7, .95), (-2.95, .7), (-3.85, .7))])
    k = .25 * (1 - .5 ** .5)
    mid = g.add_points([(5, y, z) for y, z in (
        (-4.1+k, 1.8-k), (-2.7-k, 1.8-k), (-2.7-k, .7+k), (-4.1+k, .7+k))])
    loop = []
    for i, a in enumerate(corners):
        b = corners[(i+1) % 8]
        edge = g.add_arc(a, mid[i//2], b) if i % 2 else g.add_line(a, b)
        loop.append(OrientedEdge(edge, True))
    trim_face(g, face, (loop,))
    return g


def _generate(g, **kw):
    return hybrid.generate_hybrid_mesh_result(
        g, target_size=.25, strategy="smart_mapped", **kw).mesh


@pytest.mark.parametrize("fixture", [_strip, _opening])
def test_growth_only_recovery_preserves_stations_and_strict_limit(fixture):
    g = fixture()
    revision = g.revision
    ordinary = _generate(g)
    assert hybrid._element_growth(ordinary, limit=1.5)[1]
    repaired = _generate(g, quality_options=POLICY)
    assert repaired.hybrid_diagnostics["q5"]["quality_recovery"] == "smart_mapped_background"
    assert hybrid._element_growth(repaired, limit=1.5)[0] <= 1.5
    assert hybrid.validate_mesh_quality(g, repaired, quality_options=POLICY)["accepted"]
    assert g.revision == revision
    for edge, nodes in ordinary.nodes_of_edge.items():
        assert [ordinary.nodes[n].tobytes() for n in nodes] == [
            repaired.nodes[n].tobytes() for n in repaired.nodes_of_edge[edge]]


def test_recovery_cancellation_preserves_source():
    g = _strip()
    revision = g.revision
    with pytest.raises(MeshError, match="quality-recovery cancelled"):
        _generate(g, quality_options=POLICY,
                  cancellation_check=lambda phase: phase == "quad-first:quality-recovery")
    assert g.revision == revision


def test_quad_first_angle_recovery_without_worker(monkeypatch):
    from anymesher.quad import optimize
    monkeypatch.delenv("ANYMESH_Q5_DISABLE_WORKER", raising=False)

    def unavailable(*args):
        raise optimize.WorkerNotFoundQ5("test worker absent")

    monkeypatch.setattr(optimize, "_resolve_worker", unavailable)
    g = _opening()
    result = hybrid.generate_hybrid_mesh_result(
        g, target_size=.25, strategy="native", quad_options=QuadMeshingOptions(),
        quality_options=POLICY)
    report = hybrid.validate_mesh_quality(g, result.mesh, quality_options=POLICY)
    assert report["maximum_angle"] <= 150.
    assert report["maximum_adjacent_element_growth"] <= 1.5
    q5 = result.mesh.hybrid_diagnostics["q5"]
    assert q5["quality_recovery"] == "planar_transition"
    assert q5["worker_calls"] == 0


def test_explicit_worker_disable_does_not_recover_angles(monkeypatch):
    monkeypatch.setenv("ANYMESH_Q5_DISABLE_WORKER", "1")
    stages = []
    with pytest.raises(MeshError, match="maximum_angle"):
        hybrid.generate_hybrid_mesh_result(
            _opening(), target_size=.25, strategy="native", quad_options=QuadMeshingOptions(),
            quality_options=POLICY, cancellation_check=stages.append)
    assert "quad-first:quality-recovery" not in stages


def test_failed_recovery_does_not_relax_growth_limit():
    stages = []
    with pytest.raises(MeshError, match="growth violations="):
        _generate(_strip(), quality_options=dict(POLICY, max_element_growth=1.001),
                  cancellation_check=stages.append)
    assert stages.count("quad-first:quality-recovery") == 1


def test_recovery_rejects_changed_geometry():
    g = _strip()

    def mutate(phase):
        if phase == "quad-first:quality-recovery":
            g.add_point(9., 9., 9.)

    with pytest.raises(MeshError, match="revision .* is stale"):
        _generate(g, quality_options=POLICY, cancellation_check=mutate)


def test_shared_budget_survives_smart_mapped_retry(monkeypatch):
    from dataclasses import replace
    run = hybrid.optimize_quad_state
    budgets = []

    def spend_one(state, **kw):
        budgets.append(kw["max_local_optimizations"])
        return replace(run(state, **dict(kw, max_local_optimizations=0)), worker_calls=1)

    monkeypatch.setattr(hybrid, "optimize_quad_state", spend_one)
    mesh = _generate(_strip(), quality_options=POLICY)
    report = mesh.hybrid_diagnostics["q5"]
    assert budgets == [8, 7, 6, 5]
    assert report["previous_worker_calls"] == 2
    assert report["budget"] == 6
