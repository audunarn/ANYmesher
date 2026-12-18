"""Focused 15 m barge regressions for linear, explicit final quality admission."""

import math

import numpy as np
import pytest
from anygeometry import GeometryModel, OrientedEdge
from anygeometry.operations import trim_face
from anygeometry.structural import AttachmentEvidence, AttachmentKind, ParameterRange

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


def _opening(g=None, x=5):
    # One bulkhead bay with the split top and bottom rims of the prepared model.
    if g is None:
        g = GeometryModel()
    row = [-4.8, -4.1, -3.4, -2.7, -2.]
    face = g.add_plate(g.add_points([(x, y, 0) for y in row] +
                                     [(x, y, 2.5) for y in reversed(row)]))
    corners = g.add_points([(x, y, z) for y, z in (
        (-4.1, .95), (-4.1, 1.55), (-3.85, 1.8), (-2.95, 1.8),
        (-2.7, 1.55), (-2.7, .95), (-2.95, .7), (-3.85, .7))])
    k = .25 * (1 - .5 ** .5)
    mid = g.add_points([(x, y, z) for y, z in (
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


@pytest.fixture
def unavailable_q5(monkeypatch):
    from anymesher.quad import optimize
    monkeypatch.delenv("ANYMESH_Q5_DISABLE_WORKER", raising=False)

    def unavailable(*args):
        raise optimize.WorkerNotFoundQ5("test worker absent")

    monkeypatch.setattr(optimize, "_resolve_worker", unavailable)


def test_quad_first_angle_recovery_without_worker(unavailable_q5):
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


@pytest.mark.parametrize("limit", [1, 3, 8, 64])
def test_quad_first_reserves_transition_search_across_faces(monkeypatch, unavailable_q5, limit):
    from dataclasses import replace

    g = _opening(_opening(), x=-2)
    revision = g.revision
    optimizer = hybrid.optimize_quad_state
    budgets = []

    def spend(state, **kw):
        budget = kw["max_local_optimizations"]
        budgets.append(budget)
        return replace(optimizer(state, **kw), worker_calls=budget)

    monkeypatch.setattr(hybrid, "optimize_quad_state", spend)
    stages = []
    mesh = hybrid.generate_hybrid_mesh_result(
        g, target_size=.25, strategy="native",
        quad_options=QuadMeshingOptions(max_local_optimizations=limit),
        quality_options=POLICY, cancellation_check=stages.append).mesh
    q5 = mesh.hybrid_diagnostics["q5"]
    assert budgets == [min(limit, 8) - 1, 0, 0, 0]
    assert q5["previous_worker_calls"] == budgets[0]
    assert q5["worker_calls"] == 0 and q5["budget"] == 1
    assert stages.count("quad-first:quality-recovery") == 1
    for face in q5["faces"].values():
        transition = face["transition_quality"]
        assert transition["evaluations"] <= transition["evaluation_budget"] == 512
    assert hybrid.validate_mesh_quality(g, mesh, quality_options=POLICY)["accepted"]
    assert g.revision == revision


@pytest.mark.parametrize("limit,disabled", [(0, False), (8, True)])
def test_quad_first_reserve_respects_explicit_disable(monkeypatch, limit, disabled):
    if disabled:
        monkeypatch.setenv("ANYMESH_Q5_DISABLE_WORKER", "1")
    else:
        monkeypatch.delenv("ANYMESH_Q5_DISABLE_WORKER", raising=False)
    stages = []
    with pytest.raises(MeshError, match="maximum_angle"):
        hybrid.generate_hybrid_mesh_result(
            _opening(_opening(), x=8), target_size=.25, strategy="native",
            quad_options=QuadMeshingOptions(max_local_optimizations=limit),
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


def test_mixed_angle_and_growth_at_nearby_size():
    g = _opening()
    request = dict(strategy="smart_mapped", target_size=.249)
    ordinary = hybrid.generate_hybrid_mesh_result(g, **request).mesh
    before = hybrid._structured_quality_report(ordinary, hybrid.StructuredMeshingOptions.create(POLICY))
    assert before["violation_counts"]["maximum_angle"] and before["growth_violation_count"]
    repaired = hybrid.generate_hybrid_mesh_result(g, quality_options=POLICY, **request).mesh
    after = hybrid.validate_mesh_quality(g, repaired, quality_options=POLICY)
    assert after["maximum_angle"] <= 145.
    assert after["maximum_adjacent_element_growth"] <= 1.4
    for edge, nodes in ordinary.nodes_of_edge.items():
        assert [ordinary.nodes[n].tobytes() for n in nodes] == [
            repaired.nodes[n].tobytes() for n in repaired.nodes_of_edge[edge]]


def test_passing_mesh_is_not_changed_for_extra_margin():
    g = _opening()
    ordinary = _generate(g)
    relaxed_growth = dict(POLICY, max_element_growth=2.)
    accepted = _generate(g, quality_options=relaxed_growth)
    assert "quality_recovery" not in accepted.hybrid_diagnostics["q5"]
    assert ordinary.quads == accepted.quads and ordinary.tris == accepted.tris
    assert {n: x.tobytes() for n, x in ordinary.nodes.items()} == {
        n: x.tobytes() for n, x in accepted.nodes.items()}


@pytest.mark.parametrize("middle, expected", [(.2, True), (.1, False)])
def test_neighbor_chord_needs_matching_midpoints_on_split_rim(monkeypatch, middle, expected):
    from anymesher import _smart_mapped_prototype as prototype
    from anymesher.smart_mapped import _growth_seed

    outer = [(0., 0.), (.25, 0.), (.5, 0.), (.75, 0.), (1., 0.), (1., middle),
             (1., .4), (.7, .4), (.4, .4), (0., .4), (0., middle)]
    monkeypatch.setattr(prototype, "build_smart_mapped", lambda rim, holes, chords, **kw: chords)
    chords = _growth_seed(outer, (), (), target_size=.25, neighbor=True)
    assert bool(chords) == expected
    if expected:
        assert [tuple(p) for p in chords[0]] == [(0., .2), (1., .2)]


def test_dense_rim_cannot_expand_background_past_budget(monkeypatch):
    from anymesher import _smart_mapped_prototype as prototype
    from anymesher.smart_mapped import _growth_seed

    outer = [(i / 10, 0.) for i in range(101)] + [(10., 4.5)]
    outer += [(i / 10, 9.) for i in reversed(range(101))] + [(0., 4.5)]
    monkeypatch.setattr(prototype, "build_smart_mapped",
                        lambda rim, holes, chords, **kw: (chords, kw["target_size"]))
    assert _growth_seed(outer, (), (), target_size=1.) == ((), 1.)


@pytest.mark.parametrize("angles", [(-3, 5, -2), (-12, 3, 14), (8, -5, 6)])
@pytest.mark.parametrize("strategy", ["smart_mapped", "native"])
def test_nonparallel_stiffeners_share_both_shell_rims(angles, strategy, unavailable_q5):
    g = GeometryModel()
    xs = (0., .85, 1.85, 2.85, 3.8)
    bottom = g.add_points([(x, 0., 0.) for x in xs])
    top = g.add_points([(x + 2.5 * math.tan(math.radians(t)), 2.5, 0.)
                        for x, t in zip(xs, (0., *angles, 0.))])
    lines = [g.add_line(i, j) for i, j in zip(bottom, top)]
    faces = [g.add_face((g.add_line(bottom[i], bottom[i+1]), lines[i+1],
                         g.add_line(top[i+1], top[i]), lines[i])) for i in range(4)]
    sheet = g.add_sheet(tuple(faces))
    edges = lines[1:-1]
    members = []
    for edge in edges:
        member = g.add_member((OrientedEdge(edge, True),))
        g.add_attachment(member, AttachmentKind.MEMBER_ON_FACE_BOUNDARY, "edge", edge,
                         ParameterRange(0., 1.), (ParameterRange(0., 1.),),
                         evidence=AttachmentEvidence.EXACT, tolerance_used=1.e-9, sheet_id=sheet)
        members.append(member)

    mesh = hybrid.generate_hybrid_mesh_result(
        g, strategy=strategy, quad_options=QuadMeshingOptions(), target_size=.25,
        beam_edges=edges, member_ids=members, quality_options=POLICY).mesh
    report = hybrid.validate_mesh_quality(g, mesh, quality_options=POLICY)
    assert report["maximum_adjacent_element_growth"] <= 1.5
    for k, edge in enumerate(edges):
        chain = mesh.elements_of_edge[edge]
        segments = {frozenset(mesh.beams[b][:2]) for b in chain}
        assert len(segments) == len(chain) > 0
        for face in faces[k:k+2]:
            shell = set()
            for cell in mesh.elements_of_face[face]:
                nodes = tuple(mesh.quads.get(cell, mesh.tris.get(cell)))
                shell.update(frozenset(pair) for pair in zip(nodes, nodes[1:] + nodes[:1]))
            assert segments <= shell
        start, end = (np.asarray(g.vertex_position(v))
                      for v in (g.edges[edge].start, g.edges[edge].end))
        length = sum(math.dist(mesh.nodes[u], mesh.nodes[v]) for u, v in segments)
        assert abs(length - math.dist(start, end)) < 1e-10
        for node in set().union(*segments):
            assert np.linalg.norm(np.cross(mesh.nodes[node] - start, end - start)) < 1e-10


def test_skew_rows_decline_concave_and_unmatched_rims():
    from anymesher.smart_mapped import _strip_rows

    assert not _strip_rows([(0, 0), (2, 0), (.5, .2), (0, 1)], .25)
    assert not _strip_rows([(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (0, .8)], .25)
    assert not _strip_rows([(0, 0), (.2, 0), (3, 0), (3, 1), (2.8, 1), (0, 1)], .25)
