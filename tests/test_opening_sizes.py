"""Shared planar size planning on the public linear quality path."""
from dataclasses import replace
import math

import numpy as np
import pytest
from anygeometry import GeometryModel, OrientedEdge
from anygeometry.operations import trim_face
from anygeometry.structural import AttachmentEvidence, AttachmentKind, ParameterRange

from anymesher import hybrid
from anymesher.errors import MeshError
from anymesher.quad.options import QuadMeshingOptions
from anymesher.quad.validate import QuadQualityRejected
from test_barge_quality_recovery import _opening, POLICY, unavailable_q5


def _request(g, size, strategy="smart_mapped", **kw):
    return hybrid.generate_hybrid_mesh_result(
        g, target_size=size, strategy=strategy, quad_options=QuadMeshingOptions(),
        quality_options=POLICY, **kw).mesh


def test_preassembly_recovery_and_worker_budget(monkeypatch):
    g = _opening()
    revision = g.revision
    with pytest.raises(QuadQualityRejected, match="corner angle"):
        hybrid.generate_hybrid_mesh_result(g, target_size=.75, strategy="smart_mapped")
    budgets = []
    ordinary = hybrid.optimize_quad_state

    def spend(state, **kw):
        budgets.append(kw["max_local_optimizations"])
        return replace(ordinary(state, **kw), worker_calls=1)

    monkeypatch.setattr(hybrid, "optimize_quad_state", spend)
    stages = []
    mesh = _request(g, .75, cancellation_check=stages.append)
    assert stages.count("quad-first:quality-recovery") == 1
    assert budgets == [8, 7]
    assert mesh.hybrid_diagnostics["q5"]["previous_worker_calls"] == 1
    assert hybrid._element_growth(mesh, limit=1.5)[1] == ()
    assert g.revision == revision


def test_cancel_planning_and_preserve_source():
    g = _opening()
    revision = g.revision
    with pytest.raises(MeshError, match="opening-size cancelled"):
        _request(g, .75, cancellation_check=lambda phase: phase == "quad-first:opening-size")
    assert g.revision == revision


def test_callback_refusal_does_not_start_planning():
    stages = []
    error = QuadQualityRejected("caller refusal")

    def check(phase):
        stages.append(phase)
        if phase == "quad-first:face-seed":
            error._opening_failure = (1, 0, frozenset())
            raise error

    with pytest.raises(QuadQualityRejected) as caught:
        _request(_opening(), .75, cancellation_check=check)
    assert caught.value is error
    assert "quad-first:quality-recovery" not in stages


@pytest.mark.parametrize("strategy", ["smart_mapped", "native"],
                         ids=["automatic-conforming", "quad-first-conforming"])
def test_asymmetric_opening_with_oblique_member(strategy, unavailable_q5):
    g = GeometryModel()
    # The shared boundary runs backwards in the first loop. The opening
    # is offset towards the bottom left of this tilted, tapered panel.
    def point(x, y):
        return (y*.6, -x, y*.8)

    a, b, c, d, e, f = g.add_points([point(*xy) for xy in (
        (0, 0), (2.8, 0), (2.94, 2.5), (0, 2.5), (3.5, 0), (3.55, 2.5))])
    edge = g.add_line(c, b)
    left = g.add_face((g.add_line(a, b), edge, g.add_line(c, d), g.add_line(d, a)))
    right = g.add_face((edge, *g.add_polyline((b, e, f, c))))
    corners = g.add_points([point(*xy) for xy in (
        (.7, .95), (.7, 1.55), (.95, 1.8), (1.85, 1.8),
        (2.1, 1.55), (2.1, .95), (1.85, .7), (.95, .7))])
    k = .25 * (1 - math.sqrt(.5))
    mid = g.add_points([point(*xy) for xy in (
        (.7+k, 1.8-k), (2.1-k, 1.8-k), (2.1-k, .7+k), (.7+k, .7+k))])
    loop = []
    for i, u in enumerate(corners):
        v = corners[(i+1) % 8]
        segment = g.add_arc(u, mid[i//2], v) if i % 2 else g.add_line(u, v)
        loop.append(OrientedEdge(segment, True))
    trim_face(g, left, (loop,))
    sheet = g.add_sheet((left, right))
    member = g.add_member((OrientedEdge(edge, True),))
    g.add_attachment(member, AttachmentKind.MEMBER_ON_FACE_BOUNDARY, "edge", edge,
                     ParameterRange(0., 1.), (ParameterRange(0., 1.),),
                     evidence=AttachmentEvidence.EXACT, tolerance_used=1.e-9, sheet_id=sheet)
    mesh = _request(g, .5, strategy, beam_edges=(edge,), member_ids=(member,))
    assert not hybrid._element_growth(mesh, limit=1.5)[1]
    chain = mesh.nodes_of_edge[edge]
    segments = {frozenset(pair) for pair in zip(chain, chain[1:])}
    assert segments == {frozenset(mesh.beams[i]) for i in mesh.elements_of_edge[edge]}
    for face in (left, right):
        shell = set()
        for cid in mesh.elements_of_face[face]:
            body = mesh.corners_of(cid)
            shell.update(frozenset(pair) for pair in zip(body, body[1:] + body[:1]))
        assert segments <= shell
    p, q = (np.asarray(g.vertex_position(v)) for v in (c, b))
    assert math.isclose(sum(math.dist(mesh.nodes[u], mesh.nodes[v]) for u, v in segments),
                        math.dist(p, q), rel_tol=1.e-10)
    assert all(np.linalg.norm(np.cross(mesh.nodes[n]-p, q-p)) < 1.e-10 for n in chain)


def _plan(g, *, early=False, refinements=(), reverse=False):
    from anymesher.quad.opening_sizes import plan_opening_sizes
    from anymesher.refinement import SizeField
    domains = tuple(hybrid.PlanarQuadDomain.from_geometry(g, f)
                    for f in sorted(g.faces, reverse=reverse))
    retry = hybrid._QuadQualityRecovery(
        frozenset({min(g.faces)}), 0, hybrid.StructuredMeshingOptions.create(POLICY), early)
    return plan_opening_sizes(g, domains, SizeField(g, .75, refinements), retry, None)


def test_plan_preserves_finer_entity_target_and_pinned_counts():
    from anygeometry.entities import EntityRef
    from anymesher.refinement import size_override

    g = _opening()
    f = min(g.faces)
    field, sizes = _plan(g, refinements=(size_override(EntityRef("face", f), .2),))
    assert sizes == {} and field.face_target(f) == .2
    field, sizes = _plan(g)
    assert sizes[f] == pytest.approx(.35)
    domain = hybrid.PlanarQuadDomain.from_geometry(g, f)
    edge = domain.edge_uses[0][0]
    registry = hybrid.BoundaryStationRegistry.for_domains(
        g, (domain,), .75, size_field=field, overrides={edge: 3},
        _adaptive_independent_counts=True)
    assert registry.edge_divisions(edge) == 3
    with pytest.raises(MeshError, match="conflicts with its canonical stations"):
        hybrid.BoundaryStationRegistry.for_domains(
            g, (domain,), .75, size_field=field, overrides={edge: 3},
            _canonical_stations={edge: (0., .5, 1.)})


def test_oversized_patch_declines_atomically(monkeypatch):
    from anymesher import _smart_mapped_prototype
    monkeypatch.setattr(_smart_mapped_prototype, "_DEFAULT_MAX_GRID_CELLS", 4)
    field, sizes = _plan(_opening())
    assert field.is_uniform and not sizes


def test_chained_openings_close_in_both_orders_and_ignore_disconnected_face():
    g = GeometryModel()
    xs = (0., .6, 3.4, 4., 6.8)
    bottom = g.add_points([(x, 0., 0.) for x in xs])
    top = g.add_points([(x, 2.5, 0.) for x in xs])
    lines = [g.add_line(u, v) for u, v in zip(bottom, top)]
    faces = [g.add_face((g.add_line(bottom[i], bottom[i+1]), lines[i+1],
                         g.add_line(top[i+1], top[i]), lines[i])) for i in range(4)]
    remote = g.add_plate(g.add_points([(10., 0., 0.), (12.8, 0., 0.),
                                       (12.8, 2.5, 0.), (10., 2.5, 0.)]))
    for face, x in ((faces[1], .6), (faces[3], 4.), (remote, 10.)):
        corners = g.add_points([(x+u, v, 0.) for u, v in
                                ((.7, .7), (.7, 1.8), (2.1, 1.8), (2.1, .7))])
        loop = tuple(OrientedEdge(g.add_line(u, v), True) for u, v in
                     zip(corners, corners[1:] + corners[:1]))
        trim_face(g, face, (loop,))
    for early in (False, True):
        for reverse in (False, True):
            field, sizes = _plan(g, early=early, reverse=reverse)
            assert sizes == dict.fromkeys(faces, .35)
            assert field.face_target(remote) == .75


def test_source_change_inside_planner_does_not_publish():
    g = _opening()

    def mutate(phase):
        if phase == "quad-first:opening-size":
            g.add_point(9., 9., 9.)

    with pytest.raises(MeshError, match="stale|changed|revision"):
        _request(g, .75, cancellation_check=mutate)


@pytest.mark.parametrize("size, reverse", [(.375, False), (.374, True), (.376, True)])
def test_opening_row_continues_through_neighboring_deck_strips(size, reverse):
    g = _opening()
    # Two strips meet along the long edge. Only the first touches the opening bay.
    rim = next(u.edge for u in g.faces[min(g.faces)].loop
               if {tuple(g.vertex_position(v)) for v in
                   (g.edges[u.edge].start, g.edges[u.edge].end)}
               == {(5., -2.7, 2.5), (5., -2., 2.5)})
    a, b = sorted((g.edges[rim].start, g.edges[rim].end), key=lambda v: g.vertex_position(v)[1])
    # Exercise independently evaluated endpoints and an oppositely authored line.
    y = math.nextafter(-2., -math.inf) if reverse else -2.
    c, d, e, f = g.add_points([(4., y, 2.5), (4., -2.7, 2.5),
                               (5., -1.3, 2.5), (4., -1.3, 2.5)])
    side = g.add_line(c, b) if reverse else g.add_line(b, c)
    first = g.add_face((rim, side, g.add_line(c, d), g.add_line(d, a)))
    second = g.add_face((g.add_line(b, e), g.add_line(e, f), g.add_line(f, c), side))
    mesh = _request(g, size)
    assert not hybrid._element_growth(mesh, limit=1.5)[1]
    for face in (first, second):
        assert len(mesh.elements_of_face[face]) == 6
        assert all(i in mesh.quads for i in mesh.elements_of_face[face])
    assert len(mesh.nodes_of_edge[side]) == 4
