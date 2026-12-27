"""Local target changes across shared flat and cylindrical seams."""
import math
import random

import numpy as np
import pytest
from anygeometry import Cylinder, GeometryModel, OrientedEdge, to_dict
from anygeometry.entities import EntityRef
from anygeometry.surfaces import Plane

from anymesher import hybrid, generate_automatic_mesh_result, MeshAutomationOptions
from anymesher._regional_quad_reports import _smart_mapped_fields
from anymesher.errors import MeshError
from anymesher.quad.boundary import BoundaryStationRegistry
from anymesher.quad.options import QuadMeshingOptions
from anymesher.refinement import SizeField, _nearest_distance, refine_at, size_override
from test_barge_quality_recovery import POLICY, unavailable_q5
from test_seeding_infeasible_fallback import NO_CONNECTIONS


def _patch(curved, sample):
    rng = random.Random(71103 + sample)
    g = GeometryModel()
    radius, height = rng.uniform(1., 2.3), rng.uniform(1.4, 2.6)
    start = rng.uniform(-1., 1.)
    widths = [rng.uniform(.65, 1.15) for _ in range(2)]
    target = rng.uniform(.26, .42)
    fine = target / rng.uniform(1.6, 2.95)
    cuts = (0., widths[0], sum(widths))

    def xyz(t, z):
        if curved:
            return (radius*math.cos(t+start), radius*math.sin(t+start), z)
        return (radius*t, z, 0.)

    low, high = (g.add_points([xyz(t, z) for t in cuts]) for z in (0., height))
    seams = [g.add_line(a, b) for a, b in zip(low, high)]
    faces = []
    for j, width in enumerate(widths):
        if curved:
            mid = cuts[j] + width/2
            bottom = g.add_arc(low[j], g.add_point(*xyz(mid, 0.)), low[j+1])
            top = g.add_arc(high[j+1], g.add_point(*xyz(mid, height)), high[j])
            surface = Cylinder(origin=(0., 0., 0.), axis=(0., 0., 1.), radius=radius,
                               radial_direction=(math.cos(start), math.sin(start), 0.),
                               height=height, start_angle=cuts[j], sweep_angle=width)
        else:
            bottom, top = g.add_line(low[j], low[j+1]), g.add_line(high[j+1], high[j])
            surface = Plane((0., 0., 0.), (radius*sum(widths), 0., 0.), (0., height, 0.))
        loop = tuple(OrientedEdge(e, True) for e in (bottom, seams[j+1], top))
        faces.append(g.add_face_from_loop(loop + (OrientedEdge(seams[j], False),), surface=surface))
    g.add_sheet(faces)
    control = (refine_at(xyz(cuts[1], height/2), fine, radius=.12, growth=1.3)
               if sample % 3 == 2 else size_override(EntityRef("face", faces[0]), fine))
    return g, target, control, seams[1], radius


@pytest.mark.parametrize("curved", [False, True])
@pytest.mark.parametrize("sample", [0, 2, 7])
def test_registered_rows(curved, sample, unavailable_q5):
    g, h, control, seam, radius = _patch(curved, sample)
    before = to_dict(g)
    mesh = hybrid.generate_hybrid_mesh_result(
        g, strategy="native", target_size=h, layout_policy="adaptive",
        refinements=[control], quality_options=POLICY, quad_options=QuadMeshingOptions()).mesh
    assert before == to_dict(g)
    assert not hybrid._element_growth(mesh, limit=1.5)[1]
    assert mesh.quads and not mesh.tris
    if curved:
        assert all(abs(math.hypot(*p[:2])-radius) < 1.e-9 for p in mesh.nodes.values())
    chain = mesh.nodes_of_edge[seam]
    segments = {frozenset(pair) for pair in zip(chain, chain[1:])}
    for face in g.faces:
        edges = set()
        for cell in mesh.elements_of_face[face]:
            body = mesh.corners_of(cell)
            edges.update(frozenset(pair) for pair in zip(body, body[1:]+body[:1]))
        assert segments <= edges
    if control.mode == "override":
        assert len(segments) >= round(g.edge_length(seam)/control.size)-1
        coarse = g.faces[max(g.faces)].loop[0].edge
        nodes = mesh.nodes_of_edge[coarse]
        steps = [math.dist(mesh.nodes[a], mesh.nodes[b]) for a, b in zip(nodes, nodes[1:])]
        assert steps[-1] > steps[0]


def test_smart_transition_has_publishable_exact_coverage(unavailable_q5):
    g, h, control, *_ = _patch(False, 0)
    before = to_dict(g)
    result = hybrid.generate_hybrid_mesh_result(
        g, target_size=h, strategy="smart_mapped", layout_policy="adaptive",
        refinements=[control], quality_options=POLICY, quad_options=QuadMeshingOptions())
    assert before == to_dict(g)
    report = _smart_mapped_fields(result.mesh.hybrid_diagnostics)["smart_mapped"]
    for row in report["per_face"]:
        proof = row["prototype_diagnostics"]
        assert proof["repair_scope"] == "shared_surface_grid"
        assert proof["prescribed_boundaries_exact"] and proof["exact_coverage"]
        assert proof["retained_quads"] == row["seed_quads"]


def test_automatic_local_rejection_preserves_strict_method(unavailable_q5):
    g, h, control, *_ = _patch(True, 0)
    before = to_dict(g)
    options = dict(target_size=h, strategy="auto", quality_options=POLICY,
                   refinements=[control], structural_preparation=NO_CONNECTIONS)
    with pytest.raises(MeshError, match="explicit mesh quality"):
        generate_automatic_mesh_result(g, automation=MeshAutomationOptions(strict_method=True), **options)
    result = generate_automatic_mesh_result(g, **options)
    assert result.status == "ready" and result.selected_method == "quad_first"
    assert [a["status"] for a in result.attempts] == ["rejected", "selected"]
    # These IDs are renumbered against the published mesh, never the discarded one.
    assert result.attempts[0]["problem_element_ids"] == []
    assert "growth violations" in result.attempts[0]["reason"]
    assert before == to_dict(g)


def test_pins_budget_and_cancellation():
    g, h, control, seam, _ = _patch(False, 0)
    domains = [hybrid.PlanarQuadDomain.from_geometry(g, f) for f in g.faces]

    def registry(limit, **kwargs):
        return BoundaryStationRegistry.for_domains(
            g, domains, h, size_field=SizeField(g, h, [control]),
            _adaptive_independent_counts=True, _transition_budget=limit, **kwargs)

    accepted = registry(4096)
    assert set(accepted.cut_grids) == set(g.faces) and not accepted.ring_edges
    assert not registry(5).cut_grids
    pinned = registry(4096, overrides={seam: 7})
    assert pinned.divisions[seam] == 7 and not pinned.cut_grids
    literal = registry(4096, _canonical_stations={seam: (0., .4, 1.)})
    assert not literal.cut_grids and literal.chains[seam][1].parameter == .4

    def stop(stage):
        if stage == "quad-first:surface-sizing":
            raise RuntimeError("cancel sizing")

    with pytest.raises(RuntimeError, match="cancel sizing"):
        registry(4096, _cancellation_check=stop)


def test_nearest_preserves_norm_and_inputs():
    rng = np.random.default_rng(131)
    points, sources = rng.normal(size=(73, 3)), rng.normal(size=(107, 3))
    points.setflags(write=False)
    sources.setflags(write=False)
    expected = np.linalg.norm(points[:, None, :] - sources[None, :, :], axis=2).min(axis=1)
    np.testing.assert_array_equal(_nearest_distance(points, sources), expected)


def test_unsupported_patches_keep_original_seeding():
    from anymesher.recovery import _local_panel_rejection
    from test_opening_rim_transitions import _panel

    disjoint, _, _, _, _ = _patch(False, 0)
    island = disjoint.add_plate(disjoint.add_points([
        (12., 0., 0.), (13., 0., 0.), (13., 1., 0.), (12., 1., 0.)]))
    perforated, left, right, *_ = _panel("circle")
    error = MeshError("failed quality")
    error._requested_quality_rejection = True
    error._quality_report = {"growth_violation_count": 1}
    for g, keys in ((disjoint, (min(disjoint.faces), island)), (perforated, (left, right))):
        controls = [size_override(EntityRef("face", keys[0]), .12)]
        options = dict(face_ids=keys, refinements=controls, quality_options=POLICY)
        assert not _local_panel_rejection(g, options, error)
        domains = [hybrid.PlanarQuadDomain.from_geometry(g, f) for f in keys]
        registry = BoundaryStationRegistry.for_domains(
            g, domains, .25, size_field=SizeField(g, .25, controls),
            _adaptive_independent_counts=True, _transition_budget=4096)
        assert not registry.cut_grids


@pytest.mark.parametrize("refined", [True, False])
def test_a_refined_panel_asks_which_refusal_it_is(monkeypatch, refined):
    """Only there does a failed triangle repair lead to another method than an owner refusal."""
    import anymesher.recovery as recovery
    from anymesher.s3_production import S3OwnerAuthorityError, _owner_pass_wanted

    g, h, control, *_ = _patch(False, 0)
    seen = []

    def refuse(geometry, **options):
        seen.append(_owner_pass_wanted())
        raise S3OwnerAuthorityError("no owner normal")

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", refuse)
    with pytest.raises(S3OwnerAuthorityError):
        generate_automatic_mesh_result(g, target_size=h, strategy="auto", quality_options=POLICY,
                                       refinements=[control] if refined else [],
                                       structural_preparation=NO_CONNECTIONS)
    assert len(seen) > 1 and seen[0] is refined and not any(seen[1:]) and not _owner_pass_wanted()


def test_failed_handoff_stops_after_one_retry(monkeypatch):
    import anymesher.recovery as recovery

    g, h, control, *_ = _patch(True, 0)
    calls = []

    def refuse(geometry, **options):
        calls.append(options["strategy"])
        error = MeshError("candidate refused")
        error._requested_quality_rejection = True
        error._quality_report = {"growth_violation_count": 1}
        raise error

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", refuse)
    with pytest.raises(MeshError, match="candidate refused") as failure:
        generate_automatic_mesh_result(g, target_size=h, strategy="auto",
                                       quality_options=POLICY, refinements=[control],
                                       structural_preparation=NO_CONNECTIONS)
    assert calls == ["auto", "native"]
    assert any("tried quad_first" in note for note in failure.value.__notes__)
