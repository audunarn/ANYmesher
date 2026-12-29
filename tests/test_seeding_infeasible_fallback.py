"""M3a-2: requests whose mapped seeding has no solution recover, strict ones still refuse."""

from __future__ import annotations

import pytest

import anymesher.recovery as recovery_module
from anymesher import generate_mesh, refine_at
from anymesher.errors import MeshError
from anymesher.hybrid import generate_hybrid_mesh_result
from anymesher.recovery import MeshAutomationOptions, generate_automatic_mesh_result
from anymesher.seeding import SeedingConflict, SeedingInfeasible

from test_seeding_infeasible import A, slot_plate


NO_CONNECTIONS = {"automatic_face_connections": False, "automatic_member_connections": False,
                  "automatic_member_sheet_connections": False}


def _automatic(geometry, **options):
    options.setdefault("structural_preparation", NO_CONNECTIONS)
    return generate_automatic_mesh_result(geometry, **options)


def _refined():
    return dict(target_size=0.03, refinements=[refine_at((0.0, A, 0.0), 0.01, radius=0.04)])


def _infeasible(error):
    return isinstance(error, SeedingInfeasible) or isinstance(error.__cause__, SeedingInfeasible)


def test_native_releases_planar_faces_and_records_it():
    result = generate_hybrid_mesh_result(slot_plate(), strategy="native", **_refined())
    assert result.mesh.quads
    record = result.mesh.hybrid_diagnostics["seeding_release"]
    assert record["released_faces"] and "no solution" in record["reason"]


def test_direct_native_request_meshes():
    assert generate_mesh(slot_plate(), strategy="native", **_refined()).quads


def test_solvable_native_request_releases_nothing():
    result = generate_hybrid_mesh_result(slot_plate((2, 2, 2, 2)), strategy="native", **_refined())
    assert "seeding_release" not in result.mesh.hybrid_diagnostics


@pytest.mark.parametrize("options", [dict(target_size=0.03), _refined()], ids=["uniform", "refined"])
def test_automatic_falls_back_to_quad_first(options):
    selected = _automatic(slot_plate(), strategy="auto", **options)
    assert selected.selected_method == "quad_first"
    assert selected.result.mesh.quads
    assert [attempt["method"] for attempt in selected.attempts] == ["auto", "quad_first"]


def test_native_request_through_automation_releases():
    selected = generate_automatic_mesh_result(slot_plate(), strategy="native", **_refined())
    assert selected.selected_method == "native"
    assert selected.result.mesh.quads


@pytest.mark.parametrize("strategy", ["auto", "native"])
def test_strict_method_still_refuses(strategy):
    with pytest.raises((SeedingConflict, MeshError)) as caught:
        generate_automatic_mesh_result(
            slot_plate(), strategy=strategy, automation=MeshAutomationOptions(strict_method=True), **_refined())
    assert _infeasible(caught.value)


def test_refused_fallback_reports_the_seeding_contradiction(monkeypatch):
    real = recovery_module.generate_hybrid_mesh_result
    seen = []

    def refuse_quad_first(geometry, **options):
        seen.append(options.get("quad_options") is not None)
        if seen[-1]:
            raise recovery_module.QuadPublicUnsupported("quad refused")
        return real(geometry, **options)

    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", refuse_quad_first)
    with pytest.raises((SeedingConflict, MeshError)) as caught:
        _automatic(slot_plate(), strategy="auto", **_refined())
    assert _infeasible(caught.value)
    assert seen == [False, True]  # never the all-triangle native recipe


@pytest.mark.parametrize("extra", [
    {"structural_preparation": None},
    {"structural_preparation": True},
    {"beam_edges": iter([1])},
], ids=["default-preparation", "preparation-on", "one-shot-iterator"])
def test_requests_quad_first_cannot_honour_keep_refusing(extra):
    with pytest.raises((SeedingConflict, MeshError)) as caught:
        _automatic(slot_plate(), strategy="auto", **_refined(), **extra)
    assert _infeasible(caught.value)


def test_beams_survive_the_fallback():
    selected = _automatic(slot_plate(), strategy="auto", beam_edges=(1,), **_refined())
    assert selected.selected_method == "quad_first" and selected.result.mesh.beams


@pytest.mark.parametrize("failure", [MeshError("quality gate"), SeedingConflict("did not settle")],
                         ids=["plain-mesh-error", "unproven-seeding"])
def test_any_fallback_failure_keeps_the_proof(monkeypatch, failure):
    real = recovery_module.generate_hybrid_mesh_result

    def refuse_quad_first(geometry, **options):
        if options.get("quad_options") is not None:
            raise failure
        return real(geometry, **options)

    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", refuse_quad_first)
    with pytest.raises((SeedingConflict, MeshError)) as caught:
        _automatic(slot_plate(), strategy="auto", **_refined())
    notes = " ".join(getattr(caught.value, "__notes__", ()))
    assert "no solution" in f"{caught.value} {notes}"
    assert "did not settle" not in str(caught.value)


def test_inspection_regenerates_the_quad_first_candidate(monkeypatch):
    real = recovery_module.generate_hybrid_mesh_result

    def refuse_admission(geometry, **options):
        if options.get("quad_options") is not None and options.get("qualified_s3", True):
            raise recovery_module.S3QualityError.__new__(recovery_module.S3QualityError)
        return real(geometry, **options)

    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", refuse_admission)
    selected = _automatic(slot_plate(), strategy="auto",
                          automation=MeshAutomationOptions(allow_inspection=True), **_refined())
    assert (selected.status, selected.selected_method) == ("inspection_only", "quad_first")


def test_failed_release_retry_reports_the_proof(monkeypatch):
    import anymesher.hybrid as hybrid_module

    real, calls = hybrid_module.solve_seeding, []

    def second_fails(*args, **kwargs):
        calls.append(None)
        if len(calls) == 2:
            raise SeedingConflict("edge seeding did not settle")
        return real(*args, **kwargs)

    monkeypatch.setattr(hybrid_module, "solve_seeding", second_fails)
    with pytest.raises(SeedingInfeasible):
        generate_hybrid_mesh_result(slot_plate(), strategy="native", **_refined())
    assert len(calls) == 2


def _refuse_quad_admission(monkeypatch, on_retry=None):
    real = recovery_module.generate_hybrid_mesh_result

    def refuse(geometry, **options):
        if options.get("quad_options") is not None:
            if options.get("qualified_s3", True):
                error = recovery_module.S3QualityError.__new__(recovery_module.S3QualityError)
                error.inspectable_result = None
                raise error
            if on_retry is not None:
                raise on_retry
        return real(geometry, **options)

    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", refuse)


@pytest.mark.parametrize("failure", [MeshError("retry refused"), SeedingConflict("retry refused")],
                         ids=["mesh-error", "seeding-conflict"])
def test_failed_inspection_retry_keeps_the_proof(monkeypatch, failure):
    _refuse_quad_admission(monkeypatch, on_retry=failure)
    with pytest.raises(type(failure), match="retry refused") as caught:
        _automatic(slot_plate(), strategy="auto",
                   automation=MeshAutomationOptions(allow_inspection=True), **_refined())
    assert "no solution" in " ".join(getattr(caught.value, "__notes__", ()))


def test_inspection_record_keeps_the_quad_first_elements(monkeypatch):
    from types import SimpleNamespace

    real, named = recovery_module.generate_hybrid_mesh_result, []

    def refuse(geometry, **options):
        if options.get("quad_options") is not None:
            error = recovery_module.S3QualityError.__new__(recovery_module.S3QualityError)
            result = error.inspectable_result = real(geometry, **dict(options, qualified_s3=False))
            element, nodes = min(result.mesh.tris.items())
            named.append(element)
            error.admission = SimpleNamespace(elements=[SimpleNamespace(element_id=element, admitted=False)])
            error.refused_corners = (tuple(tuple(map(float, result.mesh.nodes[n])) for n in nodes),)
            raise error
        return real(geometry, **options)

    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", refuse)
    selected = _automatic(slot_plate(), strategy="auto",
                          automation=MeshAutomationOptions(allow_inspection=True), **_refined())
    assert named[-1] in selected.attempts[-1]["problem_element_ids"]


@pytest.mark.parametrize("spelling", [" NATIVE ", "Native"])
def test_strict_method_holds_for_any_spelling(spelling):
    with pytest.raises((SeedingConflict, MeshError)) as caught:
        generate_automatic_mesh_result(
            slot_plate(), strategy=spelling, automation=MeshAutomationOptions(strict_method=True), **_refined())
    assert _infeasible(caught.value)


def test_automatic_spelling_still_falls_back():
    assert _automatic(slot_plate(), strategy=" AUTO ", **_refined()).selected_method == "quad_first"


def slot_plate_with_island():
    from anygeometry.surfaces import Plane

    g = slot_plate()
    origin = (0.5, 0.0, 0.0)
    points = [g.add_point(origin[0] + x, y, 0.0) for x, y in ((0, 0), (0.12, 0), (0.12, 0.12), (0, 0.12))]
    edges = [g.add_line(a, b) for a, b in zip(points, points[1:] + points[:1])]
    island = g.add_face(edges, surface=Plane(origin, (0.12, 0.0, 0.0), (0.0, 0.12, 0.0)))
    return g, island


def _mixed(island):
    from anymesher.quad.options import QuadMeshingOptions

    return dict(strategy="native", quad_options=QuadMeshingOptions(), quad_face_ids=(island,),
                layout_policy="existing", native_backend="python", **_refined())


def test_a_request_with_quad_faces_never_releases():
    g, island = slot_plate_with_island()
    with pytest.raises(SeedingInfeasible):
        generate_hybrid_mesh_result(g, **_mixed(island))


def test_strict_mixed_request_still_refuses():
    g, island = slot_plate_with_island()
    with pytest.raises((SeedingConflict, MeshError)) as caught:
        generate_automatic_mesh_result(g, automation=MeshAutomationOptions(strict_method=True), **_mixed(island))
    assert _infeasible(caught.value)


@pytest.mark.parametrize("extra", [
    {"certification_mode": "strict"},
    {"audit_policy": object()},
    {"change_set": object()},
    {"recombine": False},
    {"native_options": {"point_placement": "frontal_delaunay", "metric_mode": "isotropic_spatial"}},
], ids=["strict-certification", "audit-policy", "change-set", "triangles", "native-options"])
def test_a_control_quad_first_would_drop_keeps_refusing(monkeypatch, extra):
    real = recovery_module.generate_hybrid_mesh_result
    quad_calls = []

    def watch(geometry, **options):
        if options.get("quad_options") is not None:
            quad_calls.append(None)
        return real(geometry, **options)

    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", watch)
    with pytest.raises(Exception):
        _automatic(slot_plate(), strategy="auto", **_refined(), **extra)
    assert quad_calls == []


def test_product_style_controls_still_fall_back():
    selected = _automatic(
        slot_plate(), strategy="auto", certification_mode="interactive", native_backend="auto",
        native_options=None, recombine=True, qualified_s3=False, seeding=None, change_set=None,
        beam_edges=(), member_ids=None, overrides={}, quad_options=None, layout_policy="existing",
        **_refined())
    assert selected.selected_method == "quad_first"


@pytest.mark.parametrize("extra", [{"native_options": {"bogus": 1}}, {"structural_preparation": "bogus"}],
                         ids=["native-options", "preparation"])
def test_judging_the_request_never_raises(extra):
    # An invalid control keeps the mesher's own refusal, raised where it always was.
    assert recovery_module._seeding_fallback_applies({"strategy": "auto", **extra}) is False


@pytest.mark.parametrize("backend", ["native", "cpp", object()], ids=["native", "cpp", "adapter"])
def test_a_required_backend_keeps_refusing(backend):
    request = {"strategy": "auto", "structural_preparation": NO_CONNECTIONS}
    assert recovery_module._seeding_fallback_applies(request)
    assert not recovery_module._seeding_fallback_applies({**request, "native_backend": backend})


@pytest.mark.parametrize("backend", [None, "auto", "python", " Python "])
def test_the_product_backends_fall_back(backend):
    assert recovery_module._seeding_fallback_applies(
        {"strategy": "auto", "structural_preparation": NO_CONNECTIONS, "native_backend": backend,
         "layout_policy": "existing"})


def test_a_one_shot_face_selector_keeps_refusing():
    g = slot_plate()
    with pytest.raises((SeedingConflict, MeshError)) as caught:
        _automatic(g, strategy="auto", face_ids=iter(tuple(g.faces)), **_refined())
    assert _infeasible(caught.value)


def test_inspection_reason_is_the_quad_first_refusal(monkeypatch):
    real = recovery_module.generate_hybrid_mesh_result

    def refuse(geometry, **options):
        if options.get("quad_options") is not None and options.get("qualified_s3", True):
            error = recovery_module.S3QualityError("quad-first admission refused")
            raise error
        return real(geometry, **options)

    monkeypatch.setattr(recovery_module, "generate_hybrid_mesh_result", refuse)
    selected = _automatic(slot_plate(), strategy="auto",
                          automation=MeshAutomationOptions(allow_inspection=True), **_refined())
    assert selected.attempts[-1]["reason"] == "quad-first admission refused"


def test_the_fallback_is_judged_by_the_policy_given_at_entry():
    policy = {"quality_policy": {"maximum_aspect_ratio": 1.01, "minimum_scaled_jacobian": 0.01,
                                 "minimum_angle": 1.0, "maximum_angle": 179.0, "maximum_warpage": 1.0},
              "max_element_growth": 100.0}

    def loosen(phase):
        policy["quality_policy"]["maximum_aspect_ratio"] = 100.0

    with pytest.raises(Exception) as caught:
        _automatic(slot_plate(), strategy="auto", quality_options=policy, cancellation_check=loosen, **_refined())
    assert "quality policy failed" in f"{caught.value} {getattr(caught.value, '__notes__', '')}"


class _ReadOnce:
    """A sequence with no ``__iter__`` whose items can be read only once."""

    def __init__(self, items):
        self._items = iter(items)

    def __getitem__(self, index):
        try:
            return next(self._items)
        except StopIteration:
            raise IndexError(index)


class _OwnList(list):
    pass


@pytest.mark.parametrize("extra", [
    {"beam_edges": _ReadOnce([1])},
    {"beam_edges": _OwnList([1])},
    {"overrides": {1: _ReadOnce([2])}},
    {"member_ids": range(0)},
], ids=["read-once", "list-subclass", "nested", "range"])
def test_only_exact_built_in_values_fall_back(extra):
    assert not recovery_module._seeding_fallback_applies(
        {"strategy": "auto", "structural_preparation": NO_CONNECTIONS, **extra})


def test_anyfem_automatic_request_reaches_the_fallback():
    """The keywords and exact value types of ANYfem's Automatic request (captured 2026-12-04)."""
    from anymesher.native_v2 import NativeMeshingOptions
    from anymesher.structured import StructuredMeshingOptions

    g = slot_plate()
    selected = generate_automatic_mesh_result(
        g, automation=MeshAutomationOptions(), fallback_structured_options=None,
        target_size=0.03, strategy="auto", overrides={}, beam_edges=(), beam_offsets={}, member_ids=(),
        face_ids=tuple(sorted(g.faces)), seeding=None,
        refinements=[refine_at((0.0, A, 0.0), 0.01, radius=0.04)], order="linear",
        certification_mode="interactive", change_set=None, cancellation_check=None, native_backend="auto",
        quad_options=None, layout_policy="existing", quad_t3_minimum_angle=15.0, quad_t3_angle_action="error",
        structural_preparation=dict(NO_CONNECTIONS), mutation_policy="working_copy", qualified_s3=False,
        structured_options=None, recombine=True, native_options=NativeMeshingOptions())
    assert selected.selected_method == "quad_first"
    # The uniform request also carries structured options and an owner callback.
    assert recovery_module._seeding_fallback_applies({
        "strategy": "auto", "structural_preparation": dict(NO_CONNECTIONS),
        "structured_options": StructuredMeshingOptions(), "cancellation_check": lambda phase: None})
