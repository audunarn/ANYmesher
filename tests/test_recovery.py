"""Small controls for the opt-in automatic recovery contract."""

from anygeometry import GeometryModel
from types import SimpleNamespace

import pytest

from anymesher import MeshAutomationOptions, generate_automatic_mesh_result
from anymesher.quad.options import QuadMeshingOptions
from anymesher.quad.public_integration import QuadCapabilityMissing


@pytest.mark.parametrize('kind',('quad','structured'))
def test_completed_quality_refusal_can_try_the_native_triangle_recipe(monkeypatch,kind):
    import anymesher.recovery as recovery
    from anymesher.errors import StructuredQualityRejected
    from anymesher.quad.validate import QuadQualityRejected
    generate=recovery.generate_hybrid_mesh_result
    calls=[]
    def reject_completed_candidate(geometry,**options):
        calls.append((options.get('strategy'),options.get('recombine')))
        if options.get('strategy')=='auto':
            error=QuadQualityRejected if kind=='quad' else StructuredQualityRejected
            raise error('completed candidate failed its existing quality gate')
        return generate(geometry,**options)
    monkeypatch.setattr(recovery,'generate_hybrid_mesh_result',reject_completed_candidate)
    result=generate_automatic_mesh_result(_plate(),automation=MeshAutomationOptions(),
        strategy='auto',target_size=.25,order='linear',native_backend='python')
    assert result.status=='ready' and result.selected_method=='native'
    assert calls[-1]==('native',False)
    assert result.mesh.tris and not result.mesh.quads
    assert result.attempts[0]['status']=='rejected'
    with pytest.raises((QuadQualityRejected,StructuredQualityRejected)):
        generate_automatic_mesh_result(_plate(),automation=MeshAutomationOptions(strict_method=True),
            strategy='auto',target_size=.25,order='linear',native_backend='python')


def _plate() -> GeometryModel:
    geometry = GeometryModel()
    geometry.add_plate(geometry.add_points((
        (0.0, 0.0, 0.0), (1.0, 0.0, 0.0),
        (1.0, 1.0, 0.0), (0.0, 1.0, 0.0),
    )))
    return geometry


def test_missing_preferred_capability_uses_existing_automatic_route(monkeypatch):
    import anymesher.recovery as recovery

    generate = recovery.generate_hybrid_mesh_result

    def without_quad_worker(geometry, **options):
        if options.get("quad_options") is not None:
            raise QuadCapabilityMissing("test worker unavailable")
        return generate(geometry, **options)

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", without_quad_worker)
    geometry = _plate()
    before = (str(geometry.model_id), geometry.revision)
    result = generate_automatic_mesh_result(
        geometry,
        automation=MeshAutomationOptions(),
        strategy="native", quad_options=QuadMeshingOptions(),
        target_size=0.25, order="linear", native_backend="python",
    )
    assert result.selected_method == "auto"
    assert result.status == "ready"
    assert [item["status"] for item in result.attempts] == ["rejected", "selected"]
    assert result.mesh.num_elements > 0
    assert (str(geometry.model_id), geometry.revision) == before
    with pytest.raises(QuadCapabilityMissing, match="worker unavailable"):
        generate_automatic_mesh_result(
            geometry,
            automation=MeshAutomationOptions(strict_method=True),
            strategy="native", quad_options=QuadMeshingOptions(),
            target_size=0.25, order="linear", native_backend="python",
        )


def test_automatic_analytic_trim_selects_chart_recipe_and_retains_budgets():
    from types import SimpleNamespace
    from anygeometry import EllipticArc
    from anymesher.native_v2 import NativeMeshingOptions
    from anymesher.recovery import _attempt_options,_prefer_analytic_trim_recipe
    arc=EllipticArc((0.,0.,0.),(2.,0.,0.),(0.,1.,0.),0.,1.)
    geometry=SimpleNamespace(edges={1:SimpleNamespace(curve=arc)}, faces={})
    settings=NativeMeshingOptions(max_insertions=37,max_topology_operations=129,
                                  cancellation_interval=7)
    first={'strategy':'auto','order':'linear','native_options':settings,'recombine':True}
    recipes=_attempt_options(first,None)
    chosen=_prefer_analytic_trim_recipe(geometry,first,recipes)
    assert [method for method,_ in chosen]==['native','auto']
    native=chosen[0][1]['native_options']
    assert native.point_placement=='frontal_delaunay' and native.metric_mode=='isotropic_spatial'
    assert (native.max_insertions,native.max_topology_operations,native.cancellation_interval)==(37,129,7)
    assert chosen[0][1]['recombine'] is False
    assert chosen[0][1]['_native_surface_options'].quality_policy.minimum_angle == 15.0
    assert first['native_options'] is settings and recipes[0][1]['native_options'] is settings
    for changes in ({'strategy':'native'},{'strategy':'mapped'},{'order':'quadratic'},
                    {'native_options':NativeMeshingOptions(point_placement='frontal_delaunay',
                                                           metric_mode='isotropic_spatial')}):
        requested={**first,**changes}
        original=_attempt_options(requested,None)
        assert _prefer_analytic_trim_recipe(geometry,requested,original) is original
    assert _prefer_analytic_trim_recipe(_plate(),first,recipes) is recipes


def test_authored_extrusion_selects_owner_region_recipe_before_preparation(monkeypatch):
    import anygeometry
    from anymesher.recovery import _attempt_options, _prefer_analytic_trim_recipe
    model = _plate()
    points = model.add_points(((0,0,0),(.5,.05,0),(1,.05,0),(1.5,0,0)))
    wall, = model.extrude((model.add_spline(points[0],points[1:-1],points[-1]),),(0,0,1))
    first = {'strategy':'auto','order':'linear'}
    recipes = _attempt_options(first,None)
    assert _prefer_analytic_trim_recipe(model,first,recipes)[0][0] == 'native'
    selected = {**first,'face_ids':tuple(face for face in model.faces if face != wall)}
    assert _prefer_analytic_trim_recipe(model,selected,recipes) is recipes
    monkeypatch.delattr(anygeometry,'query_material_surface_regions')
    assert _prefer_analytic_trim_recipe(model,first,recipes) is recipes


def test_strict_automatic_request_does_not_select_a_material_recipe(monkeypatch):
    import anymesher.recovery as recovery
    def forbidden(*args):
        raise AssertionError('strict request must not change discretization preference')
    monkeypatch.setattr(recovery,'_prefer_analytic_trim_recipe',forbidden)
    result=generate_automatic_mesh_result(_plate(),automation=MeshAutomationOptions(strict_method=True),
        strategy='auto',target_size=.25,order='linear',native_backend='python')
    assert result.status=='ready' and result.selected_method=='auto'


def test_automatic_region_hint_preserves_generator_face_selection(monkeypatch):
    import anymesher.recovery as recovery
    geometry = _plate()
    points = geometry.add_points(((0,0,0),(.5,.05,0),(1,.05,0),(1.5,0,0)))
    geometry.extrude((geometry.add_spline(points[0],points[1:-1],points[-1]),),(0,0,1))
    expected = tuple(geometry.faces)
    class Stop(BaseException):
        pass
    def capture(model, **options):
        assert options['strategy'] == 'native'
        assert options['face_ids'] == expected
        raise Stop
    monkeypatch.setattr(recovery,'generate_hybrid_mesh_result',capture)
    with pytest.raises(Stop):
        generate_automatic_mesh_result(geometry,strategy='auto',
            face_ids=(face for face in expected))


def _nonextruded_coons():
    from anygeometry import CoonsSurface
    import numpy as np
    surface = CoonsSurface(bottom=np.asarray(((0,0,0),(2,0,0))),
        right=np.asarray(((2,0,0),(2,1,.5))),
        top=np.asarray(((0,1,0),(2,1,.5))),left=np.asarray(((0,0,0),(0,1,0))))
    model = GeometryModel()
    points = model.add_points([surface.evaluate(*uv) for uv in ((0,0),(1,0),(1,1),(0,1))])
    edges = [model.add_line(points[i],points[(i+1)%4]) for i in range(4)]
    model.add_face(edges,corners=(0,1,2,3),surface=surface)
    return model


def test_nonextruded_coons_hint_can_recover_to_existing_automatic_route(monkeypatch):
    import anymesher.recovery as recovery
    generate = recovery.generate_hybrid_mesh_result
    generated = []

    def observe(geometry, **options):
        generated.append(options["strategy"])
        return generate(geometry, **options)

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", observe)
    model = _nonextruded_coons()
    result = generate_automatic_mesh_result(model,strategy='auto',target_size=.5,
        order='linear',native_backend='python',structural_preparation=False)
    assert result.status == 'ready' and result.selected_method == 'auto'
    assert result.attempts[0]['error_type'] == 'NativeSurfaceUnsupported'
    assert generated == ["auto"]


def test_coons_recovery_propagates_callback_resolution_error(monkeypatch):
    import anymesher.recovery as recovery
    from anymesher._material_region_binding import _SourceCellResolutionRequired

    failure = _SourceCellResolutionRequired("caller stopped")
    attempts = []

    def callback(phase):
        if phase == "inside automatic candidate":
            raise failure

    def run_candidate(geometry, **options):
        attempts.append(options["strategy"])
        options["cancellation_check"]("inside automatic candidate")

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", run_candidate)
    with pytest.raises(_SourceCellResolutionRequired) as raised:
        generate_automatic_mesh_result(_nonextruded_coons(), strategy="auto", target_size=.5,
                                       cancellation_check=callback)
    assert raised.value is failure and attempts == ["auto"]


# --- Speculative explicit quad-first attempt (GUI tripod regression, owner decision R1, 2026-11-29) ---
# An executable quad-first request (quad_options given) that the analytic-trim hint would have put behind
# the native recipe is attempted once first. If it fails, the b16ac98 recipe order and bookkeeping run
# unchanged, reusing the memoized quad-first outcome; only the attempts list gains one leading entry.


from anymesher.s3_quality import S3QualityError  # noqa: E402


def _plate_with_arc_edge() -> GeometryModel:
    from math import pi
    from anygeometry import EllipticArc
    geometry = _plate()
    start, end = geometry.add_points(((4.0, 0.0, 0.0), (3.0, 1.0, 0.0)))
    geometry.add_curve(start, end, EllipticArc((3.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), 0.0, pi / 2))
    return geometry


def _scripted(monkeypatch, outcomes):
    """Replace the hybrid generator: outcomes maps a route ('quad_first', 'native', 'auto', 'inspection')
    to an exception to raise; routes not listed run the real generator on the plain plate."""
    import anymesher.recovery as recovery
    generate = recovery.generate_hybrid_mesh_result
    calls = []

    def fake(geometry, **options):
        route = ("inspection" if options.get("qualified_s3") is False else
                 "quad_first" if options.get("quad_options") is not None else str(options.get("strategy")))
        calls.append(route)
        outcome = outcomes.get(route)
        if outcome is not None:
            raise outcome
        return generate(_plate(), **options)

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", fake)
    return calls


def _auto(geometry, **changes):
    return generate_automatic_mesh_result(geometry, **{
        "automation": MeshAutomationOptions(), "strategy": "auto", "quad_options": QuadMeshingOptions(),
        "target_size": 0.25, "order": "linear", "native_backend": "python", **changes})


def test_hint_order_is_unchanged_and_explicit_quad_first_is_tried_first(monkeypatch):
    from anymesher.recovery import _attempt_options, _prefer_analytic_trim_recipe
    geometry = _plate_with_arc_edge()
    request = {'strategy': 'auto', 'quad_options': QuadMeshingOptions(), 'order': 'linear'}
    # The recipe list itself is the b16ac98 one (native first) ...
    assert [m for m, _ in _prefer_analytic_trim_recipe(geometry, request, _attempt_options(request, None))] \
        == ['native', 'quad_first', 'auto']
    # ... but the explicit request runs first and, when it succeeds, is the result.
    calls = _scripted(monkeypatch, {})
    result = _auto(geometry)
    assert calls == ["quad_first"]
    assert result.status == "ready" and result.selected_method == "quad_first"
    assert [(a["method"], a["status"]) for a in result.attempts] == [("quad_first", "selected")]


def test_bare_quad_first_strategy_is_not_speculated(monkeypatch):
    """Codex r4: a bare strategy='quad_first' without quad_options is not executable; base order only."""
    calls = _scripted(monkeypatch, {})
    result = _auto(_plate_with_arc_edge(), strategy="quad_first", quad_options=None)
    assert calls[0] == "native" and result.selected_method == "native"


def test_failed_speculative_quad_first_then_native_success_matches_base(monkeypatch):
    """Codex r5 cases: a plain MeshError of the speculative attempt leads to the base order."""
    from anymesher.errors import MeshError
    calls = _scripted(monkeypatch, {"quad_first": MeshError("plain quad refusal")})
    result = _auto(_plate_with_arc_edge())
    assert calls == ["quad_first", "native"]
    assert result.status == "ready" and result.selected_method == "native"
    assert [(a["method"], a["status"], a.get("speculative")) for a in result.attempts] == [
        ("quad_first", "rejected", True), ("native", "selected", None)]


def test_base_order_replays_the_memoized_quad_first_outcome(monkeypatch):
    """Native refused (recoverable); the base order then reaches quad-first, which replays the memoized
    plain error without generating again and stops recovery exactly as on b16ac98."""
    from anymesher.errors import MeshError
    plain = MeshError("plain quad refusal")
    calls = _scripted(monkeypatch, {"quad_first": plain, "native": S3QualityError("native refused")})
    with pytest.raises(MeshError) as caught:
        _auto(_plate_with_arc_edge(), automation=MeshAutomationOptions(allow_inspection=False))
    assert caught.value is plain
    assert calls == ["quad_first", "native"]


def test_speculative_attempt_still_raises_when_strict_cancelled_or_out_of_time(monkeypatch):
    from anymesher.errors import MeshError
    from anymesher.recovery import MeshRecoveryIncomplete
    plain = MeshError("plain quad refusal")
    calls = _scripted(monkeypatch, {"quad_first": plain})
    with pytest.raises(MeshError) as caught:
        _auto(_plate_with_arc_edge(), automation=MeshAutomationOptions(strict_method=True))
    assert caught.value is plain and calls == ["quad_first"]
    expired = MeshRecoveryIncomplete("automatic meshing time budget expired during test")
    calls = _scripted(monkeypatch, {"quad_first": expired})
    with pytest.raises(MeshRecoveryIncomplete) as caught:
        _auto(_plate_with_arc_edge())
    assert caught.value is expired and calls == ["quad_first"]
    sentinel = MeshError("callback refusal")

    def callback(phase):
        if phase == "automatic meshing: quad_first":
            raise sentinel

    calls = _scripted(monkeypatch, {})
    with pytest.raises(MeshError) as caught:
        _auto(_plate_with_arc_edge(), cancellation_check=callback)
    assert caught.value is sentinel and calls == []


def test_all_routes_failing_inspects_the_base_preferred_recipe(monkeypatch):
    """Codex r6 #1: quad-first capability missing, native and auto refused at admission. As on b16ac98,
    inspection regenerates the base-order first recipe (native) and the result is inspection_only;
    without inspection the base-order first recoverable error (native's) is raised."""
    from anymesher.quad.public_integration import QuadCapabilityMissing
    native_refusal = S3QualityError("native admission refusal")
    outcomes = {"quad_first": QuadCapabilityMissing("worker unavailable"), "native": native_refusal,
                "auto": S3QualityError("auto admission refusal")}
    calls = _scripted(monkeypatch, outcomes)
    result = _auto(_plate_with_arc_edge())
    assert result.status == "inspection_only" and result.selected_method == "native"
    assert calls == ["quad_first", "native", "auto", "inspection"]  # quad-first is not generated twice
    assert [(a["method"], a["status"]) for a in result.attempts] == [
        ("quad_first", "rejected"), ("native", "rejected"), ("quad_first", "rejected"),
        ("auto", "rejected"), ("native", "inspection_only")]
    _scripted(monkeypatch, outcomes)
    with pytest.raises(S3QualityError) as caught:
        _auto(_plate_with_arc_edge(), automation=MeshAutomationOptions(allow_inspection=False))
    assert caught.value is native_refusal


def test_inspection_record_finds_the_refused_triangle_in_the_published_mesh(monkeypatch):
    """The refusal numbered another mesh; its triangle is found by its corners, under the number it has here."""
    from anymesher.quad.public_integration import QuadCapabilityMissing
    native_refusal = S3QualityError("native admission refusal")
    native_refusal.admission = SimpleNamespace(elements=[SimpleNamespace(element_id=999, admitted=False)])
    _scripted(monkeypatch, {"quad_first": QuadCapabilityMissing("worker unavailable"), "native": native_refusal,
                            "auto": S3QualityError("auto admission refusal")})
    plain = _auto(_plate_with_arc_edge(), recombine=False)
    assert plain.status == "inspection_only" and plain.attempts[-1]["problem_element_ids"] == []
    number, nodes = sorted(plain.mesh.tris.items())[3]
    native_refusal.refused_corners = (tuple(tuple(map(float, plain.mesh.nodes[n])) for n in nodes),)
    result = _auto(_plate_with_arc_edge(), recombine=False)
    assert result.attempts[-1]["problem_element_ids"] == [number]
    assert [999] in [attempt.get("problem_element_ids") for attempt in result.attempts[:-1]]


def test_consumable_request_values_keep_the_base_order_untouched(monkeypatch):
    """D1 (Codex r7 #1, r8 #2/#3): a request carrying a value that iteration can use up (an iterator,
    or an iterable that is not a plain container) is not speculated; the b16ac98 order runs with the
    caller's objects unchanged (no eager conversion)."""
    import anymesher.recovery as recovery
    generate = recovery.generate_hybrid_mesh_result
    stream = iter([1])
    seen = []

    def fake(geometry, **options):
        seen.append(("quad_first" if options.get("quad_options") is not None else options.get("strategy"),
                     options.get("beam_edges") is stream))
        return generate(_plate(), **{**options, "beam_edges": ()})

    monkeypatch.setattr(recovery, "generate_hybrid_mesh_result", fake)
    result = _auto(_plate_with_arc_edge(), beam_edges=stream)
    assert seen == [("native", True)]
    assert result.selected_method == "native"
    assert not any(a.get("speculative") for a in result.attempts)


def test_plain_request_values_are_speculated():
    from anymesher.recovery import _plain_request_value
    import numpy as np
    for value in (None, 1, 2.5, True, "x", b"x", (1, 2), [1], range(3), frozenset({1}), {"a": 1},
                  np.arange(3), QuadMeshingOptions(), MeshAutomationOptions(), print):
        assert _plain_request_value(value), value

    class Stream:
        def __iter__(self):
            return iter([1])

    for value in (iter([1]), (x for x in (1,)), Stream(), {1, 2}.__iter__()):
        assert not _plain_request_value(value), value


def test_any_exception_from_the_speculative_attempt_is_memoized_and_replayed(monkeypatch):
    """D1 (Codex r8 #1): a non-MeshError from the speculative attempt does not stop the job before the
    b16ac98 order runs; native succeeds as on b16ac98. If the base order reaches quad-first, the same
    exception object is replayed (b16ac98 raised it from that step)."""
    overflow = OverflowError("quad-only control out of range")
    calls = _scripted(monkeypatch, {"quad_first": overflow})
    result = _auto(_plate_with_arc_edge())
    assert calls == ["quad_first", "native"] and result.selected_method == "native"
    assert [(a["method"], a["status"], a.get("error_type")) for a in result.attempts][0] == (
        "quad_first", "rejected", "OverflowError")
    calls = _scripted(monkeypatch, {"quad_first": overflow, "native": S3QualityError("native refused")})
    with pytest.raises(OverflowError) as caught:
        _auto(_plate_with_arc_edge())
    assert caught.value is overflow and calls == ["quad_first", "native"]


def test_invalid_quad_options_are_not_speculated(monkeypatch):
    """Codex r7 #4 (contract C1): speculate only when quad_options validates cleanly; otherwise the
    b16ac98 order runs unchanged (native first, which clears quad_options)."""
    from anymesher.quad.options import QuadMeshingOptions as Options
    raw = dict(Options().to_dict(), seed_mode=[])
    with pytest.raises(Exception):
        Options.coerce(raw)
    calls = _scripted(monkeypatch, {})
    result = _auto(_plate_with_arc_edge(), quad_options=raw)
    assert calls[0] == "native" and result.selected_method == "native"
    assert not any(a.get("speculative") for a in result.attempts)
