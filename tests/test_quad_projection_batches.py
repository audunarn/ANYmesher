"""Opt-in projection-batch prefetch: activation, exactness, fallbacks, cleanup.

These tests use small fakes for the owner/chart/domain (the module only
trusts exact native types, which the fixtures substitute together with a
sensitive stand-in for the native-method snapshot) and a fake pool that
submits exactly like the real one (``fn(*args, cancellation_check=...)``,
``begin_job``/``end_job``).  A few tests use the real classes to prove the
native guard and the real chart dispatch.  No timing assertions; no real
worker is spawned and nothing can wait without a bound.
"""

from __future__ import annotations

import contextvars
import inspect
import multiprocessing
import pickle
import queue
import threading
from concurrent.futures import Future
from types import SimpleNamespace

import numpy as np
import pytest
from anygeometry import GeometryModel as RealModel

import anymesher._parallel_pool as pool_module
import anymesher._projection_batches as pb
from anymesher.charts import FaceChart as RealChart
from anymesher.errors import MeshError
import anymesher.quad.seed as seed_module
from anymesher.quad.seed import _project_loop, rim_projection_batches

OWNER_CALLS: list = []
REAL_JOB = pb._project_job  # the real worker body (the fixture replaces pb's name)
REAL_POOL = pool_module._ParallelPool  # the fixture replaces the pool class with FakePool


# --------------------------------------------------------------------- fakes
class Owner:
    model_id, revision, tolerance = "model", 1, 1.0e-9

    def project_to_face_many(self, face_id, points):
        OWNER_CALLS.append((face_id, np.array(points)))
        return points * 1.0, points[:, :2] * 0.5, np.zeros(len(points))


class Face:
    def __init__(self, geometry, face_id):
        self.geometry, self.face_id = geometry, face_id

    def _targets(self):
        return ((self.geometry, False),)

    @staticmethod
    def _uses_face_ids(function, name, module_function):
        return False

    @staticmethod
    def _projection_batch(value, count):
        assert len(value[0]) == count
        return tuple(value)

    def project(self, points):  # present like the real chart; never called here
        raise AssertionError("serial owner call")


class Domain:
    def __init__(self, owner, face_id, count=40, face=None):
        self.chart = SimpleNamespace(support_view=None, face_chart=face or Face(owner, face_id))
        self.face_id, self.model_id, self.revision = face_id, "model", 1
        self.binding = SimpleNamespace(model_id="model", revision=1)
        self.points = np.random.default_rng(face_id).random((count, 3))

    def assert_current(self, geometry):
        assert geometry.revision == self.revision

    def project_many(self, points, *, _replies=None):
        raise AssertionError("serial owner call")

    def batches(self):
        return [self.points[s:s + 32].copy() for s in range(0, len(self.points), 32)]


class LiveDomain(Domain):
    """A domain whose ``project_many`` answers like the real one: from a reply or serially."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.serial = 0  # owner projections made without a reply

    def project_many(self, points, *, _replies=None):
        array = np.asarray(points, dtype=float)
        projection = None if _replies is None else _replies.take(self, array)
        if projection is None:
            self.serial += 1
            projection = (array * 1.0, array[:, :2] * 0.5, np.zeros(len(array)))
        return tuple((float(u), float(v)) for u, v in projection[1])


# What the guard captured "at import" for the fake classes (the real one holds the real classes).
FROZEN = {(cls, name): vars(cls)[name]
          for cls in (Domain, LiveDomain, Face) for name in ("project", "project_many") if name in vars(cls)}
FROZEN[(RealChart, "project")] = vars(RealChart)["project"]


def frozen_canonical(holder, name):
    function = FROZEN.get((holder, name))
    return None if function is None else (function, function.__code__)


def fake_job(payload, cancellation_check=None):
    """Stands in for the worker body; polls like the real one."""
    if cancellation_check is not None:
        cancellation_check(pb._MODEL_LABEL)
    _, _, faces = payload
    out = []
    for face_id, batches in faces:
        rows = []
        for a in batches:
            if cancellation_check is not None:
                cancellation_check(pb._LABEL)
            rows.append((a * 1.0, a[:, :2] * 0.5, np.zeros(len(a))))
        out.append((face_id, rows))
    return out


class FakePool:
    """Real submission shape: cooperative tasks get ``cancellation_check=_WorkerCancelCheck``."""

    instances: list = []
    survivors: list = []
    dead: tuple = ()
    fail_begin = fail_end = hang = False
    shutdown_error = terminate_error = None
    fail_submit = fail_drain = None  # exceptions raised by submit / drain_results
    dead_from = None  # 1-based dead_workers() call from which a worker counts as dead
    outcome = None  # "cancelled" / "aborted" / "job-cancelled" futures instead of answers

    def __init__(self, workers, name="cold"):
        self.workers, self.calls, self.event = workers, [], threading.Event()
        self.checks = 0
        type(self).instances.append(self)

    def begin_job(self):
        if type(self).fail_begin:
            raise MeshError("parallel pool is shut down")
        self.calls.append("begin")
        self.event.clear()

    def end_job(self):
        if type(self).fail_end:
            raise MeshError("end failed")
        self.calls.append("end")

    def submit(self, fn, *args, cooperative=False):
        assert cooperative
        if type(self).fail_submit is not None:
            raise type(self).fail_submit
        future = Future()
        if type(self).hang:
            return future
        if type(self).outcome == "cancelled":
            future.cancel()
            return future
        if type(self).outcome == "aborted":
            future.set_exception(KeyboardInterrupt())
            return future
        if type(self).outcome == "job-cancelled":
            future.set_exception(pool_module.ParallelJobCancelled("component cancelled before it started"))
            return future
        try:
            future.set_result(fn(*args, cancellation_check=pool_module._WorkerCancelCheck(self.event)))
        except Exception as error:  # the real worker reports errors to the parent
            future.set_exception(error)
        return future

    def drain_results(self, timeout):
        if type(self).fail_drain is not None:
            raise type(self).fail_drain

    def dead_workers(self):
        self.checks += 1
        if type(self).dead_from is not None and self.checks >= type(self).dead_from:
            return (0,)
        return type(self).dead

    def set_cancel(self):
        self.calls.append("cancel")
        self.event.set()

    def cancel_pending(self):
        self.calls.append("pending")

    def shutdown(self, terminate_first=False, **kwargs):
        self.calls.append(("shutdown", terminate_first))
        error = type(self).terminate_error if terminate_first else type(self).shutdown_error
        if error is not None:
            raise error
        return {"survivors": list(type(self).survivors)}


@pytest.fixture
def fakes(monkeypatch):
    OWNER_CALLS.clear()
    monkeypatch.setattr(pb, "GeometryModel", Owner)
    monkeypatch.setattr(pb, "CylindricalQuadDomain", Domain)
    monkeypatch.setattr(pb, "FaceChart", Face)
    monkeypatch.setattr(pb, "anygeometry", SimpleNamespace(
        to_dict=lambda o: {"revision": o.revision}, from_dict=lambda d: Owner(),
        backend_info=lambda: {"backend": "python"}))
    # Sensitive to a class-level replacement of the owner method, like the real snapshot.
    monkeypatch.setattr(pb, "_native", lambda: (vars(Owner)["project_to_face_many"],))
    monkeypatch.setattr(pb, "_canonical", frozen_canonical)  # the fake classes' import-time methods
    monkeypatch.setattr(pb, "_gil_enabled", lambda: True)
    monkeypatch.setattr(pb, "MIN_POINTS", 256)  # production floor is 1536; fixtures stay small
    monkeypatch.setattr(pb, "_project_job", fake_job)
    monkeypatch.setattr(pool_module, "_ParallelPool", FakePool)
    monkeypatch.setattr(pool_module, "POLL_SECONDS", 0.01)
    FakePool.instances, FakePool.survivors, FakePool.dead = [], [], ()
    FakePool.fail_begin = FakePool.fail_end = FakePool.hang = False
    FakePool.shutdown_error = FakePool.terminate_error = None
    FakePool.fail_submit = FakePool.fail_drain = FakePool.dead_from = FakePool.outcome = None
    return SimpleNamespace(owner=Owner(), monkeypatch=monkeypatch)


def make_domains(owner, count=10):
    return [Domain(owner, face_id) for face_id in range(1, count + 1)]


def prefetch(fakes, domains, poll=lambda label: None, workers="2", batches_of=lambda d: d.batches()):
    return pb.prefetch_rim_projections(
        fakes.owner, domains, batches_of, poll=poll, environ={pb.ENV_WORKERS: workers})


def no_pool(fakes):
    fakes.monkeypatch.setattr(pool_module, "_ParallelPool", lambda *a, **k: pytest.fail("pool"))


# ------------------------------------------------------------------ settings
@pytest.mark.parametrize("text, expected", [
    (None, 0), ("", 0), ("0", 0), ("1", 0), ("9", 0), ("-2", 0), ("abc", 0), ("2.0", 0),
    ("2_0", 0), ("0_2", 0), ("٣", 0), ("2", 2), (" 4 ", 4), ("8", 8)])
def test_worker_environment_parsing(text, expected):
    environ = {} if text is None else {pb.ENV_WORKERS: text}
    assert pb.requested_workers(environ) == expected


def test_partition_is_stable_balanced_and_bounded():
    sizes = [40, 40, 10, 90, 5, 40, 40, 70]
    groups = pb.partition(sizes, 3)
    assert groups == pb.partition(sizes, 3)
    assert len(groups) <= 3 and sorted(i for g in groups for i in g) == list(range(8))
    assert all(g == sorted(g) for g in groups)
    loads = [sum(sizes[i] for i in g) for g in groups]
    assert max(loads) - min(loads) <= max(sizes)


def test_same_is_exact_for_types_and_float_bits():
    assert pb._same({"a": [1, 2.0, (3,)]}, {"a": [1, 2.0, (3,)]})
    assert pb._same(float("nan"), float("nan"))
    assert not pb._same(0.0, -0.0) and not pb._same(1, 1.0) and not pb._same({"a": 1}, {"b": 1})


def test_portable_accepts_only_plain_finite_builtins():
    class D(dict):
        pass

    class F(float):
        pass

    assert pb._portable({"a": [1, "x", None, 1.5, True, (2,)]})
    for bad in ({"a": np.zeros(1)}, {"a": float("nan")}, [float("inf")], D(a=1), {"a": F(1.0)},
                {1: 2}, {"a": np.float64(1.0)}, [object()]):
        assert not pb._portable(bad)


# ------------------------------------------------------------- native guard
def test_real_native_methods_are_canonical_at_import():
    assert pb._BASE is not None and pb._native() == pb._BASE
    names = {f.__qualname__ for f in pb._BASE}
    assert {"GeometryModel.project_to_face_many", "FaceChart.project"} <= names
    assert vars(RealModel)["project_to_face_many"] is pb._BASE[0]
    assert pb._BASE[0].__module__ == "anygeometry.model"
    identity = pb._identity()
    if pb._backend() is None:
        assert identity is None
    else:
        assert identity is not None and identity[4] == pb._backend()


def _forged(module, qualname):
    def replacement(*args, **kwargs):
        return None
    replacement.__module__, replacement.__qualname__ = module, qualname
    return replacement


@pytest.mark.parametrize("holder, name, module, qualname", [
    (RealModel, "project_to_face_many", "anygeometry.model", "GeometryModel.project_to_face_many"),
    (RealChart, "project", "anymesher.charts", "FaceChart.project"),
    (RealChart, "_projection_batch", "anymesher.charts", "FaceChart._projection_batch"),
])
@pytest.mark.parametrize("forge", [False, True])
def test_class_level_replacement_before_prefetch_is_refused(monkeypatch, holder, name, module, qualname, forge):
    # A replacement installed before any prefetch - even one claiming the
    # canonical module and qualname - is neither canonical nor the import-time one.
    replacement = _forged(module, qualname) if forge else (lambda *a, **k: None)
    monkeypatch.setattr(holder, name, replacement)
    assert pb._snapshot() is None and pb._native() is None and pb._identity() is None


def test_replacement_before_import_is_refused_even_if_canonical(monkeypatch):
    monkeypatch.setattr(pb, "_BASE", tuple(reversed(pb._BASE)))  # what a pre-import swap looks like
    assert pb._native() is None and pb._identity() is None


def test_unsupported_native_never_runs_batches_or_the_pool(fakes):
    no_pool(fakes)
    fakes.monkeypatch.setattr(pb, "_native", lambda: None)
    called = []
    assert prefetch(fakes, make_domains(fakes.owner), batches_of=lambda d: called.append(d)) is None
    assert called == []


def test_real_chart_dispatch_agrees_with_the_guard(fakes):
    fakes.monkeypatch.setattr(pb, "FaceChart", RealChart)
    face = RealChart(fakes.owner, 5)
    domain = Domain(fakes.owner, 5, face=face)
    points = domain.batches()[0]
    state = pb._state(fakes.owner)
    assert state is not None and pb._guard(domain, fakes.owner, state, points) is face
    face.project(points)  # the real dispatch makes exactly the owner call the guard proved
    assert [(i, a.tobytes()) for i, a in OWNER_CALLS] == [(5, points.tobytes())]
    # A higher-priority batch method the chart would pick instead withdraws the guard.
    fakes.monkeypatch.setattr(Owner, "project_to_faces", lambda self, ids, p: None, raising=False)
    assert pb._state(fakes.owner) is None and pb._guard(domain, fakes.owner, state, points) is None


def test_guard_refuses_non_genuine_domains_before_batches(fakes):
    no_pool(fakes)
    called = []

    def run(mutate):
        domains = make_domains(fakes.owner)
        for d in domains:
            mutate(d)
        assert prefetch(fakes, domains, batches_of=lambda d: called.append(d)) is None

    run(lambda d: setattr(d.chart, "support_view", object()))
    run(lambda d: setattr(d, "model_id", "other"))
    run(lambda d: setattr(d, "revision", 2))
    run(lambda d: setattr(d.binding, "revision", 2))
    run(lambda d: setattr(d, "face_id", d.face_id + 100))
    run(lambda d: setattr(d.chart.face_chart, "project", lambda points: None))
    run(lambda d: setattr(d.chart.face_chart, "geometry", Owner()))
    run(lambda d: setattr(d, "project_many", lambda points, **k: None))
    run(lambda d: setattr(d.chart.face_chart, "extra", 1))
    assert called == []
    fakes.monkeypatch.setattr(pb, "CylindricalQuadDomain", type("Other", (), {}))
    assert prefetch(fakes, make_domains(fakes.owner), batches_of=lambda d: called.append(d)) is None
    assert called == []


def test_batches_errors_are_speculative_but_other_exceptions_propagate(fakes):
    def refusing(domain):
        raise MeshError("inconsistent source positions")

    assert prefetch(fakes, make_domains(fakes.owner), batches_of=refusing) is None

    class Stop(Exception):
        pass

    def stopping(domain):
        raise Stop

    with pytest.raises(Stop):
        prefetch(fakes, make_domains(fakes.owner), batches_of=stopping)


# ------------------------------------------------------ disabled / ineligible
@pytest.mark.parametrize("workers", [None, "0", "1", "x", "99"])
def test_disabled_never_touches_the_pool(fakes, workers):
    no_pool(fakes)
    environ = {} if workers is None else {pb.ENV_WORKERS: workers}
    assert pb.prefetch_rim_projections(fakes.owner, make_domains(fakes.owner), lambda d: d.batches(),
                                       poll=lambda label: None, environ=environ) is None


def test_small_workloads_do_not_start_a_pool(fakes):
    no_pool(fakes)
    assert prefetch(fakes, make_domains(fakes.owner, 7)) is None
    assert prefetch(fakes, [Domain(fakes.owner, i, 8) for i in range(1, 11)]) is None


def test_unsupported_owner_is_declined(fakes):
    no_pool(fakes)
    assert pb.prefetch_rim_projections(object(), make_domains(fakes.owner), lambda d: d.batches(),
                                       poll=lambda label: None, environ={pb.ENV_WORKERS: "2"}) is None


def test_instance_method_override_declines_before_any_pool(fakes):
    fakes.owner.project_to_face_many = lambda face_id, points: points
    no_pool(fakes)
    assert prefetch(fakes, make_domains(fakes.owner)) is None


def test_malformed_request_batches_are_skipped(fakes):
    no_pool(fakes)
    for bad in (lambda d: [d.points.astype(np.float32)], lambda d: [d.points[:, :2]],
                lambda d: [d.points * np.nan], lambda d: [d.points.tolist()], lambda d: []):
        assert prefetch(fakes, make_domains(fakes.owner), batches_of=bad) is None


# ----------------------------------------------------------------- activation
def test_prefetch_replies_equal_the_requests_and_are_one_shot(fakes):
    domains = make_domains(fakes.owner)
    replies = prefetch(fakes, domains)
    assert replies is not None and len(replies) == 20
    pool, = FakePool.instances
    assert pool.workers == 2 and pool.calls == ["begin", "end", ("shutdown", False)]
    for domain in domains:
        for array in domain.batches():
            points, uv, distances = replies.take(domain, array)
            np.testing.assert_array_equal(points, array)
            np.testing.assert_array_equal(uv, array[:, :2] * 0.5)
            assert replies.take(domain, array) is None  # one shot, serial path next


def test_changed_points_fall_through_without_poisoning_the_rest(fakes):
    domains = make_domains(fakes.owner)
    replies = prefetch(fakes, domains)
    array = domains[0].batches()[0]
    for changed in (array + 1.0e-15, array[:-1], np.nextafter(array, 1.0)):
        assert replies.take(domains[0], changed) is None
    assert replies.take(domains[1], array) is None  # other face, same bytes
    assert replies.take(domains[0], array) is not None


@pytest.mark.parametrize("mutation", ["revision", "tolerance", "method", "instance", "class", "dispatch"])
def test_stale_owner_or_methods_discard_all_replies(fakes, mutation):
    domains = make_domains(fakes.owner)
    replies = prefetch(fakes, domains)
    array = domains[0].batches()[0]
    if mutation == "revision":
        fakes.owner.revision += 1
    elif mutation == "tolerance":
        fakes.owner.tolerance = 1.0e-6
    elif mutation in ("method", "instance"):
        fakes.owner.project_to_face_many = lambda face_id, points: points
    elif mutation == "class":
        fakes.monkeypatch.setattr(Owner, "project_to_face_many", lambda self, f, p: p)
    else:  # a different first dispatch target than the owner
        fakes.monkeypatch.setattr(
            Face, "_targets", lambda self: ((SimpleNamespace(project_to_face_many=len), False),))
    assert replies.take(domains[0], array) is None
    assert replies.take(domains[2], domains[2].batches()[0]) is None  # dead for good


@pytest.mark.parametrize("mutation", ["support", "domain", "geometry", "foreign"])
def test_one_ineligible_domain_falls_back_without_losing_the_others(fakes, mutation):
    domains = make_domains(fakes.owner)
    replies = prefetch(fakes, domains)
    victim = domains[0]
    if mutation == "support":
        victim.chart.support_view = object()
    elif mutation == "domain":
        victim.project_many = lambda points, **k: None
    elif mutation == "geometry":
        victim.chart.face_chart.geometry = Owner()
    else:
        victim = SimpleNamespace(face_id=1)  # not a cylinder domain at all
    assert replies.take(victim, domains[0].batches()[0]) is None
    for other in domains[1:]:  # each still answered, by its own exact request
        assert replies.take(other, other.batches()[0]) is not None


def test_prefetch_skips_one_ineligible_domain_and_keeps_the_rest(fakes):
    domains = make_domains(fakes.owner, 12)
    domains[3].chart.support_view = object()  # e.g. an unsupported support-view cell
    called = []
    replies = prefetch(fakes, domains, batches_of=lambda d: called.append(d.face_id) or d.batches())
    assert replies is not None and len(replies) == 22 and 4 not in called
    assert replies.take(domains[3], domains[3].batches()[0]) is None
    assert replies.take(domains[4], domains[4].batches()[0]) is not None


def test_each_face_is_whole_on_one_worker_in_request_order(fakes):
    seen = []

    def job(payload, cancellation_check=None):
        seen.append(payload[2])
        return fake_job(payload, cancellation_check)

    fakes.monkeypatch.setattr(pb, "_project_job", job)
    domains = make_domains(fakes.owner)
    assert prefetch(fakes, domains) is not None
    assert len(seen) == 2 and not hasattr(pb, "_PIECE")
    assert sorted(f for faces in seen for f, _ in faces) == [d.face_id for d in domains]
    for faces in seen:
        for face_id, batches in faces:
            assert [b.tobytes() for b in batches] == [b.tobytes() for b in domains[face_id - 1].batches()]


def test_a_pool_needs_two_distinct_whole_faces(fakes):
    no_pool(fakes)
    state, rows = pb._state(fakes.owner), [np.zeros((1, 3))]

    def fetch(entries, workers=2):
        return pb._fetch(fakes.owner, fakes.owner, state, pb._state, entries,
                         [len(r) for _, r in entries], workers, lambda label: None)

    assert fetch([(1, rows)]) is None  # one face
    assert fetch([(1, rows), (1, rows)]) is None  # the same face twice: never split
    assert fetch([(1, rows), (2, rows)], workers=3) is None  # more workers than faces


def test_mutation_during_the_run_discards_the_answer(fakes):
    domains = make_domains(fakes.owner)

    def poll(label):
        fakes.owner.revision += 1

    assert prefetch(fakes, domains, poll=poll) is None
    assert FakePool.instances[0].calls == ["begin", "end", ("shutdown", False)]  # pool still closed


@pytest.mark.parametrize("bad", ["shape", "nan", "count", "float32", "int", "range", "list", "negative"])
def test_unusable_worker_answers_are_discarded_not_coerced(fakes, bad):
    def job(payload, cancellation_check=None):
        out = fake_job(payload)
        points, uv, distances = out[0][1][0]
        out[0][1][0] = {"shape": (points[:, :2], uv, distances),
                        "nan": (points, uv * np.nan, distances),
                        "count": (points, uv[:-1], distances),
                        "float32": (points, uv.astype(np.float32), distances),
                        "int": (points, uv, np.zeros(len(points), dtype=np.int64)),
                        "range": (points, uv * 4.0, distances),
                        "list": (points, uv.tolist(), distances),
                        "negative": (points, uv, distances - 1.0)}[bad]
        return out

    fakes.monkeypatch.setattr(pb, "_project_job", job)
    assert prefetch(fakes, make_domains(fakes.owner)) is None


def test_duplicate_or_missing_faces_in_answers_are_discarded(fakes):
    fakes.monkeypatch.setattr(pb, "_project_job",
                              lambda p, cancellation_check=None: fake_job(p) + fake_job(p))
    assert prefetch(fakes, make_domains(fakes.owner)) is None
    fakes.monkeypatch.setattr(pb, "_project_job", lambda p, cancellation_check=None: fake_job(p)[1:])
    assert prefetch(fakes, make_domains(fakes.owner)) is None


# ----------------------------------------------- ambient geometry contexts
@pytest.fixture
def ambient():
    """Enter synthetic ContextVars named like the real contexts; always left again."""
    leaves = []

    def enter(name):
        var = contextvars.ContextVar(name)
        token = var.set(True)

        def leave():
            try:
                var.reset(token)
            except (RuntimeError, ValueError):
                pass
        leaves.append(leave)
        return leave

    yield enter
    for leave in reversed(leaves):
        leave()


AMBIENT_NAMES = ["r4_experimental_trim_coverage", "r4_experimental_angular_patch",
                 "anygeometry_exact_predicates_trace", "experimental_anything", "junction_bounds",
                 "junction_sweep_rejection", "certified_hydrostatics_meter",
                 "cylinder_atlas_binding_budget", "owner_closed_fan_scope", "owner_closed_fan_active",
                 "ch3_verify_arithmetic", "plane_nurbs_runtime_cache_bank"]
AMBIENT_NAMES += ["arrangement_predicate_ledger", "nurbs_surface_intersection_operation",
                  "nurbs_surface_intersection_fact_issuer", "prepared_material_sampling_arithmetic",
                  "prepared_material_sampling_arithmetic_issuer", "r3_source_station_identity",
                  "quadratic_quad_bound_operation"]


@pytest.mark.parametrize("name", AMBIENT_NAMES)
def test_ambient_geometry_context_is_detected_and_left_again(ambient, name):
    assert not pb._ambient()
    leave = ambient(name)
    assert pb._ambient()
    leave()
    assert not pb._ambient()


def test_anymesher_instrumentation_and_other_variables_do_not_count(ambient):
    for name in ("anymesher_trace", "anymesher_stage_cancellation", "unrelated_variable"):
        ambient(name)
    assert not pb._ambient()


@pytest.mark.parametrize("name", AMBIENT_NAMES[:4] + AMBIENT_NAMES[-7:])
def test_ambient_context_refuses_every_prefetch_before_batches_or_pool(fakes, ambient, name):
    no_pool(fakes)
    called = []
    ambient(name)
    assert prefetch(fakes, make_domains(fakes.owner), batches_of=lambda d: called.append(d)) is None
    assert pb.prefetch_node_projections(
        fakes.owner, make_domains(fakes.owner), lambda d: called.append(d), poll=lambda label: None,
        environ={pb.ENV_WORKERS: "2"}) is None
    assert called == [] and not pb.usable(fakes.owner)


def test_ambient_context_entered_by_a_callback_discards_the_answers(fakes, ambient):
    def poll(label):
        ambient("r4_experimental_angular_patch")  # a cancellation callback entering a context

    assert prefetch(fakes, make_domains(fakes.owner), poll=poll) is None
    assert FakePool.instances[0].calls == ["begin", "end", ("shutdown", False)]  # pool still closed


@pytest.mark.parametrize("name", ["anygeometry_exact_predicates_trace", "arrangement_predicate_ledger"])
def test_ambient_context_at_consumption_falls_back_for_good(fakes, ambient, name):
    domains = make_domains(fakes.owner)
    replies = prefetch(fakes, domains)
    array = domains[0].batches()[0]
    leave = ambient(name)
    assert replies.take(domains[0], array) is None
    assert replies.project_one(domains[1], array[:1]) is None
    leave()
    assert replies.take(domains[0], array) is None  # dead for good, the owner call runs
    assert replies.take(domains[1], domains[1].batches()[0]) is None


# ---------------------------------------------------------- worker body/shape
def test_worker_arrays_are_strict_and_copied():
    n = 3
    good = (np.zeros((n, 3)), np.full((n, 2), 0.5), np.zeros(n))
    made = pb._arrays(good, n)
    assert all(a is not b and np.array_equal(a, b) for a, b in zip(made, good))
    assert pb._arrays(SimpleNamespace(points=good[0], uv=good[1], distances=good[2]), n)
    for bad in ((good[0].astype(np.float32), good[1], good[2]), (good[0], good[1].tolist(), good[2]),
                (good[0], good[1], good[2][:-1]), (np.full_like(good[0], np.inf), good[1], good[2]), good[:2], 7):
        with pytest.raises(MeshError):
            pb._arrays(bad, n)


def test_real_worker_signature_and_callback_order():
    """The pool calls ``fn(*args, cancellation_check=_WorkerCancelCheck(event))``."""
    event = threading.Event()
    check = pool_module._WorkerCancelCheck(event)
    payload = ({}, None, [])
    inspect.signature(pb._project_job).bind(payload, cancellation_check=check)
    assert pickle.loads(pickle.dumps(pb._project_job)) is pb._project_job
    labels = []
    with pytest.raises(MeshError, match="runtime differs"):
        pb._project_job(payload, cancellation_check=labels.append)
    assert labels == [pb._MODEL_LABEL]  # polled before anything else (model build)
    event.set()
    with pytest.raises(pool_module.ParallelJobCancelled):
        pb._project_job(payload, cancellation_check=check)


def test_worker_polls_before_every_batch_and_stops(fakes):
    batches = [np.full((4, 3), 0.25), np.full((2, 3), 0.5)]
    payload = (pb.anygeometry.to_dict(Owner()), pb._identity(), [(7, batches)])
    labels = []
    out = REAL_JOB(payload, cancellation_check=labels.append)
    assert labels == [pb._MODEL_LABEL, pb._LABEL, pb._LABEL]
    assert out[0][0] == 7 and [len(r[0]) for r in out[0][1]] == [4, 2]

    class Stop(Exception):
        pass

    del OWNER_CALLS[:]
    seen = []

    def check(label):
        seen.append(label)
        if len(seen) == 3:  # the poll before the second batch
            raise Stop

    with pytest.raises(Stop):
        REAL_JOB(payload, cancellation_check=check)
    assert len(OWNER_CALLS) == 1  # stopped before the second batch's owner call


def test_worker_refuses_a_different_runtime(fakes):
    payload = ({"revision": 1}, ("other",), [])
    with pytest.raises(MeshError, match="runtime differs"):
        REAL_JOB(payload, cancellation_check=lambda label: None)


# --------------------------------------------------- failure and cancellation
def run_mode(fakes, mode):
    """Both consumers of the pool: the rim prefetch and the single-request table."""
    if mode == "rim":
        return prefetch(fakes, make_domains(fakes.owner))
    fakes.monkeypatch.setattr(pb, "MIN_SINGLES", 4)
    entries = [(None, i, [np.full((1, 3), 0.1 * i)] * 4) for i in range(1, 6)]
    return pb._singles(fakes.owner, fakes.owner, pb._state(fakes.owner), pb._state, entries, 2,
                       lambda label: None)


@pytest.mark.parametrize("mode", ["rim", "singles"])
def test_both_modes_can_succeed(fakes, mode):
    assert run_mode(fakes, mode) is not None
    assert FakePool.instances[0].calls == ["begin", "end", ("shutdown", False)]


@pytest.mark.parametrize("mode", ["rim", "singles"])
@pytest.mark.parametrize("error", [MeshError("projection worker runtime differs from the parent"),
                                   ValueError("unsupported protocol"), ArithmeticError("geometry refused")])
def test_ordinary_worker_errors_discard_replies_and_use_the_serial_route(fakes, mode, error):
    def job(payload, cancellation_check=None):
        raise error

    fakes.monkeypatch.setattr(pb, "_project_job", job)
    assert run_mode(fakes, mode) is None  # the caller's original ordered serial calls reproduce it
    assert FakePool.instances[0].calls == ["begin", "cancel", "pending", ("shutdown", True)]
    assert len(FakePool.instances) == 1


@pytest.mark.parametrize("mode", ["rim", "singles"])
@pytest.mark.parametrize("dead_from", [1, 2])  # during the run, and only after the last answer
def test_a_crashed_worker_fails_without_serial_retry(fakes, mode, dead_from):
    runs = []
    fakes.monkeypatch.setattr(
        pb, "_project_job", lambda p, cancellation_check=None: runs.append(1) or fake_job(p))
    FakePool.dead_from = dead_from
    with pytest.raises(MeshError, match="worker died"):
        run_mode(fakes, mode)
    pool, = FakePool.instances
    assert pool.calls == ["begin", "cancel", "pending", ("shutdown", True)]  # disposed, never accepted
    assert "end" not in pool.calls


def test_a_dead_worker_with_an_ordinary_error_elsewhere_still_fails(fakes):
    fakes.monkeypatch.setattr(pb, "_project_job", lambda p, cancellation_check=None: 1 / 0)
    FakePool.dead = (1,)
    with pytest.raises(MeshError, match="worker died"):
        prefetch(fakes, make_domains(fakes.owner))


@pytest.mark.parametrize("mode", ["rim", "singles"])
@pytest.mark.parametrize("stage, expected", [
    ("fail_begin", ["cancel", "pending", ("shutdown", True)]),
    ("fail_submit", ["begin", "cancel", "pending", ("shutdown", True)]),
    ("fail_drain", ["begin", "cancel", "pending", ("shutdown", True)]),
    ("fail_end", ["begin", "cancel", "pending", ("shutdown", True)])])
@pytest.mark.parametrize("error", [MeshError("pool transport failed"), OSError("queue broke")])
def test_lifecycle_and_transport_failures_propagate_after_cleanup(fakes, mode, stage, expected, error):
    if stage in ("fail_submit", "fail_drain"):
        setattr(FakePool, stage, error)
        FakePool.hang = stage == "fail_drain"  # nothing finishes before the drain fails
    else:
        setattr(FakePool, stage, True)
    with pytest.raises(MeshError) as failure:
        run_mode(fakes, mode)
    pool, = FakePool.instances  # no second pool, no serial retry
    assert pool.calls == expected
    if stage in ("fail_submit", "fail_drain"):
        assert failure.value is error or failure.value.__cause__ is error


@pytest.mark.parametrize("outcome", ["cancelled", "aborted", "job-cancelled"])
def test_cancelled_or_aborted_outstanding_tasks_fail_instead_of_declining(fakes, outcome):
    FakePool.outcome = outcome
    with pytest.raises(MeshError, match="cancelled|aborted"):
        prefetch(fakes, make_domains(fakes.owner))
    assert FakePool.instances[0].calls == ["begin", "cancel", "pending", ("shutdown", True)]


def test_a_lifecycle_failure_wins_over_an_earlier_ordinary_error(fakes):
    def job(payload, cancellation_check=None):
        raise ValueError("ordinary")

    fakes.monkeypatch.setattr(pb, "_project_job", job)
    first = FakePool.submit

    def submit(self, fn, *args, cooperative=False):
        future = first(self, fn, *args, cooperative=cooperative)
        if self.calls.count("submitted"):
            future = Future()
            future.cancel()
        self.calls.append("submitted")
        return future

    fakes.monkeypatch.setattr(FakePool, "submit", submit)
    with pytest.raises(MeshError, match="cancelled"):
        prefetch(fakes, make_domains(fakes.owner))


class Cancelled(Exception):
    pass


@pytest.mark.parametrize("error", [Cancelled("stop"), KeyboardInterrupt()])
def test_cancellation_propagates_after_teardown_without_serial_retry(fakes, error):
    runs = []
    fakes.monkeypatch.setattr(
        pb, "_project_job", lambda p, cancellation_check=None: runs.append(1) or fake_job(p))
    seen = []

    def poll(label):
        seen.append(label)
        if len(seen) == 2:
            raise error

    with pytest.raises(type(error)):
        prefetch(fakes, make_domains(fakes.owner), poll=poll)
    assert FakePool.instances[0].calls == ["begin", "cancel", "pending", ("shutdown", True)]
    assert len(FakePool.instances) == 1 and seen == ["quad-first:project-boundary"] * 2


def test_cancellation_while_workers_are_still_running_is_bounded(fakes):
    FakePool.hang = True  # no job ever finishes; only the poll ends the run
    seen = []

    def poll(label):
        seen.append(label)
        if len(seen) == 3:
            raise Cancelled("stop")
        assert len(seen) < 50

    with pytest.raises(Cancelled):
        prefetch(fakes, make_domains(fakes.owner), poll=poll)
    assert FakePool.instances[0].calls == ["begin", "cancel", "pending", ("shutdown", True)]


def test_incomplete_cleanup_is_an_error_not_a_serial_retry(fakes):
    FakePool.survivors = [0]
    with pytest.raises(MeshError, match="cleanup incomplete"):
        prefetch(fakes, make_domains(fakes.owner))
    FakePool.survivors = [0]
    fakes.monkeypatch.setattr(
        pb, "_project_job", lambda p, cancellation_check=None: (_ for _ in ()).throw(MeshError("x")))
    with pytest.raises(MeshError, match="cleanup incomplete"):
        prefetch(fakes, make_domains(fakes.owner))


def test_shutdown_errors_are_never_swallowed(fakes):
    FakePool.shutdown_error = RuntimeError("orderly shutdown failed")
    with pytest.raises(RuntimeError, match="orderly"):
        prefetch(fakes, make_domains(fakes.owner))
    assert FakePool.instances[0].calls[-4:] == [("shutdown", False), "cancel", "pending", ("shutdown", True)]
    FakePool.shutdown_error, FakePool.terminate_error = None, OSError("terminate failed")
    fakes.monkeypatch.setattr(
        pb, "_project_job", lambda p, cancellation_check=None: (_ for _ in ()).throw(MeshError("x")))
    with pytest.raises(OSError, match="terminate"):  # not turned into a silent fallback
        prefetch(fakes, make_domains(fakes.owner))


@pytest.mark.parametrize("kind", [Cancelled, KeyboardInterrupt])
@pytest.mark.parametrize("cleanup", ["raises", "survivors"])
def test_cancellation_keeps_its_identity_with_cleanup_evidence_attached(fakes, kind, cleanup):
    error = kind("stop")
    if cleanup == "raises":
        FakePool.terminate_error = OSError("terminate failed")
    else:
        FakePool.survivors = [7]
    seen = []

    def poll(label):
        seen.append(label)
        if len(seen) == 2:
            raise error

    with pytest.raises(kind) as caught:
        prefetch(fakes, make_domains(fakes.owner), poll=poll)
    assert caught.value is error and len(FakePool.instances) == 1
    notes = " ".join(error.__notes__)
    assert ("terminate failed" if cleanup == "raises" else "survived") in notes


def test_lifecycle_failure_with_failed_cleanup_keeps_the_failure_and_attaches_evidence(fakes):
    FakePool.dead, FakePool.terminate_error = (0,), OSError("terminate failed")
    with pytest.raises(MeshError, match="worker died") as caught:
        prefetch(fakes, make_domains(fakes.owner))
    assert "terminate failed" in " ".join(caught.value.__notes__)
    FakePool.terminate_error, FakePool.survivors = None, [3]
    with pytest.raises(MeshError, match="worker died") as caught:
        prefetch(fakes, make_domains(fakes.owner))
    assert "survived" in " ".join(caught.value.__notes__)


def test_real_crashed_process_worker_fails_without_serial_retry_or_orphans(monkeypatch):
    monkeypatch.setenv("_ANYMESHER_PARALLEL_TEST_CRASH", "1")  # workers inherit it; they exit on a task
    made = []

    class Recording(pool_module._ParallelPool):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(pool_module, "_ParallelPool", Recording)
    ticks = []

    def poll(label):
        ticks.append(label)
        assert len(ticks) < 600  # bounded: a worker dies on its first task

    with pytest.raises(MeshError, match="worker died"):
        pb._run_processes([({}, None, []), ({}, None, [])], poll)
    pool, = made
    assert len(pool.dead_workers()) == pool.worker_count  # disposed: nothing left running
    assert any(event[0] == "shutdown-begin" for event in pool.lifecycle())


# ------------------------------------------ the refusal boundary of a job
class Unpicklable(Exception):
    def __init__(self, text="refused-secret"):
        super().__init__(text)
        self.handle = threading.Lock()  # an exception field that cannot be pickled


def transported(message, task_id=1):
    """``message`` through the worker's real ``_put`` (a local queue) and the pool's real ``_absorb``."""
    wire = queue.Queue()
    pool_module._put(wire, message)
    pool = object.__new__(REAL_POOL)
    future = Future()
    pool._pending = {task_id: future}
    pool._absorb(pickle.loads(wire.get_nowait()))
    return future


@pytest.mark.parametrize("error", [Unpicklable(), MeshError("runtime mismatch"), ValueError("protocol"),
                                   ArithmeticError("geometry")])
def test_worker_boundary_turns_ordinary_errors_into_a_payload_free_refusal(monkeypatch, error):
    def job(payload, cancellation_check=None):
        raise error

    monkeypatch.setattr(pb, "_project_job", job)
    result = pb._process_job(({}, None, []), lambda label: None)
    assert result is pb._REFUSED
    blob = pickle.dumps(result)
    assert pickle.loads(blob) is pb._REFUSED
    assert b"secret" not in blob and b"mismatch" not in blob and b"protocol" not in blob


@pytest.mark.parametrize("error", [pool_module.ParallelJobCancelled("c"), pb._Cancelled("c"),
                                   KeyboardInterrupt(), SystemExit(3)])
def test_worker_boundary_never_turns_cancellation_or_base_exceptions_into_a_refusal(monkeypatch, error):
    def job(payload, cancellation_check=None):
        raise error

    monkeypatch.setattr(pb, "_project_job", job)
    with pytest.raises(type(error)) as caught:
        pb._process_job(({}, None, []), lambda label: None)
    assert caught.value is error


def test_job_boundary_is_picklable_binds_like_the_pool_and_wraps_the_real_job():
    payload = ({}, None, [])
    check = pool_module._WorkerCancelCheck(threading.Event())
    inspect.signature(pb._process_job).bind(payload, cancellation_check=check)
    assert pickle.loads(pickle.dumps(pb._process_job)) is pb._process_job and REAL_JOB is not pb._process_job
    labels = []
    assert pb._process_job(payload, cancellation_check=labels.append) is pb._REFUSED  # runtime differs
    assert labels == [pb._MODEL_LABEL]
    event = threading.Event()
    event.set()
    assert issubclass(pb._Cancelled, MeshError)
    with pytest.raises(pb._Cancelled):  # the thread route's stop is not a refusal either
        pb._process_job(payload, pb._Stop(event))
    with pytest.raises(pool_module.ParallelJobCancelled):  # nor the worker's cooperative signal
        pb._process_job(payload, cancellation_check=pool_module._WorkerCancelCheck(event))


@pytest.mark.parametrize("mode", ["rim", "singles"])
@pytest.mark.parametrize("message", [("error", 1, 0, Unpicklable()), ("done", 1, 0, lambda: 0)],
                         ids=["error-reply", "result"])
def test_untransportable_replies_are_pool_failures_not_refusals(fakes, mode, message):
    assert isinstance(transported(message).exception(), MeshError)  # what the real _put delivers
    fakes.monkeypatch.setattr(
        FakePool, "submit", lambda self, fn, *args, cooperative=False: transported(message))
    with pytest.raises(MeshError, match="could not be transported"):
        run_mode(fakes, mode)
    pool, = FakePool.instances  # cleaned up, and no serial retry
    assert pool.calls == ["begin", "cancel", "pending", ("shutdown", True)]


@pytest.mark.parametrize("mode", ["rim", "singles"])
def test_worker_refusal_without_picklable_metadata_declines_to_the_serial_route(fakes, mode):
    def job(payload, cancellation_check=None):
        raise Unpicklable()

    def submit(self, fn, *args, cooperative=False):
        assert fn is pb._process_job and cooperative
        value = fn(*args, cancellation_check=pool_module._WorkerCancelCheck(self.event))
        return transported(("done", 1, 0, value))  # the marker crosses the real transport

    fakes.monkeypatch.setattr(pb, "_project_job", job)
    fakes.monkeypatch.setattr(FakePool, "submit", submit)
    assert run_mode(fakes, mode) is None
    pool, = FakePool.instances
    assert pool.calls == ["begin", "cancel", "pending", ("shutdown", True)]


@pytest.mark.parametrize("mode", ["rim", "singles"])
@pytest.mark.parametrize("refused_first", [True, False])
def test_a_pool_cancellation_wins_over_a_refusal_from_another_job(fakes, mode, refused_first):
    made = []

    def submit(self, fn, *args, cooperative=False):
        refused = (not made) == refused_first
        made.append(refused)
        return transported(("done", 1, 0, pb._REFUSED) if refused else ("cancelled", 1, 0))

    fakes.monkeypatch.setattr(FakePool, "submit", submit)
    with pytest.raises(MeshError, match="aborted"):
        run_mode(fakes, mode)
    assert sorted(made) == [False, True]
    assert FakePool.instances[0].calls == ["begin", "cancel", "pending", ("shutdown", True)]


@pytest.fixture
def threaded(fakes):
    fakes.monkeypatch.setattr(pb, "_gil_enabled", lambda: False)
    no_pool(fakes)
    return fakes


def test_free_threaded_ordinary_error_still_declines(threaded):
    threaded.monkeypatch.setattr(pb, "_project_job", lambda p, cancellation_check=None: 1 / 0)
    assert prefetch(threaded, make_domains(threaded.owner)) is None


@pytest.mark.parametrize("error", [pool_module.ParallelJobCancelled("c"), pb._Cancelled("c"),
                                   KeyboardInterrupt(), SystemExit(2)])
@pytest.mark.parametrize("beside", ["same", "refusal"])
def test_free_threaded_cancelled_or_aborted_jobs_never_decline(threaded, error, beside):
    turns, lock = [], threading.Lock()

    def job(payload, cancellation_check=None):
        with lock:
            turns.append(1)
            first = len(turns) == 1
        if first or beside == "same":
            raise error
        raise ValueError("ordinary")

    threaded.monkeypatch.setattr(pb, "_project_job", job)
    with pytest.raises(MeshError, match="aborted"):
        prefetch(threaded, make_domains(threaded.owner))


def test_free_threaded_cancelled_task_fails_and_stops_the_rest(threaded):
    import concurrent.futures
    made = []

    class Executor:
        def __init__(self, max_workers):
            self.shutdowns = []
            made.append(self)

        def submit(self, fn, job, stop):
            assert fn is pb._process_job
            made.append(stop)
            future = Future()
            future.cancel()
            return future

        def shutdown(self, wait=True, cancel_futures=False):
            self.shutdowns.append((wait, cancel_futures))

    threaded.monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", Executor)
    with pytest.raises(MeshError, match="cancelled"):
        prefetch(threaded, make_domains(threaded.owner))
    executor, *stops = made
    assert executor.shutdowns == [(True, True)] and stops and all(s.event.is_set() for s in stops)


def test_containment_daemon_and_child_processes_never_run(fakes):
    def refuse(*args, **kwargs):
        raise pool_module.ParallelContainmentUnavailable("no containment")

    fakes.monkeypatch.setattr(pool_module, "_ParallelPool", refuse)
    assert prefetch(fakes, make_domains(fakes.owner)) is None
    fakes.monkeypatch.setattr(pool_module, "_ParallelPool", FakePool)
    for current, parent in ((SimpleNamespace(daemon=True, name="MainProcess"), None),
                            (SimpleNamespace(daemon=False, name="SpawnProcess-1"), None),
                            (SimpleNamespace(daemon=False, name="MainProcess"), object())):
        fakes.monkeypatch.setattr(multiprocessing, "current_process", lambda current=current: current)
        fakes.monkeypatch.setattr(multiprocessing, "parent_process", lambda parent=parent: parent)
        assert prefetch(fakes, make_domains(fakes.owner)) is None
    assert FakePool.instances == []


def test_free_threaded_child_processes_never_nest_a_thread_route(fakes):
    import concurrent.futures
    fakes.monkeypatch.setattr(pb, "_gil_enabled", lambda: False)
    fakes.monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", lambda *a, **k: pytest.fail("threads"))
    runs = []
    fakes.monkeypatch.setattr(
        pb, "_project_job", lambda p, cancellation_check=None: runs.append(1) or fake_job(p))
    for current, parent in ((SimpleNamespace(daemon=True, name="MainProcess"), None),
                            (SimpleNamespace(daemon=False, name="SpawnProcess-1"), None),
                            (SimpleNamespace(daemon=False, name="MainProcess"), object())):
        fakes.monkeypatch.setattr(multiprocessing, "current_process", lambda current=current: current)
        fakes.monkeypatch.setattr(multiprocessing, "parent_process", lambda parent=parent: parent)
        assert prefetch(fakes, make_domains(fakes.owner)) is None
    assert runs == []


def test_free_threaded_path_uses_separate_jobs_and_stops_on_cancel(fakes):
    fakes.monkeypatch.setattr(pb, "_gil_enabled", lambda: False)
    no_pool(fakes)
    assert prefetch(fakes, make_domains(fakes.owner)) is not None

    started = threading.Event()
    stopped = []

    def blocking(payload, cancellation_check=None):
        started.set()
        stopped.append(cancellation_check.event.wait(10))
        raise MeshError("cancelled")

    fakes.monkeypatch.setattr(pb, "_project_job", blocking)
    calls = []

    def poll(label):
        calls.append(label)
        if len(calls) > 1:
            assert started.wait(10)
            raise Cancelled("stop")

    with pytest.raises(Cancelled):
        prefetch(fakes, make_domains(fakes.owner), poll=poll)
    assert stopped and all(stopped)


# ----------------------------------------------- seed layout shares the helper
def test_rim_batches_match_what_the_seed_loop_projects():
    keys = [f"k{i}" for i in range(70)]
    stations = [SimpleNamespace(key=k, position=(float(i), 0.5 * i, 1.0)) for i, k in enumerate(keys)]
    canonical = {s.key: SimpleNamespace(position=s.position) for s in stations}
    canonical["k5"] = SimpleNamespace(position=(5.0 + 1.0e-13, 2.5, 1.0))  # rounded differently
    seen = []
    domain = SimpleNamespace(
        face_id=3, hole_edge_uses=(),
        project_many=lambda points: seen.append(np.asarray(points, dtype=float)) or tuple(
            (float(p[0]), float(p[1])) for p in points))
    registry = SimpleNamespace(outer_stations=lambda d: stations, strip_faces=())
    receipts = {}
    rows = _project_loop(domain, stations, None, rim=(canonical, receipts))
    planned = rim_projection_batches(domain, registry, 0.1, canonical,
                                     layout_policy="existing", source_aligned_cut=None)
    assert [len(a) for a in planned] == [32, 32, 6]
    assert len(seen) == len(planned) and all(np.array_equal(a, b) for a, b in zip(seen, planned))
    assert len(rows) == 70 and receipts["k5"][0] == (5.0 + 1.0e-13, 2.5, 1.0)


def test_rim_batches_decline_holes_strips_and_inconsistent_stations():
    station = SimpleNamespace(key="a", position=(0.0, 0.0, 0.0))
    registry = SimpleNamespace(outer_stations=lambda d: [station], strip_faces=(7,))
    kwargs = dict(layout_policy="existing", source_aligned_cut=None)
    canonical = {"a": SimpleNamespace(position=(0.0, 0.0, 0.0))}
    plain = SimpleNamespace(face_id=3, hole_edge_uses=())
    assert rim_projection_batches(plain, registry, 0.1, canonical, **kwargs) is not None
    assert rim_projection_batches(SimpleNamespace(face_id=3, hole_edge_uses=(1,)),
                                  registry, 0.1, canonical, **kwargs) is None
    assert rim_projection_batches(SimpleNamespace(face_id=7, hole_edge_uses=()),
                                  registry, 0.1, canonical, **kwargs) is None
    bad = {"a": SimpleNamespace(position=(1.0, 0.0, 0.0))}
    with pytest.raises(MeshError, match="inconsistent source positions"):
        rim_projection_batches(plain, registry, 0.1, bad, **kwargs)


# --------------------------------- methods swapped around the seed's cancellation poll
@pytest.fixture
def seeded(fakes):
    """Ten live domains, their rim replies prefetched, and the seed module seeing the same class."""
    fakes.monkeypatch.setattr(pb, "CylindricalQuadDomain", LiveDomain)
    fakes.monkeypatch.setattr(seed_module, "CylindricalQuadDomain", LiveDomain)
    domains = [LiveDomain(fakes.owner, face_id) for face_id in range(1, 11)]
    replies = prefetch(fakes, domains)
    assert replies is not None and len(replies) == 20
    # The serial answer of face 1, made before any test swaps a method.
    return SimpleNamespace(fakes=fakes, domains=domains, replies=replies,
                           expected=serial_seed(1, fakes.owner))


def run_seed(domain, replies, check=None):
    stations = [SimpleNamespace(key=(domain.face_id, i), position=tuple(float(v) for v in row))
                for i, row in enumerate(domain.points)]
    canonical = {s.key: SimpleNamespace(position=s.position) for s in stations}
    receipts = {}
    rows = _project_loop(domain, stations, check, rim=(canonical, receipts), replies=replies)
    return rows, receipts


def serial_seed(face_id, owner):
    domain = LiveDomain(owner, face_id)
    rows, receipts = run_seed(domain, None)
    assert domain.serial == 2
    return rows, receipts


def test_seed_consumes_each_reply_through_the_native_method(seeded):
    domain = seeded.domains[0]
    rows, receipts = run_seed(domain, seeded.replies)
    assert domain.serial == 0 and len(seeded.replies) == 18
    assert (rows, receipts) == seeded.expected


@pytest.mark.parametrize("where", ["class", "instance"])
def test_method_swapped_while_polling_is_never_sent_the_keyword(seeded, where):
    domain, calls = seeded.domains[0], []

    def hook(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("custom hook called")

    def check(label):  # the swap happens after the original method was captured
        if where == "class":
            seeded.fakes.monkeypatch.setattr(LiveDomain, "project_many", hook)
        else:
            domain.project_many = hook

    rows, receipts = run_seed(domain, seeded.replies, check)
    assert calls == []  # the swapped method never runs, with or without the keyword
    assert domain.serial == 2 and len(seeded.replies) == 20  # the original batch(points), no reply taken
    assert (rows, receipts) == seeded.expected


def test_custom_method_captured_before_the_poll_gets_exactly_the_points(seeded):
    domain, calls = seeded.domains[0], []
    domain.project_many = lambda points, **kwargs: calls.append((len(points), kwargs)) or tuple(
        (0.0, 0.0) for _ in points)
    rows, _ = run_seed(domain, seeded.replies)
    assert calls == [(32, {}), (8, {})] and len(rows) == 40 and len(seeded.replies) == 20


def test_instance_method_added_and_removed_around_the_poll_is_not_native_in_between(seeded):
    domain = seeded.domains[0]
    first = {}

    def check(label):  # a shadow that is gone again at the next poll: the second group may use replies
        if "project_many" in vars(domain):
            del domain.project_many
        elif not first:
            first["done"] = True
            domain.project_many = lambda points, **kwargs: pytest.fail("custom")

    rows, _ = run_seed(domain, seeded.replies, check)
    assert (rows, domain.serial, len(seeded.replies)) == (seeded.expected[0], 1, 19)


def test_native_call_is_the_captured_method_only_while_it_is_provably_native(seeded):
    domain, replies = seeded.domains[0], seeded.replies
    captured = domain.project_many
    assert replies.native_call(domain, captured) is captured
    assert replies.native_call(domain, lambda points: None) is None  # not the domain's own method
    assert replies.native_call(SimpleNamespace(), captured) is None
    other = seeded.domains[1]
    assert replies.native_call(other, captured) is None  # bound to another domain
    seeded.fakes.monkeypatch.setattr(LiveDomain, "project_many", lambda self, points, **k: None)
    assert replies.native_call(domain, captured) is None  # the class method is not the canonical one


class Spy:
    """A descriptor substituted after a poll: binding it at all is a failure."""

    def __init__(self):
        self.touched = []

    def __get__(self, obj, owner=None):
        self.touched.append(obj)
        return lambda *args, **kwargs: None


def test_substituted_descriptor_is_never_bound_after_a_poll(seeded):
    domain, replies, spy = seeded.domains[0], seeded.replies, Spy()
    captured = domain.project_many
    seeded.fakes.monkeypatch.setattr(LiveDomain, "project_many", spy)
    assert pb._native_method(domain, "project_many", LiveDomain) is None
    assert replies.native_call(domain, captured) is None
    assert replies.project_one(domain, domain.points[0]) is None
    assert replies.take(domain, domain.batches()[0]) is None
    assert spy.touched == []


def test_state_reads_no_class_hook_or_descriptor(fakes):
    calls, spy = [], Spy()
    fakes.monkeypatch.setattr(Owner, "__getattr__", lambda self, name: calls.append(name), raising=False)
    fakes.monkeypatch.setattr(Owner, "project_to_face_many", spy)
    assert pb._state(fakes.owner) is not None
    fakes.monkeypatch.setattr(pb, "_native", lambda: None)  # already invalid: nothing else is touched
    assert pb._state(fakes.owner) is None
    assert pb._scalar_state(fakes.owner) is None and calls == [] and spy.touched == []
    # A higher-priority batch method is found in the class dict without any attribute lookup.
    fakes.monkeypatch.setattr(pb, "_native", lambda: (vars(Owner)["project_to_face_many"],))
    fakes.monkeypatch.setattr(Owner, "project_faces", lambda self, ids, p: None, raising=False)
    assert pb._state(fakes.owner) is None and calls == [] and spy.touched == []


def test_backend_change_after_prefetch_discards_every_consumption(seeded):
    domain, replies = seeded.domains[0], seeded.replies
    captured = domain.project_many
    seeded.fakes.monkeypatch.setattr(pb, "anygeometry", SimpleNamespace(
        to_dict=lambda o: {"revision": o.revision}, backend_info=lambda: {"backend": "other"}))
    assert replies.native_call(domain, captured) is None
    assert replies.take(domain, domain.batches()[0]) is None
    assert replies.project_one(domain, domain.points[0]) is None


def test_production_floors_keep_small_models_serial(fakes):
    assert pb.MIN_SINGLES == 4096
    fakes.monkeypatch.setattr(pb, "MIN_POINTS", 1536)  # the fixture lowered it; restore production
    no_pool(fakes)
    assert prefetch(fakes, make_domains(fakes.owner)) is None  # 400 points < 1536


@pytest.fixture
def native_jobs(fakes):
    # Exercise dispatch and the real job boundary independently of the install.
    fakes.monkeypatch.setattr(pb, "_project_job", REAL_JOB)
    fakes.monkeypatch.setattr(pb, "_backend", lambda: "native")
    fakes.monkeypatch.setattr(pb._projection_runtime, "fingerprint", lambda methods: ("build-A",))
    return fakes


@pytest.mark.parametrize("mode", ["rim", "singles"])
def test_matching_native_jobs_keep_original_pool_lifecycle(native_jobs, mode):
    assert run_mode(native_jobs, mode) is not None
    assert FakePool.instances[0].calls == ["begin", "end", ("shutdown", False)]


@pytest.mark.parametrize("worker", ["python", "different-native"])
def test_worker_runtime_mismatch_refuses_the_set_and_disposes(native_jobs, worker):
    def mismatch(payload, cancellation_check=None):
        with native_jobs.monkeypatch.context() as patch:
            if worker == "python":
                patch.setattr(pb, "_backend", lambda: "python")
            else:
                patch.setattr(pb._projection_runtime, "fingerprint", lambda methods: ("build-B",))
            return REAL_JOB(payload, cancellation_check)

    native_jobs.monkeypatch.setattr(pb, "_project_job", mismatch)
    assert run_mode(native_jobs, "rim") is None
    assert not OWNER_CALLS
    assert FakePool.instances[0].calls == ["begin", "cancel", "pending", ("shutdown", True)]


def test_native_parent_drift_before_publication_declines_all(native_jobs):
    run = pb.run_projection_jobs

    def drift(jobs, poll):
        out = run(jobs, poll)
        assert out is not None
        native_jobs.monkeypatch.setattr(pb._projection_runtime, "fingerprint", lambda methods: None)
        return out

    native_jobs.monkeypatch.setattr(pb, "run_projection_jobs", drift)
    assert run_mode(native_jobs, "rim") is None
    assert FakePool.instances[0].calls == ["begin", "end", ("shutdown", False)]


def test_native_replies_invalidate_on_change_without_per_query_disk_access(native_jobs):
    domains = make_domains(native_jobs.owner)
    replies = prefetch(native_jobs, domains)
    assert replies is not None
    native_jobs.monkeypatch.setattr(pb._projection_runtime, "fingerprint",
                                    lambda methods: pytest.fail("unexpected file scan"))
    assert replies.take(domains[0], domains[0].batches()[0]) is not None
    with native_jobs.monkeypatch.context() as patch:
        patch.setattr(pb, "_backend", lambda: None)
        assert replies.take(domains[1], domains[1].batches()[0]) is None
    assert replies.take(domains[1], domains[1].batches()[0]) is None


def test_native_cancellation_remains_authoritative(native_jobs):
    stop = KeyboardInterrupt()

    def cancel(label):
        raise stop

    with pytest.raises(KeyboardInterrupt) as caught:
        prefetch(native_jobs, make_domains(native_jobs.owner), poll=cancel)
    assert caught.value is stop
    assert FakePool.instances[0].calls == ["begin", "cancel", "pending", ("shutdown", True)]


def test_python_spawn_source_mismatch_declines_before_reconstruction(fakes):
    fakes.monkeypatch.setattr(pb._projection_runtime, "source_identity", lambda: ("parent",))
    identity = pb._identity()
    assert identity is not None
    fakes.monkeypatch.setattr(pb._projection_runtime, "source_identity", lambda: ("worker",))
    fakes.monkeypatch.setattr(pb.anygeometry, "from_dict", lambda doc: pytest.fail("reconstructed"))
    with pytest.raises(MeshError, match="runtime differs"):
        REAL_JOB(({}, identity, []))
    fakes.monkeypatch.setattr(pb._projection_runtime, "source_identity", lambda: None)
    no_pool(fakes)
    assert run_mode(fakes, "rim") is None


def test_native_refusal_does_not_mask_worker_death_during_drain(native_jobs):
    FakePool.dead_from = 2
    native_jobs.monkeypatch.setattr(pb, "_project_job", lambda *a, **k: pb._REFUSED)
    with pytest.raises(MeshError, match="worker died"):
        run_mode(native_jobs, "rim")
    assert FakePool.instances[0].calls == ["begin", "cancel", "pending", ("shutdown", True)]
