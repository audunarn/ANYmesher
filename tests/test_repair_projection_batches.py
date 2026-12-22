"""Opt-in one-row projection replies for the quad-first quality repair.

Small fakes stand in for the owner/chart/domain (the module trusts exact native
types, which the fixture substitutes together with the native-method snapshot);
the run itself is an in-process stand-in for the pool, whose cancellation,
failure and cleanup behaviour is covered by test_quad_projection_batches.py.
Floors are lowered locally; nothing is spawned.  A pool needs at least two
distinct eligible faces, each kept whole on one worker.
"""

from __future__ import annotations

import contextvars
from types import SimpleNamespace

import numpy as np
import pytest

import anymesher._projection_batches as pb
import anymesher.hybrid as hybrid
from anymesher.mesh import Mesh
from anymesher.quad.domain import CylindricalQuadDomain as RealDomain

LABEL = "quad-first:quality-repair"
ROWS = 11  # face 7: nodes 2..6, face 8: nodes 7..12


class Owner:
    model_id, revision, tolerance = "model", 1, 1.0e-9

    def project_to_face_many(self, face_id, points):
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
    def __init__(self, owner, face_id):
        self.chart = SimpleNamespace(support_view=None, face_chart=Face(owner, face_id))
        self.face_id, self.model_id, self.revision = face_id, "model", 1
        self.binding = SimpleNamespace(model_id="model", revision=1)
        self.serial = 0  # owner projections made without a reply

    def assert_current(self, geometry):
        assert geometry.revision == self.revision

    def project(self, point):
        return self.project_many([point])[0]

    def project_many(self, points, *, _replies=None):
        array = np.asarray(points, dtype=float)
        projection = None if _replies is None else _replies.take(self, array)
        if projection is None:
            self.serial += 1
            projection = (array * 1.0, array[:, :2] * 0.5, np.zeros(len(array)))
        return tuple((float(u), float(v)) for u, v in projection[1])


class Planar:
    face_id = 9


FROZEN = {(cls, name): vars(cls)[name] for cls in (Domain, Face) for name in ("project", "project_many")
          if name in vars(cls)}  # the fake classes' "import-time" methods


def frozen_canonical(holder, name):
    function = FROZEN.get((holder, name))
    return None if function is None else (function, function.__code__)


def make_mesh(cls=Mesh):
    """A real Mesh with exact float64 ``(3,)`` coordinates; the fake UV ``(x, y / 2)`` stays in [0, 1]."""
    return cls(nodes={n: np.array((0.05 * n, 0.07 * n, 1.0)) for n in range(1, 13)},
               quads={1: (1, 2, 3, 4), 2: (3, 4, 5, 6), 3: (7, 8, 9, 10), 4: (9, 10, 11, 12)},
               elements_of_face={7: [1, 2], 8: [3, 4], 9: [5]})


def fake_job(payload, cancellation_check=None):
    return [(face_id, [(a * 1.0, a[:, :2] * 0.5, np.zeros(len(a))) for a in rows])
            for face_id, rows in payload[2]]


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


@pytest.fixture
def setup(monkeypatch):
    owner = Owner()
    monkeypatch.setattr(pb, "GeometryModel", Owner)
    monkeypatch.setattr(pb, "CylindricalQuadDomain", Domain)
    monkeypatch.setattr(hybrid, "CylindricalQuadDomain", Domain)
    monkeypatch.setattr(pb, "FaceChart", Face)
    monkeypatch.setattr(pb, "anygeometry", SimpleNamespace(
        to_dict=lambda o: {"revision": o.revision}, from_dict=lambda d: Owner(),
        backend_info=lambda: {"backend": "python"}))
    monkeypatch.setattr(pb, "_native", lambda: (vars(Owner)["project_to_face_many"],))
    monkeypatch.setattr(pb, "_canonical", frozen_canonical)
    monkeypatch.setattr(pb, "MIN_SINGLES", 4)
    monkeypatch.setenv(pb.ENV_WORKERS, "2")
    runs = []
    monkeypatch.setattr(pb, "run_projection_jobs",
                        lambda jobs, poll: runs.append(jobs) or [fake_job(job) for job in jobs])
    mesh = make_mesh()
    domain, other = Domain(owner, 7), Domain(owner, 8)
    return SimpleNamespace(owner=owner, mesh=mesh, domain=domain, other=other, runs=runs,
                           monkeypatch=monkeypatch, domains={7: domain, 8: other, 9: Planar()},
                           midpoints={(1, 2): 0, (1, 4): 0})


def replies_of(s, cache=None, check=None):
    return hybrid._repair_node_replies(s.mesh, s.owner, s.domains, s.midpoints, cache or {}, check)


def position(s, node):
    return np.asarray(s.mesh.nodes[node], dtype=float)


def test_disabled_route_loads_and_asks_nothing(setup):
    setup.monkeypatch.delenv(pb.ENV_WORKERS)
    setup.monkeypatch.setattr(pb, "prefetch_node_projections", lambda *a, **k: pytest.fail("prefetch"))
    assert replies_of(setup) is None


@pytest.fixture
def scans(monkeypatch):
    """Records every mesh the repair prefetch looks at (the native-mesh guard is its first step)."""
    seen, real = [], pb.native_mesh
    monkeypatch.setattr(pb, "native_mesh", lambda *a: seen.append(a) or real(*a))
    return seen


@pytest.mark.parametrize("text", ["", "0", "1", "9", "x", "2.0", "2_0", "0_2"])
def test_invalid_configuration_is_disabled_without_scanning(setup, scans, text):
    setup.monkeypatch.setenv(pb.ENV_WORKERS, text)
    setup.monkeypatch.setattr(pb, "prefetch_node_projections", lambda *a, **k: pytest.fail("prefetch"))
    assert hybrid._repair_node_replies(setup.mesh, setup.owner, setup.domains, {}, {}, None) is None
    assert scans == [] and not hasattr(hybrid, "_projection_workers_on")


def test_requests_are_the_first_pass_corner_rows_in_order(setup):
    seen = []
    setup.monkeypatch.setattr(pb, "prefetch_node_projections",
                              lambda geometry, domains, batches_of, **k: seen.append(
                                  (domains, [batches_of(d) for d in domains])))
    stale = (position(setup, 4) + 1.0, np.zeros(2))
    cache = {(7, 3): (position(setup, 3).copy(), np.zeros(2)), (7, 4): stale}
    replies_of(setup, cache)
    (domains, batches), = seen
    assert domains == [setup.domain, setup.other]  # the planar face is not asked
    rows7, rows8 = batches
    # nodes 2..6 (node 1 only touches boundary-midpoint edges); node 3 is already cached
    assert [row.tobytes() for row in rows7] == [position(setup, n)[None].tobytes() for n in (2, 4, 5, 6)]
    assert [row.tobytes() for row in rows8] == [position(setup, n)[None].tobytes() for n in range(7, 13)]
    assert all(row.shape == (1, 3) and row.dtype == np.float64 for row in rows7 + rows8)
    assert cache[(7, 4)] is stale  # nothing is pre-filled or evicted


def test_malformed_mesh_data_is_left_to_the_serial_loop(setup):
    setup.monkeypatch.setattr(pb, "run_projection_jobs", lambda *a: pytest.fail("pool"))
    good = setup.mesh.nodes[2]
    for bad in ((1.0, 2.0), np.array((1.0, 2.0)), (0.1, 0.14, 1.0)):  # not an exact float64 (3,) ndarray
        setup.mesh.nodes[2] = bad
        assert replies_of(setup) is None
    setup.mesh.nodes[2] = good
    setup.mesh.quads[1] = (1, 2, 3, 99)  # unknown node: the serial loop raises where it belongs
    assert replies_of(setup) is None


def test_replies_equal_the_one_row_owner_answers_and_are_one_shot(setup):
    replies = replies_of(setup)
    assert replies is not None and len(replies) == ROWS
    job, = setup.runs
    assert all(a.shape == (1, 3) for _, rows in (f for p in job for f in p[2]) for a in rows)
    domain = setup.domain
    got = replies.project_one(domain, position(setup, 2))
    assert got == tuple(float(v) for v in position(setup, 2)[:2] * 0.5)
    assert domain.serial == 0
    assert replies.project_one(domain, position(setup, 2)) is None  # one shot -> domain.project
    assert replies.project_one(domain, position(setup, 3) + 1.0e-15) is None  # moved tentatively
    assert replies.project_one(Planar(), position(setup, 3)) is None
    assert replies.project_one(domain, position(setup, 3)) is not None  # not poisoned


def test_each_face_is_whole_on_one_worker_in_request_order(setup):
    assert replies_of(setup) is not None
    job, = setup.runs
    asked = {face: rows for payload in job for face, rows in payload[2]}
    assert len(job) == 2 and sorted(asked) == [7, 8]  # never more than 2 workers, none per slice
    assert [r.tobytes() for r in asked[8]] == [position(setup, n)[None].tobytes() for n in range(7, 13)]
    assert [r.tobytes() for r in asked[7]] == [position(setup, n)[None].tobytes() for n in (2, 3, 4, 5, 6)]


def test_a_single_eligible_face_never_starts_a_pool(setup):
    setup.monkeypatch.setattr(pb, "run_projection_jobs", lambda *a: pytest.fail("pool"))
    setup.domains = {7: setup.domain, 9: Planar()}  # five rows, above the lowered floor, one cylinder
    assert replies_of(setup) is None
    setup.domains = {7: setup.domain, 8: setup.other}
    setup.other.chart.support_view = object()  # the other one is ineligible
    assert replies_of(setup) is None


@pytest.mark.parametrize("hook", ["project", "project_many"])
def test_custom_hooks_are_never_bypassed_or_handed_new_arguments(setup, hook):
    replies = replies_of(setup)
    calls = []
    setattr(setup.domain, hook, lambda *a, **k: calls.append((a, k)))
    assert replies.project_one(setup.domain, position(setup, 2)) is None
    assert calls == [] and len(replies) == ROWS


@pytest.mark.parametrize("hook", ["project", "project_many"])
def test_hook_replaced_while_polling_keeps_the_original_path(setup, hook):
    calls = []

    def run(jobs, poll):
        setattr(setup.domain, hook, lambda *a, **k: calls.append((a, k)))  # replaced during the run
        return [fake_job(job) for job in jobs]

    setup.monkeypatch.setattr(pb, "run_projection_jobs", run)
    replies = replies_of(setup)
    assert replies is not None
    assert replies.project_one(setup.domain, position(setup, 2)) is None  # caller uses domain.project
    assert calls == [] and setup.domain.serial == 0
    assert replies.project_one(setup.other, position(setup, 7)) is not None  # the other face is fine


@pytest.mark.parametrize("hook", ["project", "project_many"])
def test_class_level_replacement_while_polling_keeps_the_original_path(setup, hook):
    calls = []

    def run(jobs, poll):  # a consistent class replacement: the class dict and the bound method agree
        setup.monkeypatch.setattr(Domain, hook, lambda self, *a, **k: calls.append((a, k)))
        return [fake_job(job) for job in jobs]

    setup.monkeypatch.setattr(pb, "run_projection_jobs", run)
    replies = replies_of(setup)
    assert replies is not None
    assert replies.project_one(setup.domain, position(setup, 2)) is None  # caller uses domain.project
    assert replies.project_one(setup.other, position(setup, 7)) is None  # same class: not native either
    assert calls == [] and setup.domain.serial == 0 and len(replies) == ROWS


def test_native_methods_are_compared_with_the_import_time_ones_not_the_class_dict(setup):
    domain = setup.domain
    assert pb._native_bound(domain, "project", Domain) and pb._native_bound(domain, "project_many", Domain)
    setup.monkeypatch.setattr(Domain, "project", lambda self, point: None)
    assert not pb._native_bound(domain, "project", Domain)  # equals the class dict, not the original
    assert pb._native_method(domain, "project_many", Domain) is not None
    domain.project_many = lambda *a, **k: None
    assert pb._native_method(domain, "project_many", Domain) is None  # instance shadow


def test_backend_change_after_prefetch_falls_back_to_the_ordinary_projection(setup):
    replies = replies_of(setup)
    setup.monkeypatch.setattr(pb, "anygeometry", SimpleNamespace(
        to_dict=lambda o: {"revision": o.revision}, backend_info=lambda: {"backend": "other"}))
    assert replies.project_one(setup.domain, position(setup, 2)) is None
    assert replies.project_one(setup.other, position(setup, 7)) is None  # dead for good
    assert setup.domain.serial == 0 and setup.other.serial == 0 and len(replies) == ROWS


def test_real_class_level_project_replacement_disables_the_route(monkeypatch):
    monkeypatch.setattr(RealDomain, "project", lambda self, point: None)
    assert pb._snapshot() is None and pb._native() is None and pb._identity() is None


@pytest.mark.parametrize("mutation", ["revision", "tolerance", "support"])
def test_stale_owner_or_domain_falls_back_to_the_ordinary_projection(setup, mutation):
    replies = replies_of(setup)
    domain = setup.domain
    if mutation == "revision":
        setup.owner.revision += 1
    elif mutation == "tolerance":
        setup.owner.tolerance = 1.0e-6
    else:
        domain.chart.support_view = object()
    before = domain.serial
    result = replies.project_one(domain, position(setup, 2))
    if mutation == "support":  # only this domain is ineligible; the other cylinder keeps its replies
        assert result == tuple(float(v) for v in position(setup, 2)[:2] * 0.5)
        assert domain.serial == before + 1  # computed by the ordinary owner path, not a reply
        assert replies.project_one(setup.other, position(setup, 7)) is not None
        assert setup.other.serial == 0
    else:  # the state is re-proved before the keyword is sent: the caller's domain.project runs
        assert result is None and domain.serial == before
        assert replies.project_one(domain, position(setup, 4)) is None  # dead for good


def test_declined_or_small_runs_leave_the_serial_route(setup):
    setup.monkeypatch.setattr(pb, "run_projection_jobs", lambda jobs, poll: None)
    assert replies_of(setup) is None
    setup.monkeypatch.setattr(pb, "MIN_SINGLES", ROWS + 1)  # only eleven distinct rows
    setup.monkeypatch.setattr(pb, "run_projection_jobs", lambda *a: pytest.fail("pool"))
    assert replies_of(setup) is None


def test_custom_owner_is_deferred_before_any_mesh_scan(setup, scans):
    args = (setup.mesh, setup.owner, setup.domains, {}, {}, None)
    assert hybrid._repair_node_replies(*args) is not None and len(scans) == 1  # the spy sees a scan
    del scans[:]
    setup.monkeypatch.setattr(pb, "run_projection_jobs", lambda *a: pytest.fail("pool"))
    setup.owner.project_to_face_many = lambda face_id, points: points  # custom public protocol
    assert hybrid._repair_node_replies(*args) is None
    assert scans == []


@pytest.mark.parametrize("name", ["r4_experimental_trim_coverage", "anygeometry_exact_predicates_trace",
                                  "junction_bounds"])
def test_ambient_geometry_context_is_deferred_before_any_mesh_scan(setup, scans, ambient, name):
    leave = ambient(name)
    assert hybrid._repair_node_replies(setup.mesh, setup.owner, setup.domains, {}, {}, None) is None
    assert scans == []
    leave()
    assert replies_of(setup) is not None


@pytest.mark.parametrize("kind", ["subclass", "namespace", "instance_shells", "instance_corners", "float32",
                                  "tuple_node", "list_body", "tuple_elements", "numpy_id", "dict_nodes",
                                  "domains_mapping"])
def test_custom_or_noncanonical_mesh_is_declined_without_calling_any_hook(setup, kind):
    setup.monkeypatch.setattr(pb, "run_projection_jobs", lambda *a: pytest.fail("pool"))
    calls, mesh, domains = [], setup.mesh, setup.domains
    if kind == "subclass":
        class Sub(Mesh):
            @property
            def shells(self):
                calls.append("shells")
                return {}
        mesh = make_mesh(Sub)
    elif kind == "namespace":
        setup.monkeypatch.setattr(Mesh, "corners_of", lambda self, element: calls.append(element))
    elif kind == "instance_shells":
        mesh.__dict__["shells"] = {}
    elif kind == "instance_corners":
        mesh.corners_of = lambda element: calls.append(element)
    elif kind == "float32":
        mesh.nodes[7] = mesh.nodes[7].astype(np.float32)
    elif kind == "tuple_node":
        mesh.nodes[7] = tuple(mesh.nodes[7])
    elif kind == "list_body":
        mesh.quads[3] = list(mesh.quads[3])
    elif kind == "tuple_elements":
        mesh.elements_of_face[8] = (3, 4)
    elif kind == "numpy_id":
        mesh.quads[1] = tuple(np.int64(n) for n in mesh.quads[1])
    elif kind == "dict_nodes":
        class Nodes(dict):
            def __getitem__(self, key):
                calls.append(key)
                return super().__getitem__(key)
        mesh.nodes = Nodes(mesh.nodes)
    else:
        domains = SimpleNamespace(get=lambda face: calls.append(face))  # not a plain dict
    assert hybrid._repair_node_replies(mesh, setup.owner, domains, {}, {}, None) is None
    assert calls == []


def test_ordinary_meshes_are_not_over_restricted(setup):
    import copy
    copy.deepcopy(setup.mesh)  # may cache an empty __slotnames__ list on the Mesh class
    assert replies_of(setup) is not None and len(setup.runs) == 1


def test_ambient_context_at_consumption_uses_the_ordinary_projection(setup, ambient):
    replies = replies_of(setup)
    leave = ambient("r4_experimental_angular_patch")
    assert replies.project_one(setup.domain, position(setup, 2)) is None  # caller uses domain.project
    leave()
    assert replies.project_one(setup.domain, position(setup, 2)) is None  # dead for good
    assert setup.domain.serial == 0


def test_ambient_context_entered_during_the_run_discards_the_answers(setup, ambient):
    def run(jobs, poll):
        out = [fake_job(job) for job in jobs]
        ambient("anygeometry_exact_predicates_trace")  # e.g. from a cancellation callback
        return out

    setup.monkeypatch.setattr(pb, "run_projection_jobs", run)
    assert replies_of(setup) is None


def test_cancellation_callback_gets_the_repair_label_and_propagates(setup):
    class Stop(Exception):
        pass

    labels = []

    def check(label):
        labels.append(label)
        raise Stop

    setup.monkeypatch.setattr(pb, "run_projection_jobs", lambda jobs, poll: poll(pb._LABEL))
    with pytest.raises(Exception):
        replies_of(setup, check=check)
    assert labels == [LABEL]
