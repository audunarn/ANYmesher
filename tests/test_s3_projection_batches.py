"""Opt-in worker answers for the scalar S3 owner projections (ordinary cylinders only).

The pool itself is covered by test_quad_projection_batches.py; here the jobs run
in-process through the real worker body (``pb._project_job``) so the real model
round trip, the scalar worker branch, the guards and the S3 consumption are
exercised without spawning anything.  Floors are lowered locally; a pool needs
at least two distinct faces, each kept whole on one worker.
"""

from __future__ import annotations

import contextvars

import numpy as np
import pytest
from anygeometry import Arc, Cylinder, GeometryModel
from anygeometry.nurbs import NurbsCurve
from anygeometry.structural import Orientation

import anygeometry
import anymesher._projection_batches as pb
from anymesher import hybrid
from anymesher import _projection_options as options
from anymesher import s3_production as production
from anymesher.errors import MeshError
from anymesher.mesh import Mesh

ENV = {pb.ENV_WORKERS: "2"}
UVS = ((0., 0.), (.5, 0.), (1., 0.), (0., 1.), (.5, 1.), (1., 1.))


def cylinders_fixture(count=1):
    """``count`` separate quarter cylinders, each meshed by one quad and two triangles."""
    geometry = GeometryModel()
    nodes, quads, tris, owned, faces = {}, {}, {}, {}, []
    for k in range(count):
        start, via, end = geometry.add_points((
            (1. + 3. * k, 0., 0.), (3. * k + np.sqrt(.5), np.sqrt(.5), 0.), (3. * k, 1., 0.)))
        edge = geometry.add_arc(start, via, end)
        assert type(geometry.edges[edge].curve) is Arc
        face, = geometry.extrude((edge,), (0., 0., 3.))
        assert type(geometry.faces[face].surface) is Cylinder
        geometry.add_sheet((face,), orientations=(Orientation.FORWARD,))
        base, first = 6 * k, 3 * k
        for i, uv in enumerate(UVS):
            nodes[base + i + 1] = np.array(geometry.face_point(face, *uv), dtype=np.float64)
        quads[first + 1] = (base + 1, base + 2, base + 5, base + 4)
        tris[first + 2] = (base + 2, base + 3, base + 6)
        tris[first + 3] = (base + 2, base + 6, base + 5)
        owned[face] = [first + 1, first + 2, first + 3]
        faces.append(face)
    mesh = Mesh(nodes=nodes, quads=quads, tris=tris, elements_of_face=owned)
    return geometry, mesh, faces


def cylinder_fixture():
    geometry, mesh, faces = cylinders_fixture(1)
    return geometry, mesh, faces[0]


def nurbs_fixture():
    geometry = GeometryModel()
    curve = NurbsCurve(2, (0., 0., 0., 1., 1., 1.), ((0., 0., 0.), (0., 1., 2.), (0., 3., 0.)))
    ends = [geometry.add_point(*point) for point in curve.evaluate([0., 1.])]
    face, = geometry.extrude((geometry.add_curve(*ends, curve),), (3., 0., 0.))
    geometry.add_sheet((face,), orientations=(Orientation.FORWARD,))
    nodes = {i + 1: np.array(geometry.face_point(face, *uv), dtype=np.float64) for i, uv in enumerate(UVS)}
    mesh = Mesh(nodes=nodes, quads={1: (1, 2, 5, 4)}, tris={2: (2, 3, 6), 3: (2, 6, 5)},
                elements_of_face={face: [1, 2, 3]})
    return geometry, mesh, face


def centroid(mesh, element):
    return np.mean(np.asarray([mesh.nodes[n] for n in mesh.corners_of(element)], dtype=float), axis=0)


def requests_of(mesh, face):
    return [(face, centroid(mesh, element)) for element in sorted(mesh.shells)]


def requests_all(mesh):
    owner = production._element_face_map(mesh)
    return [(owner[element], centroid(mesh, element)) for element in sorted(mesh.shells)]


def helper_args(geometry, mesh, projected=None):
    return (geometry, mesh, production._element_face_map(mesh), production._face_use_ids(geometry),
            {} if projected is None else projected)


@pytest.fixture
def scans(monkeypatch):
    """Records every mesh the prefetch looks at (the native-mesh guard is its first step)."""
    seen, real = [], pb.native_mesh
    monkeypatch.setattr(pb, "native_mesh", lambda *a: seen.append(a) or real(*a))
    return seen


@pytest.fixture
def ambient():
    """Enter synthetic ContextVars (named like the real geometry contexts); always left again."""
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
def runs(monkeypatch):
    """Enable the route with tiny floors; jobs run in-process through the real worker body."""
    if pb._identity() is None:
        pytest.skip("no trustworthy native backend identity in this environment")
    monkeypatch.setenv(pb.ENV_WORKERS, "2")
    monkeypatch.setattr(pb, "MIN_SINGLES", 2)
    seen = []

    def inline(jobs, poll):
        seen.append(jobs)
        return [pb._project_job(job) for job in jobs]

    monkeypatch.setattr(pb, "run_projection_jobs", inline)
    # every shell is then a scalar request, as for a face the batch capability does not cover
    monkeypatch.setattr(production, "_shell_owner_projection_uv", lambda *args: {})
    return seen


def spy_replies(monkeypatch):
    made, real = [], production._scalar_owner_replies

    def spy(*args):
        replies = real(*args)
        made.append((replies, None if replies is None else len(replies)))
        return replies

    monkeypatch.setattr(production, "_scalar_owner_replies", spy)
    return made


def forged(name):
    def replacement(self, *args, **kwargs):
        return None
    replacement.__module__, replacement.__qualname__ = "anygeometry.model", f"GeometryModel.{name}"
    return replacement


# ------------------------------------------------------------------ defaults
def test_production_floors():
    assert pb.MIN_POINTS == 1536 and pb.MIN_SINGLES == 4096
    assert not hasattr(pb, "_PIECE")  # a face's requests are never sliced across workers


def test_disabled_route_is_the_original_scalar_route(monkeypatch):
    monkeypatch.delenv(pb.ENV_WORKERS, raising=False)
    monkeypatch.setattr(pb, "prefetch_scalar_projections", lambda *a, **k: pytest.fail("prefetch"))
    seen, original = [], production._physical_owner_normal
    monkeypatch.setattr(production, "_physical_owner_normal",
                        lambda *a, **k: seen.append(k) or original(*a, **k))
    geometry, mesh, _ = cylinder_fixture()
    production._shell_owner_authority(geometry, mesh)
    assert len(seen) == 3 and all("_scalar_replies" not in k for k in seen)


@pytest.mark.parametrize("text, enabled", [
    (None, False), ("", False), (" ", False), ("0", False), ("1", False), ("2", True), (" 4 ", True),
    ("8", True), ("9", False), ("x", False), ("2.0", False), ("-2", False), ("٣", False),
    ("2_0", False), ("0_2", False), ("2_", False), ("+3", True)])
def test_single_worker_parser_serves_every_path(text, enabled):
    environ = {} if text is None else {options.ENV_WORKERS: text}
    assert (options.requested_workers(environ) >= 2) is enabled
    assert pb.requested_workers is options.requested_workers and pb.ENV_WORKERS == options.ENV_WORKERS
    assert not hasattr(production, "_projection_workers_on") and not hasattr(hybrid, "_projection_workers_on")


@pytest.mark.parametrize("text", [None, "", "1", "9", "x", "2.0", "2_0", "0_2"])
def test_invalid_configuration_scans_and_loads_nothing(monkeypatch, scans, text):
    if text is None:
        monkeypatch.delenv(pb.ENV_WORKERS, raising=False)
    else:
        monkeypatch.setenv(pb.ENV_WORKERS, text)
    monkeypatch.setattr(pb, "prefetch_scalar_projections", lambda *a, **k: pytest.fail("prefetch"))
    geometry, mesh, _ = cylinders_fixture(2)
    assert production._scalar_owner_replies(*helper_args(geometry, mesh)) is None
    assert scans == []


def test_small_workload_does_not_run_workers(monkeypatch):
    monkeypatch.setattr(pb, "run_projection_jobs", lambda *a: pytest.fail("workers"))
    geometry, mesh, face = cylinder_fixture()
    assert pb.prefetch_scalar_projections(geometry, requests_of(mesh, face) * 2,
                                          poll=lambda label: None, environ=ENV) is None


# ------------------------------------------------------------------ adoption
def test_ordinary_cylinder_scalars_come_from_workers_and_match_serial(monkeypatch, runs):
    geometry, mesh, faces = cylinders_fixture(2)
    monkeypatch.delenv(pb.ENV_WORKERS)
    serial_trace = {}
    serial = production._shell_owner_authority(geometry, mesh, _trace=serial_trace)
    monkeypatch.setenv(pb.ENV_WORKERS, "2")
    made = spy_replies(monkeypatch)
    trace = {}
    fast = production._shell_owner_authority(geometry, mesh, _trace=trace)
    assert fast == serial and trace == serial_trace and trace["projected_uv"] == {}
    (replies, before), = made
    assert before == 6 and len(replies) == 0  # every request consumed exactly once
    jobs, = runs
    # each face is whole on exactly one worker, its requests in the original order
    asked = {face: rows for payload in jobs for face, rows in payload[2]}
    assert sum(len(payload[2]) for payload in jobs) == 2 and sorted(asked) == sorted(faces)
    for face in faces:
        want = [c for f, c in requests_all(mesh) if f == face]
        assert [r.tobytes() for r in asked[face]] == [c.tobytes() for c in want]
        assert all(r.shape == (3,) and r.dtype == np.float64 for r in asked[face])


def test_subset_pass_never_uses_workers(monkeypatch, runs):
    geometry, mesh, _ = cylinders_fixture(2)
    monkeypatch.delenv(pb.ENV_WORKERS)
    expected = production._shell_owner_authority(geometry, mesh, _element_ids=[2, 3])
    monkeypatch.setenv(pb.ENV_WORKERS, "2")
    assert production._shell_owner_authority(geometry, mesh, _element_ids=[2, 3]) == expected
    assert runs == []


def test_a_single_face_never_starts_a_pool(runs):
    geometry, mesh, face = cylinder_fixture()  # above the lowered floor, but one face
    assert pb.prefetch_scalar_projections(geometry, requests_of(mesh, face),
                                          poll=lambda label: None, environ=ENV) is None
    assert production._scalar_owner_replies(*helper_args(geometry, mesh)) is None
    assert runs == []


def test_only_ordinary_cylinders_with_unknown_uv_are_requested(runs):
    geometry, mesh, _ = nurbs_fixture()
    assert production._scalar_owner_replies(*helper_args(geometry, mesh)) is None
    geometry, mesh, _ = cylinders_fixture(2)
    known = {element: (.25, .25) for element in mesh.shells}
    assert production._scalar_owner_replies(*helper_args(geometry, mesh, known)) is None
    assert runs == []
    assert production._scalar_owner_replies(*helper_args(geometry, mesh)) is not None


def test_parameterized_cylinders_are_not_requested(monkeypatch, runs):
    geometry, mesh, faces = cylinders_fixture(3)
    target = geometry.faces[faces[0]]
    monkeypatch.setattr(type(target), "parameterization",
                        property(lambda self: object() if self is target else None), raising=False)
    asked = []  # the requests only: the marker must not reach the model serialization
    monkeypatch.setattr(pb, "prefetch_scalar_projections",
                        lambda geometry, requests, **k: asked.append(requests) or "replies")
    assert production._scalar_owner_replies(*helper_args(geometry, mesh)) == "replies"
    (requests,) = asked
    assert len(requests) == 6 and {face for face, _ in requests} == set(faces[1:])  # not face 0


@pytest.mark.parametrize("change, sent", [
    ({"sweep_angle": 2. * np.pi}, False), ({"sweep_angle": -2. * np.pi}, False),
    ({"sweep_angle": 2. * np.pi, "holes": True}, True),
    ({"sweep_angle": np.nextafter(2. * np.pi, 0.)}, True), ({}, True)])
def test_a_full_turn_cylinder_with_one_loop_stays_with_the_owner(monkeypatch, runs, change, sent):
    """ANYgeometry answers such a face from kept boxes of its trim, faster than a worker starts."""
    from dataclasses import replace
    from types import SimpleNamespace
    geometry, mesh, faces = cylinders_fixture(3)
    change = dict(change)
    holes = change.pop("holes", False)
    target = geometry.faces[faces[0]]
    face = SimpleNamespace(surface=replace(target.surface, **change), parameterization=None,
                           holes=((1,),) if holes else ())
    seen = SimpleNamespace(faces={**geometry.faces, faces[0]: face})
    asked = []
    monkeypatch.setattr(pb, "scalar_usable", lambda geometry: True)
    monkeypatch.setattr(pb, "prefetch_scalar_projections",
                        lambda geometry, requests, **k: asked.append(requests) or "replies")
    arguments = (seen, *helper_args(geometry, mesh)[1:])
    assert production._scalar_owner_replies(*arguments) == "replies"
    (requests,) = asked
    assert {owner for owner, _ in requests} == set(faces if sent else faces[1:])


def test_custom_mesh_type_is_not_served(runs):
    class Custom(Mesh):
        pass

    geometry, mesh, _ = cylinders_fixture(2)
    custom = Custom(**{name: getattr(mesh, name) for name in ("nodes", "quads", "tris", "elements_of_face")})
    assert production._scalar_owner_replies(*helper_args(geometry, custom)) is None
    assert runs == []


def test_replaced_mesh_corners_are_never_scanned(monkeypatch, runs):
    geometry, mesh, _ = cylinders_fixture(2)
    args = helper_args(geometry, mesh)
    monkeypatch.setattr(Mesh, "corners_of", lambda self, element: ())
    assert production._scalar_owner_replies(*args) is None
    assert runs == []


def poisoned(kind):
    """Real Mesh fixtures whose data or class the guard cannot prove plain (hook = records any call)."""
    calls = []
    geometry, mesh, _ = cylinders_fixture(2)
    if kind == "instance_corners":
        mesh.corners_of = lambda element: calls.append(element) or ()
    elif kind == "float32":
        mesh.nodes[6] = np.asarray(mesh.nodes[6], dtype=np.float32)
    elif kind == "tuple_node":
        mesh.nodes[6] = tuple(mesh.nodes[6])
    elif kind == "list_body":
        mesh.quads[1] = list(mesh.quads[1])
    elif kind == "numpy_ids":
        mesh.tris[2] = tuple(np.int64(n) for n in mesh.tris[2])
    elif kind == "dict_subclass":
        class Nodes(dict):
            def __getitem__(self, key):
                calls.append(key)
                return super().__getitem__(key)
        mesh.nodes = Nodes(mesh.nodes)
    elif kind == "mean":
        np_mean = np.mean
        return geometry, mesh, calls, lambda *a, **k: calls.append(a) or np_mean(*a, **k)
    return geometry, mesh, calls, None


@pytest.mark.parametrize("kind", ["instance_corners", "float32", "tuple_node", "list_body", "numpy_ids",
                                  "dict_subclass", "mean"])
def test_custom_or_noncanonical_mesh_data_is_declined_without_calling_hooks(monkeypatch, runs, kind):
    geometry, mesh, calls, mean = poisoned(kind)
    if mean is not None:
        monkeypatch.setattr(np, "mean", mean)
    assert production._scalar_owner_replies(*helper_args(geometry, mesh)) is None
    assert calls == [] and runs == []


def test_declined_mesh_data_leaves_the_serial_result_untouched(monkeypatch, runs):
    geometry, mesh, _, _ = poisoned("float32")  # one node is not exact float64: serial route
    monkeypatch.delenv(pb.ENV_WORKERS)
    expected = production._shell_owner_authority(geometry, mesh)
    monkeypatch.setenv(pb.ENV_WORKERS, "2")
    assert production._shell_owner_authority(geometry, mesh) == expected and runs == []


def test_native_mesh_guard_allows_ordinary_meshes_and_slotnames_cache():
    import copy
    geometry, mesh, _ = cylinders_fixture(2)
    assert pb.native_mesh(mesh, "nodes", "quads", "tris", "elements_of_face")
    copy.deepcopy(mesh)  # copyreg may cache an empty __slotnames__ list on the class
    assert pb.native_mesh(mesh, "nodes")
    assert not pb.native_mesh(mesh, "nodes", "missing")
    assert not pb.native_mesh(object(), "nodes")


def test_replaced_consumer_keeps_its_original_kwargs_and_gets_no_prefetch(monkeypatch, runs):
    geometry, mesh, _ = cylinders_fixture(2)
    seen, original = [], production._physical_owner_normal
    monkeypatch.setattr(production, "_physical_owner_normal",
                        lambda *a, **k: seen.append(k) or original(*a, **k))
    production._shell_owner_authority(geometry, mesh)
    assert runs == [] and len(seen) == 6
    assert all(set(k) == {"element_id", "face_id", "face_use_ids", "projected_uv"} for k in seen)


def test_consumer_replaced_during_prefetch_is_not_handed_replies(monkeypatch, runs):
    geometry, mesh, _ = cylinders_fixture(2)
    seen, original, real = [], production._physical_owner_normal, production._scalar_owner_replies

    def replacing(*args):
        replies = real(*args)
        monkeypatch.setattr(production, "_physical_owner_normal",
                            lambda *a, **k: seen.append(k) or original(*a, **k))
        return replies

    monkeypatch.setattr(production, "_scalar_owner_replies", replacing)
    production._shell_owner_authority(geometry, mesh)
    assert len(seen) == 6 and all("_scalar_replies" not in k for k in seen)


@pytest.mark.parametrize("kind", ["instance_projection", "instance_normal", "class_projection",
                                  "class_normal"])
def test_custom_public_protocol_is_deferred_before_any_mesh_scan(monkeypatch, runs, scans, kind):
    geometry, mesh, _ = cylinders_fixture(2)
    args = helper_args(geometry, mesh)
    assert production._scalar_owner_replies(*args) is not None and len(scans) == 1  # the spy sees a scan
    del scans[:]
    if kind == "instance_projection":
        monkeypatch.setattr(geometry, "project_to_face", lambda *a: None)
    elif kind == "instance_normal":
        monkeypatch.setattr(geometry, "face_normal", lambda *a: None)
    elif kind == "class_projection":
        monkeypatch.setattr(GeometryModel, "project_to_face", forged("project_to_face"))
    else:
        monkeypatch.setattr(GeometryModel, "face_normal", forged("face_normal"))
    assert production._scalar_owner_replies(*args) is None
    assert scans == [] and len(runs) == 1  # only the first (allowed) call ran workers


def test_scalar_native_proof_covers_module_qualname_globals_and_code(monkeypatch):
    assert pb._scalar_native() is not None and pb._SCALAR_BASE is not None
    for name, function in zip(pb._SCALAR, pb._SCALAR_BASE):
        assert function.__qualname__ == f"GeometryModel.{name}" and function.__module__ == "anygeometry.model"
    monkeypatch.setattr(pb, "_SCALAR_CODES", tuple(None for _ in pb._SCALAR))
    assert pb._scalar_native() is None and pb._scalar_state(GeometryModel()) is None


def test_changed_backend_discards_the_scalar_state(monkeypatch, runs):
    geometry, mesh, _ = cylinders_fixture(2)
    assert pb._scalar_state(geometry) is not None
    monkeypatch.setattr(pb, "_backend", lambda: "other")
    assert pb._scalar_state(geometry) is None and not pb.scalar_usable(geometry)


# --------------------------------------------------------- exactness / stale
def test_pending_geometry_edit_invalidates_replies_before_revision_advances(runs):
    geometry, mesh, faces = cylinders_fixture(2)
    replies = pb.prefetch_scalar_projections(geometry, requests_all(mesh),
                                             poll=lambda label: None, environ=ENV)
    assert replies is not None and pb.usable(geometry)
    revision = geometry.revision
    with geometry.transaction():
        geometry.add_point(5., 5., 5.)
        assert geometry.revision == revision
        assert not pb.usable(geometry) and not pb.scalar_usable(geometry)
        assert replies.take_scalar(geometry, faces[0], centroid(mesh, 1)) is None
    assert geometry.revision != revision
    assert pb.usable(geometry) and pb.scalar_usable(geometry)
    assert replies.take_scalar(geometry, faces[0], centroid(mesh, 2)) is None


def test_reply_is_the_scalar_answer_once_and_only_for_the_exact_centroid(runs):
    geometry, mesh, faces = cylinders_fixture(2)
    face = faces[0]
    replies = pb.prefetch_scalar_projections(geometry, requests_all(mesh),
                                             poll=lambda label: None, environ=ENV)
    assert replies is not None and len(replies) == 6
    point = centroid(mesh, 1)
    assert replies.take_scalar(geometry, face, np.nextafter(point, 10.0)) is None  # not poisoned
    expected = geometry.project_to_face(face, point)
    got = replies.take_scalar(geometry, face, point)
    np.testing.assert_array_equal(got[0], expected[0])
    assert got[1] == tuple(expected[1]) and got[2] == expected[2]
    assert replies.take_scalar(geometry, face, point) is None  # one shot
    assert replies.take_scalar(geometry, faces[1], centroid(mesh, 2)) is None  # other face


@pytest.mark.parametrize("mutation", ["revision", "instance_projection", "instance_normal",
                                      "class_projection", "other_model"])
def test_stale_or_replaced_model_discards_all_replies(monkeypatch, runs, mutation):
    geometry, mesh, faces = cylinders_fixture(2)
    face = faces[0]
    replies = pb.prefetch_scalar_projections(geometry, requests_all(mesh),
                                             poll=lambda label: None, environ=ENV)
    target = geometry
    if mutation == "revision":
        geometry.add_point(5., 5., 5.)
    elif mutation == "instance_projection":
        monkeypatch.setattr(geometry, "project_to_face", lambda *a: None)
    elif mutation == "instance_normal":
        monkeypatch.setattr(geometry, "face_normal", lambda *a: None)
    elif mutation == "class_projection":
        monkeypatch.setattr(GeometryModel, "project_to_face", lambda self, *a: None)
    else:
        target = cylinder_fixture()[0]
    assert replies.take_scalar(target, face, centroid(mesh, 1)) is None
    assert replies.take_scalar(geometry, face, centroid(mesh, 2)) is None  # dead for good


def test_mesh_mutation_between_prefetch_and_use_falls_back_to_the_original(monkeypatch, runs):
    geometry, mesh, _ = cylinders_fixture(2)
    real, made = production._scalar_owner_replies, []

    def mutating(*args):
        made.append(real(*args))
        mesh.nodes[6] = np.asarray(mesh.nodes[6], dtype=float) + 1.0e-3  # caller mutation in between
        return made[0]

    monkeypatch.setattr(production, "_scalar_owner_replies", mutating)
    got = production._shell_owner_authority(geometry, mesh)
    assert len(made[0]) == 2  # shells 2 and 3 (node 6) were stale and never consumed
    monkeypatch.setattr(production, "_scalar_owner_replies", real)  # the mutating wrapper must not run again
    monkeypatch.delenv(pb.ENV_WORKERS)
    assert got == production._shell_owner_authority(geometry, mesh)  # serial route, same mutated mesh


# ------------------------------------------------------ failure and cleanup
def test_declined_run_is_the_original_route(monkeypatch, runs):
    geometry, mesh, _ = cylinders_fixture(2)
    monkeypatch.delenv(pb.ENV_WORKERS)
    expected = production._shell_owner_authority(geometry, mesh)
    monkeypatch.setenv(pb.ENV_WORKERS, "2")
    monkeypatch.setattr(pb, "run_projection_jobs", lambda jobs, poll: None)
    made = spy_replies(monkeypatch)
    assert production._shell_owner_authority(geometry, mesh) == expected
    assert made[0][0] is None


def test_invalid_worker_answers_are_discarded(monkeypatch, runs):
    geometry, mesh, _ = cylinders_fixture(2)

    def bad(jobs, poll):
        out = [pb._project_job(job) for job in jobs]
        point, uv, distance = out[0][0][1][0]
        out[0][0][1][0] = (np.full_like(point, np.nan), uv, distance)
        return out

    monkeypatch.setattr(pb, "run_projection_jobs", bad)
    assert pb.prefetch_scalar_projections(geometry, requests_all(mesh),
                                          poll=lambda label: None, environ=ENV) is None


@pytest.mark.parametrize("bad", [((.5, 1.5), 0.0), ((-.1, .5), 0.0), ((.5, .5), -1.0)])
def test_out_of_range_scalar_answers_decline_the_entire_prefetch(monkeypatch, runs, bad):
    geometry, mesh, _ = cylinders_fixture(2)

    def worse(jobs, poll):
        out = [pb._project_job(job) for job in jobs]
        point, _, _ = out[1][0][1][0]  # one answer of the last face only
        out[1][0][1][0] = (point, *bad)
        return out

    monkeypatch.setattr(pb, "run_projection_jobs", worse)
    assert pb.prefetch_scalar_projections(geometry, requests_all(mesh),
                                          poll=lambda label: None, environ=ENV) is None


def test_cancellation_and_errors_propagate_from_the_run(monkeypatch, runs):
    class Stop(Exception):
        pass

    def stop(jobs, poll):
        raise Stop

    monkeypatch.setattr(pb, "run_projection_jobs", stop)
    geometry, mesh, _ = cylinders_fixture(2)
    with pytest.raises(Stop):
        production._shell_owner_authority(geometry, mesh)


def test_model_changed_during_the_run_discards_the_answers(monkeypatch, runs):
    geometry, mesh, _ = cylinders_fixture(2)

    def mutate(jobs, poll):
        out = [pb._project_job(job) for job in jobs]
        geometry.add_point(7., 7., 7.)
        return out

    monkeypatch.setattr(pb, "run_projection_jobs", mutate)
    assert pb.prefetch_scalar_projections(geometry, requests_all(mesh),
                                          poll=lambda label: None, environ=ENV) is None


# ----------------------------------------------- ambient geometry contexts
@pytest.mark.parametrize("name", ["r4_experimental_trim_coverage", "r4_experimental_angular_patch",
                                  "anygeometry_exact_predicates_trace", "junction_bounds",
                                  "plane_nurbs_runtime_cache_bank"])
def test_ambient_geometry_context_refuses_prefetch_before_any_work(monkeypatch, runs, ambient, name):
    geometry, mesh, _ = cylinders_fixture(2)
    leave = ambient(name)
    assert production._scalar_owner_replies(*helper_args(geometry, mesh)) is None
    assert pb.prefetch_scalar_projections(geometry, requests_all(mesh),
                                          poll=lambda label: None, environ=ENV) is None
    assert not pb.scalar_usable(geometry) and runs == []
    leave()
    assert production._scalar_owner_replies(*helper_args(geometry, mesh)) is not None


def test_ambient_context_entered_by_a_callback_discards_the_answers(monkeypatch, runs, ambient):
    geometry, mesh, _ = cylinders_fixture(2)

    def callback(jobs, poll):
        out = [pb._project_job(job) for job in jobs]
        ambient("r4_experimental_trim_coverage")  # a cancellation callback entering a context
        return out

    monkeypatch.setattr(pb, "run_projection_jobs", callback)
    assert pb.prefetch_scalar_projections(geometry, requests_all(mesh),
                                          poll=lambda label: None, environ=ENV) is None


def test_ambient_context_at_consumption_falls_back_for_good(runs, ambient):
    geometry, mesh, faces = cylinders_fixture(2)
    replies = pb.prefetch_scalar_projections(geometry, requests_all(mesh),
                                             poll=lambda label: None, environ=ENV)
    assert replies is not None
    leave = ambient("anygeometry_exact_predicates_trace")
    assert replies.take_scalar(geometry, faces[0], centroid(mesh, 1)) is None
    leave()
    assert replies.take_scalar(geometry, faces[0], centroid(mesh, 1)) is None  # dead for good


def test_anymesher_instrumentation_never_blocks_the_route(runs, ambient):
    geometry, mesh, _ = cylinders_fixture(2)
    ambient("anymesher_stage_cancellation")
    ambient("anymesher_trace")
    assert not pb._ambient()
    assert production._scalar_owner_replies(*helper_args(geometry, mesh)) is not None


def test_worker_refuses_to_run_inside_an_ambient_context(ambient):
    ambient("r4_experimental_angular_patch")
    labels = []
    with pytest.raises(MeshError, match="experimental context"):
        pb._project_job(({}, None, []), cancellation_check=labels.append)
    assert labels == [pb._MODEL_LABEL]  # the cancellation poll still runs first


# ------------------------------------------------------------ worker / shape
def test_worker_answers_scalar_and_batch_requests_by_rank(runs):
    geometry, mesh, face = cylinder_fixture()
    point = centroid(mesh, 1)
    batch = np.stack([centroid(mesh, 2)])  # a one-row (1, 3) request, as the repair makes
    labels = []
    payload = (anygeometry.to_dict(geometry), pb._identity(), [(face, [point, batch])])
    (face_id, rows), = pb._project_job(payload, cancellation_check=labels.append)
    assert face_id == face and labels == [pb._MODEL_LABEL, pb._LABEL, pb._LABEL]
    expected = geometry.project_to_face(face, point)
    np.testing.assert_array_equal(rows[0][0], expected[0])
    assert rows[0][1] == tuple(expected[1]) and rows[0][2] == expected[2]
    many = geometry.project_to_face_many(face, batch)
    for got, want in zip(rows[1], many):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("bad", [
    None, (np.zeros(3), (0.5, 0.5)), (np.zeros(2), (0.5, 0.5), 0.0), (np.zeros(3, np.float32), (0.5, 0.5), 0.0),
    (np.full(3, np.nan), (0.5, 0.5), 0.0), (np.zeros(3), [0.5, 0.5], 0.0), (np.zeros(3), (0.5, np.inf), 0.0),
    (np.zeros(3), (0.5, 0.5), np.nan), (np.zeros(3), (0.5, 1), 0.0), (list(np.zeros(3)), (0.5, 0.5), 0.0),
    (np.zeros(3), (0.5, 1.5), 0.0), (np.zeros(3), (-0.5, 0.5), 0.0), (np.zeros(3), (0.5, 0.5), -1.0e-3)])
def test_scalar_reply_is_strict(bad):
    with pytest.raises(MeshError):
        pb._scalar_reply(bad)
    good = pb._scalar_reply((np.zeros(3), (0.5, 0.5), 0.0))
    assert good[1] == (0.5, 0.5)
    assert pb._scalar_reply((np.zeros(3), (0.0, 1.0), 0.0))[1] == (0.0, 1.0)  # bounds are inclusive


def test_native_spawn_ordered_projection_parity_and_scalar_consumption(monkeypatch):
    """Exercise the actual contained spawn pool with the native geometry install."""
    if anygeometry.backend_info()["backend"] != "native" or not pb._projection_runtime._supported():
        pytest.skip("requires a native ANYgeometry install on standard CPython")
    identity = pb._identity()
    assert identity is not None and identity[4] == "native"
    geometry, mesh, faces = cylinders_fixture(2)
    doc = anygeometry.to_dict(geometry)
    jobs = []
    for i in (1, 0):
        a, b = centroid(mesh, 3 * i + 1), centroid(mesh, 3 * i + 2)
        jobs.append((doc, identity, [(faces[i], [a, np.stack([b, a]), np.stack([a])])]))
    results = pb.run_projection_jobs(jobs, lambda label: None)
    assert results is not None
    for (_, _, entries), result in zip(jobs, results, strict=True):
        (face, requests), = entries
        (returned_face, rows), = result
        assert returned_face == face
        for request, row in zip(requests, rows, strict=True):
            project = geometry.project_to_face if request.ndim == 1 else geometry.project_to_face_many
            expected = project(face, request)
            for actual, serial in zip(row, expected, strict=True):
                assert np.shape(actual) == np.shape(serial)
                assert np.asarray(actual).tobytes() == np.asarray(serial).tobytes()

    monkeypatch.setattr(pb, "MIN_SINGLES", 2)
    requests = requests_all(mesh)
    replies = pb.prefetch_scalar_projections(geometry, requests, poll=lambda label: None, environ=ENV)
    assert replies is not None
    for face, point in reversed(requests):
        got = replies.take_scalar(geometry, face, point)
        expected = geometry.project_to_face(face, point)
        assert got is not None
        for a, b in zip(got, expected, strict=True):
            assert np.asarray(a).tobytes() == np.asarray(b).tobytes()
        assert replies.take_scalar(geometry, face, point) is None
