"""Opt-in prefetch of independent owner projection batches (execution only).

``ANYMESHER_PROJECTION_WORKERS=2..8`` lets the quad-first route compute the
exact owner queries of many cylindrical rims in a contained spawn pool (or,
on a free-threaded CPython, threads) before the unchanged sequential loop
runs.  Workers only call the public ``project_to_face_many`` on an
independent ``anygeometry.from_dict`` copy of the owner.  The parent never
trusts a reply that is not provably the answer to the request it is about to
make: every reply is keyed by face id and the raw bytes of the request, is
consumed once, and is guarded by the owner identity, revision, tolerance and
the exact native projection methods (captured at import, so a replacement
made before or after import disables the prefetch).  Everything else, and
every doubt or ordinary worker projection error (geometry/mesh refusals,
runtime or protocol mismatch), falls through to the original serial owner call
with all speculative replies discarded.  Only the worker-side ``_process_job``
boundary can say so: it turns an ordinary ``Exception`` into the payload-free
``_REFUSED`` reply, and any exception or cancellation on the Future itself
(including a pool-transport ``MeshError``) is a failure.  A *crashed* worker, a pool
lifecycle/transport failure (begin, submit, drain, end, a cancelled task),
cancellation and teardown errors always propagate (``MeshError`` for the
pool failures, the caller's own exception for cancellation, with cleanup
evidence attached) after pool disposal: never a serial retry. Process cleanup
has a deadline. Thread cancellation is cooperative between batches and
shutdown waits for in-flight calls, with no wall-time guarantee. Only a
startup containment refusal declines before any work.  A daemon/child process
never owns a pool or thread route.

The same pool also serves, above a work floor (``MIN_POINTS`` / ``MIN_SINGLES``),
two single-request consumers: the one-row ``domain.project`` of the quad-first
quality repair (rank 2 ``(1, 3)`` requests, ``project_one``) and the scalar
``project_to_face`` of the S3 owner normals (rank 1 ``(3,)`` requests,
``take_scalar``).  A worker tells them apart by the request rank only.

A face's requests always stay whole on one worker, in request order, and a pool
needs at least two distinct eligible faces.  Nothing runs, is trusted or is
consumed while an experimental/proof/diagnostic geometry context variable is
set (``_ambient``): workers do not inherit them, so the original owner call runs.
"""

from __future__ import annotations

import contextvars
import inspect
import math
import sys
import threading
from types import FunctionType, MethodType

import numpy as np

import anygeometry
from anygeometry import GeometryModel

from . import _projection_runtime
from . import charts as _charts
from ._projection_options import ENV_WORKERS, requested_workers  # noqa: F401  (re-exported)
from .charts import ChartProjection, FaceChart
from .errors import MeshError
from .mesh import _NATIVE_MESH_CLASS, _NATIVE_MESH_NAMESPACE
from .meshing_view import GeometryMeshingView
from .quad import domain as _domain_module
from .quad.domain import CylindricalQuadDomain

MIN_FACES = 8
MIN_POINTS = 1536   # rim points below which the one-time pool setup does not pay off
MIN_SINGLES = 4096  # same for one-row repair / scalar S3 requests (smaller models lose time)
MAX_POINTS = 400_000
_SCALAR = ("project_to_face", "face_normal")
# Experimental / proof / diagnostic geometry contexts change what the public calls do
# or record, and spawned workers do not inherit them: any of these set -> no prefetch.
_CONTEXT_PREFIXES = ("anygeometry_", "r4_", "experimental_")
_CONTEXT_NAMES = frozenset({
    "junction_bounds", "junction_sweep_rejection", "certified_hydrostatics_meter",
    "cylinder_atlas_binding_budget", "owner_closed_fan_scope", "owner_closed_fan_active",
    "ch3_verify_arithmetic", "plane_nurbs_runtime_cache_bank",
    "arrangement_predicate_ledger", "nurbs_surface_intersection_operation",
    "nurbs_surface_intersection_fact_issuer", "prepared_material_sampling_arithmetic",
    "prepared_material_sampling_arithmetic_issuer", "r3_source_station_identity",
    "quadratic_quad_bound_operation"})
_LABEL = "quad-first:project-boundary"
_MODEL_LABEL = "quad-first:project-model"
# Dispatch order of FaceChart.project's batched owner call.
_NAMES = ("project_faces", "project_to_faces", "project_face_batch",
          "project_faces_batch", "project_to_face_many")
_CHART_ATTRS = frozenset({"geometry", "face_id", "difference_step"})
_FIELDS = (("points", "projected", "projected_points", "positions"),
           ("uv", "parameters", "face_parameters"),
           ("distances", "distance", "residuals"))
_MODEL, _CHARTS, _DOMAIN = "anygeometry.model", "anymesher.charts", "anymesher.quad.domain"
# (holder, attribute, module, qualname) of everything the replies depend on.
_CANON = (
    (GeometryModel, "project_to_face_many", _MODEL, "GeometryModel.project_to_face_many"),
    (FaceChart, "project", _CHARTS, "FaceChart.project"),
    (FaceChart, "_batch_call", _CHARTS, "FaceChart._batch_call"),
    (FaceChart, "_targets", _CHARTS, "FaceChart._targets"),
    (FaceChart, "_uses_face_ids", _CHARTS, "FaceChart._uses_face_ids"),
    (FaceChart, "_projection_batch", _CHARTS, "FaceChart._projection_batch"),
    (ChartProjection, "__post_init__", _CHARTS, "ChartProjection.__post_init__"),
    (_charts, "_extract", _CHARTS, "_extract"),
    (_charts, "_rows", _CHARTS, "_rows"),
    (_charts, "_can_bind", _CHARTS, "_can_bind"),
    (_charts, "_signature", _CHARTS, "_signature"),
    (_charts, "_geometry_modules", _CHARTS, "_geometry_modules"),
    (CylindricalQuadDomain, "project_many", _DOMAIN, "CylindricalQuadDomain.project_many"),
    (CylindricalQuadDomain, "project", _DOMAIN, "CylindricalQuadDomain.project"),
    (_domain_module, "_cylinder_chart_projector", _DOMAIN, "_cylinder_chart_projector"),
)
# Failures of the speculative checks themselves (never cancellations).
_SPECULATIVE = (MeshError, LookupError, ArithmeticError, TypeError, ValueError, AttributeError)
# The scalar public methods, proven exactly like the batched one.
_SCALAR_CANON = tuple((GeometryModel, name, _MODEL, f"GeometryModel.{name}") for name in _SCALAR)


def _ambient() -> bool:
    """True when a geometry experimental/proof/diagnostic context variable is set here.

    Only names are read (no private internals); ``anymesher_*`` instrumentation
    and stage cancellation are not affected.
    """
    for var in contextvars.copy_context():
        name = var.name
        if name.startswith(_CONTEXT_PREFIXES) or name in _CONTEXT_NAMES:
            return True
    return False


class _Declined(Exception):
    """A speculative run failed; the caller falls back to the serial owner."""


def _gil_enabled() -> bool:
    return bool(getattr(sys, "_is_gil_enabled", lambda: True)())


# ------------------------------------------------------------ native guard
def _snapshot(canon=None):
    """The canonical native functions, or None if any is not exactly native."""
    found = []
    for holder, name, module, qualname in (_CANON if canon is None else canon):
        raw = vars(holder).get(name)
        function = raw.__func__ if type(raw) in (staticmethod, classmethod) else raw
        home = sys.modules.get(module)
        if (type(function) is not FunctionType or function.__module__ != module
                or function.__qualname__ != qualname or home is None
                or function.__globals__ is not vars(home)):
            return None
        found.append(function)
    return tuple(found)


_BASE = _snapshot()  # import-time identities; replacements before/after differ
_SCALAR_BASE = _snapshot(_SCALAR_CANON)
_CODES = None if _BASE is None else tuple(f.__code__ for f in _BASE)
_SCALAR_CODES = None if _SCALAR_BASE is None else tuple(f.__code__ for f in _SCALAR_BASE)


def _canonical(holder, name):
    """Import-time ``(function, code)`` of ``holder.name`` among the proven natives, else None."""
    for base, codes, canon in ((_BASE, _CODES, _CANON), (_SCALAR_BASE, _SCALAR_CODES, _SCALAR_CANON)):
        if base is not None:
            for (found, attribute, _module, _qualname), function, code in zip(canon, base, codes):
                if found is holder and attribute == name:
                    return function, code
    return None


def _native():
    """The native functions if they are the import-time canonical ones (and code), else None."""
    current = _snapshot()
    if current is None or current != _BASE or tuple(f.__code__ for f in current) != _CODES:
        return None
    return current


def _scalar_native():
    """Same proof for the public scalar ``project_to_face`` / ``face_normal``."""
    current = _snapshot(_SCALAR_CANON)
    if (current is None or current != _SCALAR_BASE
            or tuple(f.__code__ for f in current) != _SCALAR_CODES):
        return None
    return current


def _backend():
    try:
        info = anygeometry.backend_info()
        name = info["backend"]
        if name == "native":
            if not _gil_enabled() or not _projection_runtime.matches(anygeometry, info):
                return None
        elif name != "python" or _projection_runtime.native_loaded(anygeometry):
            return None
        return name
    except Exception:
        return None


def _shadowed(obj, *names) -> bool:
    """True if the instance dict shadows ``names`` or is not a plain dict (no hook is run)."""
    try:
        state = object.__getattribute__(obj, "__dict__")
    except AttributeError:
        return False  # slotted: nothing can shadow
    return type(state) is not dict or any(name in state for name in names)


def _print(function):
    code = function.__code__
    return (function.__module__, function.__qualname__, code.co_filename,
            code.co_firstlineno, code.co_code, code.co_names)


def _identity():
    """Portable runtime/backend/native fingerprint, or None when not trustworthy."""
    native, backend = _native(), _backend()
    if native is None or backend not in ("python", "native"):
        return None
    extra = ()
    if backend == "native":
        scalar_methods = _scalar_native()
        if scalar_methods is None:
            return None
        runtime = _projection_runtime.fingerprint(native + scalar_methods)
        if runtime is None:
            return None
        extra = (runtime,)
    elif _gil_enabled():
        sources = _projection_runtime.source_identity()
        if sources is None:
            return None
        extra = (sources,)
    scalar = vars(GeometryModel).get(_SCALAR[0])  # the scalar requests run it in the worker
    return (getattr(anygeometry, "__version__", None), getattr(anygeometry, "__file__", None),
            sys.version, np.__version__, backend, tuple(map(_print, native)),
            tuple(getattr(sys.modules.get(m), "__file__", None) for m in (_MODEL, _CHARTS, _DOMAIN)),
            _print(scalar) if type(scalar) is FunctionType else None) + extra


def _portable(value) -> bool:
    """Only plain builtin containers/scalars; non-finite floats are refused."""
    if type(value) is dict:
        return all(type(k) is str and _portable(v) for k, v in value.items())
    if type(value) in (list, tuple):
        return all(_portable(v) for v in value)
    if type(value) is float:
        return math.isfinite(value)
    return value is None or type(value) in (str, int, bool)


def _same(a, b) -> bool:
    """Exact structural equality (types, bits of floats) of portable documents."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, float):
        return (a != a and b != b) or (a == b and math.copysign(1.0, a) == math.copysign(1.0, b))
    return a == b


def partition(sizes, workers):
    """Stable index groups, at most ``workers``, balanced by point count."""
    bins, load = [[] for _ in range(workers)], [0] * workers
    for index in sorted(range(len(sizes)), key=lambda i: (-sizes[i], i)):
        target = min(range(workers), key=lambda w: (load[w], w))
        bins[target].append(index)
        load[target] += sizes[index]
    return [sorted(group) for group in bins if group]


def _validate(found, count):
    """Exact (n,3)/(n,2)/(n,) finite float64 ndarrays that ChartProjection accepts; copies."""
    if len(found) != 3 or any(
            type(v) is not np.ndarray or v.dtype != np.float64 or v.shape != shape
            or not np.isfinite(v).all()
            for v, shape in zip(found, ((count, 3), (count, 2), (count,)))):
        raise MeshError("projection answer is not exact float64 points, UV and distances")
    ChartProjection(*found)  # the chart's own bounds (UV in [0, 1], distances >= 0)
    return tuple(np.array(v) for v in found)


def _arrays(raw, count):
    """Pick the three answers exactly as FaceChart._projection_batch does, without coercion."""
    found = [_charts._extract(raw, names) for names in _FIELDS]
    if any(v is _charts._MISSING for v in found):
        if type(raw) is not tuple or len(raw) < 3:
            raise MeshError("face projection must return points, UV, and distances")
        found = list(raw[:3])
    return _validate(found, count)


def _scalar_reply(raw):
    """The exact ``(ndarray(3,), (u, v), distance)`` of a scalar ``project_to_face``; a copy."""
    if type(raw) is not tuple or len(raw) != 3:
        raise MeshError("scalar projection answer is not a (point, uv, distance) triple")
    point, uv, distance = raw
    if (type(point) is not np.ndarray or point.dtype != np.float64 or point.shape != (3,)
            or not np.isfinite(point).all() or type(uv) is not tuple or len(uv) != 2
            or any(type(v) not in (float, np.float64) or not math.isfinite(v) for v in (*uv, distance))
            or not all(0.0 <= v <= 1.0 for v in uv) or not distance >= 0.0):
        raise MeshError("scalar projection answer is not an exact finite float64 triple")
    return np.array(point), uv, distance


def _reply(request, row):
    """Validate one worker answer by the rank of its request (1: scalar, 2: batch)."""
    return _scalar_reply(row) if request.ndim == 1 else _validate(tuple(row), len(request))


class _Stop:
    """Thread-route cancellation callback with the pool's ``callback(label)`` shape."""

    def __init__(self, event):
        self.event = event

    def __call__(self, label):
        if self.event.is_set():
            raise _Cancelled(f"projection job cancelled during {label}")


class _Cancelled(MeshError):
    """Thread-route cancellation (the process route raises ``ParallelJobCancelled``)."""


class _Refusal:
    """Payload-free, picklable "this worker refused the speculative set" marker."""

    __slots__ = ()

    def __reduce__(self):
        return _refused, ()

    def __repr__(self):
        return "<projection refused>"


def _refused():
    return _REFUSED


_REFUSED = _Refusal()


def _project_job(payload, cancellation_check=None):
    """Worker body: independent model, same public query per exact batch.

    ``cancellation_check(label)`` is the pool's cooperative callback; it runs
    before the model is built and before every batch.
    """
    document, identity, faces = payload

    def poll(label):
        if cancellation_check is not None:
            cancellation_check(label)

    poll(_MODEL_LABEL)
    if _ambient():
        raise MeshError("projection worker runs inside a geometry experimental context")
    if identity is None or _identity() != identity:
        raise MeshError("projection worker runtime differs from the parent")
    model = anygeometry.from_dict(document)
    if type(model) is not GeometryModel or not _same(anygeometry.to_dict(model), document):
        raise MeshError("projection worker model is not an exact public round trip")
    method = getattr(model, _NAMES[-1], None)
    if (type(method) is not MethodType or method.__self__ is not model
            or method.__func__ is not vars(GeometryModel).get(_NAMES[-1])
            or any(n in vars(model) for n in _NAMES)):
        raise MeshError("projection worker model has no exact native projection")
    scalar, out = None, []
    for face_id, batches in faces:
        rows = []
        for array in batches:
            poll(_LABEL)
            points = np.array(array, dtype=np.float64)
            if points.ndim == 1:  # one scalar request: the public scalar projection
                if scalar is None:
                    scalar = getattr(model, _SCALAR[0], None)
                    if (type(scalar) is not MethodType or scalar.__self__ is not model
                            or scalar.__func__ is not vars(GeometryModel).get(_SCALAR[0])
                            or _SCALAR[0] in vars(model)):
                        raise MeshError("projection worker model has no exact native scalar projection")
                rows.append(_scalar_reply(scalar(face_id, points)))
            else:
                rows.append(_arrays(method(face_id, points), len(points)))
        out.append((face_id, rows))
    if _ambient() or _identity() != identity:
        raise MeshError("projection worker runtime changed during projection")
    return out


def _process_job(payload, cancellation_check=None):
    """The job boundary submitted to the pool: ``_project_job`` or the ``_REFUSED`` marker.

    An ordinary projection ``Exception`` (geometry/mesh refusal, runtime or
    protocol mismatch, one with unpicklable fields) becomes the payload-free
    marker, the only reply that lets the parent decline to the serial route.
    Cancellation (``ParallelJobCancelled``, ``_Cancelled``) and every
    ``BaseException`` propagate unchanged, so they stay pool failures.
    """
    from ._parallel_pool import ParallelJobCancelled

    try:
        return _project_job(payload, cancellation_check)
    except (ParallelJobCancelled, _Cancelled):
        raise
    except Exception:
        return _REFUSED


def _settled(future):
    """A finished job's value; a cancelled, failed or aborted task is a ``MeshError``."""
    if future.cancelled():
        raise MeshError("a projection job was cancelled before it finished")
    found = future.exception()
    if found is not None:  # transport failures arrive here too: never an ordinary refusal
        raise MeshError(f"a projection worker failed or was aborted: {found!r}") from found
    return future.result()


# ------------------------------------------------------------ parent guard
def _owner(holder):
    """The exact standard owner behind a model or live meshing view, else None."""
    if type(holder) is GeometryMeshingView:
        holder.assert_current()
        holder = holder.source
    return holder if type(holder) is GeometryModel else None


def _state(owner):
    """Owner identity plus proof its public projection is the exact native method."""
    native = _native()
    if native is None:  # nothing below may touch a class (or hook) that is not provably native
        return None
    backend = _backend()  # a backend change between prefetch and use differs the state
    klass = type(owner)
    # Static class/instance dict checks only: no descriptor, __getattr__ or property is called.
    # A live transaction can change geometry without advancing the committed
    # revision. Match the S3 deferral and publication guards even at consumption.
    if (backend not in ("python", "native") or klass is not GeometryModel
            or vars(owner).get("_transaction_journal") is not None
            or vars(klass).get(_NAMES[-1]) is not native[0]
            or _shadowed(owner, *_NAMES)
            or any(vars(k).get(n) is not None for k in klass.__mro__ for n in _NAMES[:-1])):
        return None
    return (id(owner), str(owner.model_id), int(owner.revision), owner.tolerance, native, backend)


def _native_method(obj, name, cls):
    """The bound ``obj.name`` if it is exactly the import-time canonical method of ``cls``.

    Function identity *and* code are compared with what was captured at import,
    not with the current class dict, so a class or instance replacement made at
    any time (even a consistent ``cls.name = f``) is not native.  Only the class
    dict entry and the instance dict are read and the method is bound here, so a
    descriptor substituted after a cancellation poll is never called.  Returns the
    very bound method that passed, so the caller can use it without another lookup.
    """
    canon = _canonical(cls, name)
    function = vars(cls).get(name)
    if (canon is None or type(obj) is not cls or function is not canon[0]
            or function.__code__ is not canon[1] or _shadowed(obj, name)):
        return None
    return MethodType(function, obj)


def _native_bound(obj, name, cls):
    return _native_method(obj, name, cls) is not None


# ------------------------------------------------------------ native mesh guard
def native_mesh(mesh, *fields) -> bool:
    """True for an exact, passive, native ``Mesh`` whose ``fields`` are plain dicts.

    Mirrors the hybrid guard: exact class, unchanged class namespace (an empty
    ``__slotnames__`` cache from copy/pickle is allowed), no instance shadowing
    of the methods the prefetch relies on and exact ``dict`` fields.  Nothing
    here can run a caller's code (no property, descriptor or method is read).
    """
    namespace = vars(_NATIVE_MESH_CLASS)
    extra = namespace.keys() - dict(_NATIVE_MESH_NAMESPACE).keys()
    slotnames = namespace.get("__slotnames__")
    if (type(mesh) is not _NATIVE_MESH_CLASS
            or not (not extra or (extra == {"__slotnames__"} and type(slotnames) is list and not slotnames))
            or any(namespace.get(name) is not value for name, value in _NATIVE_MESH_NAMESPACE)):
        return False
    state = vars(mesh)
    return "corners_of" not in state and "shells" not in state and all(
        type(state.get(name)) is dict for name in fields)


def native_mean() -> bool:
    """True when ``np.mean`` is the one the quad transition code captured at import."""
    from .quad import transition_smoothing as transition
    return bool(transition._NATIVE_MEAN) and np.mean is transition._MEAN


def plain_body(body, widths) -> bool:
    """A connectivity row that is a plain tuple of plain ints of an allowed length."""
    return type(body) is tuple and len(body) in widths and all(type(node) is int for node in body)


def plain_point(point) -> bool:
    """An exact float64 ``(3,)`` ndarray: ``np.asarray(point, dtype=float)`` is the same object."""
    return type(point) is np.ndarray and point.dtype == np.float64 and point.shape == (3,)


def _scalar_state(owner):
    """Identity of an exact standard model whose scalar projection/normal are the native ones."""
    if type(owner) is not GeometryModel or vars(owner).get("_transaction_journal") is not None:
        return None
    if _scalar_native() is None or _native() is None:
        return None
    backend = _backend()  # a backend change between prefetch and consumption differs the state
    if (backend not in ("python", "native")
            or not all(_native_bound(owner, n, GeometryModel) for n in _SCALAR)):
        return None
    return (id(owner), str(owner.model_id), int(owner.revision), owner.tolerance, backend)


def usable(geometry) -> bool:
    """Cheap point-free precondition for callers that would scan a mesh before asking."""
    try:
        owner = _owner(geometry)
        return owner is not None and not _ambient() and _state(owner) is not None
    except _SPECULATIVE:
        return False


def scalar_usable(geometry) -> bool:
    """Same for scalar requests: exact native model, native scalar methods, no ambient context."""
    try:
        return not _ambient() and _scalar_state(geometry) is not None
    except _SPECULATIVE:
        return False


def _key(face_id, points):
    array = np.ascontiguousarray(points, dtype=np.float64)
    return int(face_id), array.shape, array.tobytes()


def _ready(domain, owner, state):
    """The domain's FaceChart if it is a genuine live native cylinder, else None.

    Needs no request points, so it runs before any speculative callback.
    """
    if state is None or type(domain) is not CylindricalQuadDomain or _state(owner) != state:
        return None
    return _chart_of(domain, owner, state)


def _chart_of(domain, owner, state):
    """The per-domain part of ``_ready`` (the owner state is already proven)."""
    chart = domain.chart
    face = getattr(chart, "face_chart", None)
    binding = domain.binding
    if (getattr(chart, "support_view", None) is not None or type(face) is not FaceChart
            or not set(vars(face)) <= _CHART_ATTRS or type(face.face_id) is not int
            or _owner(face.geometry) is not owner
            or not _native_bound(face, "project", FaceChart)
            or not _native_bound(domain, "project_many", CylindricalQuadDomain)
            or str(domain.model_id) != state[1] or int(domain.revision) != state[2]
            or str(getattr(binding, "model_id", None)) != state[1]
            or int(getattr(binding, "revision", -1)) != state[2]
            or int(domain.face_id) != face.face_id):
        return None
    domain.assert_current(owner)
    return face


def _dispatch(face, owner, points):
    """``face`` if FaceChart.project provably answers ``points`` via the owner's method."""
    for target, module_function in face._targets():
        for name in _NAMES:
            function = getattr(target, name, None)
            if callable(function):
                if (target is not owner or module_function or name != _NAMES[-1]
                        or face._uses_face_ids(function, name, False)):
                    return None
                inspect.signature(function).bind(face.face_id, points)
                return face
    return None


def _guard(domain, owner, state, points):
    face = _ready(domain, owner, state)
    return None if face is None else _dispatch(face, owner, points)


class ProjectionReplies:
    """One-shot, invocation-scoped answers to future owner projection requests."""

    def __init__(self, owner, state, table):
        self._owner, self._state, self._table, self._dead = owner, state, table, False

    def __len__(self):
        return len(self._table)

    def take(self, domain, points):
        """The chart projection for exactly this request, or None (use the owner)."""
        if self._dead:
            return None
        if _ambient():
            self._dead = True
            return None
        try:  # only this module's own canonical checks run here
            current = _state(self._owner) == self._state
        except Exception:
            current = False
        if not current:  # owner, tolerance, backend or native methods changed: nothing is trusted
            self._dead = True
            return None
        try:
            face = (_chart_of(domain, self._owner, self._state)
                    if type(domain) is CylindricalQuadDomain else None)
            if face is not None:
                face = _dispatch(face, self._owner, points)
        except Exception:
            face = None
        if face is None:  # only this domain is not eligible; the others keep their replies
            return None
        value = self._table.pop(_key(face.face_id, points), None)
        if value is None:
            return None
        return FaceChart._projection_batch(tuple(np.array(v) for v in value), len(points))

    def project_one(self, domain, position):
        """``domain.project(position)`` from a one-row reply, or None (call ``domain.project``).

        Only a genuine native cylinder whose ``project``/``project_many`` are the
        native methods is asked, so a custom hook is never bypassed or handed ``_replies``.
        """
        if self._dead or type(domain) is not CylindricalQuadDomain:
            return None
        if _ambient():
            self._dead = True
            return None
        try:
            request = np.asarray([position], dtype=np.float64)
            # Re-prove the canonical methods, backend and owner right before the keyword is sent.
            many = _native_method(domain, "project_many", CylindricalQuadDomain)
            if (many is None or not _native_bound(domain, "project", CylindricalQuadDomain)
                    or not self._current()
                    or _key(domain.face_id, request) not in self._table):
                return None
        except Exception:
            return None
        return many(request, _replies=self)[0]  # the exact bound method that passed

    def _current(self):
        """Owner, tolerance, backend and native methods unchanged since the prefetch (else dead)."""
        try:
            if _state(self._owner) == self._state:
                return True
        except Exception:
            pass
        self._dead = True
        return False

    def native_call(self, domain, call):
        """``call`` (``domain.project_many`` captured before any poll) if still provably native.

        The caller sends ``_replies`` only through the returned callable; ``None``
        means call the original ``call(points)`` unchanged (it may be a custom hook).
        """
        if self._dead or type(domain) is not CylindricalQuadDomain or _ambient():
            return None
        try:
            fresh = _native_method(domain, "project_many", CylindricalQuadDomain)
            if (fresh is None or type(call) is not MethodType or call.__self__ is not domain
                    or call.__func__ is not fresh.__func__ or not self._current()):
                return None
        except Exception:
            return None
        return call


class ScalarReplies(ProjectionReplies):
    """One-shot answers to future scalar ``project_to_face(face_id, centroid)`` calls."""

    def take_scalar(self, geometry, face_id, centroid):
        """The exact triple for this request, or None (call ``geometry.project_to_face``)."""
        if self._dead:
            return None
        if _ambient():
            self._dead = True
            return None
        try:
            current = geometry is self._owner and _scalar_state(geometry) == self._state
        except Exception:
            current = False
        if not current:
            self._dead = True
            return None
        try:
            value = self._table.pop(_key(face_id, centroid), None)
        except Exception:
            return None
        return None if value is None else (np.array(value[0]), value[1], value[2])


# ------------------------------------------------------------------ running
def _dispose(pool):
    try:
        pool.set_cancel()
        pool.cancel_pending()
    finally:
        evidence = pool.shutdown(terminate_first=True)
    return tuple(evidence.get("survivors") or ())


def _note(error, text):
    add = getattr(error, "add_note", None)
    if add is not None:
        add(text)


def _step(stage, call, *args, **kwargs):
    """One pool lifecycle/transport call: any failure is a ``MeshError``, never a serial retry."""
    try:
        return call(*args, **kwargs)
    except MeshError:
        raise
    except Exception as error:
        raise MeshError(f"projection pool {stage} failed: {error!r}") from error


def _require_alive(pool):
    dead = _step("liveness check", pool.dead_workers)
    if dead:
        raise MeshError(f"a projection worker died (workers {tuple(dead)}); there is no serial retry")


def _teardown(pool, error):
    """Bounded disposal after ``error``; the surviving worker pids.

    A disposal failure replaces a declined run (nothing else would report it) but
    is only attached as a note to a real failure or the caller's cancellation, so
    that exception keeps its identity.
    """
    try:
        return _dispose(pool)
    except Exception as failure:
        if isinstance(error, _Declined):
            raise
        _note(error, f"projection pool cleanup failed: {failure!r}")
        return ()


_PENDING = object()


def _run_processes(jobs, poll):
    from ._parallel_pool import (
        POLL_SECONDS, ParallelContainmentUnavailable, _ParallelPool)

    try:
        pool = _ParallelPool(len(jobs), name="cold")
    except ParallelContainmentUnavailable:
        return None  # refused before any work; nothing was spawned
    results = [_PENDING] * len(jobs)
    try:
        _step("begin", pool.begin_job)
        poll(_LABEL)
        futures = [_step("submit", pool.submit, _process_job, job, cooperative=True) for job in jobs]
        while any(r is _PENDING for r in results):
            _step("drain", pool.drain_results, POLL_SECONDS)
            _require_alive(pool)
            declined = False
            for index, future in enumerate(futures):
                if results[index] is not _PENDING or not future.done():
                    continue
                value = _settled(future)  # any failure/cancellation raises, even after a decline
                if value is _REFUSED:  # the worker's own marker: serial refusal reproduces it
                    declined = True
                else:
                    results[index] = value
            if declined:
                _require_alive(pool)  # a crash during drain takes precedence over refusal
                raise _Declined("a projection worker refused the speculative set")
            poll(_LABEL)
        _require_alive(pool)  # a crash after the last answer is still a crash
        _step("end", pool.end_job)
    except BaseException as error:
        survivors = _teardown(pool, error)
        if survivors:
            text = f"projection pool cleanup incomplete: workers {survivors} survived"
            if isinstance(error, _Declined):
                raise MeshError(text) from error
            _note(error, text)
        if isinstance(error, _Declined):
            return None
        raise
    try:
        evidence = pool.shutdown()
    except BaseException as error:
        survivors = _teardown(pool, error)
        if survivors:
            _note(error, f"projection pool cleanup incomplete: workers {survivors} survived")
        raise
    survivors = evidence.get("survivors")
    if survivors:
        raise MeshError(f"projection pool cleanup incomplete: workers {survivors} survived")
    return results


def _run_threads(jobs, poll):
    from concurrent.futures import ThreadPoolExecutor, wait
    from ._parallel_pool import POLL_SECONDS

    stop = threading.Event()
    executor = ThreadPoolExecutor(max_workers=len(jobs))
    try:
        futures = [executor.submit(_process_job, job, _Stop(stop)) for job in jobs]
        poll(_LABEL)
        while not all(f.done() for f in futures):
            wait(futures, timeout=POLL_SECONDS)
            poll(_LABEL)
        results = [_settled(f) for f in futures]  # a failure anywhere beats a refusal
        if any(r is _REFUSED for r in results):
            results = None
    except BaseException:
        stop.set()
        executor.shutdown(wait=True, cancel_futures=True)
        raise
    executor.shutdown(wait=True)
    return results


def _child_process() -> bool:
    """True inside a daemon/child process, which never nests a pool or thread route."""
    import multiprocessing
    current = multiprocessing.current_process()
    return bool(getattr(current, "daemon", False)
                or getattr(current, "name", "MainProcess") != "MainProcess"
                or multiprocessing.parent_process() is not None)


def run_projection_jobs(jobs, poll):
    """Per-job results in job order, or None when the run declined (serial route).

    A crashed worker, pool lifecycle/transport failure or cancellation raises.
    """
    if _child_process():
        return None
    return _run_threads(jobs, poll) if not _gil_enabled() else _run_processes(jobs, poll)


def _batches_ok(batches):
    return (type(batches) in (list, tuple) and len(batches) > 0 and all(
        type(a) is np.ndarray and a.dtype == np.float64 and a.ndim == 2 and a.shape[1] == 3
        and len(a) > 0 and np.isfinite(a).all() for a in batches))


def prefetch_rim_projections(geometry, domains, batches_of, *, poll, environ=None):
    """Replies for the exact cylinder rim batches of ``domains``, or None.

    ``batches_of(domain)`` returns the 32-row request arrays the ordinary seed
    will project (or None); it only runs for domains that already passed the
    point-free native guard.  Nothing is returned unless every worker answer
    was computed, validated and still provably current.
    """
    workers = requested_workers(environ)
    if workers < 2 or len(domains) < MIN_FACES or _ambient():
        return None
    try:
        owner = _owner(geometry)
        state = None if owner is None else _state(owner)
        if state is None:
            return None
    except _SPECULATIVE:
        return None
    entries = _entries(domains, batches_of, owner, state)
    try:
        sizes = [sum(len(a) for a in batches) for _, _, batches in entries]
        workers = min(workers, len(entries))
        if workers < 2 or len(entries) < MIN_FACES or not MIN_POINTS <= sum(sizes) <= MAX_POINTS:
            return None
    except Exception:
        return None
    table = _fetch(geometry, owner, state, _state,
                   [(face_id, batches) for _, face_id, batches in entries], sizes, workers, poll)
    return None if table is None else ProjectionReplies(owner, state, table)


def _entries(domains, batches_of, owner, state, single=False):
    """``(domain, face_id, request arrays)`` of every genuine native cylinder, one per face.

    ``single``: the requests are one-row (1, 3) arrays of ``domain.project``, deduplicated.
    """
    entries, seen = [], set()
    for domain in domains:
        try:
            face = _ready(domain, owner, state)
            if single and face is not None and not _native_bound(domain, "project", CylindricalQuadDomain):
                face = None
        except Exception:  # canonical checks only; no caller callback has run
            face = None
        if face is None:
            continue
        try:
            batches = batches_of(domain)
        except _SPECULATIVE:
            continue  # the serial path raises the same error where it belongs
        try:
            if (not _batches_ok(batches) or (single and any(a.shape != (1, 3) for a in batches))
                    or _dispatch(face, owner, batches[0]) is None):
                continue
            if single:
                batches = list({_key(face.face_id, a): a for a in batches}.values())
        except Exception:
            continue
        if face.face_id not in seen:
            seen.add(face.face_id)
            entries.append((domain, face.face_id, list(batches)))
    return entries


def _fetch(geometry, owner, state, state_of, entries, sizes, workers, poll):
    """Run ``entries`` ``[(face_id, requests)]`` and return the validated reply table, or None.

    Rank 2 requests are batches, rank 1 scalar requests; answers are matched to
    requests by position and kept only if the owner is provably unchanged.
    """
    try:
        # One whole entry per face (never split across workers), at least two faces.
        if (workers < 2 or len(entries) < 2 or workers > len(entries)
                or len({face_id for face_id, _ in entries}) != len(entries) or _ambient()):
            return None
        document = anygeometry.to_dict(owner)
        identity = _identity()
        if identity is None or identity[4] != state[-1] or not _portable(document):
            return None
        jobs = [(document, identity, [entries[i] for i in group]) for group in partition(sizes, workers)]
    except Exception:
        return None
    results = run_projection_jobs(jobs, poll)
    if results is None or _ambient():  # a cancellation callback may have entered a context
        return None
    try:
        table = {}
        if len(results) != len(jobs):
            return None
        for job, result in zip(jobs, results, strict=True):
            if type(result) not in (list, tuple) or len(result) != len(job[2]):
                return None
            for (face_id, requests), answer in zip(job[2], result, strict=True):
                if (type(answer) not in (list, tuple) or len(answer) != 2 or answer[0] != face_id
                        or len(answer[1]) != len(requests)):
                    return None
                for request, row in zip(requests, answer[1], strict=True):
                    table.setdefault(_key(face_id, request), _reply(request, row))
        if state_of(owner) != state or _identity() != identity or _ambient():
            return None
        if _owner(geometry) is not owner or not _same(anygeometry.to_dict(owner), document):
            return None
    except Exception:
        return None
    return table


def _singles(geometry, owner, state, state_of, entries, workers, poll):
    """Reply table for many single (one-row or scalar) requests.

    A face is never split: all its requests, in their original order, go to one
    worker, and at least two distinct eligible faces are needed for any pool.
    """
    whole = [(face_id, rows) for _, face_id, rows in entries]
    sizes = [len(rows) for _, rows in whole]
    workers = min(workers, len(whole))
    if workers < 2 or not MIN_SINGLES <= sum(sizes) <= MAX_POINTS:
        return None
    return _fetch(geometry, owner, state, state_of, whole, sizes, workers, poll)


def prefetch_node_projections(geometry, domains, batches_of, *, poll, environ=None):
    """Replies for the one-row ``(1, 3)`` owner requests of single ``domain.project`` calls, or None.

    Same guards, pool and answers as the rim prefetch; ``batches_of(domain)``
    lists one ``(1, 3)`` float64 array per distinct position the caller will project.
    """
    workers = requested_workers(environ)
    if workers < 2 or _ambient():
        return None
    try:
        owner = _owner(geometry)
        state = None if owner is None else _state(owner)
        if state is None:
            return None
    except _SPECULATIVE:
        return None
    entries = _entries(domains, batches_of, owner, state, single=True)
    table = _singles(geometry, owner, state, _state, entries, workers, poll)
    return None if table is None else ProjectionReplies(owner, state, table)


def prefetch_scalar_projections(geometry, requests, *, poll, environ=None):
    """Replies for scalar ``geometry.project_to_face(face_id, centroid)`` calls, or None.

    ``requests`` is ``[(face_id, (3,) float64 centroid)]``; only an exact standard
    model with the native scalar methods is served.  The caller consumes the
    answers through ``take_scalar`` at its original call.
    """
    workers = requested_workers(environ)
    if workers < 2 or len(requests) < MIN_SINGLES or _ambient():
        return None
    try:
        state = _scalar_state(geometry)
        if state is None:
            return None
        found = {}
        for face_id, point in requests:
            array = np.array(point, dtype=np.float64)
            if array.shape == (3,) and np.isfinite(array).all():
                found.setdefault(int(face_id), {}).setdefault(_key(face_id, array), array)
    except Exception:
        return None
    entries = [(None, face_id, list(rows.values())) for face_id, rows in found.items()]
    table = _singles(geometry, geometry, state, _scalar_state, entries, workers, poll)
    return None if table is None else ScalarReplies(geometry, state, table)
