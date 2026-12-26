"""A cancellation signal can stop the meshing of a curved face, but never changes its mesh."""
import hashlib

import pytest
from anygeometry import CancellationSignal, GeometryModel
from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface

from anymesher import _stage_cancellation as stage
from anymesher import generate_hybrid_mesh_result
from anymesher._material_region_binding import MaterialRegionBinding
from anymesher._stage_cancellation import _StageCancelled
from anymesher.errors import MeshError


class Published(BaseException):
    """The face reached its final certification, which takes a minute and is not run here."""


def _panel(nu=5, nv=4, bend=.2):
    def y(u, v):
        return 3.*bend*(1.8*(1-u)**2+.9*v*v*(.3+u))

    def knots(n):
        return (0.,)*4+tuple(i/(n-3) for i in range(1, n-3))+(1.,)*4
    surface = NurbsSurface(3, 3, knots(nu), knots(nv), tuple(
        tuple((12.*i/(nu-1), y(i/(nu-1), j/(nv-1)), 6.*j/(nv-1)) for j in range(nv)) for i in range(nu)))
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    curves = [CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (corners[i], corners[(i+1) % 4])))
              for i in range(4)]
    geometry = GeometryModel()
    nodes = [geometry.add_point(*curve.exact_point(0)) for curve in curves]
    edges = [geometry.add_curve(nodes[i], nodes[(i+1) % 4], curve) for i, curve in enumerate(curves)]
    geometry.add_face(edges, surface=surface)
    return geometry


def _mesh(check, geometry=None):
    return generate_hybrid_mesh_result(
        _panel() if geometry is None else geometry, target_size=1., geometry_approximation_error=.1,
        structural_preparation=False, certification_mode='none', element_policy='quad-first',
        **({} if check is None else {'cancellation_check': check}))


@pytest.fixture
def certified(monkeypatch):
    calls = []

    def certify(_self, mesh, _registry, cancellation_check=None):
        calls.append(cancellation_check)
        raise Published(hashlib.sha256(repr((
            sorted((i, tuple(map(float, x))) for i, x in mesh.nodes.items()),
            sorted((i, tuple(x)) for i, x in mesh.quads.items()),
            sorted((i, tuple(x)) for i, x in mesh.tris.items()))).encode()).hexdigest())
    monkeypatch.setattr(MaterialRegionBinding, 'certify_curvilinear_published', certify)
    return calls


def test_a_signal_does_not_change_the_mesh_sent_to_certification(certified):
    signal = CancellationSignal()
    with pytest.raises(Published) as without:
        _mesh(None)
    with pytest.raises(Published) as beside:
        _mesh(signal)
    assert beside.value.args == without.value.args
    # The certification still gets the signal itself, and nothing is left behind.
    assert certified == [None, signal]
    assert stage.passive_signal() is None


class _Counted:
    """The kept signal, cancelled at one chosen look at it."""

    def __init__(self, inner, at=None):
        self.inner, self.at, self.looks = inner, at, 0

    def get(self):
        signal = self.inner.get()
        if signal is not None:
            self.looks += 1
            if self.looks == self.at:
                signal.cancel()
        return signal

    def __getattr__(self, name):
        return getattr(self.inner, name)


def test_cancelling_at_any_look_stops_and_restores_everything(monkeypatch, certified):
    from anygeometry import to_dict
    from anymesher import hybrid
    from anymesher._authored_component_stage import _mesh_digest
    from anymesher._material_region_binding import boundary_registry_pin
    attempts, restored = hybrid._mesh_native_face_attempts, []

    def watched(source, mesh, face, **options):
        registry = options['boundary_registry']
        entry = _mesh_digest(mesh), boundary_registry_pin(registry)
        try:
            return attempts(source, mesh, face, **options)
        except _StageCancelled:
            restored.append((_mesh_digest(mesh), boundary_registry_pin(registry)) == entry)
            raise
    monkeypatch.setattr(hybrid, '_mesh_native_face_attempts', watched)
    inner = stage._passive
    monkeypatch.setattr(stage, '_passive', counted := _Counted(inner))
    with pytest.raises(Published):
        _mesh(CancellationSignal())
    looks = counted.looks
    assert looks > 200
    geometry = _panel()
    before = to_dict(geometry)
    for at in (1, 2, 20, looks//4, looks//2, 3*looks//4, looks-2):
        monkeypatch.setattr(stage, '_passive', counted := _Counted(inner, at))
        with pytest.raises(MeshError) as stopped:
            _mesh(CancellationSignal(), geometry)
        assert isinstance(stopped.value, _StageCancelled)
        assert counted.looks <= at+2      # and at once
        assert inner.get() is None
        assert to_dict(geometry) == before
    assert len(certified) == 1
    assert len(restored) >= 5 and all(restored)


def test_a_plain_callback_is_still_called_and_may_raise():
    phases = []

    def check(phase):
        phases.append(phase)
        assert stage.passive_signal() is None
        if phase == 'native-v2 frontal queue':
            raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        _mesh(check)
    assert phases.count('native-v2 frontal queue') == 1


class Refused(MeshError):
    pass


def test_an_error_of_a_plain_callback_is_passed_on_as_it_is():
    def check(phase):
        if phase == 'native-v2 frontal queue':
            raise Refused('by the caller')
    with pytest.raises(Refused, match='by the caller'):
        _mesh(check)


def _patch(name, check=None, order='linear', size=.5):
    from nurbs_patch_fixtures import patch_model
    from anymesher.quad.options import QuadMeshingOptions
    model, face = patch_model(name)
    return generate_hybrid_mesh_result(
        model, target_size=size, geometry_approximation_error=.025, structural_preparation=False,
        certification_mode='none', strategy='native', quad_options=QuadMeshingOptions(), order=order,
        **({} if check is None else {'cancellation_check': check}))


def _facts(result):
    def plain(value):
        if isinstance(value, dict):
            return {str(k): plain(v) for k, v in value.items() if not any(word in str(k) for word in (
                'seconds', 'geometry_model_id', 'structural_preparation_hash'))}   # these name the run
        return [plain(v) for v in value] if isinstance(value, (list, tuple)) else repr(value)
    mesh = result.mesh
    return (sorted((i, tuple(map(float, x))) for i, x in mesh.nodes.items()), sorted(mesh.quads.items()),
            sorted(mesh.tris.items()), plain(mesh.hybrid_diagnostics))


@pytest.mark.parametrize('order', ['linear', 'quadratic'])
def test_the_certified_result_and_its_record_are_the_same(order):
    assert _facts(_patch('warp_0.1', CancellationSignal(), order)) == _facts(_patch('warp_0.1', None, order))


def test_a_refusal_found_after_cancelling_is_a_cancellation(monkeypatch):
    from anymesher import _tensor_contract
    with pytest.raises(MeshError) as refused:
        _patch('twisted_pm_0.3', size=.3)
    assert not isinstance(refused.value, _StageCancelled)
    signal, judge = CancellationSignal(), _tensor_contract.tensor_quality

    def late(*args):
        signal.cancel()
        return judge(*args)
    monkeypatch.setattr(_tensor_contract, 'tensor_quality', late)
    with pytest.raises(_StageCancelled) as stopped:
        _patch('twisted_pm_0.3', signal, size=.3)
    assert isinstance(stopped.value.__cause__, MeshError)


@pytest.mark.parametrize('order', ['linear', 'quadratic'])
def test_the_certification_can_be_cancelled(monkeypatch, order):
    signal, certify, finished = CancellationSignal(), MaterialRegionBinding.certify_curvilinear_published, []

    def late(self, mesh, registry, cancellation_check=None):
        assert cancellation_check is signal
        signal.cancel()
        finished.append(certify(self, mesh, registry, cancellation_check))
        return finished[-1]
    monkeypatch.setattr(MaterialRegionBinding, 'certify_curvilinear_published', late)
    with pytest.raises(_StageCancelled):
        _patch('warp_0.1', signal, order)
    assert finished == []


@pytest.mark.parametrize('kind', ['metric provider', 'triangulator', 'cancellable triangulator'])
def test_code_of_the_caller_does_not_see_the_signal(kind):
    # It may start requests of its own, or keep its context for later.
    from contextvars import copy_context
    import numpy as np
    from anymesher.metric import ExperimentalMetricProvider
    from anymesher.native import NativeTriangulation, run_native_triangulation
    from anymesher.surface_mesh import mesh_planar_surface
    signal, triangle, kept = CancellationSignal(), ((0., 0.), (1., 0.), (0., 1.)), []

    def independent():
        kept.append(copy_context())
        assert len(mesh_planar_surface(triangle, target_size=.5, backend='python').node_coordinates) > 2
        geometry = GeometryModel()
        geometry.add_plate([geometry.add_point(*p) for p in ((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0))])
        assert generate_hybrid_mesh_result(geometry, target_size=.5, certification_mode='none').mesh.quads

    class Own:
        name = 'own'

        def triangulate(self, points, *_args, **_kwargs):
            independent()
            return NativeTriangulation(points, np.asarray(((0, 1, 2),)))
    if kind == 'cancellable triangulator':
        Own.triangulate_cancellable = Own.triangulate
    signal.cancel()
    with stage.passive_scope(signal):
        if kind == 'metric provider':
            ExperimentalMetricProvider(lambda points: independent() or np.tile(np.eye(2), (len(points), 1, 1))
                                       ).evaluate(np.zeros((2, 2)))
        else:
            run_native_triangulation(np.asarray(triangle), np.asarray(((0, 1), (1, 2), (0, 2))),
                                     np.arange(3), (), boundary=Own())
        assert stage.passive_signal() is signal
    assert len(kept) == 1 and kept[0].run(stage.passive_signal) is None


@pytest.mark.parametrize('order', ['linear', 'quadratic'])
def test_cancelling_after_the_certification_takes_the_face_back(monkeypatch, order):
    from anymesher import hybrid
    from anymesher._authored_component_stage import _mesh_digest
    from anymesher._material_region_binding import boundary_registry_pin
    signal, certify = CancellationSignal(), MaterialRegionBinding.certify_curvilinear_published
    attempts, restored = hybrid._mesh_native_face_attempts, []

    def late(self, *args):
        made = certify(self, *args)
        signal.cancel()
        return made

    def watched(source, mesh, face, **options):
        def state():
            return _mesh_digest(mesh), boundary_registry_pin(options['boundary_registry'])
        entry = state()
        try:
            return attempts(source, mesh, face, **options)
        finally:
            restored.append(state() == entry)
    monkeypatch.setattr(MaterialRegionBinding, 'certify_curvilinear_published', late)
    monkeypatch.setattr(hybrid, '_mesh_native_face_attempts', watched)
    with pytest.raises(_StageCancelled):
        _patch('warp_0.1', signal, order)
    assert restored == [True]
