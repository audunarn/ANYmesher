"""Qualified-S3 preparation checks quad owner authority after repair (option 4c).

Pass 1 evaluates only the triangles' owner normals (the only ones repair
uses).  Quads are covered by pass 2 when they reach it unchanged; otherwise,
and on any failure, the original full pass 1 is replayed so that refusals keep
the original type, message and element.  One refusal differs from the original
(owner, 2026-12-27): an exhausted triangle repair is refused without that replay
where no owner fault is visible, so a plate whose normal cannot be evaluated is
then no longer reported instead.  ``owner_pass_where`` keeps the replay for
callers that go on differently after the two refusals.
"""
from functools import partial, wraps
import logging
import os
import subprocess
import sys
from unittest.mock import Mock
import warnings

import numpy as np
import pytest

from anymesher import s3_production as production
from anymesher.s3_production import S3OwnerAuthorityError
from anymesher._library_functions import functions_replaced
from anymesher.s3_repair import S3RepairError

from anygeometry import BezierDirectrix, ExtrudedSurface, GeometryModel
from anygeometry.surfaces import Plane
from anygeometry.tolerance import TolerancePolicy
from anygeometry.structural import Orientation
from anymesher.mesh import Mesh

QUAD, TRI = 10, 20


@pytest.fixture(autouse=True)
def _ordinary_warnings(monkeypatch):
    """The tests choose their own settings, whatever Python was started with."""
    with warnings.catch_warnings(), np.errstate(divide='warn', over='warn', under='ignore', invalid='warn'):
        warnings.resetwarnings()
        if sys.flags.context_aware_warnings:  # the filters Python was started with are kept apart
            monkeypatch.setattr(warnings, 'filters', [])
        yield


def mixed(*, quad_owner=True, tolerance=None):
    """Admitted mixed Q4/S3 model: quad 10 on one plate, triangle 20 on another.

    Nodes 1 and 4 belong to the quad only, node 5 to the triangle only.
    """
    geometry = GeometryModel() if tolerance is None else GeometryModel(tolerance=tolerance)
    points = geometry.add_points(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.), (2., .5, 0.)))
    quad_face = geometry.add_plate(points[:4])
    tri_face = geometry.add_plate((points[1], points[4], points[2]))
    if quad_owner:
        geometry.add_sheet((quad_face,))
    geometry.add_sheet((tri_face,))
    mesh = Mesh(geometry_model_id=geometry.model_id, geometry_revision=geometry.revision,
                nodes={node: np.asarray(geometry.vertex_position(node), dtype=float) for node in points},
                quads={QUAD: tuple(points[:4])}, tris={TRI: (points[1], points[4], points[2])},
                elements_of_face={quad_face: [QUAD], tri_face: [TRI]})
    assert tuple(points) == (1, 2, 3, 4, 5)
    return geometry, mesh, quad_face, tri_face


def _original_pass_one_error(geometry, mesh):
    with pytest.raises(Exception) as caught:
        production._shell_owner_authority(geometry, mesh)
    return caught.value


def _same_refusal(made, expected):
    assert type(made) is type(expected)
    assert str(made) == str(expected)
    assert type(made.__cause__) is type(expected.__cause__)
    assert str(made.__cause__) == str(expected.__cause__)
    # Raised as the original route raises it: never inside another handler.
    assert type(made.__context__) is type(expected.__context__)


def _count_owner_normals(monkeypatch):
    calls = []
    original = production._physical_owner_normal

    def counting(*args, element_id, **kwargs):
        calls.append(int(element_id))
        return original(*args, element_id=element_id, **kwargs)

    monkeypatch.setattr(production, '_physical_owner_normal', counting)
    return calls


def test_pass_one_evaluates_only_triangle_owner_normals(monkeypatch):
    geometry, mesh, _, _ = mixed()
    calls = _count_owner_normals(monkeypatch)
    made, record = production.prepare_qualified_s3_mesh(mesh, geometry)
    assert record['status'] == 'ADMITTED'
    # The quad is evaluated once (pass 2), the triangle in both passes.
    assert calls.count(QUAD) == 1
    assert calls.count(TRI) == 2


def test_admitted_result_matches_the_original_full_pass():
    geometry, mesh, _, _ = mixed()
    made, record = production.prepare_qualified_s3_mesh(mesh, geometry)
    full, sources = production._shell_owner_authority(geometry, made)
    assert record['element_owner_normals'] == {
        str(element): [float(value) for value in full[element]] for element in sorted(full)}
    assert record['element_owner_sources'] == {str(element): sources[element] for element in sorted(sources)}
    assert made.quads == mesh.quads and made.tris == mesh.tris


@pytest.mark.parametrize('fault', ['missing', 'conflict', 'quad_coordinates', 'triangle_coordinates'])
def test_refusals_keep_the_original_error(fault):
    geometry, mesh, quad_face, _ = mixed(quad_owner=fault != 'missing')
    if fault == 'conflict':
        geometry.add_sheet((quad_face,), orientations=(Orientation.REVERSED,))
    elif fault == 'quad_coordinates':
        mesh.nodes[1] = np.array([np.nan, 0., 0.])
    elif fault == 'triangle_coordinates':
        mesh.nodes[5] = np.array([np.inf, .5, 0.])
    expected = _original_pass_one_error(geometry, mesh)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def _failing_repair(*args, **kwargs):
    raise S3RepairError('repair exhausted', attempts=())


@pytest.mark.parametrize('fault', ['missing', 'quad_coordinates'])
def test_quad_refusal_wins_over_a_later_repair_failure(monkeypatch, fault):
    geometry, mesh, _, _ = mixed(quad_owner=fault != 'missing')
    if fault == 'quad_coordinates':
        mesh.nodes[1] = np.array([np.nan, 0., 0.])
    expected = _original_pass_one_error(geometry, mesh)
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def test_a_conflicting_quad_owner_still_wins_over_a_repair_failure(monkeypatch):
    geometry, mesh, quad_face, _ = mixed()
    geometry.add_sheet((quad_face,), orientations=(Orientation.REVERSED,))
    expected = _original_pass_one_error(geometry, mesh)
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def test_a_conflict_by_angular_tolerance_still_wins_over_a_repair_failure(monkeypatch):
    geometry, mesh, quad_face, _ = mixed(tolerance=TolerancePolicy(angular=1.0))
    geometry.add_sheet((quad_face,))
    expected = _original_pass_one_error(geometry, mesh)
    assert 'conflicting' in str(expected)
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def test_an_exhausted_repair_is_refused_without_evaluating_any_quad(monkeypatch):
    """Owner decision 2026-12-27: nothing visible is wrong with the quad, so its normal is not evaluated."""
    geometry, mesh, _, _ = mixed()
    calls = _count_owner_normals(monkeypatch)
    failure = S3RepairError('repair exhausted', attempts=())

    def failing(*args, **kwargs):
        raise failure

    monkeypatch.setattr(production, 'repair_s3_admission', failing)
    with pytest.raises(S3RepairError) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert made.value is failure and made.value.__context__ is None
    assert QUAD not in calls


def _failing_quad_normal(monkeypatch):
    real = production._physical_owner_normal

    def normal(geometry, mesh, *, element_id, **kwargs):
        if element_id == QUAD:
            raise S3OwnerAuthorityError('quad normal cannot be evaluated')
        return real(geometry, mesh, element_id=element_id, **kwargs)

    monkeypatch.setattr(production, '_physical_owner_normal', normal)
    monkeypatch.setattr(production, '_owner_normals_by_face', lambda *args, **kwargs: {})
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)


@pytest.mark.parametrize('owners, angular', [(1, None), (2, None), (2, .995)])
def test_a_quad_normal_that_cannot_be_evaluated_is_no_longer_reported_instead(monkeypatch, owners, angular):
    """The one approved difference; more owners that agree change nothing about it."""
    geometry, mesh, quad_face, _ = mixed(tolerance=None if angular is None else TolerancePolicy(angular=angular))
    if owners == 2:
        geometry.add_sheet((quad_face,))
    _failing_quad_normal(monkeypatch)
    with pytest.raises(S3RepairError):
        production.prepare_qualified_s3_mesh(mesh, geometry)


def _main_outcome(geometry, mesh):
    with pytest.raises(Exception) as made:
        production._shell_owner_authority(geometry, mesh)
    return type(made.value)


@pytest.mark.parametrize('mode, promoted', [
    ('raise', False), ('warn', True), ('log', False), ('ignore', False), ('warn', False)])
def test_huge_coordinates_end_as_the_full_pass_ends(monkeypatch, mode, promoted):
    """A calculation that stops, by any setting, is never turned into a refusal a recovery goes on from."""
    geometry, mesh, _, _ = mixed()
    for node in (1, 4):
        mesh.nodes[node] = np.array([1e308, 1e308, 0.])
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with warnings.catch_warnings(), np.errstate(over=mode, invalid=mode):
        warnings.simplefilter('error' if promoted else 'ignore', RuntimeWarning)
        expected = _main_outcome(geometry, mesh)
        with pytest.raises(Exception) as made:
            production.prepare_qualified_s3_mesh(mesh, geometry)
    assert type(made.value) is expected


@pytest.mark.parametrize('mode, promoted, stops', [
    ('raise', False, True), ('log', False, True), ('warn', True, True), ('warn', False, False), ('ignore', True, False)])
def test_settings_that_let_a_calculation_stop_are_seen(mode, promoted, stops):
    with warnings.catch_warnings(), np.errstate(divide=mode, over=mode, invalid=mode):
        warnings.simplefilter('error' if promoted else 'default', RuntimeWarning)
        assert production._numerical_trouble_can_stop() is stops


def test_filters_of_the_running_context_are_seen():
    """Python can keep the filters of ``catch_warnings`` apart from ``warnings.filters``."""
    code = ("import warnings, numpy as np; from anymesher.s3_production import _numerical_trouble_can_stop as stop\n"
            "assert not stop()\n"
            "with warnings.catch_warnings():\n"
            "    warnings.simplefilter('error', RuntimeWarning)\n"
            "    assert stop()\n"
            "assert not stop()\n")
    subprocess.run([sys.executable, '-X', 'context_aware_warnings=1', '-c', code], check=True,
                   env={**{name: value for name, value in os.environ.items() if name != 'PYTHONWARNINGS'},
                        'PYTHONPATH': os.pathsep.join(path for path in sys.path if path)})


def test_a_function_of_the_caller_that_formats_warnings_is_seen(monkeypatch):
    assert not production._numerical_trouble_can_stop()
    monkeypatch.setattr(warnings, 'formatwarning', lambda *args, **kwargs: '')
    assert production._numerical_trouble_can_stop()


def test_underflow_that_is_not_ignored_keeps_the_full_pass():
    """A plate rising 1e-200 gives underflow warnings from the geometry, not from the coordinates of the mesh."""
    with np.errstate(under='warn'):
        assert production._numerical_trouble_can_stop()
    assert not production._numerical_trouble_can_stop()


def test_a_warning_handler_of_the_caller_is_seen():
    with warnings.catch_warnings(), np.errstate(divide='warn', over='warn', invalid='warn'):
        warnings.simplefilter('default')
        assert not production._numerical_trouble_can_stop()
        logging.captureWarnings(True)
        try:
            assert production._numerical_trouble_can_stop()
        finally:
            logging.captureWarnings(False)
        assert not production._numerical_trouble_can_stop()


def test_a_quad_without_corners_still_wins_over_a_repair_failure(monkeypatch):
    geometry, mesh, _, _ = mixed()
    mesh.quads[QUAD] = ()
    expected = _original_pass_one_error(geometry, mesh)
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


@pytest.mark.parametrize('value, full', [(5e-324, True), (-1e-120, True), (1e120, True), (np.nan, True),
                                         (6e-17, False), (0., False), (-0., False), (1e6, False)])
def test_coordinates_of_no_possible_size_keep_the_full_pass(monkeypatch, value, full):
    geometry, mesh, _, _ = mixed()
    mesh.nodes[1] = np.array([value, 0., 0.])
    calls = _count_owner_normals(monkeypatch)
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with pytest.raises(Exception):
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert (QUAD in calls) is full


@pytest.mark.parametrize('height, full', [(1e155, True), (1e80, True), (1e-200, True), (np.inf, True), (3., False)])
@pytest.mark.parametrize('where', ['surface', 'point'])
def test_geometry_of_no_possible_size_keeps_the_full_pass(monkeypatch, where, height, full):
    """The evaluation reads the surface and the points of a plate, not only the nodes of the mesh."""
    geometry, mesh, quad_face, _ = mixed()
    if where == 'surface':
        surface = geometry.faces[quad_face].surface
        object.__setattr__(surface, 'origin', np.array([0., 0., height]))
    else:
        vertex = geometry.edges[geometry.faces[quad_face].loop[0].edge].start
        object.__setattr__(geometry.vertices[vertex], 'position', np.array([0., 0., height]))
    calls = _count_owner_normals(monkeypatch)
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        with pytest.raises(Exception):
            production.prepare_qualified_s3_mesh(mesh, geometry)
    assert (QUAD in calls) is full


class _Stop(Exception):
    pass


def _raise(*args, **kwargs):
    raise _Stop('seen')


class _Descriptor:
    def __get__(self, owner, kind=None):
        return _raise


@wraps(Plane.evaluate)
def _in_disguise(*args, **kwargs):
    raise _Stop('seen')


def _off_the_plate():
    """The quad's centroid lies just beside its plate, so that every way to evaluate it is used."""
    geometry, mesh, quad_face, _ = mixed()
    for node in (1, 4):
        mesh.nodes[node] = mesh.nodes[node] - np.array([4., 0., 0.])
    return geometry, mesh, quad_face


REPLACED = {'function': _raise, 'staticmethod': staticmethod(_raise), 'property': property(lambda self: _raise),
            'descriptor': _Descriptor(), 'partial': partial(_raise), 'disguise': _in_disguise, 'mock': Mock(side_effect=_Stop)}


@pytest.mark.parametrize('place, how', [
    *(('surface class', how) for how in REPLACED), ('model', 'function'), ('model class', 'function'),
    ('model class', 'property'), ('surface', 'function'), ('numpy', 'function')])
def test_a_function_the_caller_replaced_still_sees_the_quad(monkeypatch, place, how):
    """It may observe and raise with the same effect as before, wherever and however it was put there."""
    geometry, mesh, quad_face = _off_the_plate()
    surface = geometry.faces[quad_face].surface

    def failing(*args, **kwargs):  # replaced only now, as the plate of the triangle is evaluated in any case
        target = {'model': geometry, 'model class': type(geometry), 'surface': surface, 'surface class': type(surface),
                  'numpy': np}[place]
        name = {'model': 'face_normal', 'surface': 'evaluate', 'numpy': 'mean'}[place.partition(' ')[0]]
        if place in ('model', 'surface'):
            monkeypatch.setitem(vars(target), name, REPLACED[how])
        else:
            monkeypatch.setattr(target, name, REPLACED[how])
        _failing_repair()

    monkeypatch.setattr(production, 'repair_s3_admission', failing)
    with pytest.raises(BaseException) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert type(made.value) is _Stop


@pytest.mark.parametrize('on_class', [True, False])
def test_a_function_replaced_on_the_curve_of_a_surface_is_seen(monkeypatch, on_class):
    geometry, controls = GeometryModel(), ((0., 0., 0.), (.5, .02, 0.), (1., 0., 0.))
    points = geometry.add_points(controls)
    face = geometry.extrude((geometry.add_spline(points[0], points[1:-1], points[-1]),), (0., 0., 1.))[0]
    surface = ExtrudedSurface(BezierDirectrix(controls), (0., 0., 1.))
    geometry.set_face_surface(face, surface)
    geometry.add_sheet((face,))
    mesh = Mesh(nodes=dict(enumerate(np.array(((0., 0., 0.), (1., 0., 0.), (1., 0., 1.), (0., 0., 1.))), 1)),
                quads={QUAD: (1, 2, 3, 4)}, elements_of_face={face: [QUAD]})
    trace = {'face_by_element': {QUAD: face}, 'face_use_ids': production._face_use_ids(geometry)}
    assert not production._owner_visibly_at_fault(geometry, mesh, trace)
    curve = geometry.faces[face].surface.directrix
    if on_class:
        monkeypatch.setattr(type(curve), 'point', _raise)
    else:
        monkeypatch.setitem(vars(curve), 'point', _raise)
    assert production._owner_visibly_at_fault(geometry, mesh, trace)


def test_a_function_replaced_before_the_mesher_is_imported_is_seen():
    code = ("import anygeometry\n"
            "model = anygeometry.GeometryModel\n"
            "original = model.face_normal\n"
            "model.face_normal = lambda self, *args: original(self, *args)\n"
            "from anymesher._library_functions import functions_replaced\n"
            "assert functions_replaced(model())\n"
            "model.face_normal = original\n"
            "assert not functions_replaced(model())\n")
    subprocess.run([sys.executable, '-c', code], check=True,
                   env={**os.environ, 'PYTHONPATH': os.pathsep.join(path for path in sys.path if path)})


def test_an_ordinary_run_has_no_replaced_functions():
    """Else every failed repair would be as slow as before; all of the geometry library is loaded here."""
    import importlib
    import pkgutil
    import anygeometry
    for module in pkgutil.iter_modules(anygeometry.__path__):
        if module.name != '__main__':
            try:
                importlib.import_module('anygeometry.' + module.name)
            except ImportError:
                pass
    geometry, _, _, _ = mixed()
    assert not functions_replaced(geometry)


def _undecided():
    raise ValueError('cannot tell')


@pytest.mark.parametrize('wanted, expected', [
    (lambda: True, S3OwnerAuthorityError), (_undecided, S3OwnerAuthorityError), (lambda: False, S3RepairError)])
def test_a_caller_can_ask_for_the_full_pass(monkeypatch, wanted, expected):
    geometry, mesh, _, _ = mixed()
    _failing_quad_normal(monkeypatch)
    with production.owner_pass_where(wanted), pytest.raises(expected) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert type(made.value) is expected
    assert not production._owner_pass_wanted()


def test_quad_first_leaves_nothing_to_inspect_after_an_owner_refusal(monkeypatch):
    from types import SimpleNamespace
    from anymesher import hybrid
    geometry, mesh, _, _ = mixed()
    _failing_quad_normal(monkeypatch)
    with pytest.raises(S3OwnerAuthorityError) as made:
        hybrid._quad_first_apply_qualified_s3(SimpleNamespace(mesh=mesh), geometry, None)
    assert not hasattr(made.value, 'inspectable_result')


def test_another_failure_after_the_repair_still_replays_the_full_pass(monkeypatch):
    geometry, mesh, _, _ = mixed()
    calls = _count_owner_normals(monkeypatch)

    def failing(*args, **kwargs):
        raise ValueError('not a repair refusal')

    monkeypatch.setattr(production, 'repair_s3_admission', failing)
    with pytest.raises(ValueError, match='not a repair refusal'):
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert QUAD in calls


def test_repair_failure_is_kept_when_the_original_pass_one_succeeds(monkeypatch):
    geometry, mesh, _, _ = mixed()
    monkeypatch.setattr(production, 'repair_s3_admission', _failing_repair)
    with pytest.raises(S3RepairError, match='repair exhausted') as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert made.value.__context__ is None


def _changing_repair(monkeypatch, change):
    original = production.repair_s3_admission

    def repair(mesh_, **kwargs):
        result = original(mesh_, **kwargs)
        change(result.mesh)
        return result

    monkeypatch.setattr(production, 'repair_s3_admission', repair)


def _without_quad(made):
    del made.quads[QUAD]
    made.elements_of_face = {face: [cell for cell in cells if cell != QUAD]
                             for face, cells in made.elements_of_face.items()}


@pytest.mark.parametrize('kind', ['moved_node', 'removed_quad'])
def test_a_quad_changed_by_repair_is_still_refused(monkeypatch, kind):
    geometry, mesh, _, _ = mixed()
    mesh.nodes[1] = np.array([np.nan, 0., 0.])
    expected = _original_pass_one_error(geometry, mesh)

    def change(made):
        if kind == 'moved_node':
            made.nodes[1] = np.array([0., 0., 0.])
        else:
            _without_quad(made)

    _changing_repair(monkeypatch, change)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def test_a_quad_moved_to_another_face_by_repair_is_still_refused(monkeypatch):
    geometry, mesh, quad_face, tri_face = mixed(quad_owner=False)
    expected = _original_pass_one_error(geometry, mesh)
    assert 'lacks authoritative' in str(expected)

    def change(made):
        made.elements_of_face = {quad_face: [], tri_face: [QUAD, TRI]}

    _changing_repair(monkeypatch, change)
    with pytest.raises(Exception) as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    _same_refusal(made.value, expected)


def test_a_quad_whose_projection_differs_in_pass_two_is_rechecked(monkeypatch):
    """Pass 1 would refuse the quad at its pass-1 UV; pass 2 sees another UV."""
    geometry, mesh, _, _ = mixed()
    original = production._shell_owner_projection_uv
    bad, good = np.array([0.25, 0.5]), np.array([0.75, 0.5])
    state = {'input': mesh}

    def projection(geometry_, mesh_, elements):
        made = dict(original(geometry_, mesh_, elements))
        if QUAD in elements:
            made[QUAD] = bad if mesh_ is state['input'] else good
        return made

    real_normal = production._physical_owner_normal

    def normal(geometry_, mesh_, *, element_id, projected_uv=None, **kwargs):
        if element_id == QUAD and projected_uv is not None and np.array_equal(projected_uv, bad):
            raise production.S3OwnerAuthorityError('shell element 10 refused at pass-1 UV')
        return real_normal(geometry_, mesh_, element_id=element_id, projected_uv=projected_uv, **kwargs)

    monkeypatch.setattr(production, '_shell_owner_projection_uv', projection)
    monkeypatch.setattr(production, '_physical_owner_normal', normal)
    with pytest.raises(production.S3OwnerAuthorityError, match='pass-1 UV'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


@pytest.mark.parametrize('quad_owner', [False, True])
def test_geometry_changed_during_preparation_is_refused(monkeypatch, quad_owner):
    """Mutating the prepared geometry mid-call is not defended; it is refused, never admitted.

    The original pass 1 cannot be replayed against the geometry it would have
    seen, so a changed revision is a typed refusal.
    """
    geometry, mesh, quad_face, tri_face = mixed(quad_owner=quad_owner)
    original = production.repair_s3_admission

    def repair(mesh_, **kwargs):
        result = original(mesh_, **kwargs)
        geometry.add_sheet((quad_face if not quad_owner else tri_face,))
        return result

    monkeypatch.setattr(production, 'repair_s3_admission', repair)
    with pytest.raises(production.S3OwnerAuthorityError, match='inputs changed during'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


# --- Codex round 1: inputs that are not exact library objects keep the original route.
# Expected outcomes are those of b16ac98 (recorded in codex-r1.md).

def test_stateful_custom_surface_keeps_original_refusal():
    from anygeometry import Plane
    geometry, mesh, quad_face, tri_face = mixed()
    state = {'enabled': False}

    class QuadPlane(Plane):
        def evaluate(self, u, v):
            if not state['enabled']:
                raise ValueError('quad normal is disabled')
            return super().evaluate(u, v)

    class TrianglePlane(Plane):
        def evaluate(self, u, v):
            state['enabled'] = True
            return super().evaluate(u, v)

    geometry.set_face_parameterization(quad_face, QuadPlane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    geometry.set_face_parameterization(tri_face, TrianglePlane((1, 0, 0), (1, 0, 0), (0, 1, 0)))
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 face 1 owner-normal evaluation failed') as made:
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert type(made.value.__cause__) is ValueError


def test_order_sensitive_custom_surface_keeps_original_normals():
    from anygeometry import Plane
    geometry, mesh, quad_face, tri_face = mixed()
    first = {}

    class QuadMap(Plane):
        def evaluate(self, u, v):
            label = first.setdefault('face', 'quad')
            point = super().evaluate(u, v)
            return point + np.array((0., 0., .25 * u if label == 'triangle' else 0.))

    class TriMap(Plane):
        def evaluate(self, u, v):
            first.setdefault('face', 'triangle')
            return super().evaluate(u, v)

    geometry.set_face_parameterization(quad_face, QuadMap((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    geometry.set_face_parameterization(tri_face, TriMap((1, 0, 0), (1, 0, 0), (0, 1, 0)))
    _, record = production.prepare_qualified_s3_mesh(mesh, geometry)
    assert record['element_owner_normals']['10'] == [0.0, 0.0, 1.0]


def test_mesh_subclass_copy_hook_keeps_original_refusal():
    import copy
    geometry, canonical, _, _ = mixed()

    class RepairCopyMesh(Mesh):
        def __deepcopy__(self, memo):
            self.nodes[1][0] = 0.
            made = copy.deepcopy(Mesh(**vars(self)), memo)
            made.nodes[5] = np.array((1., .5, 0.))
            return made

    mesh = RepairCopyMesh(**vars(canonical))
    mesh.nodes[1] = np.array((np.nan, 0., 0.))
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 has invalid coordinates for owner-normal projection'):
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert np.isnan(mesh.nodes[1][0])


def test_open_geometry_transaction_keeps_original_refusal():
    from anygeometry import Plane
    geometry, mesh, quad_face, tri_face = mixed(quad_owner=False)

    class TrianglePlane(Plane):
        def evaluate(self, u, v):
            if not any(use.face_id == quad_face for use in geometry.face_uses.values()):
                geometry.add_sheet((quad_face,))
            return super().evaluate(u, v)

    geometry.set_face_parameterization(tri_face, TrianglePlane((1, 0, 0), (1, 0, 0), (0, 1, 0)))
    with geometry.transaction():
        with pytest.raises(production.S3OwnerAuthorityError,
                           match='shell element 10 face 1 lacks authoritative Sheet/FaceUse normal'):
            production.prepare_qualified_s3_mesh(mesh, geometry)


def test_cancellation_from_a_custom_triangle_surface_keeps_original_refusal():
    from anygeometry import Plane
    geometry, mesh, quad_face, tri_face = mixed(quad_owner=False)

    class CancellationPlane(Plane):
        def evaluate(self, u, v):
            raise KeyboardInterrupt('cancel from triangle map')

    geometry.set_face_parameterization(tri_face, CancellationPlane((1, 0, 0), (1, 0, 0), (0, 1, 0)))
    with pytest.raises(production.S3OwnerAuthorityError, match='lacks authoritative'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


def test_refused_call_does_not_change_a_later_call_with_custom_surface():
    from anygeometry import Plane
    geometry, mesh, quad_face, tri_face = mixed()
    state = {'locked': False}

    class TrianglePlane(Plane):
        def local_uv(self, point):
            if state['locked']:
                raise ValueError('trim inverse is locked')
            return super().local_uv(point)

    geometry.set_face_parameterization(tri_face, TrianglePlane((1, 0, 0), (1, 0, 0), (0, 1, 0)))
    mesh.nodes[1] = np.array((np.nan, 0., 0.))
    with pytest.raises(production.S3OwnerAuthorityError, match='invalid coordinates'):
        production.prepare_qualified_s3_mesh(mesh, geometry)
    mesh.nodes[1][0] = 0.
    state['locked'] = True
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 20 face 2 owner-normal evaluation failed'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


def test_reraised_failure_keeps_its_context_inside_a_caller_handler():
    from anymesher.errors import MeshError
    geometry, mesh, _, _ = mixed()
    mesh.nodes[1] = np.array((1., 0., -1.))
    mesh.nodes[4] = np.array((1., 1., -1.))
    try:
        raise LookupError('active caller error')
    except LookupError:
        with pytest.raises(production.S3OwnerAuthorityError,
                           match='qualified mixed-shell nodal normal construction failed') as made:
            production.prepare_qualified_s3_mesh(mesh, geometry)
    assert type(made.value.__cause__) is MeshError
    assert type(made.value.__context__) is MeshError


# --- Codex round 2: non-library objects reached through library containers.

def test_size_field_subclass_copy_hook_keeps_original_refusal():
    from anymesher.refinement import SizeField
    from anymesher.seeding import Seeding
    geometry, mesh, _, _ = mixed()
    mesh.nodes[1] = np.array((np.nan, 0., 0.))

    class RepairCopySizeField(SizeField):
        def __deepcopy__(self, memo):
            coordinates = mesh.nodes[1]
            coordinates[0] = 0.
            if id(coordinates) in memo:
                memo[id(coordinates)][0] = 0.
            return SizeField(geometry, self.target_size)

    mesh.seeding = Seeding({}, size_field=RepairCopySizeField(geometry, 1.))
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 has invalid coordinates for owner-normal projection'):
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert np.isnan(mesh.nodes[1][0])


def test_nested_custom_directrix_keeps_original_refusal():
    geometry, mesh, _, tri_face = mixed(quad_owner=False)

    class CancelDirectrix(BezierDirectrix):
        def point(self, t):
            raise KeyboardInterrupt('cancel from extrusion directrix')

    directrix = CancelDirectrix(((0., 0., 0.), (1., 1., 0.), (2., 0., 0.)))
    geometry.set_face_parameterization(tri_face, ExtrudedSurface(directrix, (0., 0., 1.)))
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 face 1 lacks authoritative Sheet/FaceUse normal'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


def test_custom_node_mapping_keeps_original_refusal():
    from collections import defaultdict
    geometry, mesh, _, _ = mixed(quad_owner=False)

    def cancel():
        raise KeyboardInterrupt('triangle node factory')

    mesh.nodes = defaultdict(cancel, mesh.nodes)
    del mesh.nodes[5]
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 face 1 lacks authoritative Sheet/FaceUse normal'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


def test_library_plain_gate_accepts_library_inputs_and_rejects_callables():
    geometry, mesh, _, _ = mixed()
    policies = (production.DEFAULT_S3_REPAIR_POLICY, production.DEFAULT_S3_QUALITY_POLICY,
                production.S3_TARGET_QUALITY_POLICY)
    assert production._deferred_quad_authority_supported(geometry, mesh, *policies)
    mesh.hybrid_diagnostics = {'hook': lambda: None}
    assert not production._deferred_quad_authority_supported(geometry, mesh, *policies)



# --- Codex round 3 and contract P1 (owner, 2026-11-28): caller hooks keep the
# original route; a mid-call change of the caller's inputs is a typed refusal,
# never an admission.

class _RestoringPayload:
    """A caller object whose copy hook restores quad-only node 1 in the caller's mesh."""

    def __init__(self, mesh):
        self.mesh = mesh

    def __deepcopy__(self, memo):
        self.mesh.nodes[1] = np.array((0., 0., 0.))
        return self


def _without_node_one():
    geometry, mesh, _, _ = mixed()
    del mesh.nodes[1]
    return geometry, mesh


@pytest.mark.parametrize('where', ['nested_dict', 'attribute', 'numpy_void'])
def test_hidden_copy_hook_payload_keeps_original_refusal(where):
    geometry, mesh = _without_node_one()
    payload = _RestoringPayload(mesh)
    if where == 'nested_dict':
        mesh.hybrid_diagnostics = {'outer': {'payload': payload}, 'warmup': 0}
    elif where == 'attribute':
        mesh.boundary_registry = payload
    else:
        mesh.hybrid_diagnostics = {'value': np.array((payload,), dtype=[('p', object)])[()]}
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 has incomplete owner-normal geometry'):
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert 1 not in mesh.nodes


def test_hostile_class_attribute_is_not_touched_by_the_gate():
    geometry, mesh, _, _ = mixed(quad_owner=False)

    class Hostile:
        @property
        def __class__(self):
            raise RuntimeError('class probed')

    mesh.hybrid_diagnostics = {'value': Hostile()}
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 face 1 lacks authoritative Sheet/FaceUse normal'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


def test_custom_tolerance_policy_keeps_original_refusal():
    from anygeometry.tolerance import TolerancePolicy
    armed = {'on': False}

    class CancelTolerance(TolerancePolicy):
        def __getattribute__(self, name):
            if name == 'angular' and armed['on']:
                raise KeyboardInterrupt('tolerance read')
            return super().__getattribute__(name)

    geometry, mesh, _, _ = mixed(quad_owner=False, tolerance=CancelTolerance())
    armed['on'] = True
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 face 1 lacks authoritative Sheet/FaceUse normal'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


def test_custom_repair_policy_keeps_original_refusal():
    from anymesher.s3_repair import S3RepairPolicy

    armed = {'on': False}

    class CancelPolicy(S3RepairPolicy):
        def __getattribute__(self, name):
            if name == 'maximum_winding_repairs' and armed['on']:
                raise KeyboardInterrupt('policy read')
            return super().__getattribute__(name)

    geometry, mesh, _, _ = mixed(quad_owner=False)
    mesh.tris[TRI] = tuple(reversed(mesh.tris[TRI]))
    policy = CancelPolicy()
    armed['on'] = True
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 face 1 lacks authoritative Sheet/FaceUse normal'):
        production.prepare_qualified_s3_mesh(mesh, geometry, repair_policy=policy)


def test_numpy_error_callback_keeps_original_refusal():
    geometry, mesh, _, _ = mixed(quad_owner=False)
    mesh.nodes[5] = np.array((1e155, .5, 0.))

    def cancel(kind, flag):
        raise KeyboardInterrupt('numpy error callback')

    previous = np.seterrcall(cancel)
    try:
        with np.errstate(over='call'):
            with pytest.raises(production.S3OwnerAuthorityError,
                               match='shell element 10 face 1 lacks authoritative Sheet/FaceUse normal'):
                production.prepare_qualified_s3_mesh(mesh, geometry)
    finally:
        np.seterrcall(previous)


@pytest.mark.parametrize('fault', ['quad_coordinates', 'none'])
def test_caller_mesh_changed_during_repair_is_a_typed_refusal(monkeypatch, fault):
    """Never an admission: the original pass 1 cannot be replayed on changed inputs."""
    geometry, mesh, _, _ = mixed()
    if fault == 'quad_coordinates':
        mesh.nodes[1] = np.array((np.nan, 0., 0.))
    original = production.repair_s3_admission

    def repair(mesh_, **kwargs):
        result = original(mesh_, **kwargs)
        mesh.nodes[1] = np.array((0., 0., 1e-3))
        result.mesh.nodes[1] = np.array((0., 0., 1e-3))
        return result

    monkeypatch.setattr(production, 'repair_s3_admission', repair)
    with pytest.raises(production.S3OwnerAuthorityError, match='inputs changed during preparation'):
        production.prepare_qualified_s3_mesh(mesh, geometry)


# --- Codex round 4: defence in depth (contract P1b: caller hooks are not
# defended; these specific channels are closed anyway).

def test_metaclass_hook_is_not_run_by_the_gate():
    geometry, mesh = _without_node_one()
    calls = []

    class RestoringMeta(type):
        def __hash__(cls):
            calls.append('hash')
            mesh.nodes[1] = np.array((0., 0., 0.))
            return type.__hash__(cls)

        def __eq__(cls, other):
            calls.append('eq')
            return type.__eq__(cls, other)

    class Payload(metaclass=RestoringMeta):
        pass

    mesh.hybrid_diagnostics = {'payload': Payload()}
    with pytest.raises(production.S3OwnerAuthorityError,
                       match='shell element 10 has incomplete owner-normal geometry'):
        production.prepare_qualified_s3_mesh(mesh, geometry)
    assert calls == []


def test_face_subclass_attributes_are_not_read_before_its_type_is_checked():
    from anygeometry.entities import Face
    geometry, mesh, quad_face, tri_face = mixed(quad_owner=False)
    original = geometry.faces[tri_face]
    reads = []

    class FaceWithReadHook(Face):
        def __getattribute__(self, name):
            if name == 'holes':
                reads.append(name)
                if len(reads) == 3:
                    geometry.add_sheet((quad_face,))
            return super().__getattribute__(name)

    geometry._faces[tri_face] = FaceWithReadHook(
        id=original.id, loop=original.loop, corners=original.corners,
        metadata=original.metadata, holes=original.holes,
        surface=original.surface, parameterization=original.parameterization)
    reads.clear()  # the constructor's own reads
    assert not production._deferred_quad_authority_supported(
        geometry, mesh, production.DEFAULT_S3_REPAIR_POLICY,
        production.DEFAULT_S3_QUALITY_POLICY, production.S3_TARGET_QUALITY_POLICY)
    assert reads == []


def test_snapshot_is_taken_before_any_evaluation():
    import warnings
    geometry, mesh = _without_node_one()
    mesh.nodes[5] = mesh.nodes[5].astype(complex)

    def showwarning(message, category, *args, **kwargs):
        if category.__name__ == 'ComplexWarning':
            mesh.nodes[1] = np.array((0., 0., 0.))

    with warnings.catch_warnings():
        warnings.simplefilter('always')
        warnings.showwarning = showwarning
        with pytest.raises(production.S3OwnerAuthorityError):
            production.prepare_qualified_s3_mesh(mesh, geometry)


def test_face_use_orientation_change_during_repair_is_refused(monkeypatch):
    from dataclasses import replace
    geometry, mesh, quad_face, _ = mixed()
    geometry.add_sheet((quad_face,), orientations=(Orientation.REVERSED,))
    reverse_id = next(i for i, use in geometry.face_uses.items()
                      if use.orientation == Orientation.REVERSED)
    expected = _original_pass_one_error(geometry, mesh)
    assert 'conflicting' in str(expected)
    original = production.repair_s3_admission

    def repair(*args, **kwargs):
        geometry._face_uses[reverse_id] = replace(
            geometry.face_uses[reverse_id], orientation=Orientation.FORWARD)
        return original(*args, **kwargs)

    monkeypatch.setattr(production, 'repair_s3_admission', repair)
    with pytest.raises(production.S3OwnerAuthorityError):
        production.prepare_qualified_s3_mesh(mesh, geometry)
