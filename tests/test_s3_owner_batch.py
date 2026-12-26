"""Ordinary owner authority and curved projection arithmetic are separate gates."""
import numpy as np
import pytest

from anygeometry import Arc, Cylinder, GeometryModel
from anygeometry.nurbs import NurbsCurve
from anygeometry.errors import GeometryError
from anygeometry.structural import Orientation
from anymesher.mesh import Mesh
from anymesher.errors import MeshError
from anymesher import s3_production as production


def fixture(*, owner=True, reversed=False):
    geometry = GeometryModel()
    curve = NurbsCurve(2, (0.,0.,0.,1.,1.,1.), ((0.,0.,0.),(0.,1.,2.),(0.,3.,0.)))
    ends = [geometry.add_point(*point) for point in curve.evaluate([0.,1.])]
    face, = geometry.extrude((geometry.add_curve(*ends, curve),), (3.,0.,0.))
    if owner:
        geometry.add_sheet((face,), orientations=(Orientation.REVERSED if reversed else Orientation.FORWARD,))
    nodes = {i+1: geometry.face_point(face,*uv) for i,uv in enumerate(
        ((0.,0.),(.5,0.),(1.,0.),(0.,1.),(.5,1.),(1.,1.)))}
    mesh = Mesh(nodes=nodes, quads={1:(1,2,5,4)}, tris={2:(2,3,6),3:(2,6,5)}, elements_of_face={face:[1,2,3]})
    return geometry, mesh, face


def ordinary_fixture(*, owner=True, reversed=False):
    """Actual analytic quarter-cylinder; no curved-cell authority is asserted."""
    geometry = GeometryModel()
    start, via, end = geometry.add_points(((1.,0.,0.),(np.sqrt(.5),np.sqrt(.5),0.),(0.,1.,0.)))
    edge = geometry.add_arc(start, via, end)
    assert type(geometry.edges[edge].curve) is Arc
    face, = geometry.extrude((edge,), (0.,0.,3.))
    assert type(geometry.faces[face].surface) is Cylinder
    if owner:
        geometry.add_sheet((face,), orientations=(Orientation.REVERSED if reversed else Orientation.FORWARD,))
    nodes = {i+1: geometry.face_point(face,*uv) for i,uv in enumerate(
        ((0.,0.),(.5,0.),(1.,0.),(0.,1.),(.5,1.),(1.,1.)))}
    mesh = Mesh(nodes=nodes, quads={1:(1,2,5,4)}, tris={2:(2,3,6),3:(2,6,5)}, elements_of_face={face:[1,2,3]})
    return geometry, mesh, face


@pytest.mark.parametrize('reversed', [False, True])
def test_owner_ids_and_scalar_physical_normals_are_identical(monkeypatch, reversed):
    geometry, mesh, face = ordinary_fixture(reversed=reversed)
    revision = geometry.revision
    batch = production._shell_owner_authority(geometry, mesh)
    monkeypatch.setattr(production, '_shell_owner_projection_uv', lambda *args: {})
    scalar = production._shell_owner_authority(geometry, mesh)
    assert batch == scalar
    assert geometry.revision == revision
    assert all(source['face_id'] == face for source in batch[1].values())
    assert set(batch[0]) == set(batch[1]) == set(mesh.shells) == {1,2,3}
    uses = production._face_use_ids(geometry)[face]
    assert all(source['face_use_ids'] == list(uses) for source in batch[1].values())
    assert all(source['sheet_ids'] == [geometry.face_uses[use].sheet_id for use in uses] for source in batch[1].values())
    for element, normal in batch[0].items():
        centroid = np.mean([mesh.nodes[node] for node in mesh.corners_of(element)], axis=0)
        _, uv, _ = geometry.project_to_face(face, centroid)
        assert np.dot(normal, geometry.face_normal(face,*uv)) * (-1 if reversed else 1) > 0


@pytest.mark.parametrize('fault', ['missing', 'conflict', 'coordinates'])
def test_authority_refusals_match_original_scalar_route(monkeypatch, fault):
    geometry, mesh, face = ordinary_fixture(owner=fault!='missing')
    if fault == 'conflict':
        geometry.add_sheet((face,), orientations=(Orientation.REVERSED,))
    elif fault == 'coordinates':
        mesh.nodes[1] = np.array([np.nan,0.,0.])
    with pytest.raises(production.S3OwnerAuthorityError) as batch:
        production._shell_owner_authority(geometry, mesh)
    monkeypatch.setattr(production, '_shell_owner_projection_uv', lambda *args: {})
    with pytest.raises(production.S3OwnerAuthorityError) as scalar:
        production._shell_owner_authority(geometry, mesh)
    assert str(batch.value) == str(scalar.value)


def _component_normals(geometry, mesh, face_by_element, uv):
    """Component arithmetic ONLY; this is not public curved-cell authority."""
    uses = production._face_use_ids(geometry)
    return {element: production._physical_owner_normal(geometry, mesh,
        element_id=element, face_id=face_by_element[element], face_use_ids=uses,
        projected_uv=uv.get(element)) for element in sorted(mesh.shells)}


def test_original_extruded_component_really_batches_and_matches_scalar_uv_and_normals(monkeypatch):
    geometry, mesh, face = fixture()
    revision = geometry.revision
    face_by_element = production._element_face_map(mesh)
    original = geometry.project_to_face_many
    calls = []
    def project(*args):
        calls.append(args)
        return original(*args)
    monkeypatch.setattr(geometry, 'project_to_face_many', project)
    uv = production._shell_owner_projection_uv(geometry, mesh, face_by_element)
    assert len(calls) == 1 and calls[0][0] == face
    assert calls[0][1].shape == (3,3)
    assert set(uv) == set(mesh.shells) == {1,2,3}
    for element in sorted(mesh.shells):
        centroid = np.mean([mesh.nodes[node] for node in mesh.corners_of(element)], axis=0)
        _, scalar_uv, _ = geometry.project_to_face(face, centroid)
        np.testing.assert_array_equal(uv[element], scalar_uv)
    assert _component_normals(geometry, mesh, face_by_element, uv) == _component_normals(geometry, mesh, face_by_element, {})
    assert geometry.revision == revision


def test_optional_batch_failure_replays_original_scalar_component(monkeypatch):
    geometry, mesh, face = fixture()
    face_by_element = production._element_face_map(mesh)
    expected = _component_normals(geometry, mesh, face_by_element, {})
    bulk_calls = []
    def fail(*args):
        bulk_calls.append(args)
        raise GeometryError('optional batch unavailable')
    monkeypatch.setattr(geometry, 'project_to_face_many', fail)
    uv = production._shell_owner_projection_uv(geometry, mesh, face_by_element)
    assert len(bulk_calls) == 1 and bulk_calls[0][0] == face
    assert uv == {}
    original = geometry.project_to_face
    scalar_calls = []
    def project(*args):
        scalar_calls.append(args)
        return original(*args)
    monkeypatch.setattr(geometry, 'project_to_face', project)
    assert _component_normals(geometry, mesh, face_by_element, uv) == expected
    assert len(scalar_calls) == len(mesh.shells)


def test_custom_scalar_projection_protocol_is_not_bypassed(monkeypatch):
    geometry, mesh, face = ordinary_fixture()
    original = geometry.project_to_face
    calls = []
    def project(*args):
        calls.append(args)
        return original(*args)
    monkeypatch.setattr(geometry, 'project_to_face', project)
    production._shell_owner_authority(geometry, mesh)
    assert len(calls) == len(mesh.shells)


@pytest.mark.parametrize('forged_metadata', [False, True])
def test_public_manual_extruded_normals_require_actual_owner_cells(monkeypatch, forged_metadata):
    geometry, mesh, face = fixture()
    from anymesher._material_region_binding import curvilinear_reference_candidates, curvilinear_reference_registry
    assert curvilinear_reference_candidates(mesh) == () and curvilinear_reference_registry(mesh) is None
    if forged_metadata:
        # Metadata-only forgery is a NEGATIVE input, never an authorization.
        mesh.geometry_model_id = geometry.model_id
        mesh.geometry_revision = geometry.revision
        reason = 'curvilinear physical normals require actual owner cell authority'
    else:
        assert mesh.geometry_model_id is None and mesh.geometry_revision is None
        reason = 'curvilinear physical normals require the current geometry namespace'
    calls = []
    def no_projection(*args):
        calls.append(args)
        pytest.fail('public curved authority must refuse before optional batch projection')
    monkeypatch.setattr(production, '_shell_owner_projection_uv', no_projection)
    with pytest.raises(MeshError) as caught:
        production._shell_owner_authority(geometry, mesh)
    assert str(caught.value) == reason and calls == []


def by_face_fixture(*, orientations=(Orientation.FORWARD,)):
    """A plate with a round hole and a pipe, both with warped quads and triangles, some with centroids off the face."""
    import math
    from anygeometry import Plane
    geometry = GeometryModel()
    points = geometry.add_points(((.1, .2, .3), (4.1, .2, 1.3), (4.1, 3.2, 1.3), (.1, 3.2, .3)))
    plate = geometry.add_plate(points)
    if geometry.faces[plate].surface is None:
        geometry.set_face_surface(plate, Plane((.1, .2, .3), (4., 0., 1.), (0., 3., 0.)))
    start, via, end = geometry.add_points(((1., 0., 9.), (np.sqrt(.5), np.sqrt(.5), 9.), (0., 1., 9.)))
    pipe, = geometry.extrude((geometry.add_arc(start, via, end),), (0., 0., 3.))
    for orientation in orientations:
        geometry.add_sheet((plate,), orientations=(orientation,))
    geometry.add_sheet((pipe,))
    rng = np.random.default_rng(4)
    nodes, quads, tris, owned = {}, {}, {}, {plate: [], pipe: []}
    for face in (plate, pipe):
        at = {}
        for i in range(9):
            for j in range(7):
                at[i, j] = len(nodes) + 1
                spot = np.asarray(geometry.face_point(face, i / 8, j / 6))
                nodes[at[i, j]] = spot + rng.uniform(-.03, .03, 3) * (0. if (i + j) % 5 == 0 else 1.)
        for i in range(8):
            for j in range(6):
                a, b, c, d = at[i, j], at[i + 1, j], at[i + 1, j + 1], at[i, j + 1]
                element = 10 * (len(quads) + len(tris)) + face
                if (i + j) % 4:
                    quads[element] = (a, b, c, d)
                    owned[face].append(element)
                else:
                    tris[element], tris[element + 3] = (a, b, c), (a, c, d)
                    owned[face] += [element, element + 3]
    return geometry, Mesh(nodes=nodes, quads=quads, tris=tris, elements_of_face=owned), plate, pipe


def one_by_one(monkeypatch, geometry, mesh, **options):
    with monkeypatch.context() as patch:
        patch.setattr(production, '_owner_normals_by_face', lambda *args: {})
        return production._shell_owner_authority(geometry, mesh, **options)


@pytest.mark.skipif(not hasattr(np, 'vecdot'), reason='NumPy 1 keeps the single evaluation')
@pytest.mark.parametrize('orientations', [
    (Orientation.FORWARD,), (Orientation.REVERSED,), (Orientation.FORWARD,) * 3])
def test_normals_by_face_are_those_of_the_single_evaluation(monkeypatch, orientations):
    pytest.importorskip('anygeometry.closest_normals')
    geometry, mesh, plate, pipe = by_face_fixture(orientations=orientations)
    expected = one_by_one(monkeypatch, geometry, mesh)
    singles, real = [], production._physical_owner_normal

    def counted(*args, **kwargs):
        singles.append(kwargs['element_id'])
        return real(*args, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(production, '_NATIVE_OWNER_NORMAL', counted)
        patch.setattr(production, '_physical_owner_normal', counted)
        made = production._shell_owner_authority(geometry, mesh)
    assert repr(made) == repr(expected)
    assert set(mesh.elements_of_face[pipe]) <= set(singles)         # a part of a turn has no kept boxes
    assert len(set(singles) & set(mesh.elements_of_face[plate])) < .2 * len(mesh.elements_of_face[plate])
    subset = tuple(mesh.tris)
    assert repr(production._shell_owner_authority(geometry, mesh, _element_ids=subset)) == repr(
        one_by_one(monkeypatch, geometry, mesh, _element_ids=subset))


@pytest.mark.parametrize('fault', ['missing', 'conflict', 'coordinates', 'row', 'node', 'table'])
def test_refusals_by_face_are_those_of_the_single_evaluation(monkeypatch, fault):
    geometry, mesh, plate, pipe = by_face_fixture(orientations={
        'missing': (), 'conflict': (Orientation.FORWARD, Orientation.REVERSED)}.get(fault, (Orientation.FORWARD,)))
    node = mesh.quads[max(mesh.quads)][0]
    if fault == 'coordinates':
        mesh.nodes[node] = np.array([np.nan, 0., 0.])
    elif fault == 'row':
        mesh.nodes[node] = np.array([0., 0.])
    elif fault == 'node':
        del mesh.nodes[node]
    elif fault == 'table':
        mesh.nodes = type('Table', (dict,), {})(mesh.nodes)
        del mesh.nodes[node]
    errors = []
    for route in (production._shell_owner_authority, lambda *args: one_by_one(monkeypatch, *args)):
        with pytest.raises(Exception) as caught:
            route(geometry, mesh)
        errors.append((type(caught.value), str(caught.value), type(caught.value.__cause__), str(caught.value.__cause__)))
    assert errors[0] == errors[1]
    if fault != 'row':
        assert errors[0][0] is production.S3OwnerAuthorityError


def test_ids_of_mixed_integer_types_keep_their_own_normals(monkeypatch):
    geometry, mesh, plate, _ = by_face_fixture()
    quads = [element for element in mesh.elements_of_face[plate] if element in mesh.quads][::9][:3]
    ids = (np.int64(1), np.uint64(2**53), np.uint64(2**53 + 1))
    small = Mesh(nodes=mesh.nodes, quads={new: mesh.quads[old] for new, old in zip(ids, quads)},
                 elements_of_face={plate: list(ids)})
    assert repr(production._shell_owner_authority(geometry, small)[0]) == repr(
        one_by_one(monkeypatch, geometry, small)[0])
    small.nodes = {**mesh.nodes, small.quads[ids[1]][0]: np.array([np.nan, 0., 0.])}
    with pytest.raises(production.S3OwnerAuthorityError, match=f'shell element {2**53} has invalid coordinates'):
        production._shell_owner_authority(geometry, small)


@pytest.mark.skipif(not hasattr(np, 'vecdot'), reason='NumPy 1 keeps the single evaluation')
@pytest.mark.parametrize('reversed', [False, True])
def test_normals_on_a_trimmed_full_turn_cylinder_are_those_of_the_single_evaluation(monkeypatch, reversed):
    import math
    pytest.importorskip('anygeometry.closest_normals')
    from anygeometry.exact_curves import EllipticArc
    tilt, first, last = .7, .3, 1.4
    axis = np.array((math.sin(tilt) * .6, math.sin(tilt) * .8, math.cos(tilt)))
    x = np.cross((0., 1., 0.), axis)
    x /= np.linalg.norm(x)
    y, origin = np.cross(axis, x), np.array((12.3, -4.5, 6.7))

    def world(angle, level, radius=3.):
        return origin + radius * (math.cos(angle) * x + math.sin(angle) * y) + level * axis

    def model():
        geometry, ends = GeometryModel(), []
        for level, slope in ((1., .4), (4., -.3)):
            arc = EllipticArc(tuple(origin + level * axis), tuple(3. * x + slope * axis), tuple(3. * y),
                              first, last - first)
            points = [geometry.add_point(*map(float, arc.evaluate(np.array((t,)))[0])) for t in (0., 1.)]
            ends.append((*points, geometry.add_curve(*points, arc)))
        (a, b, low), (d, c, high) = ends
        seam = (first + last) / 2 - math.pi
        face = geometry.add_face([low, geometry.add_line(b, c), high, geometry.add_line(d, a)], surface=Cylinder(
            tuple(origin), tuple(axis), tuple(math.cos(seam) * x + math.sin(seam) * y), 3., 5.))
        geometry.add_sheet((face,), orientations=(Orientation.REVERSED if reversed else Orientation.FORWARD,))
        return geometry, face
    geometry, face = model()
    nodes = {9 * i + j + 1: world(first + (last - first) * i / 8, 1.5 + 2.2 * j / 8) for i in range(9) for j in range(9)}
    quads, tris = {}, {}
    for i in range(8):
        for j in range(8):
            a = 9 * i + j + 1
            if (i + j) % 3:
                quads[10 * a] = (a, a + 9, a + 10, a + 1)
            else:
                tris[10 * a], tris[10 * a + 1] = (a, a + 9, a + 10), (a, a + 10, a + 1)
    mesh = Mesh(nodes=nodes, quads=quads, tris=tris, elements_of_face={face: [*quads, *tris]})
    ready = production._owner_normals_by_face(
        geometry, mesh, dict.fromkeys(mesh.shells, face), production._face_use_ids(geometry), {}, None)
    assert len(ready) > .9 * len(mesh.shells)
    made = production._shell_owner_authority(geometry, mesh)
    other, _ = model()
    expected = one_by_one(monkeypatch, other, mesh)
    assert repr(made[0]) == repr(expected[0])


def test_a_raised_warning_of_a_later_element_does_not_hide_an_earlier_refusal():
    import warnings
    geometry, mesh, plate, _ = by_face_fixture()
    other = geometry.add_plate(geometry.add_points(((0., 0., -9.), (1., 0., -9.), (1., 1., -9.))))
    first, *rest = sorted(element for element in mesh.elements_of_face[plate])
    mesh.elements_of_face = {other: [first], plate: rest}
    mesh.quads = {k: v for k, v in mesh.quads.items() if k in (first, *rest)}
    mesh.tris = {k: v for k, v in mesh.tris.items() if k in (first, *rest)}
    corners = mesh.corners_of(rest[-1])
    for node, value in zip(corners, (5e-324, 0., 0., 0.)):
        mesh.nodes[node] = np.array([value, 1., 1.])
    with np.errstate(under='warn'), warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(production.S3OwnerAuthorityError, match=f'shell element {first} face {other} lacks'):
            production._shell_owner_authority(geometry, mesh)


def test_quadrilaterals_and_triangles_of_a_face_are_asked_together_in_element_order(monkeypatch):
    closest = pytest.importorskip('anygeometry.closest_normals')
    import anygeometry
    geometry, mesh, plate, _ = by_face_fixture()
    asked = {}

    def seen(model, face, points):
        assert face not in asked
        asked[face] = np.array(points)
        return closest.closest_point_normals(model, face, points)
    monkeypatch.setattr(anygeometry, 'closest_point_normals', seen)
    production._shell_owner_authority(geometry, mesh)
    expected = [np.mean([mesh.nodes[node] for node in mesh.corners_of(element)], axis=0)
                for element in sorted(mesh.elements_of_face[plate])]
    assert asked[plate].tobytes() == np.array(expected).tobytes()


def test_a_later_node_that_is_not_real_does_not_hide_an_earlier_refusal():
    import warnings
    geometry, mesh, plate, pipe = by_face_fixture(orientations=())
    mesh.nodes[mesh.corners_of(max(mesh.elements_of_face[pipe]))[0]] = np.zeros(3, dtype=complex)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(production.S3OwnerAuthorityError, match=f'face {plate} lacks'):
            production._shell_owner_authority(geometry, mesh)


def _mixed_faces():
    geometry = GeometryModel()
    points = geometry.add_points(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.), (2., .5, 0.)))
    quad_face, tri_face = geometry.add_plate(points[:4]), geometry.add_plate((points[1], points[4], points[2]))
    mesh = Mesh(nodes={node: np.array(geometry.vertex_position(node), dtype=float) for node in points},
                quads={10: tuple(points[:4])}, tris={20: (points[1], points[4], points[2])},
                elements_of_face={quad_face: [10], tri_face: [20]})
    return geometry, mesh, quad_face, tri_face


def test_a_surface_class_of_the_caller_is_asked_in_element_order():
    from anygeometry import Plane
    geometry, mesh, quad_face, tri_face = _mixed_faces()

    class Writing(Plane):
        def evaluate(self, *args, **kwargs):
            mesh.nodes[5] = np.array([np.nan, .5, 0.])
            return super().evaluate(*args, **kwargs)
    geometry.set_face_surface(tri_face, Plane((0., 0., 0.), (3., 0., 0.), (0., 3., 0.)))
    geometry.set_face_surface(quad_face, Writing((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    geometry.add_sheet((quad_face,))
    geometry.add_sheet((tri_face,))
    mesh.nodes[5] = np.array([2., .5, 0.])
    assert production._owner_normals_by_face(
        geometry, mesh, {10: quad_face, 20: tri_face}, production._face_use_ids(geometry), {}, None) == {}
    with pytest.raises(production.S3OwnerAuthorityError, match='shell element 20 has invalid coordinates'):
        production._shell_owner_authority(geometry, mesh)


@pytest.mark.skipif(np.finfo(np.longdouble).maxexp <= 1024, reason='long double is double here')
def test_a_later_wide_coordinate_does_not_hide_an_earlier_refusal():
    import warnings
    geometry, mesh, _, tri_face = _mixed_faces()
    geometry.add_sheet((tri_face,))
    mesh.nodes[5] = np.array([np.longdouble(2) ** 1024, .5, 0.])
    with np.errstate(over='warn'), warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(production.S3OwnerAuthorityError, match='shell element 10 face 1 lacks'):
            production._shell_owner_authority(geometry, mesh)


@pytest.mark.parametrize('fault', ['use', 'supplied', 'uses', 'coordinate', 'signalling', 'chart', 'call', 'log', 'far'])
def test_nothing_is_asked_when_an_element_can_be_refused_without_a_question(monkeypatch, fault):
    import warnings
    import anygeometry
    from anygeometry import Plane
    closest = pytest.importorskip('anygeometry.closest_normals')
    geometry, mesh, quad_face, tri_face = _mixed_faces()
    geometry.set_face_surface(tri_face, Plane((0., 0., 0.), (3., 0., 0.), (0., 3., 0.)))
    if fault not in ('use', 'supplied', 'signalling'):
        geometry.add_sheet((quad_face,))
    if fault == 'uses':
        geometry.add_sheet((quad_face,), orientations=(Orientation.REVERSED,))
    geometry.add_sheet((tri_face,))
    if fault == 'chart':
        class Named(Plane):
            pass
        Named.__module__ = None
        geometry.set_face_parameterization(quad_face, Named((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    elif fault == 'coordinate':
        mesh.nodes[1] = np.array([np.inf, 0., 0.])
    elif fault == 'far':
        for node in mesh.quads[10]:
            mesh.nodes[node] = mesh.nodes[node] + (0., 0., 1e155)
        mesh.nodes[5] = np.array([2., .5, 0.])
    elif fault == 'signalling':
        mesh.nodes[5] = np.array([0x7f800001, 0x3f000000, 0], dtype=np.uint32).view(np.float32)
    asked = []

    def seen(model, face, points):
        asked.append(face)
        return closest.closest_point_normals(model, face, points)
    monkeypatch.setattr(anygeometry, 'closest_point_normals', seen)
    supplied = {'_certified_uv': {10: (.5, .5)}} if fault == 'supplied' else {}
    with np.errstate(over=fault if fault in ('call', 'log') else 'warn', invalid='warn'), warnings.catch_warnings():
        warnings.simplefilter('error')
        if fault == 'far':
            with pytest.raises(RuntimeWarning, match='overflow'):
                production._shell_owner_authority(geometry, mesh)
        elif fault in ('chart', 'call', 'log'):
            production._shell_owner_authority(geometry, mesh)
        else:
            with pytest.raises(production.S3OwnerAuthorityError, match='shell element 10 .*(lacks|invalid|conflicting)'):
                production._shell_owner_authority(geometry, mesh, **supplied)
    assert not asked


@pytest.mark.parametrize('subset', [False, True])
@pytest.mark.parametrize('flip', [False, True])
def test_ids_that_tie_are_asked_in_the_order_of_the_single_evaluations(monkeypatch, subset, flip):
    import anygeometry
    closest = pytest.importorskip('anygeometry.closest_normals')
    geometry, mesh, plate, _ = by_face_fixture()
    rows = [mesh.quads[element] for element in mesh.elements_of_face[plate] if element in mesh.quads][::9][:2]
    ids = [np.uint64(2**53 + 1), np.int64(2**53)][::-1 if flip else 1]
    small = Mesh(nodes=mesh.nodes, quads=dict(zip(ids, rows)), elements_of_face={plate: list(ids)})
    asked = []

    def seen(model, face, points):
        asked.append(np.array(points))
        return closest.closest_point_normals(model, face, points)
    monkeypatch.setattr(anygeometry, 'closest_point_normals', seen)
    production._shell_owner_authority(geometry, small, **({'_element_ids': ids} if subset else {}))
    expected = [np.mean([mesh.nodes[node] for node in small.quads[element]], axis=0) for element in sorted(small.shells)]
    assert len(asked) == 1 and asked[0].tobytes() == np.array(expected).tobytes()
