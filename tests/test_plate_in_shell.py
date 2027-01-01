"""A flat plate that ends inside a NURBS shell: one common error, checked faces and elements, and boundary balancing."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from anygeometry import GeometryModel
from anymesher import _material_region_binding as material
from anymesher import _section_joints as joints
from anymesher.approximation_policy import resolve_geometry_approximation, validate_geometry_approximation_binding
from anymesher.errors import MeshError


# ---------------------------------------------------------------- elements meet in common nodes only


def mesh(nodes, *elements):
    return NS(nodes={k: np.array(v, dtype=float) for k, v in nodes.items()},
              tris={i: v for i, v in enumerate(elements, 1) if len(v) == 3},
              quads={i: v for i, v in enumerate(elements, 1) if len(v) == 4})


FLOOR = {1: (0, 0, 0), 2: (1, 0, 0), 3: (1, 1, 0), 4: (0, 1, 0), 5: (2, 0, 0), 6: (2, 1, 0)}


@pytest.mark.parametrize('name, more, elements, good', (
    ('neighbours', {}, ((1, 2, 3, 4), (2, 5, 6, 3)), True),
    ('a wall on the common edge', {7: (1, 0, 1), 8: (1, 1, 1)}, ((1, 2, 3, 4), (2, 5, 6, 3), (2, 3, 8, 7)), True),
    ('a wall below and above', {7: (1, 0, 1), 8: (1, 1, 1), 9: (1, 0, -1), 10: (1, 1, -1)},
     ((1, 2, 3, 4), (2, 5, 6, 3), (2, 3, 8, 7), (2, 9, 10, 3)), True),
    ('a wall leaning by 1e-6', {7: (2, 0, 1e-6), 8: (2, 1, 1e-6)}, ((1, 2, 3, 4), (2, 5, 6, 3), (2, 3, 8, 7)), True),
    ('a wall lying on the floor', {7: (2, 0, 0), 8: (2, 1, 0)}, ((2, 5, 6, 3), (2, 3, 8, 7)), False),
    ('one common corner', {7: (3, 1, 0), 8: (3, 2, 0), 9: (2, 2, 0)}, ((2, 5, 6, 3), (6, 7, 8, 9)), True),
    ('one common corner, through', {7: (1.2, .2, -1), 8: (1.2, .2, 1)}, ((2, 5, 6, 3), (6, 7, 8)), False),
    ('equal places, other nodes', {7: (1, 0, 0), 8: (1, 1, 0)}, ((1, 2, 3, 4), (7, 5, 6, 8)), False),
    ('through each other', {7: (.5, .5, -1), 8: (.5, .5, 1), 9: (.5, 2, 0)}, ((1, 2, 3, 4), (7, 8, 9)), False),
    ('boxes meet, elements do not', {7: (.9, 1.2, 0), 8: (1.2, .9, 0), 9: (1.2, 1.2, 0)}, ((1, 2, 3, 4), (7, 8, 9)), True),
    ('skew and close', {7: (.2, .5, 1e-9), 8: (.8, .5, 1e-9), 9: (.5, .5, 1)}, ((1, 2, 3, 4), (7, 8, 9)), True),
    ('along the diagonal of a folded element', {1: (0, 0, 1), 3: (1, 1, 1), 7: (0, 0, 2)}, ((1, 2, 3, 4), (1, 3, 7)), False),
    ('three common corners', {}, ((1, 2, 3, 4), (1, 2, 3)), False),
    ('a warped element with a wall', {3: (1, 1, .3), 7: (1, 0, 1), 8: (1, 1, 1.3)}, ((1, 2, 3, 4), (2, 5, 6, 3), (2, 3, 8, 7)), True),
))
def test_elements_meet_in_their_common_nodes_only(name, more, elements, good):
    for shift in (0., 1e4):
        spots = {k: tuple(x+shift for x in p) for k, p in {**FLOOR, **more}.items()}
        for turned in (elements, elements[::-1], tuple(e[1:]+e[:1] for e in elements), tuple(e[::-1] for e in elements)):
            if good:
                joints.require_elements_apart(mesh(spots, *turned))
            else:
                with pytest.raises(MeshError, match='common nodes only'):
                    joints.require_elements_apart(mesh(spots, *turned))


def test_quadratic_and_collapsed_elements_are_refused():
    for row in ((1, 2, 3, 4, 5, 6), (1, 2, 2)):
        with pytest.raises(MeshError, match='linear elements'):
            joints.require_elements_apart(NS(nodes=FLOOR, tris={1: row, 2: (1, 2, 3)}, quads={}))


def test_no_pair_of_meeting_boxes_is_missed():
    rng = np.random.default_rng(5)
    low = rng.random((300, 3))
    high = low+.2*rng.random((300, 3))
    want = {(i, j) for i in range(300) for j in range(i) if np.all((low[i] <= high[j]) & (low[j] <= high[i]))}
    got = [tuple(sorted((int(a), int(b)), reverse=True)) for one, two in joints._near(low, high) for a, b in zip(one, two)]
    assert len(got) == len(set(got)) and set(got) == want


# ---------------------------------------------------------------- one common error for a plate-to-shell joint


def shell_and_plate(*more):
    """A curved patch of about 3 x 1.5 m and a plate that ends inside it, joined; ``more``: flat faces beside them."""
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface
    from anygeometry import ConnectionIntent, IntersectionBatchPolicy, apply_intersections, plan_intersections
    knots, a, b = (0.,)*3+(1.,)*3, (5.4, 0., 0.), (0., 0., 1.5)
    support = NurbsSurface(2, 2, knots, knots, tuple(
        tuple((1.5*i, .25*(a[i]+b[j]), .75*j) for j in range(3)) for i in range(3)))
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    curves = [CurveOnSurface(support, NurbsCurve(1, (0., 0., 1., 1.), (corners[i], corners[(i+1) % 4]))) for i in range(4)]
    model = GeometryModel()
    points = [model.add_point(*curve.exact_point(0)) for curve in curves]
    model.add_face([model.add_curve(points[i], points[(i+1) % 4], curve) for i, curve in enumerate(curves)], surface=support)
    for corners in (((1.625, -.25, .125), (1.625, 2.25, .125), (1.625, 2.25, 1.375), (1.625, -.25, 1.375)), *more):
        model.add_plate([model.add_point(*p) for p in corners])
    policy = IntersectionBatchPolicy(ConnectionIntent.CONNECT)
    apply_intersections(model, plan_intersections(model, tuple(model.handle('face', f) for f in model.faces), policy=policy),
                        policy=policy)
    return model


@pytest.fixture(scope='module')
def cut():
    return shell_and_plate()


def test_the_default_policy_uses_one_common_error_and_says_so(cut):
    from anymesher.regional_source_numbering import _approximation_report
    faces = tuple(sorted(cut.faces))
    result = resolve_geometry_approximation(cut, faces)
    assert result.adaptation == 'scale' and result._field is None and len(result.section_joint_edges) >= 1
    assert result.effective_error == .001*result.reference_scale
    validate_geometry_approximation_binding(cut, result)
    report = result.to_dict()
    assert report['section_joints'] == {'method': 'common_error', 'edges': list(result.section_joint_edges)}
    report['section_joints'].update(unjoined_face_pairs=2, element_pairs=7)
    assert _approximation_report(report) == report
    with pytest.raises(MeshError):
        _approximation_report({**report, 'section_joints': {**report['section_joints'], 'nodes': [1]}})


def test_an_explicit_policy_or_error_is_not_replaced(cut):
    from anymesher import GeometryApproximationPolicy
    faces = tuple(sorted(cut.faces))
    asked = resolve_geometry_approximation(cut, faces, policy=GeometryApproximationPolicy(adaptation='scale'))
    fixed = resolve_geometry_approximation(cut, faces, geometry_approximation_error=.01)
    assert not asked.section_joint_edges and not fixed.section_joint_edges
    assert 'section_joints' not in asked.to_dict() and 'section_joints' not in fixed.to_dict()


def test_a_selection_without_a_joint_keeps_the_local_field(cut):
    from anygeometry.nurbs import NurbsSurface
    shells = [f for f, face in cut.faces.items() if type(face.surface) is NurbsSurface]
    flat = [f for f in cut.faces if f not in shells]
    edges = joints.section_joint_edges(cut, tuple(cut.faces))
    assert edges and all(len(cut.faces_using_edge(edge)) == 4 for edge in edges)
    assert not joints.section_joint_edges(cut, shells) and not joints.section_joint_edges(cut, flat)


def unjoined(model, resolution, faces=None):
    from anymesher.approximation_policy import _unjoined_faces_apart
    return _unjoined_faces_apart(model, resolution.clearance_face_ids if faces is None else faces, resolution, None)


@pytest.mark.parametrize('gap, good', ((.02, True), (.001, False), (0., False)))
def test_a_face_without_a_common_edge_must_be_further_away_than_twice_the_error(gap, good):
    """The error is 1.5 to 3 mm here; the plate beside the end of the first one is joined to nothing."""
    x = 1.625+gap
    if gap:
        model = shell_and_plate(((x, 2., .25), (x, 2.2, .25), (x, 2.2, .5), (x, 2., .5)))
    else:                                                                       # one common corner, no common edge
        model = shell_and_plate()
        corner = next(v for v in model.vertices if tuple(model.vertex_position(v)) == (1.625, 2.25, 1.375))
        model.add_plate((corner, *model.add_points(((1.625, 2.5, 1.375), (1.875, 2.5, 1.375), (1.875, 2.25, 1.375)))))
    faces = tuple(sorted(model.faces))
    if good:
        assert unjoined(model, resolve_geometry_approximation(model, faces)) >= 4
    else:
        with pytest.raises(MeshError, match='no common edge and are not proved farther apart than twice the approximation error'):
            resolve_geometry_approximation(model, faces)


def test_faces_around_the_meshed_ones_are_kept_clear_of_too(cut):
    model = shell_and_plate(((4., 0., 0.), (4., 1., 0.), (4., 1., 1.), (4., 0., 1.)))
    faces = tuple(sorted(model.faces))
    alone = next(f for f in faces if not any(len(model.faces_using_edge(use.edge)) > 1 for use in model.faces[f].loop))
    rest = tuple(f for f in faces if f != alone)
    pairs = [unjoined(model, resolve_geometry_approximation(model, rest, clearance_faces=c), rest) for c in (rest, faces)]
    assert pairs[1] == pairs[0]+len(rest)
    joint = joints.section_joint_edges(model, faces)[0]
    two = tuple(sorted((next(f for f in rest if type(model.faces[f].surface).__name__ == name and f in model.faces_using_edge(joint))
                        for name in ('Plane', 'NurbsSurface'))))
    with pytest.raises(MeshError, match='must be meshed together'):
        resolve_geometry_approximation(model, two, clearance_faces=faces)


def test_each_face_adds_the_residual_for_its_own_size():
    from anygeometry import TolerancePolicy
    base = GeometryModel()
    policy = TolerancePolicy(**{**{k: getattr(base.tolerance, k) for k in base.tolerance.__dataclass_fields__}, 'relative_length': 1e-6})
    for gap, good in ((.2+1.5e-4, True), (.2+5e-5, False)):                     # the long face alone: 2 x 2.0e-5 m, both ways
        model = GeometryModel(tolerance=policy)
        small = model.add_plate(model.add_points(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.))))
        long = model.add_plate(model.add_points(((0., 0., gap), (40., 0., gap), (40., 1., gap), (0., 1., gap))))
        for faces in ((small, long), (long, small)):
            if good:
                assert joints.require_unjoined_faces_apart(model, faces[:1], .1, around=faces) == 1
            else:
                with pytest.raises(MeshError, match='not proved farther apart'):
                    joints.require_unjoined_faces_apart(model, faces[:1], .1, around=faces)


def test_products_that_vanish_prove_nothing():
    flat = mesh({1: (0, 0, 0), 2: (1e-162, 2e-162, 0), 3: (1e40, 2.05e40, 0), 4: (-1e40, -1.95e40, 0)}, (1, 2, 3), (1, 2, 4))
    with pytest.raises(MeshError, match='common nodes only'):
        joints.require_elements_apart(flat)


def meshed_with(model, resolution, source, faces=None, during=lambda: None):
    """The report of a mesh that comes from elsewhere, for faces of ``model`` and a live resolution."""
    from anymesher import approximation_policy as policy
    result = NS(mesh=mesh(FLOOR, (1, 2, 3, 4), (2, 5, 6, 3)))
    result.mesh.hybrid_diagnostics = {}
    policy._resolve_public_approximation(lambda geometry, **options: during() or result)(model, face_ids=faces,
        geometry_approximation_error=resolution.effective_error, geometry_approximation_resolution=resolution,
        geometry_approximation_source=source)
    return result.mesh.hybrid_diagnostics['geometry_approximation']['section_joints']


def test_a_live_resolution_is_proved_for_the_faces_that_are_meshed():
    model = shell_and_plate(((1.6265, 2., .25), (1.6265, 2.2, .25), (1.6265, 2.2, .5), (1.6265, 2., .5)))     # too near
    faces = tuple(sorted(model.faces))
    fewer = resolve_geometry_approximation(model, faces[:-1])
    with pytest.raises(MeshError, match='not proved farther apart'):            # more faces than it was made for
        meshed_with(model, fewer, model)
    far = shell_and_plate(((4., 0., 0.), (4., 1., 0.), (4., 1., 1.), (4., 0., 1.)))
    whole = resolve_geometry_approximation(far, tuple(sorted(far.faces)))       # a plate that gives no scale belongs to it
    assert meshed_with(far, whole, far)['unjoined_face_pairs'] == unjoined(far, whole) > 0
    assert set(whole.face_ids) < set(whole.clearance_face_ids)
    with pytest.raises(MeshError, match='not proved farther apart'):            # another model with the same face numbers
        meshed_with(model, whole, far)
    small = GeometryModel()
    small.add_plate(small.add_points(((0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.))))
    with pytest.raises(MeshError, match='missing from the meshed model'):
        meshed_with(small, whole, far)


def test_the_meshed_model_must_not_change_after_the_proof():
    from anygeometry import clone_prepared_geometry
    from anygeometry.errors import GeometryError
    source = shell_and_plate()
    resolution = resolve_geometry_approximation(source, tuple(sorted(source.faces)))
    copy = clone_prepared_geometry(source)
    assert meshed_with(copy, resolution, source)['unjoined_face_pairs'] == unjoined(source, resolution)
    near = lambda: copy.add_plate(copy.add_points(((1.626, 2., .25), (1.626, 2.2, .25), (1.626, 2.2, .5), (1.626, 2., .5)))) and None
    with pytest.raises(GeometryError):
        meshed_with(copy, resolution, source, during=near)


def test_the_distance_proof_of_one_pair_can_be_cancelled(monkeypatch):
    from anygeometry import _whole_face_reach as reach
    asked = []

    def endless(first, second, distance, poll=lambda: None):
        for _ in range(100):
            poll()
        raise AssertionError('not cancelled')
    monkeypatch.setattr(reach, 'apart', endless)
    far = shell_and_plate(((4., 0., 0.), (4., 1., 0.), (4., 1., 1.), (4., 0., 1.)))
    with pytest.raises(MeshError, match='cancelled'):
        joints.require_unjoined_faces_apart(far, tuple(sorted(far.faces)), .001, lambda message: asked.append(message) or len(asked) > 5)


def test_a_mesh_from_two_routes_keeps_the_record_of_the_second_limit():
    from anymesher.hybrid import _merge_quad_first_and_legacy
    from quad_first.test_q_beam_station_merge import _inputs
    geometry, face, _edge, shell, other = _inputs()
    record = {'requested': 1.5, 'used': 2., 'reason': 'test'}
    for expected in (None, record):
        if expected:
            other.mesh.hybrid_diagnostics['boundary_station_gradation'] = dict(record)
        merged = _merge_quad_first_and_legacy(geometry, quad_faces=frozenset((face,)), legacy_faces=frozenset(),
                                              quad_result=shell, legacy_result=other).mesh
        assert merged.hybrid_diagnostics.get('boundary_station_gradation') == expected


def test_a_source_changed_by_the_element_check_is_noticed(cut, monkeypatch):
    from anymesher import approximation_policy as policy
    model = shell_and_plate()
    result = NS(mesh=mesh(FLOOR, (1, 2, 3, 4), (2, 5, 6, 3)))
    result.mesh.hybrid_diagnostics = {}

    def check(message, *_more):
        if 'element clearance' in str(message):
            model.add_point(9., 9., 9.)
    from anygeometry.errors import GeometryError
    with pytest.raises((MeshError, GeometryError)):
        policy._resolve_public_approximation(lambda geometry, **options: result)(model, cancellation_check=check)


def test_a_mesh_with_such_a_joint_is_not_replaced_in_part():
    from anymesher.regional_update import RegionalQualityLimits, assemble_regional_replacement
    from anymesher.mesh import Mesh
    checked, plain = Mesh(), Mesh()
    checked.hybrid_diagnostics = {'geometry_approximation': {'section_joints': {'method': 'common_error'}}}
    for pair in ((checked, plain), (plain, checked)):
        with pytest.raises(MeshError, match='cannot be replaced in part'):
            assemble_regional_replacement(*pair, quality=RegionalQualityLimits(), node_ids={}, element_ids={}, affected_element_ids=())


def test_a_mesh_that_crosses_away_from_the_joint_is_refused(cut):
    from anymesher.approximation_policy import _record_approximation
    resolution = resolve_geometry_approximation(cut, tuple(sorted(cut.faces)))
    walls = {**FLOOR, 7: (1, 0, 1), 8: (1, 1, 1)}
    result = NS(mesh=mesh(walls, (1, 2, 3, 4), (2, 5, 6, 3), (2, 3, 8, 7)))
    result.mesh.hybrid_diagnostics = {}
    _record_approximation(result, resolution, 2, None)
    assert result.mesh.hybrid_diagnostics['geometry_approximation']['section_joints']['element_pairs'] == 3
    result.mesh.nodes[7] = np.array((1.5, .5, -1.))
    result.mesh.hybrid_diagnostics = {}
    with pytest.raises(MeshError, match='common nodes only'):
        _record_approximation(result, resolution, 2, None)
    assert not result.mesh.hybrid_diagnostics


# ---------------------------------------------------------------- the halving of long boundary pieces


class Straight:
    """A stand-in for a material region: straight edges of given lengths, whose stations are taken as they come."""
    representative, requires_curvilinear = 1, True

    def __init__(self, lengths):
        self.lengths, self.rounds = lengths, 0
        self.region = NS(boundaries=(tuple(NS(source_edge=edge) for edge in lengths),))

    def _uses_pair_boundary_sampling(self):
        return False

    def prepare_curvilinear_seed(self, parameters, cancellation_check=None, *, refine=True):
        self.rounds += refine
        return {edge: {float(t): (self.lengths[edge]*float(t), 0., 0.) for t in row} for edge, row in parameters.items()}

    def validate(self, _mesh):
        pass


def union(lengths, function, monkeypatch, **options):
    from anymesher import hybrid
    monkeypatch.setattr(hybrid, '_station_parameters', lambda *_a: (0., 1.))
    ring = NS(edges={edge: NS(start=edge, end=edge % len(lengths)+1) for edge in lengths})
    binding = Straight(lengths)
    return function(ring, (binding,), dict.fromkeys(lengths, 1), None, None, **options), binding


ENDLESS = {1: 1.17, 2: 1.4, 3: 1.86}


def test_halving_with_one_and_a_half_can_go_on_without_end_and_two_is_used_then(monkeypatch):
    with pytest.raises(MeshError, match='balancing qualification depth exhausted'):
        union(ENDLESS, material._prepare_curvilinear_station_union, monkeypatch, maximum_gradation=1.5)
    report = {}
    stations, binding = union(ENDLESS, material._balanced_station_union, monkeypatch, report=report)
    assert report == {'requested': 1.5, 'used': 2., 'reason': 'balancing with the requested gradation did not settle'}
    assert stations == union(ENDLESS, material._prepare_curvilinear_station_union, monkeypatch, maximum_gradation=2.)[0]


def test_what_settles_with_one_and_a_half_is_unchanged_and_not_recorded(monkeypatch):
    for lengths in ({1: 1., 2: 1.4, 3: 1.2}, {1: 1., 2: 4., 3: 4.}, {1: 1., 2: 1.9, 3: 1.8, 4: 7.}):
        report = {}
        stations, _binding = union(lengths, material._balanced_station_union, monkeypatch, report=report)
        assert not report
        assert stations == union(lengths, material._prepare_curvilinear_station_union, monkeypatch, maximum_gradation=1.5)[0]


def test_two_is_used_also_when_the_halving_uses_up_the_allowed_work(monkeypatch):
    from anygeometry.plane_nurbs import PlaneNurbsNotCertified
    real, limits = Straight.prepare_curvilinear_seed, []

    def sample(self, parameters, cancellation_check=None, *, refine=True):
        if sum(map(len, parameters.values())) > limits[0]:
            raise PlaneNurbsNotCertified('qualification budget exhausted')
        return real(self, parameters, cancellation_check, refine=refine)
    settled = union(ENDLESS, material._prepare_curvilinear_station_union, monkeypatch, maximum_gradation=2.)[0]
    monkeypatch.setattr(Straight, 'prepare_curvilinear_seed', sample)
    limits[:] = [sum(map(len, settled.values()))]
    report = {}
    assert union(ENDLESS, material._balanced_station_union, monkeypatch, report=report)[0] == settled and report['used'] == 2.
    refused = []

    def once(self, parameters, cancellation_check=None, *, refine=True):        # refused where all stations are read again
        if not refine and not refused and sum(map(len, parameters.values())) > 6:
            refused.append(1)
            raise PlaneNurbsNotCertified('qualification budget exhausted')
        return real(self, parameters, cancellation_check, refine=refine)
    with monkeypatch.context() as patch:
        patch.setattr(Straight, 'prepare_curvilinear_seed', once)
        report = {}
        assert union(ENDLESS, material._balanced_station_union, monkeypatch, report=report)[0] == settled and report['used'] == 2.
    for limit in (limits[0]-1, 5):                                              # too little for both, and for the first stations
        limits[:], report = [limit], {}
        with pytest.raises(PlaneNurbsNotCertified, match='budget exhausted'):
            union(ENDLESS, material._balanced_station_union, monkeypatch, report=report)
        assert not report


def test_the_refusal_stays_and_costs_at_most_half_as_many_rounds_again(monkeypatch):
    real = material._station_balance_splits                                     # here 2 does not settle either
    before = []
    monkeypatch.setattr(material, '_station_balance_splits', lambda *a: before.append(1) or real(a[0], a[1], 1.5))
    with pytest.raises(MeshError):
        union(ENDLESS, material._prepare_curvilinear_station_union, monkeypatch, maximum_gradation=1.5)
    first = len(before)
    del before[:]
    with pytest.raises(MeshError):
        union(ENDLESS, material._balanced_station_union, monkeypatch, report={})
    assert len(before) <= first*1.5+1


def test_another_refusal_is_not_repeated(monkeypatch):
    calls = []

    def refuse(*_a, **_k):
        calls.append(1)
        raise MeshError('something else')
    monkeypatch.setattr(material, '_prepare_curvilinear_station_union', refuse)
    with pytest.raises(MeshError, match='something else'):
        material._balanced_station_union(report={})
    assert calls == [1]
