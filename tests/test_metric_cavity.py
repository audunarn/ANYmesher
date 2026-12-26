"""Insertion in the true shape on charts that are stretched against space."""
import numpy as np
import pytest

from anymesher.errors import MeshError
from anymesher.native_v2 import (MutableT3Topology, _canonical_triangle, _circumcentre,
                                 _GeometryLimited)
from anymesher._metric_cavity import metric_circumcentre, metric_insertion, metric_stretch
from anymesher.triangulation import orient2d


def _grid(nx=7, ny=7, seed=3):
    """Jittered grid; its diagonals are neither chart nor metric Delaunay."""
    rng = np.random.default_rng(seed)
    points = np.asarray([(i, j) for j in range(ny) for i in range(nx)], dtype=float)
    inner = (points[:, 0] > 0) & (points[:, 0] < nx-1) & (points[:, 1] > 0) & (points[:, 1] < ny-1)
    points[inner] += rng.uniform(-.2, .2, (int(inner.sum()), 2))
    cells = []
    for j in range(ny-1):
        for i in range(nx-1):
            a, b, c, d = j*nx+i, j*nx+i+1, (j+1)*nx+i+1, (j+1)*nx+i
            cells += [(a, b, c), (a, c, d)] if rng.random() < .5 else [(a, b, d), (b, c, d)]
    cells = np.asarray([_canonical_triangle(cell, points) for cell in cells], dtype=np.int64)
    rim = [(i, i+1) for i in range(nx-1)] + [((ny-1)*nx+i, (ny-1)*nx+i+1) for i in range(nx-1)]
    rim += [(j*nx, (j+1)*nx) for j in range(ny-1)] + [(j*nx+nx-1, (j+1)*nx+nx-1) for j in range(ny-1)]
    return points, cells[np.lexsort(cells.T[::-1])], rim


def _area(points, cells):
    return sum(orient2d(*points[cell]) for cell in cells)/2


def _tensor(ratio, angle):
    c, s = np.cos(angle), np.sin(angle)
    turn = np.asarray(((c, -s), (s, c)))
    return turn @ np.diag((ratio**2, 1.)) @ turn.T


@pytest.mark.parametrize('ratio,angle', [(1.3, 0.), (2.7, 0.), (2.7, .7), (20., 1.1), (200., .3)])
def test_every_insertion_keeps_a_valid_covering_triangulation(ratio, angle):
    points, cells, rim = _grid()
    topology = MutableT3Topology(points, cells, rim)
    rng, tensor, done = np.random.default_rng(11), _tensor(ratio, angle), 0
    for candidate in rng.uniform(.05, 5.95, (60, 2)):
        before = topology._triangles.copy()
        try:
            topology.insert_point(candidate, _near_duplicate_metric=tensor, _cavity_metric=tensor)
        except _GeometryLimited:
            assert np.array_equal(topology._triangles, before)
            continue
        done += 1
        made = topology._triangles
        assert all(orient2d(*topology._points[cell]) > 0 for cell in made)
        assert _area(topology._points, made) == pytest.approx(36., rel=1e-12)
        assert set(np.unique(made)) == set(range(len(topology._points)))  # no vertex is swallowed
    topology.validate()
    assert done >= 50


def test_cavity_is_that_of_the_unstretched_picture():
    # Delaunay in space, seen in a chart squeezed 3:1. The new insertion must
    # pick the cells that the ordinary insertion picks in space.
    from anymesher.triangulation import triangulate_polygon
    ring = np.asarray([(x, 0.) for x in range(9)]+[(8., y) for y in range(1, 6)]
                      + [(float(x), 5.) for x in range(7, -1, -1)]+[(0., float(y)) for y in range(4, 0, -1)])
    flat = triangulate_polygon(ring, backend='python')
    squeeze = np.asarray((1/4., 1.))   # a power of two: the same float corners
    space = MutableT3Topology(flat.points, flat.triangles, flat.segments)
    chart = MutableT3Topology(flat.points*squeeze, flat.triangles, flat.segments)
    tensor = np.diag((16., 1.))
    for candidate in np.random.default_rng(5).uniform((.3, .3), (7.7, 4.7), (40, 2)):
        space.insert_point(candidate)
        chart.insert_point(candidate*squeeze, _cavity_metric=tensor)
        assert np.array_equal(space._triangles, chart._triangles)
        assert np.array_equal(space.triangle_owners, chart.triangle_owners)


def test_constraints_and_outside_points_are_refused_without_change():
    points, cells, rim = _grid()
    topology = MutableT3Topology(points, cells, rim)
    before, tensor = topology._triangles.copy(), np.diag((9., 1.))
    for candidate in ((-1., 3.), (3., 0.), (2.5, 0.), tuple(points[10])):
        with pytest.raises(_GeometryLimited):
            topology.insert_point(candidate, _cavity_metric=tensor)
    assert np.array_equal(topology._triangles, before) and len(topology._points) == len(points)


def test_a_constraint_inside_the_ellipse_is_never_removed():
    points, cells, rim = _grid()
    inner = next(tuple(sorted((int(a), int(b)))) for a, b, _ in cells
                 if tuple(sorted((int(a), int(b)))) not in {tuple(sorted(e)) for e in rim})
    topology = MutableT3Topology(points, cells, rim+[inner])
    middle = points[list(inner)].mean(axis=0)
    for shift in ((.05, .11), (-.05, -.11), (.13, -.04)):
        topology.insert_point(middle+shift, _cavity_metric=np.diag((400., 1.)))
    topology.validate()


def test_a_point_on_an_inner_edge_replaces_both_sides():
    points, cells, rim = _grid()
    points = np.round(points)
    cells = np.asarray([_canonical_triangle(cell, points) for cell in cells], dtype=np.int64)
    topology = MutableT3Topology(points, cells, rim)
    report = topology.insert_point((2.5, 3.), _cavity_metric=np.diag((4., 1.)))
    assert report['removed_triangles'] >= 2
    topology.validate()


def test_cancellation_leaves_the_triangulation_unchanged():
    points, cells, rim = _grid()
    phases = []
    MutableT3Topology(points, cells, rim).insert_point(
        (2.4, 2.3), _cavity_metric=np.diag((4., 1.)), cancellation_check=phases.append)
    for number in range(len(phases)):
        topology, count = MutableT3Topology(points, cells, rim), 0

        def check(_phase):
            nonlocal count
            count += 1
            if count > number:
                raise KeyboardInterrupt
        with pytest.raises(KeyboardInterrupt):
            topology.insert_point((2.4, 2.3), _cavity_metric=np.diag((4., 1.)), cancellation_check=check)
        assert len(topology._points) == len(points)
        assert np.array_equal(topology._triangles, MutableT3Topology(points, cells, rim)._triangles)


def test_circumcentre_and_stretch():
    corners = np.asarray(((0., 0.), (1., .1), (.3, .8)))
    tensor = _tensor(2.5, .4)
    centre = metric_circumcentre(corners, tensor, _circumcentre)
    lengths = [np.sqrt((centre-p) @ tensor @ (centre-p)) for p in corners]
    assert np.ptp(lengths) < 1e-12
    assert metric_stretch(tensor) == pytest.approx(2.5)
    assert metric_stretch(np.eye(2)*7.) == 1.
    with pytest.raises(MeshError):
        metric_stretch(np.asarray(((1., 2.), (2., 1.))))


def _flared_panel():
    """12 x 6 m cubic NURBS panel; its clamped ends stretch the chart up to 2.7 to 1."""
    from anygeometry import GeometryModel
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve, NurbsSurface

    def y(u, v):
        return 1.2*(1.8*(1-u)**2+.9*v*v*(.3+u))
    controls = tuple(tuple((2.*i, y(i/6, j/4), 1.5*j) for j in range(5)) for i in range(7))
    surface = NurbsSurface(3, 3, (0.,)*4+(.25, .5, .75)+(1.,)*4, (0.,)*4+(.5,)+(1.,)*4, controls)
    corners = ((0., 0.), (1., 0.), (1., 1.), (0., 1.))
    curves = [CurveOnSurface(surface, NurbsCurve(1, (0., 0., 1., 1.), (corners[i], corners[(i+1) % 4])))
              for i in range(4)]
    geometry = GeometryModel()
    nodes = [geometry.add_point(*curve.exact_point(0)) for curve in curves]
    edges = [geometry.add_curve(nodes[i], nodes[(i+1) % 4], curve) for i, curve in enumerate(curves)]
    geometry.add_face(edges, surface=surface)
    return geometry, surface


def test_refinement_of_a_stretched_nurbs_panel_ends(monkeypatch):
    # Before: one spot near the end took every point, down to 1 mm triangles,
    # until the limit of 10,000 insertions. The size field asks for about 150.
    from anymesher import generate_hybrid_mesh_result
    geometry, surface = _flared_panel()
    insert, made = MutableT3Topology.insert_point, []

    class Stop(BaseException):
        pass

    def counted(self, *args, **kwargs):
        made.append(insert(self, *args, **kwargs))
        if len(made) > 600:
            raise AssertionError('runaway refinement')
        return made[-1]

    def finished(self, *_args, **_kwargs):
        raise Stop(self._points, self._triangles)
    monkeypatch.setattr(MutableT3Topology, 'insert_point', counted)
    monkeypatch.setattr(MutableT3Topology, 'canonical_export', finished)
    with pytest.raises(Stop) as stop:
        generate_hybrid_mesh_result(
            geometry, target_size=3., geometry_approximation_error=.3, structural_preparation=False,
            certification_mode='none', element_policy='triangle-only')
    points, cells = stop.value.args
    chart = points/np.asarray((8., 4.))
    space = np.asarray([surface.evaluate(*uv) for uv in chart])
    sides = np.linalg.norm(space[np.roll(cells, -1, axis=1)]-space[cells], axis=2)
    angles = [np.degrees(np.arccos((sides[:, i]**2+sides[:, i-1]**2-sides[:, i-2]**2)
                                   / (2*sides[:, i]*sides[:, i-1]))) for i in range(3)]
    assert 100 < len(points) < 400
    assert np.min(angles) > 20.
    assert sides.min() > .1
