"""Only one connected, straight-sided planar fan can share a retry pitch."""
import pytest
from anygeometry import GeometryModel, Plane, to_dict

from anymesher.errors import MeshError
from anymesher.quad.domain import PlanarQuadDomain
from anymesher.quad.opening_sizes import plan_opening_sizes, skew_junction
from anymesher.refinement import SizeField


def _fan(count=4, *, skew=.2, detached=False):
    g = GeometryModel()
    a, b = g.add_points([(0., 0., 0.), (2., 0., 0.)])
    spine = g.add_line(a, b)
    for y, z in [(1, 0), (0, 1), (-1, 0), (0, -1)][:count]:
        c, d = g.add_points([(2.+skew, y, z), (0., y, z)])
        g.add_face((spine, *g.add_polyline((b, c, d, a))),
                   surface=Plane((0., 0., 0.), (2., 0., 0.), (0., y, z)))
    if detached:
        g.add_plate(g.add_points([(4, 0, 0), (5, 0, 0), (5, 1, 0), (4, 1, 0)]))
    return g, tuple(PlanarQuadDomain.from_geometry(g, f) for f in g.faces)


@pytest.mark.parametrize("count,expected", [(2, None), (3, "branch"), (4, "crossing")])
def test_shared_edge_ownership(count, expected):
    g, domains = _fan(count)
    assert skew_junction(g, domains[::-1], None) == expected
    assert skew_junction(g, domains[:-1], None) is None


def test_ordinary_and_unrelated_faces_decline():
    for g, domains in (_fan(skew=0.), _fan(detached=True)):
        assert skew_junction(g, domains, None) is None


def test_crossing_pitch_is_bounded_and_detached():
    g, domains = _fan()
    before = to_dict(g)
    field = SizeField(g, .25)
    refined, plan = plan_opening_sizes(g, domains, field, None, None, crossing=True)
    assert plan == dict.fromkeys(g.faces, .2)
    assert all(refined.face_target(f) == .2 and field.face_target(f) == .25 for f in g.faces)
    tiny = SizeField(g, 1.e-6)
    assert plan_opening_sizes(g, domains, tiny, None, None, crossing=True) == (tiny, {})
    with pytest.raises(MeshError, match="cancelled"):
        skew_junction(g, domains, lambda stage: True)
    with pytest.raises(MeshError, match="cancelled"):
        plan_opening_sizes(g, domains, field, None, lambda stage: True, crossing=True)
    assert to_dict(g) == before
