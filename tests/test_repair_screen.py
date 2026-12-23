"""The whole-face screen in front of the quad-first repair changes no result: it only skips work that has no effect."""
import contextvars
import math
import random
from types import SimpleNamespace

import numpy as np
import pytest
from anygeometry import GeometryError, GeometryModel
from anygeometry.entities import OrientedEdge
from anygeometry.surfaces import Cylinder

from anymesher import _repair_screen, hybrid
from anymesher._cylindrical_patch import prepare_cylindrical_patch
from anymesher.charts import FaceChart
from anymesher.mesh import Mesh
from anymesher.quad.domain import CylindricalQuadDomain, PlanarQuadDomain
from anymesher.quad.high_order import evaluate_mapping

SAMPLES = np.array([(a, b) for a in np.linspace(-1., 1., 9) for b in np.linspace(-1., 1., 9)])


class Case:
    """Faces with structured grids in face parameters; ``cell`` finds an element and ``put`` moves a node."""

    def __init__(self):
        self.geometry, self.mesh, self.domains, self.grids = GeometryModel(), Mesh(), {}, {}

    def _grid(self, face, columns, rows, edges):
        """``columns``/``rows`` are parameters; ``edges`` the bottom, right, top and left source edges."""
        nodes, first = self.mesh.nodes, len(self.mesh.nodes) + 1
        at = {}
        for j, v in enumerate(rows):
            for i, u in enumerate(columns):
                at[i, j] = first + len(at)
                nodes[at[i, j]] = np.array(self.geometry.face_point(face, u, v), dtype=float)
        n, m = len(columns)-1, len(rows)-1
        cells = {}
        for j in range(m):
            for i in range(n):
                cells[i, j] = len(self.mesh.quads) + 1
                self.mesh.quads[cells[i, j]] = at[i, j], at[i+1, j], at[i+1, j+1], at[i, j+1]
        self.mesh.elements_of_face[face] = list(cells.values())
        bottom, right, top, left = edges
        self.mesh.nodes_of_edge.update({bottom: [at[i, 0] for i in range(n+1)], top: [at[i, m] for i in range(n+1)],
                                        left: [at[0, j] for j in range(m+1)], right: [at[n, j] for j in range(m+1)]})
        self.grids[face] = at, cells, columns, rows
        return face

    def plate(self, columns, rows, size=(4., 3.), origin=(0., 0., 0.)):
        g, o = self.geometry, np.asarray(origin, dtype=float)
        x, y = np.array((.8, .6, 0.))*size[0], np.array((-.36, .48, .8))*size[1]
        points = g.add_points([o, o+x, o+x+y, o+y])
        edges = [g.add_line(points[k], points[(k+1) % 4]) for k in range(4)]
        face = g.add_face(edges)
        self.domains[face] = PlanarQuadDomain.from_geometry(g, face)  # again in ``ready``: one revision for all
        return self._grid(face, columns, rows, edges)

    def panel(self, columns, rows, radius=2., height=3., start=.3, sweep=1.2, origin=(9., -4., 2.)):
        g, o = self.geometry, np.asarray(origin, dtype=float)

        def point(angle, z):
            return g.add_point(*(o + (radius*math.cos(angle), radius*math.sin(angle), z)))
        a, b, c, d = (point(start, 0.), point(start+sweep, 0.), point(start+sweep, height), point(start, height))
        edges = [g.add_arc(a, point(start+sweep/2, 0.), b), g.add_line(b, c),
                 g.add_arc(d, point(start+sweep/2, height), c), g.add_line(a, d)]
        face = g.add_face_from_loop(
            [OrientedEdge(edges[0], True), OrientedEdge(edges[1], True), OrientedEdge(edges[2], False),
             OrientedEdge(edges[3], False)],
            surface=Cylinder(origin=o, axis=(0., 0., 1.), radial_direction=(1., 0., 0.), radius=radius, height=height,
                             start_angle=start, sweep_angle=sweep))
        self.domains[face] = None  # bound by ``ready``
        return self._grid(face, columns, rows, edges)

    def put(self, face, i, j, u, v):
        self.mesh.nodes[self.grids[face][0][i, j]] = np.array(self.geometry.face_point(face, u, v), dtype=float)

    def cell(self, face, i, j):
        return self.grids[face][1][i, j]

    def split(self, face, i, j):
        """Turn one quad into two triangles; the first keeps the element id."""
        element = self.cell(face, i, j)
        a, b, c, d = self.mesh.quads.pop(element)
        extra = 1000 + element
        self.mesh.tris[element], self.mesh.tris[extra] = (a, b, c), (a, c, d)
        owned = self.mesh.elements_of_face[face]
        owned.insert(owned.index(element) + 1, extra)

    def ready(self):
        """Bind the cylinders once all geometry exists (a binding belongs to one revision)."""
        g = self.geometry
        panels = [face for face, domain in self.domains.items() if domain is None]
        for face in panels:
            g.add_sheet([face], part_id=g.add_part(name=f"panel {face}"))
        for face in self.domains:
            if face in panels:
                use = next(g.handle("face_use", key) for key, item in g.face_uses.items() if item.face_id == face)
                self.domains[face] = CylindricalQuadDomain.from_binding(g, face, prepare_cylindrical_patch(g, (use,)))
            else:
                self.domains[face] = PlanarQuadDomain.from_geometry(g, face)
        return self


def outcome(case, screened, stop=None, **options):
    """Everything a repair leaves behind: positions, cells, order, record, polls and any error."""
    polls = []

    def check(*label):
        polls.append(label)
        if len(polls) == stop:
            raise RuntimeError("stopped by the caller")
    error = None
    try:
        hybrid._repair_quad_first_quality(case.mesh, case.geometry, case.domains, cancellation_check=check,
                                          _screen_faces=screened, **options)
    except Exception as caught:
        error = type(caught), str(caught)
    mesh = case.mesh
    return ([(k, v.dtype.str, v.shape, v.tobytes()) for k, v in mesh.nodes.items()], list(mesh.quads.items()),
            list(mesh.tris.items()), mesh.elements_of_face, repr(mesh.hybrid_diagnostics), len(polls), error)


@pytest.fixture
def screens(monkeypatch):
    """The screens opened during a test."""
    opened, real = [], _repair_screen.RepairScreen.__init__
    monkeypatch.setattr(_repair_screen.RepairScreen, "__init__",
                        lambda self, *a, **k: (opened.append(self), real(self, *a, **k))[1])
    return opened


def even(count):
    return [k/count for k in range(count+1)]


def damaged(seed):
    """A random plate and panel: jitter, thin rows, triangles, and nodes pushed across their cell."""
    r = random.Random(seed)
    case = Case()

    def steps():
        n = r.randint(3, 6)
        sizes = [r.choice((1., 1., 1., r.uniform(.03, 1.))) for _ in range(n)]
        total = sum(sizes)
        return [0.] + [sum(sizes[:k+1])/total for k in range(n-1)] + [1.]
    faces = [case.plate(steps(), steps()),
             case.panel(steps(), steps(), radius=r.choice((.5, 2., 8.)), sweep=r.choice((.4, 1.2, 1.5)))]
    for face in faces:
        at, _, columns, rows = case.grids[face]
        jitter, bad = r.choice((0., .1, .3)), r.choice((0, 1, 2))
        inner = [(i, j) for i, j in at if 0 < i < len(columns)-1 and 0 < j < len(rows)-1]
        for i, j in inner:
            du, dv = (min(s[k+1]-s[k], s[k]-s[k-1])*r.uniform(-jitter, jitter) for s, k in ((columns, i), (rows, j)))
            case.put(face, i, j, columns[i]+du, rows[j]+dv)
        for i, j in r.sample(inner, min(bad, len(inner))):
            t, a, b = r.uniform(.5, 1.02), r.choice((-1, 1)), r.choice((-1, 1))
            case.put(face, i, j, columns[i]+t*(columns[i+a]-columns[i]), rows[j]+t*(rows[j+b]-rows[j]))
        for i, j in case.grids[face][1]:
            if r.random() < .15:
                case.split(face, i, j)
    options = {"allow_corner_relocation": r.random() < .6}
    if seed % 3 == 0:  # smart mapped: some cells and their nodes may not change
        regular = [element for element in case.mesh.quads if r.random() < .5]
        options.update(regular_cells=regular,
                       protected_regular_nodes=[node for element in regular for node in case.mesh.quads[element]])
    return case.ready(), options


def test_random_damaged_faces_are_repaired_identically(screens):
    repaired = refused = 0
    for seed in range(20):
        old, options = damaged(seed)
        new, _ = damaged(seed)
        before = [v.tobytes() for v in old.mesh.nodes.values()], list(old.mesh.quads)
        expected = outcome(old, False, **options)
        assert outcome(new, True, **options) == expected, seed
        repaired += before != ([v.tobytes() for v in old.mesh.nodes.values()], list(old.mesh.quads))
        refused += expected[-1] is not None
    assert len(screens) == 20 and repaired >= 5 and refused >= 2
    assert sum(len(screen._marks) for screen in screens) > 200


def ordinary():
    case = Case()
    case.plate(even(6), even(5))
    case.panel(even(6), even(5))
    return case.ready()


def test_an_ordinary_mesh_needs_no_scalar_evaluation(monkeypatch):
    expected = outcome(ordinary(), False)
    case, projected = ordinary(), []
    monkeypatch.setattr(_repair_screen, "_NATIVE", _repair_screen._NATIVE)
    real = hybrid._quad_face_frame
    monkeypatch.setattr(hybrid, "_quad_face_frame", lambda *a: projected.append(a) or real(*a))
    assert outcome(case, True) == expected
    assert projected == []  # no scalar trial on the cylinder


def test_every_poll_still_happens_and_can_stop_the_repair():
    polls = outcome(ordinary(), False)[-2]
    assert polls == 60  # one for every quad
    for stop in (1, 2, 31, 60):
        result = outcome(ordinary(), True, stop=stop)
        assert result == outcome(ordinary(), False, stop=stop)
        assert result[-2:] == (stop, (RuntimeError, "stopped by the caller"))


def test_nothing_is_looked_at_before_the_first_poll(monkeypatch):
    monkeypatch.setattr(_repair_screen.RepairScreen, "_look", lambda *a: pytest.fail("looked before the poll"))
    assert outcome(ordinary(), True, stop=1)[-1] == (RuntimeError, "stopped by the caller")


def test_long_faces_are_looked_at_in_chunks_after_their_polls(monkeypatch):
    monkeypatch.setattr(_repair_screen, "CHUNK", 7)
    seen, real = [], _repair_screen.RepairScreen._look
    monkeypatch.setattr(_repair_screen.RepairScreen, "_look",
                        lambda self, elements: (seen.append(len(elements)), real(self, elements))[1])
    assert outcome(ordinary(), True) == outcome(ordinary(), False)
    assert seen == [7, 7, 7, 7, 2]*2


def two_nodes_almost_together():
    """The aspect loop parts them, which also moves a corner of the good cells next to them."""
    case = Case()
    face = case.plate(even(4), even(4), size=(4., 4.))
    case.put(face, 2, 2, .5, .26)
    return case.ready(), face


def test_a_moved_node_voids_the_marks_of_its_other_cells(screens):
    old, _ = two_nodes_almost_together()
    new, face = two_nodes_almost_together()
    expected = outcome(old, False)
    assert outcome(new, True) == expected
    assert "'aspect_moves': [(" in expected[4]
    screen, = screens
    marked = [new.cell(face, i, j) for i in range(4) for j in range(4) if new.cell(face, i, j) in screen._marks]
    voided = [element for element in marked if not screen.is_clear(element, new.mesh.quads[element])]
    assert voided and len(voided) < len(marked)


def test_a_mark_belongs_to_one_corner_tuple_and_its_positions():
    case = ordinary()
    screen = hybrid_screen(case)
    face = next(iter(case.domains))
    elements = case.mesh.elements_of_face[face]
    screen.advance(face, elements, 0)
    element = elements[0]
    body = case.mesh.quads[element]
    assert screen.is_clear(element, body)
    assert not screen.is_clear(element, body[:3])
    assert not screen.is_clear(-1, body)
    case.mesh.nodes[body[2]] = case.mesh.nodes[body[2]].copy()
    assert not screen.is_clear(element, body)


def hybrid_screen(case, floor=.05, limit=5.):
    midpoints = hybrid._quality_boundary_midpoints(case.mesh, case.geometry)
    return _repair_screen.open_screen(case.mesh, case.geometry, case.domains, midpoints, {}, SAMPLES, floor, limit,
                                      lambda error: None)


def test_a_source_midpoint_replaces_the_chord():
    """An edge that bulges far out on its source curve is not clear, however good its chord is."""
    case = ordinary()
    face = next(iter(case.domains))
    screen = hybrid_screen(case)
    element = case.cell(face, 2, 0)
    a, b = case.mesh.quads[element][:2]
    screen._midpoints[min(a, b), max(a, b)] = np.asarray(case.mesh.nodes[case.mesh.quads[element][2]])
    screen.advance(face, case.mesh.elements_of_face[face], 0)
    assert element not in screen._marks and case.cell(face, 1, 0) in screen._marks


def test_known_chart_positions_are_used_only_for_the_same_position(monkeypatch):
    case = ordinary()
    face = list(case.domains)[1]
    elements, domain = case.mesh.elements_of_face[face], case.domains[face]
    at = case.grids[face][0]
    stale, known = at[2, 2], at[3, 3]
    place = case.mesh.nodes[known]
    screen = hybrid_screen(case)
    screen._known[face, stale] = case.mesh.nodes[stale] + 1., np.array([0., 0.])
    screen._known[face, known] = place.copy(), np.array(domain.project(place))
    screen.advance(face, elements, 0)
    assert all(element in screen._marks for element in elements)
    assert stale in screen._charts and known not in screen._charts


def test_chart_positions_of_one_face_are_not_used_on_the_next():
    """Neighbouring faces share nodes, and a node has another chart position on each."""
    case = Case()
    case.panel(even(4), even(4))
    case.panel(even(4), even(4), start=1.7)
    case.ready()
    screen = hybrid_screen(case)
    for face, elements in case.mesh.elements_of_face.items():
        screen.advance(face, elements, 0)
        assert set(screen._charts) <= set(case.grids[face][0].values())


def test_a_method_replaced_during_the_repair_ends_the_screen():
    case = ordinary()
    screen = hybrid_screen(case)
    first, second = case.domains
    screen.advance(first, case.mesh.elements_of_face[first], 0)
    case.geometry.face_normal_many = GeometryModel.face_normal_many.__get__(case.geometry)
    screen.advance(second, case.mesh.elements_of_face[second], 0)
    assert set(screen._marks) == set(case.mesh.elements_of_face[first])


def test_triangles_are_judged_by_their_edges_and_resolution():
    """A triangle is clear only when its longest edge is at most 19 times its shortest and it is well resolved."""
    screen = hybrid_screen(ordinary())
    screen._start_face(next(iter(screen._domains)))

    def clear(short, shift=0., size=1.):
        corners = size*np.array([(shift, 0., 0.), (shift+1., 0., 0.), (shift, short, 0.)])
        return bool(screen._judge(np.concatenate([corners, .5*(corners + np.roll(corners, -1, axis=0))])[None], 3)[0])
    assert clear(1.) and clear(.06)       # 1 : 16.7
    assert not clear(.051)                # 1 : 19.6, still below the 20 of the repair
    assert not clear(.03) and not clear(0.) and not clear(math.nan)
    assert clear(1., 3e4) and not clear(1., 3e5)
    assert clear(1., size=2.**199) and not clear(1., size=2.**201)


def test_thin_triangles_are_moved_apart_as_before(screens):
    """Whole repairs in which the edge ratio of a triangle decides."""
    def thin(first):
        case, face = two_nodes_almost_together()
        for i, j in ((1, 1), (2, 1)) if first else ((2, 1),):
            case.split(face, i, j)
        return case
    for first in (True, False):
        old, new = thin(first), thin(first)
        expected = outcome(old, False)
        assert outcome(new, True) == expected
        left = [element for element in new.mesh.tris if element not in screens[-1]._marks]
        assert left and len(left) < len(new.mesh.tris)


def test_the_angle_margin_is_one_degree():
    """Cells that reach a few degrees: clear from one degree inside the limit, not closer."""
    case = Case()
    face = case.panel([0., .5, 1.], even(2), radius=2., sweep=1.5)
    case.put(face, 1, 1, .62, .4)
    case.ready()
    element = case.cell(face, 0, 0)
    angle = scalar_values(case, face, element)[1]
    assert angle > .5
    for limit, expected in ((angle+1.05, True), (angle+.95, False), (angle+.5, False), (angle-.1, False)):
        screen = hybrid_screen(case, limit=limit)
        screen.advance(face, case.mesh.elements_of_face[face], 0)
        assert (element in screen._marks) is expected


def test_both_loops_ask_whether_a_mark_still_holds(monkeypatch):
    """The first loop and the aspect loop each ask once for every cell, and a void mark means scalar work."""
    asked, frames, real = [], [], hybrid._quad_face_frame
    monkeypatch.setattr(hybrid, "_quad_face_frame", lambda *a: frames.append(a) or real(*a))
    expected = outcome(ordinary(), False)
    scalar = len(frames)
    monkeypatch.setattr(_repair_screen.RepairScreen, "is_clear", lambda self, element, body: asked.append(element))
    assert outcome(ordinary(), True) == expected
    assert asked == 2*[element for face in ordinary().mesh.elements_of_face.values() for element in face]
    assert len(frames) == 2*scalar > 0


def scalar_values(case, face, element):
    """Quality, angle to the owner and edge ratio of one quad, written out independently."""
    geometry, domain, body = case.geometry, case.domains[face], case.mesh.quads[element]
    owned = hybrid._quality_boundary_midpoints(case.mesh, geometry)
    corners = [np.asarray(case.mesh.nodes[n]) for n in body]
    middles = []
    for k in range(4):
        a, b = body[k], body[(k+1) % 4]
        middle = owned.get((min(a, b), max(a, b)))
        if middle is None:
            if type(domain) is PlanarQuadDomain:
                middle = .5*(corners[k] + corners[(k+1) % 4])
            else:
                p, q = domain.project(corners[k]), domain.project(corners[(k+1) % 4])
                middle = domain.lift((.5*(p[0]+q[0]), .5*(p[1]+q[1])))
        middles.append(middle)
    shape = np.array(corners + middles)
    centre = np.mean(shape[:4], axis=0)
    normal = (np.array(domain.normal) if type(domain) is PlanarQuadDomain
              else geometry.face_normal(face, *geometry.face_local_uv(face, centre)))
    sampled = evaluate_mapping(shape, "Q8", SAMPLES, reference_normal=normal)
    angles = []
    for point, vector in zip(sampled.points, sampled.jacobian_vector):
        owner = (np.array(domain.normal) if type(domain) is PlanarQuadDomain
                 else geometry.face_normal_many(face, [geometry.face_local_uv(face, point)])[0])
        angles.append(math.degrees(math.acos(max(-1., min(1., float(vector @ owner)/float(np.linalg.norm(vector)))))))
    lengths = []
    for k in range(4):
        t = np.linspace(-1., 1., 401)[:, None]
        curve = t*(t-1)/2*shape[k] + (1-t*t)*shape[4+k] + t*(t+1)/2*shape[(k+1) % 4]
        lengths.append(float(np.linalg.norm(np.diff(curve, axis=0), axis=1).sum()))
    return float(sampled.normalized_quality.min()), max(angles), max(lengths)/min(lengths)


def test_clear_means_far_from_every_limit():
    clear = doubtful = 0
    for seed in range(100, 112):
        case, _ = damaged(seed)
        screen = hybrid_screen(case)
        for face, elements in case.mesh.elements_of_face.items():
            quads = [element for element in elements if element in case.mesh.quads]
            if not quads:
                continue
            screen.advance(face, elements, 0)
            for element in quads:
                quality, angle, ratio = scalar_values(case, face, element)
                if screen.is_clear(element, case.mesh.quads[element]):
                    clear += 1
                    assert quality > .0999 and angle < 4.001 and ratio < 19.01
                elif quality > .1001 and angle < 3.99 and ratio < 18.99:
                    pytest.fail(f"seed {seed} element {element} was left without need")
                else:
                    doubtful += 1
    assert clear > 100 and doubtful > 20


@pytest.mark.parametrize("floor,limit,expected", [(.05, 5., True), (1.2, 5., False), (.05, .9, False), (.05, 1., False)])
def test_the_margins_follow_the_limits(floor, limit, expected):
    case = ordinary()
    screen = hybrid_screen(case, floor, limit)
    for face, elements in case.mesh.elements_of_face.items():
        screen.advance(face, elements, 0)
        assert all(screen.is_clear(element, case.mesh.quads[element]) is expected for element in elements)


def test_cells_centred_at_the_end_of_the_parameters_are_left_to_the_scalar_code():
    """The scalar normal is a difference that shrinks to nothing there."""
    case = Case()
    face = case.panel(even(16), even(4))
    case.ready()
    # Turn one cell about the axis until its centre lies on u = 1; turned back it is an ordinary cell again.
    element = case.cell(face, 12, 1)
    body, surface = case.mesh.quads[element], case.geometry.faces[face].surface
    screen = hybrid_screen(case)
    shapes = np.array([[case.mesh.nodes[n] for n in body]], dtype=float)
    centre = case.geometry.face_local_uv(face, shapes[0].mean(axis=0))
    turn = (1.-centre[0])*surface.sweep_angle
    c, s = math.cos(turn), math.sin(turn)
    shapes = (shapes - surface.origin) @ np.array([[c, s, 0.], [-s, c, 0.], [0., 0., 1.]]) + surface.origin
    shapes = np.concatenate([shapes, .5*(shapes + np.roll(shapes, -1, axis=1))], axis=1)
    screen._start_face(face)
    assert not screen._judge(shapes, 4)[0]
    back = (shapes - surface.origin) @ np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]]) + surface.origin
    assert screen._judge(back, 4)[0]


@pytest.mark.parametrize("factor,expected", [(0., True), (3e4, True), (3e6, False)])
def test_cells_too_small_for_their_coordinates_are_left_to_the_scalar_code(factor, expected):
    case = Case()
    face = case.plate(even(4), even(4), size=(4., 4.), origin=(factor, 0., 0.))
    case.ready()
    screen = hybrid_screen(case)
    screen.advance(face, case.mesh.elements_of_face[face], 0)
    assert screen.is_clear(case.cell(face, 1, 1), case.mesh.quads[case.cell(face, 1, 1)]) is expected


def test_a_cylinder_radius_and_origin_count_as_coordinates():
    """A nearly flat panel close to the origin still carries the rounding of its radius."""
    case = ordinary()
    face = list(case.domains)[1]
    elements = case.mesh.elements_of_face[face]
    for change, expected in (({}, True), ({"radius": 1e6}, False), ({"origin": np.array([0., -1e6, 0.])}, False)):
        screen = hybrid_screen(case)
        screen._start_face(face)
        real = screen._cylinder
        screen._cylinder = SimpleNamespace(**{"origin": real.origin, "radius": real.radius, **change})
        screen._look(elements)
        assert all((element in screen._marks) is expected for element in elements)


def test_a_node_off_the_face_fails_at_the_same_cell():
    def run(screened):
        case = ordinary()
        face = list(case.domains)[1]
        node = case.grids[face][0][3, 3]
        case.mesh.nodes[node] = case.mesh.nodes[node] + (.1, .1, 0.)
        return outcome(case, screened)
    result = run(True)
    assert result == run(False)
    assert result[-1] is not None and result[-2] < 60


@pytest.mark.parametrize("position", [np.array([np.nan, 0., 0.]), np.array([1., 2.]), np.array([1, 1, 1])])
def test_unusual_positions_give_the_same_outcome(position):
    def run(screened):
        case = ordinary()
        face = next(iter(case.domains))
        case.mesh.nodes[case.grids[face][0][3, 3]] = position.copy()
        return outcome(case, screened)
    assert run(True) == run(False)


def test_a_refused_projection_batch_is_left_to_the_scalar_code(screens):
    """A refusal while looking ahead never reaches the caller."""
    case = ordinary()
    face = list(case.domains)[1]
    real = _repair_screen.RepairScreen._lift_middles

    def refuse(self, *a):
        real(self, *a)
        raise GeometryError("refused")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_repair_screen.RepairScreen, "_lift_middles", refuse)
        assert outcome(case, True) == outcome(ordinary(), False)
    assert not set(screens[0]._marks) & set(case.mesh.elements_of_face[face])


def test_a_stage_cancellation_is_not_swallowed(monkeypatch):
    from anymesher.errors import MeshError
    stopped = MeshError("cancelled inside the owner")

    def look(self, elements):
        raise stopped
    monkeypatch.setattr(_repair_screen.RepairScreen, "_look", look)
    monkeypatch.setattr(hybrid, "_preserve_stage_cancellation", lambda error: (_ for _ in ()).throw(error))
    assert outcome(ordinary(), True)[-1] == (MeshError, "cancelled inside the owner")


def _instance_method(case, monkeypatch):
    case.geometry.face_normal_many = GeometryModel.face_normal_many.__get__(case.geometry)


def _class_method(case, monkeypatch):
    real = GeometryModel.face_normal
    monkeypatch.setattr(GeometryModel, "face_normal", lambda self, *a: real(self, *a))


def _domain_method(case, monkeypatch):
    real = CylindricalQuadDomain.lift
    monkeypatch.setattr(CylindricalQuadDomain, "lift", lambda self, point: real(self, point))


def _owner_projection(case, monkeypatch):
    real = FaceChart.project
    monkeypatch.setattr(FaceChart, "project", lambda self, points: real(self, points))


def _mapping(case, monkeypatch):
    real = hybrid.evaluate_mapping
    monkeypatch.setattr(hybrid, "evaluate_mapping", lambda *a, **k: real(*a, **k))


def _subclass(case, monkeypatch):
    case.geometry.__class__ = type("Owner", (GeometryModel,), {})


@pytest.mark.parametrize("change", [_instance_method, _class_method, _domain_method, _owner_projection,
                                    _mapping, _subclass])
def test_a_customised_owner_keeps_the_scalar_route(change, screens, monkeypatch):
    case = ordinary()
    change(case, monkeypatch)
    outcome(case, True)
    assert screens == []


def test_other_error_settings_and_geometry_contexts_keep_the_scalar_route(screens):
    with np.errstate(under="raise"):
        assert outcome(ordinary(), True) == outcome(ordinary(), False)
    context = contextvars.copy_context()
    context.run(contextvars.ContextVar("experimental_repair_screen_test").set, True)
    context.run(outcome, ordinary(), True)
    assert screens == []


@pytest.mark.parametrize("name", ["project", "lift"])
def test_a_method_set_on_one_cylinder_domain_keeps_its_face_scalar(name):
    case = ordinary()
    face = list(case.domains)[1]
    calls, real = [], getattr(case.domains[face], name)
    object.__setattr__(case.domains[face], name, lambda point: calls.append(point) or real(point))
    assert outcome(case, True) == outcome(ordinary(), False)
    assert calls


def test_only_planes_and_plain_cylinders_are_served():
    case = ordinary()
    screen = hybrid_screen(case)
    for face in case.domains:
        case.domains[face] = object()
        screen.advance(face, case.mesh.elements_of_face[face], 0)
    assert screen._marks == {}


def test_worker_projections_are_not_started_when_the_screen_serves_the_repair(monkeypatch):
    asked = []
    monkeypatch.setattr(hybrid, "_repair_node_replies", lambda *a: asked.append(a))
    outcome(ordinary(), True)
    assert asked == []
    outcome(ordinary(), False)
    assert len(asked) == 1
