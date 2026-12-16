"""Non-star-shaped openings with independent oblique end cuts."""
from math import atan2, cos, pi, sin
from anymesher.quality import verify_mesh_quality
from test_cylindrical_atlas_binding import _sector_model
import pytest
from anygeometry import trim_face, OrientedEdge, to_dict
from anygeometry.exact_curves import EllipticArc
from anymesher import generate_hybrid_mesh_result, MeshError
from anymesher.refinement import Refinement
from test_oblique_strip import _oblique_shell
from test_oblique_openings import _assert_shell


def _fork(*, closed=False, reverse=False, circular=False, sector=0):
    if circular:
        m, _ = _sector_model(origin=(0., 0., .45))
        lines = [m.faces[min(m.faces)].loop[-1].edge]
    else:
        m, lines = _oblique_shell(closed=closed)
    f = sorted(m.faces)[sector]
    levels = [(.8, -.12), (2.2, .15), (1.28, .07), (2.21, -.12)]
    if circular:
        levels = [(h, 0.) for h, _ in levels]
    ring = [(.13, 0), (.13, 1), (.29, 1), (.29, 2),
            (.49, 2), (.49, 3), (.65, 3), (.65, 0)]
    ring = [(x+sector*pi/4, k) for x, k in ring]
    ids = m.add_points([(cos(x), sin(x), levels[k][0]+levels[k][1]*sin(x)) for x, k in ring])
    uses = []
    for i, (x, k) in enumerate(ring):
        j = (i+1) % len(ring)
        a, b = ids[i], ids[j]
        y, _ = ring[j]
        if reverse:
            a, b, x, y = b, a, y, x
        if x == y:
            edge = m.add_line(a, b)
        elif circular:
            mid = m.add_point(cos((x+y)/2), sin((x+y)/2), levels[k][0])
            edge = m.add_arc(a, mid, b)
        else:
            z, slope = levels[k]
            edge = m.add_curve(a, b, EllipticArc(
                (0., 0., z), (1., 0., 0.), (0., 1., slope), x, y-x))
        uses.append(OrientedEdge(edge, not reverse))
    trim_face(m, f, (tuple(uses),))
    return m, lines


def _options():
    return dict(target_size=.155, element_policy="all-quad",
                refinements=[Refinement(size=.078, radius=.34, center=(.92,.38,1.6))])


@pytest.mark.parametrize("circular,graded,order", [
    (False, True, "quadratic"), (True, True, "linear"), (True, False, "linear")])
def test_reentrant_window(circular, graded, order):
    m, _ = _fork(circular=circular, reverse=circular)
    before = to_dict(m)
    stages = set()
    options = _options()
    if not graded:
        del options["refinements"]
    result = generate_hybrid_mesh_result(m, **options, order=order, cancellation_check=stages.add)
    assert before == to_dict(m)
    assert "quad-first:trim-order" in stages
    mesh = result.mesh
    _assert_shell(m, mesh, order)
    # At mid-height both arms are void. The tongue between them must
    # still contain material even though it is inside the bounding box.
    tongue = []
    for e in mesh.elements_of_face[min(m.faces)]:
        points = [mesh.nodes[n] for n in mesh.corners_of(e)]
        theta = sum(atan2(y, x) for x, y, _ in points)/4
        z = sum(h for _, _, h in points)/4
        if 1.4 < z < 1.95 and .13 < theta < .65:
            assert .29 < theta < .49
            tongue.append(e)
        if .9 < z < 1.2:
            assert not .13 < theta < .65
    assert tongue


@pytest.mark.parametrize("policy", ["triangle-only", "quad-first", "all-quad"])
def test_periodic_mixed_window(policy):
    m, lines = _fork(reverse=True, closed=True)
    before = to_dict(m)
    options = dict(_options(), element_policy=policy, beam_edges=[lines[0]],
                   face_element_policies={2: "triangle-only", 3: "all-quad"})
    result = generate_hybrid_mesh_result(m, **options)
    mesh = result.mesh
    assert before == to_dict(m)
    assert verify_mesh_quality(mesh).ok and not result.connectivity.issues
    assert set(mesh.elements_of_face[1]) <= (mesh.tris if policy == "triangle-only" else mesh.quads).keys()
    assert set(mesh.elements_of_face[2]) <= mesh.tris.keys()
    assert set(mesh.elements_of_face[3]) <= mesh.quads.keys()
    edge = lines[0]
    assert set(mesh.nodes_of_edge[edge]) == {n for e in mesh.elements_of_edge[edge] for n in mesh.beams[e]}
    assert len(m.faces_using_edge(edge)) == 2


@pytest.mark.parametrize("phase", ["trim-traces", "trim-order"])
def test_stop_local_trim(phase):
    m, _ = _fork()
    before = to_dict(m)
    stop = MeshError("stop")

    def cancel(name):
        if name == "quad-first:"+phase:
            raise stop

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(m, **_options(), cancellation_check=cancel)
    assert caught.value is stop and before == to_dict(m)


def test_reversed_seam_sector():
    m, lines = _fork(closed=True, reverse=True, sector=7)
    before = to_dict(m)
    stages = set()
    options = _options()
    options["refinements"] = [Refinement(size=.078, radius=.34, center=(.92, -.38, 1.6))]
    result = generate_hybrid_mesh_result(m, **options, order="quadratic",
                                         beam_edges=[lines[0]], cancellation_check=stages.add)
    assert before == to_dict(m)
    assert "quad-first:trim-order" in stages
    _assert_shell(m, result.mesh, "quadratic")
    assert not result.connectivity.issues


def test_trim_order_rejects_crossing_or_excess_rows():
    import numpy as np
    from anymesher.quad._local_trim_grid import _assign

    grid = np.zeros((4, 3, 2))
    grid[:, :, 1] = np.arange(4)[:, None]
    pins = [[(.8, 1), (1.1, 2)], [(1.2, 2), (2., 1)], []]
    assert _assign(pins, grid, None) is None
    pins = [[(.8, 1), (1.1, 2)], [(1.2, 2), (2., 3)], []]
    assert _assign(pins, grid, None) is None
    pins = [[(.8, 1), (1.1, 2)], [], [(.8, 3), (2., 4)]]
    assert _assign(pins, grid, None) == {1: 1, 2: 2, 3: 1, 4: 2}


def test_stale_trim_order():
    m, _ = _fork()
    seen = []

    def mutate(phase):
        if phase == "quad-first:trim-order" and not seen:
            seen.append(phase)
            m.add_point(23., 27., 19.)

    with pytest.raises((MeshError, RuntimeError), match="stale|revision|changed"):
        generate_hybrid_mesh_result(m, **_options(), cancellation_check=mutate)
    assert seen
