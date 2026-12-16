"""Rounded axial slots with reversed source uses in graded cylinder charts."""
from copy import deepcopy
import numpy as np
from anygeometry import GeometryError
from anymesher import MeshError
from anymesher._joint_coverage import require_boundary_beam_coverage
from anymesher.serialize import mesh_from_dict, mesh_to_dict
from math import asin, cos, sin, pi
import pytest
from anygeometry import Cylinder, OrientedEdge, trim_face, to_dict
from anygeometry.exact_curves import CylinderIntersectionCurve
from anymesher import generate_hybrid_mesh_result
from anymesher.refinement import Refinement
from anymesher.quality import WARP_LIMIT, verify_mesh_quality
from test_oblique_strip import _oblique_shell
from test_oblique_openings import _assert_shell


def _slots(specs, *, closed=False):
    m, lines = _oblique_shell(closed=closed)
    face = min(m.faces)
    main = m.faces[face].surface
    c = pi/8
    loops = []
    for z, length, radius in specs:
        a, b = c-asin(radius), c+asin(radius)
        low, high = z-length/2, z+length/2
        p, q, r, s = m.add_points([(cos(t), sin(t), h)
                                   for t, h in ((a, low), (a, high), (b, high), (b, low))])

        def cap(height, sign):
            tool = Cylinder((0., 0., height), (cos(c), sin(c), 0.), (-sin(c), cos(c), 0.),
                            radius, 2., 0., 2*pi)
            return CylinderIntersectionCurve(main, tool, a, b-a, sign, "both_sine")

        loops.append((OrientedEdge(m.add_line(q, p), False),
                      OrientedEdge(m.add_curve(q, r, cap(high, 1)), True),
                      OrientedEdge(m.add_line(r, s), True),
                      OrientedEdge(m.add_curve(p, s, cap(low, -1)), False)))
    trim_face(m, face, tuple(loops))
    return m, lines


def _options(size=.08):
    return dict(target_size=.17, order="quadratic", element_policy="all-quad",
                refinements=[Refinement(size=size, radius=.52, center=(cos(pi/8), sin(pi/8), 1.6))])


LONG = [(1.6, 1., .155)]
PAIR = [(1.25, .3, .14), (1.95, .3, .14)]


@pytest.mark.parametrize("specs", [LONG, PAIR])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_caps_and_shared_generator(specs, order):
    m, lines = _slots(specs)
    before = to_dict(m)
    stages = set()
    options = dict(_options(.065), order=order, beam_edges=[lines[0]], cancellation_check=stages.add)
    if order == "quadratic":
        try:
            m.project_to_face_many(min(m.faces), [(cos(pi/8), sin(pi/8), .6)])
        except GeometryError as refusal:
            assert "partial_trim_source" in str(refusal)
            with pytest.raises(GeometryError) as caught:
                generate_hybrid_mesh_result(m, **options)
            assert str(caught.value) == str(refusal) and before == to_dict(m)
            return
    result = generate_hybrid_mesh_result(m, **options)
    mesh = result.mesh
    assert to_dict(m) == before
    assert "quad-first:annular-row" in stages
    _assert_shell(m, mesh, order, warp_limit=WARP_LIMIT)
    assert not result.connectivity.issues
    stride = 2 if order == "quadratic" else 1
    axis = mesh.nodes_of_edge[lines[0]]
    assert [mesh.beams[e] for e in mesh.elements_of_edge[lines[0]]] == [
        tuple(axis[i:i+stride+1]) for i in range(0, len(axis)-1, stride)]
    for (z, length, radius), loop in zip(specs, m.faces[min(m.faces)].holes, strict=True):
        for use in loop:
            for n in mesh.nodes_of_edge[use.edge]:
                x, y, h = mesh.nodes[n]
                distance = max(0., abs(h-z)-length/2)
                transverse = y*cos(pi/8)-x*sin(pi/8)
                assert transverse**2 + distance**2 == pytest.approx(radius**2, abs=1.e-10, rel=0.)


@pytest.mark.parametrize("policy", ["triangle-only", "quad-first", "all-quad"])
def test_linear_beam_uses_final_shell_stations(policy):
    m, lines = _slots(PAIR)
    face = min(m.faces)
    rim = m.faces[face].holes[0][1].edge
    edge = lines[0]
    before = to_dict(m)
    options = dict(_options(.065), order="linear", element_policy=policy, beam_edges=[edge, rim],
                   beam_offsets={edge: (.1, .2, .3)})
    result = generate_hybrid_mesh_result(m, **options)
    mesh = mesh_from_dict(mesh_to_dict(result.mesh))
    assert not result.connectivity.issues and before == to_dict(m)
    assert verify_mesh_quality(mesh).ok
    assert bool(mesh.tris) == (policy == "triangle-only")
    assert bool(mesh.quads) == (policy != "triangle-only")
    assert set(mesh.hybrid_diagnostics["boundary_beam_edges"]) == {edge, rim}
    require_boundary_beam_coverage(m, mesh, [edge, rim], [face], quadratic=False)
    for master, node in zip(mesh.nodes_of_edge[edge], mesh.offset_nodes_of_edge[edge], strict=True):
        np.testing.assert_allclose(mesh.nodes[node]-mesh.nodes[master], [.1, .2, .3], rtol=0, atol=1.e-12)
    assert set(mesh.nodes_of_edge[rim]) == {n for e in mesh.elements_of_edge[rim] for n in mesh.beams[e]}
    broken = deepcopy(mesh)
    broken.elements_of_edge[rim].pop()
    with pytest.raises(MeshError, match="incomplete B2"):
        require_boundary_beam_coverage(m, broken, [rim], [face], quadratic=False)
    broken = deepcopy(mesh)
    broken.couplings.clear()
    with pytest.raises(MeshError, match="declared boundary attachment"):
        require_boundary_beam_coverage(m, broken, [edge], [face], quadratic=False)


@pytest.mark.parametrize("stage", ["annular-traces", "annular-partition", "boundary-beam-segments",
                                   "boundary-beam-validation"])
def test_slot_cancel(stage):
    m, lines = _slots(PAIR)
    before = to_dict(m)
    stop = MeshError("stop")

    def cancel(name):
        if name == "quad-first:"+stage:
            raise stop

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(m, **dict(_options(.065), order="linear", beam_edges=[lines[0]]),
                                    cancellation_check=cancel)
    assert caught.value is stop and before == to_dict(m)


@pytest.mark.parametrize("turn", range(4))
def test_grid_search_matches_exhaustive_with_ties(turn):
    from anymesher.quad._annular_grid import _GridSearch

    x, y = np.meshgrid(np.arange(96.), np.arange(72.))
    for z in (y, y+.21*x+.065*y*np.sin(x/12.)):
        grid = np.rot90(np.stack([x, z], axis=2), turn)
        index = _GridSearch(grid)
        for p in ((0., 0.), (19.5, 35.5), (53., 65.), (100., 125.), (-3., 5.1)):
            actual = index.nearest(np.asarray(p))
            expected = np.unravel_index(np.argmin(np.sum((grid-p)**2, axis=2)), grid.shape[:2])
            assert actual == expected


@pytest.mark.parametrize("turn", range(4))
def test_partition_follows_grid_orientation(turn):
    from anymesher.quad._annular_grid import _partitions

    x, y = np.meshgrid(np.arange(20.), np.arange(20.))
    grid = np.rot90(np.stack([x, y], axis=2), turn)
    a = np.array([(1., 1.), (3., 3.)])
    for offset in ((0., 6.), (6., 0.)):
        limits = _partitions([[a], [a+offset]], grid, None)
        for (lo, hi), points in zip(limits, (a, a+offset), strict=True):
            region = grid[lo[0]:hi[0]+1, lo[1]:hi[1]+1]
            assert np.all(points > region.min((0, 1))) and np.all(points < region.max((0, 1)))
        assert np.count_nonzero(np.minimum(limits[0][1], limits[1][1])
                                == np.maximum(limits[0][0], limits[1][0])) == 1
