"""Unaligned plate openings in mixed material assemblies."""
from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import OrientedEdge, Plane, to_dict, trim_face
from anymesher import generate_hybrid_mesh_result
from anymesher.material_source_transfer import _validated_curvilinear_reference_uv
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement
from nurbs_patch_fixtures import patch_model
from test_qf_nurbs_s2_route import request


def folded_opening(split, *, rotated=False):
    m, _ = patch_model("warp_0.1")
    xyz = [(3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 1, 0)]
    if split:
        xyz.insert(1, (3.5, 0, 0))
    pts = m.add_points(xyz)
    n = len(pts)
    rim = [m.add_line(pts[i], pts[(i+1)%n]) for i in range(n)]
    plane = (Plane((3, 0, 0), (1, 1, 0), (-1, 1, 0)) if rotated else
             Plane((3, 0, 0), (1, 0, 0), (0, 1, 0)))
    plate = m.add_face(rim, corners=(0, n-3, n-2, n-1), surface=plane)
    points = m.add_points(((3.25, .5, 0), (3.5, .75, 0), (3.75, .5, 0), (3.5, .25, 0)))
    loop = []
    for i in range(4):
        a, b = points[i], points[(i+1)%4]
        loop.append(OrientedEdge(m.add_line(b, a) if i%2 else m.add_line(a, b), not i%2))
    trim_face(m, plate, (tuple(loop),))
    m.add_sheet((plate,))
    joint = rim[-3]
    a, b = m.add_points(((4, 0, 1), (4, 1, 1)))
    web = m.add_face([joint, m.add_line(pts[-2], b), m.add_line(a, b), m.add_line(a, pts[-3])],
                     surface=Plane((4, 1, 1), (0, -1, 0), (0, 0, -1)))
    m.add_sheet((web,))
    return m, plate, web, joint


@pytest.mark.parametrize("order,split,rotated", [
    ("linear", False, False), ("linear", True, False), ("linear", True, True),
    ("quadratic", False, False), ("quadratic", True, False),
])
def test_folded_opening(order, split, rotated):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, plate, web, joint = folded_opening(split, rotated=rotated)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.13, geometry_approximation_error=.04, certification_mode="strict",
        beam_edges=[joint], element_policy="all-quad",
        refinements=[Refinement(size=.095, radius=.2, center=(4., 0., 1.))]))
    mesh = result.mesh
    assert result.certifiable and before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    nodes = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (plate, web)]
    assert mesh.beams and nodes[0] & nodes[1] == {n for beam in mesh.beams.values() for n in beam}
    reports = mesh.hybrid_diagnostics["triangulation_backend_by_face"]
    assert reports.get(plate, reports.get(str(plate)))["material_grid_candidate"] == "annular"
    area = 0.
    for e in mesh.elements_of_face[plate]:
        cell = mesh.quads[e]
        assert len(cell) == (4 if order == "linear" else 8)
        x, y, z = np.asarray([mesh.nodes[n] for n in cell[:4]]).T
        assert np.all(z == 0.) and abs(x.mean()-3.5)+abs(y.mean()-.5) > .25
        signed = .5*(x @ np.roll(y, -1)-y @ np.roll(x, -1))
        assert signed > 0.
        area += signed
    assert area == pytest.approx(.875, rel=0., abs=1.e-12)


@pytest.mark.parametrize("curved", [False, True])
def test_opening_next_to_material_seam(curved):
    from anygeometry.nurbs import CurveOnSurface, NurbsCurve
    from nurbs_patch_fixtures import K1, K2
    from test_trimmed_tensor_strip import strip

    m, left, right, seam = strip()
    surface = m.faces[left].surface
    x, y, r = .3125, .5, .09375
    uv = [(x-r, y), (x, y+r), (x+r, y), (x, y-r)]
    ids = m.add_points(surface.evaluate(*p) for p in uv)
    loop = []
    for i, (a, b) in enumerate(zip(uv, uv[1:]+uv[:1])):
        control = (a[0]+b[0]-x, a[1]+b[1]-y)
        pc = (NurbsCurve(2, K2, (a, control, b), weights=(1., .5**.5, 1.)) if curved
              else NurbsCurve(1, K1, (a, b)))
        edge = m.add_curve(ids[i], ids[(i+1)%4], CurveOnSurface(surface, pc))
        loop.append(OrientedEdge(edge, True))
    trim_face(m, left, (tuple(loop),))
    before = to_dict(m)
    from anygeometry import query_same_support_material_disjoint_interiors
    from anygeometry.errors import GeometryError
    options = request(order="linear", target_size=.065, geometry_approximation_error=.04,
                      refinements=[Refinement(size=.04, radius=.14, center=(.875, .875, .3828125))],
                      beam_edges=[seam], element_policy="all-quad")
    if curved and not query_same_support_material_disjoint_interiors(
            m, m.handle("face", left), m.handle("face", right)):
        with pytest.raises(GeometryError, match="outside the proved strict arrangement"):
            generate_hybrid_mesh_result(m, **options)
        assert before == to_dict(m)
        pytest.xfail("ANYgeometry cannot establish the shared-support relation for the circular trim")
    result = generate_hybrid_mesh_result(m, **options)
    mesh = result.mesh
    assert to_dict(m) == before and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    nodes = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (left, right)]
    assert mesh.beams and nodes[0] & nodes[1] == {n for beam in mesh.beams.values() for n in beam}
    reports = mesh.hybrid_diagnostics["triangulation_backend_by_face"]
    assert reports.get(left, reports.get(str(left)))["material_grid_candidate"] == "annular"
    for use in loop:
        for node in mesh.nodes_of_edge[use.edge]:
            a, b, z = mesh.nodes[node]
            distance = np.hypot(a-x, b-y) if curved else abs(a-x)+abs(b-y)
            assert distance == pytest.approx(r, abs=1.e-12, rel=0.)
            assert z == pytest.approx(.5*a*b, abs=1.e-12, rel=0.)


def test_cancel_ring_physical_gate():
    m, _, _, joint = folded_opening(True)
    before = to_dict(m)
    stop = RuntimeError("stop during ring search")

    def cancel(stage):
        if stage == "material ring physical thresholds":
            raise stop

    with pytest.raises(RuntimeError) as exc:
        generate_hybrid_mesh_result(m, **request(
            order="linear", target_size=.13, geometry_approximation_error=.04,
            beam_edges=[joint], element_policy="all-quad", cancellation_check=cancel))
    assert exc.value is stop and before == to_dict(m)


def test_split_rim_gap_and_overlap_are_refused():
    from anymesher._material_rings import _rectangle
    edges = {1: np.array([[0., 0.], [.5, 0.]]), 2: np.array([[1., 0.], [.5, 0.]]),
             3: np.array([[1., 0.], [1., 1.]]), 4: np.array([[1., 1.], [0., 1.]]),
             5: np.array([[0., 1.], [0., 0.]])}
    assert [item[2:] for item in _rectangle(edges)[0]] == [(1, True), (2, False)]
    for direction in (0., 1.):
        edges[2][1, 0] = np.nextafter(.5, direction)
        assert _rectangle(edges) is None
