"""One source publication for ordinary plates and curved material faces."""
from importlib.util import find_spec

import pytest
from anygeometry import OrientedEdge, Plane, to_dict, trim_face
from anymesher import generate_hybrid_mesh_result
from anymesher.material_source_transfer import _validated_curvilinear_reference_uv
from anymesher.quality import verify_mesh_quality
from nurbs_patch_fixtures import patch_model
from anymesher.refinement import Refinement
from test_material_holes import _check_coverage, holes_model
from test_qf_nurbs_s2_route import request


PLATE_HOLES = {"trimmed-plate": (3.25, .25, .5, .5), "graded": (3.23, .21, .38, .46)}


def assembly(kind, plate_support=None):
    if kind == "trimmed-support":
        m, surface = holes_model([(.25, .25, .5, .5)])
    else:
        m, surface = patch_model("warp_0.1")
    xyz = ((3., 0., 0.), (4., 0., 0.), (4., 1., 0.), (3., 1., 0.))
    corners = m.add_points(xyz)
    if plate_support is None:
        plate = m.add_plate(corners)
    else:
        rim = [m.add_line(corners[i], corners[(i+1)%4]) for i in range(4)]
        plate = m.add_face(rim, surface=plate_support)
    if kind in PLATE_HOLES:
        x, y, w, h = PLATE_HOLES[kind]
        points = m.add_points(((x, y, 0.), (x, y+h, 0.), (x+w, y+h, 0.), (x+w, y, 0.)))
        edges = [OrientedEdge(m.add_line(points[i], points[(i+1)%4]), True) for i in range(4)]
        trim_face(m, plate, (tuple(edges),))
    m.add_sheet((plate,))
    return m, surface, plate


@pytest.mark.parametrize("kind", ["plain", "trimmed-support", "trimmed-plate", "graded"])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_combined_source(kind, order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, surface, plate = assembly(kind)
    before = to_dict(m)
    options = {}
    if kind == "graded":
        options["refinements"] = [Refinement(size=.1, radius=.24, center=(3., 0., 0.))]
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.18 if options else .26, geometry_approximation_error=.04, **options,
        element_policy="all-quad"))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.boundary_registry.view.source is m
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    _check_coverage(m, surface, mesh, [(.25, .25, .5, .5)] if kind == "trimmed-support" else [], order)
    _check_coverage(m, plate, mesh, [PLATE_HOLES[kind]] if kind in PLATE_HOLES else [], order, plane=True)
    if options:
        assert mesh.hybrid_diagnostics["element_policy"]["faces"][plate]["method"] == "parametric-tensor"
    for f in (surface, plate):
        assert mesh.elements_of_face[f]
        assert all(len(mesh.quads[e]) == (4 if order == "linear" else 8)
                   for e in mesh.elements_of_face[f])


def folded_assembly(kind="plain", reverse=False, plate_support=None):
    m, surface, plate = assembly(kind, plate_support)
    edge = m.faces[plate].loop[1].edge
    source = m.edges[edge]
    a, b = m.add_points(((4., 0., 1.), (4., 1., 1.)))
    top = m.add_line(a, b)
    support = Plane((4., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    if reverse:
        support = Plane((4., 1., 1.), (0., -1., 0.), (0., 0., -1.))
    web = m.add_face([edge, m.add_line(source.end, b), top, m.add_line(a, source.start)], surface=support)
    m.add_sheet((web,))
    return m, surface, plate, web, edge


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_folded_assembly_with_beam(order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, surface, plate, web, edge = folded_assembly()
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.26, geometry_approximation_error=.04, beam_edges=[edge],
        element_policy="all-quad"))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.beams and set(mesh.elements_of_edge[edge]) == mesh.beams.keys()
    sides = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (plate, web)]
    assert sides[0] & sides[1] == {n for c in mesh.beams.values() for n in c}
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)


def test_unselected_web_prevents_mixed_generation():
    from anymesher._material_region_binding import generation_curvilinear_faces

    m, surface, plate, web, _ = folded_assembly()
    assert generation_curvilinear_faces(m, (surface, plate)) == (surface,)
    assert generation_curvilinear_faces(m, (surface, plate, web)) == (surface, plate, web)


@pytest.mark.parametrize("fault", ["missing", "skipped", "skew"])
def test_reject_incomplete_or_skew_plate_junction(fault):
    import numpy as np
    from anymesher._material_cut_grid import check_plane_junction
    from anymesher._parametric_tensor import ParametricTensorUnsupported
    from anymesher.core import MeshCore

    dx = .25 if fault == "skew" else 0.
    core = MeshCore(np.array([[0., 0., 0.], [1., 0., 0.], [1.+dx, 1., 0.], [dx, 1., 0.]]),
                    quadrilaterals=np.array([[0, 1, 2, 3]]))
    chains = {7: [10, {"missing": 99, "skipped": 12, "skew": 11}[fault]]}
    with pytest.raises(ParametricTensorUnsupported, match="shared plate boundary"):
        check_plane_junction(core, {i: 10+i for i in range(4)}, chains, {7})


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("reverse", [False, True])
def test_graded_opening_at_fold(order, reverse):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, _, plate, web, edge = folded_assembly("graded", reverse)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.18, geometry_approximation_error=.04,
        refinements=[Refinement(size=.1, radius=.24, center=(3., 0., 0.))],
        beam_edges=[edge], element_policy="all-quad"))
    mesh = result.mesh
    assert to_dict(m) == before and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    _check_coverage(m, plate, mesh, [PLATE_HOLES["graded"]], order, plane=True)
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    sides = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (plate, web)]
    assert sides[0] & sides[1] == {n for c in mesh.beams.values() for n in c}
    assert mesh.beams
    for f in (plate, web):
        assert mesh.hybrid_diagnostics["element_policy"]["faces"][f]["method"] == "parametric-tensor"


def test_cancel_shared_plate_layout():
    m, _, _, _, edge = folded_assembly("graded")
    before = to_dict(m)
    stop = RuntimeError("stop")

    def cancel(stage):
        if stage == "shared plate station balance":
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, **request(
            target_size=.18, beam_edges=[edge], element_policy="all-quad",
            cancellation_check=cancel, geometry_approximation_error=.04))
    assert caught.value is stop and before == to_dict(m)


@pytest.mark.parametrize("order", ["linear","quadratic"])
def test_continuous_fold(order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, _, plate, web, edge = folded_assembly("graded", True)
    top = m.faces[web].loop[2].edge
    c, d = m.add_points(((5.,0.,1.), (5.,1.,1.)))
    a, b = m.edges[top].start, m.edges[top].end
    flange = m.add_face([top, m.add_line(b,d), m.add_line(c,d), m.add_line(c,a)],
                         surface=Plane((6.,-2.,1.), (2.,0.,0.), (0.,.5,0.)))
    m.add_sheet((flange,))
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.18, geometry_approximation_error=.04,
        refinements=[Refinement(size=.1, radius=.24, center=(3., 0., 0.)),
                     Refinement(size=.09, radius=.25, center=(5.,1.,1.))],
        beam_edges=[edge,top], element_policy="all-quad"))
    mesh = result.mesh
    assert to_dict(m) == before and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    _check_coverage(m, plate, mesh, [PLATE_HOLES["graded"]], order, plane=True)
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    for e, pair in [(edge, (plate,web)), (top, (web,flange))]:
        sides = [{n for el in mesh.elements_of_face[f] for n in mesh.shells[el]} for f in pair]
        assert mesh.elements_of_edge[e]
        assert sides[0] & sides[1] == {n for beam in mesh.elements_of_edge[e] for n in mesh.beams[beam]}
    for f in (plate, web, flange):
        assert mesh.hybrid_diagnostics["element_policy"]["faces"][f]["method"] == "parametric-tensor"


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("basis", ["rotated", "skew"])
def test_fold_independent_of_plane_coordinates(order, basis):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    v = (-1., 1., 0.) if basis == "rotated" else (0., 1., 0.)
    support = Plane((2., -1., 0.), (1., 1., 0.), v)
    m, _, plate, web, edge = folded_assembly("graded", True, support)
    before = to_dict(m)
    from anygeometry.errors import GeometryError
    try:
        result = generate_hybrid_mesh_result(m, **request(
            order=order, target_size=.18, geometry_approximation_error=.04,
            refinements=[Refinement(size=.1, radius=.24, center=(3., 0., 0.))],
            certification_mode="strict", beam_edges=[edge], element_policy="all-quad"))
    except GeometryError as error:
        if (order != "quadratic" or str(error) !=
                "quadratic boundary midside is not a monotone point of its straight source side"):
            raise
        assert before == to_dict(m)
        # Current Plane.local_uv and exact source vertices can disagree even
        # at binary eighths. Exercise the full assertion path as soon as the
        # geometry provider can certify the literal triples.
        pytest.xfail(f"ANYgeometry plane chord UVs fail exact collinearity on {basis} chart")
    mesh = result.mesh
    assert result.certifiable and to_dict(m) == before and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    _check_coverage(m, plate, mesh, [PLATE_HOLES["graded"]], order, plane=True)
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    sides = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (plate, web)]
    assert mesh.beams and sides[0] & sides[1] == {n for c in mesh.beams.values() for n in c}
    for face in (plate, web):
        assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_diagonal_plate_and_opening(order):
    import numpy as np
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, _ = patch_model("warp_0.1")
    vertices = m.add_points(((4, 0, 0), (5, 1, 0), (4, 2, 0), (3, 1, 0)))
    edges = [m.add_line(vertices[i], vertices[(i+1)%4]) for i in range(4)]
    plate = m.add_face(edges, surface=Plane((4., 0., 0.), (1., 0., 0.), (0., 1., 0.)))
    points = m.add_points(((4., .5, 0.), (3.5, 1., 0.), (4., 1.5, 0.), (4.5, 1., 0.)))
    hole = tuple(OrientedEdge(m.add_line(points[i], points[(i+1)%4]), True) for i in range(4))
    trim_face(m, plate, (hole,))
    m.add_sheet((plate,))
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.24, geometry_approximation_error=.04,
        refinements=[Refinement(size=.14, radius=.32, center=(4., 0., 0.))],
        certification_mode="strict", element_policy="all-quad"))
    mesh = result.mesh
    assert result.certifiable and before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert set(_validated_curvilinear_reference_uv(m, mesh)) == set(mesh.shells)
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][plate]["method"] == "parametric-tensor"
    area = 0.
    for element in mesh.elements_of_face[plate]:
        body = mesh.quads[element]
        assert len(body) == (8 if order == "quadratic" else 4)
        x, y, z = np.array([mesh.nodes[n] for n in body[:4]]).T
        assert np.all(z == 0.) and abs(x.mean()-4.)+abs(y.mean()-1.) > .5
        signed = .5*(x @ np.roll(y, -1) - y @ np.roll(x, -1))
        assert signed > 0.
        area += signed
    assert area == pytest.approx(1.5, abs=1.e-12, rel=0.)
