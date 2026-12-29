"""Physical joints survive cancellation of working-only partition lines."""
import numpy as np
import pytest
from anygeometry import GeometryModel, to_dict
from anygeometry.generators import cylinder

from anymesher import generate_hybrid_mesh_result
from anymesher._planar_imprint import grade_lattice
from anymesher.quality import verify_mesh_quality

from _renumbering import check_renumbering


def _ring():
    g = GeometryModel()
    g.insert_model(cylinder(1., 2., origin=(0, 0, -1), axis=(0, 0, 1),
                            radial_direction=(1, 0, 0), circumferential_segments=8))
    deck = g.add_plate(g.add_points(((-1.5, -1.5, 0), (1.5, -1.5, 0),
                                     (1.5, 1.5, 0), (-1.5, 1.5, 0))))
    return g, deck


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_closed_joint_keeps_both_plate_sides_and_all_sector_stations(order):
    g, deck = _ring()
    before = to_dict(g)
    result = generate_hybrid_mesh_result(g, order=order, target_size=.5, element_policy="quad-first")
    assert to_dict(g) == before
    assert not result.connectivity.issues
    mesh = result.mesh
    assert mesh.hybrid_diagnostics["planar_imprint"]["regions"] == 2
    quality = verify_mesh_quality(mesh)
    if order == "quadratic":
        assert mesh.hybrid_diagnostics["planar_imprint"]["positive_mappings"] == len(mesh.shells)
    assert quality.ok
    assert quality.min_angle >= 20.
    shells = mesh.shells
    nodes = {f: {n for eid in mesh.elements_of_face[f] for n in shells[eid]} for f in g.faces}
    for sector in set(g.faces) - {deck}:
        joint = nodes[sector] & nodes[deck]
        assert len(joint) >= (5 if order == "quadratic" else 3)
        for n in joint:
            x, y, z = mesh.nodes[n]
            assert np.isclose(x*x + y*y, 1.) and np.isclose(z, 0.)


def test_cancel_plate_partition_keeps_source():
    g, _ = _ring()
    before = to_dict(g)
    stop = RuntimeError("cancel reassembly")

    def cancel(stage):
        if stage == "planar imprint partition":
            raise stop

    with pytest.raises(RuntimeError) as error:
        generate_hybrid_mesh_result(g, order="quadratic", target_size=.5,
                                    element_policy="quad-first", cancellation_check=cancel)
    assert error.value is stop
    assert to_dict(g) == before


def test_grading_respects_holes_and_cancellation():
    outer = np.array([[0., 0.], [.49, 0.], [.5, 0.], [.51, 0.], [1., 0.], [1., 1.], [0., 1.]])
    hole = np.array([[.4, .4], [.4, .6], [.6, .6], [.6, .4]])
    args = (outer, (hole,), np.empty((0, 2)), .5, 1000)
    seeds = grade_lattice(*args, None)
    assert len(seeds)
    assert ((seeds > 0.) & (seeds < 1.)).all()
    assert not ((seeds >= .4) & (seeds <= .6)).all(axis=1).any()
    with pytest.raises(RuntimeError, match="stop"):
        def stop(stage):
            raise RuntimeError("stop")
        grade_lattice(*args, stop)


def test_extrusion_contact_requires_owner_plan_and_unchanged_source():
    from anymesher.approximation_policy import _connected_native_extrusions
    from anymesher.errors import MeshError
    from test_material_region_integration import interior_cut_model, controls

    g, wall, plate = interior_cut_model()
    selected = (wall, plate)
    opts = dict(native_options=controls())
    assert not _connected_native_extrusions(g, selected, dict(opts, structural_preparation=False))
    assert not _connected_native_extrusions(g, selected, dict(opts, order="quadratic"))
    with pytest.raises(MeshError, match="owner intersection plan"):
        generate_hybrid_mesh_result(g, target_size=.5, _connected_extrusions=(wall,))

    def mutate(stage):
        if stage == "native extrusion contact classification":
            g.add_points(((10., 20., 30.),))

    with pytest.raises(MeshError, match="source changed"):
        generate_hybrid_mesh_result(g, target_size=.5, cancellation_check=mutate, **opts)


def _trimmed_joints(radii):
    from anygeometry import OrientedEdge
    from anygeometry.operations import trim_face

    g = GeometryModel()
    deck = g.add_plate(g.add_points(((-2., -2., 0.), (2., -2., 0.),
                                     (2., 2., 0.), (-2., 2., 0.))))
    pts = g.add_points(((-.2, -.2, 0.), (.2, -.2, 0.), (.2, .2, 0.), (-.2, .2, 0.)))
    trim_face(g, deck, (tuple(OrientedEdge(e, True) for e in g.add_polyline(pts, close=True)),))
    for radius in radii:
        g.insert_model(cylinder(radius, 2., origin=(0, 0, -1), axis=(0, 0, 1),
                                radial_direction=(1, 0, 0), circumferential_segments=8))
    return g, deck


@pytest.mark.parametrize("mode", ["graded", "mixed", "quad-first"])
def test_nested_trim_area_joint_ownership_and_refinement(mode):
    from anymesher.refinement import Refinement

    g, deck = _trimmed_joints((1., .5))
    before = to_dict(g)
    sectors = sorted(set(g.faces) - {deck})
    kwargs = {"element_policy": "quad-first", "order": "quadratic"}
    if mode == "mixed":
        kwargs.update(order="linear",
                      face_element_policies={deck: "all-quad", sectors[0]: "triangle-only"})
    if mode == "graded":
        kwargs.update(element_policy="all-quad", refinements=[
            Refinement(center=(1.55, 1.55, 0.), size=.12, radius=.52)])
    result = generate_hybrid_mesh_result(g, target_size=.4, **kwargs)
    assert to_dict(g) == before
    assert not result.connectivity.issues
    mesh = result.mesh
    plan = mesh.hybrid_diagnostics["planar_imprint"]
    assert plan["regions"] == 3
    assert plan["subdivided_regions"] == (0 if mode == "quad-first" else 3)
    assert verify_mesh_quality(mesh).ok
    check_renumbering(mesh)
    if mode == "mixed":
        assert set(mesh.elements_of_face[sectors[0]]) <= mesh.tris.keys()
        assert set(mesh.elements_of_face[deck]) <= mesh.quads.keys()
    if mode == "graded":
        assert not mesh.tris
        assert plan["positive_mappings"] == len(mesh.quads)
    elements = mesh.shells
    deck_nodes = {n for eid in mesh.elements_of_face[deck] for n in elements[eid]}
    for sector in sectors:
        sector_nodes = {n for eid in mesh.elements_of_face[sector] for n in elements[eid]}
        shared = deck_nodes & sector_nodes
        assert len(shared) >= (2 if mode == "mixed" else 3)
        assert all(abs(mesh.nodes[n][2]) < 1.e-12 for n in shared)
    area = 0.
    near, far = [], []
    for eid in mesh.elements_of_face[deck]:
        xy = np.array([mesh.nodes[n][:2] for n in mesh.corners_of(eid)])
        x, y = xy.T
        measure = .5 * (x @ np.roll(y, -1) - y @ np.roll(x, -1))
        assert measure > 0
        area += measure
        center = xy.mean(axis=0)
        assert np.max(np.abs(center)) >= .2
        if np.linalg.norm(center - 1.55) < .4:
            near.append(measure)
        if np.linalg.norm(center + 1.55) < .4:
            far.append(measure)
    assert area == pytest.approx(16.-.4**2, abs=1.e-10)
    if mode == "graded":
        assert near and far and np.median(near) < np.median(far)


def test_subdivision_cancellation_is_atomic():
    g, _ = _trimmed_joints((1.,))
    before = to_dict(g)
    stop = RuntimeError("stop on subdivision")

    def cancel(phase):
        if phase == "planar imprint quad subdivision":
            raise stop

    with pytest.raises(RuntimeError) as exc:
        generate_hybrid_mesh_result(g, element_policy="all-quad", target_size=.4,
                                    order="quadratic", cancellation_check=cancel)
    assert exc.value is stop
    assert to_dict(g) == before


def test_subdivision_refuses_missing_reversed_and_repeated_sides():
    from anymesher._planar_imprint import _require_coverage
    from anymesher.errors import MeshError

    quad = (0, 1, 2, 3)
    for cells in ([], [quad[::-1]], [quad, quad]):
        with pytest.raises(MeshError):
            _require_coverage(cells, (quad,), None)


@pytest.mark.parametrize("x,expected", [(0., 4), (.125, 4), (.5, 4), (1.5, 3)])
def test_open_web_and_closed_joint_keep_distinct_material_sides(x, expected):
    g, deck = _trimmed_joints((1.,))
    web = g.add_plate(g.add_points(((x, -2., -1.), (x, 2., -1.),
                                    (x, 2., 1.), (x, -2., 1.))))
    before = to_dict(g)
    options = dict(target_size=.4, order="quadratic",
                   element_policy="all-quad" if expected == 4 else "quad-first")
    if x == 0:
        # Exact R4 can refuse a ruling at a sector endpoint. Require that
        # refusal independently from the geometry owner before accepting it.
        from anygeometry import GeometryError, plan_intersections
        from anymesher.errors import MeshError
        try:
            plan_intersections(g, tuple(g.faces), policy="connect")
        except GeometryError as refusal:
            assert "ruling_count (published 1, exact 0)" in str(refusal)
            with pytest.raises(MeshError, match="ruling_count") as rejected:
                generate_hybrid_mesh_result(g, **options)
            assert str(rejected.value.__cause__) == str(refusal)
            assert to_dict(g) == before
            return
    result = generate_hybrid_mesh_result(g, **options)
    assert to_dict(g) == before
    assert not result.connectivity.issues
    mesh = result.mesh
    assert mesh.hybrid_diagnostics["planar_imprint"]["regions"] == expected
    assert verify_mesh_quality(mesh).ok
    shells = mesh.shells
    shared = set.intersection(*(
        {node for eid in mesh.elements_of_face[face] for node in shells[eid]}
        for face in (deck, web)))
    xyz = np.array([mesh.nodes[n] for n in shared])
    assert np.allclose(xyz[:, 0], x) and np.allclose(xyz[:, 2], 0.)
    assert min(xyz[:, 1]) == pytest.approx(-2.) and max(xyz[:, 1]) == pytest.approx(2.)
    if expected == 4:
        assert not mesh.tris
    if x == .125:
        assert mesh.hybrid_diagnostics['planar_imprint']['graded_chains'] > 0
    if abs(x) < .2:
        assert np.min(np.abs(xyz[:, 1])) >= .2 - 1.e-12


def test_free_boundary_beam_uses_the_refined_quadratic_shell_chain():
    from anymesher._joint_coverage import require_quadratic_beam_coverage

    g, deck = _trimmed_joints((1.,))
    edge = g.faces[deck].loop[0].edge
    g.add_member((edge,))
    result = generate_hybrid_mesh_result(g, target_size=.4, order="quadratic",
                                         element_policy="all-quad")
    mesh = result.mesh
    assert not result.connectivity.issues and not mesh.tris
    assert mesh.elements_of_edge[edge]
    require_quadratic_beam_coverage(g, mesh, [edge], [deck])


def test_locked_bad_quad_cannot_be_accepted_by_empty_repair_patch():
    from anymesher._planar_imprint import _repair_children
    from anymesher.errors import MeshError

    points = list(np.array([[0., 0.], [8., 0.], [8., 1.], [0., 1.]]))
    with pytest.raises(MeshError, match="1 unacceptable"):
        _repair_children(points, [(0, 1, 2, 3)], 4, None)
