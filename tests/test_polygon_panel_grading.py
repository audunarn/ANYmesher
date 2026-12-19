"""Grid fitting must preserve source segments, including concave material."""
import math

import numpy as np
import pytest
from anygeometry import GeometryModel, OrientedEdge, to_dict
from anygeometry.entities import EntityRef
from anygeometry.surfaces import Plane

from anymesher import hybrid
from anymesher._regional_quad_reports import _smart_mapped_fields
from anymesher.errors import MeshError
from anymesher.quad._polygon_chart import logical_outline, needs_fitted_rows
from anymesher.quad.boundary import BoundaryStationRegistry
from anymesher.quad.options import QuadMeshingOptions
from anymesher.refinement import SizeField, size_override
from test_barge_quality_recovery import POLICY, unavailable_q5


def _panel(outline, attached=False):
    g = GeometryModel()
    a = np.array([.6, .8, 0.])
    b = np.array([-.64, .48, .6])
    origin = np.array([2., -3., 4.])
    support = Plane(tuple(origin), tuple(5*a), tuple(3*b))
    vertices = {}
    edges = {}

    def face(points):
        uses = []
        for x, y in points:
            if (x, y) not in vertices:
                vertices[x, y] = g.add_point(*(origin+x*a+y*b))
        for start, end in zip(points, points[1:]+points[:1]):
            if (end, start) in edges:
                uses.append(OrientedEdge(edges[end, start], False))
            else:
                e = g.add_line(vertices[start], vertices[end])
                edges[start, end] = e
                uses.append(OrientedEdge(e, True))
        return g.add_face_from_loop(tuple(uses), surface=support)

    first = face(outline)
    if attached:
        face([(2., 0.), (3.55, 0.), (3.55, 2.), (2., 2.)])
    g.add_sheet(list(g.faces))
    return g, first


NOTCH = [(0., 0.), (2., 0.), (2., 2.), (1.5, 2.), (1.43, 1.18),
         (.60, 1.1), (.54, 2.), (0., 2.)]
BENT = [(0., 0.), (2., 0.), (2., 2.), (1.1, 2.22), (0., 2.)]
TAPER = [(0., 0.), (2., 0.), (2., 2.), (.25, 2.2)]


@pytest.mark.parametrize("strategy", ["smart_mapped", "native"])
@pytest.mark.parametrize("outline,attached", [
    (NOTCH, False), (NOTCH, True), (BENT, True), (TAPER, True), (TAPER, False),
    (NOTCH, "uniform"), (BENT, "uniform"), (TAPER, "uniform"),
    (NOTCH[4:] + NOTCH[:4], False), (list(reversed(NOTCH)), False),
])
def test_material_and_edge_identity(outline, attached, strategy, unavailable_q5):
    g, first = _panel(outline, attached)
    before = to_dict(g)
    controls = [size_override(EntityRef("face", first), .18)] if attached is True else []
    mesh = hybrid.generate_hybrid_mesh_result(
        g, target_size=.31, strategy=strategy, layout_policy="adaptive",
        refinements=controls, quality_options=POLICY, quad_options=QuadMeshingOptions()).mesh
    assert to_dict(g) == before
    assert mesh.quads and not mesh.tris
    assert not hybrid._element_growth(mesh, limit=1.5)[1]
    if strategy == "smart_mapped":
        report = _smart_mapped_fields(mesh.hybrid_diagnostics)["smart_mapped"]
        proof = report["per_face"][0]["prototype_diagnostics"]
        assert proof["exact_coverage"] and proof["repair_scope"] == "shared_surface_grid"
        if len(outline) == 8:
            assert proof["background_cells"] > proof["retained_quads"]
    x, y = np.asarray(outline).T
    expected = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))/2
    for face in g.faces:
        incidence = {}
        area = 0.
        for cell in mesh.elements_of_face[face]:
            body = mesh.corners_of(cell)
            pts = np.array([mesh.nodes[n] for n in body])
            area += np.linalg.norm(np.cross(pts[1]-pts[3], pts[2]-pts[0]))/2
            for a, b in zip(body, body[1:]+body[:1]):
                side = frozenset((a, b))
                incidence[side] = incidence.get(side, 0) + 1
        assert math.isclose(area, expected if face == first else 3.1, rel_tol=1.e-11)
        boundary = set()
        for use in g.faces[face].loop:
            chain = mesh.nodes_of_edge[use.edge]
            boundary.update(frozenset(pair) for pair in zip(chain, chain[1:]))
        assert {e for e, n in incidence.items() if n == 1} == boundary
        assert set(incidence.values()) <= {1, 2}


def _registry(g, **options):
    domains = [hybrid.PlanarQuadDomain.from_geometry(g, f) for f in g.faces]
    return BoundaryStationRegistry.for_domains(
        g, domains, .3, size_field=SizeField(g, .3), _adaptive_independent_counts=True,
        _transition_budget=4096, **options)


def test_uniform_public_budget_fits_only_the_nonaffine_owner(monkeypatch, unavailable_q5):
    from anymesher.quad._polygon_chart import PolygonChart

    g, first = _panel(BENT, attached=True)
    fitted = set()
    original = PolygonChart.__init__

    def record(self, domain, layout, check):
        fitted.add(domain.face_id)
        original(self, domain, layout, check)

    monkeypatch.setattr(PolygonChart, "__init__", record)
    hybrid.generate_hybrid_mesh_result(
        g, target_size=.31, strategy="native", layout_policy="adaptive",
        quality_options=POLICY, quad_options=QuadMeshingOptions())
    assert fitted == {first}


def test_uniform_fit_declines_disconnected_selection():
    g, _ = _panel(BENT, attached=True)
    points = g.add_points([(10, 0, 0), (11, 0, 0), (11, 1, 0), (10, 1, 0)])
    edges = tuple(g.add_line(a, b) for a, b in zip(points, points[1:]+points[:1]))
    g.add_face(edges, surface=Plane((10, 0, 0), (1, 0, 0), (0, 1, 0)))
    assert not _registry(g).cut_grids


def test_polygon_controls_and_interruption():
    g, f = _panel(NOTCH)
    edge = g.faces[f].loop[0].edge
    pinned = _registry(g, overrides={edge: 11})
    assert not pinned.cut_grids and pinned.divisions[edge] == 11
    literal = _registry(g, _canonical_stations={edge: (0., .15, 1.)})
    assert not literal.cut_grids and literal.chains[edge][1].parameter == .15
    before = to_dict(g)

    def cancel(stage):
        if stage == "quad-first:polygon-interpolation":
            raise RuntimeError("stop interpolation")

    with pytest.raises(RuntimeError, match="stop interpolation"):
        _registry(g, _cancellation_check=cancel)
    assert to_dict(g) == before


def test_tiny_step_falls_back_without_propagating_slivers():
    g, _ = _panel([(0., 0.), (2., 0.), (2., 2.), (1., 2.), (1., 1.9999), (0., 1.9999)])
    registry = _registry(g)
    assert not registry.cut_grids and not registry.graded_faces
    assert max(registry.divisions.values()) < 12


@pytest.mark.parametrize("points", [
    [(0, 0), (2, 0), (2, 2), (1, 2), (1.3, 1.95), (0, 1.8)],
    [(0, 0), (2, 0), (2, 2), (2, 2), (0, 2)],
    [(0, 0), (2, 0), (2, 2), (0, 2), (0, 1), (3, 1), (3, -1), (0, -1)],
])
def test_degenerate_or_crossing_outline_declines(points):
    assert logical_outline(np.asarray(points, dtype=float)) is None


def test_outline_limit_and_reversing_rows():
    # A deep V is a simple outline, but its projected sides would go
    # down and back along the same column.
    dart = np.array([(0., 0.), (2., 0.), (2., 2.), (1., .5), (0., 2.)])
    assert logical_outline(dart) is None
    square = np.array([[0., 0.], [2., 0.], [2., 2.], [0., 2.]])
    split = np.vstack([np.linspace(a, b, 16, endpoint=False)
                       for a, b in zip(square, np.roll(square, -1, axis=0))])
    assert logical_outline(split) is not None
    assert logical_outline(np.insert(split, 1, [.0625, 0.], axis=0)) is None
    g, f = _panel(list(map(tuple, square)))
    assert not needs_fitted_rows(hybrid.PlanarQuadDomain.from_geometry(g, f))
    g, f = _panel(TAPER)
    assert needs_fitted_rows(hybrid.PlanarQuadDomain.from_geometry(g, f))


def test_grid_indices_follow_material_and_decline_wrong_stations():
    from anymesher._smart_mapped_prototype import build_smart_mapped

    g, f = _panel([(0., 0.), (3., 0.), (3., 1.8), (1.2, 1.8), (1.2, .9), (0., .9)])
    registry = _registry(g)
    assert registry.graded_faces == {f}
    grid = registry.cut_grids[f]
    loop, = grid.loops
    outer = grid.chart[loop[:, 1], loop[:, 0]]
    prototype = build_smart_mapped(outer, target_size=.3, _transition=grid)
    proof = prototype.diagnostics
    ny, nx = proof["grid_shape"]
    assert nx != ny and (ny+1, nx+1) == grid.chart.shape[:2]
    retained = proof["retained_grid_indices"]
    assert len(retained) == len(set(retained)) == len(prototype.quads) < nx*ny
    for (i, j), quad in zip(retained, prototype.quads):
        assert 0 <= i < nx and 0 <= j < ny
        np.testing.assert_allclose(prototype.points[quad], grid.chart[
            [j, j, j+1, j+1], [i, i+1, i+1, i]], atol=1.e-12)
    changed = outer.copy()
    changed[1] += .01*(outer[2]-outer[1])
    with pytest.raises(MeshError, match="does not match registered stations"):
        build_smart_mapped(changed, target_size=.3, _transition=grid)


@pytest.mark.parametrize("phase", [
    "quad-first:surface-stations", "quad-first:surface-quality", "quad-first:chart-grid-cells",
])
def test_cancel_during_grid_assembly(phase, unavailable_q5):
    g, _ = _panel(NOTCH)
    before = to_dict(g)

    def stop(stage):
        if stage == phase:
            raise RuntimeError("stopped at " + phase)

    with pytest.raises(RuntimeError, match=phase):
        hybrid.generate_hybrid_mesh_result(
            g, target_size=.3, strategy="native", layout_policy="adaptive",
            quality_options=POLICY, quad_options=QuadMeshingOptions(), cancellation_check=stop)
    assert to_dict(g) == before


def test_uniform_neighbors_coordinate_unless_pinned():
    from anymesher.recovery import _local_panel_rejection

    g, f = _panel(BENT, attached=True)
    assert set(_registry(g).cut_grids) == set(g.faces)
    error = MeshError("explicit quality rejection")
    error._requested_quality_rejection = True
    error._quality_report = {"growth_violation_count": 1}
    options = dict(quality_options=POLICY, refinements=[size_override(EntityRef("face", f), .18)])
    assert _local_panel_rejection(g, options, error)
    assert _local_panel_rejection(g, dict(options, face_ids=(f,)), error)
    pin = g.faces[f].loop[0].edge
    assert not _registry(g, overrides={pin: 8}).cut_grids
    assert not _local_panel_rejection(g, dict(options, overrides={pin: 8}), error)
    assert not _local_panel_rejection(g, dict(options, beam_edges=(pin,)), error)
