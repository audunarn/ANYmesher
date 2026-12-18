"""Transitions between a perforated panel and the bay beyond a stiffener."""
import math

import pytest
from anygeometry import EllipticArc, GeometryModel, OrientedEdge
from anygeometry.operations import trim_face
from anygeometry.surfaces import Plane

from anymesher import generate_automatic_mesh_result, hybrid
from anymesher.errors import MeshError
from anymesher.quad.opening_sizes import native_strip_minima, unaligned_rim
from anymesher.quad.options import QuadMeshingOptions
from test_barge_quality_recovery import POLICY, unavailable_q5


def _panel(kind, angle=0., width=.7, taper=0.):
    g = GeometryModel()
    plane = Plane((0., 0., 0.), (2.6+width, 0., 0.), (0., 2.5, 0.))
    a, b, c, d, e, f = g.add_points([(x, y, 0.) for x, y in (
        (0, 0), (2.6, 0), (2.6, 2.5), (0, 2.5), (2.6+width, 0), (2.6+width+taper, 2.5))])
    edge = g.add_line(c, b)
    foot = g.add_line(a, b)
    left = g.add_face((foot, edge, g.add_line(c, d), g.add_line(d, a)), surface=plane)
    ends = g.add_polyline((b, e, f, c))
    right = g.add_face((edge, *ends), surface=plane)
    co, si = math.cos(angle), math.sin(angle)

    def rotate(u, v):
        return (u*co-v*si, u*si+v*co, 0.)

    center = {"circle": (1.62, .99, 0.), "ellipse": (1.58, 1.05, 0.),
              "rectangle": (1.55, 1.02, 0.), "polygon": (1.65, 1.02, 0.)}[kind]

    def point(u, v):
        return tuple(x+y for x, y in zip(center, rotate(u, v)))

    if kind in ("rectangle", "polygon"):
        shape = ((-.53, -.36), (-.53, .36), (.53, .36), (.53, -.36))
        if kind == "polygon":
            shape = ((-.58, -.21), (-.43, .36), (.15, .48), (.58, .16), (.46, -.34), (-.16, -.48))
        corners = g.add_points([point(u, v) for u, v in shape])
        rim = g.add_polyline((*corners, corners[0]))
    else:
        rx, ry = (.52, .52) if kind == "circle" else (.62, .43)
        step = -math.pi/2

        def sample(i):
            return point(rx*math.cos(i*step), ry*math.sin(i*step))

        corners = g.add_points([sample(i) for i in range(4)])
        rim = []
        for i, start in enumerate(corners):
            end = corners[(i+1) % 4]
            if kind == "circle":
                rim.append(g.add_arc(start, g.add_point(*sample(i+.5)), end))
            else:
                rim.append(g.add_curve(start, end, EllipticArc(
                    center, rotate(rx, 0.), rotate(0., ry), i*step, step)))
    trim_face(g, left, [tuple(OrientedEdge(i, True) for i in rim)])
    return g, left, right, edge, foot, (ends[0], ends[2])


@pytest.mark.parametrize("kind,angle,strategy,size", [
    ("circle", 0., "smart_mapped", .374),
    ("rectangle", .32, "smart_mapped", .251),
    ("rectangle", .32, "native", .5),
    ("polygon", -.21, "smart_mapped", .249),
    ("polygon", -.21, "smart_mapped", .251),
])
def test_off_axis_web_preserves_both_sides(kind, angle, strategy, size, unavailable_q5):
    g, left, right, shared, foot, _ = _panel(kind, angle)
    revision = g.revision
    mesh = hybrid.generate_hybrid_mesh_result(
        g, target_size=size, strategy=strategy, layout_policy="adaptive",
        quad_options=QuadMeshingOptions(), beam_edges=(shared, foot), quality_options=POLICY).mesh
    assert not hybrid._element_growth(mesh, limit=1.5)[1]
    assert g.revision == revision
    assert set(mesh.nodes_of_edge[foot]) & set(mesh.nodes_of_edge[shared])
    chain = mesh.nodes_of_edge[shared]
    segments = {frozenset(pair) for pair in zip(chain, chain[1:])}
    for face in (left, right):
        sides = set()
        for cell in mesh.elements_of_face[face]:
            body = mesh.corners_of(cell)
            sides.update(frozenset(pair) for pair in zip(body, body[1:]+body[:1]))
        assert segments <= sides


def test_chart_axes_accept_axis_aligned_edges_and_ignore_roundoff():
    for angle, expected in ((0., False), (1.e-12, False), (-.23, True)):
        g, f, *_ = _panel("rectangle", angle)
        assert unaligned_rim(hybrid.PlanarQuadDomain.from_geometry(g, f)) == expected


@pytest.mark.parametrize("phase", [0., math.pi/4, -.26])
def test_arc_endpoints_cannot_anchor_a_grid_line(phase):
    g, f, *_ = _panel("circle", phase)
    domain = hybrid.PlanarQuadDomain.from_geometry(g, f)
    assert len(domain.curved_hole_edges) == 4
    assert unaligned_rim(domain)


@pytest.mark.parametrize("width,taper,extend", [(.7, 0., True), (.5, .46, False)])
def test_rim_extension_checks_full_depth_and_respects_pins(width, taper, extend):
    from anymesher.quad.opening_sizes import plan_opening_sizes
    from anymesher.refinement import SizeField

    g, left, right, edge, *_ = _panel("circle", width=width, taper=taper)
    domains = tuple(hybrid.PlanarQuadDomain.from_geometry(g, f) for f in (right, left))
    retry = hybrid._QuadQualityRecovery(
        frozenset({left}), 0, hybrid.StructuredMeshingOptions.create(POLICY))
    field, plan = plan_opening_sizes(g, domains, SizeField(g, .25), retry, None)
    assert left in plan and (right in plan) == extend
    registry = hybrid.BoundaryStationRegistry.for_domains(
        g, domains, .25, size_field=field, overrides={edge: 13}, _adaptive_independent_counts=True)
    assert registry.edge_divisions(edge) == 13


def test_native_analytic_opening_uses_both_transverse_edges():
    g, left, right, shared, foot, ends = _panel("ellipse", .39)
    result = generate_automatic_mesh_result(
        g, strategy="auto", target_size=.5, order="linear", beam_edges=(shared, foot),
        quality_options=POLICY)
    assert result.selected_method == "native" and result.status == "ready"
    assert not hybrid._element_growth(result.mesh, limit=1.5)[1]
    assert [len(result.mesh.nodes_of_edge[e]) for e in ends] == [3, 3]
    assert native_strip_minima(g, (right, left), .5, 1.5, None) == dict.fromkeys(ends, 2)
    assert not native_strip_minima(g, (right,), .5, 1.5, None)
    assert not native_strip_minima(g, (left, right), .5, 1.3, None)


def test_native_strip_cancel_and_explicit_pin(monkeypatch):
    g, left, right, _, _, ends = _panel("ellipse", .39)
    revision = g.revision
    with pytest.raises(MeshError, match="native:opening-strip cancelled"):
        native_strip_minima(g, (left, right), .5, 1.5, lambda phase: True)
    assert g.revision == revision
    from anymesher.quad import opening_sizes
    monkeypatch.setattr(opening_sizes, "native_strip_minima",
                        lambda *a: pytest.fail("must preserve explicit controls"))
    result = generate_automatic_mesh_result(
        g, strategy="auto", target_size=.5, order="linear", overrides=dict.fromkeys(ends, 1))
    assert [len(result.mesh.nodes_of_edge[e]) for e in ends] == [2, 2]
