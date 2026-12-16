from math import cos, sin, pi, hypot
from statistics import median

import pytest
from anygeometry import Cylinder, GeometryModel, OrientedEdge, to_dict
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc
from anymesher import MeshError, generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement


def _oblique_shell(*, saddle=False, closed=True):
    m = GeometryModel()
    pitch = pi/4
    angles = [i*pitch for i in range(8 if closed else 2)]
    low = m.add_points([(cos(a), sin(a), .25*sin(a)) for a in angles])
    high = m.add_points([(cos(a), sin(a), 2+(2.25-sin(a)**2)**.5 if saddle else 3+.5*cos(a)) for a in angles])
    lines = [m.add_line(b, a) if i%2 else m.add_line(a, b)
             for i, (a, b) in enumerate(zip(low, high))]
    faces = []
    for i, a in enumerate(angles if closed else angles[:1]):
        j = (i+1)%8
        bottom = m.add_curve(low[i], low[j], EllipticArc(
            (0., 0., 0.), (1., 0., 0.), (0., 1., .25), a, pitch))
        surface = Cylinder((0., 0., -1.), (0., 0., 1.), (1., 0., 0.), 1., 5., a, pitch)
        if saddle:
            other = Cylinder((-2., 0., 2.), (1., 0., 0.), (0., 1., 0.), 1.5, 4., 0., pi)
            cut = CylinderIntersectionCurve(surface, other, a, pitch, 1)
        else:
            cut = EllipticArc((0., 0., 3.), (1., 0., .5), (0., 1., 0.), a, pitch)
        top = m.add_curve(high[i], high[j], cut)
        loop = (OrientedEdge(bottom, True), OrientedEdge(lines[j], j%2 == 0),
                OrientedEdge(top, False), OrientedEdge(lines[i], i%2 == 1))
        start = i%4
        faces.append(m.add_face_from_loop(loop[start:]+loop[:start], surface=surface))
    m.add_sheet(tuple(faces))
    return m, lines


@pytest.mark.parametrize("order,graded", [("linear", False), ("quadratic", True)])
def test_oblique_periodic_assembly(order, graded):
    m, lines = _oblique_shell()
    before = to_dict(m)
    controls = [Refinement(size=.14, radius=.41, center=(1, 0, 1.5))] if graded else []
    stages = set()
    result = generate_hybrid_mesh_result(
        m, target_size=.32, order=order, element_policy="all-quad",
        refinements=controls, cancellation_check=stages.add)
    mesh = result.mesh
    assert "quad-first:strip-validation" in stages
    assert to_dict(m) == before and mesh.quads and not mesh.tris
    quality = verify_mesh_quality(mesh)
    assert quality.ok and quality.max_warp < 1.e-10 and quality.min_angle > 50
    assert max(abs(hypot(x, y)-1) for x, y, z in mesh.nodes.values()) < 1.e-10
    assert len({len(mesh.nodes_of_edge[e]) for e in lines}) == 1
    for e in m.edges:
        chain = mesh.nodes_of_edge[e]
        for face in m.faces_using_edge(e):
            assert set(chain) <= {n for cell in mesh.elements_of_face[face] for n in mesh.shells[cell]}
        if e not in lines:
            for n in chain:
                x, y, z = mesh.nodes[n]
                assert abs(z - (.25*y if z < 1 else 3+.5*x)) < 1.e-10
    if graded:
        z = sorted(mesh.nodes[n][2] for n in mesh.nodes_of_edge[lines[0]])
        gaps = [(b-a, abs((a+b)/2-1.5)) for a, b in zip(z, z[1:])]
        assert median(h for h, r in gaps if r < .35) < .8*median(h for h, r in gaps if r > 1)


def test_saddle_source_station_round_trip():
    m, _ = _oblique_shell(saddle=True, closed=False)
    before = to_dict(m)
    mesh = generate_hybrid_mesh_result(
        m, target_size=.32, order="quadratic", element_policy="all-quad").mesh
    assert to_dict(m) == before and mesh.quads and not mesh.tris
    assert verify_mesh_quality(mesh).ok
    cut, = (e for e in m.edges if isinstance(m.edges[e].curve, CylinderIntersectionCurve))
    assert len(mesh.nodes_of_edge[cut]) >= 7
    for n in mesh.nodes_of_edge[cut]:
        x, y, z = mesh.nodes[n]
        assert abs(y*y+(z-2)**2-2.25) < 1.e-10 and abs(x*x+y*y-1) < 1.e-10


def test_oblique_strip_cancellation():
    m, _ = _oblique_shell(closed=False)
    before = to_dict(m)
    stop = MeshError("stop strip validation")

    def cancel(stage):
        if stage == "quad-first:strip-validation":
            raise stop

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(
            m, target_size=.32, element_policy="all-quad", cancellation_check=cancel)
    assert caught.value is stop and to_dict(m) == before


def test_oblique_strict_respects_owner():
    m, _ = _oblique_shell()
    before = to_dict(m)
    audit = m.strict_audit()
    opts = dict(target_size=.32, element_policy="all-quad", certification_mode="strict")
    if audit.certifiable:
        assert generate_hybrid_mesh_result(m, **opts).certifiable
    else:
        assert audit.issues and all(i.code.value == "spatial_index_inconsistent" for i in audit.issues)
        with pytest.raises(MeshError, match="strict geometry certification"):
            generate_hybrid_mesh_result(m, **opts)
    assert to_dict(m) == before


def test_quadratic_corners_project_once_per_chart(monkeypatch):
    from anymesher.quad.domain import CylindricalQuadDomain

    from test_curved_native_qualification import _model_face
    m, face, _ = _model_face("cylinder")
    m.add_sheet((face,))
    calls = []
    project = CylindricalQuadDomain.project_many

    def record(self, points):
        result = project(self, points)
        calls.extend((self.face_id, tuple(point)) for point in points)
        return result

    monkeypatch.setattr(CylindricalQuadDomain, "project_many", record)
    mesh = generate_hybrid_mesh_result(
        m, target_size=.23, order="quadratic", element_policy="all-quad").mesh
    assert calls and len(calls) == len(set(calls))
    # Final verification must still project every non-boundary midside.
    boundary = {n for chain in mesh.nodes_of_edge.values() for n in chain}
    interior = {n for body in mesh.quads.values() for n in body[4:]} - boundary
    corners = {n for body in mesh.quads.values() for n in body[:4]} - boundary
    assert corners and interior
    assert {(face, tuple(mesh.nodes[n])) for n in corners | interior} <= set(calls)


@pytest.mark.parametrize("corrupt", [False, True])
def test_owner_material_receipt_and_independent_midside_checks(monkeypatch, corrupt):
    import anygeometry
    import numpy as np

    m, _ = _oblique_shell(saddle=True, closed=False)
    before = to_dict(m)
    from anymesher.quad.domain import CylindricalQuadDomain
    projected = []
    project = CylindricalQuadDomain.project_many

    def observe_projection(self, points):
        result = project(self, points)
        projected.extend(tuple(point) for point in points)
        return result

    monkeypatch.setattr(CylindricalQuadDomain, "project_many", observe_projection)
    checked = []
    evaluate = anygeometry.evaluate_trimmed_surface_chart

    def observe(*args, **kwargs):
        rows = evaluate(*args, **kwargs)
        if kwargs.get("require_material"):
            checked.extend(rows)
            if corrupt:
                return rows + .001
        return rows

    monkeypatch.setattr(anygeometry, "evaluate_trimmed_surface_chart", observe)
    opts = dict(target_size=.32, order="quadratic", element_policy="all-quad")
    if corrupt:
        with pytest.raises(MeshError, match="material evaluation disagrees"):
            generate_hybrid_mesh_result(m, **opts)
    else:
        mesh = generate_hybrid_mesh_result(m, **opts).mesh
        boundary = {n for chain in mesh.nodes_of_edge.values() for n in chain}
        interior = {n for body in mesh.quads.values() for n in body[4:]} - boundary
        assert interior and checked
        assert {tuple(mesh.nodes[n]) for n in interior} <= set(projected)
        for chain in mesh.nodes_of_edge.values():
            for node in chain[::2]:
                assert np.min(np.linalg.norm(np.asarray(checked)-mesh.nodes[node], axis=1)) < 1.e-12
    assert to_dict(m) == before


def test_oblique_periodic_seam_carries_quadratic_beam():
    m, lines = _oblique_shell()
    before = to_dict(m)
    result = generate_hybrid_mesh_result(
        m, target_size=.32, order="quadratic", element_policy="all-quad",
        beam_edges=[lines[0]], refinements=[
            Refinement(size=.14, radius=.41, center=(1, 0, 1.5))])
    mesh = result.mesh
    assert mesh.beams and mesh.quads and not mesh.tris
    assert verify_mesh_quality(mesh).ok and to_dict(m) == before
    assert not result.connectivity.issues
    nodes = set(mesh.nodes_of_edge[lines[0]])
    assert {n for e in mesh.elements_of_edge[lines[0]] for n in mesh.beams[e]} == nodes
    owners = m.faces_using_edge(lines[0])
    assert len(owners) == 2
    for face in owners:
        assert nodes <= {n for e in mesh.elements_of_face[face] for n in mesh.quads[e]}


def test_closed_saddle_matches_independent_owner_plan():
    from anygeometry import GeometryError, plan_intersections

    m, lines = _oblique_shell(saddle=True)
    before = to_dict(m)
    options = dict(target_size=.32, order="quadratic", element_policy="all-quad",
                   refinements=[Refinement(size=.14, radius=.41, center=(1, 0, 1.5))])
    try:
        plan_intersections(m, tuple(m.faces), policy="connect")
    except GeometryError as refusal:
        assert "partial_trim_source" in str(refusal)
        with pytest.raises(MeshError, match="partial_trim_source") as rejected:
            generate_hybrid_mesh_result(m, **options)
        assert str(rejected.value.__cause__) == str(refusal)
        assert to_dict(m) == before
        return

    result = generate_hybrid_mesh_result(m, **options)
    mesh = result.mesh
    assert to_dict(m) == before and mesh.quads and not mesh.tris
    assert verify_mesh_quality(mesh).ok
    for edge in lines:
        owners = m.faces_using_edge(edge)
        assert len(owners) == 2
        chain = mesh.nodes_of_edge[edge]
        for face in owners:
            # Require every B3-shaped side, in either direction, including
            # its shared midside. A shell-only result has no beam report.
            sides = set()
            for e in mesh.elements_of_face[face]:
                q = mesh.quads[e]
                for i in range(4):
                    sides.add((q[i], q[4+i], q[(i+1)%4]))
            for i in range(0, len(chain)-1, 2):
                side = tuple(chain[i:i+3])
                assert side in sides or side[::-1] in sides
    for edge in m.edges:
        if isinstance(m.edges[edge].curve, CylinderIntersectionCurve):
            for node in mesh.nodes_of_edge[edge]:
                x, y, z = mesh.nodes[node]
                assert z > 2 and abs(y*y+(z-2)**2-2.25) < 1.e-10
                assert abs(x*x+y*y-1) < 1.e-10
