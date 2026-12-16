"""Public admission and scale regressions for the general surface mesher."""
import json
from pathlib import Path

import anygeometry as g
import pytest

import anymesher as m
from anymesher._joint_coverage import JointCoverageError
from anymesher.quad.front import classify
from anymesher.quad.state import QuadMeshState
from anymesher.quad.validate import validate_planar_quad_result


def plates(count=1):
    model = g.GeometryModel()
    points = model.add_points([(i, j, 0) for i in range(count+1) for j in (0, 1)])
    sides = [model.add_line(points[i], points[i+1]) for i in range(0, len(points), 2)]
    faces = [model.add_face([model.add_line(points[i], points[i+2]), sides[i//2+1],
                             model.add_line(points[i+3], points[i+1]), sides[i//2]])
             for i in range(0, count*2, 2)]
    return model, faces


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("owners", [(1,), (2,), (1, 2)])
@pytest.mark.parametrize("mode", ["none", "strict"])
def test_saved_joint(order, owners, mode):
    if not hasattr(g.GeometryModel, "interior_edges_for_face"):
        pytest.skip("geometry provider predates persistent interior joints")
    model = g.from_dict(json.loads(Path(__file__).with_name("r4_interior_joint.json").read_text()))
    before = g.to_dict(model)
    for generate in (m.generate_hybrid_mesh_result, m.generate_automatic_mesh_result):
        with pytest.raises(JointCoverageError, match="edge 9.*faces") as exc:
            generate(model, target_size=1., face_ids=iter(owners), quad_options=m.QuadMeshingOptions(),
                     structural_preparation=False, order=order, certification_mode=mode)
        assert str(list(owners)) in str(exc.value)
    assert before == g.to_dict(model)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_strict_quad_audit(order, monkeypatch):
    model, _ = plates()
    result = m.generate_hybrid_mesh_result(model, target_size=.5, quad_options=m.QuadMeshingOptions(),
                                           certification_mode="strict", order=order)
    assert result.certifiable and result.audit_report.certifiable
    assert result.audit_report.revision == model.revision
    monkeypatch.setattr(g.GeometryModel, "strict_audit", lambda *a, **kw: None)
    with pytest.raises(m.MeshError, match="current source audit"):
        m.generate_hybrid_mesh_result(model, target_size=.5, quad_options=m.QuadMeshingOptions(),
                                      certification_mode="strict", order=order)


@pytest.mark.parametrize("origin,length", [(0., 1.e-6), (1.e9, 1.)])
def test_local_square(origin, length):
    x, y = origin, origin + length
    state = QuadMeshState(nodes={0:(x,x), 1:(y,x), 2:(y,y), 3:(x,y)},
                          cells={0:(0,1,2), 1:(0,2,3)},
                          initial_front=[(0,1),(1,2),(2,3),(0,3)])
    classify(state, (0,1), 0, 1)
    validate_planar_quad_result(state, reference_area=length**2)
    with pytest.raises(m.MeshError, match="area sum"):
        validate_planar_quad_result(state, reference_area=2*length**2)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_connected_policies(order):
    model, (a, b, c) = plates(3)
    result = m.generate_hybrid_mesh_result(
        model, target_size=.5, order=order, element_policy="quad-first",
        face_element_policies={a:"all-quad", c:"triangle-only"})
    mesh = result.mesh
    report = mesh.hybrid_diagnostics["element_policy"]
    assert not report["fallback_faces"]
    assert report["faces"][a]["quad_area_fraction"] == 1
    assert report["faces"][c]["quad_area_fraction"] == 0
    nodes = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in (a,b,c)]
    assert len(nodes[0] & nodes[1]) == len(nodes[1] & nodes[2]) == (5 if order == "quadratic" else 3)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_triangle_fallback(order, monkeypatch):
    import anymesher.hybrid as h
    model, (face,) = plates()

    def reject(*args, **kwargs):
        raise h.QuadQualityRejected("forced quality refusal")

    monkeypatch.setattr(h, "_quad_first_execute_faces", reject)
    result = m.generate_hybrid_mesh_result(
        model, target_size=.5, order=order, element_policy="quad-first")
    mesh = result.mesh
    report = mesh.hybrid_diagnostics["element_policy"]
    assert report["fallback_faces"] == [face]
    assert report["faces"][face]["reason"] == "forced quality refusal"
    assert not mesh.quads and mesh.tris
    assert all(len(t) == (6 if order == "quadratic" else 3) for t in mesh.tris.values())
    with pytest.raises(h.QuadQualityRejected):
        m.generate_hybrid_mesh_result(model, target_size=.5, element_policy="all-quad")


def test_selected_plate_after_reload():
    if not hasattr(g.GeometryModel, "interior_edges_for_face"):
        pytest.skip("geometry provider predates persistent interior joints")
    model = g.from_dict(json.loads(Path(__file__).with_name("r4_interior_joint.json").read_text()))
    other = model.add_plate(model.add_points([(12,0,0),(13,0,0),(13,1,0),(12,1,0)]))
    result = m.generate_hybrid_mesh_result(model, target_size=.5, face_ids=[other],
                                          quad_options=m.QuadMeshingOptions())
    assert result.mesh.quads
    result = m.generate_hybrid_mesh_result(model, target_size=1., face_ids=[2],
                                          strategy="native", structural_preparation=False)
    assert len(result.mesh.nodes_of_edge[9]) > 2


def test_cancellation_is_not_policy_fallback():
    from anymesher.quad.validate import QuadQualityRejected
    model, _ = plates()
    error = QuadQualityRejected("caller abort")

    def stop(phase):
        if phase == "quad-first:face-seed":
            raise error

    with pytest.raises(QuadQualityRejected) as exc:
        m.generate_hybrid_mesh_result(model, target_size=.5, element_policy="quad-first",
                                      cancellation_check=stop)
    assert exc.value is error


def test_fixed_odd_boundary_conflict():
    model, (face,) = plates()
    pins = {use.edge:2 for use in model.faces[face].loop}
    pins[min(pins)] = 3
    with pytest.raises(m.MeshError, match="odd fixed boundary"):
        m.generate_hybrid_mesh_result(model, target_size=.5, element_policy="all-quad",
                                      overrides=pins)


def test_complete_pairing_and_rollback():
    from anymesher.quad.mcf_seed import pair_complete_seed
    state = QuadMeshState(nodes={0:(0,0), 1:(2,0), 2:(1.8,1), 3:(0,1)},
                          cells={0:(0,1,2), 1:(0,2,3)},
                          initial_front=[(0,1),(1,2),(2,3),(0,3)])
    before = state.digest()

    def cancel(phase):
        if phase.endswith("commit"):
            raise RuntimeError("cancel")

    with pytest.raises(RuntimeError, match="cancel"):
        pair_complete_seed(state, cancel)
    assert state.digest() == before
    assert pair_complete_seed(state) == 1
    assert validate_planar_quad_result(state, reference_area=1.9).quad_count == 1


def test_native_interior_pair():
    if not hasattr(g.GeometryModel, "interior_edges_for_face"):
        pytest.skip("geometry provider predates persistent interior joints")
    model = g.from_dict(json.loads(Path(__file__).with_name("r4_interior_joint.json").read_text()))
    result = m.generate_hybrid_mesh_result(model, target_size=.65, face_ids=[1,2],
                                          strategy="native", structural_preparation=False)
    mesh = result.mesh
    for owner in (1,2):
        assert set(mesh.nodes_of_edge[9]) <= {
            n for e in mesh.elements_of_face[owner] for n in mesh.shells[e]}


def test_coincident_interior_station_refused():
    if not hasattr(g.GeometryModel, "interior_edges_for_face"):
        pytest.skip("geometry provider predates persistent interior joints")
    model = g.from_dict(json.loads(Path(__file__).with_name("r4_interior_joint.json").read_text()))
    with pytest.raises(m.MeshError, match="distinct protected registry IDs"):
        m.generate_hybrid_mesh_result(model, target_size=1., face_ids=[1,2],
                                      strategy="native", structural_preparation=False)


def test_strict_mixed_and_automatic():
    model, (a,) = plates()
    b = model.add_plate(model.add_points([(4,0,0),(5,0,0),(5,1,0),(4,1,0)]))
    assert model.strict_audit().certifiable
    result = m.generate_automatic_mesh_result(
        model, target_size=.5, element_policy="all-quad", face_element_policies={b:"triangle-only"},
        certification_mode="strict")
    assert result.status == "ready"
    assert result.mesh.hybrid_diagnostics["certifiable"]
    assert result.mesh.hybrid_diagnostics["element_policy"]["faces"][a]["quads"]


@pytest.mark.parametrize("outline,count", [
    ([(0,0),(2,0),(2.25,1),(0,1)], 8),
    ([(0,0),(2,0),(2,1),(1,1),(1,2),(0,2)], 12),
])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_irregular_all_quad(outline, count, order):
    model = g.GeometryModel()
    model.add_plate(model.add_points([(x,y,0) for x,y in outline]))
    result = m.generate_hybrid_mesh_result(model, target_size=.5, order=order,
                                          element_policy="all-quad")
    assert len(result.mesh.quads) == count and not result.mesh.tris


def test_shared_parity_across_reversed_edge():
    from types import SimpleNamespace
    from anymesher.quad.boundary import _balance_quad_parity
    domains = [SimpleNamespace(face_id=i, hole_edge_uses=(),
                               edge_uses=((1, i == 1), (i+1, True)))
               for i in (1,2)]
    counts = {1:2, 2:3, 3:5}
    _balance_quad_parity(domains, {1,2}, counts, {2,3})
    assert counts == {1:3, 2:3, 3:5}


def test_no_silent_retry_of_invalid_input(monkeypatch):
    import anymesher.hybrid as h
    model, _ = plates()

    def fail(*args, **kwargs):
        raise m.MeshError("invalid geometry")

    monkeypatch.setattr(h, "_quad_first_execute_faces", fail)
    with pytest.raises(m.MeshError, match="invalid geometry"):
        m.generate_hybrid_mesh_result(model, target_size=.5, element_policy="quad-first")


def test_all_quad_grid_with_hole():
    from anygeometry.operations import trim_face
    model = g.GeometryModel()
    face = model.add_plate(model.add_points([(0,0,0),(4,0,0),(4,4,0),(0,4,0)]))
    hole = model.add_points([(1,1,0),(3,1,0),(3,3,0),(1,3,0)])
    trim_face(model, face, (tuple(g.OrientedEdge(edge, True)
                                  for edge in model.add_polyline(hole, close=True)),))
    mesh = m.generate_hybrid_mesh_result(model, target_size=1., element_policy="all-quad").mesh
    assert len(mesh.quads) == 12 and not mesh.tris


def test_warning_cells_use_final_element_ids():
    from anymesher.quad.quality_gate import corner_metrics
    model = g.GeometryModel()
    face = model.add_plate(model.add_points([(0,0,0),(4,0,0),(1,3,0)]))
    mesh = m.generate_hybrid_mesh_result(
        model, target_size=.5, quad_options=m.QuadMeshingOptions(),
        quad_t3_minimum_angle=40., quad_t3_angle_action="warning").mesh
    record = mesh.hybrid_diagnostics["validation"]["faces"][face]
    expected = sorted(e for e, nodes in mesh.tris.items()
                      if corner_metrics([mesh.nodes[n] for n in nodes])[0] < 40.)
    assert expected and record["t3_angle_warning_cells"] == expected[:20]
    assert record["t3_angle_warning_count"] == len(expected)


def test_fallback_cannot_drop_angle_floor(monkeypatch):
    import anymesher.hybrid as h
    model, _ = plates()

    def reject(*args, **kwargs):
        raise h.QuadQualityRejected("forced quality refusal")

    monkeypatch.setattr(h, "_quad_first_execute_faces", reject)
    with pytest.raises(m.MeshError, match="failed angle admission"):
        m.generate_hybrid_mesh_result(model, target_size=.5, element_policy="quad-first",
                                      quad_t3_minimum_angle=59.)


def _box_boundary():
    model = g.GeometryModel()
    points = model.add_points([(x, y, z) for z in (0,1)
                               for x, y in ((0,0),(1,0),(1,1),(0,1))])
    edges = {}
    faces = []
    for loop in ((3,2,1,0), (4,5,6,7), (0,1,5,4), (1,2,6,5), (2,3,7,6), (3,0,4,7)):
        uses = []
        for a, b in zip(loop, loop[1:] + loop[:1]):
            key = min(a,b), max(a,b)
            if key not in edges:
                edges[key] = model.add_line(points[key[0]], points[key[1]])
            uses.append(g.OrientedEdge(edges[key], a < b))
        faces.append(model.add_face_from_loop(tuple(uses), corners=(0,1,2,3)))
    return model, faces


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("mixed", [False, True])
def test_closed_shell_has_opposing_sides_including_midsides(order, mixed):
    from collections import Counter
    model, faces = _box_boundary()
    overrides = {faces[2]:"triangle-only", faces[3]:"quad-first"} if mixed else {}
    result = m.generate_hybrid_mesh_result(model, target_size=.5, element_policy="all-quad",
                                          order=order, face_element_policies=overrides)
    mesh = result.mesh
    assert set(mesh.elements_of_face) == set(faces)
    assert bool(mesh.tris) == mixed
    directed = Counter()
    for element, body in mesh.shells.items():
        n = len(mesh.corners_of(element))
        for i in range(n):
            middle = (body[n+i],) if mesh.is_quadratic else ()
            directed[(body[i],) + middle + (body[(i+1)%n],)] += 1
    assert directed and all(count == directed[side[::-1]] == 1 for side, count in directed.items())


def test_failed_face_alone_retries_as_triangles(monkeypatch):
    import anymesher.hybrid as h
    model, (a,b,c) = plates(3)
    real = h.validate_planar_quad_result

    def reject_middle(*args, **kwargs):
        if kwargs.get("face") == b:
            raise h.QuadQualityRejected("middle face only")
        return real(*args, **kwargs)

    monkeypatch.setattr(h, "validate_planar_quad_result", reject_middle)
    result = m.generate_hybrid_mesh_result(model, target_size=.5, element_policy="quad-first",
                                          face_element_policies={a:"all-quad"})
    records = result.mesh.hybrid_diagnostics["element_policy"]
    assert records["fallback_faces"] == [b]
    assert records["faces"][b]["reason"] == "middle face only"
    assert all(records["faces"][f]["quads"] for f in (a,c))


def test_solver_admission_covers_mixed_residuals():
    model, (plate,) = plates()
    wedge = model.add_plate(model.add_points([(3,0,0),(7,0,0),(4,3,0)]))
    model.add_sheet((plate,))
    model.add_sheet((wedge,))
    mesh = m.generate_hybrid_mesh_result(
        model, element_policy="quad-first", target_size=.5, qualified_s3=True,
        face_element_policies={plate:"triangle-only"}).mesh
    assert set(mesh.elements_of_face[wedge]) & mesh.tris.keys()
    assert set(mesh.elements_of_face[plate]) & mesh.tris.keys()
    assert set(mesh.structural_preparation["qualified_s3"]["element_ids"]) == set(mesh.tris)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_graded_mixed_shared_edge(order):
    from anymesher.refinement import Refinement
    model, (a, b) = plates(2)
    shared, = {u.edge for u in model.faces[a].loop} & {u.edge for u in model.faces[b].loop}
    mesh = m.generate_hybrid_mesh_result(
        model, target_size=.3, order=order, element_policy="quad-first",
        face_element_policies={b:"triangle-only"}, overrides={shared:6},
        refinements=[Refinement(size=.12, radius=.2, center=(1,0,0))]).mesh
    chain = mesh.nodes_of_edge[shared]
    assert len(chain) == (13 if order == "quadratic" else 7)
    for f in (a,b):
        assert set(chain) <= {n for e in mesh.elements_of_face[f] for n in mesh.shells[e]}


def test_mixed_policy_area_uses_corner_chords_across_batches():
    from anymesher.element_policy import _record
    from anymesher.mesh import Mesh

    # The warped quad has diagonal 0-2 and two different triangle areas.
    mesh = Mesh(nodes={1: (0., 0., 0.), 2: (2., 0., 0.), 3: (2., 1., 0.),
                       4: (0., 1., 1.), 5: (1., 0., 9.)})
    mesh.quads = {e: (1, 2, 3, 4, 5, 5, 5, 5) for e in range(1, 4098)}
    mesh.tris = {4098: (1, 2, 3, 5, 5, 5)}
    mesh.elements_of_face = {17: list(range(1, 4099))}
    stages = []
    _record(mesh, {17: "quad-first"}, {}, check=stages.append)
    row = mesh.hybrid_diagnostics["element_policy"]["faces"][17]
    area = 4097 * (1. + 3. / 2.)
    assert row["quad_area_fraction"] == pytest.approx(area / (area + 1.), abs=1.e-14, rel=0)
    assert len(stages) == 3


@pytest.mark.parametrize("mutate", [False, True])
def test_area_reporting_blocks_cancelled_or_stale_result(mutate):
    model, _ = plates()

    def check(stage):
        if stage == "element policy area":
            if mutate:
                model.add_point(13., 11., 0.)
            else:
                return True

    with pytest.raises(m.MeshError, match="changed" if mutate else "cancelled"):
        m.generate_hybrid_mesh_result(model, target_size=.25, element_policy="quad-first",
                                      cancellation_check=check)


def test_fallback_preserves_angle_warning_and_strict_refusal(monkeypatch):
    import anymesher.hybrid as h
    from anymesher.quad.quality_gate import corner_metrics

    model, (face,) = plates()

    def reject(*args, **kwargs):
        raise h.QuadQualityRejected("forced quality refusal")

    monkeypatch.setattr(h, "_quad_first_execute_faces", reject)
    options = dict(target_size=.5, element_policy="quad-first",
                   quad_t3_minimum_angle=59., quad_t3_angle_action="warning")
    with pytest.raises(m.MeshError, match="strict certification"):
        m.generate_hybrid_mesh_result(model, certification_mode="strict", **options)
    result = m.generate_hybrid_mesh_result(model, **options)
    mesh = result.mesh
    expected = sorted(e for e, nodes in mesh.tris.items()
                      if corner_metrics([mesh.nodes[n] for n in nodes])[0] < 59.)
    diagnostics = mesh.hybrid_diagnostics
    assert expected and not result.certifiable and not diagnostics["certifiable"]
    assert diagnostics["element_policy"]["fallback_faces"] == [face]
    assert diagnostics["t3_angle_rule"] == dict(minimum_angle=59., action="warning",
                                                warning_count=len(expected))
    record = diagnostics["validation"]["faces"][face]
    assert record["t3_angle_warning_count"] == len(expected)
    assert record["t3_angle_warning_cells"] == expected[:20]
