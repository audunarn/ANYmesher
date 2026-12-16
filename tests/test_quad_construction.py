"""Construction and completeness checks for the all-quad policy."""
from itertools import combinations
from math import cos, pi, sin

import pytest
from anygeometry import GeometryModel, to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher.quad._matching import perfect_matching
from anymesher.quad.mcf_seed import pair_complete_seed
from anymesher.quad.state import QuadMeshState


def test_perfect_matching_against_enumeration():
    # Includes odd cycles, disconnected components and deficient graphs.
    vertices = frozenset(range(6))
    edges = list(combinations(vertices, 2))

    def feasible(todo):
        if not todo:
            return True
        u = min(todo)
        return any(feasible(todo - {u, v}) for v in graph[u] & todo)

    for bits in range(1 << len(edges)):
        graph = {u: set() for u in vertices}
        for i, (a, b) in enumerate(edges):
            if bits & (1 << i):
                graph[a].add(b)
                graph[b].add(a)
        pairs = perfect_matching(graph)
        assert (pairs is not None) == feasible(vertices), graph
        if pairs:
            assert sorted(v for pair in pairs for v in pair) == list(range(6))
            assert all(b in graph[a] for a, b in pairs)


def test_complete_large_strip():
    nodes = {2*i+j: (i, j) for i in range(301) for j in range(2)}
    cells = {}
    for a in range(0, 600, 2):
        cells[a] = (a, a+2, a+3)
        cells[a+1] = (a, a+3, a+1)
    state = QuadMeshState(nodes, cells)
    assert pair_complete_seed(state) == 300
    assert all(state.cell_kind(i) == "Q4" for i in state.cells)


@pytest.mark.parametrize("sides", [3, 5, 7])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_polygon_with_fixed_even_divisions(sides, order):
    model = GeometryModel()
    face = model.add_plate(model.add_points([
        (cos(2*pi*i/sides), sin(2*pi*i/sides), 0) for i in range(sides)]))
    before = to_dict(model)
    fixed = {e: 4 for e in model.edges}
    mesh = generate_hybrid_mesh_result(model, element_policy="all-quad", target_size=.4,
                                       overrides=fixed, order=order).mesh
    assert to_dict(model) == before
    assert mesh.quads and not mesh.tris
    assert all(len(mesh.nodes_of_edge[e]) == (5 if order == "linear" else 9) for e in fixed)
    assert mesh.hybrid_diagnostics["front"]["faces"][face]["seed_triangulation_backend"] == "triangle-split"


def test_shared_triangle_panels_get_one_station_chain():
    from anygeometry import OrientedEdge
    model = GeometryModel()
    a, b, c, d = model.add_points([(0,0,0),(1,0,0),(.5,.866,0),(.5,0,.866)])
    shared = model.add_line(a,b)

    def panel(x, y, z):
        return model.add_face_from_loop((OrientedEdge(shared, x == a),
                                         OrientedEdge(model.add_line(y,z), True),
                                         OrientedEdge(model.add_line(z,x), True)))

    faces = [panel(a,b,c), panel(b,a,d)]
    mesh = generate_hybrid_mesh_result(model, target_size=.33, order="quadratic",
                                       element_policy="all-quad").mesh
    assert not mesh.tris and len(mesh.nodes_of_edge[shared]) == 9
    nodes = [{n for e in mesh.elements_of_face[f] for n in mesh.shells[e]} for f in faces]
    assert nodes[0] & nodes[1] == set(mesh.nodes_of_edge[shared])


def test_hole_with_inclined_sides_preserves_registered_loops():
    from anygeometry import OrientedEdge
    from anygeometry.operations import trim_face
    model = GeometryModel()
    face = model.add_plate(model.add_points([(0,0,0),(4,0,0),(4,4,0),(0,4,0)]))
    hole = model.add_points([(1,2,0),(2,1,0),(3,2,0),(2,3,0)])
    edges = model.add_polyline(hole, close=True)
    trim_face(model, face, (tuple(OrientedEdge(e, True) for e in edges),))
    fixed = {e: 2 if e in edges else 8 for e in model.edges}
    mesh = generate_hybrid_mesh_result(model, target_size=.5, overrides=fixed,
                                       element_policy="all-quad").mesh
    assert not mesh.tris
    assert all(len(mesh.nodes_of_edge[e]) == n+1 for e, n in fixed.items())
    assert mesh.hybrid_diagnostics["front"]["faces"][face]["seed_triangulation_backend"] == "triangle-split"


def test_split_cancellation_does_not_consume_source():
    model = GeometryModel()
    model.add_plate(model.add_points([(0,0,0),(2,0,0),(1,1.7,0)]))
    before = to_dict(model)

    def cancel(stage):
        if stage == "quad-first:triangle-split":
            raise RuntimeError("stop split")

    with pytest.raises(RuntimeError, match="stop split"):
        generate_hybrid_mesh_result(model, target_size=.5, element_policy="all-quad",
                                    cancellation_check=cancel)
    assert to_dict(model) == before


def test_strict_split_preserves_requested_scale_and_fixed_stations():
    model = GeometryModel()
    face = model.add_plate(model.add_points([(0,0,0), (2,0,0), (1,1.5,0)]))
    first = model.faces[face].loop[0].edge
    result = generate_hybrid_mesh_result(model, target_size=.5, element_policy="all-quad",
                                         overrides={first: 4}, certification_mode="strict")
    assert result.certifiable and result.audit_report.certifiable
    assert len(result.mesh.nodes_of_edge[first]) == 5
    assert not result.mesh.tris


def test_parity_preference_never_changes_a_pinned_or_neighbor_count():
    from types import SimpleNamespace
    from anymesher.quad.boundary import _prefer_split_chains
    from anymesher.quad.domain import PlanarQuadDomain
    model = GeometryModel()
    face = model.add_plate(model.add_points([(0,0,0), (2,0,0), (1,1.5,0)]))
    domain = PlanarQuadDomain.from_geometry(model, face)
    a, b, c = (e for e, _ in domain.edge_uses)
    requested = {a: 4, b: 3, c: 4}
    balanced = {a: 5, b: 3, c: 4}
    for fixed, extra in (({b}, []), (set(), [SimpleNamespace(
            face_id=face+1, edge_uses=((a, False),), hole_edge_uses=())])):
        counts = balanced.copy()
        _prefer_split_chains(model, [domain, *extra], {face}, counts, fixed, requested)
        assert counts == balanced
    _prefer_split_chains(model, [domain], {face}, balanced, set(), requested)
    assert balanced == {a: 4, b: 4, c: 4}
