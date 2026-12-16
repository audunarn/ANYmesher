"""A finite cylinder contact entirely inside a plate survives native chart meshing."""
from collections import Counter
from math import pi

import pytest

from anygeometry import GeometryModel, apply_intersections, plan_intersections
from anygeometry.entities import OrientedEdge
from anygeometry.surfaces import Cylinder
from anymesher import generate_automatic_mesh_result


def _contact(*, start=2**-34, sweep=pi / 2 - 2**-33, left=-8):
    angular = pytest.importorskip("anygeometry.r4_angular_patch")
    trim = pytest.importorskip("anygeometry.r4_trim_membership")
    if not hasattr(GeometryModel, "interior_edges_for_face"):
        pytest.skip("geometry release predates persistent face-interior joints")
    geometry = GeometryModel()
    a, b, c, d, e, f = geometry.add_points([
        (x, y, z) for z in (0, 2) for x, y in ((5, 0), (4, 3), (0, 5))
    ])
    loop = (
        OrientedEdge(geometry.add_arc(a, b, c), True), OrientedEdge(geometry.add_line(c, f), True),
        OrientedEdge(geometry.add_arc(d, e, f), False), OrientedEdge(geometry.add_line(a, d), False),
    )
    cylinder = Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 5, 2, start, sweep)
    side = geometry.add_face_from_loop(loop, surface=cylinder)
    plate = geometry.add_plate(geometry.add_points([(left, -8, 1), (8, -8, 1), (8, 8, 1), (left, 8, 1)]))
    with angular.experimental_angular_patch(), trim.experimental_trim_membership():
        plan = plan_intersections(geometry, (plate, side), policy="connect")
        apply_intersections(geometry, plan, policy="connect")

    from anygeometry import from_dict, to_dict
    return from_dict(to_dict(geometry)), plate, side


def test_mesh_selected_plate_with_a_persistent_open_joint():
    geometry, plate, _ = _contact()
    result = generate_automatic_mesh_result(
        geometry, face_ids=[plate], structural_preparation=False, target_size=0.3, order="linear")
    assert result.status == "ready"
    mesh = result.mesh
    edge, = geometry.interior_edges_for_face(plate)
    chain = mesh.nodes_of_edge[edge]
    first, last = geometry.interior_edges[edge].vertex_ids
    assert mesh.node_of_vertex[first] == chain[0] != chain[-1] == mesh.node_of_vertex[last]
    incidence = Counter()
    for element in mesh.elements_of_face[plate]:
        corners = tuple(mesh.corners_of(element))
        incidence.update({tuple(sorted(pair)) for pair in zip(corners, corners[1:] + corners[:1])})
    assert len(chain) > 2
    assert all(incidence[tuple(sorted(pair))] == 2 for pair in zip(chain, chain[1:]))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("order,step", [("linear", 1), ("quadratic", 2)])
def test_shared_partial_contact_on_both_owners(reverse, order, step):
    from anygeometry import to_dict
    from anymesher import generate_hybrid_mesh_result

    start, sweep = (1.7, -1.7) if reverse else (0., 1.7)
    geometry, plate, side = _contact(start=start, sweep=sweep, left=3)
    before = to_dict(geometry)
    result = generate_hybrid_mesh_result(
        geometry, structural_preparation=False, target_size=.65, order=order,
        element_policy="quad-first", face_element_policies={plate: "triangle-only"})
    assert to_dict(geometry) == before
    mesh = result.mesh
    edge, = geometry.interior_edges_for_face(plate)
    chain = mesh.nodes_of_edge[edge]
    assert len(chain) == 7 * step + 1
    assert mesh.quads and set(mesh.elements_of_face[plate]) <= mesh.tris.keys()
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][side]["method"] == "constrained-recombination"
    for face in (plate, side):
        incidence = Counter()
        for element in mesh.elements_of_face[face]:
            body = mesh.shells[element]
            count = len(mesh.corners_of(element))
            for i in range(count):
                seq = (body[i],) + ((body[count+i],) if step == 2 else ()) + (body[(i+1) % count],)
                incidence[min(seq, seq[::-1])] += 1
        for i in range(0, len(chain)-1, step):
            seq = tuple(chain[i:i+step+1])
            assert incidence[min(seq, seq[::-1])] == 2


def test_detached_native_endpoints_cannot_replace_boundary_midsides():
    from anymesher import MeshError, generate_hybrid_mesh_result
    geometry, _, _ = _contact()
    with pytest.raises(MeshError, match="lost a quadratic boundary segment"):
        generate_hybrid_mesh_result(geometry, target_size=.65, order="quadratic",
                                    structural_preparation=False, strategy="native")


@pytest.mark.parametrize("route", ["auto", "native", "parallel"])
def test_registry_survives_public_dispatch(route, monkeypatch):
    from anymesher.backends import base
    from anymesher.component_parallel import generate_hybrid_mesh_result_parallel
    from anymesher._joint_coverage import JointCoverageError

    geometry, plate, side = _contact(start=0., sweep=1.7, left=3)
    monkeypatch.setattr(base, "_gmsh_backend", lambda: pytest.fail("unsafe compatibility retry"))

    def generate(**kw):
        kwargs = dict(target_size=.65, order="quadratic", face_ids=iter([plate, side]), **kw)
        if route == "parallel":
            result = generate_hybrid_mesh_result_parallel(geometry, **kwargs)
            assert not result.mesh.hybrid_diagnostics["parallel"]["used"]
            return result.mesh
        return base.generate_mesh(geometry, backend=route, **kwargs)

    with pytest.raises(JointCoverageError):
        generate()
    mesh = generate(structural_preparation=False)
    edge, = geometry.interior_edges_for_face(plate)
    assert len(mesh.nodes_of_edge[edge]) == 15
