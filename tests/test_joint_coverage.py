from types import SimpleNamespace

import numpy as np
import pytest

from anymesher._joint_coverage import JointCoverageError, require_joint_coverage
from anymesher.mesh import Mesh


def joint_mesh(order="linear"):
    # The two source ends coincide in space but have different identities.
    edges = {10: SimpleNamespace(start=1, end=2), 11: SimpleNamespace(start=3, end=4)}
    geometry = SimpleNamespace(edges=edges, faces_using_edge=lambda e: (20,),
                               faces_using_interior_edge=lambda e: (21,))
    mesh = Mesh(order=order)
    mesh.nodes = {n: np.zeros(3) for n in range(1, 14)}
    mesh.node_of_vertex = {n: n for n in range(1, 5)}
    mesh.nodes_of_edge = {10: [1, 2], 11: [3, 4]}
    mesh.tris = {1: (1, 2, 5), 2: (3, 4, 5), 3: (2, 1, 6), 4: (4, 3, 6)}
    mesh.tris.update({5: (1, 2, 11), 6: (3, 4, 12)})
    mesh.elements_of_face = {20: [1, 2], 21: [3, 4, 5, 6]}
    if mesh.is_quadratic:
        mesh.nodes_of_edge = {10: [1, 7, 2], 11: [3, 8, 4]}
        mesh.tris = {i: (*corners, 7 if i in (1, 3, 5) else 8, 9, 10)
                     for i, corners in mesh.tris.items()}
    return geometry, mesh


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_complete_oppositely_oriented_chains_preserve_distinct_endpoint_ids(order):
    geometry, mesh = joint_mesh(order)
    require_joint_coverage(geometry, mesh, geometry.edges, None)


def test_endpoint_weld_refused_even_when_every_segment_matches_both_owners():
    geometry, mesh = joint_mesh()
    mesh.node_of_vertex[3] = 2
    mesh.nodes_of_edge[11][0] = 2
    mesh.tris[2], mesh.tris[4] = (2, 4, 5), (4, 2, 6)
    mesh.tris[6] = (2, 4, 12)
    with pytest.raises(JointCoverageError, match="distinct joint endpoint vertices"):
        require_joint_coverage(geometry, mesh, geometry.edges, None)


def test_free_endpoint_missing_from_vertex_map():
    geometry, mesh = joint_mesh()
    del mesh.node_of_vertex[2]
    with pytest.raises(JointCoverageError, match="endpoint vertex 2"):
        require_joint_coverage(geometry, mesh, geometry.edges, None)


def test_missing_interior_owner_chain_and_partial_face_request():
    geometry, mesh = joint_mesh()
    mesh.elements_of_face[21] = []
    require_joint_coverage(geometry, mesh, geometry.edges, [20])
    with pytest.raises(JointCoverageError, match="owning face 21"):
        require_joint_coverage(geometry, mesh, geometry.edges, None)


def test_quadratic_joint_requires_same_midside_on_each_owner():
    geometry, mesh = joint_mesh("quadratic")
    mesh.tris[3] = (2, 1, 6, 12, 9, 10)
    with pytest.raises(JointCoverageError, match="owning face 21"):
        require_joint_coverage(geometry, mesh, geometry.edges, None)


def test_missing_edge_cannot_disappear_from_candidate_inventory():
    geometry, mesh = joint_mesh()
    del mesh.nodes_of_edge[11]
    with pytest.raises(JointCoverageError, match="joint edge 11 lacks a complete"):
        require_joint_coverage(geometry, mesh, geometry.edges, None)


def test_a_single_shell_side_is_insufficient_on_a_face_interior():
    geometry, mesh = joint_mesh()
    mesh.elements_of_face[21] = [3, 4, 3, 4]
    with pytest.raises(JointCoverageError, match="owning face 21"):
        require_joint_coverage(geometry, mesh, geometry.edges, None)


def test_closed_joint_cannot_double_back_along_one_segment():
    geometry, mesh = joint_mesh()
    geometry.edges[10].end = 1
    mesh.nodes_of_edge[10] = [1, 2, 1]
    with pytest.raises(JointCoverageError, match="repeated shell side"):
        require_joint_coverage(geometry, mesh, [10], None)


def test_plate_regions_cannot_alias_two_physical_sides():
    geometry, mesh = joint_mesh("quadratic")
    with pytest.raises(JointCoverageError, match="aliased"):
        require_joint_coverage(geometry, mesh, [10], None, region_owners={20: 20, 21: 20})


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_material_interior_needs_both_physical_sides(order):
    g, mesh = joint_mesh(order)
    g.faces_using_edge = lambda e: (20, 22)
    g.faces_using_interior_edge = lambda e: ()
    options = dict(region_owners={20: 20, 22: 20}, region_interior={(20, 10)})
    with pytest.raises(JointCoverageError, match="lacks 1 shell sides"):
        require_joint_coverage(g, mesh, [10], None, **options)
    mesh.elements_of_face[20].append(3)
    require_joint_coverage(g, mesh, [10], None, **options)
    mesh.elements_of_face[20].append(5)
    with pytest.raises(JointCoverageError, match="duplicate"):
        require_joint_coverage(g, mesh, [10], None, **options)
