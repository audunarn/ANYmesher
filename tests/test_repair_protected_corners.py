"""The quality repair of a quad whose four corners may not be moved."""
import numpy as np
import pytest

from anymesher import hybrid
from anymesher.mesh import Mesh
from anymesher.quad.domain import PlanarQuadDomain


def _domain(face):
    return PlanarQuadDomain(
        model_id="test", revision=0, face_id=face, vertex_ids=(0, 1, 2, 3), edge_uses=(), origin=(0.0, 0.0, 0.0),
        x_hat=(1.0, 0.0, 0.0), y_hat=(0.0, 1.0, 0.0), normal=(0.0, 0.0, 1.0),
        outer_chart=((0.0, 0.0), (40.0, 0.0), (40.0, 4.0), (0.0, 4.0)))


def _add(mesh, face, points, bodies):
    first = len(mesh.nodes)
    mesh.nodes.update({first + i: np.array((*p, 0.0), dtype=float) for i, p in enumerate(points)})
    for body in bodies:
        element = len(mesh.quads)
        mesh.quads[element] = tuple(first + i for i in body)
        mesh.elements_of_face.setdefault(face, []).append(element)


def _movable(mesh, face=1):
    """Four quads round node 4. The first is dented, and is right again once that node has been moved."""
    _add(mesh, face, ((0, 0), (1, 0), (2, 0), (0, 1), (0.3, 0.3), (2, 1), (0, 2), (1, 2), (2, 2)),
         ((0, 1, 4, 3), (1, 2, 5, 4), (3, 4, 7, 6), (4, 5, 8, 7)))


def _dented(mesh, face=1):
    """One quad dented at its third corner."""
    _add(mesh, face, ((10, 0), (12, 0), (10.8, 0.1), (10, 1)), ((0, 1, 2, 3),))


def _repair(mesh, free=()):
    hybrid._repair_quad_first_quality(
        mesh, None, {face: _domain(face) for face in mesh.elements_of_face}, cancellation_check=None,
        protected_interior_nodes=tuple(set(mesh.nodes) - set(free)), allow_corner_relocation=True)
    owned = [cell for cells in mesh.elements_of_face.values() for cell in cells]
    assert sorted(owned) == sorted((*mesh.quads, *mesh.tris))       # every element belongs to one face
    return mesh.hybrid_diagnostics["quad_quality_repair"]


def test_a_quad_with_four_protected_corners_is_split() -> None:
    mesh = Mesh()
    _dented(mesh)
    repair = _repair(mesh)
    assert not mesh.quads and sorted(mesh.tris.values()) == [(0, 1, 2), (0, 2, 3)]
    assert [item[:2] for item in repair["split_quads"]] == [(1, 0)] and not repair["relocated_quads"]


@pytest.mark.parametrize("face", (1, 2))
def test_such_a_quad_is_not_lost_after_another_quad_was_repaired_by_a_move(face) -> None:
    mesh = Mesh()
    _movable(mesh)
    _dented(mesh, face)
    repair = _repair(mesh, free=(4,))
    assert [item[:3] for item in repair["relocated_quads"]] == [(1, 0, 4)]
    assert sorted(mesh.quads) == [0, 1, 2, 3] and sorted(mesh.tris.values()) == [(9, 10, 11), (9, 11, 12)]
    assert mesh.elements_of_face[face][-2:] == sorted(mesh.tris)
