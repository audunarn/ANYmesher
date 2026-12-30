"""Scalar numbering/coordinate oracle for the bounded mapped fast path."""
from types import SimpleNamespace

import numpy as np
import pytest
from anygeometry import OrientedEdge

from anymesher import _mapped_cpp, generate_mesh, mapped, native_cpp
from anymesher.mesh import Mesh
from anymesher.serialize import mesh_to_dict


@pytest.mark.parametrize("nu,nv", ((1, 1), (1, 7), (9, 1), (3, 5), (32, 64), (3, 683), (47, 53)))
def test_mapped_linear_batches_preserve_scalar_grid_and_ids(nu, nv):
    _assert_scalar_grid(nu, nv, 1)


@pytest.mark.parametrize("nu,nv", ((1, 1), (1, 7), (9, 1), (3, 5), (32, 64), (47, 53)))
def test_mapped_quadratic_batches_preserve_scalar_grid_and_ids(nu, nv):
    _assert_scalar_grid(nu, nv, 2)


@pytest.fixture
def compiled_mapped():
    if native_cpp._compiled is None:
        pytest.skip("requires compiled mapped kernels")
    _mapped_cpp.require()
    return _mapped_cpp


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("nu,nv", [(1, 1), (1, 7), (3, 5), (32, 64), (3, 683)])
def test_native_grid_matches_scalar_oracle(compiled_mapped, nu, nv, step):
    _assert_scalar_grid(nu, nv, step, kernels=compiled_mapped)


def _assert_scalar_grid(nu, nv, step, *, reject_fold=False, kernels=None):
    mesh = Mesh(order="quadratic" if step == 2 else "linear")
    u, v = step*nu, step*nv
    nodes, elements = mapped._Counter(), mapped._Counter()
    # Nonzero starting counters catch accidental per-face numbering resets.
    nodes.take(17)
    elements.take(23)
    corners = np.array(((0., 0., 0.), (2., .3, 0.),
                        (2.2, 1.5, .2), (-.1, 1.1, -.05)))
    vertex_ids = [nodes.next() for _ in corners]
    mesh.nodes.update(zip(vertex_ids, corners.copy()))
    sequences = []
    for edge, count in enumerate((u, v, u, v)):
        a, b = corners[edge], corners[(edge + 1) % 4]
        ids = [vertex_ids[edge]]
        for index in range(1, count):
            identifier = nodes.next()
            mesh.nodes[identifier] = a + (b - a) * (index / count)
            ids.append(identifier)
        ids.append(vertex_ids[(edge + 1) % 4])
        mesh.nodes_of_edge[edge + 1] = ids
        sequences.append(ids)
    protected = {n: p.tobytes() for n, p in mesh.nodes.items()}
    side_a, side_b = sequences[:2]
    side_c, side_d = sequences[2][::-1], sequences[3][::-1]
    expected_grid = np.zeros((u + 1, v + 1), dtype=int)
    expected_grid[:, 0], expected_grid[:, -1] = side_a, side_c
    expected_grid[0, :], expected_grid[-1, :] = side_d, side_b
    blended = mapped.coons_grid(*[
        np.array([mesh.nodes[n] for n in side])
        for side in (side_a, side_b, side_c, side_d)
    ])
    next_node, next_element = nodes._value, elements._value
    expected_nodes = dict(mesh.nodes)
    for i in range(1, u):
        for j in range(1, v):
            if step == 2 and i % 2 and j % 2:
                continue
            next_node += 1
            expected_grid[i, j] = next_node
            expected_nodes[next_node] = blended[i, j]
    expected_quads = {}
    for i in range(0, u, step):
        for j in range(0, v, step):
            next_element += 1
            expected_quads[next_element] = tuple(map(int, (
                expected_grid[i, j], expected_grid[i + step, j],
                expected_grid[i + step, j + step], expected_grid[i, j + step],
            )))
            if step == 2:
                expected_quads[next_element] += tuple(map(int, (
                    expected_grid[i + 1, j], expected_grid[i + 2, j + 1],
                    expected_grid[i + 1, j + 2], expected_grid[i, j + 1],
                )))
    face = SimpleNamespace(sides=lambda: tuple(
        (OrientedEdge(edge, True),) for edge in range(1, 5)))
    geometry = SimpleNamespace(faces={7: face})
    if reject_fold:
        before = nodes._value, elements._value
        with pytest.raises(mapped.MeshError, match="folds over"):
            mapped._build_face(geometry, mesh, 7, nodes, elements, kernels=kernels)
        assert (nodes._value, elements._value) == before
        assert not mesh.quads and not mesh.grid_of_face and not mesh.elements_of_face
        assert {k: p.tobytes() for k, p in mesh.nodes.items()} == protected
        return
    mapped._build_face(geometry, mesh, 7, nodes, elements, kernels=kernels)
    assert nodes._value == next_node and elements._value == next_element
    assert mesh.grid_of_face[7].dtype == expected_grid.dtype
    np.testing.assert_array_equal(mesh.grid_of_face[7], expected_grid)
    assert list(mesh.quads.items()) == list(expected_quads.items())
    assert all(type(n) is int for cell in mesh.quads.values() for n in cell)
    assert mesh.elements_of_face[7] == list(expected_quads)
    assert list(mesh.nodes) == list(expected_nodes)
    for identifier, point in mesh.nodes.items():
        assert point.tobytes() == expected_nodes[identifier].tobytes()
    assert all(mesh.nodes[n].tobytes() == value for n, value in protected.items())


@pytest.mark.parametrize("position", (
    np.array((0., -0., 1. / 3.), dtype=np.float64),
    np.array((0., -0., 1. / 3.), dtype=np.float32),
    np.array((1, 2, 3), dtype=np.int64),
    (0., -0., 1. / 3.), [1, 2, 3],
))
def test_serialized_node_fast_path_preserves_float_conversion(position):
    mesh = Mesh()
    mesh.nodes[7] = position
    expected = [float(value) for value in position]
    result = mesh_to_dict(mesh)["nodes"]["7"]
    assert [v.hex() for v in result] == [v.hex() for v in expected]
    assert all(type(v) is float for v in result)


def test_serialized_array_subclass_retains_reference_iteration():
    class CustomArray(np.ndarray):
        def tolist(self):
            raise AssertionError("subclass conversion must not be substituted")
    mesh = Mesh()
    mesh.nodes[1] = np.array((1., 2., 3.)).view(CustomArray)
    assert mesh_to_dict(mesh)["nodes"]["1"] == [1., 2., 3.]


@pytest.mark.parametrize("order,step", [("linear", 1), ("quadratic", 2)])
@pytest.mark.parametrize("kernel", ["python", "native"])
def test_public_adjacent_faces_share_all_reversed_stations(order, step, kernel):
    if kernel == "native" and native_cpp._compiled is None:
        pytest.skip("requires compiled mapped kernels")
    from anygeometry import GeometryModel

    model = GeometryModel()
    a, b, c, d, e, f = model.add_points(
        [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.),
         (2., 0., 0.), (2., 1., 0.)])
    edge = model.add_line(b, c)

    def face(loop, reverse=None):
        return model.add_face_from_loop(
            tuple(OrientedEdge(k, k != reverse) for k in loop),
            corners=(0, 1, 2, 3))

    left = face([model.add_line(a, b), edge, model.add_line(c, d), model.add_line(d, a)])
    right = face([model.add_line(b, e), model.add_line(e, f), model.add_line(f, c), edge], reverse=edge)
    mesh = generate_mesh(model, backend="mapped", target_size=.125, order=order,
                         mapped_kernel=kernel)
    if kernel == "native":
        reference = mapped.generate_mesh(model, target_size=.125, order=order)
        assert mesh_to_dict(mesh) == mesh_to_dict(reference)
        assert list(mesh.nodes) == list(reference.nodes)
        assert list(mesh.quads.items()) == list(reference.quads.items())
        assert all(p.tobytes() == reference.nodes[n].tobytes() for n, p in mesh.nodes.items())
    chain = mesh.nodes_of_edge[edge]
    assert len(chain) == step*8 + 1
    np.testing.assert_array_equal(mesh.grid_of_face[left][-1, :], chain)
    np.testing.assert_array_equal(mesh.grid_of_face[right][0, :], chain)
    used = [{n for k in mesh.elements_of_face[key] for n in mesh.quads[k]}
            for key in (left, right)]
    assert used[0] & used[1] == set(chain)
    assert max(mesh.elements_of_face[left]) < min(mesh.elements_of_face[right])
    assert list(mesh.quads) == list(range(1, 129))
    assert set(mesh.nodes) == used[0] | used[1]
    grid = mesh.grid_of_face[left]
    interior = mesh.nodes[int(grid[step, step])]
    neighbor = mesh.nodes[int(grid[step, step+1])]
    assert not np.shares_memory(interior, neighbor)
    saved = neighbor.tobytes()
    interior[1] += 1.
    assert neighbor.tobytes() == saved


@pytest.mark.parametrize("step", [1, 2])
def test_fold_fails_before_reserving_ids_or_mutating_mesh(monkeypatch, step):
    monkeypatch.setattr(mapped, "grid_folds", lambda _: True)
    _assert_scalar_grid(4, 5, step, reject_fold=True)


@pytest.mark.parametrize("step", [1, 2])
def test_native_fold_rejected_before_id_allocation(monkeypatch, compiled_mapped, step):
    monkeypatch.setattr(mapped, "grid_folds", lambda _: True)
    _assert_scalar_grid(4, 5, step, reject_fold=True, kernels=compiled_mapped)
