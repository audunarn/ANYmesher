"""The common connectivity path must keep the scalar BVH snapshot semantics."""

import numpy as np
import pytest

from anymesher.errors import MeshError
from anymesher.mesh import Mesh
from anymesher.mesh_bvh import MeshElementBVH, _dense_shell_snapshot


def _shells(width=4, size=512):
    xyz = np.array([(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.),
                    (.5, 0., 0.), (1., .5, 0.), (.5, 1., 0.), (0., .5, 0.)])
    mesh = Mesh(nodes=dict(enumerate(xyz, 1)))
    source = mesh.quads if width in (4, 8) else mesh.tris
    for i in range(size):
        source[7000-i] = tuple(range(1, width+1))
    return mesh


@pytest.mark.parametrize("width", [3, 4, 6, 8])
def test_dense_snapshot_matches_selected_scalar_oracle_across_batches(width):
    mesh = _shells(width, 2051)
    source = mesh.quads or mesh.tris
    source[7000-2048] = tuple(reversed(source[7000]))
    mesh.nodes[3][2] = -0.0
    assert _dense_shell_snapshot(mesh) is not None
    dense = MeshElementBVH._connectivity_only(mesh)
    oracle = MeshElementBVH._connectivity_only(mesh, element_ids=source)
    assert dense._records is None and dense.active_elements == oracle.active_elements
    assert dense._shells == oracle._shells
    assert list(dense._shells) == list(source)
    for key, coordinates in dense._shell_coordinates.items():
        assert coordinates.tobytes() == oracle._shell_coordinates[key].tobytes()


def test_first_locate_after_mutation_uses_original_coordinates_and_rows():
    mesh = _shells()
    bvh = MeshElementBVH._connectivity_only(mesh)
    assert bvh._records is None
    for point in mesh.nodes.values():
        point[:] += 18.
    mesh.quads.clear()
    bvh.replace_active([7000])
    hit = bvh.locate((.25, .25, 0.))
    assert hit is not None and hit.node_ids == (1, 2, 3, 4)
    assert bvh.locate((18.25, 18.25, 18.)) is None


@pytest.mark.parametrize("item", [0, -1, 9, 2**80])
def test_bad_index_stays_an_eager_mesh_error(item):
    mesh = _shells()
    mesh.quads[7000] = (1, item, 3, 4)
    with pytest.raises(MeshError, match=f"element 7000 references missing node {item}"):
        MeshElementBVH._connectivity_only(mesh)
    assert MeshElementBVH._connectivity_only(mesh, element_ids=[6999]).element_ids == (6999,)


def test_dense_fallback_preserves_first_error_and_custom_conversions():
    mesh = _shells()
    mesh.nodes[1] = np.array([0., 0.])
    mesh.quads[6999] = (2, 3, 4, -1)
    with pytest.raises(ValueError):
        MeshElementBVH._connectivity_only(mesh)
    mesh = _shells()
    mesh.quads[6999] = ("1", np.int64(2), 3, 4)
    mesh.quads[6998] = tuple(range(1, 9))
    assert _dense_shell_snapshot(mesh) is None
    bvh = MeshElementBVH._connectivity_only(mesh)
    assert all(type(x) is int for x in bvh._shells[6999][1])
    assert len(bvh._shells[6998][1]) == 8


def test_dense_fallback_preserves_sparse_and_unordered_nodes():
    mesh = _shells()
    mesh.nodes[9] = mesh.nodes.pop(1)
    mesh.quads = {k: (9, 2, 3, 4) for k in mesh.quads}
    assert _dense_shell_snapshot(mesh) is None
    bvh = MeshElementBVH._connectivity_only(mesh)
    assert np.array_equal(bvh._shell_coordinates[7000][0], [0., 0., 0.])


def test_public_hybrid_generation_reaches_dense_path(monkeypatch):
    from anygeometry import GeometryModel
    from anymesher import mesh_bvh
    from anymesher.hybrid import generate_hybrid_mesh

    model = GeometryModel()
    face = model.add_plate(model.add_points([(0., 0., 0.), (1., 0., 0.),
                                              (1., 1., 0.), (0., 1., 0.)]))
    model.add_sheet((face,))
    hits = []

    def record(mesh):
        result = _dense_shell_snapshot(mesh)
        if result is not None:
            hits.append(len(result[0]))
        return result

    monkeypatch.setattr(mesh_bvh, "_dense_shell_snapshot", record)
    mesh = generate_hybrid_mesh(model, strategy="mapped", target_size=1/32)
    assert 1024 in hits and len(mesh.quads) == 1024


def test_copy_and_non_contiguous_coordinates_stay_detached():
    from copy import deepcopy

    mesh = deepcopy(_shells())
    mesh.nodes[1] = np.arange(6, dtype=float)[::2]
    assert _dense_shell_snapshot(mesh) is not None
    index = MeshElementBVH(mesh)
    index._shell_coordinates[7000][0, 0] = 5.
    assert index._shell_coordinates[6999][0, 0] == mesh.nodes[1][0] == 0.


def test_early_missing_node_precedes_later_malformed_coordinates():
    mesh = _shells()
    mesh.nodes[8] = np.array([0., 0.])
    mesh.quads[7000] = (1, 2, 3, 0)
    mesh.quads[6999] = (1, 2, 3, 8)
    with pytest.raises(MeshError, match="element 7000 references missing node 0"):
        MeshElementBVH(mesh)


def test_only_plain_homogeneous_data_uses_dense_snapshot(monkeypatch):
    assert _dense_shell_snapshot(_shells(size=511)) is None
    mesh = _shells()
    mesh.tris[3] = (1, 2, 3)
    assert _dense_shell_snapshot(mesh) is None
    mesh.tris.clear()
    mesh.nodes[1] = mesh.nodes[1].astype(np.float32)
    assert _dense_shell_snapshot(mesh) is None
    mesh.nodes[1] = mesh.nodes[1].astype(np.float64)
    mesh.quads[6990] = (True, 2, 3, 4)
    assert _dense_shell_snapshot(mesh) is None
    mesh.quads[6990] = (1, 2, 3, 4)
    assert _dense_shell_snapshot(mesh) is not None
    monkeypatch.setattr(Mesh, "mesh_hook", lambda self: None, raising=False)
    assert _dense_shell_snapshot(mesh) is None
