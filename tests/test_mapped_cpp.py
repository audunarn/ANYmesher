"""Mapped C++ boundary, public dispatch and reference equivalence."""

from types import SimpleNamespace

import numpy as np
import pytest
from anygeometry import GeometryModel, Straight

from anymesher import MeshError, _mapped_cpp, generate_mesh, mapped, native_cpp, quality_v2
from anymesher.mesh import Mesh
from anymesher.seeding import Seeding
from anymesher.refinement import SizeField, refine_at
from anymesher.serialize import mesh_to_dict


@pytest.fixture
def extension():
    if native_cpp._compiled is None:
        pytest.skip("requires compiled mapped kernels")
    return _mapped_cpp.require()


@pytest.mark.parametrize("module", [None, SimpleNamespace(mapped_demand=lambda *_: b"")])
def test_missing_or_partial_extension_fails_closed(monkeypatch, module):
    monkeypatch.setattr(native_cpp, "_compiled", module)
    with pytest.raises(MeshError, match="Rebuild"):
        mapped.generate_mesh(None, target_size=1., mapped_kernel="native")
    with pytest.raises(MeshError, match="unknown mapped kernel"):
        mapped.generate_mesh(None, target_size=1., mapped_kernel="automatic")


def test_default_does_not_request_mapped_extension(monkeypatch):
    model = GeometryModel()
    edges = model.add_polyline(model.add_points(
        [(0., 0., 0.), (1., 0., 0.), (1., 1., 0.), (0., 1., 0.)]), close=True)
    model.add_face(edges)
    monkeypatch.setattr(_mapped_cpp, "require", lambda: pytest.fail("unexpected extension"))
    assert generate_mesh(model, backend="mapped", target_size=.5).quads


def test_result_contracts_and_interrupt(monkeypatch):
    fake = SimpleNamespace()
    monkeypatch.setattr(_mapped_cpp, "require", lambda: fake)
    for raw in (b"", bytearray(16), np.array([0., np.nan]).tobytes(),
                np.array([1., 2.]).tobytes(), np.array([0., -1.]).tobytes()):
        fake.mapped_demand = lambda *_: raw
        with pytest.raises(MeshError):
            _mapped_cpp.cumulative_demand([1.], [1.])
    grid = np.arange(1, 5).reshape(2, 2)
    for offsets in ([0, 2, 3, -1], [0, 2, 3, 4], [0, 1, 3, 2], [0, 2, 3, 3]):
        fake.mapped_offsets = lambda *_: np.array(offsets, dtype=np.int64).tobytes()
        with pytest.raises(MeshError):
            _mapped_cpp.connectivity(grid, 1, 0, 1)
    fake.mapped_offsets = lambda *_: np.array([0, 2, 3, 1], dtype=np.int64).tobytes()
    with pytest.raises(MeshError, match="unassigned"):
        _mapped_cpp.connectivity(grid - 1, 1, 0, 1)

    def interrupt(*args):
        raise KeyboardInterrupt

    fake.mapped_coons = interrupt
    with pytest.raises(KeyboardInterrupt):
        _mapped_cpp.coons_grid(*([np.zeros((2, 3))] * 4))


def test_raw_input_validation(extension):
    one = np.ones(1).tobytes()
    with pytest.raises(TypeError):
        extension.mapped_demand(bytearray(one), one)
    for bad in (b"x", b"", one + one, np.array([np.inf]).tobytes(), bytes(8)):
        with pytest.raises(MeshError):
            extension.mapped_demand(one, bad)
    for args in [(3, 3, 2, -1, 1), (4, 3, 2, 0, 1), (3, 3, 0, 0, 1),
                 (3, 3, 2, 1, 1), (2, 2050, 1, 0, 2049)]:
        with pytest.raises(MeshError):
            extension.mapped_offsets(*args)
    with pytest.raises(MeshError):
        extension.mapped_quality(one, 3, 3, 2)
    side = np.zeros((2, 3)).tobytes()
    axis = np.arange(2, dtype=float).tobytes()
    with pytest.raises(MeshError):
        extension.mapped_coons(side, side, side, side, axis, axis[::-1])


def test_edge_demand_traversal(extension):
    lengths = np.array([.1, .2, 0., .7, .3])[::-1]
    sizes = np.array([.125, .12, .4, .09, .01])
    expected = np.concatenate(([0.], np.cumsum(lengths / sizes)))
    assert _mapped_cpp.cumulative_demand(lengths, sizes).tobytes() == expected.tobytes()


@pytest.mark.parametrize("step", [1, 2])
def test_corner_quality_in_cell_order(extension, step):
    u, v = np.indices((2 * step + 1, 3 * step + 1), dtype=np.float64)
    grid = np.stack((u, v, .1 * u * v), axis=-1)
    rows = np.arange(u.size).reshape(u.shape)
    cells = np.array([
        [rows[i, j], rows[i + step, j], rows[i + step, j + step], rows[i, j + step]]
        for i in range(0, 2 * step, step) for j in range(0, 3 * step, step)
    ], dtype=np.int64)
    expected = native_cpp.native_element_quality(grid.reshape(-1, 3), cells, 4)
    assert expected is not None
    actual = _mapped_cpp.corner_quality(grid, step)
    np.testing.assert_array_equal(actual, expected)
    # Call the scalar Python formula directly to avoid its native dispatch.
    reference = [quality_v2._quad_values(grid.reshape(-1, 3)[cell]) for cell in cells]
    np.testing.assert_allclose(actual, reference, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize("curved", [False, True])
def test_quadratic_beams_and_shells_match_reference(extension, curved):
    model = GeometryModel()
    if curved:
        a, b, c = model.add_points(((2., 0., 0.), (2**.5, 2**.5, 0.), (0., 2., 0.)))
        model.extrude([model.add_arc(a, b, c)], (0., 0., 2.))
        edges = [e for e, record in model.edges.items() if isinstance(record.curve, Straight)]
        zones = ()
    else:
        edges = model.add_polyline(model.add_points(
            [(0., 0., 0.), (2., 0., 0.), (2., 1., 0.), (0., 1., 0.)]), close=True)
        model.add_face(edges)
        zones = (refine_at((0., 0., 0.), .125),)
    options = dict(backend="mapped", target_size=.4, order="quadratic", beam_edges=edges,
                   refinements=zones, beam_offsets=dict.fromkeys(edges, (0., 0., .1)))
    expected = generate_mesh(model, **options)
    actual = generate_mesh(model, mapped_kernel="native", **options)
    assert mesh_to_dict(actual) == mesh_to_dict(expected)
    assert list(actual.beams.items()) == list(expected.beams.items())
    assert list(actual.nodes) == list(expected.nodes)
    assert all(p.tobytes() == expected.nodes[n].tobytes() for n, p in actual.nodes.items())


def test_public_native_validation_raises_mesh_error(extension, monkeypatch):
    model = GeometryModel()
    edge = model.add_line(*model.add_points([(0., 0., 0.), (1., 0., 0.)]))
    field = SizeField(model, .5)
    seeding = Seeding({edge: 2}, size_field=field)
    monkeypatch.setattr(SizeField, "size_at", lambda self, points: np.zeros(len(points)))
    with pytest.raises(MeshError, match="invalid mapped sizing sample"):
        generate_mesh(model, backend="mapped", mapped_kernel="native", target_size=.5,
                      beam_edges=[edge], seeding=seeding)
    assert seeding.divisions == {edge: 2}


def test_adapter_rejects_inconsistent_corners(extension):
    side = np.zeros((2, 3))
    bad = side.copy()
    bad[0, 0] = 1.
    with pytest.raises(MeshError, match="inconsistent mapped corner"):
        _mapped_cpp.coons_grid(side, side, bad, side)


def test_required_beam_corner_keeps_quadratic_midpoints(extension):
    model = GeometryModel()
    edge = model.add_line(*model.add_points([(0., 0., 0.), (1., 0., 0.)]))
    field = SizeField(model, .5)

    def build(kernels):
        seeding = Seeding({edge: 2})
        mesh = Mesh(order="quadratic")
        nodes = mapped._Counter()
        mapped._build_vertex_nodes(model, mesh, [edge], nodes)
        mapped._build_edge_nodes(model, mesh, [edge], seeding, field, nodes,
                                 required_corners={edge: {.25}}, kernels=kernels)
        assert seeding.divisions[edge] == 3
        return np.array([mesh.nodes[n] for n in mesh.nodes_of_edge[edge]])

    result = build(_mapped_cpp)
    assert result.tobytes() == build(None).tobytes()
    np.testing.assert_array_equal(result[:, 0], [0., .125, .25, .375, .5, .75, 1.])
