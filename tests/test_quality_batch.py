"""The accelerated compatibility report has the same scalar arithmetic."""
import importlib
import math

import numpy as np
import pytest

from anymesher import Mesh, verify_mesh_quality

quality = importlib.import_module("anymesher.quality")


def _mixed(seed=123, count=527):
    rng = np.random.default_rng(seed)
    mesh = Mesh()
    for i in range(count):
        k = 3 if i % 2 else 4
        nodes = tuple(range(10*i, 10*i + (2*k if i % 3 else k)))
        for node in nodes:
            mesh.nodes[node] = rng.normal(size=3)
        (mesh.tris if k == 3 else mesh.quads)[10000-i] = nodes
    return mesh


def _compare(mesh, monkeypatch):
    assert quality._batchable(mesh)
    actual = verify_mesh_quality(mesh)
    # Compare every individual metric. Equal extrema alone can hide a
    # different rounding decision on a single element.
    assert quality._batch_metrics(mesh) == quality._scalar_metrics(mesh)
    monkeypatch.setattr(quality, "_batchable", lambda _: False)
    assert actual == verify_mesh_quality(mesh)


def test_nonplanar_mixed_quadratic_across_batch_edges(monkeypatch):
    _compare(_mixed(count=1031), monkeypatch)


@pytest.mark.parametrize("width", [math.nextafter(5., 0.), 5., math.nextafter(5., 6.)])
def test_warning_boundaries_and_degenerate_normals(width, monkeypatch):
    mesh = _mixed(count=35)
    for i, cell in enumerate(mesh.quads.values()):
        height = 0. if i % 2 else 1.
        for node, xyz in zip(cell, ((0, 0, 0), (width, 0, 0),
                                    (width, height, 0), (0, height, 0))):
            mesh.nodes[node] = np.array(xyz, dtype=float)
    with np.errstate(all="raise"):
        _compare(mesh, monkeypatch)


@pytest.mark.parametrize("edit", ["corner", "point", "missing", "extreme", "custom_norm"])
def test_unsupported_mesh_or_replaced_lookup_uses_original_path(edit, monkeypatch):
    mesh = _mixed(count=34)
    if edit == "corner":
        mesh.corners_of = lambda _: (_ for _ in ()).throw(RuntimeError("original corner"))
    elif edit == "point":
        mesh.nodes[0] = mesh.nodes[0].astype(np.float32)
    elif edit == "missing":
        del mesh.nodes[0]
    elif edit == "extreme":
        mesh.nodes[0][1] = 2.**-101
    else:
        monkeypatch.setattr(np.linalg, "norm", lambda _: (_ for _ in ()).throw(
            RuntimeError("original norm")))
    assert not quality._batchable(mesh)
    if edit == "missing":
        with pytest.raises(KeyError):
            verify_mesh_quality(mesh)
    elif edit in ("corner", "custom_norm"):
        with pytest.raises(RuntimeError, match="original"):
            verify_mesh_quality(mesh)
    else:
        assert verify_mesh_quality(mesh).num_shell_elements == 34


def test_all_collapsed_and_exponent_endpoints(monkeypatch):
    mesh = _mixed(count=40)
    for k, point in mesh.nodes.items():
        point[:] = 0.
        if k % 40 >= 10:
            point[:] = (math.copysign(2.**100, 1 if k % 2 else -1), 2.**-100, 0.)
    with np.errstate(all="raise"):
        _compare(mesh, monkeypatch)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_coordinates_retain_scalar_path(monkeypatch, bad):
    mesh = _mixed(count=32)
    mesh.nodes[0][0] = bad
    assert not quality._batchable(mesh)
    marker = RuntimeError("scalar path")

    def observe(value):
        assert value is mesh
        raise marker

    monkeypatch.setattr(quality, "_scalar_metrics", observe)
    with pytest.raises(RuntimeError) as caught:
        verify_mesh_quality(mesh)
    assert caught.value is marker


def test_preimport_norm_hook_is_not_mistaken_for_native_math(monkeypatch):
    import sys

    name = "anymesher._quality_with_override"
    marker = RuntimeError("original norm")

    def fail(_):
        raise marker

    monkeypatch.setattr(np.linalg, "norm", fail)
    spec = importlib.util.spec_from_file_location(name, quality.__file__)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    mesh = _mixed(count=40)
    assert not module._batchable(mesh)
    with pytest.raises(RuntimeError) as caught:
        module.verify_mesh_quality(mesh)
    assert caught.value is marker


@pytest.mark.parametrize("module,name,op", quality._OPERATIONS,
                         ids=[name for _, name, _ in quality._OPERATIONS])
def test_rebound_operation_disables_batch(module, name, op, monkeypatch):
    mesh = _mixed(count=32)
    assert quality._batchable(mesh)
    with monkeypatch.context() as patch:
        patch.setattr(module, name, lambda *args, **kw: op(*args, **kw))
        assert not quality._batchable(mesh)


def test_capacity_and_class_guards(monkeypatch):
    assert not quality._batchable(_mixed(count=31))
    mesh = _mixed(count=32)
    assert quality._batchable(mesh)
    with monkeypatch.context() as patch:
        patch.setattr(Mesh, "corners_of", lambda self, element_id: ())
        assert not quality._batchable(mesh)
    for n in range(8*32 - len(mesh.nodes)):
        mesh.nodes[-1-n] = np.zeros(3)
    assert quality._batchable(mesh)
    mesh.nodes[-10000] = np.zeros(3)
    assert not quality._batchable(mesh)


@pytest.mark.parametrize("value", [math.nextafter(2.**100, math.inf), math.ulp(0.)])
def test_later_coordinate_blocks_are_checked(value):
    mesh = _mixed(count=360)
    assert len(mesh.nodes) > 1024
    last = mesh.nodes[next(reversed(mesh.nodes))]
    last[1] = -0.
    assert quality._batchable(mesh)
    last[1] = value
    assert not quality._batchable(mesh)


def test_nonstandard_or_ambiguous_tables_preserve_corner_lookup():
    class Table(dict):
        pass

    mesh = _mixed(count=36)
    mesh.tris = Table(mesh.tris)
    assert not quality._batchable(mesh)
    mesh.tris = dict(mesh.tris)
    key = next(iter(mesh.tris))
    row = mesh.tris.pop(key)
    mesh.tris[np.int64(key)] = row
    assert not quality._batchable(mesh)
    mesh.tris.pop(key)
    mesh.tris[next(iter(mesh.quads))] = row
    assert not quality._batchable(mesh)
