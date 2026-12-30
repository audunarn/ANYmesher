"""Native projection prefetch eligibility and portable job identity."""

from pathlib import Path
import pickle
import sys

import anygeometry
import pytest

from anymesher import _projection_batches as pb
from anymesher import _projection_runtime as runtime


def test_source_identity_tracks_relative_names_and_equal_length_edits(tmp_path):
    package = tmp_path / "geometry"
    package.mkdir()
    nested = package / "reference"
    nested.mkdir()
    source = nested / "helpers.py"
    source.write_bytes(b"v = 1")
    base = runtime._source_digest(package)
    (nested / "helpers.pyc").write_bytes(b"cache")
    assert runtime._source_digest(package) == base
    source.write_bytes(b"v = 2")
    assert runtime._source_digest(package) != base
    source.write_bytes(b"v = 1")
    source.rename(nested / "moved.py")
    assert runtime._source_digest(package) != base


def test_code_identity_includes_nested_constants():
    def first():
        return [n + 1 for n in range(4)]

    def second():
        return [n + 2 for n in range(4)]

    assert runtime._constant(first.__code__) != runtime._constant(second.__code__)
    assert runtime._constant(frozenset((0, 1))) == runtime._constant(frozenset((1, 0)))


@pytest.mark.parametrize("flag", [1, "1"])
def test_free_threaded_build_refused_even_if_gil_enabled(monkeypatch, flag):
    monkeypatch.setattr(runtime.sysconfig, "get_config_var", lambda name: flag)
    monkeypatch.setattr(sys, "_is_gil_enabled", lambda: True)
    assert not runtime._supported()


def test_unknown_native_implementation_fails_closed(monkeypatch):
    monkeypatch.setattr(anygeometry, "backend_info", lambda: {"backend": "native"})
    assert pb._backend() is None
    assert pb._identity() is None


@pytest.fixture
def native():
    info = anygeometry.backend_info()
    if info["backend"] != "native" or not runtime._supported():
        pytest.skip("requires the standard CPython native ANYgeometry build")
    assert pb._backend() == "native"
    assert runtime.matches(anygeometry, info)
    return info


def test_native_identity_is_portable_and_binary_sensitive(native, monkeypatch):
    identity = pb._identity()
    assert identity is not None and identity[4] == "native"
    assert pickle.loads(pickle.dumps(identity)) == identity
    digest = runtime._digest
    core = Path(native["module"])
    monkeypatch.setattr(runtime, "_digest", lambda path: b"x" * 32 if path == core else digest(path))
    assert pb._identity() != identity
    assert pb._process_job(({}, identity, [])) is pb._REFUSED


def test_live_native_implementation_and_build_changes_are_refused(native, monkeypatch):
    assert not runtime.matches(anygeometry, dict(native, module="different"))
    assert not runtime.matches(anygeometry, dict(native, build={}))
    assert not runtime.matches(anygeometry, dict(native, backend="python"))
    with monkeypatch.context() as patch:
        patch.setattr(anygeometry, "backend_info", lambda: {"backend": "python"})
        assert pb._backend() is None
    with monkeypatch.context() as patch:
        patch.setattr(runtime._CORE, "walk_classify", lambda *args: None)
        assert pb._backend() is None
    with monkeypatch.context() as patch:
        patch.setattr(runtime._BACKEND, "cover_count", lambda *args: None)
        assert pb._backend() is None
    with monkeypatch.context() as patch:
        patch.setattr(pb, "_gil_enabled", lambda: False)
        assert pb._backend() is None
    assert pb._backend() == "native"


def test_unreadable_sources_do_not_dispatch(native, monkeypatch):
    def missing(path):
        raise OSError("unreadable source")

    monkeypatch.setattr(runtime, "_source_digest", missing)
    assert pb._identity() is None


def test_runtime_drift_inside_worker_discards_results(monkeypatch):
    # Simulate a verified job with no faces to isolate the two worker checks.
    identity = (None, None, None, None, "native", b"first")
    checks = iter((identity, (*identity[:-1], b"second")))
    monkeypatch.setattr(pb, "_identity", lambda: next(checks))
    model = anygeometry.GeometryModel()
    assert pb._process_job((anygeometry.to_dict(model), identity, [])) is pb._REFUSED
    assert list(checks) == []
