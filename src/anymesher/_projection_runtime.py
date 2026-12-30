"""Fail-closed identity for ANYgeometry's native projection workers.

Only the parent and its standard CPython spawn workers participate. No kernel
is selected or imported here. The geometry package owns that decision.
"""

from __future__ import annotations

from hashlib import file_digest, sha256
from importlib.machinery import EXTENSION_SUFFIXES
import os
from pathlib import Path
import sys
import sysconfig
from types import BuiltinFunctionType, CodeType, FunctionType, ModuleType

import anygeometry


_BACKEND = sys.modules.get("anygeometry.backend")
_CORE = sys.modules.get("anygeometry._core")
_NATIVE_SELECTED = type(_BACKEND) is ModuleType and vars(_BACKEND).get("_CORE") is not None
_MODEL = sys.modules.get("anygeometry.model")
_SERIAL = sys.modules.get("anygeometry.serialization")
_KERNELS = ("plane_evaluate", "bspline_evaluate", "walk_classify", "cover_count",
            "bspline_surface_evaluate")


def _supported():
    # A stable ABI extension is not proof of free-threaded compatibility,
    # including when importing it turned the GIL back on.
    return (sys.implementation.name == "cpython"
            and sysconfig.get_config_var("Py_GIL_DISABLED") in (None, 0, "0")
            and "t" not in getattr(sys, "abiflags", "")
            and sys._is_gil_enabled())


def _bindings():
    modules = (anygeometry, _MODEL, _SERIAL, _BACKEND, _CORE)
    names = ("anygeometry", "anygeometry.model", "anygeometry.serialization",
             "anygeometry.backend", "anygeometry._core")
    paths = []
    for module, name in zip(modules, names):
        if type(module) is not ModuleType or sys.modules.get(name) is not module:
            return None
        path = vars(module).get("__file__")
        if type(path) is not str or path != module.__spec__.origin:
            return None
        paths.append(path)
    functions = []
    for name, module in (("backend_info", _BACKEND), ("to_dict", _SERIAL), ("from_dict", _SERIAL)):
        f = vars(module).get(name)
        if (type(f) is not FunctionType or f is not vars(anygeometry).get(name)
                or f.__globals__ is not vars(module) or f.__qualname__ != name):
            return None
        functions.append((f, f.__code__))
    if vars(_BACKEND).get("_CORE") is not _CORE or vars(_BACKEND).get("_KERNELS") is not _CORE:
        return None
    builtins = []
    for name in (*_KERNELS, "build_info"):
        f = vars(_CORE).get(name)
        if type(f) is not BuiltinFunctionType or f.__self__ is not _CORE or f.__name__ != name:
            return None
        if name in _KERNELS and vars(_BACKEND).get(name) is not f:
            return None
        builtins.append(f)
    return tuple(paths), tuple(functions), tuple(builtins)


def _capture():
    try:
        bindings = _bindings()
        if bindings is None or not _supported():
            return None
        paths, _, _ = bindings
        core = Path(paths[-1])
        if (core.name not in {"_core" + suffix for suffix in EXTENSION_SUFFIXES}
                or core.parent != Path(paths[0]).parent or not core.is_absolute()):
            return None
        build = _CORE.build_info()
        if (type(build) is not dict or build.get("abi") != "abi3" or build.get("core_api") != 1
                or type(build.get("limited_api")) is not int
                or not 0x03000000 <= build["limited_api"] <= sys.hexversion
                or not all(type(k) is str and type(v) in (str, int) for k, v in build.items())):
            return None
        return bindings, tuple(sorted(build.items()))
    except Exception:
        return None


_BASE = _capture()


def native_loaded(package):
    """A loaded native owner cannot downgrade to the Python-only proof."""
    return package is anygeometry and _NATIVE_SELECTED


def matches(package, info):
    """In-memory check for live owner state, also used on one-shot consumption."""
    if _BASE is None or package is not anygeometry:
        return False
    try:
        (paths, functions, builtins), build = _BASE
        current = _bindings()
        return (current is not None and current[0] == paths
                and all(f is g and c is d for (f, c), (g, d) in zip(functions, current[1]))
                and all(f is g for f, g in zip(builtins, current[2]))
                and _supported() and info["backend"] == "native"
                and info["module"] == paths[-1] and info["build"] == dict(build))
    except Exception:
        return False


def _digest(path):
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        digest = file_digest(stream, "sha256").digest()
        after = path.stat()
        if (not os.path.samestat(before, after) or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns):
            raise ValueError("projection runtime file changed during inspection")
        return digest


def _source_digest(root):
    """Include lazily imported geometry helpers as well as already loaded sources."""
    def failed(error):
        raise error

    result = sha256()
    for directory, folders, files in root.walk(on_error=failed):
        folders[:] = sorted(name for name in folders if name != "__pycache__")
        if any((directory / name).is_symlink() for name in folders):
            raise ValueError("unverifiable geometry source directory")
        for name in sorted(files):
            path = directory / name
            if path.is_symlink():
                raise ValueError("unverifiable geometry source link")
            if path.suffix == ".py":
                result.update(os.fsencode(path.relative_to(root)))
                result.update(b"\0")
                result.update(_digest(path))
    return result.digest()


def _constant(value):
    """Stable across independent processes, including nested code and hash seeds."""
    if type(value) is CodeType:
        return ("code", value.co_code, value.co_names, value.co_varnames, value.co_freevars,
                value.co_cellvars, value.co_exceptiontable, _constant(value.co_consts))
    if type(value) is tuple:
        return ("tuple", tuple(map(_constant, value)))
    if type(value) is frozenset:
        return ("set", sorted(repr(_constant(v)) for v in value))
    return (type(value).__name__, repr(value))


def source_identity():
    """Same source proof for either geometry backend in a spawned process."""
    try:
        package = Path(anygeometry.__file__)
        if package.name != "__init__.py" or not package.is_absolute():
            return None
        mesher = Path(__file__).parent
        local = tuple(_digest(mesher / name) for name in (
            "_projection_runtime.py", "_projection_batches.py", "_parallel_pool.py",
            "charts.py", "quad/domain.py"))
        return (local, _source_digest(package.parent))
    except Exception:
        return None


def fingerprint(methods):
    """Portable identity at dispatch and completion. No disk I/O per query."""
    try:
        (paths, functions, _), build = _BASE
        root = Path(paths[0]).parent
        if any(Path(p).parent != root or not p.endswith(".py") for p in paths[:-1]):
            return None
        # On-disk sources alone cannot identify already loaded entry points.
        code = tuple(sha256(ascii(_constant(f.__code__)).encode("ascii")).digest()
                     for f in (*methods, *(f for f, _ in functions)))
        sources = source_identity()
        if sources is None:
            return None
        return (sys.executable, sys.implementation.cache_tag, sysconfig.get_config_var("SOABI"),
                paths, build, code, _digest(Path(paths[-1])), sources)
    except Exception:
        return None
