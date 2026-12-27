"""Whether the geometry library still runs its own functions.

A caller can put a function of its own in the place of one of ANYgeometry or
NumPy, to observe or stop what the library does.  Work may be left out only
where nobody can have noticed it, so this looks at where every function comes
from: that needs no list of functions, no earlier copy to compare with and no
order of imports.
"""
from __future__ import annotations

import sys
from functools import cached_property, partial
from types import FunctionType, MethodType

from .mesh import Mesh

_LIBRARIES = ("anygeometry", "anymesher", "numpy", "scipy", "shapely", "psutil", "threadpoolctl")  # what ANYgeometry imports
_KNOWN = frozenset((sys.stdlib_module_names - {"unittest"}) | set(_LIBRARIES))  # unittest: its mocks
_ALSO_USED = ("numpy", "numpy.linalg", "math")


def _known(module) -> bool:
    root = str(module).partition(".")[0]
    return root in _KNOWN or root.startswith("namedtuple_")  # what collections.namedtuple generates


def _is_foreign(value) -> bool:
    """Whether ``value``, or what it wraps, is defined outside the libraries and Python."""
    for _ in range(100):
        if isinstance(value, (staticmethod, classmethod, MethodType)):
            value = value.__func__
        elif isinstance(value, (partial, cached_property)):
            value = value.func
        elif isinstance(value, property):
            return any(_is_foreign(part) for part in (value.fget, value.fset, value.fdel) if part is not None)
        else:
            if isinstance(value, FunctionType):
                known = _known(value.__globals__.get("__name__"))
            else:
                known = _known(value.__module__ if isinstance(value, type) else type(value).__module__)
            if not known:
                return True
            wrapped = getattr(value, "__wrapped__", None) if callable(value) else None
            if wrapped is None:
                return False
            value = wrapped
    return True


def functions_replaced(geometry) -> bool:
    """Whether a function of ``geometry``, of ANYgeometry or of the NumPy it uses is someone else's.

    Functions set on other objects are for the caller to find: ordinary faces,
    edges and points hold none.
    """
    kinds = {Mesh}
    for name, module in list(sys.modules.items()):
        if name.partition(".")[0] != "anygeometry" and name not in _ALSO_USED:
            continue
        for value in list(vars(module).values()):
            if _is_foreign(value):
                return True
            if isinstance(value, type) and str(value.__module__).partition(".")[0] == "anygeometry":
                kinds.add(value)
    if any(_is_foreign(value) for kind in kinds for value in list(vars(kind).values())):
        return True
    return any(callable(getattr(type(geometry), name, None)) for name in vars(geometry))
