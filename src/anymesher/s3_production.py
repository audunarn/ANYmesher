"""Production preparation for qualified three-node shell meshes.

The low-level quality and repair modules deliberately accept explicit physical
normal authority.  This module is the production bridge: it derives that
authority from oriented ANYgeometry ``Sheet``/``FaceUse`` records, applies the
bounded repair exactly once, and emits deterministic, JSON-safe provenance.

Nothing in this module can select a legacy triangle.  A missing or ambiguous
owner, an unsupported T6, or exhausted repair raises a typed S3 rejection.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import fields
from abc import ABCMeta
from enum import Enum, EnumType
from itertools import compress
from math import tau
import sys
from types import (BuiltinFunctionType, ClassMethodDescriptorType, FunctionType, MethodDescriptorType,
                   WrapperDescriptorType)
import warnings
from uuid import UUID
from numbers import Integral
from typing import Any

import numpy as np

from anygeometry.errors import GeometryError
from anygeometry.model import GeometryModel

from .errors import MeshError
from .mapped import oriented_shell_normal_contributions
from .mesh import Mesh
from .s3_quality import (
    DEFAULT_S3_QUALITY_POLICY,
    S3_QUALITY_CONTRACT_ID,
    S3_TARGET_QUALITY_POLICY,
    S3QualityError,
    S3QualityPolicy,
    assert_s3_admissible,
)
from .s3_repair import (
    DEFAULT_S3_REPAIR_POLICY,
    S3_REPAIR_CONTRACT_ID,
    S3RepairError,
    S3RepairPolicy,
    repair_s3_admission,
)

__all__ = [
    "QUALIFIED_S3_FORMULATION_ID",
    "QUALIFIED_S3_PRODUCTION_CONTRACT_ID",
    "S3OwnerAuthorityError",
    "prepare_qualified_s3_mesh",
    "prepare_source_bound_qualified_s3_mesh",
]


QUALIFIED_S3_PRODUCTION_CONTRACT_ID = (
    # V2: repair works towards the preferred target and admission enforces the
    # solver floor; the record carries both policies and target attainment.
    "ANYMESHER_QUALIFIED_S3_PRODUCTION_PREPARATION_V2"
)
# Exact formulation identity qualified by ANYsolver's accepted V6W record.
# The mesher binds this identity but does not import solver mechanics.
QUALIFIED_S3_FORMULATION_ID = "CANDIDATE_E4_PL_S3_V2D_NATIVE_PARITY_V1"


class S3OwnerAuthorityError(S3QualityError):
    """Physical Sheet/FaceUse normal authority is absent or ambiguous."""


def _vector_tuple(
    value: Sequence[float], *, label: str
) -> tuple[float, float, float]:
    made = np.asarray(value, dtype=float)
    if made.shape != (3,) or not np.all(np.isfinite(made)):
        raise S3OwnerAuthorityError(f"{label} must be a finite three-vector")
    length = float(np.linalg.norm(made))
    if length <= 0.0:
        raise S3OwnerAuthorityError(f"{label} must be nonzero")
    unit = made / length
    return tuple(
        0.0 if component == 0.0 else float(component) for component in unit
    )  # type: ignore[return-value]


def _exact_identifier(value, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise S3OwnerAuthorityError(f'{label} must be an integer identifier')
    return int(value)


def _element_face_map(mesh: Mesh) -> dict[int, int]:
    shell_ids = {_exact_identifier(value, 'shell element ID') for value in mesh.shells}
    faces_by_element: dict[int, list[int]] = {
        element_id: [] for element_id in shell_ids
    }
    for face_id, element_ids in mesh.elements_of_face.items():
        face_id = _exact_identifier(face_id, 'geometry face ID')
        for element_id in element_ids:
            made_id = _exact_identifier(element_id, 'face element ID')
            if made_id in faces_by_element:
                faces_by_element[made_id].append(face_id)
    result: dict[int, int] = {}
    for element_id in sorted(shell_ids):
        face_ids = tuple(sorted(set(faces_by_element[element_id])))
        if len(face_ids) != 1:
            raise S3OwnerAuthorityError(
                f"shell element {element_id} needs exactly one geometry-face "
                f"association; found {face_ids}"
            )
        result[element_id] = face_ids[0]
    return result


def _face_use_ids(geometry: GeometryModel) -> dict[int, tuple[int, ...]]:
    grouped: dict[int, list[int]] = {}
    for use_id, use in sorted(geometry.face_uses.items()):
        grouped.setdefault(int(use.face_id), []).append(int(use_id))
    return {face_id: tuple(values) for face_id, values in sorted(grouped.items())}


def _physical_owner_normal(
    geometry: GeometryModel,
    mesh: Mesh,
    *,
    element_id: int,
    face_id: int,
    face_use_ids: Mapping[int, Sequence[int]],
    projected_uv=None,
    _scalar_replies=None,
) -> tuple[float, float, float]:
    uses = tuple(int(value) for value in face_use_ids.get(face_id, ()))
    if not uses:
        raise S3OwnerAuthorityError(
            f"shell element {element_id} face {face_id} lacks authoritative "
            "Sheet/FaceUse normal"
        )
    try:
        corners = np.asarray(
            [mesh.nodes[node_id] for node_id in mesh.corners_of(element_id)],
            dtype=float,
        )
    except (KeyError, MeshError) as error:
        raise S3OwnerAuthorityError(
            f"shell element {element_id} has incomplete owner-normal geometry"
        ) from error
    if (
        corners.ndim != 2
        or corners.shape[1:] != (3,)
        or not np.all(np.isfinite(corners))
    ):
        raise S3OwnerAuthorityError(
            f"shell element {element_id} has invalid coordinates for "
            "owner-normal projection"
        )
    centroid = np.mean(corners, axis=0)
    try:
        if projected_uv is None:
            reply = None if _scalar_replies is None else _scalar_replies.take_scalar(
                geometry, face_id, centroid)
            _projected, uv, _distance = (
                geometry.project_to_face(face_id, centroid) if reply is None else reply)
        else:
            uv = projected_uv
        geometric = np.asarray(geometry.face_normal(face_id, *uv), dtype=float)
    except (GeometryError, KeyError, TypeError, ValueError) as error:
        raise S3OwnerAuthorityError(
            f"shell element {element_id} face {face_id} owner-normal evaluation failed"
        ) from error
    geometric_tuple = _vector_tuple(
        geometric,
        label=f"shell element {element_id} face {face_id} geometric normal",
    )
    geometric = np.asarray(geometric_tuple, dtype=float)
    candidates = []
    for use_id in uses:
        use = geometry.face_uses[use_id]
        candidates.append(float(int(use.orientation)) * geometric)
    reference = candidates[0]
    angular_floor = max(
        float(geometry.tolerance.angular),
        64.0 * float(np.finfo(float).eps),
    )
    for candidate in candidates[1:]:
        if float(np.dot(reference, candidate)) <= angular_floor:
            raise S3OwnerAuthorityError(
                f"shell element {element_id} face {face_id} has conflicting "
                "authoritative Sheet/FaceUse normals"
            )
    return _vector_tuple(
        np.sum(np.asarray(candidates, dtype=float), axis=0),
        label=f"shell element {element_id} face {face_id} physical owner normal",
    )


def _shell_owner_projection_uv(geometry, mesh, face_by_element):
    """Batch only the owner-qualified topology sweep projection capability.

    Missing capabilities, custom scalar protocols and unsupported faces retain
    scalar evaluation. Expected batch errors replay the original scalar route
    so its element-specific authority rejection remains unchanged.
    """
    if (type(geometry) is not GeometryModel
            or getattr(geometry.project_to_face, '__func__', None) is not GeometryModel.project_to_face
            or getattr(geometry.face_normal, '__func__', None) is not GeometryModel.face_normal):
        return {}
    project = getattr(geometry, 'project_to_face_many', None)
    boundary = getattr(geometry, 'face_boundary_uv', None)
    if not callable(project) or not callable(boundary):
        return {}
    groups = {}
    supported = {}
    try:
        for element in sorted(face_by_element):
            face_id = face_by_element[element]
            face = geometry.faces[face_id]
            if face_id not in supported:
                supported[face_id] = boundary(face_id, face.loop[0].edge, 0.) is not None
            if not supported[face_id]:
                continue
            corners = np.asarray([mesh.nodes[node] for node in mesh.corners_of(element)], dtype=float)
            if corners.ndim != 2 or corners.shape[1:] != (3,) or not np.all(np.isfinite(corners)):
                return {}
            groups.setdefault(face_id, []).append((element, np.mean(corners, axis=0)))
        made = {}
        for face_id, rows in groups.items():
            _, uv, _ = project(face_id, np.asarray([point for _, point in rows]))
            uv = np.asarray(uv, dtype=float)
            if uv.shape != (len(rows), 2) or not np.all(np.isfinite(uv)):
                return {}
            made.update((element, coordinates) for (element, _), coordinates in zip(rows, uv))
        return made
    except (GeometryError, KeyError, TypeError, ValueError):
        return {}


_NATIVE_OWNER_NORMAL = _physical_owner_normal  # only this function is ever handed replies


def _scalar_owner_replies(geometry, mesh, face_by_element, face_use_ids, projected_uv):
    """Opt-in worker answers for the scalar owner projections of ordinary cylinders, or None.

    Requests exactly the original ``project_to_face(face_id, centroid)`` calls that
    ``_physical_owner_normal`` will make (same centroid expression on identical
    arrays, same order); nothing is inserted into ``projected_uv`` or the trace.
    Only standard, unparameterized ``Cylinder`` faces qualify, without those of a
    full turn with one loop: ANYgeometry keeps boxes of such a trim and answers
    faster than a worker can be started.  Nothing is
    scanned unless the model, consumer, ``np.mean`` and mesh are the native passive
    ones with plain ids and exact float64 ``(3,)`` coordinates (else decline: the
    original loop runs, so no custom protocol is called speculatively).
    """
    from ._projection_options import requested_workers  # stdlib only
    if requested_workers() < 2 or type(mesh) is not Mesh:
        return None  # disabled or invalid configuration loads nothing
    if _physical_owner_normal is not _NATIVE_OWNER_NORMAL:
        return None
    from anygeometry import Cylinder
    from ._projection_batches import (
        native_mean, native_mesh, plain_body, plain_point, prefetch_scalar_projections, scalar_usable)
    if (not scalar_usable(geometry) or not native_mean()
            or not native_mesh(mesh, "nodes", "quads", "tris")
            or type(face_by_element) is not dict or type(face_use_ids) is not dict
            or type(projected_uv) is not dict):
        return None
    nodes, quads, tris = mesh.nodes, mesh.quads, mesh.tris
    requests, cylinder = [], {}
    try:
        for element_id in sorted({**quads, **tris}):
            if type(element_id) is not int:
                return None
            face_id = face_by_element[element_id]
            if projected_uv.get(element_id) is not None or not face_use_ids.get(face_id):
                continue
            if face_id not in cylinder:
                face = geometry.faces[face_id]
                surface = face.surface
                cylinder[face_id] = (type(surface) is Cylinder and face.parameterization is None
                                     and (bool(face.holes) or abs(surface.sweep_angle) != tau))
            if cylinder[face_id]:
                # Mesh.corners_of: quad corners win over a same-id triangle's.
                body, count, widths = ((quads[element_id], 4, (4, 8)) if element_id in quads
                                       else (tris[element_id], 3, (3, 6)))
                if not plain_body(body, widths):
                    return None
                rows = [nodes[node] for node in body[:count]]
                if not all(plain_point(row) for row in rows):
                    return None
                requests.append((face_id, np.mean(np.asarray(rows, dtype=float), axis=0)))
    except (AttributeError, KeyError, MeshError, TypeError, ValueError):
        return None  # the original loop reports its own authority error
    return prefetch_scalar_projections(geometry, requests, poll=lambda label: None)


def _owner_normals_by_face(geometry, mesh, face_by_element, face_use_ids, projected_uv, selected):
    """Physical owner normals of the elements that need no single evaluation, by face.

    Bit for bit what ``_physical_owner_normal`` returns: ANYgeometry's ``closest_point_normals`` answers a position only
    with the bits of ``project_to_face`` and ``face_normal``. An element whose closest point lies on the edge of its
    face, whose data are not ordinary or that would be refused is left out; the single evaluation then
    answers or refuses it, in element order.
    """
    # Data are read here before the element that the single evaluation would refuse first: library data only.
    if (not _deferred_quad_authority_supported(geometry, mesh, S3RepairPolicy(), DEFAULT_S3_QUALITY_POLICY, None)
            or np.geterr()['under'] != 'ignore' or 'log' in np.geterr().values()
            or any(type(table) is not dict for table in (mesh.nodes, mesh.quads, mesh.tris))
            or any(type(point) is not np.ndarray or point.dtype.kind not in 'fiu' for point in mesh.nodes.values())
            or _physical_owner_normal is not _NATIVE_OWNER_NORMAL
            or getattr(geometry.project_to_face, '__func__', None) is not GeometryModel.project_to_face
            or getattr(geometry.face_normal, '__func__', None) is not GeometryModel.face_normal):
        return {}
    try:
        from anygeometry import closest_point_normals
    except ImportError:  # an ANYgeometry without it
        return {}
    # What the single evaluation would report, it reports itself.
    strict = dict.fromkeys(("divide", "over", "invalid"), "raise")
    made = {}
    groups: dict[int, list[int]] = {}
    try:
        for element_id in sorted(mesh.shells):  # the order of the single evaluations, also where IDs tie
            if selected is None or element_id in selected:
                groups.setdefault(face_by_element[element_id], []).append(element_id)
        # First everything that is refused without a question to the geometry, for all elements.
        if not float(geometry.tolerance.angular) < 0.5:
            return {}
        centroids, orientations = {}, {}
        for face_id, element_ids in groups.items():
            orientations[face_id] = [float(int(geometry.face_uses[use].orientation))
                                     for use in face_use_ids.get(face_id, ())]
            if len(set(orientations[face_id])) != 1:  # no use, or uses that disagree
                return {}
            # Quadrilaterals and triangles together, in element order: a question on a cylinder face can
            # settle a later one, never an earlier one.
            rows_of: dict[int, list[int]] = {}
            for row, element_id in enumerate(element_ids):
                rows_of.setdefault(len(mesh.corners_of(element_id)), []).append(row)
            centroids[face_id] = np.empty((len(element_ids), 3))
            for count, rows in rows_of.items():
                with np.errstate(**strict):
                    corners = np.asarray([[mesh.nodes[node] for node in mesh.corners_of(element_ids[row])]
                                          for row in rows], dtype=float)
                    # Larger coordinates (and NaN) can have a single evaluation refuse or report an overflow.
                    if corners.shape != (len(rows), count, 3) or not (np.abs(corners) < 1e100).all():
                        return {}
                    total = corners[:, 0]
                    for corner in range(1, count):  # the order of np.mean(corners, axis=0)
                        total = total + corners[:, corner]
                    centroids[face_id][rows] = total / count
        for face_id, element_ids in groups.items():
            asked = [projected_uv.get(element_id) is None for element_id in element_ids]
            if not any(asked):
                continue
            element_ids = list(compress(element_ids, asked))
            normals, known = closest_point_normals(geometry, face_id, centroids[face_id][asked])
            if not known.any():
                continue
            with np.errstate(**strict):
                geometric = _unit_rows(normals[known])
                owner, *more = [orientation * geometric for orientation in orientations[face_id]]
                for candidate in more:
                    owner = owner + candidate
                owner = _unit_rows(owner)
            made.update(zip(compress(element_ids, known.tolist()), map(tuple, owner.tolist())))
    except (ArithmeticError, GeometryError, KeyError, MeshError, TypeError, ValueError):
        return {}
    return made


def _unit_rows(rows):
    """``_vector_tuple`` for rows that are finite and not zero (the caller raises on a zero length)."""
    unit = rows / np.sqrt(np.vecdot(rows, rows))[:, None]
    return np.where(unit == 0.0, 0.0, unit)


def _shell_owner_authority(
    geometry: GeometryModel,
    mesh: Mesh,
    *,
    _certified_uv=None,
    _element_ids=None,
    _trace=None,
) -> tuple[
    dict[int, tuple[float, float, float]],
    dict[int, dict[str, Any]],
]:
    """Owner normals and sources for every shell, or normals for ``_element_ids``.

    The UV routing (certified, batched, scalar) is always prepared for every
    shell, so a subset gets exactly the normals the full pass gives it.
    ``_trace`` receives the routing inputs for the caller's identity check.
    """
    face_by_element = _element_face_map(mesh)
    face_use_ids = _face_use_ids(geometry)
    from .material_source_transfer import _validated_curvilinear_reference_uv
    certified_uv = (_validated_curvilinear_reference_uv(geometry, mesh)
                    if _certified_uv is None else _certified_uv)
    # Curvilinear cells use the owner's proven source reference map, never
    # a nearest-point projection of their flat physical centroid.
    ordinary = {element: face for element, face in face_by_element.items()
                if element not in certified_uv}
    projected_uv = (_shell_owner_projection_uv(geometry, mesh, ordinary)
                    if ordinary else {})
    projected_uv.update(certified_uv)
    if _trace is not None:
        _trace.update(face_by_element=face_by_element, face_use_ids=face_use_ids,
                      projected_uv=projected_uv)
    selected = None if _element_ids is None else set(_element_ids)
    ready = _owner_normals_by_face(geometry, mesh, face_by_element, face_use_ids, projected_uv, selected)
    # Opt-in workers answer only the scalar projections still to run (full pass only).
    replies = None if selected is not None else _scalar_owner_replies(
        geometry, mesh, face_by_element, face_use_ids, {**projected_uv, **ready} if ready else projected_uv)
    # Replies go only to the original consumer; a replaced one keeps its original kwargs.
    extra = ({"_scalar_replies": replies}
             if replies is not None and _physical_owner_normal is _NATIVE_OWNER_NORMAL else {})
    normals = {
        element_id: ready[element_id] if element_id in ready else _physical_owner_normal(
            geometry,
            mesh,
            element_id=element_id,
            face_id=face_by_element[element_id],
            face_use_ids=face_use_ids,
            projected_uv=projected_uv.get(element_id),
            **extra,
        )
        for element_id in sorted(mesh.shells)
        if selected is None or element_id in selected
    }
    if selected is not None:
        return normals, {}
    sources = {
        element_id: {
            "face_id": int(face_by_element[element_id]),
            "face_use_ids": [
                int(value)
                for value in face_use_ids[face_by_element[element_id]]
            ],
            "sheet_ids": [
                int(geometry.face_uses[use_id].sheet_id)
                for use_id in face_use_ids[face_by_element[element_id]]
            ],
        }
        for element_id in sorted(mesh.shells)
    }
    return normals, sources


def _same_float_rows(first, second) -> bool:
    """Exact equality of what ``np.asarray(..., dtype=float)`` makes of both."""
    if first is second:
        return True
    if first is None or second is None:
        return False
    try:
        left = np.asarray(first, dtype=float)
        right = np.asarray(second, dtype=float)
    except Exception:
        return False
    return left.shape == right.shape and left.tobytes() == right.tobytes()


def _corner_rows(mesh: Mesh, element_id: int):
    return [mesh.nodes[node_id] for node_id in mesh.corners_of(element_id)]


_PLAIN_SCALARS = (type(None), bool, int, float, complex, str, bytes, UUID)
_PLAIN_CONTAINERS = (dict, list, tuple, set, frozenset)
_LIBRARY_ROOTS = ("anygeometry", "anymesher")
_NUMERIC_KINDS = "biufc"
# Metaclasses whose class attribute reads and subclass checks run no caller code.
_PLAIN_METACLASSES = (type, ABCMeta, EnumType)


def _is_one_of(kind, kinds) -> bool:
    """Identity membership: never hashes or compares a caller's class."""
    for candidate in kinds:
        if kind is candidate:
            return True
    return False


def _library_plain(roots, *, skip=(), numbers=None) -> bool:
    """Whether everything reachable from ``roots`` is library data or plain data.

    Exact builtin scalars, exact containers, exact NumPy arrays and scalars of
    numeric dtype, and objects whose exact type is defined in ANYgeometry or
    ANYmesh (followed through their ``__dict__`` and ``__slots__``).  Types are
    compared by identity and only classes with a plain metaclass are inspected
    further; instance state is read through ``object.__getattribute__``.  So no
    caller code runs here (defence in depth; caller hooks are not defended by
    the contract).  Anything else fails.  ``numbers`` collects the floating
    point values met on the way, as arrays.
    """
    stack = list(roots)
    seen = {id(value) for value in skip}
    while stack:
        value = stack.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        kind = type(value)
        if not _is_one_of(type(kind), _PLAIN_METACLASSES):
            return False
        if _is_one_of(kind, _PLAIN_SCALARS):
            if numbers is not None and kind is float:
                numbers.append(np.array([value]))
            continue
        if _is_one_of(kind, _PLAIN_CONTAINERS):
            if kind is dict:
                stack.extend(value.keys())
                stack.extend(value.values())
            else:
                stack.extend(value)
            continue
        if kind is np.ndarray:
            if value.dtype.kind not in _NUMERIC_KINDS:
                return False
            if numbers is not None and value.dtype.kind in "fc":
                numbers.append(value.ravel())
            continue
        if issubclass(kind, np.generic):
            if kind.__module__ != "numpy" or np.dtype(kind).kind not in _NUMERIC_KINDS:
                return False
            if numbers is not None and np.dtype(kind).kind in "fc":
                numbers.append(np.array([value]))
            continue
        module = kind.__module__
        if type(module) is not str or module.partition(".")[0] not in _LIBRARY_ROOTS:
            return False
        if issubclass(kind, Enum):
            continue
        try:
            state = object.__getattribute__(value, "__dict__")
        except AttributeError:
            state = {}
        if type(state) is not dict:
            return False
        stack.extend(state.values())
        for klass in kind.__mro__:
            slots = klass.__dict__.get("__slots__", ())
            for name in ((slots,) if isinstance(slots, str) else slots):
                if name not in ("__dict__", "__weakref__"):
                    try:
                        stack.append(object.__getattribute__(value, name))
                    except AttributeError:
                        continue
    return True


def _deferred_quad_authority_supported(
    geometry, mesh, repair_policy, quality_policy, target_policy,
) -> bool:
    """Whether quads may be checked after repair (contract P1, owner 2026-11-28).

    Only an exact ``Mesh`` and ``GeometryModel`` outside a transaction, exact
    S3 policy types, a NumPy error state without ``"call"`` and library or
    plain data throughout (``_library_plain``: every mesh attribute, the
    geometry tolerance, the used faces and their boundary edges) qualify.
    A fixed gate that does not depend on the values evaluated.  Caller hooks
    are not defended beyond it; the input snapshot keeps them fail-closed.
    """
    if type(mesh) is not Mesh or type(geometry) is not GeometryModel:
        return False
    if (type(repair_policy) is not S3RepairPolicy
            or type(quality_policy) is not S3QualityPolicy
            or (target_policy is not None and type(target_policy) is not S3QualityPolicy)):
        return False
    if any(mode == "call" for mode in np.geterr().values()):
        return False
    if getattr(geometry, "_transaction_journal", None) is not None:
        return False
    try:
        mesh_state = object.__getattribute__(mesh, "__dict__")
    except AttributeError:
        return False
    if type(mesh_state) is not dict or not _library_plain(
            list(mesh_state.values()) + [repair_policy, quality_policy, target_policy],
            skip=(geometry,)):
        return False
    try:
        faces = [geometry.faces[face_id] for face_id in sorted(set(_element_face_map(mesh).values()))]
        tolerance = geometry.tolerance
        # Types first: no attribute of a face is read before it is known to be
        # library data (its loops and uses are covered by the same walk).
        if not _library_plain(faces + [tolerance], skip=(geometry,)):
            return False
        edges = [geometry.edges[use.edge] for face in faces
                 for loop in (face.loop, *face.holes) for use in loop]
    except Exception:
        return False
    return _library_plain(edges, skip=(geometry,))


def _float_key(value):
    """Exact identity of what ``np.asarray(value, dtype=float)`` makes of it."""
    if value is None:
        return None
    try:
        made = np.asarray(value, dtype=float)
    except Exception as error:
        return ("unreadable", type(error))
    return (made.shape, made.tobytes())


def _owner_input_key(mesh: Mesh, element_id: int, face_by_element):
    """The mesh-side inputs of ``_physical_owner_normal`` for one shell, as exact bytes."""
    try:
        corners = _float_key(_corner_rows(mesh, element_id))
    except Exception as error:
        corners = ("unreadable", type(error))
    return (face_by_element.get(element_id), element_id in mesh.quads,
            element_id in mesh.tris, corners)


def _corner_rows(mesh: Mesh, element_id: int):
    return [mesh.nodes[node_id] for node_id in mesh.corners_of(element_id)]


def _owner_input_snapshot(geometry, mesh: Mesh) -> dict[str, Any]:
    """Raw owner inputs of every input shell, taken before any evaluation.

    Face-use records are kept by identity: any replaced record (orientation,
    sheet, face) counts as a change.
    """
    faces = _element_face_map(mesh)
    return {
        "face_uses": dict(geometry.face_uses),
        "shells": {element_id: _owner_input_key(mesh, element_id, faces)
                   for element_id in sorted(mesh.shells)},
    }


def _same_face_uses(snapshot: Mapping[str, Any], geometry) -> bool:
    live = dict(geometry.face_uses)
    recorded = snapshot["face_uses"]
    if len(live) != len(recorded):
        return False
    for use_id, use in recorded.items():
        if live.get(use_id) is not use:
            return False
    return True


def _deferred_owner_inputs_unchanged(
    geometry,
    made: Mesh,
    triangle_ids: Sequence[int],
    snapshot: Mapping[str, Any],
    pass_one: Mapping[str, Any],
    pass_two: Mapping[str, Any],
) -> bool:
    """Whether pass 2 evaluated every non-triangle input shell on its pass-1 inputs.

    Equal inputs give the same outcome, so pass 2 then stands for the
    original pass-1 check of those shells.
    """
    if not _same_face_uses(snapshot, geometry) or pass_one["face_use_ids"] != pass_two["face_use_ids"]:
        return False
    triangles = set(triangle_ids)
    faces = pass_two["face_by_element"]
    first_uv, second_uv = pass_one["projected_uv"], pass_two["projected_uv"]
    for element_id, key in snapshot["shells"].items():
        if element_id in triangles:
            continue
        if key[3][0] == "unreadable" or not key[1] or key[2]:
            return False
        if _owner_input_key(made, element_id, faces) != key:
            return False
        first = _float_key(first_uv.get(element_id))
        if (first is not None and first[0] == "unreadable") or first != _float_key(second_uv.get(element_id)):
            return False
    return True


def _owner_inputs_intact(geometry, mesh: Mesh, revision, snapshot) -> bool:
    """Whether the caller's mesh and the geometry still match the snapshot."""
    if geometry.revision != revision:
        return False
    try:
        if not _same_face_uses(snapshot, geometry):
            return False
        faces = _element_face_map(mesh)
        if set(mesh.shells) != set(snapshot["shells"]):
            return False
        return all(_owner_input_key(mesh, element_id, faces) == key
                   for element_id, key in snapshot["shells"].items())
    except Exception:
        return False


# A node whose owner-side element normals sum to less than this fraction of
# their count has no signed-average direction: the sum is cancellation noise.
_NODAL_CANCELLATION_RELATIVE = 1.0e-9


def _qualified_nodal_normals(
    mesh: Mesh,
    owners: Mapping[int, Sequence[float]],
) -> dict[int, np.ndarray]:
    """The qualified mixed-shell nodal normal at every shell node.

    Each node takes the normalized sum of its owner-side element normals
    (bit-identical to :func:`anymesher.mapped.nodal_normals`).  Where that sum
    cancels -- coplanar plates whose sheets are oriented oppositely, such as
    mirror-image webs meeting at a node no other plate uses -- the signed
    average has no direction although the plane normal is well defined: the
    node then takes that plane normal, on the side of its lowest-numbered
    element.  Cancelling normals that share no plane (a symmetric junction of
    three or more plates) define no director; the node takes the
    lowest-numbered element's owner-side normal as a recorded convention.  A
    node without any non-degenerate element term remains a typed refusal.
    """

    totals: dict[int, np.ndarray] = {}
    terms: dict[int, list[tuple[int, np.ndarray]]] = {}
    try:
        for element_id, nodes, normal in oriented_shell_normal_contributions(
            mesh,
            element_owner_normals=owners,
            include_triangles=True,
        ):
            for node in nodes:
                node = int(node)
                totals[node] = totals.get(node, np.zeros(3)) + normal
                terms.setdefault(node, []).append((int(element_id), normal))
    except MeshError as error:
        raise S3OwnerAuthorityError(
            "qualified mixed-shell nodal normal construction failed"
        ) from error
    shell_nodes = {
        int(node_id)
        for connectivity in mesh.shells.values()
        for node_id in connectivity
    }
    normals: dict[int, np.ndarray] = {}
    ambiguous: list[int] = []
    for node in sorted(shell_nodes):
        total = totals.get(node)
        if total is None:
            ambiguous.append(node)
            continue
        length = float(np.linalg.norm(total))
        count = len(terms[node])
        if not np.isfinite(length):
            # Non-finite element terms (overflowing coordinates) have no
            # direction.  The old construction dropped a NaN sum (refusal)
            # but recorded a zero or non-finite vector for an infinite one;
            # both are refused here.
            ambiguous.append(node)
            continue
        if length > _NODAL_CANCELLATION_RELATIVE * count:
            normals[node] = total / length
            continue
        # Cancelled: the lowest-numbered element's owner-side normal.  On a
        # shared plane that is the plane normal; at a junction whose normals
        # share no plane (three webs at 120 degrees) no director exists and
        # the value is a recorded convention (owner decision D1, 2026-11-21).
        reference = np.asarray(
            min(terms[node], key=lambda item: item[0])[1], dtype=np.float64
        )
        reference_length = float(np.linalg.norm(reference))
        if not np.isfinite(reference_length) or reference_length <= 0.0:
            ambiguous.append(node)
            continue
        normals[node] = reference / reference_length
    if ambiguous:
        raise S3OwnerAuthorityError(
            "qualified mixed-shell nodal normals are ambiguous for nodes "
            f"{tuple(ambiguous)}"
        )
    return normals


def _quality_record(item: Any) -> dict[str, Any]:
    return {
        "edge_ratio": float(item.edge_ratio),
        "element_id": int(item.element_id),
        "maximum_angle_deg": float(item.maximum_angle_deg),
        "minimum_angle_deg": float(item.minimum_angle_deg),
        "minimum_scaled_jacobian": float(item.minimum_scaled_jacobian),
        "normalized_area": float(item.normalized_area),
        "owner_normal_alignment": float(item.owner_normal_alignment),
        "signed_area_ratio": float(item.signed_area_ratio),
        "violations": list(item.violations),
    }


def _attempt_record(item: Any) -> dict[str, Any]:
    return {
        "action": str(item.action),
        "detail": str(item.detail),
        "edge": [int(value) for value in item.edge],
        "element_ids": [int(value) for value in item.element_ids],
        "sequence": int(item.sequence),
        "status": str(item.status),
    }


def _policy_record(policy: S3QualityPolicy) -> dict[str, Any]:
    return {
        "maximum_angle_deg": float(policy.maximum_angle_deg),
        "maximum_edge_ratio": float(policy.maximum_edge_ratio),
        "minimum_angle_deg": float(policy.minimum_angle_deg),
        "minimum_normalized_area": float(policy.minimum_normalized_area),
        "minimum_scaled_jacobian": float(policy.minimum_scaled_jacobian),
    }


def prepare_qualified_s3_mesh(
    mesh: Mesh,
    geometry: GeometryModel,
    *,
    repair_policy: S3RepairPolicy = DEFAULT_S3_REPAIR_POLICY,
    quality_policy: S3QualityPolicy = DEFAULT_S3_QUALITY_POLICY,
    target_policy: S3QualityPolicy | None = S3_TARGET_QUALITY_POLICY,
) -> tuple[Mesh, dict[str, Any]]:
    """Return a fully admitted copied mesh plus deterministic authority data.

    The function is called only when the production qualified-S3 control is
    selected.  It performs one bounded repair request.  It never retries and
    never returns the caller's mesh after a failed qualification.

    Repair works towards ``target_policy`` (the preferred 30 degree shape);
    the mesh is rejected only if it violates ``quality_policy`` (the solver
    floor, 15 degrees by default).  The record reports target attainment.
    """

    if not isinstance(mesh, Mesh):
        raise TypeError("prepare_qualified_s3_mesh expects an anymesher.Mesh")
    if not isinstance(geometry, GeometryModel):
        raise TypeError("prepare_qualified_s3_mesh expects an ANYgeometry model")
    triangle_ids = tuple(sorted(_exact_identifier(value, 'triangle element ID') for value in mesh.tris))
    if not triangle_ids:
        return mesh, {
            "admission": {
                "elements": [],
                "qualified_junction_edges": [],
                "topology_violations": [],
            },
            "authority_model": {
                "prepared_revision": int(geometry.revision),
                "scope": "PREPARED_GEOMETRY_ORIENTED_SHEET_FACE_USE",
            },
            "contract_id": QUALIFIED_S3_PRODUCTION_CONTRACT_ID,
            "element_ids": [],
            "formulation_id": QUALIFIED_S3_FORMULATION_ID,
            "legacy_fallback": "FORBIDDEN",
            "quality_contract_id": S3_QUALITY_CONTRACT_ID,
            "repair_contract_id": S3_REPAIR_CONTRACT_ID,
            "schema": "anymesher.qualified-s3-production-preparation-v2",
            "status": "NOT_APPLICABLE_NO_TRIANGLES",
        }

    from .material_source_transfer import _validated_curvilinear_reference_uv, _publication_pin
    # Reject invalid labels before a routing hint indexes geometry by them.
    _element_face_map(mesh)
    certified_uv = _validated_curvilinear_reference_uv(geometry, mesh)
    before_cells = _publication_pin(mesh) if certified_uv else None
    policies = dict(repair_policy=repair_policy, quality_policy=quality_policy,
                    target_policy=target_policy)
    if not _deferred_quad_authority_supported(geometry, mesh, **policies):
        # Evaluation order could be observable: keep the original route.
        return _qualify_after_triangle_owners(
            mesh, geometry, triangle_ids, certified_uv, before_cells,
            {}, {}, deferred=False, **policies,
        )
    revision = geometry.revision
    pass_one: dict[str, Any] = {}
    pass_two: dict[str, Any] = {}
    failure = None
    unchanged = False
    snapshot = None
    try:
        # Before any evaluation: what the original pass 1 would have read.
        snapshot = _owner_input_snapshot(geometry, mesh)
        made, record = _qualify_after_triangle_owners(
            mesh, geometry, triangle_ids, certified_uv, before_cells,
            pass_one, pass_two, deferred=True, **policies,
        )
        unchanged = (geometry.revision == revision and _deferred_owner_inputs_unchanged(
            geometry, made, triangle_ids, snapshot, pass_one, pass_two))
    except Exception as error:  # decided below, outside this handler
        failure = error
    if failure is None and unchanged:
        return made, record
    if snapshot is None:
        # Nothing was evaluated yet: the input is as the original route sees it.
        if geometry.revision != revision:
            raise S3OwnerAuthorityError(_INPUTS_CHANGED)
    elif not _owner_inputs_intact(geometry, mesh, revision, snapshot):
        # The original pass 1 can no longer be replayed faithfully.
        raise S3OwnerAuthorityError(_INPUTS_CHANGED)
    if (isinstance(failure, S3RepairError) and not _owner_visibly_at_fault(geometry, mesh, pass_one)
            and not _owner_pass_wanted()):
        # Owner decision 2026-12-27: an exhausted triangle repair is refused at
        # once.  Evaluating the normal of every shell could only name another refusal.
        _reraise_unchanged(failure)
    # The original full pass 1 over every shell of the input mesh decides,
    # exactly as before repair: its refusal wins.
    _shell_owner_authority(geometry, mesh, _certified_uv=certified_uv)
    if failure is not None:
        _reraise_unchanged(failure)
    return made, record


_INPUTS_CHANGED = "qualified-S3 inputs changed during preparation (prepared geometry or caller mesh)"


_OWNER_PASS_WANTED: ContextVar[Callable[[], bool] | None] = ContextVar("anymesher_owner_pass_wanted", default=None)


@contextmanager
def owner_pass_where(wanted: Callable[[], bool]):
    """Keep the full owner pass after a failed repair where ``wanted()`` holds.

    For callers that go on differently after an owner refusal than after a
    failed repair: they must learn which of the two it is.
    """

    token = _OWNER_PASS_WANTED.set(wanted)
    try:
        yield
    finally:
        _OWNER_PASS_WANTED.reset(token)


def _owner_pass_wanted() -> bool:
    wanted = _OWNER_PASS_WANTED.get()
    try:
        return wanted is not None and bool(wanted())
    except Exception:  # undecided: the full pass is the safe answer
        return True


# Python's own warning output; where it is unknown every handler counts as someone's own.
_PLAIN_WARNING_OUTPUT = tuple(getattr(warnings, name, None) for name in ("_showwarning_orig", "_formatwarning_orig"))


def _numerical_trouble_can_stop() -> bool:
    """Whether NumPy or a warning filter is set so that a calculation can end in an error."""

    settings = np.geterr()
    modes = set(settings.values())
    if modes - {"ignore", "warn"} or settings["under"] != "ignore":  # underflow is ignored unless someone asks
        return True
    if "warn" not in modes:
        return False
    if any(now is not plain for now, plain in zip((warnings.showwarning, warnings.formatwarning), _PLAIN_WARNING_OUTPUT)):
        return True  # someone's own handler, for instance logging, may raise
    filters = list(warnings.filters)
    if getattr(sys.flags, "context_aware_warnings", False):  # filters of the running context are kept apart
        current = getattr(warnings, "_get_filters", None)
        if current is None:
            return True
        filters += current()
    return any(entry[0] == "error" and issubclass(RuntimeWarning, entry[2]) for entry in filters)


def _functions_of(kind) -> dict[str, Any]:
    return {name: value for klass in reversed(kind.__mro__) for name, value in vars(klass).items()
            if isinstance(value, FunctionType)}


_GEOMETRY_FUNCTIONS = _functions_of(GeometryModel)  # as they are before anyone can replace one


def _functions_replaced(geometry, faces, edges) -> bool:
    """Whether a function of the model, or of a surface or curve in use, is no longer the library's own.

    The caller's function can observe and stop an evaluation, so the evaluation
    must take place.
    """
    made = _functions_of(GeometryModel)
    if len(made) != len(_GEOMETRY_FUNCTIONS) or any(
            made.get(name) is not value for name, value in _GEOMETRY_FUNCTIONS.items()):
        return True
    used = [geometry, *(face.surface for face in faces), *(face.parameterization for face in faces),
            *(edge.curve for edge in edges)]
    for kind in {type(value) for value in used}:
        if kind is not GeometryModel and any(_is_foreign(value) for klass in kind.__mro__ for value in vars(klass).values()):
            return True
    return any(isinstance(getattr(type(value), name, None), FunctionType)
               for value in used for name in getattr(value, "__dict__", ()))


def _is_foreign(value) -> bool:
    """Whether a class attribute is a function that is neither the library's nor one of a dataclass."""
    if isinstance(value, FunctionType):
        origin = str(value.__globals__.get("__name__")).partition(".")[0]
        return origin not in _LIBRARY_ROOTS and origin not in ("dataclasses", "reprlib", "typing", "abc")
    return callable(value) and not isinstance(value, (type, staticmethod, BuiltinFunctionType, WrapperDescriptorType,
                                                      MethodDescriptorType, ClassMethodDescriptorType))


def _owner_visibly_at_fault(geometry: GeometryModel, mesh: Mesh, traced: Mapping[str, Any]) -> bool:
    """Whether some shell has an owner refusal that shows without evaluating a normal.

    A missing or conflicting owner, a shell without corners, a missing node or
    a number in the mesh or its geometry that is not finite or of no possible
    size.  The original full pass then names it, as it always did.  It also runs where a numerical warning can
    stop the calculation, which no caller may take for a refusal, and where
    agreeing owners could conflict by an angular tolerance of one, and where the
    caller has replaced a function that the evaluation can call.
    """

    if _numerical_trouble_can_stop():
        return True
    # Equal orientations give equal unit normals, which conflict only for an
    # angular tolerance that reaches their dot product of one, rounding included.
    strict = float(geometry.tolerance.angular) < 1.0 - 1.0e-9
    for face_id in set(traced["face_by_element"].values()):
        uses = traced["face_use_ids"].get(face_id, ())
        if len({int(geometry.face_uses[use].orientation) for use in uses}) != 1 or (len(uses) > 1 and not strict):
            return True
    try:
        corners = [mesh.corners_of(element) for element in mesh.shells]
        nodes = {node for body in corners for node in body}
        points = np.asarray([mesh.nodes[node] for node in nodes], dtype=float)
        if min(map(len, corners)) < 3 or points.shape != (len(nodes), 3):
            return True
        # Everything the evaluation reads: the shells' faces with their surfaces, the edges and all points.
        faces = [geometry.faces[face_id] for face_id in set(traced["face_by_element"].values())]
        edges = [geometry.edges[use.edge] for face in faces for loop in (face.loop, *face.holes) for use in loop]
        if _functions_replaced(geometry, faces, edges):
            return True
        numbers = [points.ravel()]
        if not _library_plain([faces, edges, list(geometry.vertices.values())], skip=(geometry,), numbers=numbers):
            return True
    except Exception:  # the full pass says what is wrong
        return True
    # The squared length of a normal is of the fourth order in these; up to the sixth order nothing
    # within the bounds overflows or underflows. False for what is not a number.
    size = np.abs(np.concatenate(numbers))
    return not bool(np.all((size == 0.0) | ((size > 1.0e-50) & (size < 1.0e50))))


def _reraise_unchanged(error: BaseException) -> None:
    """Re-raise a stored exception with the context it was first raised with.

    ``raise`` would replace ``__context__`` with any exception the caller is
    handling; the original route raised it only once.
    """
    context, suppress = error.__context__, error.__suppress_context__
    try:
        raise error
    finally:
        error.__context__ = context
        error.__suppress_context__ = suppress


def _qualify_after_triangle_owners(
    mesh: Mesh,
    geometry: GeometryModel,
    triangle_ids: tuple[int, ...],
    certified_uv,
    before_cells,
    pass_one: dict[str, Any],
    pass_two: dict[str, Any],
    *,
    deferred: bool,
    repair_policy: S3RepairPolicy,
    quality_policy: S3QualityPolicy,
    target_policy: S3QualityPolicy | None,
) -> tuple[Mesh, dict[str, Any]]:
    from .material_source_transfer import _publication_pin
    # Repair uses only the triangles' owner normals.  Quad authority is
    # checked by pass 2 below and, for any quad that does not reach it with
    # identical inputs, by the caller replaying the full original pass.
    shell_owners, _ = _shell_owner_authority(
        geometry, mesh, _certified_uv=certified_uv,
        _element_ids=triangle_ids if deferred else None, _trace=pass_one,
    )
    repair_input = mesh
    if certified_uv:
        # The live boundary registry owns immutable geometry views and proof
        # identity. Repair receives only copied canonical mesh data; copying
        # transient authority is neither necessary nor a grant of authority.
        from copy import deepcopy
        from dataclasses import fields
        repair_input = Mesh(**deepcopy({
            field.name: getattr(mesh, field.name) for field in fields(Mesh)
        }))
    repair = repair_s3_admission(
        repair_input,
        element_ids=triangle_ids,
        element_owner_normals={
            element_id: shell_owners[element_id] for element_id in triangle_ids
        },
        quality_policy=quality_policy,
        repair_policy=repair_policy,
        target_policy=target_policy,
    )
    made = repair.mesh
    if certified_uv and (_publication_pin(mesh) != before_cells or _publication_pin(made) != before_cells):
        raise S3OwnerAuthorityError('curvilinear S3 repair requires fresh owner cell qualification')
    shell_owners, owner_sources = _shell_owner_authority(
        geometry, made, _certified_uv=certified_uv, _trace=pass_two,
    )
    final_admission = assert_s3_admissible(
        made,
        element_ids=repair.element_ids,
        element_owner_normals={
            element_id: shell_owners[element_id]
            for element_id in repair.element_ids
        },
        policy=quality_policy,
    )
    target_shortfall = (
        []
        if repair.target_admission is None
        else [
            int(item.element_id)
            for item in repair.target_admission.elements
            if not item.admitted
        ]
    )
    mixed_normals = _qualified_nodal_normals(made, shell_owners)
    record = {
        "admission": {
            "elements": [_quality_record(item) for item in final_admission.elements],
            "qualified_junction_edges": [
                [int(first), int(second)]
                for first, second in final_admission.qualified_junction_edges
            ],
            "topology_violations": list(final_admission.topology_violations),
        },
        "authority_model": {
            "prepared_revision": int(geometry.revision),
            "scope": "PREPARED_GEOMETRY_ORIENTED_SHEET_FACE_USE",
        },
        "contract_id": QUALIFIED_S3_PRODUCTION_CONTRACT_ID,
        "element_ids": [int(value) for value in repair.element_ids],
        "element_owner_normals": {
            str(element_id): [float(value) for value in shell_owners[element_id]]
            for element_id in sorted(shell_owners)
        },
        "element_owner_sources": {
            str(element_id): owner_sources[element_id]
            for element_id in sorted(owner_sources)
        },
        "formulation_id": QUALIFIED_S3_FORMULATION_ID,
        "legacy_fallback": "FORBIDDEN",
        "nodal_normals": {
            str(node_id): [
                0.0 if value == 0.0 else float(value)
                for value in mixed_normals[node_id]
            ]
            for node_id in sorted(mixed_normals)
        },
        "quality_contract_id": S3_QUALITY_CONTRACT_ID,
        "quality_policy": _policy_record(quality_policy),
        "quality_target": {
            "met": not target_shortfall,
            "policy": (
                None if target_policy is None else _policy_record(target_policy)
            ),
            "shortfall_element_ids": target_shortfall,
        },
        "repair": {
            "added_elements": int(repair.added_elements),
            "added_nodes": int(repair.added_nodes),
            "attempts": [_attempt_record(item) for item in repair.attempts],
            "edge_flip_attempts": int(repair.edge_flip_attempts),
            "edge_flips": int(repair.edge_flips),
            "refinement_attempts": int(repair.refinement_attempts),
            "refinement_splits": int(repair.refinement_splits),
            "winding_repairs": int(repair.winding_repairs),
        },
        "repair_contract_id": S3_REPAIR_CONTRACT_ID,
        "schema": "anymesher.qualified-s3-production-preparation-v2",
        "status": "ADMITTED",
    }
    return made, record


def prepare_source_bound_qualified_s3_mesh(
    source_mesh: Mesh,
    source_geometry: GeometryModel,
    prepared_geometry: GeometryModel,
    current_mesh: Mesh,
    association_receipt,
    association_component,
    association_registry,
    cell_current_faces,
    *,
    cancellation_check=None,
) -> tuple[Mesh, dict[str, Any]]:
    """Qualify a detached, source-bound T3 mesh without changing its cells.

    The CURRENT receipt is revalidated against the live prepared owner first.
    Physical cell IDs, connectivity, nodes, and oriented owner normals must
    agree with the SOURCE-bound mesh.  Source FaceUse/Sheet authority and S3
    admission are then derived afresh from the live source model.  This does
    not prove application reference transfer or grant publication permission.
    """
    from .prepared_current_associations import (
        validate_prepared_current_component_associations,
    )
    from ._authored_component_stage import _mesh_digest
    from anygeometry.serialization import to_dict as owner_to_dict

    if type(source_mesh) is not Mesh or type(current_mesh) is not Mesh:
        raise TypeError("source-bound S3 preparation requires canonical Mesh inputs")
    if not isinstance(source_geometry, GeometryModel) or not isinstance(
        prepared_geometry, GeometryModel
    ):
        raise TypeError("source-bound S3 preparation requires live owner models")
    if not source_mesh.tris:
        raise S3OwnerAuthorityError("source-bound S3 preparation requires T3 cells")
    source_identity = (source_geometry.model_id, source_geometry.revision)
    prepared_identity = (prepared_geometry.model_id, prepared_geometry.revision)
    source_definition = owner_to_dict(source_geometry)
    prepared_definition = owner_to_dict(prepared_geometry)
    if (source_mesh.geometry_model_id != source_geometry.model_id
            or source_mesh.geometry_revision != source_geometry.revision):
        raise S3OwnerAuthorityError("source-bound S3 mesh has stale source geometry identity")
    if source_mesh.structural_preparation.get("qualified_s3") is not None:
        raise S3OwnerAuthorityError("source-bound S3 mesh already has S3 authority")
    source_digest = _mesh_digest(source_mesh)
    current_digest = _mesh_digest(current_mesh)
    # Owner queries can invoke caller callbacks.  All physical cells used by
    # CURRENT validation, SOURCE proof, and S3 preparation must come from the
    # same entry snapshot, even if a callback changes and restores a live mesh.
    frozen_source = deepcopy(source_mesh)
    frozen_current = deepcopy(current_mesh)

    def assert_inputs_current():
        try:
            source_now = owner_to_dict(source_geometry)
            prepared_now = owner_to_dict(prepared_geometry)
        except (GeometryError, TypeError, ValueError) as error:
            raise S3OwnerAuthorityError(
                "source-bound S3 owner changed during qualification"
            ) from error
        if ((source_geometry.model_id, source_geometry.revision) != source_identity
                or (prepared_geometry.model_id, prepared_geometry.revision) != prepared_identity
                or source_now != source_definition
                or prepared_now != prepared_definition
                or (source_mesh.geometry_model_id, source_mesh.geometry_revision)
                != source_identity or _mesh_digest(source_mesh) != source_digest
                or _mesh_digest(current_mesh) != current_digest):
            raise S3OwnerAuthorityError(
                "source-bound S3 owner or input mesh changed during qualification"
            )

    assert_inputs_current()
    if (_mesh_digest(frozen_source) != source_digest
            or _mesh_digest(frozen_current) != current_digest):
        raise S3OwnerAuthorityError(
            "source-bound S3 input snapshot differs from entry mesh"
        )
    validate_prepared_current_component_associations(
        prepared_geometry, association_receipt, association_component,
        frozen_current, association_registry, cell_current_faces,
        cancellation_check=cancellation_check,
    )
    assert_inputs_current()
    if (frozen_source.order != frozen_current.order or frozen_source.order != "linear"
            or frozen_source.tris != frozen_current.tris
            or frozen_source.quads != frozen_current.quads
            or frozen_source.beams != frozen_current.beams
            or frozen_source.declared_plate_junction_edges
            != frozen_current.declared_plate_junction_edges
            or set(frozen_source.nodes) != set(frozen_current.nodes)
            or any(not np.array_equal(frozen_source.nodes[node], frozen_current.nodes[node])
                   for node in frozen_source.nodes)):
        raise S3OwnerAuthorityError(
            "source-bound S3 physical cells differ from the validated CURRENT mesh"
        )
    current_normals, _ = _shell_owner_authority(prepared_geometry, frozen_current)
    source_normals, _ = _shell_owner_authority(source_geometry, frozen_source)
    source_face_cells = {
        int(face): tuple(int(cell) for cell in cells)
        for face, cells in frozen_source.elements_of_face.items()
    }
    if (any(face not in source_geometry.faces or len(cells) != len(set(cells))
            for face, cells in source_face_cells.items())
            or any(len(cells) != len(set(cells))
                   for cells in frozen_source.elements_of_sheet.values())):
        raise S3OwnerAuthorityError("source-bound S3 ownership has invalid face or sheet cells")
    expected_sheets: dict[int, set[int]] = {}
    for use in source_geometry.face_uses.values():
        if int(use.face_id) in source_face_cells:
            expected_sheets.setdefault(int(use.sheet_id), set()).update(
                source_face_cells[int(use.face_id)]
            )
    if (set(frozen_source.elements_of_sheet) != set(expected_sheets)
            or any(set(frozen_source.elements_of_sheet[sheet]) != cells
                   for sheet, cells in expected_sheets.items())):
        raise S3OwnerAuthorityError(
            "source-bound S3 sheet ownership disagrees with source FaceUse authority"
        )
    # Matching normals cannot distinguish a parallel but unrelated SOURCE
    # face. The owner proves the actual XYZ corners lift exactly from its
    # Plane, then proves each whole closed triangle lies in its material.
    from anygeometry import (
        query_material_surface_regions,
        validate_material_surface_region_triangles_xyz,
    )

    regions_by_face = {}
    triangles_by_face: dict[int, list[np.ndarray]] = {}
    for cell, face in _element_face_map(frozen_source).items():
        corners = np.asarray([frozen_source.nodes[node]
                              for node in frozen_source.corners_of(cell)], dtype=float)
        if face not in regions_by_face:
            try:
                regions_by_face[face] = query_material_surface_regions(
                    source_geometry, operands=(source_geometry.handle("face", face),),
                    expected_revision=source_identity[1],
                    cancellation_check=cancellation_check,
                )
            except (GeometryError, KeyError, TypeError, ValueError) as error:
                raise S3OwnerAuthorityError(
                    f"source-bound S3 face {face} lacks exact material authority"
                ) from error
        regions = regions_by_face[face]
        matching = [region for region in regions.regions
                    if any(handle.id == face for handle in region.faces)]
        if len(matching) != 1 or len(matching[0].faces) != 1:
            raise S3OwnerAuthorityError(
                f"source-bound S3 cell {cell} lacks one exact SOURCE material region"
            )
        pieces = (corners,) if len(corners) == 3 else (
            corners[[0, 1, 2]], corners[[0, 2, 3]],
        )
        triangles_by_face.setdefault(face, []).extend(pieces)
    for face, triangles in sorted(triangles_by_face.items()):
        try:
            validate_material_surface_region_triangles_xyz(
                source_geometry, regions_by_face[face], face, triangles,
                cancellation_check=cancellation_check,
            )
        except (GeometryError, KeyError, TypeError, ValueError) as error:
            raise S3OwnerAuthorityError(
                f"source-bound S3 face {face} has cells outside exact SOURCE material"
            ) from error
    assert_inputs_current()
    if set(source_normals) != set(current_normals) or any(
        float(np.dot(source_normals[cell], current_normals[cell])) < 1.0 - 1.0e-10
        for cell in source_normals
    ):
        raise S3OwnerAuthorityError(
            "source-bound S3 physical normals disagree with prepared Sheet/FaceUse authority"
        )
    made, record = prepare_qualified_s3_mesh(
        frozen_source, source_geometry, target_policy=None,
    )
    assert_inputs_current()
    if (made.tris != frozen_source.tris or made.quads != frozen_source.quads
            or set(made.nodes) != set(frozen_source.nodes)
            or any(not np.array_equal(made.nodes[node], frozen_source.nodes[node])
                   for node in frozen_source.nodes)):
        raise S3OwnerAuthorityError(
            "source-bound S3 qualification requires a mesh repair before reference transfer"
        )
    record["authority_model"].update({
        "source_model_id": str(source_geometry.model_id),
        "source_revision": int(source_geometry.revision),
    })
    made.structural_preparation = dict(made.structural_preparation)
    made.structural_preparation["qualified_s3"] = record
    assert_inputs_current()
    return made, record
