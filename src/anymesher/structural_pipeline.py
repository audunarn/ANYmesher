"""Component-local structural meshing orchestration.

This module deliberately does not infer welds from proximity.  Components and
mesh connections are formed only by persistent Sheet/Member ownership plus
Attachment/Junction intent from ANYgeometry.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from threading import Lock
from types import MappingProxyType
from typing import Generic, TypeVar

import numpy as np
from anygeometry.structural import AttachmentTargetKind, JunctionKind
from anygeometry.transactions import ChangeSet

from .boundary import GlobalEdgeBoundaryRegistry, MemberRegistry
from .errors import MeshError
from .mesh import Coupling, Mesh
from .mesh_bvh import (
    MeshElementBVH,
    inverse_interpolate,
    normalized_element_filter,
)
from .meshing_view import GeometryMeshingView, StaleMeshingViewError

__all__ = [
    "ComponentGenerationCache",
    "ComponentKey",
    "ConnectivityAction",
    "ConnectivityReport",
    "GeometryMutationPolicy",
    "JobToken",
    "MutationPolicy",
    "OverlapPolicy",
    "PreflightIssue",
    "PreflightState",
    "PreflightStatus",
    "StructuralComponent",
    "StructuralMeshingPipeline",
    "build_structural_components",
]

ComponentKey = tuple[tuple[int, ...], tuple[int, ...]]
T = TypeVar("T")


class OverlapPolicy(StrEnum):
    REJECT = "reject"
    KEEP_SEPARATE = "keep_separate"
    CONNECT_DECLARED = "connect_declared"


class GeometryMutationPolicy(StrEnum):
    """Ownership contract for geometry supplied to one mesh generation.

    ``READ_ONLY`` preserves an editable source by preparing on a clone.
    ``WORKING_COPY`` declares that the caller already owns an isolated mesh-job
    copy. That copy can be consumed and structurally finalized directly without
    another full topology clone.
    """

    READ_ONLY = "read_only"
    WORKING_COPY = "working_copy"


MutationPolicy = GeometryMutationPolicy


class PreflightStatus(StrEnum):
    READY = "ready"
    BLOCKED = "blocked"
    STALE = "stale"


@dataclass(frozen=True, slots=True)
class StructuralComponent:
    sheet_ids: tuple[int, ...]
    member_ids: tuple[int, ...]
    attachment_ids: tuple[int, ...] = ()
    junction_ids: tuple[int, ...] = ()

    @property
    def key(self) -> ComponentKey:
        return (self.sheet_ids, self.member_ids)


@dataclass(frozen=True, slots=True)
class PreflightIssue:
    code: str
    message: str
    entities: tuple[tuple[str, int], ...] = ()


@dataclass(frozen=True, slots=True)
class PreflightState:
    component: StructuralComponent
    status: PreflightStatus
    issues: tuple[PreflightIssue, ...] = ()

    @property
    def ready(self) -> bool:
        return self.status is PreflightStatus.READY


@dataclass(frozen=True, slots=True)
class JobToken:
    model_id: object
    revision: int
    component: Hashable
    generation: int


class ComponentGenerationCache(Generic[T]):
    """Per-component cache with generation-checked background publication."""

    def __init__(self, model_id: object, revision: int = 0) -> None:
        self.model_id = model_id
        self.revision = int(revision)
        self._generations: dict[Hashable, int] = {}
        self._values: dict[Hashable, tuple[int, T]] = {}
        self._lock = Lock()

    def generation(self, component: Hashable) -> int:
        with self._lock:
            return self._generations.get(component, 0)

    def begin(self, component: Hashable, *, revision: int | None = None) -> JobToken:
        with self._lock:
            return JobToken(
                self.model_id,
                self.revision if revision is None else int(revision),
                component,
                self._generations.get(component, 0),
            )

    def invalidate(self, components: Iterable[Hashable]) -> None:
        with self._lock:
            for component in set(components):
                self._generations[component] = self._generations.get(component, 0) + 1
                self._values.pop(component, None)

    def invalidate_all(self) -> None:
        with self._lock:
            components = set(self._generations) | set(self._values)
            for component in components:
                self._generations[component] = self._generations.get(component, 0) + 1
            self._values.clear()

    def advance_revision(self, revision: int) -> None:
        made = int(revision)
        with self._lock:
            if made < self.revision:
                raise ValueError("cache revision cannot move backwards")
            self.revision = made

    def publish(self, token: JobToken, value: T) -> bool:
        """Store a result only if its component generation is still current."""

        with self._lock:
            if (
                token.model_id != self.model_id
                or token.revision > self.revision
                or token.generation != self._generations.get(token.component, 0)
            ):
                return False
            self._values[token.component] = (token.generation, value)
            return True

    def get(self, component: Hashable, default: T | None = None) -> T | None:
        with self._lock:
            value = self._values.get(component)
            if value is None or value[0] != self._generations.get(component, 0):
                return default
            return value[1]


class _UnionFind:
    def __init__(self, values: Iterable[tuple[str, int]]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: tuple[str, int]) -> tuple[str, int]:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, first: tuple[str, int], second: tuple[str, int]) -> None:
        left, right = self.find(first), self.find(second)
        if left != right:
            self.parent[max(left, right)] = min(left, right)


def build_structural_components(
    view: GeometryMeshingView,
) -> tuple[StructuralComponent, ...]:
    """Build declared connectivity components without geometric proximity."""

    nodes = [*(('sheet', key) for key in view.sheets), *(('member', key) for key in view.members)]
    union = _UnionFind(nodes)
    for attachment in view.attachments.values():
        if attachment.member_id is None:
            continue
        member_node = ("member", int(attachment.member_id))
        if member_node not in union.parent:
            continue
        owners = (
            view.sheets_for_face(attachment.target_id)
            if attachment.target_kind is AttachmentTargetKind.FACE
            else view.sheets_using_edge(attachment.target_id)
        )
        for sheet_id in owners:
            sheet_node = ("sheet", int(sheet_id))
            if sheet_node in union.parent:
                union.union(member_node, sheet_node)
    for junction in view.junctions.values():
        participants = [
            *(("member", int(item.member_id)) for item in junction.member_uses),
            *(("sheet", int(item)) for item in junction.sheet_ids),
        ]
        participants = [item for item in participants if item in union.parent]
        for item in participants[1:]:
            union.union(participants[0], item)

    groups: dict[tuple[str, int], set[tuple[str, int]]] = {}
    for node in nodes:
        groups.setdefault(union.find(node), set()).add(node)
    made: list[StructuralComponent] = []
    for values in groups.values():
        sheets = tuple(sorted(item[1] for item in values if item[0] == "sheet"))
        members = tuple(sorted(item[1] for item in values if item[0] == "member"))
        attachment_ids = tuple(
            sorted(
                item.id
                for item in view.attachments.values()
                if item.member_id in members
            )
        )
        junction_ids = tuple(
            sorted(
                item.id
                for item in view.junctions.values()
                if any(use.member_id in members for use in item.member_uses)
                or any(sheet in sheets for sheet in item.sheet_ids)
            )
        )
        made.append(StructuralComponent(sheets, members, attachment_ids, junction_ids))
    made.sort(key=lambda item: item.key)
    return tuple(made)


@dataclass(frozen=True, slots=True)
class ConnectivityAction:
    kind: str
    source: tuple[str, int]
    target: tuple[str, int]
    record_id: int | None = None


@dataclass(frozen=True, slots=True)
class ConnectivityReport:
    actions: tuple[ConnectivityAction, ...]
    issues: tuple[PreflightIssue, ...]
    states: tuple[PreflightState, ...]

    @property
    def connected(self) -> int:
        return len(self.actions)


class _FaceTargetIndex:
    """Invocation-local index of one attachment target face.

    Shell connectivity and node coordinates are read-only while connectivity
    is applied, so the cached element filter, node membership, and effective
    tolerance hold for the whole application.
    """

    __slots__ = ("elements", "filter", "member_nodes", "tolerance", "_exact_nodes")

    def __init__(
        self,
        elements: tuple[int, ...],
        member_nodes: frozenset[int],
        tolerance: float,
    ) -> None:
        self.elements = elements
        self.filter = normalized_element_filter(elements)
        self.member_nodes = member_nodes
        self.tolerance = float(tolerance)
        self._exact_nodes: dict[
            tuple[float, float, float], tuple[int, tuple[int, ...]] | None
        ] | None = None

    def exact_node(self, mesh: Mesh, point: object) -> tuple[int, tuple[int, ...]] | None:
        """Find a unique target node and its first incident shell element."""
        nodes = self._exact_nodes
        if nodes is None:
            nodes = {}
            for element in sorted(self.elements):
                body = tuple(mesh.quads.get(element, mesh.tris.get(element, ())))
                for node in body:
                    key = tuple(float(value) for value in mesh.nodes[node])
                    if key not in nodes:
                        nodes[key] = (node, body)
                    elif nodes[key] is not None and nodes[key][0] != node:
                        nodes[key] = None  # Coincident distinct owners stay on the BVH path.
            self._exact_nodes = nodes
        return nodes.get(tuple(float(value) for value in point))


# Residual tolerance of the parametric inversion in _linear_face_parameter_hit
# is 1e-8.  A bilinear or linear image lies in the convex hull of its corners,
# so a target farther than the screening margin outside an element's corner box
# can never be accepted by that inversion.  The inversion also admits natural
# coordinates out to max(1e-10, 1e-8 / extent), whose image reaches up to two
# of those tolerances times the corner-box span beyond the box (the T3
# barycentric gate is the widest), plus the residual ball.  The constant floor
# below is two orders of magnitude above the residual tolerance;
# _linear_face_parameter_hit widens it by that reach on large-span elements.
_LINEAR_HIT_MARGIN = 1.0e-6


class _ConnectivityIndex:
    """Coupling indexes whose lifetime is one ``apply_connectivity`` call.

    The target-face and target-edge indexes are shell-scoped: shell
    connectivity is not mutated during connectivity application, so they
    cannot go stale.  The junction phase rewrites beam node identifiers, so
    the beam-node coupling index is invalidated there and rebuilt lazily if
    it is needed again; a shell or junction mutation therefore never leaks a
    stale coupling index into a later application.
    """

    def __init__(self, mesh: Mesh, pipeline: "StructuralMeshingPipeline") -> None:
        self._mesh = mesh
        self._pipeline = pipeline
        self._faces: dict[int, _FaceTargetIndex] = {}
        self._edge_filters: dict[int, frozenset[int]] = {}
        self._beam_couplings: dict[int, Coupling] | None = None
        self._face_uv: dict[tuple[int, float, float, float], np.ndarray] = {}
        self._face_attachment_reversed: dict[int, bool] = {}

    def face_local_uv(self, face_id: int, xyz: np.ndarray) -> np.ndarray:
        """Face-local coordinates of one node, cached for this application.

        The view and the node coordinates are fixed while connectivity is applied,
        so the result depends only on the face and the coordinates.  Entries live
        exactly as long as this index, i.e. one ``apply_connectivity`` call.
        """

        key = (int(face_id), float(xyz[0]), float(xyz[1]), float(xyz[2]))
        value = self._face_uv.get(key)
        if value is None:
            value = np.asarray(
                self._pipeline.view.face_local_uv(face_id, xyz), dtype=float
            )
            self._face_uv[key] = value
        return value

    def face(self, face_id: int) -> _FaceTargetIndex:
        key = self._pipeline._region_owners.get(face_id, int(face_id))
        index = self._faces.get(key)
        if index is None:
            mesh = self._mesh
            elements = tuple(mesh.elements_of_face.get(key, ()))
            member_nodes = frozenset(
                int(node)
                for element in elements
                for node in (
                    *mesh.quads.get(element, ()),
                    *mesh.tris.get(element, ()),
                )
            )
            if elements:
                points = np.asarray(
                    [
                        mesh.nodes[node]
                        for element in elements
                        for node in mesh.corners_of(element)
                    ],
                    dtype=float,
                )
                extent = float(np.max(np.ptp(points, axis=0)))
            else:
                extent = 0.0
            index = _FaceTargetIndex(
                elements,
                member_nodes,
                self._pipeline.view.effective_length(extent),
            )
            self._faces[key] = index
        return index

    def edge_filter(self, edge_id: int) -> frozenset[int]:
        key = int(edge_id)
        allowed = self._edge_filters.get(key)
        if allowed is None:
            allowed = normalized_element_filter(
                self._pipeline._target_elements_for_edge(self._mesh, key)
            )
            self._edge_filters[key] = allowed
        return allowed

    def coupling_for_beam_node(self, beam_node: int) -> Coupling | None:
        """Return the first coupling record of ``beam_node``, if any.

        The index preserves insertion order, so the first record wins
        exactly as the previous linear scan did.
        """

        index = self._beam_couplings
        if index is None:
            index = {}
            for record in self._mesh.couplings.values():
                index.setdefault(int(record.beam_node), record)
            self._beam_couplings = index
        return index.get(int(beam_node))

    def record_coupling(self, beam_node: int, record: Coupling) -> None:
        if self._beam_couplings is not None:
            self._beam_couplings.setdefault(int(beam_node), record)

    def invalidate_beam_couplings(self) -> None:
        self._beam_couplings = None


class StructuralMeshingPipeline:
    """Declared-only connectivity and local invalidation for one view."""

    def __init__(
        self,
        view: GeometryMeshingView,
        *,
        overlap_policy: OverlapPolicy | str,
        mutation_policy: GeometryMutationPolicy | str,
        active_sheet_ids: Iterable[int] | None = None,
        active_member_ids: Iterable[int] | None = None,
    ) -> None:
        if not isinstance(view, GeometryMeshingView):
            raise TypeError("pipeline requires a GeometryMeshingView")
        try:
            self.overlap_policy = OverlapPolicy(overlap_policy)
        except (TypeError, ValueError) as error:
            raise ValueError("an explicit valid overlap policy is required") from error
        try:
            self.mutation_policy = GeometryMutationPolicy(mutation_policy)
        except (TypeError, ValueError) as error:
            raise ValueError("an explicit valid mutation policy is required") from error
        self.view = view
        self._region_owners: dict[int, int] = {}
        components = build_structural_components(view)
        if active_sheet_ids is not None or active_member_ids is not None:
            active_sheets = frozenset(
                int(item) for item in (() if active_sheet_ids is None else active_sheet_ids)
            )
            active_members = frozenset(
                int(item) for item in (() if active_member_ids is None else active_member_ids)
            )
            missing_sheets = sorted(active_sheets.difference(view.sheets))
            if missing_sheets:
                raise MeshError(f"no sheet {missing_sheets[0]}")
            missing_members = sorted(active_members.difference(view.members))
            if missing_members:
                raise MeshError(f"no structural member {missing_members[0]}")
            # Selection seeds components; it does not trim them.  Retaining the
            # whole declared connectivity component ensures an omitted but
            # connected owner still produces a blocking unmeshed diagnostic.
            components = tuple(
                component
                for component in components
                if active_sheets.intersection(component.sheet_ids)
                or active_members.intersection(component.member_ids)
            )
        self.components = components
        self.component_map: Mapping[ComponentKey, StructuralComponent] = MappingProxyType(
            {item.key: item for item in self.components}
        )
        self.boundaries = GlobalEdgeBoundaryRegistry(view)
        self.members = MemberRegistry(view)
        # Invocation-local cache of edge-node coordinates; one apply_connectivity
        # invocation owns it and merges invalidate it (see _connect_junction).
        self._edge_coordinate_cache: dict[tuple[int, tuple[int, ...]], np.ndarray] | None = None
        # Repeated attachment and junction intervals visit the same canonical
        # edge nodes. Keep their exact projection only within one mesh apply.
        self._member_station_projection_cache: dict[
            tuple[int, int], tuple[float, float, float]
        ] | None = None
        self.cache: ComponentGenerationCache[object] = ComponentGenerationCache(
            view.model_id, view.revision
        )

    def _preflight_component(
        self, component: StructuralComponent, mesh: Mesh | None
    ) -> PreflightState:
        issues: list[PreflightIssue] = []
        try:
            self.view.assert_current()
        except StaleMeshingViewError as error:
            return PreflightState(
                component,
                PreflightStatus.STALE,
                (PreflightIssue("stale-view", str(error)),),
            )

        for sheet_id in component.sheet_ids:
            sheet = self.view.sheets.get(sheet_id)
            if sheet is None:
                issues.append(
                    PreflightIssue("missing-sheet", f"no sheet {sheet_id}", (("sheet", sheet_id),))
                )
                continue
            for face_id in self.view.faces_for_sheet(sheet_id):
                if face_id not in self.view.faces:
                    issues.append(
                        PreflightIssue(
                            "missing-face",
                            f"sheet {sheet_id} references missing face {face_id}",
                            (("sheet", sheet_id), ("face", face_id)),
                        )
                    )
                elif mesh is not None and not mesh.elements_of_face.get(
                        self._region_owners.get(face_id, face_id)):
                    issues.append(
                        PreflightIssue(
                            "unmeshed-face",
                            f"sheet {sheet_id} face {face_id} has no shell elements",
                            (("sheet", sheet_id), ("face", face_id)),
                        )
                    )

        for member_id in component.member_ids:
            for span in self.members.spans(member_id):
                if span.edge_id not in self.view.edges:
                    issues.append(
                        PreflightIssue(
                            "missing-member-edge",
                            f"member {member_id} references missing edge {span.edge_id}",
                            (("member", member_id), ("edge", span.edge_id)),
                        )
                    )
                elif mesh is not None and (
                    not mesh.nodes_of_edge.get(span.edge_id)
                    or not mesh.elements_of_edge.get(span.edge_id)
                ):
                    issues.append(
                        PreflightIssue(
                            "unmeshed-member",
                            f"member {member_id} edge {span.edge_id} has no beam mesh",
                            (("member", member_id), ("edge", span.edge_id)),
                        )
                    )

        for attachment_id in component.attachment_ids:
            attachment = self.view.attachments.get(attachment_id)
            if attachment is None:
                issues.append(
                    PreflightIssue(
                        "missing-attachment",
                        f"no attachment {attachment_id}",
                        (("attachment", attachment_id),),
                    )
                )
                continue
            target_store = {
                AttachmentTargetKind.FACE: self.view.faces,
                AttachmentTargetKind.EDGE: self.view.edges,
                AttachmentTargetKind.SHEET: self.view.sheets,
                AttachmentTargetKind.MEMBER: self.view.members,
            }.get(attachment.target_kind, {})
            if attachment.target_id not in target_store:
                issues.append(
                    PreflightIssue(
                        "missing-attachment-target",
                        f"attachment {attachment_id} target is missing",
                        (("attachment", attachment_id), attachment.target_key),
                    )
                )

        for junction_id in component.junction_ids:
            junction = self.view.junctions[junction_id]
            if (
                junction.kind is JunctionKind.OVERLAP
                and self.overlap_policy is OverlapPolicy.REJECT
            ):
                issues.append(
                    PreflightIssue(
                        "overlap-rejected",
                        f"declared overlap junction {junction_id} is rejected by policy",
                        (("junction", junction_id),),
                    )
                )
        return PreflightState(
            component,
            PreflightStatus.READY if not issues else PreflightStatus.BLOCKED,
            tuple(issues),
        )

    def preflight(self, mesh: Mesh | None = None) -> tuple[PreflightState, ...]:
        return tuple(self._preflight_component(item, mesh) for item in self.components)

    def preflight_states(
        self, mesh: Mesh | None = None
    ) -> Mapping[ComponentKey, PreflightState]:
        return MappingProxyType({item.component.key: item for item in self.preflight(mesh)})

    def affected_components(self, change: ChangeSet) -> tuple[ComponentKey, ...]:
        if change.document_settings_changed:
            return tuple(item.key for item in self.components)
        affected: set[ComponentKey] = set()
        unknown = False
        all_keys = {
            *change.changed,
            *change.ownership_changes,
            *change.member_changes,
            *change.attachment_changes,
            *change.invalidated_caches,
        }
        for kind, identifier in all_keys:
            matched = False
            for component in self.components:
                if kind == "sheet" and identifier in component.sheet_ids:
                    matched = True
                elif kind == "member" and identifier in component.member_ids:
                    matched = True
                elif kind == "attachment" and identifier in component.attachment_ids:
                    matched = True
                elif kind == "junction" and identifier in component.junction_ids:
                    matched = True
                elif kind == "face" and any(
                    identifier in self.view.faces_for_sheet(sheet)
                    for sheet in component.sheet_ids
                ):
                    matched = True
                elif kind == "edge" and (
                    any(
                        identifier == span.edge_id
                        for member in component.member_ids
                        for span in self.members.spans(member)
                    )
                    or any(
                        sheet in component.sheet_ids
                        for sheet in self.view.sheets_using_edge(identifier)
                    )
                ):
                    matched = True
                if matched:
                    affected.add(component.key)
                    matched = False
            if kind in {"part", "face_use", "coedge", "member_edge_use"}:
                unknown = True
        if unknown:
            return tuple(item.key for item in self.components)
        return tuple(sorted(affected))

    def consume_change(self, change: ChangeSet) -> tuple[ComponentKey, ...]:
        affected = self.affected_components(change)
        self.cache.advance_revision(change.revision_after)
        self.cache.invalidate(affected)
        return affected

    # Screening slack for the vectorized nearest-node batch, in units of
    # relative machine epsilon.  Batch and scalar norms of the same 3-vector
    # differ by only a few ulps, so every candidate that could win the exact
    # scalar comparison lies within this margin of the batch minimum.
    _EDGE_SCREEN_MARGIN_ULPS = 64.0

    def _edge_node_coordinates(
        self, mesh: Mesh, edge_id: int, candidates: tuple[int, ...]
    ) -> np.ndarray:
        """Return candidate coordinates, cached for this invocation."""

        cache = self._edge_coordinate_cache
        if cache is None:
            return np.asarray([mesh.nodes[node] for node in candidates], dtype=float)
        key = (int(edge_id), candidates)
        coordinates = cache.get(key)
        if coordinates is None:
            coordinates = np.asarray(
                [mesh.nodes[node] for node in candidates], dtype=float
            )
            cache[key] = coordinates
        return coordinates

    @staticmethod
    def _scalar_edge_distances(
        mesh: Mesh, candidates: tuple[int, ...], expected: object
    ) -> list[float]:
        return [
            float(np.linalg.norm(mesh.nodes[node] - expected)) for node in candidates
        ]

    def _nearest_edge_node(
        self,
        mesh: Mesh,
        edge_id: int,
        expected: object,
        candidates: tuple[int, ...],
    ) -> tuple[int, float]:
        """Return the nearest candidate index and its exact scalar distance.

        A vectorized batch norm only screens the candidates.  The original
        scalar ``np.linalg.norm`` distances of the screened nodes decide the
        winner and the tolerance, preserving the original node-order tie
        behavior; batch and scalar norms differ by ulps, so the batch never
        decides the winner directly.  Nonfinite or otherwise uncertain input
        falls back to the full original scalar scan.
        """

        coordinates = self._edge_node_coordinates(mesh, edge_id, candidates)
        made_expected = np.asarray(expected, dtype=float)
        if (
            not np.all(np.isfinite(coordinates))
            or made_expected.shape != (3,)
            or not np.all(np.isfinite(made_expected))
        ):
            distances = self._scalar_edge_distances(mesh, candidates, expected)
            index = int(np.argmin(distances))
            return index, distances[index]
        differences = coordinates - made_expected
        batch = np.sqrt(np.einsum("ij,ij->i", differences, differences))
        if not np.all(np.isfinite(batch)):
            distances = self._scalar_edge_distances(mesh, candidates, expected)
            index = int(np.argmin(distances))
            return index, distances[index]
        best = float(np.min(batch))
        margin = (
            self._EDGE_SCREEN_MARGIN_ULPS
            * float(np.finfo(float).eps)
            * max(1.0, abs(best))
        )
        winner = -1
        winner_distance = float("inf")
        for position in np.flatnonzero(batch <= best + margin):
            distance = float(
                np.linalg.norm(mesh.nodes[candidates[position]] - expected)
            )
            if distance < winner_distance:
                winner = int(position)
                winner_distance = distance
        if winner < 0:
            distances = self._scalar_edge_distances(mesh, candidates, expected)
            winner = int(np.argmin(distances))
            winner_distance = distances[winner]
        return winner, winner_distance

    def _edge_node(
        self, mesh: Mesh, edge_id: int, parameter: float, owner: Hashable
    ) -> int | None:
        expected = self.view.edge_point(edge_id, parameter)
        candidates = tuple(mesh.nodes_of_edge.get(edge_id, ()))
        if not candidates:
            return None
        index, distance = self._nearest_edge_node(mesh, edge_id, expected, candidates)
        tolerance = self.view.effective_length(self.view.edge_length(edge_id))
        if distance > tolerance:
            return None
        node = int(candidates[index])
        self.boundaries.register(
            edge_id,
            parameter,
            expected,
            node_id=node,
            owner=owner,
        )
        return node

    def _independent_axis(
        self, mesh: Mesh, edge_id: int
    ) -> tuple[tuple[float, int], ...] | None:
        """Actual stations ``(edge parameter, beam node)`` of an independent beam.

        A beam meshed at its own size on a shared shell edge has stations that
        differ from the canonical ``nodes_of_edge`` chain, so the axis/offset
        zip used for ordinary beams does not describe it.  Its stations come
        from the beam elements. On a curved side, shape weights recover
        the parameter even when the coupled point lies off the arc. Ordinary
        edges return ``None``.
        """

        cache = self._member_station_projection_cache
        key = ("independent", int(edge_id))
        if cache is not None and key in cache:
            return cache[key]
        result = self._infer_independent_axis(mesh, int(edge_id), cache)
        if cache is not None:
            cache[key] = result
        return result

    def _infer_independent_axis(self, mesh: Mesh, edge_id: int, cache):
        """Decide from the mesh's own associations, never from diagnostics.

        An edge is independent when its beam elements do not use the ordinary
        node set (the canonical chain, or the offset chain zipped with it): a
        strict subset of it, or an own station that carries a coupling.  Extra
        uncoupled nodes (a B3 chord midside) leave the ordinary path alone.
        """

        elements = mesh.elements_of_edge.get(edge_id)
        if not elements:
            return None
        beam_nodes: dict[int, None] = {}
        for element in elements:
            for node in mesh.beams.get(int(element), ()):
                beam_nodes.setdefault(int(node), None)
        chain = tuple(int(node) for node in mesh.nodes_of_edge.get(edge_id, ()))
        offsets = tuple(int(node) for node in mesh.offset_nodes_of_edge.get(edge_id, ()))
        ordinary = set(offsets if offsets and len(offsets) == len(chain) else chain)
        extra = set(beam_nodes) - ordinary
        coupling_of = None if cache is None else cache.get(("beam-couplings",))
        if coupling_of is None:
            coupling_of = {int(item.beam_node): item for item in mesh.couplings.values()}
            if cache is not None:
                cache[("beam-couplings",)] = coupling_of
        independent = (set(beam_nodes) < ordinary) or any(
            node in coupling_of for node in extra
        )
        if not independent:
            return None
        threshold = self.view.effective_length(self.view.edge_length(edge_id))
        from ._independent_beams import CHORD_CURVES, independent_curve_axis
        if isinstance(self.view.edges[edge_id].curve, CHORD_CURVES):

            stations = independent_curve_axis(self.view, mesh, edge_id, chain, beam_nodes,
                                            coupling_of, threshold)
            if cache is not None:
                cache[("curved-stations", edge_id)] = stations
            return tuple(sorted((t, node) for node, t in stations.items()))
        stations: dict[int, float] = {}
        for node in beam_nodes:
            point = np.asarray(mesh.nodes[node], dtype=float)
            coupling = coupling_of.get(node)
            if coupling is not None:
                point = point - np.asarray(coupling.eccentricity, dtype=float)
            _closest, parameter, residual = self.view.closest_edge_point(edge_id, point)
            if residual <= threshold:
                stations[node] = float(parameter)
        return tuple(sorted((value, node) for node, value in stations.items()))

    def _member_node(self, mesh: Mesh, member_id: int, parameter: float) -> int | None:
        location = self.members.locate(member_id, parameter)
        independent = self._independent_axis(mesh, location.span.edge_id)
        if independent is not None:
            expected = np.asarray(
                self.view.edge_point(location.span.edge_id, location.edge_parameter),
                dtype=float,
            )
            best = None
            for edge_parameter, node in independent:
                gap = float(np.linalg.norm(np.asarray(
                    self.view.edge_point(location.span.edge_id, edge_parameter), dtype=float
                ) - expected))
                if best is None or gap < best[0]:
                    best = (gap, node)
            tolerance = self.view.effective_length(self.view.edge_length(location.span.edge_id))
            return None if best is None or best[0] > tolerance else int(best[1])
        axis = tuple(mesh.nodes_of_edge.get(location.span.edge_id, ()))
        node = self._edge_node(
            mesh,
            location.span.edge_id,
            location.edge_parameter,
            ("member", member_id),
        )
        if node is None:
            return None
        offsets = tuple(mesh.offset_nodes_of_edge.get(location.span.edge_id, ()))
        if offsets and len(offsets) == len(axis):
            return int(offsets[axis.index(node)])
        return node

    def _member_stations(
        self, mesh: Mesh, member_id: int, lower: float, upper: float
    ) -> tuple[tuple[float, int], ...]:
        stations: dict[int, float] = {}
        parameter_tolerance = float(self.view.tolerance.parameter)
        cache = self._member_station_projection_cache
        for span in self.members.spans(member_id):
            independent = self._independent_axis(mesh, span.edge_id)
            if independent is not None:
                for edge_parameter, node in independent:
                    member_parameter = span.member_parameter(edge_parameter)
                    if lower - parameter_tolerance <= member_parameter <= upper + parameter_tolerance:
                        stations[int(node)] = float(np.clip(member_parameter, lower, upper))
                continue
            axis = tuple(mesh.nodes_of_edge.get(span.edge_id, ()))
            offsets = tuple(mesh.offset_nodes_of_edge.get(span.edge_id, ()))
            for index, node in enumerate(axis):
                key = (int(span.edge_id), int(node))
                projection = None if cache is None else cache.get(key)
                if projection is None:
                    _point, edge_parameter, residual = self.view.closest_edge_point(
                        span.edge_id, mesh.nodes[node]
                    )
                    threshold = self.view.effective_length(
                        self.view.edge_length(span.edge_id)
                    )
                    projection = (edge_parameter, residual, threshold)
                    if cache is not None:
                        cache[key] = projection
                edge_parameter, residual, threshold = projection
                if residual > threshold:
                    continue
                member_parameter = span.member_parameter(edge_parameter)
                if lower - parameter_tolerance <= member_parameter <= upper + parameter_tolerance:
                    actual = int(offsets[index]) if len(offsets) == len(axis) else int(node)
                    stations[actual] = float(np.clip(member_parameter, lower, upper))
        return tuple(sorted(((value, node) for node, value in stations.items())))

    @staticmethod
    def _mapped_parameter(parameter: float, source: object, target: object) -> float:
        source_length = float(source.end - source.start)
        fraction = 0.0 if source_length == 0.0 else (parameter - source.start) / source_length
        return float(target.start + np.clip(fraction, 0.0, 1.0) * (target.end - target.start))

    @staticmethod
    def _active_coupling_masters(nodes: object, weights: object) -> tuple[tuple[int, float], ...]:
        return tuple(sorted(
            (int(node), float(weight))
            for node, weight in zip(nodes, weights)
            if abs(float(weight)) > 1.0e-10
        ))

    @staticmethod
    def _same_masters(
        first: tuple[tuple[int, float], ...], second: tuple[tuple[int, float], ...],
    ) -> bool:
        return (len(first) == len(second) and all(
            first_node == second_node and abs(first_weight - second_weight) <= 1.0e-10
            for (first_node, first_weight), (second_node, second_weight)
            in zip(first, second)
        ))

    def _face_attachment_fraction(
        self, attachment: object, target_face_id: int,
        member_parameter: float, index: _ConnectivityIndex,
    ) -> float:
        """Orient an ordered member interval against its declared face path.

        Face target ranges are stored as increasing bounds, so preparation can
        lose the direction of a descending UV path.  Reverse only when both
        endpoints certify the opposite direction on the same declared owners.
        This does not infer a new attachment or relax its target-face identity.
        """
        source = attachment.member_range
        fraction = float(np.clip(
            (member_parameter - source.start) / source.length,
            0.0, 1.0,
        )) if source.length else 0.0
        if source.length == 0.0:
            return fraction
        reversed_path = index._face_attachment_reversed.get(int(attachment.id))
        if reversed_path is None:
            target_u, target_v = attachment.target_parameters
            owner_points = []
            for parameter in (source.start, source.end):
                location = self.members.locate(attachment.member_id, parameter)
                owner_points.append(np.asarray(self.view.edge_point(
                    location.span.edge_id, location.edge_parameter,
                ), dtype=float))
            face_start = np.asarray(self.view.face_point(
                target_face_id, target_u.start, target_v.start,
            ), dtype=float)
            face_end = np.asarray(self.view.face_point(
                target_face_id, target_u.end, target_v.end,
            ), dtype=float)
            forward = max(float(np.linalg.norm(owner_points[0] - face_start)),
                          float(np.linalg.norm(owner_points[1] - face_end)))
            reverse = max(float(np.linalg.norm(owner_points[0] - face_end)),
                          float(np.linalg.norm(owner_points[1] - face_start)))
            extent = float(np.linalg.norm(owner_points[1] - owner_points[0]))
            tolerance = self.view.effective_length(extent)
            reversed_path = reverse <= tolerance and forward > tolerance
            index._face_attachment_reversed[int(attachment.id)] = reversed_path
        return 1.0 - fraction if reversed_path else fraction

    def _target_elements_for_edge(self, mesh: Mesh, edge_id: int) -> tuple[int, ...]:
        faces = {
            face_id
            for sheet_id in self.view.sheets_using_edge(edge_id)
            for face_id in self.view.faces_for_sheet(sheet_id)
            if any(
                item.edge == edge_id
                for loop in (self.view.faces[face_id].loop, *self.view.faces[face_id].holes)
                for item in loop
            )
        }
        return tuple(
            sorted(
                {
                    element
                    for face in faces
                    for element in mesh.elements_of_face.get(self._region_owners.get(face, face), ())
                }
            )
        )

    @staticmethod
    def _quadratic_face_projection_tolerance(
        mesh: Mesh, element_ids: Iterable[int], base: float
    ) -> float:
        """Bound owner-surface to quadratic-shell projection by edge curvature.

        Exact curved owner points do not generally lie exactly on a polynomial
        Q8/T6 interior map.  The canonical midside-to-chord deviation supplies
        a local, mesh-derived geometric scale without relaxing linear meshes.
        """

        tolerance = float(base)
        for element_id in element_ids:
            body = mesh.quads.get(int(element_id))
            if body is None:
                body = mesh.tris.get(int(element_id))
            if body is None or len(body) not in (6, 8):
                continue
            corner_count = 4 if len(body) == 8 else 3
            corners = tuple(int(node) for node in body[:corner_count])
            midsides = tuple(int(node) for node in body[corner_count:])
            for index, midside in enumerate(midsides):
                first = corners[index]
                second = corners[(index + 1) % corner_count]
                chord_midpoint = 0.5 * (mesh.nodes[first] + mesh.nodes[second])
                deviation = float(np.linalg.norm(mesh.nodes[midside] - chord_midpoint))
                tolerance = max(tolerance, float(base) + deviation)
        return tolerance

    def _linear_face_parameter_hit(
        self, mesh: Mesh, face_id: int, u: float, v: float,
        point: np.ndarray, element_ids: Iterable[int],
        index: "_ConnectivityIndex | None" = None,
    ) -> tuple[tuple[int, ...], tuple[float, ...], np.ndarray] | None:
        """Locate a curved source station on its declared linear host face.

        A linear chord shell generally does not contain the exact owner point.
        Its source UV, however, must belong to an element on the declared
        target face.  The resulting physical gap remains in the coupling
        eccentricity; it is never erased by a proximity weld.

        Elements whose corner UV box lies farther than the screening margin
        from the target are skipped before any inversion; they could not be
        accepted.  The margin is ``_LINEAR_HIT_MARGIN`` widened on large-span
        elements to cover the inversion's own natural tolerance.
        ``index`` supplies cached face-local coordinates for one application.
        """
        candidates = []
        target = np.array((float(u), float(v), 0.0))
        for element_id in sorted(element_ids):
            body = mesh.quads.get(int(element_id))
            family = "Q4"
            if body is None:
                body = mesh.tris.get(int(element_id))
                family = "T3"
            if body is None or len(body) not in (3, 4):
                continue
            nodes = tuple(int(node) for node in body)
            coords = np.asarray([mesh.nodes[node] for node in nodes], dtype=float)
            if index is None:
                uv = np.asarray([self.view.face_local_uv(face_id, xyz) for xyz in coords], dtype=float)
            else:
                uv = np.asarray([index.face_local_uv(face_id, xyz) for xyz in coords], dtype=float)
            lower, upper = uv.min(axis=0), uv.max(axis=0)
            span = upper - lower
            # Mirror the inversion's natural tolerance max(1e-10, 1e-8 /
            # extent): on a large-span element its acceptance region reaches
            # past the corner box by a multiple of that tolerance times the
            # span, far beyond the constant floor.  The factor four and the
            # doubled residual term cover Q4 and T3 natural/residual slack.
            # Dot-product rounding depends on absolute UV coordinates as well
            # as span, so translated charts need a separate allowance.
            extent = max(float(span[0]), float(span[1]), 1.0)
            natural_tolerance = max(1.0e-10, 1.0e-8 / extent)
            roundoff = 32.0 * np.finfo(float).eps * np.maximum(
                np.max(np.abs(uv), axis=0), 1.0
            )
            margin = np.maximum(
                _LINEAR_HIT_MARGIN,
                4.0 * natural_tolerance * span + 2.0e-8 + roundoff,
            )
            if (np.any(target[:2] < lower - margin)
                    or np.any(target[:2] > upper + margin)):
                continue
            parametric = np.column_stack((uv, np.zeros(len(nodes))))
            hit = inverse_interpolate(family, parametric, target, tolerance=1e-8)
            if hit is None:
                continue
            parameter_projected = np.asarray(hit.weights @ coords, dtype=float)
            chord_gap = float(np.linalg.norm(point - parameter_projected))
            physical_hit = inverse_interpolate(
                family, coords, point,
                tolerance=max(1e-8, 2.0 * chord_gap),
            )
            if physical_hit is None:
                continue
            projected = np.asarray(physical_hit.point, dtype=float)
            candidates.append((float(np.linalg.norm(point - projected)), int(element_id),
                               nodes, tuple(float(w) for w in physical_hit.weights), projected))
        if not candidates:
            return None
        _, _, nodes, weights, projected = min(candidates, key=lambda item: (item[0], item[1]))
        return nodes, weights, projected

    def _add_attachment_coupling(
        self,
        mesh: Mesh,
        bvh: MeshElementBVH,
        attachment: object,
        member_parameter: float,
        beam_node: int,
        next_record: list[int],
        index: _ConnectivityIndex,
    ) -> tuple[ConnectivityAction | None, PreflightIssue | None]:
        actual = np.asarray(mesh.nodes[beam_node], dtype=float)
        if attachment.target_kind is AttachmentTargetKind.EDGE:
            target_parameter = self._mapped_parameter(
                member_parameter, attachment.member_range, attachment.target_parameters[0]
            )
            # A canonical shell edge can also be this Member's axis span.
            # Its owner orientation, rather than interval ordering, maps the
            # parent station to that exact edge (including shared endpoints).
            spans = [span for span in self.members.spans(attachment.member_id)
                     if span.edge_id == attachment.target_id
                     and span.contains(member_parameter, tolerance=self.view.tolerance.parameter)]
            if len(spans) == 1:
                target_parameter = spans[0].edge_parameter(member_parameter)
            point = self.view.edge_point(attachment.target_id, target_parameter)
            master = self._edge_node(
                mesh,
                attachment.target_id,
                target_parameter,
                ("attachment", int(attachment.id)),
            )
            if master is not None:
                if master == beam_node:
                    return (
                        ConnectivityAction(
                            "shared-node",
                            ("member", int(attachment.member_id)),
                            ("edge", int(attachment.target_id)),
                        ),
                        None,
                    )
                plate_nodes = (master,)
                weights = (1.0,)
                projected = np.asarray(mesh.nodes[master], dtype=float)
            elif (len(spans) == 1 and self._member_station_projection_cache is not None
                  and beam_node in self._member_station_projection_cache.get(
                      ("curved-stations", attachment.target_id), {})):
                # The independently meshed member and its target use this
                # same edge. Its checked FE foot can lie off the exact curve.
                t = self._member_station_projection_cache["curved-stations", attachment.target_id][beam_node]
                record = index.coupling_for_beam_node(beam_node)
                if record is None or abs(t-target_parameter) > self.view.tolerance.parameter:
                    return None, PreflightIssue(
                        "unresolved-attachment",
                        f"attachment {attachment.id} has inconsistent curve station",
                        (("attachment", int(attachment.id)),),
                    )
                plate_nodes, weights = record.plate_nodes, record.weights
                projected = sum(w*mesh.nodes[n] for n, w in zip(plate_nodes, weights, strict=True))
            else:
                hit = bvh.locate(
                    point,
                    element_ids=index.edge_filter(attachment.target_id),
                    tolerance=self.view.effective_length(
                        self.view.edge_length(attachment.target_id)
                    ),
                )
                if hit is None:
                    return None, PreflightIssue(
                        "unresolved-attachment",
                        f"attachment {attachment.id} target edge station is not meshed",
                        (("attachment", int(attachment.id)),),
                    )
                plate_nodes, weights = hit.node_ids, hit.weights
                projected = np.asarray(hit.point, dtype=float)
        else:
            target_face_id = int(attachment.target_id)
            if attachment.target_kind is AttachmentTargetKind.SHEET:
                metadata = attachment.metadata.to_dict()
                face_sequence = tuple(
                    int(value) for value in metadata.get("face_sequence", ())
                )
                if len(face_sequence) != 1:
                    return None, PreflightIssue(
                        "ambiguous-sheet-attachment-face",
                        f"attachment {attachment.id} must identify one exact "
                        "face in its target sheet",
                        (("attachment", int(attachment.id)),),
                    )
                target_face_id = face_sequence[0]
                if target_face_id not in self.view.faces_for_sheet(
                    int(attachment.target_id)
                ):
                    return None, PreflightIssue(
                        "invalid-sheet-attachment-face",
                        f"attachment {attachment.id} face {target_face_id} is not "
                        f"in sheet {attachment.target_id}",
                        (("attachment", int(attachment.id)),),
                    )
            elif attachment.target_kind is not AttachmentTargetKind.FACE:
                return None, PreflightIssue(
                    "unsupported-attachment-target",
                    f"attachment {attachment.id} target kind "
                    f"{attachment.target_kind.value!r} is not a meshed face",
                    (("attachment", int(attachment.id)),),
                )
            fraction = self._face_attachment_fraction(
                attachment, target_face_id, member_parameter, index,
            )
            u = float(attachment.target_parameters[0].start + fraction *
                      attachment.target_parameters[0].length)
            v = float(attachment.target_parameters[1].start + fraction *
                      attachment.target_parameters[1].length)
            point = self.view.face_point(target_face_id, u, v)
            face_index = index.face(target_face_id)
            allowed = face_index.elements
            base_tolerance = face_index.tolerance
            if (beam_node in face_index.member_nodes
                    and float(np.linalg.norm(actual-point)) <= base_tolerance):
                # Exact prepared topology already supplies this shell station.
                # Shape-function roundoff at a corner must not create a
                # redundant MPC that constrains the same node to itself.
                return (ConnectivityAction('shared-node',
                    ('member',int(attachment.member_id)),('face',target_face_id)),None)
            exact_node = face_index.exact_node(mesh, point)
            if exact_node is not None:
                node, plate_nodes = exact_node
                weights = tuple(1.0 if item == node else 0.0 for item in plate_nodes)
                projected = np.asarray(mesh.nodes[node], dtype=float)
            else:
                hit = bvh.locate(
                    point,
                    element_ids=face_index.filter,
                    tolerance=base_tolerance,
                )
                if hit is None and mesh.is_quadratic:
                    curved_tolerance = self._quadratic_face_projection_tolerance(
                        mesh, allowed, base_tolerance
                    )
                    if curved_tolerance > base_tolerance:
                        hit = bvh.locate(
                            point,
                            element_ids=allowed,
                            tolerance=curved_tolerance,
                        )
                linear_hit = None
                if hit is None and not mesh.is_quadratic:
                    linear_hit = self._linear_face_parameter_hit(
                        mesh, target_face_id, u, v, np.asarray(point, dtype=float), allowed,
                        index,
                    )
                if hit is None and linear_hit is None:
                    return None, PreflightIssue(
                        "unresolved-attachment",
                        f"attachment {attachment.id} target face point is not meshed",
                        (("attachment", int(attachment.id)),),
                    )
                if hit is None:
                    plate_nodes, weights, projected = linear_hit
                else:
                    plate_nodes, weights = hit.node_ids, hit.weights
                    projected = np.asarray(hit.point, dtype=float)

        record = index.coupling_for_beam_node(beam_node)
        if record is not None:
            old_masters = self._active_coupling_masters(record.plate_nodes, record.weights)
            new_masters = self._active_coupling_masters(plate_nodes, weights)
            if (self._same_masters(old_masters, new_masters)
                    and float(np.linalg.norm(
                        np.asarray(record.eccentricity, dtype=float) - (actual - projected)
                    )) <= self.view.effective_length(0.0)):
                return None, None
            return None, PreflightIssue(
                "coupling-conflict",
                f"mesh node {beam_node} already has a different coupling",
                (("attachment", int(attachment.id)),),
            )
        next_record[0] += 1
        made_coupling = Coupling(
            beam_node=beam_node,
            plate_nodes=tuple(int(value) for value in plate_nodes),
            weights=tuple(float(value) for value in weights),
            eccentricity=tuple(float(value) for value in actual - projected),
        )
        mesh.couplings[next_record[0]] = made_coupling
        index.record_coupling(beam_node, made_coupling)
        return (
            ConnectivityAction(
                "attachment-coupling",
                ("member", int(attachment.member_id)),
                attachment.target_key,
                next_record[0],
            ),
            None,
        )

    @staticmethod
    def _shell_node_set(mesh: Mesh) -> set[int]:
        return {
            int(node)
            for table in (mesh.quads, mesh.tris)
            for connectivity in table.values()
            for node in connectivity
        }

    @staticmethod
    def _replace_beam_nodes(
        mesh: Mesh,
        replacements: Mapping[int, int],
        shell_nodes: set[int] | None = None,
    ) -> None:
        """Rewrite beam nodes; ``shell_nodes`` spares a rescan of every shell.

        Callers that already hold the shell-node set (shell connectivity is
        not changed here) pass it so the cost does not grow with the shell
        count for every junction.
        """

        if not replacements:
            return
        for element, nodes in tuple(mesh.beams.items()):
            mesh.beams[element] = tuple(replacements.get(node, node) for node in nodes)
        for edge, nodes in tuple(mesh.nodes_of_edge.items()):
            mesh.nodes_of_edge[edge] = [replacements.get(node, node) for node in nodes]
        for edge, nodes in tuple(mesh.offset_nodes_of_edge.items()):
            mesh.offset_nodes_of_edge[edge] = [replacements.get(node, node) for node in nodes]
        for identifier, coupling in tuple(mesh.couplings.items()):
            if coupling.beam_node in replacements:
                mesh.couplings[identifier] = replace(
                    coupling, beam_node=replacements[coupling.beam_node]
                )
        # Only the replaced nodes can become unreferenced, so test just those
        # instead of collecting every node of the mesh.
        candidates = {int(node) for node in replacements}
        referenced = set()
        if shell_nodes is None:
            shell_nodes = StructuralMeshingPipeline._shell_node_set(mesh)
        referenced.update(candidates & shell_nodes)
        for connectivity in mesh.beams.values():
            referenced.update(candidates.intersection(map(int, connectivity)))
        for coupling in mesh.couplings.values():
            referenced.update(
                candidates.intersection(
                    map(int, (coupling.beam_node, *coupling.plate_nodes))
                )
            )
        for node in replacements:
            if node not in referenced:
                mesh.nodes.pop(node, None)

    def _connect_junction(
        self,
        mesh: Mesh,
        junction: object,
        shell_nodes: Callable[[], set[int]] | None = None,
        index: _ConnectivityIndex | None = None,
    ) -> tuple[list[ConnectivityAction], list[PreflightIssue]]:
        """Connect one declared junction.

        ``shell_nodes`` optionally supplies the shell-node set lazily; it is
        only requested if a station row is actually connected.
        """

        actions: list[ConnectivityAction] = []
        issues: list[PreflightIssue] = []
        if junction.kind is JunctionKind.OVERLAP:
            if self.overlap_policy is not OverlapPolicy.CONNECT_DECLARED:
                return actions, issues
            station_groups = [
                self._member_stations(
                    mesh,
                    use.member_id,
                    use.member_range.start,
                    use.member_range.end,
                )
                for use in junction.member_uses
            ]
            if not station_groups or len({len(item) for item in station_groups}) != 1:
                issues.append(
                    PreflightIssue(
                        "unaligned-overlap",
                        f"overlap junction {junction.id} has unaligned member stations",
                        (("junction", int(junction.id)),),
                    )
                )
                return actions, issues
            rows = zip(*station_groups)
        else:
            point_nodes: list[tuple[tuple[float, int], ...]] = []
            for use in junction.member_uses:
                if not use.member_range.is_point:
                    continue
                node = self._member_node(mesh, use.member_id, use.member_range.start)
                if node is None:
                    issues.append(
                        PreflightIssue(
                            "missing-junction-station",
                            f"junction {junction.id} member {use.member_id} station is not meshed",
                            (("junction", int(junction.id)), ("member", int(use.member_id))),
                        )
                    )
                else:
                    point_nodes.append(((use.member_range.start, node),))
            rows = zip(*point_nodes) if point_nodes else ()

        shell_set: set[int] | None = None
        for row in rows:
            nodes = [int(item[1]) for item in row]
            if len(set(nodes)) < 2:
                continue
            coordinates = np.asarray([mesh.nodes[node] for node in nodes], dtype=float)
            extent = float(np.max(np.ptp(coordinates, axis=0)))
            tolerance = self.view.effective_length(extent)
            if any(
                float(np.linalg.norm(coordinates[index] - coordinates[0])) > tolerance
                for index in range(1, len(coordinates))
            ):
                if index is not None:
                    if shell_set is None:
                        shell_set = (
                            self._shell_node_set(mesh) if shell_nodes is None else shell_nodes()
                        )
                    masters = []
                    for node in nodes:
                        if node in shell_set:
                            masters.append(((node, 1.0),))
                        else:
                            coupling = index.coupling_for_beam_node(node)
                            masters.append(
                                () if coupling is None else self._active_coupling_masters(
                                    coupling.plate_nodes, coupling.weights,
                                )
                            )
                    if masters[0] and all(
                        self._same_masters(masters[0], item) for item in masters[1:]
                    ):
                        # Distinct eccentric beam nodes are already tied to
                        # the same shell DOFs.  Merging their coordinates
                        # would destroy their separate rigid offsets.
                        actions.append(ConnectivityAction(
                            "junction-via-shell", ("node", nodes[0]),
                            ("node", nodes[-1]), int(junction.id),
                        ))
                        continue
                issues.append(
                    PreflightIssue(
                        "junction-residual",
                        f"junction {junction.id} mesh stations do not coincide",
                        (("junction", int(junction.id)),),
                    )
                )
                continue
            if shell_set is None:
                shell_set = (
                    self._shell_node_set(mesh) if shell_nodes is None else shell_nodes()
                )
            master = min(nodes, key=lambda node: (node not in shell_set, node))
            replacements = {node: master for node in nodes if node != master}
            self._replace_beam_nodes(mesh, replacements, shell_set)
            # Merged stations rewrote beam node identifiers and may have
            # removed nodes; cached edge coordinates must not survive it.
            self._edge_coordinate_cache = {}
            if self._member_station_projection_cache is not None:
                self._member_station_projection_cache = {}
            if index is not None:
                # Beam node identifiers were rewritten; the beam-node
                # coupling index must not survive this mutation.
                index.invalidate_beam_couplings()
            for old in sorted(replacements):
                actions.append(
                    ConnectivityAction(
                        "junction-shared-node",
                        ("node", old),
                        ("node", master),
                        int(junction.id),
                    )
                )
        return actions, issues

    def apply_connectivity(
        self,
        mesh: Mesh,
        *,
        components: Iterable[ComponentKey] | None = None,
    ) -> ConnectivityReport:
        """Apply only declared attachment and junction connectivity to ``mesh``."""

        states = self.preflight(mesh)
        selected = (
            {item.key for item in self.components}
            if components is None
            else set(components)
        )
        ready = {
            state.component.key
            for state in states
            if state.ready and state.component.key in selected
        }
        issues = [
            issue
            for state in states
            if state.component.key in selected
            for issue in state.issues
        ]
        tolerance = self.view.effective_length(
            0.0
            if not mesh.nodes
            else float(np.max(np.ptp(np.asarray(list(mesh.nodes.values())), axis=0)))
        )
        bvh = MeshElementBVH._connectivity_only(mesh, tolerance=tolerance)
        previous_edge_cache = self._edge_coordinate_cache
        self._edge_coordinate_cache = {}
        previous_station_cache = self._member_station_projection_cache
        self._member_station_projection_cache = {}
        try:
            index = _ConnectivityIndex(mesh, self)
            next_record = [max((0, *mesh.quads, *mesh.tris, *mesh.beams, *mesh.couplings))]
            actions: list[ConnectivityAction] = []

            attachment_ids = {
                identifier
                for component in self.components
                if component.key in ready
                for identifier in component.attachment_ids
            }
            junction_ids = {
                identifier
                for component in self.components
                if component.key in ready
                for identifier in component.junction_ids
            }
            junction_attachment_ids = {
                int(attachment_id)
                for junction_id in junction_ids
                for attachment_id in self.view.junctions[junction_id].attachment_ids
            }
            for identifier in sorted(attachment_ids):
                attachment = self.view.attachments[identifier]
                if attachment.member_id is None:
                    continue
                if (attachment.target_kind is AttachmentTargetKind.MEMBER
                        and identifier in junction_attachment_ids):
                    # Member-to-member connectivity is applied by its exact
                    # declared junction below, including failure reporting.
                    # It is not a shell coupling target.
                    continue
                if attachment.member_range.is_point:
                    node = self._member_node(
                        mesh, attachment.member_id, attachment.member_range.start
                    )
                    stations = () if node is None else ((attachment.member_range.start, node),)
                else:
                    stations = self._member_stations(
                        mesh,
                        attachment.member_id,
                        attachment.member_range.start,
                        attachment.member_range.end,
                    )
                if not stations:
                    issues.append(
                        PreflightIssue(
                            "missing-attachment-station",
                            f"attachment {identifier} has no member mesh station",
                            (("attachment", identifier),),
                        )
                    )
                    continue
                for member_parameter, beam_node in stations:
                    action, issue = self._add_attachment_coupling(
                        mesh,
                        bvh,
                        attachment,
                        member_parameter,
                        beam_node,
                        next_record,
                        index,
                    )
                    if action is not None:
                        actions.append(action)
                    if issue is not None:
                        issues.append(issue)

            shell_cache: list[set[int]] = []

            def shell_nodes() -> set[int]:
                # Shell connectivity is read-only during connectivity application.
                if not shell_cache:
                    shell_cache.append(self._shell_node_set(mesh))
                return shell_cache[0]

            for identifier in sorted(junction_ids):
                made_actions, made_issues = self._connect_junction(
                    mesh, self.view.junctions[identifier], shell_nodes, index
                )
                actions.extend(made_actions)
                issues.extend(made_issues)
            return ConnectivityReport(tuple(actions), tuple(issues), states)
        finally:
            self._edge_coordinate_cache = previous_edge_cache
            self._member_station_projection_cache = previous_station_cache

    connect = apply_connectivity

