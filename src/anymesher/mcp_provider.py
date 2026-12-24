"""The ``mesh`` domain of the ``anyxmcp`` provider contract (version 1).

It binds one geometry document (and optionally a mesh of it): inspect and
select geometry, plan mesh controls and generation, publish a planned result,
inspect the mesh and save it.  Commands, revisions and generation are those of
:class:`anymesher.automation.MeshAutomationSession`; geometry is not edited.

The module is transport-neutral data: operation records (name, summary, effect,
JSON Schema) and a session with ``call(name, arguments)``.  It imports no MCP,
``anyxmcp`` or LLM package, and runs no supplied code.

The session fills the protocol header (protocol version, request id, session
id, model id, expected revisions) and the ``model_id`` of a handle written as
``{"kind": ..., "id": ...}``.
"""

from __future__ import annotations

from collections.abc import Mapping
from itertools import count
from json import dumps

_MAX_PLANS = 8
_MAX_LISTED = 50
_MAX_DIAGNOSTICS = 20_000
_SELECT_CAP = 1000
# The host refuses a reply over 60000 bytes, even for an edit that was done.
_MAX_BLOCK = 20_000
_MAX_OPTION = 4_000

_OPERATIONS = (
    "configure", "set_scope", "set_edge_divisions", "clear_edge_divisions", "upsert_refinement",
    "remove_refinement", "clear_refinements", "generate", "undo", "redo",
)
_SETTINGS = (
    "target_size", "strategy", "native_backend", "order", "recombine", "qualified_s3",
    "structural_preparation", "structured_options",
)


class ProviderError(Exception):
    """A refusal with a stable code."""

    def __init__(self, code: str, message: str, *, path: str | None = None, details: Mapping[str, object] | None = None) -> None:
        super().__init__(message)
        self.code, self.message, self.path = code, message, path
        self.details = {} if details is None else dict(details)


def _schema(properties=None, required=()):
    return {"type": "object", "additionalProperties": False, "properties": dict(properties or {}), "required": list(required)}


def _check(value, schema, path="$"):
    """Validate the schema subset used here (strict: a Boolean is not a number)."""

    kind = schema.get("type")
    types = {"object": Mapping, "array": (list, tuple), "string": str, "integer": int, "boolean": bool}
    if kind is not None and (not isinstance(value, types[kind]) or (kind == "integer" and isinstance(value, bool))):
        raise ProviderError("BAD_ARGUMENTS", f"{path} must be of type {kind}", path=path)
    if "enum" in schema and value not in schema["enum"]:
        raise ProviderError("BAD_ARGUMENTS", f"{path} must be one of {schema['enum']}", path=path)
    if "minimum" in schema and value < schema["minimum"] or "maximum" in schema and value > schema["maximum"]:
        raise ProviderError("BAD_ARGUMENTS", f"{path} is out of range", path=path)
    if kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            raise ProviderError("BAD_ARGUMENTS", f"{path} has a wrong number of items", path=path)
        for index, item in enumerate(value):
            _check(item, schema.get("items", {}), f"{path}[{index}]")
    if kind == "object" and "properties" in schema:
        unknown = sorted(set(value) - set(schema["properties"]))
        if unknown:
            raise ProviderError("UNKNOWN_FIELD", f"unknown arguments {unknown}", path=path)
        missing = sorted(set(schema.get("required", ())) - set(value))
        if missing:
            raise ProviderError("BAD_ARGUMENTS", f"missing arguments {missing}", path=path)
        for key, item in value.items():
            _check(item, schema["properties"][key], f"{path}.{key}")


def _capped(items):
    return {"total": len(items), "first": list(items[:_MAX_LISTED])}


def _size(value) -> int:
    return len(dumps(value, separators=(",", ":")))


def _option(value):
    """A free-form setting, replaced by its size when it is too large to echo."""

    return value if _size(value) <= _MAX_OPTION else {"omitted_bytes": _size(value)}


def _geometry_sha256(geometry) -> str:
    """Identify a geometry document by everything it stores."""

    import json
    from hashlib import sha256

    from anygeometry.serialization import to_dict

    text = json.dumps(to_dict(geometry), sort_keys=True, separators=(",", ":"))
    return sha256(text.encode("utf-8")).hexdigest()


def _verify_pair(geometry, mesh):
    """Refuse a mesh that does not fit this geometry, in either direction.

    A mesh file names only a model id and a revision, which two copies of a
    document edited apart can share.  The mesh's vertex and edge nodes must be
    on the geometry, and the geometry's boundaries must be in the mesh.  A face
    or member without any mesh may be outside the meshing scope, which the file
    does not record: those are named, not refused.
    """

    from math import dist

    limit = geometry.tolerance.merge_length

    def refuse(what):
        raise ProviderError("MESH_MISMATCH", f"the mesh is not of this geometry: {what}")

    for name, table, store in (("face", mesh.elements_of_face, geometry.faces),
                               ("member", mesh.nodes_of_member, geometry.members)):
        if not set(table) <= set(store):
            refuse(f"it names a {name} that is not there")
    for vertex, node in mesh.node_of_vertex.items():
        if vertex not in geometry.vertices or node not in mesh.nodes:
            refuse(f"vertex {vertex} or its node {node} is not there")
        if not dist(mesh.nodes[node], geometry.vertex_position(vertex)) <= limit:
            refuse(f"node {node} is not at vertex {vertex}")
    edge_nodes = 0
    for edge, nodes in mesh.nodes_of_edge.items():
        if edge not in geometry.edges:
            refuse(f"edge {edge} is not there")
        for node in nodes:
            if node not in mesh.nodes or not geometry.closest_edge_point(edge, mesh.nodes[node])[2] <= limit:
                refuse(f"node {node} is not on edge {edge}")
        edge_nodes += len(nodes)
    faces = [face for face in sorted(geometry.faces) if mesh.elements_of_face.get(face)]
    _verify_boundaries(geometry, mesh, faces, limit, refuse)
    made = {"vertex_nodes": len(mesh.node_of_vertex), "edge_nodes": edge_nodes,
            "face_boundaries": len(faces), "face_nodes": "not compared", "tolerance_m": limit}
    for name, store, table in (("faces", geometry.faces, mesh.elements_of_face),
                               ("members", geometry.members, mesh.nodes_of_member)):
        absent = [key for key in sorted(store) if not table.get(key)]
        if absent:
            made[f"{name}_not_meshed"] = _capped(absent)
    if not mesh.node_of_vertex and not edge_nodes and not faces:
        made["nothing_compared"] = True
    return made


def _verify_boundaries(geometry, mesh, faces, limit, refuse):
    """The free boundary of every meshed face is that face's loops.

    Compared by position where ids do not suffice: structural preparation
    publishes only one of two coincident edges or vertices.
    """

    from functools import cache
    from math import dist

    import numpy as np

    @cache
    def on(node, edge):
        return geometry.closest_edge_point(edge, mesh.nodes[node])[2] <= limit

    @cache
    def middle(edge):
        return geometry.sample_edge(edge, np.array([0.5]))[0]

    def coincides(edge, others):
        """Whether ``edge`` lies along one of ``others``."""

        record = geometry.edges[edge]
        points = (geometry.vertex_position(record.start), middle(edge), geometry.vertex_position(record.end))
        return any(all(geometry.closest_edge_point(other, point)[2] <= limit for point in points)
                   for other in others if other != edge)

    chains: dict[int, set[int]] = {}
    for edge, nodes in mesh.nodes_of_edge.items():
        for node in nodes:
            chains.setdefault(node, set()).add(edge)

    for face in faces:
        record = geometry.faces[face]
        uses = [use.edge for loop in (record.loop, *record.holes) for use in loop]
        loops = set(uses)
        # Element sides by their corner nodes; a side used once is free.
        sides: dict[tuple[int, int], int] = {}
        for element in mesh.elements_of_face[face]:
            row = mesh.quads.get(element) or mesh.tris.get(element)
            if row is None:
                refuse(f"face {face} names element {element}, which is no shell element")
            corners = row[:len(row) // 2] if len(row) in (6, 8) else row
            previous = corners[-1]
            for node in corners:
                side = (previous, node) if previous < node else (node, previous)
                sides[side] = sides.get(side, 0) + 1
                previous = node
        free = [side for side, uses_of_side in sides.items() if uses_of_side == 1]
        covered: set[int] = set()
        for first, second in free:
            shared = loops.intersection(chains.get(first, ())).intersection(chains.get(second, ()))
            if not shared:
                shared = next(({edge} for edge in loops if on(first, edge) and on(second, edge)), None)
            if not shared:
                refuse(f"face {face}: the element side {first}-{second} is a free boundary "
                       "that is on none of its edges")
            covered.update(shared)
        for edge in sorted(loops - covered):
            # A seam is used twice and has elements on both sides.
            if uses.count(edge) > 1 or any(on(first, edge) and on(second, edge) for first, second in free):
                continue
            if geometry.edge_length(edge) <= limit or coincides(edge, loops):
                continue
            refuse(f"face {face}: edge {edge} has no mesh boundary (a hole or an edge that the mesh lacks)")
        ends = {node for side in free for node in side}
        for vertex in sorted({v for edge in loops for v in (geometry.edges[edge].start, geometry.edges[edge].end)}):
            if vertex in mesh.node_of_vertex:
                continue
            position = geometry.vertex_position(vertex)
            if not any(dist(mesh.nodes[node], position) <= limit for node in ends):
                refuse(f"face {face}: vertex {vertex} has no node")

    for member in sorted(mesh.nodes_of_member):
        for use in geometry.members[member].edge_use_ids:
            edge = geometry.member_edge_uses[use].edge_id
            if edge not in mesh.nodes_of_edge and not coincides(edge, mesh.nodes_of_edge):
                refuse(f"member {member}: edge {edge} is not in the mesh")


def _quality(quality):
    return {key: _capped(value) if isinstance(value, (list, tuple)) else value for key, value in quality.items()}


_LIMIT = {"type": "integer", "minimum": 1, "maximum": 500, "description": "items per page, default 50"}
_OFFSET = {"type": "integer", "minimum": 0, "description": "items to skip, default 0"}
_HANDLES = {
    "type": "array", "items": {"type": "object"}, "minItems": 1, "maxItems": 1000,
    "description": 'geometry handles {"kind":"face","id":1}',
}

_SCHEMAS = {
    "open": _schema({
        "path": {"type": "string", "description": "geometry document inside the server root; units must be m"},
        "mesh_path": {"type": "string", "description": "mesh JSON of this geometry, optional"},
        "accept_unverified": {"type": "boolean", "description": "true opens a mesh file that does not name its exact "
                              "geometry; ask the user first"},
        "discard_changes": {"type": "boolean", "description": "true drops an unsaved mesh"},
    }, ["path"]),
    "summary": _schema(),
    "reference": _schema({
        "names": {"type": "array", "items": {"type": "string"}, "maxItems": 64,
                  "description": "command, selector or query names; omit for all"},
    }),
    "select": _schema({
        "where": {"type": "object", "description": 'one selector, e.g. {"kind":"face"}; see reference'},
        "handles": _HANDLES,
        "order_by": {"type": "string", "description": "sort key, default handle",
                     "enum": ["handle", "centroid", "bounds", "length", "area", "radius", "distance"]},
        "descending": {"type": "boolean"},
        "limit": _LIMIT,
        "offset": _OFFSET,
    }),
    "query": _schema({
        "operation": {"type": "string", "enum": ["quality", "diagnostics", "associations", "nodes", "elements", "history"]},
        "handle": {"type": "object", "description": "associations only: one geometry handle"},
        "key": {"type": "string", "description": "diagnostics only: dotted key of one part"},
        "limit": _LIMIT,
        "offset": _OFFSET,
    }, ["operation"]),
    "plan": _schema({
        "commands": {
            "type": "array", "minItems": 1, "maxItems": 64,
            "description": "ordered {name, operation, arguments}; generate last; see reference",
            "items": _schema({
                "name": {"type": "string", "description": "unique identifier"},
                "operation": {"type": "string", "enum": list(_OPERATIONS)},
                "arguments": {"type": "object", "description": "fields per operation: see reference"},
            }, ["name", "operation", "arguments"]),
        },
    }, ["commands"]),
    "apply": _schema({"digest": {"type": "string", "description": "digest returned by plan"}}, ["digest"]),
    "write": _schema({
        "path": {"type": "string", "description": "mesh JSON file inside the server root"},
        "overwrite": {"type": "boolean", "description": "true replaces an existing file"},
    }, ["path"]),
}

_SUMMARIES = {
    "open": ("edit", "Open a geometry document, optionally with its mesh"),
    "summary": ("read", "Geometry counts, mesh controls, mesh size, revisions, history"),
    "reference": ("read", "Argument fields of every command, selector and query; read before plan or select"),
    "select": ("read", "List geometry entities to use as mesh targets"),
    "query": ("read", "Mesh quality, diagnostics, nodes, elements, geometry associations, history"),
    "plan": ("compute", "Set controls and optionally generate a candidate mesh; returns a digest to apply"),
    "apply": ("edit", "Publish a planned state once; refused when the state changed since plan"),
    "write": ("write", "Save the published mesh as JSON"),
}

_QUANTITY = (
    'Length = {"value": number or [x,y,z], "unit": "m"|"mm"|"cm"|"in"|"ft", "frame"?: "model_local"}. '
    "Selector positions need the frame."
)
_TARGET = (
    'Target = {"handles": [{"kind","id"}]} or {"selection": {"where": selector, "expected_cardinality"?: [min,max]}}.'
)

_COMMANDS = {
    "configure": ((), _SETTINGS,
                  "target_size: length, needed before generate; strategy: auto|mapped|native; native_backend: "
                  "auto|python|native; order: linear|quadratic; recombine, qualified_s3: Boolean; "
                  "structural_preparation: object, Boolean or null; structured_options: object or null (a Boolean "
                  "is refused at generate). Initially auto, auto, "
                  "linear, recombine true, qualified_s3 false"),
    "set_scope": ((), ("faces", "members", "beam_edges"),
                  "each a target of faces, members or edges; null resets (all faces and members, no beam edges)"),
    "set_edge_divisions": (("targets", "divisions"), (), "targets: edge target; divisions: positive integer"),
    "clear_edge_divisions": ((), ("targets",), "targets: edge target; omit to clear all"),
    "upsert_refinement": (("name", "size"), ("radius", "target", "center"),
                          "size, radius: length (radius 0 when omitted); exactly one of target (one vertex, edge "
                          "or face) and center (length [x,y,z])"),
    "remove_refinement": (("names",), (), "names: array of refinement names"),
    "clear_refinements": ((), (), "no arguments"),
    "generate": ((), (), "no arguments; last command; runs the mesher on a candidate"),
    "undo": ((), (), "no arguments; alone in the batch"),
    "redo": ((), (), "no arguments; alone in the batch"),
}

_SELECTORS = {
    "kind": "kind name or array: vertex(point) edge face part sheet(plate) face_use coedge member "
            "member_edge_use attachment junction",
    "handle": "one handle",
    "handles": "array of handles",
    "group": "group name",
    "tag": "tag name",
    "owner": "part handle; entities that only that part owns",
    "incident_to": "handle; entities whose adjacency contains it",
    "boundary_of": "handle; entities in its adjacency",
    "connected_to": "handle; reachable within 8 adjacency steps",
    "curve_type": 'edge curve class, e.g. "Straight", "Arc", "Spline"',
    "support_type": 'face support class, e.g. "Cylinder"',
    "metadata": '{"key": "namespace:name", "equals": value}',
    "aabb": '{"min": length [x,y,z], "max": length [x,y,z]}; bounding boxes that overlap',
    "centroid_axis": '{"axis": "x"|"y"|"z", "min"?: length, "max"?: length}; bounding-box centre',
    "nearest": '{"point": length [x,y,z], "max_distance": length, "limit": 1..1000}; only as the root selector',
    "length": '{"min"?: length, "max"?: length}; edges',
    "area": '{"min"?: area, "max"?: area}; units m^2 mm^2 cm^2 in^2 ft^2; faces',
    "radius": '{"min"?: length, "max"?: length}; arc edges',
    "all": "array of selectors (and)",
    "any": "array of selectors (or)",
    "not": "one selector",
}

_QUERIES = {
    "quality": "angles (deg), aspect ratio, warp, scaled Jacobian, poor elements",
    "diagnostics": "structural preparation and hybrid diagnostics; large results list their keys, then ask with key",
    "associations": "node and element ids on one geometry handle (handle required)",
    "nodes": "node ids and positions, m",
    "elements": "element id, kind (quad, triangle, beam) and node ids",
    "history": "published states; no paging",
}


class Provider:
    contract = 1
    domain = "mesh"
    summary = "Mesh ANYgeometry documents into shell and beam elements with ANYmesher"
    guide = (
        "One geometry document and its mesh. 1) open. 2) select to find faces, edges, members. "
        "3) reference gives command fields. 4) plan [configure target_size, ..., generate]; read the "
        "candidate counts, quality and strategy; apply its digest. 5) query, then write the mesh.\n"
        "Every input length has a unit; all results are SI (m, deg). Geometry is read-only here: edit it "
        "elsewhere, save and open again. Handles are {kind,id}; a short handle means the document open "
        "now: compare model_id and revision in replies, or add model_id to have it checked. A mesh file "
        "written here names its exact geometry and opens only with it. Another mesh file needs accept_unverified: "
        "its boundaries are checked, but replies say geometry_match unverified and associations may be wrong.\n"
        "Limits: geometry units must be m, 64 commands per plan, 8 kept plans, 8 undo states, 1000 entities "
        "per selection (a larger target is refused), long reply lists are cut with totals. Each unapplied "
        "generate keeps its candidate in memory until the next open."
    )
    operations = tuple(
        {"name": name, "summary": _SUMMARIES[name][1], "effect": _SUMMARIES[name][0], "input_schema": _SCHEMAS[name]}
        for name in _SCHEMAS
    )

    @property
    def version(self) -> str:
        from . import __version__

        return __version__

    def open(self, context):
        return Session(context)


def provider() -> Provider:
    return Provider()


class Session:
    """One bound geometry document and its mesh automation session."""

    def __init__(self, context) -> None:
        self._context = context
        self._owner = None
        self._path: str | None = None
        self._mesh_path: str | None = None
        self._digest: str | None = None
        self._saved_digest: str | None = None
        # How the opened mesh file relates to the geometry, and that mesh's digest.
        self._opened: tuple[str | None, str | None] = (None, None)
        self._plans: dict[str, object] = {}
        self._requests = count(1)

    def close(self) -> None:
        self._owner = None
        self._plans.clear()

    def call(self, name, arguments=None):
        from anygeometry.automation import AutomationError
        from anygeometry.automation.types import canonical_json

        if name not in _SCHEMAS:
            raise ProviderError("UNKNOWN_OPERATION", f"no operation {name!r}")
        arguments = {} if arguments is None else arguments
        _check(arguments, _SCHEMAS[name])
        try:
            return getattr(self, "_" + name)(**arguments)
        except AutomationError as error:
            from json import loads

            # The owner's details are read-only mappings; hand out plain JSON.
            raise ProviderError(error.code, error.message, path=error.path,
                                details=loads(canonical_json(error.details))) from error

    # -- helpers ---------------------------------------------------------
    def _bound(self):
        if self._owner is None:
            raise ProviderError("NO_DOCUMENT", "no geometry document; use open")
        return self._owner

    def _dirty(self) -> bool:
        return self._digest is not None and self._digest != self._saved_digest

    def _match(self, mesh_digest=None) -> str | None:
        """``exact`` for a mesh made here or proven, ``unverified`` for one opened without proof."""

        mesh_digest = mesh_digest or self._digest
        if mesh_digest is None:
            return None
        found, digest = self._opened
        return found if digest == mesh_digest else "exact"

    def _doubt(self, mesh_digest=None) -> dict:
        """What a reply about a mesh that is not proven must say."""

        return {"geometry_match": "unverified"} if self._match(mesh_digest) == "unverified" else {}

    def _full(self, value):
        """Add the model id to short handles ``{"kind", "id"}``."""

        if isinstance(value, Mapping):
            if set(value) == {"kind", "id"}:
                return {"model_id": str(self._owner.geometry.model_id), **value}
            return {key: item if key == "metadata" else self._full(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._full(item) for item in value]
        return value

    def _short(self, value):
        if isinstance(value, Mapping):
            if set(value) == {"model_id", "kind", "id"} and value["model_id"] == str(self._owner.geometry.model_id):
                return {"kind": value["kind"], "id": value["id"]}
            return {key: self._short(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._short(item) for item in value]
        return value

    def _identity(self):
        geometry = self._bound().geometry
        return {"model_id": str(geometry.model_id), "revision": geometry.revision}

    def _listed(self, key, groups):
        """``{key: {name: {total, first}}}``, cut to fit the reply limit."""

        groups = list(groups.items())
        for entries, handles in ((len(groups), _MAX_LISTED), (len(groups), 8), (len(groups), 3), (0, 0)):
            made = {
                name: {"total": len(items), "first": self._short(items[:handles])}
                for name, items in groups[:entries]
            }
            if _size(made) <= _MAX_BLOCK:
                break
        omitted = len(groups) - len(made)
        return {key: made, **({f"{key}_omitted": omitted} if omitted else {})}

    def _mesh(self):
        mesh = self._bound().mesh_snapshot()
        if mesh is None:
            raise ProviderError("NO_MESH", "no published mesh; plan a generate and apply it")
        return mesh

    # -- operations ------------------------------------------------------
    def _open(self, path, mesh_path=None, discard_changes=False, accept_unverified=False):
        import json

        from anygeometry.serialization import read_geometry

        from .automation import MeshAutomationSession
        from .serialize import mesh_from_dict

        if self._dirty() and not discard_changes:
            raise ProviderError("UNSAVED_CHANGES", "the mesh is not saved; write it or set discard_changes")
        geometry = read_geometry(self._context["resolve_read"](path))
        if geometry.units != "m":
            raise ProviderError("UNSUPPORTED_UNITS", f"mesh controls are in m; the geometry units are {geometry.units!r}")
        mesh = match = None
        if mesh_path is not None:
            source = self._context["resolve_read"](mesh_path)
            try:
                data = json.loads(source.read_text(encoding="utf-8"))
                mesh = mesh_from_dict(data)
            except (ValueError, TypeError, KeyError, AttributeError, OverflowError) as error:
                raise ProviderError("INVALID_MESH", f"not a readable mesh: {error}") from error
        owner = MeshAutomationSession(geometry, mesh)
        if mesh is not None:  # the session above refused another model id or revision
            stamp = data.get("geometry_sha256")
            if stamp is not None:
                if stamp != _geometry_sha256(geometry):
                    raise ProviderError("MESH_MISMATCH", "the mesh was made from another geometry document with the "
                                        "same model id and revision")
                match = "exact"
            elif accept_unverified:
                match = "unverified"
            else:
                raise ProviderError("UNVERIFIED_MESH", "the mesh file does not name its exact geometry; mesh again, "
                                    "or ask the user and set accept_unverified")
        checked = None if mesh is None else _verify_pair(geometry, mesh)
        self._owner, self._path, self._mesh_path = owner, path, mesh_path
        self._digest = self._saved_digest = owner.summary()["mesh"]["mesh_digest"]
        self._opened = (match, self._digest)
        self._plans.clear()
        return {**self._summary(), **({} if checked is None else {"mesh_check": checked})}

    def _summary(self):
        from anygeometry.automation import describe_model

        owner = self._bound()
        geometry = describe_model(owner.geometry, request_id=f"mcp-{next(self._requests)}")
        made = owner.summary()
        history = made["history"]
        return {
            **self._identity(),
            "geometry_path": self._path,
            "mesh_path": self._mesh_path,
            "unsaved_mesh": self._dirty(),
            "units": {"length": "m"},
            "geometry_revision": made["geometry_revision"],
            "state_revision": made["state_revision"],
            "geometry_bounds_min_max": geometry["bounds"],
            "geometry_counts": {key: value for key, value in geometry["entity_counts"].items() if value},
            "controls": self._controls(made["controls"]),
            "mesh": made["mesh"],
            **({} if self._digest is None else {"geometry_match": self._match()}),
            "history": {key: history[key] for key in ("position", "size", "can_undo", "can_redo")},
        }

    @staticmethod
    def _controls(controls):
        made = dict(controls)
        made["target_size_m"] = made.pop("target_size")
        for key in ("face_ids", "member_ids", "beam_edges"):
            if made[key] is not None and len(made[key]) > _MAX_LISTED:
                made[key] = _capped(made[key])
        if len(made["seed_overrides"]) > _MAX_LISTED:
            made["seed_overrides"] = _capped(list(made["seed_overrides"].items()))
        if len(made["refinements"]) > _MAX_LISTED:
            made["refinements"] = _capped(list(made["refinements"].items()))
        for key in ("structural_preparation", "structured_options"):
            made[key] = _option(made[key])
        return made

    def _reference(self, names=None):
        known = set(_COMMANDS) | set(_SELECTORS) | set(_QUERIES)
        if names is not None and set(names) - known:
            raise ProviderError("UNKNOWN_NAME", f"no command, selector or query {sorted(set(names) - known)}",
                                details={"known": sorted(known)})
        wanted = known if names is None else set(names)
        return {
            "quantity": _QUANTITY,
            "target": _TARGET,
            "commands": {
                name: {"required": list(required), "optional": list(optional), "arguments": text}
                for name, (required, optional, text) in _COMMANDS.items() if name in wanted
            },
            "selectors": {name: text for name, text in _SELECTORS.items() if name in wanted},
            "queries": {name: text for name, text in _QUERIES.items() if name in wanted},
        }

    def _select(self, where=None, handles=None, order_by="handle", descending=False, limit=50, offset=0):
        from anygeometry.automation import SelectionSpec, describe_entities, select_entities

        from .automation.session import selection_is_cut

        geometry = self._bound().geometry
        if (where is None) == (handles is None):
            raise ProviderError("BAD_ARGUMENTS", "give exactly one of where and handles")
        if handles is not None and (order_by != "handle" or descending):
            raise ProviderError("BAD_ARGUMENTS", "handles are returned in handle order; order with where")
        size = max(1, min(_SELECT_CAP, offset + limit))
        header = {
            "request_id": f"mcp-{next(self._requests)}",
            "model_id": str(geometry.model_id),
            "expected_revision": geometry.revision,
        }
        cut = False
        if handles is not None:
            result = describe_entities(geometry, self._full(handles), page_size=size, **header)
        else:
            spec = SelectionSpec.from_dict({
                "protocol_version": 1, **header, "where": self._full(where),
                "order_by": order_by, "descending": descending, "page_size": size,
            })
            result = select_entities(geometry, spec)
            cut = selection_is_cut(geometry, spec, result)
        entities = []
        total = result.evidence.get("matched_count", result.total)
        for item in result.to_dict()["entities"][offset:offset + limit]:
            made = {"handle": self._short(item["handle"])}
            for key in ("groups", "tags", "geometry_type"):
                if item[key]:
                    made[key] = item[key]
            for key, quantity in item["measurements"].items():
                made["bbox_center" if key == "centroid" else key] = quantity["value"]
            entities.append(made)
        # Without the owner's match count the total of a cut list is a floor.
        floor = cut and "matched_count" not in result.evidence
        return {
            **self._identity(),
            "units": {"length": "m", "area": "m^2", "frame": "model_local"},
            "total": total,
            "offset": offset,
            "more": floor or offset + len(entities) < total,
            **({"only_first_listable": result.total} if cut else {}),
            **({"total_is_at_least": True} if floor else {}),
            "entities": entities,
        }

    def _query(self, operation, handle=None, key=None, limit=None, offset=None):
        owner = self._bound()
        used = {"handle": handle, "key": key, "limit": limit, "offset": offset}
        allowed = {
            "quality": (), "history": (), "diagnostics": ("key",), "associations": ("handle", "limit", "offset"),
            "nodes": ("limit", "offset"), "elements": ("limit", "offset"),
        }[operation]
        extra = sorted(name for name, value in used.items() if value is not None and name not in allowed)
        if extra:
            raise ProviderError("BAD_ARGUMENTS", f"{operation} does not take {extra}")
        limit, offset = 50 if limit is None else limit, 0 if offset is None else offset
        identity = {**self._identity(), **self._doubt()}
        if operation == "history":
            return {**identity, **owner.query("history", {})}
        if operation == "quality":
            return {**identity, "angle_unit": "deg", **_quality(owner.query("quality", {}))}
        if operation == "diagnostics":
            return {**identity, **self._diagnostics(owner.query("diagnostics", {}), key)}
        # Pages of one mesh carry the same digest.
        identity["mesh_digest"] = None if self._digest is None else self._digest[:12]
        if operation == "associations":
            if handle is None:
                raise ProviderError("BAD_ARGUMENTS", "associations requires handle")
            made = owner.query("associations", {"handle": self._full(handle)})
            return {
                **identity,
                "handle": self._short(made["handle"]),
                "offset": offset,
                **{
                    name: {"total": len(made[name]), "items": list(made[name][offset:offset + limit])}
                    for name in ("nodes", "elements")
                },
            }
        mesh = self._mesh()
        if operation == "nodes":
            ids = sorted(mesh.nodes)
            items = [{"id": i, "position": [float(x) for x in mesh.nodes[i]]} for i in ids[offset:offset + limit]]
            total = len(ids)
        else:
            tables = (("quad", mesh.quads), ("triangle", mesh.tris), ("beam", mesh.beams))
            keys = sorted((i, kind) for kind, table in tables for i in table)
            lookup = dict(tables)
            items = [{"id": i, "kind": kind, "connectivity": list(lookup[kind][i])}
                     for i, kind in keys[offset:offset + limit]]
            total = len(keys)
        return {**identity, "units": {"length": "m"}, "total": total, "offset": offset, "items": items}

    @staticmethod
    def _diagnostics(made, key):
        from json import dumps

        value, path = made, []
        for part in () if key is None else key.split("."):
            if not isinstance(value, Mapping) or part not in value:
                raise ProviderError("NOT_FOUND", f"no diagnostics key {key!r}")
            value = value[part]
            path.append(part)
        if len(dumps(value)) <= _MAX_DIAGNOSTICS:
            return {"key": key, "value": value}
        if not isinstance(value, Mapping):
            raise ProviderError("RESULT_TOO_LARGE", f"the diagnostics value {key!r} is too large to return")
        return {"key": key, "too_large": True,
                "keys": {".".join([*path, str(name)]): len(dumps(item)) for name, item in value.items()}}

    def _plan(self, commands):
        from .automation import MeshCommandBatch

        owner = self._bound()
        batch = MeshCommandBatch.from_dict({
            "protocol_version": 1,
            "request_id": f"mcp-{next(self._requests)}",
            "session_id": str(owner.session_id),
            "model_id": str(owner.geometry.model_id),
            "expected_geometry_revision": owner.geometry.revision,
            "expected_state_revision": owner.state_revision,
            "commands": [{**item, "arguments": self._full(item["arguments"])} for item in commands],
        })
        controls = owner.summary()["controls"]
        plan = owner.plan(batch)
        self._plans.pop(plan.digest, None)
        self._plans[plan.digest] = plan
        evicted = []
        while len(self._plans) > _MAX_PLANS:
            evicted.append(next(iter(self._plans)))
            del self._plans[evicted[-1]]
        made = plan.to_dict()
        summary = made["candidate_summary"]
        result = {
            "digest": plan.digest,
            "state_revision": plan.state_revision,
            "action": plan.history_action,
            **self._doubt(summary.get("mesh_digest")),
            "candidate": {
                name: summary[name]
                for name in ("present", "stale", "order", "nodes", "quads", "tris", "beams", "couplings")
                if name in summary
            },
        }
        if "quality" in summary:
            result["candidate"]["quality"] = _quality(summary["quality"])
            diagnostics = summary["hybrid_diagnostics"]
            for name in ("certification_mode", "certifiable", "seeding_release", "structured_layout_status"):
                if diagnostics.get(name) is not None:
                    result["candidate"][name] = diagnostics[name]
            used = diagnostics.get("strategy_by_face", {})
            result["candidate"]["faces_by_strategy"] = {
                value: sum(item == value for item in used.values()) for value in sorted(set(used.values()))
            }
        refinements = []
        for command in made["commands"]:
            if command["operation"] == "configure":
                controls = {**controls, **command["arguments"]}
            elif command["operation"] == "upsert_refinement":
                refinements.append(self._short(command["arguments"]))
        if plan.history_action == "commit":
            result["settings"] = {
                "target_size_m" if name == "target_size" else name: _option(controls[name]) for name in _SETTINGS
            }
        if refinements:
            result["refinements_m"] = refinements[:_MAX_LISTED]
            if len(refinements) > _MAX_LISTED:
                result["refinements_total"] = len(refinements)
        result.update(self._listed("inputs", made["resolved_inputs"]))
        if evicted:
            result["evicted_plans"] = evicted
        return result

    def _apply(self, digest):
        owner = self._bound()
        plan = self._plans.get(digest)
        if plan is None:
            raise ProviderError("UNKNOWN_PLAN", "no kept plan has this digest; plan again")
        made = owner.apply(plan).to_dict()
        self._digest = made["mesh_digest"]
        return {
            "state_revision": made["state_revision_after"],
            "mesh": made["summary"],
            **self._doubt(),
            "unsaved_mesh": self._dirty(),
            "history": {"position": made["history_position"], "size": made["history_size"]},
        }

    def _write(self, path, overwrite=False):
        from .serialize import save_mesh

        mesh = self._mesh()
        target = self._context["resolve_write"](path, overwrite)
        stamp = _geometry_sha256(self._owner.geometry) if self._match() == "exact" else None
        save_mesh(target, mesh, overwrite=overwrite, geometry_sha256=stamp)
        self._mesh_path, self._saved_digest = path, self._digest
        return {"written": path, "stale": self._bound().summary()["mesh"]["stale"], **self._doubt()}
