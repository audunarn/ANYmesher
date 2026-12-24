"""The ``mesh`` provider of the ``anyxmcp`` contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import anygeometry as ag
from anygeometry.automation import select_entities

from anymesher.automation import describe_capabilities
from anymesher.mcp_provider import provider
from anymesher import Mesh
from anymesher.serialize import _ID_TABLES, load_mesh, mesh_from_dict, mesh_to_dict

TARGET = "anymesher.mcp_provider:provider"
FACE = {"kind": "face", "id": 1}


def context(root: Path):
    def resolve_write(path, overwrite=False):
        made = root / path
        if made.exists() and not overwrite:
            raise FileExistsError(path)
        return made

    return {"resolve_read": lambda path: root / path, "resolve_write": resolve_write}


def model(units: str = "m") -> ag.GeometryModel:
    made = ag.GeometryModel()
    made.add_plate(made.add_points(((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0))))
    if units != "m":
        made.set_document_settings(units=units)
    return made


@pytest.fixture
def session(tmp_path):
    ag.write_geometry(tmp_path / "plate.json", model())
    made = provider().open(context(tmp_path))
    yield made
    made.close()


def m(value):
    return {"value": value, "unit": "m"}


def command(name, operation, /, **arguments):
    return {"name": name, "operation": operation, "arguments": arguments}


GENERATE = [command("set", "configure", target_size={"value": 500, "unit": "mm"}, strategy="mapped"),
            command("mesh", "generate")]


def refusal(session, name, arguments):
    with pytest.raises(Exception) as caught:
        session.call(name, arguments)
    return caught.value.code


def test_plan_apply_query_write_and_reopen(session, tmp_path):
    opened = session.call("open", {"path": "plate.json"})
    assert opened["mesh"]["present"] is False and opened["geometry_counts"]["face"] == 1
    assert session.call("select", {"where": {"kind": "face"}})["entities"][0]["area"] == pytest.approx(2.0 * 1.0)

    plan = session.call("plan", {"commands": GENERATE})
    assert plan["settings"]["target_size_m"] == 0.5 and plan["settings"]["order"] == "linear"
    # 2 m x 1 m at 0.5 m: 4 x 2 quads and 5 x 3 nodes.
    assert (plan["candidate"]["quads"], plan["candidate"]["nodes"]) == (8, 15)
    assert plan["candidate"]["faces_by_strategy"] == {"mapped": 1}
    assert session.call("summary", {})["mesh"]["present"] is False
    applied = session.call("apply", {"digest": plan["digest"]})
    assert applied["unsaved_mesh"] and applied["mesh"]["quads"] == 8
    assert refusal(session, "open", {"path": "plate.json"}) == "UNSAVED_CHANGES"
    assert refusal(session, "apply", {"digest": plan["digest"]}) == "ALREADY_APPLIED"

    assert session.call("query", {"operation": "quality"})["min_angle"] == pytest.approx(90.0)
    nodes = session.call("query", {"operation": "nodes", "limit": 4, "offset": 12})
    assert nodes["total"] == 15 and len(nodes["items"]) == 3
    owner = session._owner  # noqa: SLF001
    assert nodes["items"] == owner.query("nodes", {"page_size": 1000})["items"][12:]
    elements = session.call("query", {"operation": "elements", "limit": 3})
    assert elements["items"] == owner.query("elements", {"page_size": 3})["items"]
    associated = session.call("query", {"operation": "associations", "handle": FACE, "limit": 5})
    assert associated["nodes"]["total"] == 15 and associated["elements"]["total"] == 8
    assert "hybrid_diagnostics" in session.call("query", {"operation": "diagnostics"})["value"]
    assert session.call("query", {"operation": "diagnostics", "key": "hybrid_diagnostics.strategy_by_face"})[
        "value"] == {"1": "mapped"}
    assert len(session.call("query", {"operation": "history"})["states"]) == 2

    assert session.call("write", {"path": "mesh.json"}) == {"written": "mesh.json", "stale": False}
    assert len(load_mesh(tmp_path / "mesh.json").quads) == 8
    with pytest.raises(FileExistsError):
        session.call("write", {"path": "mesh.json"})
    again = session.call("open", {"path": "plate.json", "mesh_path": "mesh.json"})
    assert again["mesh"]["quads"] == 8 and again["unsaved_mesh"] is False


def test_controls_targets_and_stale_plans(session):
    session.call("open", {"path": "plate.json"})
    edges = {"selection": {"where": {"kind": "edge"}, "expected_cardinality": [4, 4]}}
    first = session.call("plan", {"commands": [
        command("scope", "set_scope", faces={"handles": [FACE]}),
        command("div", "set_edge_divisions", targets=edges, divisions=3),
        command("fine", "upsert_refinement", name="corner", size=m(0.25), target={"handles": [{"kind": "vertex", "id": 1}]}),
    ]})
    assert first["refinements_m"][0]["radius"] == 0.0
    assert first["inputs"]["div"]["total"] == 4
    other = session.call("plan", {"commands": GENERATE})
    session.call("apply", {"digest": first["digest"]})
    assert refusal(session, "apply", {"digest": other["digest"]}) == "STALE_REVISION"
    assert session.call("summary", {})["controls"]["face_ids"] == [1]
    cleared = session.call("plan", {"commands": [
        command("a", "clear_edge_divisions"), command("b", "remove_refinement", names=["corner"]),
        command("c", "clear_refinements"), command("d", "set_scope", faces=None),
    ]})
    session.call("apply", {"digest": cleared["digest"]})
    for operation in ("undo", "redo"):
        plan = session.call("plan", {"commands": [command("h", operation)]})
        session.call("apply", {"digest": plan["digest"]})


def test_refusals(session, tmp_path):
    assert refusal(session, "summary", {}) == "NO_DOCUMENT"
    assert refusal(session, "open", {"path": "plate.json", "bogus": 1}) == "UNKNOWN_FIELD"
    session.call("open", {"path": "plate.json"})
    assert refusal(session, "query", {"operation": "nodes"}) == "NO_MESH"
    assert refusal(session, "write", {"path": "mesh.json"}) == "NO_MESH"
    assert refusal(session, "query", {"operation": "nodes", "limit": True}) == "BAD_ARGUMENTS"
    assert refusal(session, "plan", {"commands": [command("g", "generate")]}) == "MISSING_CONTROL"
    assert refusal(session, "plan", {"commands": [command("s", "configure", size=1)]}) == "UNKNOWN_FIELD"
    assert refusal(session, "apply", {"digest": "0" * 64}) == "UNKNOWN_PLAN"
    ag.write_geometry(tmp_path / "mm.json", model("mm"))
    assert refusal(session, "open", {"path": "mm.json"}) == "UNSUPPORTED_UNITS"


def test_reference_matches_the_owner(session):
    made = session.call("reference", {})
    capabilities = describe_capabilities()
    assert set(made["commands"]) == set(capabilities["mesh_command_operations"])
    assert set(made["queries"]) | {"summary"} == set(capabilities["mesh_query_operations"])
    session.call("open", {"path": "plate.json"})
    owner = session._owner  # noqa: SLF001
    # The owner names the fields it misses and refuses the ones it does not know.
    for name, item in made["commands"].items():
        with pytest.raises(Exception) as caught:
            session.call("plan", {"commands": [command("x", name, **{"no_such_field": 1})]})
        code = caught.value.code
        assert code == ("MALFORMED_REQUEST" if item["required"] else "UNKNOWN_FIELD") or name in ("undo", "redo"), name
        for field in item["required"]:
            assert field in str(caught.value), name
        for field in (*item["required"], *item["optional"]):
            values = {**{key: None for key in item["required"]}, field: None}
            try:
                session.call("plan", {"commands": [command("x", name, **values)]})
            except Exception as error:  # a bad value is fine; an unknown field name is not
                assert getattr(error, "code", None) != "UNKNOWN_FIELD", (name, field, str(error))
    assert owner.state_revision == 0

    from anygeometry.automation import describe_capabilities as geometry_capabilities

    assert set(made["selectors"]) == set(geometry_capabilities()["selection_operators"])
    header = {"protocol_version": 1, "request_id": "t", "model_id": str(owner.geometry.model_id),
              "expected_revision": owner.geometry.revision}
    for name in made["selectors"]:
        try:
            select_entities(owner.geometry, {**header, "where": {name: None}})
        except Exception as error:
            assert "unknown selector operator" not in str(error), name


def test_conforms_to_the_host_contract():
    pytest.importorskip("anyxmcp")
    from anyxmcp.check import check_target

    assert check_target("mesh", TARGET) == []


def size(reply) -> int:
    return len(json.dumps(reply, separators=(",", ":")).encode("utf-8"))


def published(session, commands=GENERATE, path="plate.json"):
    session.call("open", {"path": path, "discard_changes": True})
    plan = session.call("plan", {"commands": commands})
    session.call("apply", {"digest": plan["digest"]})


def moved(tmp_path, name, shift):
    """A copy of the plate with every point moved: same model id and revision."""

    made = ag.read_geometry(tmp_path / "plate.json")
    with made.transaction():
        for vertex_id in sorted(made.vertices):
            x, y, z = made.vertex_position(vertex_id)
            made.move_point(vertex_id, x + shift, y, z)
    ag.write_geometry(tmp_path / name, made)
    return made


def test_a_mesh_of_another_geometry_is_refused(session, tmp_path):
    first, second = moved(tmp_path, "one.json", 1.0), moved(tmp_path, "two.json", 10.0)
    assert (first.model_id, first.revision) == (second.model_id, second.revision)
    published(session, path="one.json")
    session.call("write", {"path": "mesh.json"})
    assert refusal(session, "open", {"path": "two.json", "mesh_path": "mesh.json"}) == "MESH_MISMATCH"
    good = session.call("open", {"path": "one.json", "mesh_path": "mesh.json"})
    assert good["mesh_check"]["vertex_nodes"] == 4 and good["mesh_check"]["edge_nodes"] == 16
    assert good["mesh_check"]["face_nodes"] == "not compared"

    # A node inside an edge that is off the edge, the corners still in place.
    data = json.loads((tmp_path / "mesh.json").read_text())
    interior = next(node for node in data["nodes_of_edge"]["1"] if node not in data["node_of_vertex"].values())
    data["nodes"][str(interior)][2] += 0.01
    (tmp_path / "bent.json").write_text(json.dumps(data))
    assert refusal(session, "open", {"path": "one.json", "mesh_path": "bent.json"}) == "MESH_MISMATCH"

    # Face boundaries are compared by position, so the bent node is still seen.
    data["node_of_vertex"], data["nodes_of_edge"] = {}, {}
    (tmp_path / "bare.json").write_text(json.dumps(data))
    assert refusal(session, "open", {"path": "one.json", "mesh_path": "bare.json"}) == "MESH_MISMATCH"

    # Nothing to compare is reported, not passed over.
    data["elements_of_face"] = {}
    (tmp_path / "bare.json").write_text(json.dumps(data))
    bare = session.call("open", {"path": "one.json", "mesh_path": "bare.json"})
    assert bare["mesh_check"]["nothing_compared"] is True


@pytest.mark.parametrize("table, value", [
    ("nodes", [123, 456]), ("nodes", [0, 0, "1"]), ("nodes", [0, 0, True]), ("nodes", [0, 0, float("nan")]),
    ("quads", [1.75, 2, 7, 6]), ("quads", ["1", 2, 7, 6]), ("quads", [1, 2, 7]),
    ("node_of_vertex", 1.75), ("nodes_of_edge", [1.75, 2]), ("elements_of_face", [1.75]),
    ("couplings", {"beam_node": 1.5, "plate_nodes": [1], "weights": [1.0], "eccentricity": [0, 0, 0]}),
])
def test_a_malformed_mesh_is_refused(session, tmp_path, table, value):
    published(session)
    session.call("write", {"path": "mesh.json"})
    data = json.loads((tmp_path / "mesh.json").read_text())
    data[table][next(iter(data[table]), "999")] = value
    (tmp_path / "bad.json").write_text(json.dumps(data))
    assert refusal(session, "open", {"path": "plate.json", "mesh_path": "bad.json"}) == "INVALID_MESH"


def lines(tmp_path, count):
    made = ag.GeometryModel()
    points = made.add_points([(i, 0, 0) for i in range(count + 1)])
    for first, second in zip(points, points[1:]):
        made.add_line(first, second)
    ag.write_geometry(tmp_path / "lines.json", made)


def divide(name, targets):
    return command(name, "set_edge_divisions", targets=targets, divisions=2)


def test_a_truncated_target_is_refused_and_paging_says_more(session, tmp_path):
    lines(tmp_path, 1001)
    session.call("open", {"path": "lines.json"})
    where = {"kind": "edge"}
    every = [{"kind": "edge", "id": i} for i in range(1, 1002)]
    for target in ({"selection": {"where": where}}, {"handles": every},
                   {"selection": {"where": where, "expected_cardinality": [1000, 1000]}}):
        assert refusal(session, "plan", {"commands": [divide("d", target)]}) in (
            "PAYLOAD_TOO_LARGE", "AMBIGUOUS_SELECTION")
        assert refusal(session, "plan", {"commands": [
            command("c", "clear_edge_divisions", targets=target)]}) in ("PAYLOAD_TOO_LARGE", "AMBIGUOUS_SELECTION")
    page = session.call("select", {"where": where, "limit": 2})
    assert (page["more"], page["only_first_listable"]) == (True, 1000)
    # ANYgeometry 0.4.7 as released counts no further than the cap, and the reply says so.
    assert (page["total"], page.get("total_is_at_least", False)) in ((1001, False), (1000, True))


def test_a_later_page_of_a_selection_is_not_a_target(session, tmp_path):
    session.call("open", {"path": "plate.json"})
    geometry = session._owner.geometry  # noqa: SLF001
    first = select_entities(geometry, {
        "protocol_version": 1, "request_id": "t", "model_id": str(geometry.model_id),
        "expected_revision": geometry.revision, "where": {"kind": "edge"}, "page_size": 3})
    target = {"selection": {"where": {"kind": "edge"}, "page_size": 3, "cursor": first.next_cursor}}
    assert refusal(session, "plan", {"commands": [divide("d", target)]}) == "PAYLOAD_TOO_LARGE"


def test_replies_name_the_document_and_the_mesh(session):
    published(session)
    summary = session.call("summary", {})
    identity = (summary["model_id"], summary["revision"])
    digest = summary["mesh"]["mesh_digest"][:12]
    queries = [{"operation": name} for name in ("quality", "diagnostics", "history", "nodes", "elements")]
    queries.append({"operation": "associations", "handle": FACE})
    replies = [summary, session.call("select", {"where": {"kind": "face"}})]
    replies += [session.call("query", item) for item in queries]
    for reply in replies:
        keys = list(reply)
        assert keys.index("model_id") < 2 and keys.index("revision") < 3
        assert (reply["model_id"], reply["revision"]) == identity
    for reply in replies[-3:]:
        assert reply["mesh_digest"] == digest
    assert "short handle" in provider().guide.lower() and len(provider().guide) <= 1500


def test_large_previews_are_bounded_and_evicted_plans_named(session, tmp_path):
    lines(tmp_path, 50)
    session.call("open", {"path": "lines.json"})
    fifty = {"handles": [{"kind": "edge", "id": i} for i in range(1, 51)]}
    big = session.call("plan", {"commands": [divide(f"d{i}" + "x" * 50, fifty) for i in range(64)]})
    assert size(big) <= 60_000
    assert len(big["inputs"]) + big.get("inputs_omitted", 0) == 64 and "evicted_plans" not in big
    refinements = session.call("plan", {"commands": [
        command(f"r{i}", "upsert_refinement", name=f"{i}".rjust(64, "r"), size=m(0.5), center=m([i, 0, 0]))
        for i in range(64)]})
    assert size(refinements) <= 60_000
    session.call("apply", {"digest": refinements["digest"]})
    assert size(session.call("summary", {})) <= 60_000
    plans = [session.call("plan", {"commands": [divide("d", {"handles": [{"kind": "edge", "id": i}]})]})
             for i in range(1, 10)]
    assert plans[-1]["evicted_plans"] == [plans[0]["digest"]]


def test_a_large_structured_option_is_not_echoed(session):
    session.call("open", {"path": "plate.json"})
    plan = session.call("plan", {"commands": [
        command("set", "configure", structural_preparation={"note": "n" * 70_000})]})
    session.call("apply", {"digest": plan["digest"]})
    assert size(plan) <= 60_000 and size(session.call("summary", {})) <= 60_000


def test_structured_options_is_documented_as_the_owner_takes_it(session):
    session.call("open", {"path": "plate.json"})
    text = session.call("reference", {"names": ["configure"]})["commands"]["configure"]["arguments"]
    assert "structured_options: object or null" in text
    for value in (True, False):
        with pytest.raises(Exception, match="mapping"):
            session.call("plan", {"commands": [
                command("set", "configure", target_size=m(0.5), strategy="mapped", structured_options=value),
                command("mesh", "generate")]})


def holed(tmp_path):
    """Two copies of a plate edited apart: one with a hole, same id and revision."""

    ag.write_geometry(tmp_path / "base.json", model())
    for name, hole in (("solid.json", False), ("holed.json", True)):
        made = ag.read_geometry(tmp_path / "base.json")
        if hole:
            ag.punch_hole(made, 1, (1.0, 0.5, 0.0), 0.25)
        else:
            made.add_to_group("plates", [ag.EntityRef("face", 1)])
        ag.write_geometry(tmp_path / name, made)
    return [ag.read_geometry(tmp_path / name) for name in ("solid.json", "holed.json")]


def test_a_mesh_without_the_hole_of_the_geometry_is_refused(session, tmp_path):
    solid, holey = holed(tmp_path)
    assert solid.model_id == holey.model_id
    for name, other in (("solid", "holed"), ("holed", "solid")):
        published(session, commands=[GENERATE[0], GENERATE[1]] if name == "solid" else
                  [command("set", "configure", target_size=m(0.2)), command("mesh", "generate")],
                  path=f"{name}.json")
        session.call("write", {"path": f"{name}-mesh.json"})
        opened = session.call("open", {"path": f"{name}.json", "mesh_path": f"{name}-mesh.json"})
        assert opened["mesh_check"]["face_boundaries"] == 1
        # The revisions differ only where the edit counts do; make them agree.
        data = json.loads((tmp_path / f"{name}-mesh.json").read_text())
        data["geometry_revision"] = ag.read_geometry(tmp_path / f"{other}.json").revision
        (tmp_path / f"{name}-as-other.json").write_text(json.dumps(data))
        assert refusal(session, "open", {
            "path": f"{other}.json", "mesh_path": f"{name}-as-other.json"}) == "MESH_MISMATCH"


def two_plates(made):
    """Two plates that meet on coincident but separate edges and vertices."""

    for corners in (((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), ((1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0))):
        made.add_plate(made.add_points(corners))


def part_shared(made):
    for corners in (((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)),
                    ((1, .25, 0), (2, .25, 0), (2, .75, 0), (1, .75, 0))):
        made.add_plate(made.add_points(corners))


def crossing(made):
    made.add_plate(made.add_points(((0, 0, 0), (2, 0, 0), (2, 1, 0), (0, 1, 0))))
    made.add_plate(made.add_points(((1, -.5, -.5), (1, 1.5, -.5), (1, 1.5, .5), (1, -.5, .5))))


def stiffened(made):
    ag.punch_hole(made, made.add_plate(made.add_points(((0, 0, 0), (4, 0, 0), (4, 1, 0), (0, 1, 0)))),
                  (1, .5, 0), .2)
    ag.punch_hole(made, 1, (3, .5, 0), .2)
    made.add_member([1])
    made.add_member([made.add_line(*made.add_points(((0, .5, 1), (4, .5, 1))))])


def tube(made):
    a, b, c, d = made.add_points(((1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)))
    made.extrude([made.add_arc(a, b, c), made.add_arc(c, d, a)], (0, 0, 1))


@pytest.mark.parametrize("build", [two_plates, part_shared, crossing, stiffened, tube])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_meshes_of_the_mesher_are_opened(session, tmp_path, build, order):
    made = ag.GeometryModel()
    build(made)
    ag.write_geometry(tmp_path / "made.json", made)
    published(session, path="made.json", commands=[
        command("set", "configure", target_size=m(0.3), order=order), command("mesh", "generate")])
    session.call("write", {"path": "mesh.json"})
    checked = session.call("open", {"path": "made.json", "mesh_path": "mesh.json"})["mesh_check"]
    assert checked["face_boundaries"] == len(made.faces) and "faces_not_meshed" not in checked


def test_faces_outside_the_scope_are_named_not_refused(session, tmp_path):
    made = ag.GeometryModel()
    two_plates(made)
    ag.write_geometry(tmp_path / "made.json", made)
    published(session, path="made.json", commands=[
        command("scope", "set_scope", faces={"handles": [{"kind": "face", "id": 2}]}), *GENERATE])
    session.call("write", {"path": "mesh.json"})
    checked = session.call("open", {"path": "made.json", "mesh_path": "mesh.json"})["mesh_check"]
    assert checked["faces_not_meshed"] == {"total": 1, "first": [1]}


@pytest.mark.parametrize("targets", ["selection", "handles"])
def test_a_cut_is_seen_without_the_match_count(session, tmp_path, monkeypatch, targets):
    """ANYgeometry 0.4.7 as released reports a cut result as exactly 1000 matches."""

    from dataclasses import replace

    from anymesher.automation import session as owner

    for name in ("select_entities", "describe_entities"):
        real = getattr(owner, name)

        def released(*args, _real=real, **kwargs):
            result = _real(*args, **kwargs)
            evidence = {key: value for key, value in result.evidence.items() if key != "matched_count"}
            return replace(result, evidence=evidence)

        monkeypatch.setattr(owner, name, released)
    lines(tmp_path, 1001)
    session.call("open", {"path": "lines.json"})
    target = {"selection": {"selection": {"where": {"kind": "edge"}}},
              "handles": {"handles": [{"kind": "edge", "id": i} for i in range(1, 1002)]}}[targets]
    assert refusal(session, "plan", {"commands": [divide("d", target)]}) == "PAYLOAD_TOO_LARGE"
    # Exactly the cap, with repeats, is not a cut.
    every = {"handles": [{"kind": "edge", "id": i} for i in range(1, 1001)] + [{"kind": "edge", "id": 1}]}
    assert session.call("plan", {"commands": [divide("d", every)]})["inputs"]["d"]["total"] == 1000
    exact = {"selection": {"where": {"handles": [
        {"model_id": str(session._owner.geometry.model_id), **item} for item in every["handles"][:-1]]},  # noqa: SLF001
        "page_size": 1000}}
    assert session.call("plan", {"commands": [divide("d", exact)]})["inputs"]["d"]["total"] == 1000


@pytest.mark.parametrize("table, value", [
    ("grid_of_face", [[1.75, 2], [3, 4]]), ("block_grids_of_face", [[[1, 2], [3, 4.5]]]),
    ("grid_of_face", [["1", 2], [3, 4]]), ("declared_plate_junction_edges", [[1.75, 2]]),
])
def test_fractional_ids_in_grids_and_junctions_are_refused(session, tmp_path, table, value):
    published(session)
    session.call("write", {"path": "mesh.json"})
    data = json.loads((tmp_path / "mesh.json").read_text())
    if table.startswith("declared"):
        data[table] = value
    else:
        data[table] = {"1": value}
    (tmp_path / "bad.json").write_text(json.dumps(data))
    assert refusal(session, "open", {"path": "plate.json", "mesh_path": "bad.json"}) == "INVALID_MESH"


def test_large_finite_coordinates_are_read():
    from anymesher.serialize import mesh_from_dict

    made = mesh_from_dict({"format": "anymesher.mesh", "version": 3, "nodes": {"1": [1e308, 1e308, 0]}})
    assert made.nodes[1][0] == 1e308


# -- the mesh file names its geometry exactly -----------------------------------
def edited_apart(tmp_path, first, second, build=lambda made: None):
    """Two copies of one document with different edits: same model id and revision."""

    base = ag.GeometryModel()
    build(base)
    ag.write_geometry(tmp_path / "base.json", base)
    for name, edit in (("one", first), ("two", second)):
        made = ag.read_geometry(tmp_path / "base.json")
        edit(made)
        ag.write_geometry(tmp_path / f"{name}.json", made)
    one, two = (ag.read_geometry(tmp_path / f"{name}.json") for name in ("one", "two"))
    assert (one.model_id, one.revision) == (two.model_id, two.revision)


def members_in_order(*order):
    def edit(made):
        for edge in order:
            made.add_member([edge])
    return edit


def two_lines(made):
    for y in (0, 2):
        made.add_line(*made.add_points(((0, y, 0), (2, y, 0))))


def without_stamp(tmp_path, name="mesh.json"):
    data = json.loads((tmp_path / name).read_text())
    assert len(data.pop("geometry_sha256")) == 64
    (tmp_path / "plain.json").write_text(json.dumps(data))


def test_a_mesh_with_swapped_members_is_refused(session, tmp_path):
    edited_apart(tmp_path, members_in_order(1, 2), members_in_order(2, 1), two_lines)
    published(session, path="one.json")
    session.call("write", {"path": "mesh.json"})
    assert session.call("open", {"path": "one.json", "mesh_path": "mesh.json"})["geometry_match"] == "exact"
    assert refusal(session, "open", {"path": "two.json", "mesh_path": "mesh.json"}) == "MESH_MISMATCH"
    assert refusal(session, "open", {"path": "two.json", "mesh_path": "mesh.json", "accept_unverified": True}) == "MESH_MISMATCH"
    without_stamp(tmp_path)
    assert refusal(session, "open", {"path": "two.json", "mesh_path": "plain.json"}) == "UNVERIFIED_MESH"


def test_an_unverified_mesh_says_so_until_a_new_one_is_made(session, tmp_path):
    published(session)
    session.call("write", {"path": "mesh.json"})
    without_stamp(tmp_path)
    ask = {"path": "plate.json", "mesh_path": "plain.json"}
    assert refusal(session, "open", ask) == "UNVERIFIED_MESH"
    assert session.call("open", {**ask, "accept_unverified": True})["geometry_match"] == "unverified"
    assert session.call("summary", {})["geometry_match"] == "unverified"
    for query in ({"operation": "associations", "handle": FACE}, {"operation": "nodes"}, {"operation": "elements"},
                  {"operation": "quality"}, {"operation": "diagnostics"}, {"operation": "history"}):
        assert session.call("query", query)["geometry_match"] == "unverified"
    # A change of the settings only leaves the opened mesh.
    plan = session.call("plan", {"commands": [command("set", "configure", target_size=m(0.4))]})
    assert plan["geometry_match"] == "unverified"
    assert session.call("apply", {"digest": plan["digest"]})["geometry_match"] == "unverified"
    # Writing it again must not make it look verified.
    assert session.call("write", {"path": "again.json"})["geometry_match"] == "unverified"
    assert "geometry_sha256" not in json.loads((tmp_path / "again.json").read_text())
    plan = session.call("plan", {"commands": [
        command("set", "configure", target_size=m(0.25), strategy="mapped"), command("mesh", "generate")]})
    assert "geometry_match" not in plan and "geometry_match" not in session.call("apply", {"digest": plan["digest"]})
    assert session.call("summary", {})["geometry_match"] == "exact"
    assert "geometry_match" not in session.call("write", {"path": "new.json"})
    assert session.call("open", {"path": "plate.json", "mesh_path": "new.json"})["geometry_match"] == "exact"
    assert "geometry_match" not in session.call("query", {"operation": "nodes"})


def test_a_mesh_of_an_earlier_revision_is_refused(session, tmp_path):
    published(session)
    session.call("write", {"path": "mesh.json"})
    made = ag.read_geometry(tmp_path / "plate.json")
    made.add_to_group("plates", [ag.EntityRef("face", 1)])
    ag.write_geometry(tmp_path / "later.json", made)
    for accept in (False, True):
        assert refusal(session, "open", {"path": "later.json", "mesh_path": "mesh.json",
                                         "accept_unverified": accept}) == "STALE_GEOMETRY"


def test_a_geometry_that_is_only_saved_again_still_matches(session, tmp_path):
    made = ag.GeometryModel()
    stiffened(made)
    ag.write_geometry(tmp_path / "made.json", made)
    published(session, path="made.json", commands=[
        command("set", "configure", target_size=m(0.3)), command("mesh", "generate")])
    session.call("write", {"path": "mesh.json"})
    ag.write_geometry(tmp_path / "again.json", ag.read_geometry(tmp_path / "made.json"))
    assert session.call("open", {"path": "again.json", "mesh_path": "mesh.json"})["geometry_match"] == "exact"


def test_every_table_of_the_file_is_checked_and_nothing_else():
    """The checked names are the objects that a mesh file has, less the two free-form ones."""

    written = {name for name, value in mesh_to_dict(Mesh()).items() if isinstance(value, dict)}
    assert written - {"structural_preparation", "hybrid_diagnostics"} == set(_ID_TABLES)


@pytest.mark.parametrize("table", sorted(_ID_TABLES))
def test_two_spellings_of_one_id_are_refused(session, tmp_path, table):
    published(session)
    session.call("write", {"path": "mesh.json"})
    data = json.loads((tmp_path / "mesh.json").read_text())
    rows = data[table] or {"1": {"couplings": {"beam_node": 1, "plate_nodes": [2], "weights": [1.0], "eccentricity": [0, 0, 0]},
                                 "beams": [1, 2], "tris": [1, 2, 3], "activity": 1.0, "thickness_of_face": 0.01,
                                 "grid_of_face": [[1, 2]], "block_grids_of_face": [[[1, 2]]]}.get(table, [1])}
    key = next(iter(rows))
    data[table] = {**rows, "0" + key: rows[key]}
    with pytest.raises(ValueError, match=f"{table} names one id twice"):
        mesh_from_dict(data)


@pytest.mark.parametrize("extra", [{"metadata": {"source": "editor"}}, {"metadata": {"1": "a", "01": "b"}}, {"note": "x"}])
def test_what_another_program_adds_to_a_mesh_file_is_left_alone(session, tmp_path, extra):
    published(session)
    session.call("write", {"path": "mesh.json"})
    data = json.loads((tmp_path / "mesh.json").read_text())
    (tmp_path / "more.json").write_text(json.dumps({**data, **extra}))
    assert mesh_to_dict(load_mesh(tmp_path / "more.json")) == mesh_to_dict(mesh_from_dict(data))
    assert session.call("open", {"path": "plate.json", "mesh_path": "more.json"})["geometry_match"] == "exact"
