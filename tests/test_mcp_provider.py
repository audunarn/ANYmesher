"""The ``mesh`` provider of the ``anymcp`` contract."""

from __future__ import annotations

from pathlib import Path

import pytest

import anygeometry as ag
from anygeometry.automation import select_entities

from anymesher.automation import describe_capabilities
from anymesher.mcp_provider import provider
from anymesher.serialize import load_mesh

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
    pytest.importorskip("anymcp")
    from anymcp.check import check_target

    assert check_target("mesh", TARGET) == []
