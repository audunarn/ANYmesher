"""Short comparisons detect invalid controls before committing to a sweep."""

import importlib
import json
from pathlib import Path
import sys

import pytest


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "benchmarks"))
    return importlib.import_module("mesher_hotspots")


def test_warmup_mismatch_stops_before_repeats_or_next_case(probe, monkeypatch, tmp_path):
    called = []

    def operation():
        called.append("measured")
        return len(called)

    monkeypatch.setattr(probe, "CASES", {
        "one": lambda: (operation, lambda _: [1]),
        "two": lambda: (operation, lambda _: [2]),
        "three": lambda: pytest.fail("continued after mismatch"),
    })
    before = tmp_path / "before.jsonl"
    after = tmp_path / "after.jsonl"
    rows = [{"case": name, "digest": probe._result_digest([1]), "result": [1]}
            for name in probe.CASES]
    before.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["probe", "--reference", str(before), "--output", str(after)])
    with pytest.raises(ValueError, match="two differs from reference at warmup"):
        probe.main()
    assert len(called) == 1 + 7 + 1
    saved = json.loads(after.read_text(encoding="utf-8"))
    assert saved["case"] == "one" and len(saved["seconds"]) == 7


@pytest.mark.parametrize("problem", ["missing", "duplicate", "inconsistent"])
def test_bad_reference_prevents_all_measurements(probe, monkeypatch, tmp_path, problem):
    before = tmp_path / "before.jsonl"
    after = tmp_path / "after.jsonl"
    row = {"case": "one", "digest": probe._result_digest(1), "result": 1}
    if problem == "inconsistent":
        row["result"] = 2
    before.write_text((json.dumps(row) + "\n") * (2 if problem == "duplicate" else 1),
                      encoding="utf-8")
    monkeypatch.setattr(probe, "CASES", {"one": lambda: pytest.fail("started"),
                                          "two": lambda: pytest.fail("started")})
    monkeypatch.setattr(sys, "argv", ["probe", "--reference", str(before), "--output", str(after)])
    with pytest.raises(ValueError, match=problem):
        probe.main()
    assert not after.exists()
