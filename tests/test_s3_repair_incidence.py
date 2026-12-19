"""A repair sweep may reuse only the exact unchanged shell connectivity."""
import pytest

from anymesher import s3_repair
from test_s3_repair import OWNER, _flippable_patch, _signature, _sliver_patch


def test_changed_diagonal_and_new_quad_invalidate_incidence():
    mesh = _flippable_patch()
    table = s3_repair._RepairIncidence(mesh)
    assert table.current(mesh) is table.rows
    mesh.tris[10] = (1, 2, 4)
    assert table.current(mesh)[2, 4] == [("tri", 10)]
    mesh.quads[5] = (2, 4, 3, 1)
    assert table.current(mesh)[2, 4] == [("quad", 5), ("tri", 10)]


def test_mutable_connectivity_never_reuses_a_stale_edge():
    mesh = _flippable_patch()
    mesh.tris[10] = list(mesh.tris[10])
    table = s3_repair._RepairIncidence(mesh)
    mesh.tris[10][-1] = 4
    assert table.current(mesh)[2, 4] == [("tri", 10)]


@pytest.mark.parametrize("fixture", [_flippable_patch, lambda: _sliver_patch(20.),
                                      lambda: _sliver_patch(10.)])
def test_production_attempts_and_admission_match_full_rescans(monkeypatch, fixture):
    mesh = fixture()
    before = _signature(mesh)
    reused = []
    original = s3_repair._RepairIncidence.current

    def observe(self, current):
        result = original(self, current)
        reused.append(result is self.rows)
        return result

    def run():
        try:
            made = s3_repair.repair_s3_admission(
                mesh, element_owner_normals={k: OWNER for k in mesh.tris})
        except s3_repair.S3RepairError as exc:
            return "refused", exc.admission, exc.attempts
        return _signature(made.mesh), made.admission, made.target_admission, made.attempts

    monkeypatch.setattr(s3_repair._RepairIncidence, "current", observe)
    result = run()
    assert any(reused)
    monkeypatch.setattr(s3_repair._RepairIncidence, "current",
                        lambda _, current: s3_repair._shell_incidence(current))
    assert result == run()
    assert _signature(mesh) == before


def test_row_replaced_while_reading_initial_connectivity_is_rechecked():
    mesh = _flippable_patch()

    class ReplacingRow(tuple):
        def __getitem__(self, key):
            mesh.tris[10] = (1, 2, 4)
            return super().__getitem__(key)

    mesh.tris[10] = ReplacingRow(mesh.tris[10])
    table = s3_repair._RepairIncidence(mesh)
    assert (2, 4) not in table.rows
    assert table.current(mesh)[2, 4] == [("tri", 10)]


def test_mesh_class_access_hook_keeps_original_read_order(monkeypatch):
    mesh = _flippable_patch()
    table = s3_repair._RepairIncidence(mesh)
    seen = []

    def observe(self, name):
        if name in ("quads", "tris"):
            seen.append(name)
        return object.__getattribute__(self, name)

    monkeypatch.setattr(type(mesh), "__getattribute__", observe)
    assert table.current(mesh) is not table.rows
    assert seen == ["quads", "tris"]
    seen.clear()
    again = s3_repair._RepairIncidence(mesh)
    assert seen == ["quads", "tris"]
    assert again.current(mesh) is not again.rows


def test_geometry_bound_rejections_reuse_one_map_across_bisections(monkeypatch):
    mesh = _sliver_patch(20.)
    for i, edge in enumerate(((1, 2), (2, 3), (1, 3), (3, 4), (4, 1)), 1):
        mesh.nodes_of_edge[i] = list(edge)
    builds, checks = [], []
    make = s3_repair._shell_incidence
    current = s3_repair._RepairIncidence.current

    def build(mesh):
        rows = make(mesh)
        builds.append(rows)
        return rows

    def observe(self, mesh):
        rows = current(self, mesh)
        assert rows is self.rows
        checks.append(rows)
        return rows

    monkeypatch.setattr(s3_repair, "_shell_incidence", build)
    monkeypatch.setattr(s3_repair._RepairIncidence, "current", observe)
    result = s3_repair.repair_s3_admission(
        mesh, element_owner_normals={key: OWNER for key in mesh.tris})
    assert result.refinement_attempts >= 3
    assert result.refinement_splits == 0 and _signature(mesh) == _signature(result.mesh)
    assert len(builds) == 2  # One flip sweep, then one bisection sweep.
    assert len(checks) == result.refinement_attempts
    assert all(rows is builds[1] for rows in checks)


def test_accepted_flip_restarts_from_new_connectivity(monkeypatch):
    mesh = _flippable_patch()
    for node, point in list(mesh.nodes.items()):
        mesh.nodes[node+4] = point + (3., 0., 0.)
    mesh.tris.update({30: (5, 6, 7), 40: (5, 7, 8)})
    maps = []
    build = s3_repair._shell_incidence

    def capture(current):
        made = build(current)
        maps.append(made)
        return made

    monkeypatch.setattr(s3_repair, "_shell_incidence", capture)
    result = s3_repair.repair_s3_admission(
        mesh, element_owner_normals={key: OWNER for key in mesh.tris})
    assert result.edge_flips == 2
    assert len(maps) == 2
    assert (1, 3) in maps[0] and (2, 4) not in maps[0]
    assert (2, 4) in maps[1] and (1, 3) not in maps[1]
