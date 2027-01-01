"""Stresses in a plate joint meshed by anymesher.plate_joint, through the public entries of ANYgeometry, ANYmesher and ANYsolid."""
import json
from pathlib import Path

import numpy as np
import pytest

anysolid = pytest.importorskip("anysolid", reason="read-only ANYsolid consumer lane")
pytest.importorskip("anysolid.sampling", reason="needs an ANYsolid with stress_at_points")
pytest.importorskip("anygeometry.joined_plates", reason="needs an ANYgeometry with join_plates")
from scipy.sparse.linalg import splu

from anygeometry.joined_plates import JoinBox, join_plates
from anysolid.sampling import stress_at_points
from anymesher import mesh_plate_joint

from test_plate_joint import H, t_joint

REFERENCE = json.loads((Path(__file__).parent / "plate_joint_reference.json").read_text())
E, NU = REFERENCE["elastic_modulus"], REFERENCE["poisson_ratio"]
MU, LAM = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))


def prepared(mesh):
    return anysolid.prepare(anysolid.SolidMesh.snapshot(mesh), dict(elastic_modulus=E, poisson_ratio=NU), order=2)


def stress_at(solid, moved, points):
    return stress_at_points(solid, moved, np.asarray(points))


def interpolate(solid, displacement):
    values = displacement(solid.coefficient_coordinates)
    return values[np.arange(solid.ndof), solid.coefficient_components]


@pytest.mark.parametrize("divisions", [1, 3])
def test_constant_stress_is_exact_everywhere(divisions):
    mesh = mesh_plate_joint(join_plates(t_joint(), JoinBox((0, 0, 0), (0.02, H, H))), toe_divisions=divisions, stations=(0.0, 0.006))
    solid = prepared(mesh)
    applied = 1e8 * np.array([[1.0, 0.3, -0.2], [0.3, -0.5, 0.4], [-0.2, 0.4, 0.8]])
    strain = (applied - NU / (1 + NU) * np.trace(applied) * np.eye(3)) / (2 * MU)
    moved = interpolate(solid, lambda x: x @ strain)
    size = np.linalg.norm(applied)
    assert np.abs(solid.recover(moved).stress - applied).max() <= 1e-10 * size
    points = [r["point"] for r in mesh.provenance["reading_points"]]
    assert len(points) == 16 and np.abs(stress_at(solid, moved, points).stress - applied).max() <= 1e-10 * size
    # The forces inside the body are in balance: the load is on the outer surfaces alone, and is the stress times the normal.
    load = sum(solid.traction(f"cut:{plate}:{side}", applied @ np.array(n, float)) for plate, side, n in (
        ("flange", "xm", (-1, 0, 0)), ("web", "xm", (-1, 0, 0)), ("flange", "xp", (1, 0, 0)), ("web", "xp", (1, 0, 0)),
        ("flange", "ym", (0, -1, 0)), ("flange", "yp", (0, 1, 0)), ("web", "zp", (0, 0, 1))))
    load = load + sum(solid.traction(name, applied @ np.array(n, float)) for name, n in (
        ("flange:top", (0, 0, 1)), ("flange:bottom", (0, 0, -1)), ("web:top", (0, 1, 0)), ("web:bottom", (0, -1, 0))))
    force = solid.assemble_linear() @ moved
    assert np.linalg.norm(force - load) <= 1e-9 * np.linalg.norm(load)


@pytest.mark.parametrize("divisions", [1, 3])
def test_a_bent_strip_gives_the_stress_by_hand_at_the_reading_depth(divisions):
    t, curvature = 0.010, 0.02
    mesh = mesh_plate_joint(join_plates(t_joint(tf=t)[:1], JoinBox((0, 0, 0), (0.02, H, H))), toe_divisions=divisions, largest_size=0.010)
    solid = prepared(mesh)
    # Bending about the x axis of a free strip: the exact displacement is quadratic.
    moved = interpolate(solid, lambda p: curvature * np.column_stack([
        NU * p[:, 0] * p[:, 2], -p[:, 1] * p[:, 2], (p[:, 1] ** 2 + NU * (p[:, 2] ** 2 - p[:, 0] ** 2)) / 2]))
    at_surface = E * curvature * t / 2                                # 6 M / (b t^2)
    for depth in (1e-5, 0.0):
        points = [(x, y, side * (t / 2 - depth)) for x in (-0.0113, 0.0021) for y in (-0.0417, 0.0009, 0.0333) for side in (1, -1)]
        found = stress_at(solid, moved, points).stress
        wanted = np.zeros_like(found)
        wanted[:, 1, 1] = [-np.sign(p[2]) * at_surface * (1 - 2 * depth / t) for p in points]
        assert np.abs(found - wanted).max() <= 1e-6 * at_surface


def pulled(divisions, length):
    """The T held at both ends of the flange and pulled at the top of the web, in plane strain: reading points with their error."""
    mesh = mesh_plate_joint(join_plates(t_joint(), JoinBox((0, 0, 0), (length, H, H))), toe_divisions=divisions, stations=(0.0,))
    solid = prepared(mesh)
    held = [solid.boundary_dofs(f"cut:{plate}:{side}", (0,)) for plate in ("flange", "web") for side in ("xm", "xp")]
    held += [solid.boundary_dofs(f"cut:flange:{side}", (1, 2)) for side in ("ym", "yp")]
    free = np.setdiff1d(np.arange(solid.ndof), np.concatenate(held))
    load = solid.traction("cut:web:zp", (0, 0, REFERENCE["traction"]))
    moved = np.zeros(solid.ndof)
    moved[free] = splu(solid.assemble_linear().tocsc()[free][:, free], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                       options=dict(SymmetricMode=True)).solve(load[free])
    rows = mesh.provenance["reading_points"]
    found = stress_at(solid, moved, [r["point"] for r in rows]).stress
    wanted = REFERENCE["cases"]["t"]
    error = {"flange": [], "web": []}
    for row, stress in zip(rows, found):
        along = {"flange": 1, "web": 2}[row["plate"]]
        error[row["plate"]].append(stress[along, along] - wanted[row["plate"]][REFERENCE["read_at"].index(row["thicknesses"])])
    return error, wanted, load @ moved / (2 * length) / wanted["work"]


@pytest.mark.parametrize("divisions, length, allowed, work", [(1, 0.03, 0.05, 0.05), (3, 0.01, 0.02, 0.015)])
def test_a_pulled_t_against_an_independent_calculation(divisions, length, allowed, work):
    """The reference was written down first (tools/plate_joint_reference.py); its own error is below 0.05 %.

    The flange bends and its toe governs: 989 and 755 MPa. Beside the toe the web carries little, 12 MPa at half a thickness, and is no measure
    of its own error there; its error is held against the largest stress of the joint."""
    assert REFERENCE["cases"]["t"]["changes"][-1] < 0.002
    error, wanted, ratio = pulled(divisions, length)
    flange = np.reshape(error["flange"], (-1, 2)) / wanted["flange"]
    assert len(flange) == 2 and np.abs(flange).max() <= allowed
    assert np.abs(error["web"]).max() <= (0.15 if divisions == 1 else 0.035) * max(wanted["flange"])
    assert 1 - work <= ratio <= 1                                     # too stiff, never too soft


def test_a_point_on_a_border_gets_the_stress_of_the_named_element():
    mesh = mesh_plate_joint(join_plates(t_joint(), JoinBox((0, 0, 0), (0.02, H, H))), toe_divisions=1)
    solid = prepared(mesh)
    moved = 1e-6 * np.random.default_rng(1).standard_normal(solid.ndof)   # rough, so that neighbours have different stress
    at = {}
    for row, cell in enumerate(mesh.cells):
        for k in range(4):
            at.setdefault(tuple(sorted(np.delete(cell, k))), []).append(row)
    borders = [(face, rows) for face, rows in at.items() if len(rows) == 2][::9]
    points = np.array([mesh.coordinates[list(face)].mean(axis=0) for face, _ in borders])
    found, differ = stress_at(solid, moved, points), 0
    for (face, rows), point, stress, name in zip(borders, points, found.stress, found.cell_ids):
        sides = {}
        for row in rows:                                              # the stress is linear in a cell: two points inside give its value on the border
            middle = mesh.coordinates[mesh.cells[row]].mean(axis=0)
            near = stress_at(solid, moved, [point + 0.25 * (middle - point), point + 0.5 * (middle - point)])
            assert set(near.cell_ids.tolist()) == {int(mesh.cell_ids[row])}
            sides[int(mesh.cell_ids[row])] = 2 * near.stress[0] - near.stress[1]
        one, two = sides.values()
        differ += np.abs(one - two).max() > 1e-3 * np.abs(one).max()
        np.testing.assert_allclose(stress, sides[int(name)], atol=1e-8 * np.abs(one).max())
    assert differ > 0.9 * len(borders) > 9                            # at nearly all of them the two sides have different stress
