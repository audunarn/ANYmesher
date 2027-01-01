"""Repeatable solid mesh for joints of flat plates (anymesher.plate_joint), slice 1: the square T."""
from collections import Counter
from dataclasses import replace
import hashlib
import itertools
import json
import os
import subprocess
import sys
from types import SimpleNamespace
import uuid

import numpy as np
import pytest

joined = pytest.importorskip("anygeometry.joined_plates", reason="needs an ANYgeometry with join_plates")
from anygeometry.joined_plates import JoinBox, ThickPlate, join_plates

from anygeometry.identity import EntityHandle

from anymesher import InvalidVolumeMesh, JointSurface, PlateJointRefused, UnsupportedVolumeGeometry, VolumeMesh, VolumeMeshingCancelled, \
    generate_structured_box_mesh, mesh_plate_joint, validate_plate_joint_mesh, validate_volume_mesh
from anymesher import _volume_validation as checks
from anymesher import plate_joint as joint_code

H = 0.1
CUBE = JoinBox((0, 0, 0), (H, H, H))
SLIM = JoinBox((0, 0, 0), (0.02, H, H))
ROTATIONS = [np.array(m) for m in (
    [[s[i] * (p[i] == j) for j in range(3)] for i in range(3)]
    for p in itertools.permutations(range(3)) for s in itertools.product((1, -1), repeat=3)) if round(np.linalg.det(np.array(m))) == 1]


def rect(*corners):
    return np.array(corners, dtype=float)


def t_joint(tf=0.010, tw=0.008, size=1.0, at=0.0, angle=90.0):
    c, s = (0.0, 1.0) if angle == 90 else (np.cos(np.radians(angle)), np.sin(np.radians(angle)))
    up = np.array([0, c * size, s * size])
    web = rect((-size, at, 0), (size, at, 0), (size, at, 0), (-size, at, 0))
    web[2:] += up
    return [ThickPlate("flange", "f", rect((-size, -size, 0), (size, -size, 0), (size, size, 0), (-size, size, 0)), tf),
            ThickPlate("web", "w", web, tw)]


def refused(plates, box=SLIM, **options):
    with pytest.raises(PlateJointRefused) as error:
        mesh_plate_joint(join_plates(plates, box), **options)
    return error.value.code


def facet_areas(mesh, name):
    rows = np.isin(mesh.boundary_ids, mesh.boundary_groups[name])
    p = mesh.coordinates[mesh.boundary_facets[rows]]
    return np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) / 2


def volumes(mesh):
    p = mesh.coordinates[mesh.cells]
    return np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]) / 6


@pytest.fixture(scope="module")
def whole():
    body = join_plates(t_joint(), CUBE)
    return body, mesh_plate_joint(body, stations=(0.0, 0.03))


def test_every_named_surface_has_the_area_by_hand(whole):
    body, mesh = whole
    by_hand = {"bottom:flange": 0.0400, "top:flange": 0.0384, "top:web": 0.0190, "bottom:web": 0.0190,
               "cut:flange:xm": 0.0020, "cut:flange:xp": 0.0020, "cut:web:xm": 0.00076, "cut:web:xp": 0.00076,
               "cut:flange:ym": 0.0020, "cut:flange:yp": 0.0020, "cut:web:zp": 0.0016}
    assert set(mesh.boundary_groups) == {*by_hand, "plate:flange", "plate:web"}
    for name, area in by_hand.items():
        assert facet_areas(mesh, name).sum() == pytest.approx(area, rel=1e-12)
    volume = volumes(mesh)
    assert volume.min() > 0 and volume.sum() == pytest.approx(0.000552, rel=1e-12)
    of = {name: volume[np.isin(mesh.cell_ids, ids)].sum() for name, ids in mesh.cell_groups.items()}
    assert of == pytest.approx({"plate:flange": 0.0004, "plate:web": 0.000152}, rel=1e-12)
    assert sum(map(len, mesh.cell_groups.values())) == len(mesh.cells)
    bounds = body.volume
    assert bounds[0] * (1 - 1e-12) <= volume.sum() <= bounds[1] * (1 + 1e-12)


def test_neighbours_meet_corner_to_corner(whole):
    _, mesh = whole
    facets = Counter(tuple(sorted(f)) for cell in mesh.cells.tolist() for f in itertools.combinations(cell, 3))
    outer = {tuple(sorted(f)) for f in mesh.boundary_facets.tolist()}
    assert set(facets.values()) == {1, 2} and {f for f, n in facets.items() if n == 1} == outer
    # A hanging node would leave triangles on no surface of the body: each lies on one plane of its owner.
    p = mesh.coordinates[mesh.boundary_facets]
    at = {"xm": (0, -H), "xp": (0, H), "ym": (1, -H), "yp": (1, H), "zp": (2, H)}
    for row, key in zip(p, mesh.boundary_ids.tolist()):
        owner = mesh.face_owners[key]
        if owner.kind == "cut":
            axis, value = at[owner.side]
        elif owner.plate == "flange":
            axis, value = 2, 0.005 if owner.kind == "top" else -0.005
        else:
            axis, value = 1, 0.004 if owner.kind == "top" else -0.004
        assert np.abs(row[:, axis] - value).max() <= 1e-15


@pytest.mark.parametrize("divisions", [1, 3, 5])
def test_the_angles_are_at_least_fifteen_degrees(divisions):
    mesh = mesh_plate_joint(join_plates(t_joint(), SLIM), toe_divisions=divisions)
    p = mesh.coordinates[mesh.cells]
    least = 180.0
    for a, b in itertools.combinations(range(4), 2):
        c, d = (k for k in range(4) if k not in (a, b))
        along = p[:, b] - p[:, a]                                     # the angle round the edge a b
        u, v = np.cross(along, p[:, c] - p[:, a]), np.cross(along, p[:, d] - p[:, a])
        least = min(least, np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v), axis=1), np.einsum("ij,ij->i", u, v))).min())
    assert least >= 15.0 and mesh.provenance["least_angle"] == pytest.approx(least, abs=1e-9)


@pytest.mark.parametrize("divisions", [1, 3, 5])
def test_the_rows_at_the_toe_hold_the_reading_points_in_the_middle(divisions):
    mesh = mesh_plate_joint(join_plates(t_joint(), SLIM), toe_divisions=divisions, stations=(0.0,))
    y, z = (np.unique(mesh.coordinates[:, k]) for k in (1, 2))
    for lines, toe, size, t in ((y, 0.004, 0.010 / divisions, 0.010), (z, 0.005, 0.008 / divisions, 0.008)):
        for share in (0.5, 1.5):
            k = np.searchsorted(lines, toe + share * t)
            assert lines[k] - lines[k - 1] == pytest.approx(size, rel=1e-9)
            assert (lines[k] + lines[k - 1]) / 2 == pytest.approx(toe + share * t, rel=1e-9)


@pytest.mark.parametrize("divisions", [1, 3, 5])
def test_reading_points_are_clear_of_the_borders_between_elements(divisions):
    body = join_plates(t_joint(), SLIM)
    for station in (0.0, 0.0071, -0.013):
        mesh = mesh_plate_joint(body, toe_divisions=divisions, stations=(station,))
        rows = mesh.provenance["reading_points"]
        assert sorted((r["plate"], r["thicknesses"]) for r in rows) == sorted(
            [(p, s) for p in ("flange", "web") for s in (0.5, 1.5)] * 2)
        sides = set()
        p = mesh.coordinates[mesh.cells]
        for r in rows:
            point, t = np.array(r["point"]), {"flange": 0.010, "web": 0.008}[r["plate"]]
            along, across = (1, 2) if r["plate"] == "flange" else (2, 1)
            assert point[0] == station and r["inside"]
            toe, surface = {"flange": (0.004, 0.005), "web": (0.005, 0.004)}[r["plate"]]
            assert abs(point[along]) == pytest.approx(toe + r["thicknesses"] * t, rel=1e-12)
            assert abs(point[across]) == pytest.approx(surface - 1e-5, rel=1e-12)
            sides.add((r["plate"], point[1] > 0))
            # Distance to every element border near it, except the free surface 10 micrometres away: found here without the mesher's help.
            weights = np.linalg.solve(np.concatenate([p.transpose(0, 2, 1), np.ones((len(p), 1, 4))], axis=1),
                                      np.broadcast_to(np.append(point, 1.0)[:, None], (len(p), 4, 1)))[:, :, 0]
            cell, = np.flatnonzero(weights.min(axis=1) > 0)
            heights = []
            for k in range(4):
                a, b, c = p[cell][[m for m in range(4) if m != k]]
                normal = np.cross(b - a, c - a)
                off = abs((point - a) @ normal) / np.linalg.norm(normal)
                if off > 1.1e-5 or abs(normal[across]) < 0.999 * np.linalg.norm(normal):
                    heights.append(off)
            assert min(heights) / (t / divisions) == pytest.approx(r["clearance"], rel=1e-6) and r["clearance"] >= 0.1
        assert len(sides) == 4


def test_a_station_at_or_beyond_the_end_of_the_joint_is_reported_outside():
    plates = t_joint()
    for plate in plates:
        plate.outline[:, 0] = np.clip(plate.outline[:, 0], -0.05, 0.05)
    plates = [ThickPlate(p.key, p.group, np.clip(p.outline, [-0.05, -1, -1], [0.05, 1, 1]), p.thickness) for p in plates]
    mesh = mesh_plate_joint(join_plates(plates, CUBE), stations=(0.05, 0.0, 0.07))
    inside = {r["station"]: r["inside"] for r in mesh.provenance["reading_points"]}
    assert inside == {0.05: False, 0.0: True, 0.07: False}
    assert all(r["clearance"] is None for r in mesh.provenance["reading_points"] if not r["inside"])


SCRIPT = """
import json, sys
sys.path[:0] = json.loads(sys.argv[1])
import numpy as np
from test_plate_joint import CUBE, t_joint
from anygeometry.joined_plates import join_plates
from anymesher import mesh_plate_joint
mesh = mesh_plate_joint(join_plates(t_joint()[::int(sys.argv[2])], CUBE), stations=(0.0, 0.03))
print(json.dumps(dict(mesh.provenance["fingerprints"])))
"""


def test_two_fresh_processes_give_the_same_mesh_bit_for_bit(whole):
    _, mesh = whole
    runs = []
    for seed, threads, order in (("1", "1", "1"), ("2", "4", "-1")):
        environment = {**os.environ, "PYTHONHASHSEED": seed, **{f"{name}_NUM_THREADS": threads for name in ("OMP", "OPENBLAS", "MKL")}}
        runs.append(subprocess.Popen([sys.executable, "-c", SCRIPT, json.dumps(sys.path), order], env=environment, text=True,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE))
    for run in runs:
        out, error = run.communicate(timeout=120)
        assert run.returncode == 0, error
        assert json.loads(out.splitlines()[-1]) == dict(mesh.provenance["fingerprints"])


def test_the_way_the_plates_are_given_does_not_matter():
    wanted = mesh_plate_joint(join_plates(t_joint(), SLIM), stations=(0.005,))
    for turn, way, order in itertools.product(range(4), (1, -1), (1, -1)):
        plates = [ThickPlate(p.key, p.group, np.roll(p.outline, turn, axis=0)[::way], p.thickness) for p in t_joint()][::order]
        mesh = mesh_plate_joint(join_plates(plates, SLIM), stations=(0.005,))
        assert mesh.provenance["fingerprints"] == wanted.provenance["fingerprints"]
        assert mesh.coordinates.tobytes() == wanted.coordinates.tobytes() and mesh.cells.tobytes() == wanted.cells.tobytes()


@pytest.mark.parametrize("number", range(24))
@pytest.mark.parametrize("shift", [(0.0, 0.0, 0.0), (71.3, -2.9, 0.011)])
def test_a_moved_and_turned_joint_has_the_same_mesh(number, shift):
    turn, shift = ROTATIONS[number], np.array(shift)
    wanted = mesh_plate_joint(join_plates(t_joint(at=0.012), SLIM), stations=(0.004, -0.011))
    plates = [ThickPlate(p.key, p.group, p.outline @ turn.T + shift, p.thickness) for p in t_joint(at=0.012)]
    box = JoinBox(tuple(shift), tuple(np.abs(turn @ np.array(SLIM.half_sizes))))
    along = turn @ np.array([1, 0, 0])
    stations = [float(shift @ np.abs(along) + along.sum() * s) for s in (0.004, -0.011)]
    mesh = mesh_plate_joint(join_plates(plates, box), stations=stations)
    np.testing.assert_array_equal(mesh.cells, wanted.cells)
    np.testing.assert_array_equal(mesh.boundary_facets, wanted.boundary_facets)
    assert np.abs(mesh.coordinates - (wanted.coordinates @ turn.T + shift)).max() <= 1e-12 * 0.2
    for name in ("plate:flange", "plate:web"):
        np.testing.assert_array_equal(mesh.cell_groups[name], wanted.cell_groups[name])
    sides = ("xm", "xp", "ym", "yp", "zm", "zp")
    # Which face of a plate is called top depends on the global axes; the face itself must be the same one.
    flipped = {k: (turn @ normal).sum() < 0 for k, normal in (("flange", [0, 0, 1]), ("web", [0, 1, 0]))}
    for key, owner in wanted.face_owners.items():
        side, kind = owner.side, owner.kind
        if side is not None:
            out = turn @ np.eye(3)[sides.index(side) // 2] * (1 if side[1] == "p" else -1)
            side = sides[2 * int(np.argmax(np.abs(out))) + int(out.sum() > 0)]
        elif flipped[owner.plate]:
            kind = {"top": "bottom", "bottom": "top"}[kind]
        new = mesh.face_owners[key]
        assert (new.plate, new.kind, new.side) == (owner.plate, kind, side)


@pytest.mark.parametrize("number", range(24))
def test_a_symmetric_joint_has_the_same_mesh_up_to_its_symmetry(number):
    # Review round 2. A T with its station in the middle is the same after half a turn about the web: box sides can be matched in two ways.
    turn, half = ROTATIONS[number], np.diag([-1, -1, 1])
    wanted = mesh_plate_joint(join_plates(t_joint(), SLIM), toe_divisions=1, stations=(0.0,))
    box = JoinBox((0, 0, 0), tuple(np.abs(turn @ np.array(SLIM.half_sizes))))
    mesh = mesh_plate_joint(join_plates([ThickPlate(p.key, p.group, p.outline @ turn.T, p.thickness) for p in t_joint()], box), toe_divisions=1, stations=(0.0,))
    np.testing.assert_array_equal(mesh.cells, wanted.cells)
    np.testing.assert_array_equal(mesh.boundary_facets, wanted.boundary_facets)
    off = [np.abs(mesh.coordinates - wanted.coordinates @ symmetry.T @ turn.T).max() for symmetry in (np.eye(3), half)]
    assert min(off) <= 1e-12 * 0.2
    assert [(o.plate, o.kind in ("top", "bottom")) for o in mesh.face_owners.values()] == [
        (o.plate, o.kind in ("top", "bottom")) for o in wanted.face_owners.values()]


def test_many_stations_close_together_are_found_a_place():
    # Review round 2: only a few layers fit round these four.
    body = join_plates(t_joint(0.010, 0.014), JoinBox((0, 0, 0), (0.04,) * 3))
    mesh = mesh_plate_joint(body, toe_divisions=1, stations=(-0.0165, -0.0142, -0.01005, -0.0002))
    points = mesh.provenance["reading_points"]
    assert len(points) == 32 and all(r["inside"] and r["clearance"] >= 0.1 for r in points)


@pytest.mark.parametrize("number", range(0, 24, 5))
def test_a_mesh_moved_by_ten_kilometres_still_covers_its_body(number):
    # Review round 4: the rounding of the far coordinate was not allowed for in the outline of a surface.
    turn = ROTATIONS[number]
    box = np.abs(turn @ np.array(SLIM.half_sizes))

    def body(shift):
        return join_plates([ThickPlate(p.key, p.group, p.outline @ turn.T + shift, p.thickness) for p in t_joint(at=0.012)], JoinBox(tuple(shift), tuple(box)))

    stations = [float((turn @ [s, 0, 0]).sum()) for s in (0.004, -0.011)]
    mesh = mesh_plate_joint(body(np.zeros(3)), toe_divisions=1, stations=stations)
    for far in (1e4, 300.0, -77.7):
        for shift in far * np.eye(3):
            joint_code._cover(body(shift), mesh.coordinates + shift, mesh.boundary_facets)


def test_a_mesh_a_little_too_large_is_refused_far_from_the_origin():
    body = join_plates([ThickPlate(p.key, p.group, p.outline + [10, 0, 0], p.thickness) for p in t_joint()], JoinBox((10, 0, 0), (0.05,) * 3))
    mesh = mesh_plate_joint(body, toe_divisions=1)
    wider = mesh.coordinates + np.sign(mesh.coordinates[:, :1] - 10) * [1e-13, 0, 0]
    with pytest.raises(InvalidVolumeMesh):
        joint_code._cover(body, wider, mesh.boundary_facets)
    # Review round 3: far away along one axis only, the others are as exact as before.
    far = [ThickPlate(p.key, p.group, p.outline + [0, 0, 1e4], p.thickness) for p in t_joint()]
    body = join_plates(far, JoinBox((0, 0, 1e4), (0.05,) * 3))
    mesh = mesh_plate_joint(body, toe_divisions=1)
    with pytest.raises(InvalidVolumeMesh):
        joint_code._cover(body, mesh.coordinates + np.sign(mesh.coordinates[:, :1]) * [1e-12, 0, 0], mesh.boundary_facets)


def test_stations_fall_in_the_same_layers_wherever_the_joint_is():
    # Review round 1: rounding of moved coordinates chose another list of layers.
    random = np.random.default_rng(5)
    box = (0.05, 0.05, 0.05)
    for stations in ((0.014,), (0.0,), (-0.031, 0.022), (0.0125, -0.0125)):
        wanted = mesh_plate_joint(join_plates(t_joint(), JoinBox((0, 0, 0), box)), toe_divisions=1, stations=stations)
        for shift in ([1.1, 2.2, 3.3], *random.uniform(-50, 50, size=(4, 3))):
            plates = [ThickPlate(p.key, p.group, p.outline + shift, p.thickness) for p in t_joint()]
            mesh = mesh_plate_joint(join_plates(plates, JoinBox(tuple(shift), box)), toe_divisions=1, stations=[s + shift[0] for s in stations])
            np.testing.assert_array_equal(mesh.cells, wanted.cells)
            assert np.abs(mesh.coordinates - shift - wanted.coordinates).max() <= 1e-12 * 0.1


def test_plates_may_have_any_name():
    for names in (("plate", "top"), ("cut", "cut:top:xm"), ("top:a", "a")):
        plates = [ThickPlate(name, p.group, p.outline, p.thickness) for name, p in zip(names, t_joint())]
        mesh = mesh_plate_joint(join_plates(plates, SLIM), toe_divisions=1)
        for name in names:
            own = {key for key, owner in mesh.face_owners.items() if owner.plate == name}
            assert set(mesh.boundary_groups[f"plate:{name}"].tolist()) == own
            for kind in ("top", "bottom"):
                group = {key for key in own if mesh.face_owners[key].kind == kind}
                assert set(mesh.boundary_groups[f"{kind}:{name}"].tolist()) == group


def test_the_size_is_counted_in_corners_and_edges(whole):
    _, mesh = whole
    edges = {tuple(sorted(e)) for cell in mesh.cells.tolist() for e in itertools.combinations(cell, 2)}
    unknowns = 3 * (len(mesh.coordinates) + len(edges))
    assert mesh.provenance["unknowns"] == unknowns <= 120_000
    assert refused(t_joint(), CUBE, max_unknowns=unknowns // 4) == "TOO_MANY_ELEMENTS"       # before the mesh is made
    assert refused(t_joint(), CUBE, stations=(0.0, 0.03), max_unknowns=unknowns - 1) == "TOO_MANY_ELEMENTS"
    assert mesh_plate_joint(join_plates(t_joint(), CUBE), stations=(0.0, 0.03), max_unknowns=unknowns).provenance["unknowns"] == unknowns


def test_joints_outside_this_step_are_refused_by_name():
    assert refused(t_joint(angle=80)) == "UNSUPPORTED_JOINT_ANGLE"
    c, s = np.cos(0.2), np.sin(0.2)
    for turn in (np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), np.array([[1, 0, 0], [0, c, -s], [0, s, c]])):
        for turns in (turn, turn @ np.roll(turn, 1, axis=(0, 1))):
            assert refused([ThickPlate(p.key, p.group, p.outline @ turns.T, p.thickness) for p in t_joint()]) == "BOX_NOT_ALIGNED"
    flange, web = t_joint()
    narrowing = rect((-0.06, 0, 0), (0.06, 0, 0), (0.04, 0, 0.08), (-0.04, 0, 0.08))
    assert refused([flange, ThickPlate("web", "w", narrowing, 0.008)], CUBE) == "SECTION_NOT_CONSTANT"
    away = ThickPlate("away", "a", rect((-1, -1, 0.05), (1, -1, 0.05), (1, -0.05, 0.05), (-1, -0.05, 0.05)), 0.01)
    assert refused([flange, web, away]) == "NOT_ONE_BODY"
    c, s = np.cos(1.0), np.sin(1.0)
    third = ThickPlate("third", "v", rect((0, 0.03, 0), (0.1 * c, 0.03 + 0.1 * s, 0), (0.1 * c, 0.03 + 0.1 * s, 0.3), (0, 0.03, 0.3)), 0.004)
    tilted = ThickPlate("web", "w", t_joint(angle=70, at=-0.05)[1].outline, 0.008)
    assert refused([flange, tilted, third], CUBE) == "NO_COMMON_DIRECTION"


def test_curved_plates_and_holes_do_not_reach_the_mesher():
    circle = [(0.05 * np.cos(a), 0.05 * np.sin(a), 0.02 * np.sin(a) ** 2) for a in np.linspace(0, 6, 20)]
    with pytest.raises(joined.JoinRefused, match="NONPLANAR_FACE"):
        join_plates([ThickPlate("a", "a", circle, 0.01)], CUBE)
    with pytest.raises(joined.JoinRefused, match="UNSUPPORTED_OUTLINE"):
        join_plates([ThickPlate("a", "a", [t_joint()[0].outline, t_joint(size=0.05)[0].outline], 0.01)], CUBE)


def test_lines_and_stations_too_close_are_refused():
    flange, web = t_joint()
    # The flange ends 1 mm beside the web.
    assert refused([ThickPlate("flange", "f", np.clip(flange.outline, [-1, -1, -1], [1, 0.005, 1]), 0.010), web]) == "THIN_GAP"
    assert refused(t_joint(), stations=(0.0199,)) == "THIN_GAP"
    # Review round 1: one station in a box where only some shares of a layer are clear of the borders.
    short = [ThickPlate("flange", "f", np.clip(flange.outline, [-1, -0.022, -1], [1, 0.022, 1]), 0.010), web]
    mesh = mesh_plate_joint(join_plates(short, JoinBox((0, 0, 0), (0.05,) * 3)), toe_divisions=1, stations=(0,))
    assert all(r["clearance"] >= 0.1 for r in mesh.provenance["reading_points"] if r["inside"])
    near = mesh_plate_joint(join_plates(t_joint(), SLIM), stations=(0.0, 0.0001))                 # two stations in one layer
    assert all(r["clearance"] >= 0.1 for r in near.provenance["reading_points"])


def test_bad_arguments():
    body = join_plates(t_joint(), SLIM)
    assert refused(t_joint(), toe_divisions=1, largest_size=0.002) == "QUALITY_NOT_REACHED"       # finer than the toe
    for options in (dict(toe_divisions=2), dict(toe_divisions=True), dict(toe_divisions=3.0), dict(toe_divisions=-1), dict(largest_size=0),
                    dict(largest_size=np.nan), dict(stations=(np.inf,)), dict(stations=("a",)), dict(max_unknowns=120_001), dict(max_unknowns=0)):
        with pytest.raises((InvalidVolumeMesh, ValueError)):
            mesh_plate_joint(body, **options)
    with pytest.raises(TypeError):
        mesh_plate_joint(t_joint())
    with pytest.raises(VolumeMeshingCancelled):
        mesh_plate_joint(body, cancel=lambda: True)


def test_an_older_geometry_package_is_refused_by_name(monkeypatch):
    body = join_plates(t_joint(), SLIM)
    monkeypatch.setitem(sys.modules, "anygeometry.joined_plates", None)
    with pytest.raises(PlateJointRefused, match="GEOMETRY_TOO_OLD"):
        mesh_plate_joint(body)


def changed(mesh, **fields):
    names = ("coordinates", "cells", "node_ids", "cell_ids", "boundary_facets", "boundary_ids", "node_groups", "cell_groups",
             "boundary_groups", "units", "geometry_order", "provenance", "face_owners")
    return SimpleNamespace(**{name: fields.get(name, getattr(mesh, name)) for name in names})


def test_a_mesh_is_checked_against_its_body():
    box = JoinBox((0, 0, 0), (0.008, 0.02, 0.02))                     # small: a moved node sends the check to the slow search
    body = join_plates(t_joint(), box)
    mesh = mesh_plate_joint(body)
    report = validate_plate_joint_mesh(mesh, body)
    assert report["surfaces"] == len(body.surfaces) and report["volume"] == pytest.approx(0.016 * (0.04 * 0.01 + 0.015 * 0.008), rel=1e-12)
    with pytest.raises(InvalidVolumeMesh, match="another body"):
        validate_plate_joint_mesh(mesh, join_plates(t_joint(tw=0.009), box))
    owners = dict(mesh.face_owners)
    one, two = (next(k for k, o in owners.items() if (o.plate, o.kind) == ("flange", kind)) for kind in ("top", "bottom"))
    owners[one], owners[two] = owners[two], owners[one]
    groups = {k: np.array(v) for k, v in mesh.boundary_groups.items()}
    lost = {**groups, "top:flange": groups["top:flange"][1:]}
    cells = {k: np.array(v) for k, v in mesh.cell_groups.items()}
    swapped = {"plate:flange": np.append(cells["plate:flange"][1:], cells["plate:web"][0]),
               "plate:web": np.append(cells["plate:web"][1:], cells["plate:flange"][0])}
    shifted = mesh.coordinates.copy()
    inner = np.setdiff1d(np.arange(len(shifted)), mesh.boundary_facets)[0]
    shifted[inner] += 1e-7
    wider = mesh.coordinates + np.sign(mesh.coordinates) * [5e-12, 0, 0]
    dent = mesh.coordinates.copy()
    dent[mesh.boundary_facets[0, 0]] += 1e-9
    for fields in (dict(face_owners=owners), dict(boundary_groups=lost), dict(cell_groups=swapped), dict(coordinates=shifted),
                   dict(coordinates=dent), dict(coordinates=wider), dict(provenance={})):
        with pytest.raises(InvalidVolumeMesh):
            validate_plate_joint_mesh(changed(mesh, **fields), body)
    validate_plate_joint_mesh(changed(mesh), body)


def test_owners_are_of_one_kind_and_one_body():
    mesh = mesh_plate_joint(join_plates(t_joint(), SLIM), toe_divisions=1)
    fields = vars(changed(mesh))
    VolumeMesh(**fields)
    first = next(iter(mesh.face_owners))
    good = mesh.face_owners[first]
    for bad in (None, ("flange", "top"), JointSurface("other", good.number, good.plate, good.kind, good.side),
                JointSurface(good.signature, good.number, "web2", good.kind, good.side), JointSurface(good.signature, -1, good.plate, good.kind, good.side),
                JointSurface(good.signature, good.number, good.plate, "side", None),
                JointSurface([], good.number, good.plate, good.kind, good.side), JointSurface(good.signature, good.number, good.plate, [], good.side)):
        with pytest.raises(InvalidVolumeMesh):
            VolumeMesh(**{**fields, "face_owners": {**mesh.face_owners, first: bad}})


def box_mesh():
    """A box as the mesher for solid regions makes it, and its region."""
    x = np.array([(a, b, c) for c in (0, 0.13) for a, b in ((0, 0), (0.3, 0), (0.3, 0.2), (0, 0.2))], dtype=float)
    model = "71b52353-5ac5-4743-95b4-fc32c2347baf"
    faces = tuple(EntityHandle(model, "face", i + 1) for i in range(6))
    region = SimpleNamespace(
        schema_version=1, model_id=model, revision=7, region_id="solid-1", units="m", geometry_class="convex_normal_prism", coordinates=x,
        face_loops=((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)), face_refs=faces,
        face_groups={"start": faces[:1], "end": faces[1:2]}, volume=0.3 * 0.2 * 0.13, bounds=np.array([x.min(axis=0), x.max(axis=0)]),
        source_signature="a" * 64, provenance={})
    return generate_structured_box_mesh(region, target_edge_length=0.05, layers=2, boundary_tolerance=1e-9), region


def test_a_mesh_of_a_solid_region_is_the_same_as_before():
    mesh, _region = box_mesh()
    digest = hashlib.sha256()
    for name in ("coordinates", "cells", "node_ids", "cell_ids", "boundary_facets", "boundary_ids"):
        array = getattr(mesh, name)
        digest.update(f"{name} {array.dtype.str} {array.shape}".encode() + array.tobytes())
    digest.update(repr([(int(k), v.model_id, v.kind, v.id) for k, v in sorted(mesh.face_owners.items())]).encode())
    digest.update(repr([(k, v.tolist()) for k, v in sorted(mesh.boundary_groups.items())]).encode())
    # From ANYmesher 993cd4a5, before joint surfaces were owners.
    assert digest.hexdigest() == "d4550ea237eb77f13d772627f1a1f6060c5052fd513f3cb777a2d6a9dbc22a03"


def test_joint_surfaces_and_face_handles_are_not_mixed():
    joint, (box, _region) = mesh_plate_joint(join_plates(t_joint(), SLIM), toe_divisions=1), box_mesh()
    handle, surface = next(iter(box.face_owners.values())), next(iter(joint.face_owners.values()))
    for mesh, other in ((joint, handle), (box, surface)):
        fields, first = vars(changed(mesh)), next(iter(mesh.face_owners))
        with pytest.raises(InvalidVolumeMesh, match="^boundary owners must be source face EntityHandles$"):
            VolumeMesh(**{**fields, "face_owners": {**mesh.face_owners, first: other}})


def test_all_other_owners_are_refused_as_before():
    box, _region = box_mesh()
    fields, owners = vars(changed(box)), dict(box.face_owners)
    first = next(iter(owners))
    good = owners[first]
    kind = "^boundary owners must be source face EntityHandles$"
    for bad in (None, "top", 1, ("model", 1), EntityHandle(good.model_id, "edge", good.id), SimpleNamespace(**dict(model_id=good.model_id, kind="face", id=good.id))):
        for given in ({**owners, first: bad}, dict.fromkeys(owners, bad)):
            with pytest.raises(InvalidVolumeMesh, match=kind):
                VolumeMesh(**{**fields, "face_owners": given})
    with pytest.raises(InvalidVolumeMesh, match="^face owners must belong to one source model$"):
        VolumeMesh(**{**fields, "face_owners": {**owners, first: EntityHandle(str(uuid.uuid4()), "face", good.id)}})
    for given in (None, {}, {k: v for k, v in owners.items() if k != first}):
        with pytest.raises(InvalidVolumeMesh, match="^exactly one source face owner is required per boundary external ID$"):
            VolumeMesh(**{**fields, "face_owners": given})


def test_each_check_refuses_the_mesh_of_the_other_kind():
    body = join_plates(t_joint(), SLIM)
    joint, (box, region) = mesh_plate_joint(body, toe_divisions=1), box_mesh()
    validate_volume_mesh(box, region, boundary_tolerance=1e-9)
    with pytest.raises(InvalidVolumeMesh, match="validate_plate_joint_mesh"):
        validate_volume_mesh(joint, region, boundary_tolerance=1e-9)
    for source in (body, joint, box):
        with pytest.raises(UnsupportedVolumeGeometry, match="validate_plate_joint_mesh"):
            checks.validate_source(source, 1e-9)
    with pytest.raises(InvalidVolumeMesh, match="another body"):
        validate_plate_joint_mesh(box, body)
    # Review round 3: a region with a field of that name is still a region, and owners may be given as pairs.
    region.face_owners = {}
    validate_volume_mesh(box, region, boundary_tolerance=1e-9)
    region.volume, volume = "bad", region.volume
    with pytest.raises(InvalidVolumeMesh, match="^malformed solid-region snapshot$"):
        checks.validate_source(region, 1e-9)
    region.volume = volume
    with pytest.raises(InvalidVolumeMesh, match="validate_plate_joint_mesh"):
        validate_volume_mesh(changed(joint, face_owners=list(joint.face_owners.items())), region, boundary_tolerance=1e-9)


def test_the_numbers_of_all_surfaces_are_checked():
    body = join_plates(t_joint(), SLIM)
    mesh = mesh_plate_joint(body, toe_divisions=1)
    fields = vars(changed(mesh))
    numbers = sorted({owner.number for owner in mesh.face_owners.values()})
    assert numbers == list(range(len(body.surfaces)))
    for one, two in zip(numbers, [*numbers[1:], numbers[0]]):
        swap = {one: two, two: one}
        owners = {key: replace(owner, number=swap.get(owner.number, owner.number)) for key, owner in mesh.face_owners.items()}
        with pytest.raises(InvalidVolumeMesh, match="are not the surfaces under them"):
            validate_plate_joint_mesh(VolumeMesh(**{**fields, "face_owners": owners}), body)


# -- the proof that cells in layers do not overlap
def test_a_joint_mesh_with_overlapping_cells_is_refused():
    # One body whose second arm comes back over the first.
    points = [(0, 0), (3, 0), (3, 1), (0, 1), (4, 0), (4, 3), (3, 3), (1, 0.5), (1, 2.5)]
    x, cells = layers(points, [(0, 1, 2), (0, 2, 3), (1, 4, 2), (4, 5, 2), (2, 5, 6), (2, 6, 7), (6, 8, 7)])
    assert not checks._certify_layers(x, cells)
    owners = {i: JointSurface("s", 0, "web", "top", None) for i in range(4 * len(cells))}
    for given in ({}, {"layers": True}):
        with pytest.raises(InvalidVolumeMesh, match="overlap|nonconforming|intersection"):
            checks.validate_cells(x, cells, **given)
    with pytest.raises(InvalidVolumeMesh, match="overlap|nonconforming|intersection"):
        VolumeMesh(x, cells, face_owners=owners)


def small():
    body = join_plates(t_joint(), SLIM)
    mesh = mesh_plate_joint(body, toe_divisions=1)
    return np.array(mesh.coordinates), np.array(mesh.cells)


def test_the_proof_for_layers_agrees_with_the_search_over_pairs():
    x, cells = small()
    assert checks._certify_layers(x, cells) and not checks._certify_cartesian_kuhn(x, cells)
    checks._generic_overlap_check(x, cells, x[cells], None)           # raises if any two overlap
    for axis in range(3):                                              # along any axis, and for a sheared picture
        turned = np.roll(x, axis, axis=1)
        assert checks._certify_layers(turned, cells)
    sheared = x @ np.array([[1, 0, 0], [0, 1, 0], [0, 0.3, 1]])
    assert checks._certify_layers(sheared, cells)


def test_the_proof_for_layers_refuses_what_it_cannot_show():
    x, cells = small()
    assert not checks._certify_layers(x, cells[1:])                    # a prism with two cells
    assert not checks._certify_layers(x, np.vstack([cells, cells[:3]]))   # a prism twice
    bent = x.copy()
    bent[np.argmax(x[:, 0])] += [1e-6, 0, 0]
    assert not checks._certify_layers(bent, cells)
    assert not checks._certify_layers(x @ np.array([[1, 0.1, 0.1], [0.1, 1, 0.1], [0.1, 0, 1]]), cells)   # no upright columns
    # A second copy of the picture moved by half an element: every prism is right, and they overlap.
    other = x + [0, 1e-3, 1e-3]
    assert not checks._certify_layers(np.vstack([x, other]), np.vstack([cells, cells + len(x)]))
    # The same copy beside the first is fine.
    assert checks._certify_layers(np.vstack([x, x + [0, 1, 0]]), np.vstack([cells, cells + len(x)]))


def layers(points, triangles, z=(0.0, 2.0), turned=()):
    """Prisms over flat triangles between levels; the corners of each triangle in rising order, or reversed if it is in ``turned``."""
    x = np.array([(level, *p) for level in z for p in points]) * 0.025
    n, cells = len(points), []
    for k in range(len(z) - 1):
        for number, triangle in enumerate(triangles[k] if isinstance(triangles[0], list) else triangles):
            a, b, c = sorted(triangle, reverse=(k, number) in turned)
            cells += [[v + k * n for v in cell] for cell in ((a, b, c, c + n), (a, b, b + n, c + n), (a, a + n, b + n, c + n))]
    cells = np.array(cells)
    back = np.linalg.det(x[cells[:, 1:]] - x[cells[:, :1]]) < 0
    cells[back, 2:] = cells[back, 2:][:, ::-1]
    used, cells = np.unique(cells, return_inverse=True)
    return x[used], cells.reshape(-1, 4)


@pytest.mark.parametrize("gap", [0.0, -1e-14, -1e-9, -0.1])
def test_arms_that_touch_or_overlap_without_common_corners_are_refused(gap):
    # Review round 1: a second arm lies on the first one with no corner in common there.
    points = [(0, 0), (3, 0), (3, 1), (0, 1), (4, 0), (4, 3), (3, 3), (1, 1 + gap), (1, 2.5)]
    x, cells = layers(points, [(0, 1, 2), (0, 2, 3), (1, 4, 2), (4, 5, 2), (2, 5, 6), (2, 6, 7), (6, 8, 7)])
    assert not checks._certify_layers(x, cells)
    with pytest.raises(InvalidVolumeMesh):
        checks.validate_cells(x, cells, layers=True)


@pytest.mark.parametrize("lift, fits", [(4, False), (5, False), (6, True)])
def test_contact_within_rounding_is_decided_exactly(lift, fits):
    # Review round 2: a corner on the line of a side (5) or past it by 1e-13 (4) passed.
    e = 1.5 * 2.0**-44
    points = [(0, 0), (2, 0), (2, -2), (4, -0.5), (5, -2), (5, lift * e), (-1, -e), (-1, 1), (5, 1), (6, -2), (6, 1)]
    triangles = [(0, 1, 2), (1, 3, 2), (2, 3, 4), (3, 5, 4), (6, 5, 8), (6, 8, 7), (4, 9, 5), (9, 10, 5), (5, 10, 8)]
    x, cells = layers(points, triangles)
    x = np.array([(z, *p) for z in (0, 2) for p in points]) / 32
    assert checks._certify_layers(x, cells) is fits
    if not fits:
        owners = dict.fromkeys(range(1, 41), JointSurface("demo", 0, "p", "top", None))
        with pytest.raises(InvalidVolumeMesh):
            VolumeMesh(x, cells, face_owners=owners)


def test_layers_and_prisms_that_do_not_fit_are_refused():
    square = [(0, 0), (1, 0), (1, 1), (0, 1)]
    fits = [(0, 1, 2), (0, 2, 3)]
    good = layers(square, [fits, fits], (0.0, 1.0, 2.0))
    assert checks._certify_layers(*good) and len(checks.validate_cells(*good, layers=True)) == 20
    x, cells = layers(square, [fits, [(0, 1, 3), (1, 2, 3)]], (0.0, 1.0, 2.0))      # the other diagonal in the next layer
    assert not checks._certify_layers(x, cells)
    with pytest.raises(InvalidVolumeMesh):
        checks.validate_cells(x, cells, layers=True)
    x, cells = layers(square, fits, turned={(0, 1)})                              # another diagonal in the side between two prisms
    assert not checks._certify_layers(x, cells)
    with pytest.raises(InvalidVolumeMesh):
        checks.validate_cells(x, cells, layers=True)
    # Two arms with a narrow slit between them, and two bodies at one corner only, are decided by the picture alone.
    assert checks._certify_layers(*layers([*square, (0, 1.001), (1, 1.001), (1, 2)], [*fits, (4, 5, 6)]))
    assert checks._certify_layers(*layers([*square, (2, 1), (2, 2)], [*fits, (2, 4, 5)]))


def test_whatever_the_proof_for_layers_accepts_passes_the_search_over_pairs():
    random, accepted = np.random.default_rng(11), 0
    for _ in range(1500):
        points = [tuple(map(float, p)) for p in random.integers(0, 4, size=(6, 2))]
        triangles = [[tuple(random.choice(6, 3, replace=False).tolist()) for _ in range(random.integers(1, 3))] for _ in range(2)]
        flat = np.array(points)
        if any(abs(np.linalg.det([flat[b] - flat[a], flat[c] - flat[a]])) < 1e-9 for layer in triangles for a, b, c in layer):
            continue
        x, cells = layers(points, triangles, (0.0, 1.0, 2.0), turned={(k, n) for k in range(2) for n in range(2) if random.random() < 0.3})
        if checks._certify_layers(x, cells):
            accepted += 1
            checks._generic_overlap_check(x, cells, x[cells], None)
    assert accepted > 20


def test_the_proof_for_layers_knows_every_division_of_one_prism():
    x = np.array([[z, *p] for z in (0.0, 1.0) for p in ((0.0, 0.0), (1.0, 0.0), (0.2, 0.9))])
    fits = 0
    for cells in itertools.combinations(itertools.combinations(range(6), 4), 3):
        cells = np.array(cells)
        volume = abs(np.linalg.det(x[cells[:, 1:]] - x[cells[:, :1]])) / 6
        if volume.min() < 1e-9:
            continue
        if not checks._certify_layers(x, cells):
            continue
        fits += 1
        assert volume.sum() == pytest.approx(0.45, rel=1e-12)
        checks._generic_overlap_check(x, cells, x[cells], None)
    assert fits == 6                                                  # one for each order of the three columns
