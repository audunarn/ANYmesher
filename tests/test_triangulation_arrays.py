"""Batched triangulation bookkeeping must decide exactly what the scalar code decided.

``_reference_*`` are the earlier scalar functions, verbatim, as oracles.  Cells,
order, refusals and every cancellation poll must agree.
"""
from __future__ import annotations

import random
import struct
from fractions import Fraction
from math import isfinite
from typing import Any, Callable, Sequence

import numpy as np
import pytest

import anymesher.triangulation as triangulation
from anymesher._triangulation_arrays import EdgeRows, orientation_signs, ring_membership
from anymesher.errors import MeshError
from anymesher.triangulation import (
    _bowyer_watson, _canonical_triangle, _complete_hull_seed, _convex_hull, _edge_incidence,
    _exact_edge_fraction, _finish_triangles, _normal_edge, _point_in_ring, _point_on_ring,
    _point_on_segment, _prepare_pslg, _PreparedPSLG, _ring_arrays, constrained_planar_triangulation,
    incircle, orient2d,
)


def _reference_convex_hull(points: np.ndarray, *, retain_collinear: bool = False,
                 cancellation_check: Callable[[str], None] | None = None) -> list[int]:
    """Return the finite hull in CCW order using the adaptive predicate.

    Without ``retain_collinear`` only strictly convex vertices are returned.  With
    it, every station lying exactly on a hull edge is also returned, in order
    along that edge.  The monotone chain provides the strict vertices; collinear
    retention inside the chain dropped exactly collinear stations, so the edge
    stations are added here with exact orientation tests on the candidates that
    a float prefilter selects.  Where the prefilter's or the projection's float
    arithmetic overflows, rational fallback arithmetic supplies the screening
    decision and the fraction; the orientation predicate is never approximated.
    """
    order = sorted(range(len(points)), key=lambda node: (*points[node], node))
    chains: list[list[int]] = []
    for sequence in (order, reversed(order)):
        chain: list[int] = []
        for node in sequence:
            if cancellation_check is not None:
                cancellation_check("python triangulation convex hull")
            while len(chain) > 1:
                turn = orient2d(points[chain[-2]], points[chain[-1]], points[node])
                if turn > 0.0:
                    break
                chain.pop()
            chain.append(node)
        chains.append(chain[:-1])
    vertices = chains[0] + chains[1]
    if not retain_collinear or len(vertices) < 3:
        return vertices
    coordinates = np.asarray(points, dtype=float)
    scale = max(float(np.max(np.abs(coordinates))), 1.0)
    vertex_set = set(vertices)
    result: list[int] = []
    for position, start_node in enumerate(vertices):
        end_node = vertices[(position + 1) % len(vertices)]
        result.append(start_node)
        direction = coordinates[end_node] - coordinates[start_node]
        length2 = float(direction @ direction)
        relative = coordinates - coordinates[start_node]
        cross = direction[0] * relative[:, 1] - direction[1] * relative[:, 0]
        tolerance = 1.0e-9 * scale * max(float(np.sqrt(length2)), 1.0)
        between: list[tuple[float | Fraction, int]] = []
        # Screening and projection squares overflow from 1e154-scale
        # coordinates; an overflowed value is handed to the exact predicate and
        # the rational fraction instead of rejecting the station.
        screen = (np.abs(cross) <= tolerance) | ~np.isfinite(cross)
        for candidate in np.flatnonzero(screen):
            node = int(candidate)
            if node in vertex_set:
                continue
            if cancellation_check is not None:
                cancellation_check("python triangulation convex hull")
            if orient2d(points[start_node], points[end_node], points[node]) != 0.0:
                continue
            numerator = float(relative[node] @ direction)
            if isfinite(numerator) and isfinite(length2) and length2 > 0.0:
                fraction = numerator / length2
            else:
                fraction = _exact_edge_fraction(
                    coordinates[start_node], coordinates[end_node], coordinates[node]
                )
            if fraction is not None and 0.0 < fraction < 1.0:
                between.append((fraction, node))
        result.extend(node for _, node in sorted(between))
    return result


def _reference_complete_hull_seed(points: np.ndarray, triangles: Sequence[tuple[int, int, int]],
                        cancellation_check: Callable[[str], None] | None = None) -> bool:
    """Certify a connected positive disk with every original hull station."""
    hull = _reference_convex_hull(points, retain_collinear=True, cancellation_check=cancellation_check)
    incidence = _edge_incidence(triangles)
    if not triangles or len(set(hull)) != len(hull):
        return False
    expected = {_normal_edge(hull[i], hull[(i + 1) % len(hull)]) for i in range(len(hull))}
    if {edge for edge, rows in incidence.items() if len(rows) == 1} != expected:
        return False
    if any(len(rows) > 2 for rows in incidence.values()):
        return False
    if {node for triangle in triangles for node in triangle} != set(range(len(points))):
        return False
    if len(points) - len(incidence) + len(triangles) != 1:
        return False
    neighbors: list[list[int]] = [[] for _ in triangles]
    for rows in incidence.values():
        if len(rows) == 2:
            neighbors[rows[0]].append(rows[1])
            neighbors[rows[1]].append(rows[0])
    reached, pending = set(), [0]
    while pending:
        if cancellation_check is not None:
            cancellation_check("python triangulation hull validation")
        row = pending.pop()
        if row in reached:
            continue
        reached.add(row)
        a, b, c = triangles[row]
        if orient2d(points[a], points[b], points[c]) <= 0.0:
            return False
        pending.extend(neighbor for neighbor in neighbors[row] if neighbor not in reached)
    return len(reached) == len(triangles)


def _reference_finish_triangles(
    points: np.ndarray,
    triangles: Any,
    prepared: _PreparedPSLG,
    cancellation_check: Callable[[str], None] | None = None,
) -> np.ndarray:
    raw = np.asarray(triangles, dtype=np.int64)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise MeshError("triangulation must contain three-node triangles")
    canonical: set[tuple[int, int, int]] = set()
    for triangle in raw:
        if cancellation_check is not None:
            cancellation_check("python triangulation domain cells")
        if np.any(triangle < 0) or np.any(triangle >= len(points)) or len(set(map(int, triangle))) != 3:
            raise MeshError("triangulation contains invalid connectivity")
        candidate = _canonical_triangle(triangle, points)
        if orient2d(points[candidate[0]], points[candidate[1]], points[candidate[2]]) <= 0.0:
            raise MeshError("triangulation contains a zero-area triangle")
        canonical.add(candidate)
    cells = sorted(canonical)
    incidence = _edge_incidence(cells)
    boundary = {tuple(map(int, edge)) for edge in prepared.boundary_segments}
    rejected: set[int] = set()
    pending: list[int] = []
    for ring in (prepared.outer, *prepared.holes):
        for first, second in zip(ring, np.roll(ring, -1)):
            if cancellation_check is not None:
                cancellation_check("python triangulation domain boundary")
            edge = _normal_edge(int(first), int(second))
            if edge not in incidence:
                error = MeshError("triangulation lost a domain boundary")
                error.segment_uv = tuple(tuple(float(value) for value in points[node])
                                         for node in (first, second))
                raise error
            for row in incidence[edge]:
                opposite = next(node for node in cells[row] if node not in edge)
                if orient2d(points[first], points[second], points[opposite]) < 0.0:
                    pending.append(row)
    while pending:
        if cancellation_check is not None:
            cancellation_check("python triangulation domain connectivity")
        row = pending.pop()
        if row in rejected:
            continue
        rejected.add(row)
        cell = cells[row]
        for index in range(3):
            edge = _normal_edge(cell[index], cell[(index + 1) % 3])
            if edge not in boundary:
                pending.extend(neighbor for neighbor in incidence[edge] if neighbor not in rejected)
    result = np.asarray([cell for row, cell in enumerate(cells) if row not in rejected], dtype=np.int64).reshape((-1, 3))
    edges = set(_edge_incidence([tuple(map(int, row)) for row in result]).keys())
    missing = [tuple(map(int, edge)) for edge in prepared.segments if tuple(map(int, edge)) not in edges]
    if missing:
        error = MeshError(f"triangulation lost mandatory segments: {missing[:3]}")
        # Caller diagnostics: the lost segments' end points in the input chart.
        error.segment_uv = tuple(tuple(float(value) for value in points[node])
                                 for edge in missing[:3] for node in edge)
        raise error
    return result


class _Stop(Exception):
    pass


def _outcome(call, stop=None):
    polls = []

    def check(label):
        polls.append(label)
        if len(polls) == stop:
            raise _Stop

    try:
        made = call(check)
    except (MeshError, _Stop) as error:
        made = type(error), str(error), getattr(error, "segment_uv", None)
    if isinstance(made, np.ndarray):
        made = made.dtype.str, made.shape, made.tobytes()
    return made, polls


def _agree(reference, actual):
    expected = _outcome(reference)
    assert _outcome(actual) == expected
    for stop in {1, len(expected[1]) // 2, len(expected[1])} - {0}:
        assert _outcome(actual, stop) == _outcome(reference, stop)
    return expected[0]


def _clouds():
    grid = [(x, y) for x in range(9) for y in range(9)]
    angles = np.arange(80) * 2 * np.pi / 80
    generator = np.random.default_rng(5)
    yield "lattice", np.array(grid, dtype=float)
    yield "turned", np.array(grid, dtype=float) @ np.array([[.8, -.6], [.6, .8]]) + (3e4, -7.)
    yield "circle", np.concatenate((np.c_[np.cos(angles), np.sin(angles)], .5 * generator.random((30, 2))))
    yield "random", generator.random((90, 2)) * 2.0 ** -40
    yield "small", np.array(((0, 0), (2, 0), (1, 0), (2, 2), (0, 2)), dtype=float)
    yield "line", np.c_[np.arange(70.), np.zeros(70)]


@pytest.mark.parametrize("writable", (False, True))
@pytest.mark.parametrize("name, points", list(_clouds()))
def test_hull_and_seed_certificate_match_the_scalar_scan(name, points, writable):
    points = points[np.random.default_rng(1).permutation(len(points))]
    points.setflags(write=writable)
    for retain in (False, True):
        _agree(lambda check: _reference_convex_hull(points, retain_collinear=retain, cancellation_check=check),
               lambda check: _convex_hull(points, retain_collinear=retain, cancellation_check=check))
    if name == "line":
        return
    cells = _bowyer_watson(points)
    a, b, c = cells[0]
    lost = [cell for cell in cells if cell != cells[len(cells) // 2]]
    variants = (cells, cells[::-1], lost, [(a, c, b), *cells[1:]], [*cells[:-1], cells[0]], [*cells, cells[0]], [])
    results = [_agree(lambda check: _reference_complete_hull_seed(points, made, check),
                      lambda check: _complete_hull_seed(points, made, check)) for made in variants]
    assert not any(results[2:])
    if name in ("lattice", "random", "small"):
        assert results[0] and results[1]


def _domain():
    outer = [(0, 0), (6, 0), (6, 3), (3, 3), (3, 6), (0, 6)]
    hole = [(1, 1), (1, 2), (2, 2), (2, 1)]
    inside = [(x / 2, y / 2) for x in range(1, 12) for y in range(1, 12)
              if not (x > 6 and y > 6) and not (2 <= x <= 4 and 2 <= y <= 4)]
    points = np.array(outer + hole + inside, dtype=float)
    return points, list(range(6)), [list(range(6, 10))]


def test_finished_cells_match_the_scalar_scan():
    points, outer, holes = _domain()
    prepared = _prepare_pslg(points, outer, holes, (), None)
    raw = _bowyer_watson(prepared.points)
    mixed = [cell if row % 3 else (cell[0], cell[2], cell[1]) for row, cell in enumerate(raw)]
    mixed = [cell[row % 3:] + cell[:row % 3] for row, cell in enumerate(mixed)]
    random.Random(2).shuffle(mixed)
    flat = next((a, b, c) for a in range(9) for b in range(a) for c in range(b)
                if orient2d(*prepared.points[[a, b, c]]) == 0.0)
    ring = {_normal_edge(int(a), int(b)) for a, b in prepared.boundary_segments}
    open_edge = [cell for cell in mixed if not any(
        _normal_edge(cell[i], cell[i - 1]) in ring for i in range(3))]
    kept = 0
    for made in (mixed, mixed + mixed[:3], [*mixed[:5], flat, *mixed[5:]], [*mixed[:7], (1, 1, 2)],
                 [*mixed[:7], (0, 1, len(points))], [(0, -1, 2), *mixed], open_edge):
        result = _agree(lambda check: _reference_finish_triangles(prepared.points, made, prepared, check),
                        lambda check: _finish_triangles(prepared.points, made, prepared, check))
        kept += result[0] == "<i8"
        without_polls = _outcome(lambda _: _finish_triangles(prepared.points, made, prepared))[0]
        assert without_polls == result
    assert kept == 2


class _Rows(np.ndarray):
    """An array type the batches must not mistake for a plain one."""


@pytest.mark.parametrize("kind", (np.ndarray, _Rows))
@pytest.mark.parametrize("shrink", (False, True))
def test_rows_edited_by_a_callback_are_read_after_the_poll(kind, shrink):
    base = np.array([(x, y) for x in range(10) for y in range(10)], dtype=float)
    prepared = _prepare_pslg(base, [0, 90, 99, 9], (), (), None)
    cells = _bowyer_watson(base)

    def edited(function, at):
        points, polls = np.ndarray.__new__(kind, base.shape), []
        points[...] = base

        def check(label):
            polls.append(label)
            if len(polls) == at and shrink:
                points.resize((40, 2), refcheck=False)
            elif len(polls) == at:
                points[44] = (30.0, 4.0)

        try:
            made = function(points, check)
        except (MeshError, IndexError) as error:
            made = str(error)
        return made.tolist() if isinstance(made, np.ndarray) else made, polls

    for old, new in (
        (lambda p, c: _reference_convex_hull(p, cancellation_check=c),
         lambda p, c: _convex_hull(p, cancellation_check=c)),
        (lambda p, c: _reference_complete_hull_seed(p, cells, c), lambda p, c: _complete_hull_seed(p, cells, c)),
        (lambda p, c: _reference_finish_triangles(p, cells, prepared, c),
         lambda p, c: _finish_triangles(p, cells, prepared, c)),
    ):
        plain = edited(new, 0)
        results = [edited(new, at) for at in (1, 60, 230)]
        assert results == [edited(old, at) for at in (1, 60, 230)]
        assert any(result != plain for result in results)


def test_a_lost_mandatory_segment_is_named_like_before():
    points = np.array(((0, 0), (4, 0), (4, 4), (0, 4), (1, 2), (3, 2.5)), dtype=float)
    prepared = _prepare_pslg(points, (0, 1, 2, 3), (), ((0, 2),), None)
    cells = _bowyer_watson(prepared.points)
    assert (0, 2) not in _edge_incidence(cells)
    made = _agree(lambda check: _reference_finish_triangles(prepared.points, cells, prepared, check),
                  lambda check: _finish_triangles(prepared.points, cells, prepared, check))
    assert "lost mandatory segments: [(0, 2)]" in made[1]


@pytest.mark.parametrize("chunk", (1, 97, 1_000_000))
def test_ring_membership_matches_the_scalar_predicates(monkeypatch, chunk):
    monkeypatch.setattr("anymesher._triangulation_arrays._PAIR_CHUNK", chunk)
    points, outer, holes = _domain()
    probes = np.concatenate((points, points + 1e-10, points + (0, .25), points - (.5, 0), [(9, 9), (3, 4.5)]))
    table = np.concatenate((points, probes))
    for tolerance in (1e-12, 1e-6, .3):
        for ring in (outer, *holes):
            on, inside = ring_membership(probes, _ring_arrays(table, ring), tolerance, _point_on_segment)
            assert on.tolist() == [_point_on_ring(p, table, ring, tolerance) for p in probes]
            assert inside.tolist() == [_point_in_ring(p, table, ring, tolerance) for p in probes]
            assert on.any() and inside.any() and not inside.all()


@pytest.mark.parametrize("extra, accepted", (((5, 5), False), ((1.5, 1.5), False), ((7, 1), False),
                                             ((3, 4.5), True), ((1, 1.5), True), ((.5, .5), True)))
def test_points_outside_the_domain_are_refused(extra, accepted):
    points, outer, holes = _domain()
    points = np.concatenate((points[:10], [extra]))
    if accepted:
        assert len(_prepare_pslg(points, outer, holes, (), None).points) == 11
    else:
        with pytest.raises(MeshError, match="outside the meshed domain"):
            _prepare_pslg(points, outer, holes, (), None)


def test_a_point_within_tolerance_of_a_hole_corner_is_kept():
    # On the hole ring by tolerance, but past the corner, so it is no station of the ring.
    points, outer, holes = _domain()
    points = np.concatenate((points[:10], [(.955, .955)]))
    prepared = _prepare_pslg(points, outer, holes, (), .05)
    assert 10 not in prepared.holes[0] and len(prepared.points) == 11


def test_compiled_domain_flags_are_read_in_order(monkeypatch):
    """(on outer, inside, in hole) per point; the compiled kernel is stood in for."""
    from anymesher import native_cpp
    points, outer, holes = _domain()
    points = np.array(_prepare_pslg(points, outer, holes, (), None).points)  # without coincident rows
    refusal = "outside the meshed domain"
    for flags, refused in (((0, 1, 0), False), ((1, 1, 1), False), ((0, 1, 1), True),
                           ((0, 0, 0), True), ((1, 0, 0), True)):
        table = np.tile(np.array((0, 1, 0), dtype=np.uint8), (len(points), 1))
        table[-1] = flags
        table[6:10] = (0, 0, 1)  # hole vertices are exempt
        monkeypatch.setattr(native_cpp, "pslg_segment_memberships", lambda rows, segments, _: [
            tuple(map(int, segment)) for segment in segments])
        monkeypatch.setattr(native_cpp, "pslg_domain_classification", lambda *_: table)
        call = lambda: _prepare_pslg(points, outer, holes, (), None, compiled_kernels=True)
        if refused:
            with pytest.raises(MeshError, match=refusal):
                call()
        else:
            assert len(call().points) == len(points)


def test_nested_holes_are_refused_for_their_lost_segments():
    # Vertices of the inner hole lie in the outer one: exempt from the domain
    # refusal, so the finished cells report the segments they lost.
    points = [(0, 0), (8, 0), (8, 8), (0, 8)]
    for low, high in ((1, 3), (1.5, 2.5)):
        points += [(low, low), (low, high), (high, high), (high, low)]
    with pytest.raises(MeshError) as caught:
        constrained_planar_triangulation(points, [0, 1, 2, 3], holes=[[4, 5, 6, 7], [8, 9, 10, 11]],
                                         backend="python")
    assert str(caught.value) == "triangulation lost mandatory segments: [(8, 9), (8, 11), (9, 10)]"
    assert caught.value.segment_uv == ((1.5, 1.5), (1.5, 2.5), (1.5, 1.5), (2.5, 1.5), (1.5, 2.5), (2.5, 2.5))


def test_a_segment_missing_from_the_seed_is_still_recovered():
    points = np.array([(x, y) for x in range(5) for y in range(5)] + [(.5, 1.75), (3.5, 2.25)], dtype=float)
    outer = [0, 5, 10, 15, 20, 21, 22, 23, 24, 19, 14, 9, 4, 3, 2, 1]
    prepared = _prepare_pslg(points, outer, (), ((25, 26),), None)
    present = _edge_incidence(_bowyer_watson(prepared.points))
    assert any(tuple(map(int, edge)) not in present for edge in prepared.segments)
    made = constrained_planar_triangulation(points, outer, constraints=((25, 26),), backend="python")
    edges = _edge_incidence([tuple(map(int, cell)) for cell in made.triangles])
    assert all(tuple(map(int, edge)) in edges for edge in made.segments)


def _fraction_incircle(a, b, c, d):
    ax, ay, bx, by, cx, cy = (Fraction(p[k]) - Fraction(d[k]) for p in (a, b, c) for k in (0, 1))
    exact = ((ax * ax + ay * ay) * (bx * cy - by * cx) - (bx * bx + by * by) * (ax * cy - ay * cx)
             + (cx * cx + cy * cy) * (ax * by - ay * bx))
    try:
        value = float(exact)
    except OverflowError:
        value = float("inf") if exact > 0 else -float("inf")
    if value == 0.0 and exact:
        value = 5e-324 if exact > 0 else -5e-324
    return -value if orient2d(a, b, c) < 0.0 else value


def test_exact_incircle_values_are_unchanged_bit_for_bit(monkeypatch):
    monkeypatch.setattr(triangulation, "_INCIRCLE_DIFFERENCE_CAP", -1.0)  # always the exact path
    generator = random.Random(3)
    zero = 0
    for scale in (1.0, 1e-3, 2.0 ** -150, 2.0 ** 150, 1e-320, 1e300):
        for _ in range(60):
            x, y = generator.random() * scale, generator.random() * scale
            box = [(0.0, 0.0), (x, 0.0), (x, y), (-0.0, y)]
            generator.shuffle(box)
            spread = [tuple(generator.choice((generator.randrange(-3, 4), generator.random(), -0.0)) * scale
                            for _ in "xy") for _ in range(4)]
            for quad in (box, spread):
                made = incircle(*quad)
                assert struct.pack("d", made) == struct.pack("d", _fraction_incircle(*quad))
                zero += made == 0.0
    assert 360 <= zero < 720


def test_uncertified_orientations_are_left_undecided():
    a, b = np.zeros((4, 2)), np.tile((1.0, 1.0), (4, 1))
    c = np.array(((0, 1), (1, 0), (.5, .5), (.5, .5 + 2.0 ** -53)))
    cap, floor = triangulation._ORIENT_DIFFERENCE_CAP, triangulation._ORIENT_MAGNITUDE_FLOOR
    assert orientation_signs(a, b, c, cap, floor).tolist() == [1, -1, 0, 0]
    assert orientation_signs(a, b, c, .75, floor).tolist() == [0, 0, 0, 0]
    assert orientation_signs(a, b, c, cap, 4.0).tolist() == [0, 0, 0, 0]


def test_edge_rows_list_cells_as_the_dictionary_did():
    cells = [(2, 5, 3), (0, 1, 2), (1, 3, 2), (0, 4, 1), (4, 3, 1)]
    edges = EdgeRows(np.array(cells), 6)
    reference = _edge_incidence(cells)
    assert {edge: edges.rows(*edge) for edge in reference} == reference
    assert edges.rows(0, 5) == [] and edges.rows(5, 5) == []
    neighbours = [[] for _ in cells]
    for rows in reference.values():
        if len(rows) == 2:
            neighbours[rows[0]].append(rows[1])
            neighbours[rows[1]].append(rows[0])
    assert edges.neighbours() == neighbours
