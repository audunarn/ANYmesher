"""The batched pair table agrees with the scalar pair tests and never goes stale."""
from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

import anymesher.quad._pair_table as table_module
import anymesher.quad.front as front
import anymesher.quad.mcf_seed as mcf_seed
from anymesher.errors import MeshError
from anymesher.quad import driver, guidance
from anymesher.quad._pair_table import pair_table, starting_at
from anymesher.quad.options import QuadMeshingOptions
from anymesher.quad.state import QuadMeshState


def _pair(quad, *, order=0, flip=False):
    """Two counter-clockwise triangles on the diagonal 0-2 of ``quad``."""
    one, two = (0, 1, 2), (0, 2, 3)
    one, two = one[order:] + one[:order], two[order:] + two[:order]
    return QuadMeshState(dict(enumerate(quad)), {4: two, 9: one} if flip else {4: one, 9: two})


def _grid(count, seed, jitter=0.35):
    rng, nodes, cells = random.Random(seed), {}, {}
    for j in range(count + 1):
        for i in range(count + 1):
            inside = 0 < i < count and 0 < j < count
            nodes[j * (count + 1) + i] = (
                i + (rng.uniform(-jitter, jitter) if inside else 0.0),
                j + (rng.uniform(-jitter, jitter) if inside else 0.0))
    for j in range(count):
        for i in range(count):
            a = j * (count + 1) + i
            b, c, d = a + 1, a + count + 2, a + count + 1
            pair = ((a, b, c), (a, c, d)) if rng.random() < 0.5 else ((a, b, d), (b, c, d))
            for body in pair:
                x = [nodes[node] for node in body]
                area = ((x[1][0] - x[0][0]) * (x[2][1] - x[0][1])
                        - (x[1][1] - x[0][1]) * (x[2][0] - x[0][0]))
                turn = rng.randrange(3)
                body = body if area > 0.0 else body[::-1]
                cells[len(cells)] = body[turn:] + body[:turn]
    rim = [(node, node + 1) for node in range(count)]
    return QuadMeshState(nodes, cells, initial_front=rim)


def _scalar(state, a, b):
    """Verdict of the two scalar entry points, which must also agree with each other."""
    paired = mcf_seed._pair_quad(state, a, b)
    shared = set(front.body_edges(state.cell(a))) & set(front.body_edges(state.cell(b)))
    for source, partner in ((a, b), (b, a)):
        for edge in set(front.body_edges(state.cell(source))) - shared:
            try:
                body = front.classify(state, edge, source, partner)
            except front.FrontRejected:
                body = None
            assert body == (None if paired is None else starting_at(paired[1], edge[0]))
    return paired


@pytest.mark.parametrize("seed", range(6))
def test_every_decided_pair_has_the_scalar_verdict(seed):
    state = _grid(12, seed)
    table = pair_table(state)
    assert len(table) > 300
    verdicts = set()
    for (a, b), (shared, quad) in table.items():
        assert a < b
        paired = _scalar(state, a, b)
        verdicts.add(quad is None)
        if quad is None:
            assert paired is None
        else:
            assert paired == (shared, starting_at(quad, min(quad)))
    assert verdicts == {False, True}


@pytest.mark.parametrize("order", (0, 1, 2))
@pytest.mark.parametrize("flip", (False, True))
def test_the_quad_does_not_depend_on_how_the_triangles_are_written(order, flip):
    state = _pair(((0, 0), (1, 0), (1.1, 1), (0, 1)), order=order, flip=flip)
    (key, (shared, quad)), = pair_table(state).items()
    assert (key, shared, starting_at(quad, 0)) == ((4, 9), (0, 2), (0, 1, 2, 3))


def _rhombus(angle):
    x, y = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return ((0.0, 0.0), (1.0, 0.0), (1.0 + x, y), (x, y))


def _kite(angle):
    """One corner of ``angle`` degrees at node 1, the others well inside the limits."""
    half = math.radians(angle / 2.0)
    return ((-math.sin(half), 0.0), (0.0, -math.cos(half)), (math.sin(half), 0.0), (0.0, 1.0))


_LIMIT = table_module.QUAD_FIRST_Q4_POLICY


@pytest.mark.parametrize("shape, limit, inside", (
    (lambda value: ((0, 0), (value, 0), (value, 1), (0, 1)), _LIMIT.maximum_aspect_ratio, -1),
    (_kite, _LIMIT.maximum_angle, -1),
    (_rhombus, max(_LIMIT.minimum_angle, 180.0 - _LIMIT.maximum_angle), 1),
))
def test_pairs_at_a_limit_are_left_to_the_scalar_code(shape, limit, inside):
    assert pair_table(_pair(shape(limit))) == {}
    for step in (1e-12, 1e-6, 1e-3):
        for side in (inside, -inside):
            state = _pair(shape(limit * (1.0 + side * step)))
            decided = pair_table(state).get((4, 9))
            if step < 1e-9:
                assert decided is None
            else:
                assert (decided[1] is not None) == (side == inside)
                assert (_scalar(state, 4, 9) is not None) == (side == inside)


@pytest.mark.parametrize("scale", (1e-160, 1e-101, 1e101, 1e160))
def test_extreme_lengths_are_left_to_the_scalar_code(scale):
    square = ((0, 0), (scale, 0), (scale, scale), (0, scale))
    calls = []
    for mode in ("raise", "call"):  # set by the caller; the scalar code never reads it
        with np.errstate(all=mode, call=lambda *seen: calls.append(seen)):
            assert pair_table(_pair(square)) == {}
    assert calls == []


@pytest.mark.parametrize("lift", (1e-100, 1e-320))
def test_a_nearly_level_edge_is_still_decided(lift):
    """The scalar pair test uses ``math.hypot``, which reports no underflow."""
    for length, admissible in ((2.0, True), (12.0, False)):
        state = _pair(((0, 0), (length, lift), (length, 1), (0, 1)))
        assert (pair_table(state)[4, 9][1] is not None) == admissible
        assert (_scalar(state, 4, 9) is not None) == admissible


def test_a_clockwise_or_folded_pair_is_left_to_the_scalar_code():
    square = ((0, 0), (1, 0), (1, 1), (0, 1))
    assert pair_table(_pair(square[::-1])) == {}
    # Both triangles on the same side of the shared edge.
    folded = QuadMeshState(
        dict(enumerate(((0, 0), (1, 0), (0.4, 1), (0.6, 2)))), {0: (0, 1, 2), 1: (0, 1, 3)})
    assert pair_table(folded) == {}
    twice = QuadMeshState(dict(enumerate(square[:3])), {0: (0, 1, 2), 1: (0, 2, 1)})
    assert pair_table(twice) == {} and _scalar(twice, 0, 1) is None


def _counting(monkeypatch):
    calls, real = [], front.make_quad

    def spy(view, raw):
        calls.append(tuple(raw))
        return real(view, raw)

    monkeypatch.setattr(front, "make_quad", spy)
    monkeypatch.setattr(mcf_seed, "make_quad", spy)
    return calls


def test_a_protected_diagonal_is_read_when_the_pair_is_used(monkeypatch):
    state = _pair(((0, 0), (1, 0), (1, 1), (0, 1)))
    assert mcf_seed._pair_graph(state)[1] == {(4, 9): ((0, 2), (0, 1, 2, 3))}
    kept = state._pair_table
    with state.transaction() as tx:
        tx.protect_edge(0, 2)
        tx.commit()
    assert state._pair_table is kept
    assert mcf_seed._pair_graph(state)[1] == {}


def test_the_front_step_does_not_pair_across_a_protected_diagonal():
    square = dict(enumerate(((0, 0), (1, 0), (1, 1), (0, 1))))
    state = QuadMeshState(square, {4: (0, 1, 2), 9: (0, 2, 3)}, initial_front=((0, 1),))
    table = pair_table(state)
    assert table[4, 9] == ((0, 2), (2, 3, 0, 1))
    with state.transaction() as tx:
        tx.protect_edge(0, 2)
        tx.commit()
    field = guidance.build_cross_field(state)
    before = state.digest()
    for pairs in (table, None):
        with pytest.raises(front.FrontNoCandidate, match="every candidate rejected"):
            guidance.front_step_guided(state, (0, 1), report=field, pairs=pairs)
    assert state.digest() == before


def test_only_commits_that_can_change_a_known_pair_drop_the_table():
    state = _grid(3, 1)
    table = pair_table(state)
    assert pair_table(state) is table

    a, b = next(key for key, (_edge, quad) in table.items() if quad is not None)
    with state.transaction() as tx:
        tx.remove_cell(a)
        tx.remove_cell(b)
        tx.allocate_cell(table[a, b][1], "Q4")
        tx.commit()
    assert pair_table(state) is table

    with state.transaction() as tx:
        tx.move_node(5, state.position(5))
    assert pair_table(state) is table  # rolled back
    with state.transaction() as tx:
        tx.move_node(5, state.position(5))
        tx.commit()
    assert state._pair_table is None

    pair_table(state)
    with state.transaction() as tx:
        tx.add_node(5, (1.2, 1.2))  # an id in use: this moves the node
        tx.commit()
    assert state.position(5) == (1.2, 1.2) and state._pair_table is None

    pair_table(state)
    cell, body = next((cell, body) for cell, body in state.cells.items()
                      if len(body) == 3 and not state.front & set(front.body_edges(body)))
    with state.transaction() as tx:
        tx.remove_cell(cell)
        tx.commit()
    table = state._pair_table
    assert table is not None
    with state.transaction() as tx:
        tx.add_cell(cell, body, "T3")  # the id of a removed cell comes back
        tx.commit()
    assert state._pair_table is None


def _front(monkeypatch, state, check=None):
    monkeypatch.setattr(driver, "PlanarQuadSeed", SimpleNamespace)
    result = driver.run_planar_quad_driver(SimpleNamespace(state=state), QuadMeshingOptions(cancellation_interval=4),
                                           cancellation_check=check)
    return result.report, state.snapshot()


@pytest.mark.parametrize("seed", range(4))
def test_graph_and_front_match_the_scalar_code(monkeypatch, seed):
    def run():
        state, polls = _grid(9, seed, 0.3), []
        adjacency, pairs = mcf_seed._pair_graph(state, polls.append)
        return ({key: sorted(value) for key, value in adjacency.items()}, list(adjacency),
                list(pairs.items()), *_front(monkeypatch, state, polls.append), polls)

    calls = _counting(monkeypatch)
    with np.errstate(all="raise"):  # the caller's choice must not reach the batch
        batched = run()
    used = len(calls)
    assert batched[-1].count("quad-first:driver-iteration") > 2
    calls.clear()
    with monkeypatch.context() as patch:
        for module in (mcf_seed, driver):
            patch.setattr(module, "pair_table", lambda state: {})
        assert run() == batched
    assert used * 4 < len(calls)


@pytest.mark.parametrize("position", ((2.0, 0.9), (1.2, 0.1)))
def test_the_graph_reads_the_live_table(position):
    """A node moved from a cancellation poll is judged where it is now."""
    state = _pair(((0, 0), (1, 0), (1, 1), (0, 1)))
    polls = []

    def move(label):
        polls.append(label)
        if label == "quad-first:pair-graph":
            with state.transaction() as tx:
                tx.move_node(1, position)
                tx.commit()

    paired = mcf_seed.pair_complete_seed(state, move)
    scalar = mcf_seed._pair_quad(_pair(((0, 0), position, (1, 1), (0, 1))), 4, 9)
    assert paired == (scalar is not None) == (position == (1.2, 0.1))
    assert polls[0] == "quad-first:pair-graph" and (len(polls) > 1) == bool(paired)


def _commit(state, change):
    with state.transaction() as tx:
        if change == "move":
            tx.move_node(1, (2.0, 0.9))
        elif change == "protect":
            tx.protect_edge(0, 2)
        else:
            tx.remove_cell(4)
            tx.remove_cell(9)
            if change == "replace":
                tx.allocate_cell((0, 1, 2, 3), "Q4")
        tx.commit()


@pytest.mark.parametrize("change", ("move", "protect", "remove", "replace"))
def test_a_commit_during_a_poll_leaves_the_rest_to_the_scalar_code(monkeypatch, change):
    """Same outcome, refusal text and polls as without a table, whatever was committed."""
    def run():
        state, polls = _pair(((0, 0), (1, 0), (1, 1), (0, 1))), []

        def check(label):
            polls.append(label)
            if len(polls) == 1:
                _commit(state, change)

        try:
            outcome = mcf_seed.pair_complete_seed(state, check)
        except MeshError as error:
            outcome = f"{type(error).__name__}: {error}"
        return outcome, polls, state.snapshot()

    with monkeypatch.context() as patch:
        patch.setattr(mcf_seed, "pair_table", lambda state: {})
        scalar = run()
    assert run() == scalar
    assert ("cell 4 does not exist" in str(scalar[0])) == (change in ("remove", "replace"))


def test_the_front_reads_the_live_table(monkeypatch):
    """A commit that drops the table also stops the front from using it."""
    given, real = [], driver.front_step_guided

    def spy(state, edge, **options):
        given.append(options["pairs"])
        made = real(state, edge, **options)
        state._pair_table = None
        return made

    monkeypatch.setattr(driver, "front_step_guided", spy)
    _front(monkeypatch, _grid(5, 2, 0.1))
    first_none = given.index(None)
    assert first_none >= 1 and given[first_none:] == [None] * (len(given) - first_none)


def test_the_front_drops_the_table_when_it_is_done(monkeypatch):
    state = _grid(4, 3)
    _front(monkeypatch, state)
    assert state._pair_table is None
