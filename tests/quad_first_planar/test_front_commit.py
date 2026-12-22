"""The direct front commit and the candidate edge reads against the general code."""
from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

from anymesher.errors import MeshError
from anymesher.quad import driver, guidance
from anymesher.quad._pair_table import pair_table
from anymesher.quad.journal import Transaction
from anymesher.quad.options import QuadMeshingOptions
from anymesher.quad.state import Delta, QuadMeshState, View


def _grid(count, seed, jitter=0.3, **options):
    """Jittered squares cut on random diagonals; the front starts on the lower side."""
    rng, nodes, cells = random.Random(seed), {}, {}
    row = count + 1
    for j in range(row):
        for i in range(row):
            free = 0 < i < count and 0 < j < count
            nodes[j * row + i] = tuple(
                value + (rng.uniform(-jitter, jitter) if free else 0.0) for value in (i, j))
    for j in range(count):
        for i in range(count):
            a = j * row + i
            b, c, d = a + 1, a + row + 1, a + row
            for body in ((a, b, c), (a, c, d)) if rng.random() < 0.5 else ((a, b, d), (b, c, d)):
                turn = rng.randrange(3)
                cells[len(cells)] = body[turn:] + body[:turn]
    front = [(node, node + 1) for node in range(count)]
    return QuadMeshState(nodes, cells, initial_front=front, **options)


def _internals(state):
    """Everything the state holds, with the order of every dictionary and set."""
    ordered = lambda value: list(value) if isinstance(value, set) else value
    return {
        name: [(key, ordered(item)) for key, item in value.items()] if isinstance(value, dict)
        else ordered(value)
        for name, value in vars(state).items() if name not in ("_is_cancelled", "_pair_table")
    }


@pytest.fixture
def transactions(monkeypatch):
    made, real = [], Transaction.__init__

    def spy(self, base):
        made.append(base)
        real(self, base)

    monkeypatch.setattr(Transaction, "__init__", spy)
    return made


@pytest.mark.parametrize("seed", range(6))
def test_the_front_leaves_the_same_state_as_with_transactions(monkeypatch, transactions, seed):
    monkeypatch.setattr(driver, "PlanarQuadSeed", SimpleNamespace)

    def run(**options):
        transactions.clear()
        state, polls = _grid(9, seed, **options), []
        report = driver.run_planar_quad_driver(
            SimpleNamespace(state=state), QuadMeshingOptions(cancellation_interval=3),
            cancellation_check=polls.append).report
        return (report, polls, _internals(state)), len(transactions), report.guided_accepts

    direct, few, accepts = run()
    general, many, _ = run(is_cancelled=lambda: False)
    assert direct == general
    assert accepts > 10 and many - few == accepts


def _square(**options):
    """Two T3 cells on the diagonal 0-2, with a T3 cell on each other side."""
    nodes = {0: (0, 0), 1: (1, 0), 2: (1, 1), 3: (0, 1), 4: (0.5, -1), 5: (2, 0.5), 6: (0.5, 2)}
    cells = {0: (0, 1, 2), 1: (0, 2, 3), 2: (4, 1, 0), 3: (1, 5, 2), 4: (3, 2, 6)}
    return QuadMeshState(nodes, cells, initial_front=((0, 3),), **options)


def _step(state):
    field = guidance.build_cross_field(state)
    try:
        return guidance.front_step_guided(state, (0, 3), report=field)
    except MeshError as error:
        return f"{type(error).__name__}: {error}"


def test_a_plain_step_needs_no_transaction(transactions):
    direct, general = _square(), _square(is_cancelled=lambda: False)
    assert _step(direct) == _step(general) == (5, (0, 1, 2, 3))
    assert transactions == [general]
    assert _internals(direct) == _internals(general)
    assert direct.front == {(0, 1), (1, 2), (2, 3)}
    assert direct.generation == 1 and direct.next_cell_id == 6
    # Both routes share the code that rebuilds the incidence, so its order is written out.
    assert list(direct._edge_to_cells) == [
        (0, 1), (1, 2), (2, 3), (1, 4), (0, 4), (1, 5), (2, 5), (2, 6), (3, 6), (0, 3)]
    assert list(direct._cells) == [2, 3, 4, 5] and direct.cell(5) == (0, 1, 2, 3)


def test_the_direct_step_keeps_the_pair_table():
    state = _square()
    table = pair_table(state)
    assert _step(state) == (5, (0, 1, 2, 3)) and state._pair_table is table


class _Other(QuadMeshState):
    pass


def _duplicate(state):
    state._put_cell(9, (1, 2, 3, 0), "Q4")


def _bit(state):
    state._front_bits.add(((0, 3), 0))


def _protect(state):
    state._prot_edges.add((0, 2))


@pytest.mark.parametrize("change", (_duplicate, _bit, _protect, None))
def test_steps_a_transaction_could_refuse_are_left_to_it(change):
    state = _square() if change else _Other(*(getattr(_square(), name) for name in ("nodes", "cells")))
    if change:
        change(state)
    before = _internals(state)
    assert state._merge_pair(0, 1, (0, 1, 2, 3)) is None
    assert _internals(state) == before
    assert _square()._merge_pair(0, 1, (0, 1, 2, 3)) == 5


def test_a_refused_step_reads_the_same(transactions):
    for change, text in ((_duplicate, "MeshError: duplicate cell body shared by 9 and 5"),
                         (_bit, "MeshError: bit edge (0, 3) is not a front edge")):
        state = _square()
        change(state)
        before = _internals(state)
        assert _step(state) == text
        assert _internals(state) == before


def test_a_side_with_two_other_triangles_is_not_a_front_edge():
    made = []
    for options in ({}, {"is_cancelled": lambda: False}):
        base = _square()
        state = QuadMeshState({**base.nodes, 7: (3, 1)}, {**base.cells, 5: (1, 7, 2)},
                              initial_front=((0, 3),), **options)
        assert _step(state) == (6, (0, 1, 2, 3))
        assert state.front == {(0, 1), (2, 3)}
        made.append(_internals(state))
    assert made[0] == made[1]


def test_a_protected_side_does_not_stop_the_direct_step(transactions):
    direct = _square(protected_edges=((1, 2),), protected_nodes=(0, 1))
    general = _square(protected_edges=((1, 2),), protected_nodes=(0, 1), is_cancelled=lambda: False)
    assert _step(direct) == _step(general)
    assert transactions == [general] and _internals(direct) == _internals(general)


def _edge_cells_by_map(view, k):
    inc = set(view.base.edge_cells(k))
    for cid, sign in view.delta.touched_map(view.base).get(k, {}).items():
        (inc.add if sign > 0 else inc.discard if sign < 0 else lambda _cid: None)(cid)
    return tuple(sorted(inc))


@pytest.mark.parametrize("seed", range(8))
def test_candidate_edge_reads_match_the_map_of_staged_changes(seed):
    rng, state = random.Random(seed), _grid(4, seed)
    nodes, ids = sorted(state.nodes), sorted(state.cells)
    pairs = [(a, b) for a in nodes for b in nodes if a < b]
    changed = 0
    for _ in range(12):
        delta = Delta(remove_cells=set(rng.sample(ids + [97, 98], rng.randrange(5))))
        for _ in range(rng.randrange(1, 5)):
            # New ids, ids of resident cells, and ids that are removed as well.
            cid = rng.choice([97, 98, 99, rng.choice(ids), *delta.remove_cells])
            source = list(state.cell(rng.choice(ids)))
            body = source if rng.random() < 0.4 else rng.sample(nodes, rng.choice((3, 4)))
            delta.add_cells[cid] = tuple(body)
        view = View(state, delta)
        for k in pairs:
            assert view.edge_cells(k) == view.edge_cells(k[::-1]) == _edge_cells_by_map(view, k)
            changed += view.edge_cells(k) != state.edge_cells(k)
    assert changed > 20


def test_reads_still_refuse_what_they_refused():
    state = _square()
    for bad in (True, 1.0, "1"):
        with pytest.raises(MeshError, match="node must be an integer"):
            state.position(bad)
    with pytest.raises(MeshError, match="node 77 is not a live node in this state"):
        state.position(77)
    assert state.edge_cells((0, 2)) == (0, 1) and state.edge_cells((5, 6)) == ()
