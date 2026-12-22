"""Node moves are re-validated locally with the verdict of the full validation."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from anygeometry import GeometryModel, punch_hole

import anymesher.quad.optimize as optimize
import anymesher.quad.validate as validate
from anymesher.errors import MeshError
from anymesher.quad.driver import run_planar_quad_driver
from anymesher.quad.options import QuadMeshingOptions
from anymesher.quad.seed import build_planar_quad_seed
from anymesher.quad.state import QuadMeshState
from anymesher.quad.validate import PlanarMoveCheck, validate_planar_quad_result

RULE = dict(t3_minimum_angle=15.0, t3_angle_action="error")


def _state(hole=True, size=0.4):
    geometry = GeometryModel()
    corners = geometry.add_points(((0, 0, 0), (6, 0.5, 0), (7, 4, 0), (0, 5, 0)))
    face = geometry.add_face(geometry.add_polyline(corners, close=True), surface=None)
    if hole:
        face, _ = punch_hole(geometry, face, (2.5, 2.3, 0.0), 0.8)
    seed = build_planar_quad_seed(geometry, face, size)
    return run_planar_quad_driver(seed, QuadMeshingOptions(max_local_optimizations=0)).state


def _grid(count=6):
    nodes = {i * count + j: (float(i), float(j)) for i in range(count) for j in range(count)}
    cells = {}
    for i in range(count - 1):
        for j in range(count - 1):
            a = i * count + j
            cells[len(cells)] = (a, a + count, a + count + 1, a + 1)
    return QuadMeshState(nodes, cells)


@pytest.fixture
def sizes(monkeypatch):
    """Number of cells in each call of the full validator."""
    seen, real = [], validate.validate_planar_quad_result

    def spy(state, **options):
        seen.append(len(state.cells))
        return real(state, **options)

    monkeypatch.setattr(validate, "validate_planar_quad_result", spy)
    return seen


def _full(view, **rule):
    try:
        validate_planar_quad_result(view, **(rule or RULE))
    except MeshError:
        return False
    return True


def _local(check, view):
    try:
        check(view)
    except MeshError:
        return False
    return True


@pytest.mark.parametrize("action", ("error", "warning"))
@pytest.mark.parametrize("hole", (False, True))
def test_verdicts_match_the_full_validation_along_a_random_walk(sizes, hole, action):
    state = _state(hole)
    rule = dict(t3_minimum_angle=15.0, t3_angle_action=action)
    check = PlanarMoveCheck(state, **rule)
    rng = np.random.default_rng(20261222)
    free = [node for node in sorted(state.nodes) if not state.is_protected_node(node)]
    verdicts = {True: 0, False: 0}
    for step in range(150):
        tx = state.transaction()
        for node in rng.choice(free, size=int(rng.integers(1, 4)), replace=False).tolist():
            x, y = state.position(node)
            dx, dy = rng.normal(scale=rng.choice((0.01, 0.1, 0.4)), size=2)
            tx.move_node(node, (x + float(dx), y + float(dy)))
        expected = _full(tx.view, **rule)
        before = len(sizes)
        assert _local(check, tx.view) is expected
        if verdicts[True]:
            assert max(sizes[before:]) < len(state.cells) / 2
        verdicts[expected] += 1
        if expected:
            tx.commit()
            check.committed()
        else:
            tx.rollback()
    assert min(verdicts.values()) > 20


def test_a_defect_elsewhere_keeps_every_candidate_refused(sizes):
    state = _grid()
    state._pos[7] = (2.5, 2.5)  # folds the cells around node 7
    check = PlanarMoveCheck(state, **RULE)
    for _ in range(3):
        tx = state.transaction()
        tx.move_node(28, (4.01, 4.0))
        assert not _local(check, tx.view) and not _full(tx.view)
        tx.rollback()
    assert sizes == [25] * 3


def _move(state, check, node, point, commit=True):
    tx = state.transaction()
    tx.move_node(node, point)
    check(tx.view)
    if commit:
        tx.commit()
        check.committed()
    else:
        tx.rollback()


def test_only_a_passing_committed_candidate_is_built_on(sizes):
    state = _grid()
    check = PlanarMoveCheck(state, **RULE)
    _move(state, check, 7, (1.01, 1.0), commit=False)
    _move(state, check, 7, (1.01, 1.0))
    _move(state, check, 28, (4.01, 4.0))
    assert sizes == [25, 25, 4]
    # Another writer makes the known generation stale.
    with state.transaction() as tx:
        tx.move_node(14, (2.01, 2.0))
        tx.commit()
    _move(state, check, 28, (4.0, 4.0), commit=False)
    # A commit that was not the candidate just checked is not trusted either.
    for node in (14, 21):
        with state.transaction() as tx:
            tx.move_node(node, (state.position(node)[0], state.position(node)[1] + 0.01))
            tx.commit()
    check.committed()
    _move(state, check, 28, (4.0, 4.0))
    assert sizes == [25, 25, 4, 25, 25]


def test_a_refused_candidate_is_never_recorded_as_resident(sizes):
    state = _grid()
    check = PlanarMoveCheck(state, **RULE)
    with state.transaction() as tx:
        tx.move_node(7, (2.5, 2.5))
        assert not _local(check, tx.view)
        tx.commit()
    check.committed()
    with state.transaction() as tx:
        tx.move_node(28, (4.01, 4.0))
        assert not _local(check, tx.view)
    assert sizes == [25, 25]


def test_edited_connectivity_gets_the_full_validation(sizes):
    state = _grid()
    check = PlanarMoveCheck(state, **RULE)
    _move(state, check, 7, (1.01, 1.0))
    with state.transaction() as tx:
        body = state.cell(24)
        tx.remove_cell(24)
        tx.allocate_cell((body[1], body[2], body[0]), "T3")
        tx.allocate_cell((body[2], body[3], body[0]), "T3")
        tx.move_node(28, (4.01, 4.0))
        check(tx.view)
    with state.transaction() as tx:
        tx.allocate_cell((0, 1, 2, 3), "Q4")
        assert not _local(check, tx.view)
    assert sizes == [25, 26, 26]


def test_a_view_of_another_state_is_never_checked_locally(sizes):
    state, other = _grid(), _grid()
    check = PlanarMoveCheck(state, **RULE)
    _move(state, check, 7, (1.01, 1.0))
    other._pos[7] = (2.5, 2.5)
    with other.transaction() as tx:
        tx.move_node(28, (4.01, 4.0))
        assert not _local(check, tx.view)
    assert sizes == [25, 25]


class _AlwaysFull:
    """The validation after every move, as before."""

    def __init__(self, state, **rule):
        self.rule = rule

    def __call__(self, view):
        validate_planar_quad_result(view, **self.rule)

    def committed(self):
        pass


def _optimized(monkeypatch, check, seed, cancel_at=None, smooth=False, **rule):
    """Optimize with a stand-in worker that proposes good, bad and folded moves."""
    rng = np.random.default_rng(seed)

    def solve(spec, *, worker, timeout):
        x, y = spec.nx[spec.free[0]], spec.ny[spec.free[0]]
        dx, dy = rng.normal(scale=rng.choice((0.02, 0.15, 0.3)), size=2)
        return SimpleNamespace(status="CONVERGED", objective_initial=2.0, objective_final=1.0,
                               free_final=((x + float(dx), y + float(dy)),))

    monkeypatch.delenv("ANYMESH_Q5_DISABLE_WORKER", raising=False)
    monkeypatch.setattr(optimize, "PlanarMoveCheck", check)
    monkeypatch.setattr(optimize, "_resolve_worker", lambda *_: "stand-in")
    monkeypatch.setattr(optimize, "solve_q5_patch", solve)
    monkeypatch.setattr(optimize, "is_valid_patch", lambda *_: True)
    polls = []

    def poll(stage):
        polls.append(stage)
        if len(polls) == cancel_at:
            raise MeshError("cancelled")

    domain = None
    if smooth:
        geometry = GeometryModel()
        corners = geometry.add_points(((0, 0, 0), (6, 0.5, 0), (7, 4, 0), (0, 5, 0)))
        face = geometry.add_face(geometry.add_polyline(corners, close=True), surface=None)
        from anymesher.quad.domain import PlanarQuadDomain
        domain = PlanarQuadDomain.from_geometry(geometry, face)
    state = _state()
    try:
        made = optimize.optimize_quad_state(
            state, target_size=0.4, max_local_optimizations=8, cancellation_check=poll,
            domain=domain, linear_transition_quality=smooth, **rule).to_dict()
    except MeshError as error:
        made = str(error)
    return made, state.snapshot(), polls


@pytest.mark.parametrize("smooth", (False, True))
@pytest.mark.parametrize("cancel_at", (None, 2, 5))
def test_the_optimizer_matches_validating_every_move_in_full(monkeypatch, smooth, cancel_at):
    seen = set()
    for seed in range(6):
        with monkeypatch.context() as patch:
            old = _optimized(patch, _AlwaysFull, seed, cancel_at, smooth)
        with monkeypatch.context() as patch:
            new = _optimized(patch, PlanarMoveCheck, seed, cancel_at, smooth)
        assert new == old
        if cancel_at is None:
            seen.update(old[0]["worker_statuses"])
            if smooth:
                seen.add(old[0]["transition_quality"]["status"])
    if cancel_at is None:
        assert {"CONVERGED", "REJECTED_NON_SIMPLE_Q4"} <= seen


def test_the_optimizer_validates_one_face_in_full_with_the_requested_rule(monkeypatch):
    calls, real = [], validate.validate_planar_quad_result

    def spy(state, **options):
        calls.append([len(state.cells), options, False])
        report = real(state, **options)
        calls[-1][2] = True
        return report

    monkeypatch.setattr(validate, "validate_planar_quad_result", spy)
    rule = dict(t3_minimum_angle=12.0, t3_angle_action="warning")
    made, snapshot, _ = _optimized(monkeypatch, PlanarMoveCheck, 1, **rule)
    total = len(snapshot["cells"])
    assert made["applied"] >= 3 and len(calls) >= made["applied"]
    # In full up to and including the first valid move, locally from then on.
    first = next(index for index, (_, _, valid) in enumerate(calls) if valid)
    assert all(count == total for count, _, _ in calls[:first + 1])
    assert first + 1 < len(calls) and all(count < 10 for count, _, _ in calls[first + 1:])
    assert all(options == rule for _, options, _ in calls)


@pytest.mark.parametrize("refused", (False, True))
def test_the_transition_pass_is_validated_around_its_own_moves(monkeypatch, refused):
    calls, real = [], validate.validate_planar_quad_result

    def spy(state, **options):
        calls.append(sorted(state.cells))
        if refused and len(calls) == last:
            raise MeshError("refused")
        return real(state, **options)

    monkeypatch.setattr(validate, "validate_planar_quad_result", spy)
    last = None
    made, snapshot, _ = _optimized(monkeypatch, PlanarMoveCheck, 1, smooth=True)
    transition = made["transition_quality"]
    assert made["applied"] and transition["status"] == "APPLIED"
    moved = set(transition["moved_node_ids"])
    assert calls[-1] == [cell for cell, body in snapshot["cells"].items() if moved & set(body)]
    if refused:
        last = len(calls)
        calls.clear()
        again, kept, _ = _optimized(monkeypatch, PlanarMoveCheck, 1, smooth=True)
        assert again["transition_quality"]["status"] == "REJECTED_VALIDATION"
        assert kept["generation"] == snapshot["generation"] - 1


@pytest.mark.parametrize("disabled", (False, True))
def test_scoring_stops_once_the_missing_worker_decides_the_report(monkeypatch, disabled):
    from anymesher.quad.quad_tinyad_worker import WorkerNotFoundQ5
    state, scored, resolved = _state(), [], []
    energy = optimize._patch_energy
    monkeypatch.setattr(optimize, "_patch_energy", lambda spec: scored.append(1) or energy(spec))

    def missing(*_):
        resolved.append(1)
        raise WorkerNotFoundQ5("no worker")

    monkeypatch.setattr(optimize, "_resolve_worker", missing)
    if disabled:
        monkeypatch.setenv("ANYMESH_Q5_DISABLE_WORKER", "1")
    else:
        monkeypatch.delenv("ANYMESH_Q5_DISABLE_WORKER", raising=False)
    eligible = sum(optimize._eligible(state, node) for node in state.nodes)
    report = optimize.optimize_quad_state(state, target_size=0.4, max_local_optimizations=8)
    assert (report.status, report.eligible_nodes, report.budget) == ("UNAVAILABLE_SKIPPED", eligible, 8)
    assert eligible > 20 and len(scored) == 1 and len(resolved) == (0 if disabled else 1)


@pytest.mark.parametrize("refuse_at", (None, 1, 9))
def test_the_size_field_is_still_read_at_every_eligible_node(monkeypatch, refuse_at):
    """Its refusals, such as a NumPy error the caller asked for, do not depend on the worker."""
    monkeypatch.setenv("ANYMESH_Q5_DISABLE_WORKER", "1")
    state, read = _state(), []

    class Field:
        def size_at(self, point):
            read.append(point)
            if len(read) == refuse_at:
                raise FloatingPointError("overflow")
            return np.array([0.4])

    class Domain:
        def lift(self, point):
            return point

    options = dict(target_size=0.4, max_local_optimizations=8, size_field=Field(), domain=Domain())
    expected = [state.position(node) for node in sorted(state.nodes) if optimize._eligible(state, node)]
    if refuse_at is None:
        assert optimize.optimize_quad_state(state, **options).eligible_nodes == len(expected)
        assert read == expected
    else:
        with pytest.raises(FloatingPointError):
            optimize.optimize_quad_state(state, **options)
        assert read == expected[:refuse_at]


def test_a_size_too_small_to_score_is_still_refused_without_a_worker(monkeypatch):
    monkeypatch.setenv("ANYMESH_Q5_DISABLE_WORKER", "1")
    sizes = iter([0.4, 1e-165])
    monkeypatch.setattr(optimize, "_local_h", lambda *_: next(sizes, 0.4))
    with pytest.raises(ZeroDivisionError):  # its square is zero
        optimize.optimize_quad_state(_state(), target_size=0.4, max_local_optimizations=8)


def test_a_missing_worker_is_not_reported_when_nothing_could_improve(monkeypatch):
    monkeypatch.setenv("ANYMESH_Q5_DISABLE_WORKER", "1")
    monkeypatch.setattr(optimize, "_patch_energy", lambda spec: 0.0)
    report = optimize.optimize_quad_state(_grid(), target_size=1.0, max_local_optimizations=8)
    assert (report.status, report.eligible_nodes) == ("NOIMPROVE", 16)
