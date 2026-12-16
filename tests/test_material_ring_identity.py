"""The ring proposal follows exact chain IDs through loop permutations."""
import numpy as np
import pytest

from anymesher._material_rings import MaterialRings


def _inputs():
    # Both are positive in this array. The emitted hole runs clockwise.
    points = np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.],
                       [.25, .25], [.75, .25], [.75, .75], [.25, .75]])
    cells = tuple((i, (i+1)%4, 4+(i+1)%4, 4+i) for i in range(4))
    boundary = tuple((i, i%2 == 0, 2) for i in range(8))
    chains = {}
    for i, forward, _ in boundary:
        pair = [100+i, 100+(i//4)*4+(i+1)%4]
        chains[i] = pair if forward else pair[::-1]
    plan = MaterialRings(points, cells, boundary)
    order = [2, 3, 0, 1, 6, 5, 4, 7]
    rings = [points[order[:4]], points[order[4:]]]
    protected = {row: 100+index for row, index in enumerate(order)}
    return plan, rings, protected, chains


def test_registry_rotation_and_reversal():
    plan, rings, protected, chains = _inputs()
    coverage, state = plan.seed(rings, protected, chains, None)
    assert np.array_equal(coverage.points, np.vstack(rings))
    for index, cell in state.cells.items():
        assert tuple(protected[row]-100 for row in cell) == plan.cells[index]


@pytest.mark.parametrize("mutation", ["unknown", "extra", "missing", "duplicate", "moved", "other-end"])
def test_reject_altered_boundary(mutation):
    plan, rings, protected, chains = _inputs()
    if mutation == "other-end":
        chains[0][1] = chains[4][0]
    elif mutation == "unknown":
        chains[1][0] = 200
    elif mutation == "extra":
        chains[2].insert(1, 203)
    elif mutation == "missing":
        chains.pop(1)
    elif mutation == "duplicate":
        chains[4][0] = chains[6][0]
    else:
        rings[1][0] += .001
    assert plan.seed(rings, protected, chains, None) is None
