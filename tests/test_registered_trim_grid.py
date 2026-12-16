"""Identity, orientation and fold guards on transfinite material grids."""
from types import SimpleNamespace

import numpy as np
import pytest

from anymesher._curved_tensor import registered_grid
from anymesher._parametric_tensor import ParametricTensorUnsupported


def data():
    outer = np.array([[0., 0.], [.5, .2], [1., 0.], [1., .5],
                      [1., 1.], [.5, 1.], [0., 1.], [0., .5]])
    rows = {i: 10+i for i in range(8)}
    chains = {1: [12, 11, 10], 2: [12, 13, 14], 3: [16, 15, 14], 4: [16, 17, 10]}
    loop = [SimpleNamespace(edge=i) for i in (4, 3, 2, 1)]
    return loop, chains, rows, outer


def test_reversed_sides_keep_rows_and_shift_interior():
    loop, chains, rows, outer = data()
    sides, grid = registered_grid(loop, chains, rows, outer)
    assert sides == [[0, 1, 2], [2, 3, 4], [4, 5, 6], [6, 7, 0]]
    assert np.allclose(grid[1, 1], [.5, .6], rtol=0., atol=1.e-15)
    for side, actual in zip(sides, (grid[:, 0], grid[-1], grid[::-1, -1], grid[0, ::-1])):
        assert np.array_equal(actual, outer[side])


@pytest.mark.parametrize("case", ["fold", "duplicate", "swap", "absent", "unequal"])
def test_reject_invalid_grid(case):
    loop, chains, rows, outer = data()
    if case == "fold":
        outer[1, 1] = 1.1
    elif case == "duplicate":
        rows[5] = rows[2]
    elif case == "swap":
        chains[1] = [10, 13, 12]
    elif case == "absent":
        chains.pop(4)
    else:
        rows[8] = 18
        outer = np.vstack((outer, [0., .25]))
        chains[4].insert(2, 18)
    with pytest.raises(ParametricTensorUnsupported):
        registered_grid(loop, chains, rows, outer)
