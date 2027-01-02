"""Reference stresses for the plate joint tests: an independent two-dimensional calculation in plane strain.

It shares nothing with the mesher or with ANYsolid: rectangles with polynomials of degree four, graded towards every sharp corner,
numerical integration in 5 x 5 points and a direct solution. The same case is solved on four grids, each with half the element size of the one
before; the change in the last step, as a share of the stress
or of the applied stress if that is larger, is the stated error.

    python tools/plate_joint_reference.py            # prints tests/plate_joint_reference.json
"""
from __future__ import annotations

import json
import sys

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

E, NU, LOAD = 2.1e11, 0.3, 1.0e8       # Pa, -, Pa
HALF, DEPTH, DEGREE = 0.1, 1.0e-5, 4
READ_AT = 0.5, 1.5                     # thicknesses from the toe


def _basis(nodes, at):
    """Values and slopes of the Lagrange polynomials on ``nodes`` at the places ``at``: two arrays (place, polynomial)."""
    values = np.ones((len(at), len(nodes)))
    slopes = np.zeros_like(values)
    for i, a in enumerate(nodes):
        others = [b for j, b in enumerate(nodes) if j != i]
        values[:, i] = np.prod([(at - b) / (a - b) for b in others], axis=0)
        for k, c in enumerate(others):
            slopes[:, i] += np.prod([(at - b) / (a - b) for j, b in enumerate(others) if j != k], axis=0) / (a - c)
    return values, slopes


def _lines(fixed, corners, level):
    """Grid lines through ``fixed`` places, four times closer step by step towards each of ``corners``, then halved ``level`` times."""
    out = set(fixed)
    for a, b in zip(fixed, fixed[1:]):
        for c, d in ((a, b), (b, a)):
            if c in corners:
                out.update(c + (d - c) * 0.5 * 0.25 ** k for k in range(5))
    lines = np.array(sorted(out))
    for _ in range(level):
        lines = np.sort(np.concatenate([lines, (lines[1:] + lines[:-1]) / 2]))
    return lines


def solve(plates, level):
    """Stresses at the reading points. ``plates``: flange thickness, web thickness, whether the web goes on below (cross), and
    what is held: the two sides of the flange, or its underside."""
    tf, tw, cross, holds = plates
    y = _lines([-HALF, -tw / 2, tw / 2, HALF], {-HALF, -tw / 2, tw / 2, HALF}, level)
    z = _lines([-HALF, -tf / 2, tf / 2, HALF] if cross else [-tf / 2, tf / 2, HALF], {-tf / 2, tf / 2}, level)
    my, mz = (y[1:] + y[:-1]) / 2, (z[1:] + z[:-1]) / 2
    web = np.abs(my)[:, None] < tw / 2
    filled = (np.abs(mz)[None, :] < tf / 2) | web
    n = DEGREE + 1
    nodes = -np.cos(np.pi * np.arange(n) / DEGREE)
    gauss, weight = np.polynomial.legendre.leggauss(n)
    values, slopes = _basis(nodes, gauss)
    c = E / ((1 + NU) * (1 - 2 * NU))
    stiff = np.array([[c * (1 - NU), c * NU, 0], [c * NU, c * (1 - NU), 0], [0, 0, c * (1 - 2 * NU) / 2]])
    i, j = np.nonzero(filled)
    wide = (len(z) - 1) * DEGREE + 1
    a, b = (m.ravel() for m in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    numbers = (i[:, None] * DEGREE + a) * wide + j[:, None] * DEGREE + b
    used, numbers = np.unique(numbers, return_inverse=True)
    numbers = numbers.reshape(len(i), -1)
    hy, hz = np.diff(y)[i], np.diff(z)[j]

    def strain(along_y, along_z, by, bz):
        """Strain from the displacements (element, 3, 2 x nodes) where the two sets of values and slopes are taken."""
        dy = (along_y[1][a] * along_z[0][b])[None] * (2 / by)[:, None]
        dz = (along_y[0][a] * along_z[1][b])[None] * (2 / bz)[:, None]
        out = np.zeros((len(by), 3, 2 * len(a)))
        out[:, 0, 0::2], out[:, 1, 1::2], out[:, 2, 0::2], out[:, 2, 1::2] = dy, dz, dz, dy
        return out

    k = np.zeros((len(i), 2 * len(a), 2 * len(a)))
    for p in range(n):
        for q in range(n):
            g = strain((values[p], slopes[p]), (values[q], slopes[q]), hy, hz)
            k += np.einsum("eai,ab,ebj->eij", g, stiff, g, optimize=True) * (weight[p] * weight[q] * hy * hz / 4)[:, None, None]
    dofs = np.stack([2 * numbers, 2 * numbers + 1], axis=2).reshape(len(i), -1)
    size = 2 * len(used)
    matrix = coo_matrix((k.ravel(), (np.repeat(dofs, dofs.shape[1], axis=1).ravel(), np.tile(dofs, (1, dofs.shape[1])).ravel())),
                        shape=(size, size)).tocsc()
    force = np.zeros(size)
    over = weight @ values                                            # the integral of each polynomial
    for side, row in (1, len(z) - 2), (-1, 0):
        if side == -1 and not cross:
            continue
        for e in np.flatnonzero(j == row):
            at = np.flatnonzero(b == (DEGREE if side == 1 else 0))
            force[2 * numbers[e, at] + 1] += side * LOAD * hy[e] / 2 * over[a[at]]
    column, height = used // wide, used % wide
    held = np.flatnonzero(height == 0 if holds == "underside" else (column == 0) | (column == (len(y) - 1) * DEGREE))
    free = np.setdiff1d(np.arange(size), np.concatenate([2 * held, 2 * held + 1]))
    moved = np.zeros(size)
    moved[free] = splu(matrix[free][:, free], permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                       options=dict(SymmetricMode=True)).solve(force[free])

    def stress(py, pz):
        ey, ez = np.searchsorted(y, py) - 1, np.searchsorted(z, pz) - 1
        e = int(np.flatnonzero((i == ey) & (j == ez))[0])
        at = [np.array([2 * (p - line[m]) / (line[m + 1] - line[m]) - 1]) for p, line, m in ((py, y, ey), (pz, z, ez))]
        by, bz = (tuple(v[0] for v in _basis(nodes, place)) for place in at)
        return stiff @ strain(by, bz, hy[e:e + 1], hz[e:e + 1])[0] @ moved[dofs[e]]

    return dict(flange=[float(stress(tw / 2 + s * tf, tf / 2 - DEPTH)[0]) for s in READ_AT],
                web=[float(stress(tw / 2 - DEPTH, tf / 2 + s * tw)[1]) for s in READ_AT],
                work=float(force @ moved), unknowns=size)


def main(cases=(("t", (0.010, 0.008, False, "sides")), ("t_on_a_base", (0.010, 0.008, False, "underside")),
               ("cross", (0.010, 0.008, True, "sides")))):
    out = dict(made_by="tools/plate_joint_reference.py", elastic_modulus=E, poisson_ratio=NU, traction=LOAD, box_half=HALF, depth=DEPTH,
               read_at=READ_AT, loads="plane strain; the web is pulled at the box side(s), the flange held as named", cases={})
    for name, plates in cases:
        steps = [solve(plates, level) for level in range(4)]
        change = [max(abs(p - q) / max(abs(q), LOAD) for key in ("flange", "web") for p, q in zip(one[key], two[key])) for one, two in zip(steps, steps[1:])]
        out["cases"][name] = dict(flange_thickness=plates[0], web_thickness=plates[1], held=plates[3], **steps[-1], changes=change)
    return out


if __name__ == "__main__":
    json.dump(main(), sys.stdout, indent=1)
    print()
