"""Mutation, projection and explicit constraint coverage for fitted UV grids."""
from math import dist

import pytest

from anygeometry import to_dict
from anymesher import MeshError, generate_hybrid_mesh_result
from anymesher.quad.domain import ConicalQuadDomain
from test_trimmed_surface_grid import _trimmed


def test_cone_projects_boundary_once_and_checks_final_midsides(monkeypatch):
    m, face, _ = _trimmed("cone")
    rows = []
    project = ConicalQuadDomain.project_many

    def observe(self, points):
        result = project(self, points)
        rows.extend(tuple(p) for p in points)
        return result

    monkeypatch.setattr(ConicalQuadDomain, "project_many", observe)
    mesh = generate_hybrid_mesh_result(
        m, target_size=.3, element_policy="all-quad", order="quadratic").mesh
    boundary = {n for chain in mesh.nodes_of_edge.values() for n in chain}
    for chain in mesh.nodes_of_edge.values():
        for n in chain[::2]:
            assert sum(dist(p, mesh.nodes[n]) < 1.e-12 for p in rows) == 1
    mids = {n for e in mesh.elements_of_face[face] for n in mesh.quads[e][4:]} - boundary
    assert mids and {tuple(mesh.nodes[n]) for n in mids} <= set(rows)


def test_stale_surface_grid():
    m, _, _ = _trimmed("coons")
    seen = []

    def mutate(stage):
        if stage == "quad-first:surface-stations" and not seen:
            seen.append(stage)
            m.add_point(20., 19., 18.)

    with pytest.raises((MeshError, RuntimeError), match="stale|revision|changed"):
        generate_hybrid_mesh_result(m, target_size=.23, element_policy="all-quad",
                                    cancellation_check=mutate)
    assert seen


def test_required_counts_precede_surface_grid():
    m, f, _ = _trimmed("ruled")
    before = to_dict(m)
    seen = set()
    # Odd parity on fixed loops is infeasible. An optional fit cannot
    # replace those stations or erase the reason for the refusal.
    locked = dict.fromkeys(m.edges, 4)
    locked[m.faces[f].holes[0][0].edge] = 3
    with pytest.raises(MeshError, match="odd fixed boundary"):
        generate_hybrid_mesh_result(m, target_size=.23, overrides=locked,
                                    element_policy="all-quad", cancellation_check=seen.add)
    assert "quad-first:surface-sizing" not in seen and before == to_dict(m)
