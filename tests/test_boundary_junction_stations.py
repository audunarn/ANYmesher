"""Boundary junctions with no independent size request."""

import numpy as np
import pytest

from anygeometry.structural import JunctionKind, JunctionMemberUse, ParameterRange
from anymesher.mapped import generate_mesh
from anymesher.meshing_view import GeometryMeshingView
from anymesher.structural_pipeline import StructuralMeshingPipeline
from test_entity_sizing import _bottom_edge, _plate, _referenced


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("station", [.25, .3125, .37])
def test_junction_on_boundary_without_sizing(order, station):
    geometry, face = _plate()
    geometry.add_sheet((face,))
    edge = _bottom_edge(geometry, face)
    boundary = geometry.add_member((edge,))
    start, end = geometry.add_points(((4.*station, 0., 0.), (4.*station, -1., 0.)))
    branch = geometry.add_line(start, end)
    member = geometry.add_member((branch,))
    geometry.add_junction(JunctionKind.CROSSING, (
        JunctionMemberUse(boundary, ParameterRange.point(station)),
        JunctionMemberUse(member, ParameterRange.point(0.)),
    ))
    mesh = generate_mesh(geometry, target_size=.5, order=order, beam_edges=[edge, branch])
    pipeline = StructuralMeshingPipeline(
        GeometryMeshingView(geometry), overlap_policy="connect_declared", mutation_policy="working_copy",
    )
    assert not pipeline.apply_connectivity(mesh).issues
    node = mesh.beams[mesh.elements_of_edge[branch][0]][0]
    spans = mesh.elements_of_edge[edge]
    assert len(spans) == (8 if station == .25 else 9)
    assert node in {mesh.beams[e][0] for e in spans}
    np.testing.assert_allclose(mesh.nodes[node], [4.*station, 0., 0.], rtol=0., atol=1.e-12)
    assert set(mesh.nodes) == _referenced(mesh)
