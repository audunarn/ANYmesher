"""Declared points preserve nonuniform shell spacing, including offset beams."""

import numpy as np
import pytest

from anygeometry.structural import AttachmentKind, AttachmentTargetKind, ParameterRange
from anymesher import MeshError, Refinement, generate_hybrid_mesh_result
from anymesher.meshing_view import GeometryMeshingView
from anymesher.quality import verify_mesh_quality
from anymesher.structural_pipeline import StructuralMeshingPipeline
from test_independent_arc_beams import _arc_case


def _graded_case():
    model, member, edge, options = _arc_case(offset=(.03, .02, .06))
    options["refinements"] = [Refinement(size=.17, radius=.36, center=(2., 0., 0.))]
    options["structural_preparation"] = False
    model.add_attachment(
        member, AttachmentKind.MEMBER_ON_FACE_BOUNDARY, AttachmentTargetKind.EDGE,
        edge, ParameterRange.point(.37), (ParameterRange.point(.63),),
    )
    return model, member, edge, options


def test_declared_point_preserves_grading():
    model, member, edge, options = _graded_case()
    result = generate_hybrid_mesh_result(model, **options)
    assert not result.connectivity.issues and verify_mesh_quality(result.mesh).ok
    mesh = result.mesh
    chain = mesh.nodes_of_edge[edge][::2]
    params = [model.closest_edge_point(edge, mesh.nodes[n])[1] for n in chain]
    assert np.ptp(np.diff(params)) > .01
    # The source endpoints are exact. Inverting their coordinates via
    # closest_edge_point can return a nearby interior parameter.
    params[0], params[-1] = 0., 1.
    expected = sorted([*params, .63])
    elements = mesh.elements_of_edge[edge]
    nodes = [mesh.beams[e][0] for e in elements] + [mesh.beams[elements[-1]][-1]]
    np.testing.assert_allclose([mesh.nodes[n] for n in nodes],
                               model.sample_edge(edge, expected) + options["beam_offsets"][edge],
                               rtol=0., atol=1.e-12)
    pipeline = StructuralMeshingPipeline(GeometryMeshingView(model), overlap_policy="connect_declared",
                                         mutation_policy="working_copy")
    assert pipeline._member_node(mesh, member, .37) == nodes[expected.index(.63)]


def test_declared_points_respect_division_bound(monkeypatch):
    import anymesher._independent_beams as beams

    model, _, _, options = _graded_case()
    monkeypatch.setattr(beams, "MAX_BEAM_DIVISIONS", 1)
    with pytest.raises(MeshError, match="declared stations exceed"):
        generate_hybrid_mesh_result(model, **options)
