"""A cylinder or reducer meeting two independently parameterized pipe sectors."""
from math import cos, pi, sin

import pytest
from anygeometry import Cylinder, OrientedEdge, to_dict
from anymesher import MeshError, generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement
from test_policy_boundary_b3 import _assert_chain
from test_curved_native_qualification import _model_face
from test_trimmed_surface_grid import _trimmed


def _split_joint(kind, *, retire_unused=False):
    if kind == "trimmed":
        m, reducer, _ = _trimmed("cone")
    else:
        m, reducer, _ = _model_face(kind)
        m.add_sheet((reducer,))
    radius = 2. if kind == "cylinder" else 1.
    seam = m.faces[reducer].loop[2].edge
    via = m.edges[seam].curve.via_vertex
    _, (right, left) = m.split_edge(seam, .55)
    if retire_unused and via in m.vertices:
        # The original arc's via point was authored by this fixture.
        # Only the fixture may retire it after checking all its uses.
        assert not m.edges_using_vertex(via) and not m.control_edges_using_vertex(via)
        m.remove_vertex(via)
    seams = (left, right)
    bottom = [m.edges[left].end, m.edges[left].start, m.edges[right].start]
    cuts = (0., .45, 1.)
    top = [m.add_point(radius*cos(t*pi/2), radius*sin(t*pi/2), 4.) for t in cuts]
    lines = [m.add_line(b, t) for b, t in zip(bottom, top)]
    tubes = []
    for i, edge in enumerate(seams):
        a, b = cuts[i:i+2]
        pipe = Cylinder((0., 0., 3.), (0., 0., 1.), (1., 0., 0.), radius, 1., a*pi/2, (b-a)*pi/2)
        mid = m.add_point(*pipe.evaluate(.5, 1.))
        arc = m.add_arc(top[i+1], mid, top[i])
        loop = (OrientedEdge(edge, False), OrientedEdge(lines[i+1], True),
                OrientedEdge(arc, True), OrientedEdge(lines[i], False))
        tubes.append(m.add_face_from_loop(loop, surface=pipe))
    m.add_sheet(tuple(tubes))
    return m, reducer, tubes, (*seams, lines[1])


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("kind", ["trimmed", "cylinder", "cone"])
@pytest.mark.parametrize("graded", [True, False])
def test_split_joint(mixed, kind, graded):
    m, reducer, tubes, edges = _split_joint(kind)
    before = to_dict(m)
    stages = set()
    result = generate_hybrid_mesh_result(
        m, target_size=.24, element_policy="all-quad", order="quadratic",
        beam_edges=edges, cancellation_check=stages.add,
        face_element_policies={tubes[1]: "triangle-only"} if mixed else {},
        refinements=[Refinement(size=.12, radius=.4, center=(.7, .7, 3.1))] if graded else [])
    mesh = result.mesh
    assert before == to_dict(m)
    assert "quad-first:surface-partition" in stages
    assert "quad-first:surface-quality" in stages
    assert verify_mesh_quality(mesh).ok and not result.connectivity.issues
    for f in [reducer, *tubes]:
        cells = mesh.tris if mixed and f == tubes[1] else mesh.quads
        assert mesh.elements_of_face[f] and set(mesh.elements_of_face[f]) <= cells.keys()
    # The two hole coordinates must cross the split seam and reach
    # the opposite edge of each pipe in the original angular frame.
    if kind == "trimmed":
        from math import atan2
        for face, u in zip(tubes, (.28, .72)):
            rim = mesh.nodes_of_edge[m.faces[face].loop[2].edge]
            angles = [atan2(mesh.nodes[n][1], mesh.nodes[n][0]) for n in rim[::2]]
            assert min(abs(t-u*pi/2) for t in angles) < 1.e-10
    for edge in edges:
        assert mesh.elements_of_edge[edge]
        _assert_chain(m, mesh, edge)


@pytest.mark.parametrize("stage", ["surface-partition", "surface-intervals"])
def test_cancel_split_joint(stage):
    m, *_ = _split_joint("trimmed")
    before = to_dict(m)
    stop = RuntimeError(stage)

    def cancel(name):
        if name == "quad-first:"+stage:
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, target_size=.24, element_policy="all-quad",
                                    cancellation_check=cancel)
    assert caught.value is stop and to_dict(m) == before


def test_strict_split_control_roles():
    m, _, tubes, edges = _split_joint("trimmed", retire_unused=True)
    before = to_dict(m)
    options = dict(target_size=.24, element_policy="all-quad", order="quadratic",
                   face_element_policies={tubes[1]: "triangle-only"}, beam_edges=edges,
                   certification_mode="strict",
                   refinements=[Refinement(size=.12, radius=.4, center=(.7, .7, 3.1))])
    controls = [m.edges[e].curve.via_vertex for e in edges[:2]]
    if all(m.vertex_role(v).value == "mixed" for v in controls):
        # Older geometry classifies owned arc controls as mixed vertices.
        audit = m.strict_audit()
        assert len(audit.issues) == 4 and all(
            i.code.value == "vertex_face_interior" for i in audit.issues)
        with pytest.raises(MeshError, match="strict geometry certification"):
            generate_hybrid_mesh_result(m, **options)
    else:
        assert all(m.vertex_role(v).value == "curve_control" for v in controls)
        result = generate_hybrid_mesh_result(m, **options)
        assert result.certifiable and not result.connectivity.issues
        assert result.mesh.quads and result.mesh.tris and verify_mesh_quality(result.mesh).ok
        for edge in edges:
            _assert_chain(m, result.mesh, edge)
    assert before == to_dict(m)
