"""Production publication and literal-cell checks with quadratic geometry owners."""
from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import to_dict
from anymesher import MeshError, generate_hybrid_mesh_result
from anymesher._material_region_binding import curvilinear_reference_candidates
from anymesher.material_source_transfer import _validated_curvilinear_reference_uv
from anymesher.quality import verify_mesh_quality
from test_qf_nurbs_s0_characterisation import nurbs_patch
from test_qf_nurbs_s2_route import request


pytestmark = pytest.mark.skipif(find_spec("anygeometry._quadratic_source_cells") is None,
                                reason="geometry provider lacks quadratic source cells")


@pytest.mark.parametrize("quads", [True, False], ids=["Q8", "T6"])
@pytest.mark.parametrize("copy", [False, True], ids=["direct", "transfer"])
def test_quadratic_source_cells(quads, copy):
    model, face = nurbs_patch()
    before = to_dict(model)
    options = request(order="quadratic", target_size=.5, geometry_approximation_error=.08,
                      mutation_policy="working_copy", recombine=quads, strategy="auto")
    if copy:
        options = request(order="quadratic", element_policy="all-quad" if quads else "triangle-only")
    result = generate_hybrid_mesh_result(model, **options)
    mesh = result.mesh
    assert to_dict(model) == before
    assert mesh.order == "quadratic" and verify_mesh_quality(mesh).ok
    assert bool(mesh.quads) == quads and bool(mesh.tris) != quads
    ((owner, _, chords, proof),) = curvilinear_reference_candidates(mesh)
    assert (owner is model) != copy
    assert mesh.boundary_registry.view.source is model
    assert {c.node_ids for c in proof.cells} == {mesh.shells[e] for e in mesh.elements_of_face[face]}
    assert proof.surface_error == options["geometry_approximation_error"]
    boundary = {tuple(chain[i:i+3]) for chain in mesh.nodes_of_edge.values()
                for i in range(0, len(chain)-1, 2)}
    sides = {}
    halves = []
    for cell in proof.cells:
        ids = cell.node_ids
        n = 4 if quads else 3
        assert len(ids) == 2*n
        np.testing.assert_array_equal([mesh.nodes[node] for node in ids], cell.xyz)
        for i in range(n):
            a, mid, b = ids[i], ids[n+i], ids[(i+1) % n]
            key = tuple(sorted((a, b)))
            assert sides.setdefault(key, mid) == mid
            refs = {h for h, _, _ in cell.boundary_intervals if h//2 == i}
            if (a, mid, b) in boundary or (b, mid, a) in boundary:
                assert refs == {2*i, 2*i+1}
            else:
                assert not refs
        halves.extend(index for _, index, _ in cell.boundary_intervals)
    assert sorted(halves) == list(range(len(chords.intervals)))
    assert len(halves) == 2*len(boundary)
    _validated_curvilinear_reference_uv(model, mesh)
    node = next(iter(sides.values()))
    mesh.nodes[node] = mesh.nodes[node]+np.array([0., 0., .001])
    with pytest.raises(MeshError):
        _validated_curvilinear_reference_uv(model, mesh)
