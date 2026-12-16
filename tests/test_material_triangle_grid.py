"""Triangle-only material neighbors on graded seams."""

from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import to_dict
from anymesher import EntityRef, MeshError, generate_hybrid_mesh_result
from anymesher.material_source_transfer import _validated_curvilinear_reference_uv
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import size_override
from test_material_plate_assembly import folded_assembly
from test_trimmed_tensor_strip import strip, request


def _case(fold, fine_triangle, order):
    if fold:
        model, _, plate, web, seam = folded_assembly("trimmed-plate")
    else:
        model, plate, web, seam = strip()
    options = request(
        target_size=.28, order=order, geometry_approximation_error=.04,
        element_policy="all-quad", face_element_policies={web: "triangle-only"},
        beam_edges=[seam], refinements=[
            size_override(EntityRef("face", web if fine_triangle else plate), .095)],
    )
    return model, plate, web, seam, options


@pytest.mark.parametrize("order", ["linear", "quadratic"])
@pytest.mark.parametrize("fold,fine_triangle", [(True, False), (False, True)])
def test_material_grid_triangles(fold, fine_triangle, order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    model, plate, web, seam, options = _case(fold, fine_triangle, order)
    before = to_dict(model)
    result = generate_hybrid_mesh_result(model, **options)
    mesh = result.mesh
    assert before == to_dict(model) and not result.connectivity.issues
    assert verify_mesh_quality(mesh).ok
    assert set(_validated_curvilinear_reference_uv(model, mesh)) == set(mesh.shells)
    assert set(mesh.elements_of_face[plate]) <= mesh.quads.keys()
    assert set(mesh.elements_of_face[web]) == mesh.tris.keys()
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][web]["method"] == "chart-triangles"
    report = mesh.hybrid_diagnostics["triangulation_backend_by_face"][web]
    assert report["parametric_tensor"]["cells"] == len(mesh.tris)
    stride = 2 if order == "quadratic" else 1
    chain = mesh.nodes_of_edge[seam]
    assert len(chain) >= (11 if fold else 9)*stride + 1
    assert len(mesh.elements_of_edge[seam]) == round(model.edge_length(seam)/.28)
    if fold:
        assert "plate_junction_alignment" not in report
        assert report["plate_junction_triangle_pairs"]["segments"]*stride == len(chain)-1
    sizes = {}
    incidence = {}
    for element, body in mesh.shells.items():
        corners = mesh.corners_of(element)
        xyz = np.asarray([mesh.nodes[n] for n in corners])
        size = np.linalg.norm(xyz-np.roll(xyz, 1, axis=0), axis=1).mean()
        for i, a in enumerate(corners):
            b = corners[(i+1)%len(corners)]
            side = (a, body[len(corners)+i], b) if stride == 2 else (a, b)
            key = min(side, side[::-1])
            if key in sizes:
                assert max(size, sizes[key]) <= 1.5*min(size, sizes[key])
            sizes[key] = size
            incidence.setdefault(key, []).append(element)
    for i in range(0, len(chain)-1, stride):
        side = tuple(chain[i:i+stride+1])
        owners = incidence[min(side, side[::-1])]
        assert len(owners) == 2
        assert sum(e in mesh.tris for e in owners) == 1


def test_stop_material_triangle_grid():
    model, _, _, _, options = _case(False, True, "linear")
    before = to_dict(model)
    stop = MeshError("stop material grid split")

    def cancel(stage):
        if stage == "material grid triangle diagonals":
            raise stop

    with pytest.raises(MeshError) as caught:
        generate_hybrid_mesh_result(model, **options, cancellation_check=cancel)
    assert caught.value is stop and before == to_dict(model)


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_triangle_only_trimmed_assembly(order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    model, plate, web, seam, options = _case(True, False, order)
    options.pop("face_element_policies")
    options["element_policy"] = "triangle-only"
    before = to_dict(model)
    result = generate_hybrid_mesh_result(model, **options)
    mesh = result.mesh
    assert before == to_dict(model) and not result.connectivity.issues
    assert mesh.tris and not mesh.quads and verify_mesh_quality(mesh).ok
    assert set(_validated_curvilinear_reference_uv(model, mesh)) == set(mesh.tris)
    assert all(len(cell) == (6 if order == "quadratic" else 3) for cell in mesh.tris.values())
    for face in model.faces:
        assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "chart-triangles"
    tensor = mesh.hybrid_diagnostics["triangulation_backend_by_face"][plate]["parametric_tensor"]
    stride = 2 if order == "quadratic" else 1
    face = model.faces[plate]
    count = sum((len(mesh.nodes_of_edge[u.edge])-1)//stride
                for loop in (face.loop, *face.holes) for u in loop)
    assert tensor["boundary_nodes"] == count
    assert tensor["interior_nodes"] == tensor["nodes"] - count
    for e in mesh.elements_of_face[plate]:
        center = np.mean([mesh.nodes[n] for n in mesh.corners_of(e)], axis=0)
        assert not (3.25 < center[0] < 3.75 and .25 < center[1] < .75)
    assert mesh.elements_of_edge[seam]


def test_triangle_grid_quality_refusal_preserves_triangle_policy(monkeypatch):
    from anymesher import _tensor_contract

    model, _, web, _, options = _case(False, True, "linear")
    original = _tensor_contract.tensor_quality

    def reject_triangles(core, settings):
        report, growth, poor = original(core, settings)
        return report, growth, poor or bool(core.triangle_active.any())

    monkeypatch.setattr(_tensor_contract, "tensor_quality", reject_triangles)
    mesh = generate_hybrid_mesh_result(model, **options).mesh
    assert set(mesh.elements_of_face[web]) == mesh.tris.keys()
    record = mesh.hybrid_diagnostics["element_policy"]["faces"][web]
    assert record["attempted"] == ["chart-triangles", "native-triangles"]
    assert "growth gate" in record["reason"]
    assert verify_mesh_quality(mesh).ok


def test_split_uses_physical_angles_and_preserves_source_rows():
    from anymesher._material_cut_grid import split_material_grid
    from anymesher._row_provenance import OutputRowProvenance
    from anymesher.core import MeshCore

    chart = np.array([[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.]])
    core = MeshCore(chart, quadrilaterals=[[0, 1, 2, 3]])
    core._output_row_provenance = OutputRowProvenance(
        (4, 5, 6, 7), tuple((i+4, i) for i in range(4)))
    for sign in (-1., 1.):
        xyz = chart.copy()
        xyz[2:, 0] += sign*.5
        split = split_material_grid(core, xyz, None)
        a, b = split.triangle_connectivity
        assert set(a) & set(b) == ({1, 3} if sign > 0 else {0, 2})
        np.testing.assert_array_equal(split.node_coordinates, chart)
        assert split._output_row_provenance is core._output_row_provenance


def test_triangle_request_does_not_relax_explicit_tensor_gate():
    from anymesher._tensor_contract import request_refusal

    opts = {"recombine": False}
    assert "recombine" in request_refusal(opts, None, None, spatial_cut_grid=True)
    assert "recombine" in request_refusal(opts, None, None, triangle_grid=True)
