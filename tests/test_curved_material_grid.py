"""Quadratic cells must be proved and measured as complete elements."""
from importlib.util import find_spec

import pytest
from anygeometry import to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher._material_region_binding import curvilinear_reference_candidates
from anymesher.quality import verify_mesh_quality
from nurbs_patch_fixtures import patch_model
from test_qf_nurbs_s2_route import request


@pytest.mark.skipif(find_spec("anygeometry._quadratic_source_cells") is None,
                    reason="geometry provider lacks quadratic source cells")
@pytest.mark.parametrize("kind", ["warp_0.5", "quarter_cone_rational"])
def test_curved_material_grid(kind, monkeypatch):
    import anygeometry
    from anymesher._analytic_metric_chart import AnalyticMetricChart

    m, face = patch_model(kind)
    before = to_dict(m)
    submitted = []
    measured = []
    prove = anygeometry.validate_prepared_material_curvilinear_cells
    quality = AnalyticMetricChart.certify_physical_core

    def observe(*args, **kwargs):
        receipt = prove(*args, **kwargs)
        submitted.append({len(cell.node_ids) for cell in receipt.cells})
        return receipt

    def observe_quality(self, core, settings):
        measured.append(core.quad_connectivity[core.quad_active].shape)
        return quality(self, core, settings)

    monkeypatch.setattr(anygeometry, "validate_prepared_material_curvilinear_cells", observe)
    monkeypatch.setattr(AnalyticMetricChart, "certify_physical_core", observe_quality)
    mesh = generate_hybrid_mesh_result(m, **request(
        target_size=.6, geometry_approximation_error=.04, order="quadratic",
        strategy="auto", mutation_policy="working_copy", recombine=True)).mesh
    assert before == to_dict(m) and verify_mesh_quality(mesh).ok
    assert mesh.quads and not mesh.tris
    assert submitted and all(widths == {8} for widths in submitted)
    assert measured[-1] == (len(mesh.quads), 8)
    ((owner, _, _, receipt),) = curvilinear_reference_candidates(mesh)
    assert owner is m and receipt.surface_error == .04
    assert {c.node_ids for c in receipt.cells} == {mesh.quads[e] for e in mesh.elements_of_face[face]}


@pytest.mark.parametrize("kind", ["warp_0.5", "quarter_cone_rational"])
@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_strict_tensor_policy(kind, order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, face = patch_model(kind)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        order=order, target_size=.6, geometry_approximation_error=.04,
        element_policy="all-quad" if order == "linear" else "quad-first",
        certification_mode="strict"))
    mesh = result.mesh
    assert result.certifiable and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert all(len(q) == (8 if order == "quadratic" else 4) for q in mesh.quads.values())
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    assert mesh.boundary_registry.view.source is m and before == to_dict(m)
