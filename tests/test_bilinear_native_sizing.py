"""Native fill on authored bilinear sheets with exact material transport."""

import pytest

from anymesher.hybrid import generate_hybrid_mesh_result
from test_curved_native_qualification import _model_face, _support_residual


@pytest.mark.parametrize("name", ("ruled", "coons"))
def test_native_twisted_sheet_refines_boundary_before_interior_fill(name: str) -> None:
    from anygeometry import to_dict

    geometry, face, surface = _model_face(name)
    geometry.add_sheet((face,))
    before = to_dict(geometry)
    result = generate_hybrid_mesh_result(
        geometry, target_size=0.4, strategy="native", face_ids=[face],
    )

    assert to_dict(geometry) == before
    assert geometry.faces[face].surface is surface
    assert result.strategy_by_face == {face: "native"}
    diagnostics = result.triangulation_backend_by_face[face]
    assert "parametric_tensor" not in diagnostics
    assert "source_cell_resolution" not in diagnostics
    mesh = result.mesh
    assert mesh.shells and mesh.geometry_revision == geometry.revision
    assert mesh.seeding.size_field.target_size < 0.4
    for edge, divisions in mesh.seeding.divisions.items():
        assert len(mesh.nodes_of_edge[edge]) == divisions + 1
    assert _support_residual(mesh, surface) < 1.0e-10


@pytest.mark.parametrize("case", ("planar", "override", "explicit_error"))
def test_native_bilinear_sizing_preserves_existing_controls(case, monkeypatch):
    import numpy as np
    from anygeometry import RuledSurface
    from anymesher import _material_region_binding as material
    import test_curved_native_qualification as fixtures

    if case == "planar":
        # Nonzero mixed derivative, but the patch lies in a plane.
        trapezoid = RuledSurface(np.array([[0., 0., 0.], [2., 0., 0.]]),
                                 np.array([[0., 1., 0.], [1., 1., 0.]]))
        monkeypatch.setattr(fixtures, "_surface", lambda name: trapezoid)
    geometry, face, _ = _model_face("ruled")
    geometry.add_sheet((face,))
    options = {}
    edge = next(iter(geometry.edges))
    if case == "override":
        options["overrides"] = {edge: 6}
    if case == "explicit_error":
        options["geometry_approximation_error"] = 0.001

    class ReachedStations(Exception):
        pass

    def inspect_plan(model, bindings, seeding, field, *args, **kwargs):
        assert len(bindings) == 1
        assert field.target_size == 0.4 and seeding.size_field is field
        if case == "override":
            assert seeding[edge] == 6
        raise ReachedStations

    monkeypatch.setattr(material, "_prepare_curvilinear_station_union", inspect_plan)
    with pytest.raises(ReachedStations):
        generate_hybrid_mesh_result(
            geometry, target_size=0.4, strategy="native", face_ids=[face], **options,
        )
