"""A plane chart does not imply a straight source boundary."""
import anygeometry as owner
import pytest

from anymesher import _material_region_binding as binding


def panel(control_z=0.):
    model = owner.GeometryModel()
    a, b, c, d, control = model.add_points([
        (0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0), (2.04, 1, control_z)])
    seam = model.add_spline(b, (control,), c)
    edges = (model.add_line(a, b), seam, model.add_line(c, d), model.add_line(d, a))
    face = model.add_face(edges, surface=owner.Plane((0, 0, 0), (4, 0, 0), (0, 2, 0)))
    model.add_sheet((face,))
    return model, face, seam


def test_older_owner_does_not_opt_in(monkeypatch):
    model, face, _ = panel()
    monkeypatch.setattr(binding, "_spline_reference_available", lambda: False)
    assert not binding.generation_curvilinear_faces(model, (face,))
    assert not binding.straight_material_plane(model, face)
    region = owner.query_material_surface_regions(model, (face,)).regions[0]
    assert not binding.region_requires_curvilinear(region, source_plane=True)


@pytest.mark.skipif(not binding._spline_reference_available(), reason="requires spline references")
def test_owner_samples_original_spline():
    model, face, seam = panel()
    before = owner.to_dict(model)
    assert binding.generation_curvilinear_faces(model, (face,)) == (face,)
    prepared = owner.clone_prepared_geometry(model)
    regions = owner.query_material_surface_regions(prepared, (face,), source_tensors=True)
    region = regions.regions[0]
    assert binding.region_requires_curvilinear(region)
    live = binding.MaterialRegionBinding(prepared, regions, region, face, .01)
    params = {edge: (0., .5, 1.) for edge in model.edges}

    def stop(*args):
        raise RuntimeError("stop sampling")

    with pytest.raises(RuntimeError, match="stop sampling"):
        live.prepare_curvilinear_seed(params, stop)
    assert live.prepare_curvilinear_seed(params)[seam][.5] == pytest.approx((2.02, 1., 0.))
    assert owner.to_dict(model) == before


@pytest.mark.skipif(not binding._spline_reference_available(), reason="requires spline references")
def test_routing_cannot_approve_an_inexact_plane():
    model, face, _ = panel(2.**-40)
    prepared = owner.clone_prepared_geometry(model)
    regions = owner.query_material_surface_regions(prepared, (face,), source_tensors=True)
    live = binding.MaterialRegionBinding(prepared, regions, regions.regions[0], face, .01)
    with pytest.raises(owner.GeometryError, match="not exactly in the face plane"):
        live.prepare_curvilinear_seed({edge: (0., 1.) for edge in model.edges})
