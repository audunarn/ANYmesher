"""The rim query may remove irrelevant support boxes only."""
import pytest
from anygeometry import GeometryModel, Plane, to_dict
from anymesher import MeshError
from anymesher.preparation import _face_pairs, prepare_structural_closure
from anymesher._material_cut_grid import _plane_coordinates
from test_material_plate_assembly import assembly


def rim_model():
    return assembly("graded", Plane((2., -1., 0.), (1., 1., 0.), (-1., 1., 0.)))


def test_rim_filter_preserves_candidates_and_budget():
    model, patch, plate = rim_model()
    # Plane UV unit square meets the patch box at x=1, material starts at x=3.
    assert model.conservative_face_bounds(plate)[0] <= model.conservative_face_bounds(patch)[3]
    assert not _face_pairs(model, (patch, plate), maximum_candidates=None, cancellation_check=None)
    with pytest.raises(MeshError, match="maximum_candidate_pairs"):
        _face_pairs(model, (patch, plate), maximum_candidates=0, cancellation_check=None)
    touching = model.add_plate(model.add_points(((4,0,0), (5,0,0), (5,1,0), (4,1,0))))
    overlapping = model.add_plate(model.add_points(((3.8,0,0), (4.2,0,0), (4.2,1,0), (3.8,1,0))))
    pairs = _face_pairs(model, (patch, plate, touching, overlapping),
                        maximum_candidates=None, cancellation_check=None)
    assert (plate, touching) in pairs and (plate, overlapping) in pairs
    before = to_dict(model)
    with pytest.raises(MeshError, match="Fragment Overlaps"):
        prepare_structural_closure(model, face_ids=(patch, plate, overlapping), options=False)
    assert before == to_dict(model)


def test_rim_cancellation():
    model, patch, plate = rim_model()
    before = to_dict(model)

    def cancel(stage):
        if stage == "structural plate rim broad phase":
            raise RuntimeError("stop before trim")

    with pytest.raises(RuntimeError, match="stop before trim"):
        prepare_structural_closure(model, face_ids=(patch, plate), options=False, cancellation_check=cancel)
    assert before == to_dict(model)


def test_extra_direction_does_not_snap():
    model = GeometryModel()
    plate = model.add_plate(model.add_points(((0,0,0), (1,0,0), (1,1,0), (2.**-40,1,0))))
    assert _plane_coordinates(model, model.faces[plate]) is None
