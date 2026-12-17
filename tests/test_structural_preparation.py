from __future__ import annotations

from types import MappingProxyType

from anygeometry import GeometryModel
from anygeometry.serialization import to_dict
import pytest

from anymesher import MeshError
from anymesher.preparation import prepare_structural_closure


def _crossing_faces() -> tuple[GeometryModel, int, int]:
    geometry = GeometryModel()
    horizontal = geometry.add_plate(
        geometry.add_points(
            ((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0))
        )
    )
    vertical = geometry.add_plate(
        geometry.add_points(
            ((-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1))
        )
    )
    return geometry, horizontal, vertical


def test_crossing_faces_prepare_on_clone_with_exact_lineage() -> None:
    geometry, first, second = _crossing_faces()
    before = to_dict(geometry)

    working, report = prepare_structural_closure(
        geometry,
        face_ids=(first, second),
    )

    assert report is not None
    assert to_dict(geometry) == before
    assert working is not geometry
    assert len(working.faces) == 4
    assert report.face_connections == 1
    assert report.applications == 1
    assert len(report.temporary_sheet_ids) == 2
    assert len(report.source_to_working_faces[first]) == 2
    assert len(report.source_to_working_faces[second]) == 2
    assert report.preparation_hash.startswith("sha256:")
    assert isinstance(report.source_to_working_faces, MappingProxyType)
    shared = {
        item.edge
        for face_id in report.source_to_working_faces[first]
        for item in working.faces[face_id].loop
    }.intersection(
        item.edge
        for face_id in report.source_to_working_faces[second]
        for item in working.faces[face_id].loop
    )
    assert len(shared) == 1


def test_diagonal_grid_faces_sharing_one_vertex_need_no_imprint() -> None:
    geometry = GeometryModel()
    shared = geometry.add_point(0.0, 0.0, 0.0)
    first = geometry.add_plate(
        (
            geometry.add_point(-1.0, -1.0, 0.0),
            geometry.add_point(0.0, -1.0, 0.0),
            shared,
            geometry.add_point(-1.0, 0.0, 0.0),
        )
    )
    second = geometry.add_plate(
        (
            shared,
            geometry.add_point(1.0, 0.0, 0.0),
            geometry.add_point(1.0, 1.0, 0.0),
            geometry.add_point(0.0, 1.0, 0.0),
        )
    )

    working, report = prepare_structural_closure(
        geometry,
        face_ids=(first, second),
    )

    assert report is not None
    assert report.face_connections == 0
    assert report.applications == 0
    assert len(working.faces) == 2
    assert working.validate_topology() == ()


def test_shared_vertex_does_not_hide_additional_face_intersection() -> None:
    geometry = GeometryModel()
    shared = geometry.add_point(-1.0, -1.0, 0.0)
    first = geometry.add_plate(
        (
            shared,
            geometry.add_point(1.0, -1.0, 0.0),
            geometry.add_point(1.0, 1.0, 0.0),
            geometry.add_point(-1.0, 1.0, 0.0),
        )
    )
    second = geometry.add_plate(
        (
            shared,
            geometry.add_point(1.0, 0.0, 0.0),
            geometry.add_point(1.0, 0.0, 1.0),
            geometry.add_point(-1.0, -1.0, 1.0),
        )
    )

    working, report = prepare_structural_closure(
        geometry,
        face_ids=(first, second),
    )

    assert report is not None
    assert report.candidate_queries == 1
    assert report.face_connections == 1
    assert report.applications == 1
    assert len(working.faces) == 3
    assert working.validate_topology() == ()


def test_crossing_members_create_declared_junction_without_source_mutation() -> None:
    geometry = GeometryModel()
    first_points = geometry.add_points(((-1, 0, 0), (1, 0, 0)))
    second_points = geometry.add_points(((0, -1, 0), (0, 1, 0)))
    first = geometry.add_line(*first_points)
    second = geometry.add_line(*second_points)
    before = to_dict(geometry)

    working, report = prepare_structural_closure(
        geometry,
        face_ids=(),
        beam_edges=(first, second),
    )

    assert report is not None
    assert to_dict(geometry) == before
    assert report.member_connections == 1
    assert len(report.temporary_member_ids) == 2
    assert len(working.junctions) == 1
    assert len(report.source_to_working_edges[first]) == 2
    assert len(report.source_to_working_edges[second]) == 2


def test_one_member_connects_at_multiple_distinct_intersections() -> None:
    geometry = GeometryModel()
    horizontal = geometry.add_line(
        *geometry.add_points(((-2, 0, 0), (2, 0, 0)))
    )
    first_crossing = geometry.add_line(
        *geometry.add_points(((-1, -1, 0), (-1, 1, 0)))
    )
    second_crossing = geometry.add_line(
        *geometry.add_points(((1, -1, 0), (1, 1, 0)))
    )

    working, report = prepare_structural_closure(
        geometry,
        face_ids=(),
        beam_edges=(horizontal, first_crossing, second_crossing),
    )

    assert report is not None
    assert report.member_connections == 2
    assert len(working.junctions) == 2
    assert len(report.source_to_working_edges[horizontal]) == 3


def test_member_sheet_connection_is_declared_on_working_clone() -> None:
    geometry = GeometryModel()
    face = geometry.add_plate(
        geometry.add_points(
            ((-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0))
        )
    )
    endpoints = geometry.add_points(((0, 0, -1), (0, 0, 1)))
    edge = geometry.add_line(*endpoints)

    working, report = prepare_structural_closure(
        geometry,
        face_ids=(face,),
        beam_edges=(edge,),
    )

    assert report is not None
    assert report.member_sheet_connections == 1
    assert len(working.attachments) == 1
    assert len(working.junctions) == 1
    assert geometry.attachments == {}
    assert geometry.junctions == {}


@pytest.mark.parametrize("automatic", [True, False])
def test_coplanar_overlap_blocks_without_mutating_source(automatic) -> None:
    geometry = GeometryModel()
    first = geometry.add_plate(
        geometry.add_points(((0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0)))
    )
    second = geometry.add_plate(
        geometry.add_points(((1, 0, 0), (3, 0, 0), (3, 2, 0), (1, 2, 0)))
    )
    before = to_dict(geometry)

    with pytest.raises(MeshError, match="Fragment Overlaps"):
        prepare_structural_closure(geometry, face_ids=(first, second), options=automatic)

    assert to_dict(geometry) == before


def test_candidate_resource_limit_fails_closed_and_source_stays_unchanged() -> None:
    geometry, first, second = _crossing_faces()
    third = geometry.add_plate(
        geometry.add_points(
            ((0, -1, -1), (0, 1, -1), (0, 1, 1), (0, -1, 1))
        )
    )
    before = to_dict(geometry)

    with pytest.raises(MeshError, match="maximum_candidate_pairs=1"):
        prepare_structural_closure(
            geometry,
            face_ids=(first, second, third),
            options={"maximum_candidate_pairs": 1},
        )

    assert to_dict(geometry) == before


def test_overlap_narrow_phase_is_cancellable_before_geometry_mutation() -> None:
    geometry, first, second = _crossing_faces()
    before = to_dict(geometry)

    def cancel(phase: str) -> None:
        if phase == "structural preparation overlap narrow phase":
            raise RuntimeError("cancel overlap audit")

    with pytest.raises(RuntimeError, match="cancel overlap audit"):
        prepare_structural_closure(
            geometry,
            face_ids=(first, second),
            cancellation_check=cancel,
        )

    assert to_dict(geometry) == before


def test_preparation_can_be_explicitly_disabled() -> None:
    geometry, _first, _second = _crossing_faces()
    before = to_dict(geometry)

    working, report = prepare_structural_closure(geometry, options=False)

    assert working is not geometry
    assert report is not None
    assert report.applications == 0
    assert report.temporary_sheet_ids == ()
    assert to_dict(geometry) == before
    assert tuple(working.vertices) == tuple(geometry.vertices)
    assert tuple(working.edges) == tuple(geometry.edges)
    assert tuple(working.faces) == tuple(geometry.faces)
    assert working.validate_topology() == ()


def _tensor_face(surface):
    from test_curved_native_qualification import _model_face
    from test_joint_triangle_owner_batches import analytic_chart

    if surface == "extruded":
        geometry, chart = analytic_chart()
        face = chart.face_id
    else:
        geometry, face, _ = _model_face(surface)
    return geometry, face


@pytest.mark.parametrize("surface", ["ruled", "coons", "extruded"])
def test_single_owned_tensor_preserves_source_partition(surface):
    import anygeometry as owner
    from anygeometry.local_field_transport import query_local_field_transport

    geometry, face = _tensor_face(surface)
    sheet = geometry.add_sheet([face])
    before = to_dict(geometry)
    working, report = prepare_structural_closure(geometry, face_ids=[face])
    assert working is not geometry and to_dict(geometry) == before
    assert report.temporary_sheet_ids == () and set(working.sheets) == {sheet}
    regions = owner.query_material_surface_regions(
        working, [face], expected_revision=working.revision, source_tensors=True
    )
    transport = query_local_field_transport(geometry, working, regions)
    assert len(transport.footprints) == 1
    working.add_point(9., 9., 9.)
    with pytest.raises(owner.GeometryError):
        query_local_field_transport(geometry, working, regions)
    assert to_dict(geometry) == before


@pytest.mark.parametrize("preowned", [False, True])
def test_tensor_sheet_declaration_stays_on_detached_working_copy(preowned):
    from test_curved_native_qualification import _model_face

    geometry, face, _ = _model_face("ruled")
    if preowned:
        geometry.add_sheet([face])
    before = to_dict(geometry)

    def cancel(phase):
        if phase == "structural preparation exact lineage":
            raise RuntimeError("cancel tensor preparation")

    with pytest.raises(RuntimeError, match="cancel tensor preparation"):
        prepare_structural_closure(geometry, face_ids=[face], cancellation_check=cancel)
    assert to_dict(geometry) == before
    working, report = prepare_structural_closure(geometry, face_ids=[face])
    assert len(working.sheets) == 1
    assert report.temporary_sheet_ids == (() if preowned else tuple(working.sheets))
    assert to_dict(geometry) == before


def test_temporary_tensor_sheet_propagates_owner_refusal(monkeypatch):
    import anygeometry as owner
    from test_curved_native_qualification import _model_face

    geometry, face, _ = _model_face("coons")
    before = to_dict(geometry)

    def refuse(working, faces, *, source, name):
        assert source is geometry and working is not geometry
        assert tuple(faces) == (face,) and not working.sheets
        assert name == f"mesh closure for source face {face}"
        raise owner.GeometryError("prepared sheet refused")

    monkeypatch.setattr(owner, "declare_prepared_sheet", refuse, raising=False)
    with pytest.raises(owner.GeometryError, match="prepared sheet refused"):
        prepare_structural_closure(geometry, face_ids=[face])
    assert to_dict(geometry) == before


@pytest.mark.parametrize("surface", ["ruled", "coons", "extruded"])
def test_temporary_tensor_sheet_requires_current_source_partition(surface):
    import anygeometry as owner
    from anygeometry.local_field_transport import query_local_field_transport

    geometry, face = _tensor_face(surface)
    before = to_dict(geometry)
    working, report = prepare_structural_closure(geometry, face_ids=[face])
    assert working is not geometry and to_dict(geometry) == before
    assert len(working.sheets) == 1 and report.temporary_sheet_ids == tuple(working.sheets)
    regions = owner.query_material_surface_regions(
        working, [face], expected_revision=working.revision, source_tensors=True
    )
    if hasattr(owner, "declare_prepared_sheet"):
        assert len(query_local_field_transport(geometry, working, regions).footprints) == 1
        working.add_point(9., 9., 9.)
    # A legacy declaration has no source proof. A later edit invalidates
    # the proof issued by a provider that supports prepared declarations.
    with pytest.raises(owner.GeometryError):
        query_local_field_transport(geometry, working, regions)
    assert to_dict(geometry) == before
