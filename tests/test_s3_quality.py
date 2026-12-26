from __future__ import annotations

from math import sqrt

import numpy as np
import pytest

from anymesher import (
    DEFAULT_S3_QUALITY_POLICY,
    S3_ADMISSION_FLOOR_POLICY,
    S3_TARGET_QUALITY_POLICY,
    Mesh,
    MeshError,
    S3QualityError,
    S3QualityPolicy,
    assert_s3_admissible,
    evaluate_s3_admission,
    nodal_normals,
)


def _equilateral(*, reversed_winding: bool = False) -> Mesh:
    connectivity = (1, 3, 2) if reversed_winding else (1, 2, 3)
    return Mesh(
        nodes={
            1: np.array([0.0, 0.0, 0.0]),
            2: np.array([1.0, 0.0, 0.0]),
            3: np.array([0.5, sqrt(3.0) / 2.0, 0.0]),
        },
        tris={11: connectivity},
    )


def test_qualified_s3_admits_an_oriented_equilateral_triangle() -> None:
    report = assert_s3_admissible(
        _equilateral(), element_owner_normals={11: (0.0, 0.0, 1.0)}
    )

    assert report.admitted
    assert report.elements[0].normalized_area == pytest.approx(1.0)
    assert report.elements[0].minimum_angle_deg == pytest.approx(60.0)
    assert report.elements[0].minimum_scaled_jacobian == pytest.approx(sqrt(3.0) / 2.0)


@pytest.mark.parametrize('count',(1,127,1025))
def test_growing_sheet_admission_indexes_associations_without_per_shell_search(count):
    class DeclaredElements(list):
        def __contains__(self,value):
            raise AssertionError('admission must not repeatedly search complete Sheet lists')
    class InspectedMesh(Mesh):
        shell_reads=0
        @property
        def shells(self):
            self.shell_reads+=1
            return super().shells
    mesh=InspectedMesh()
    for index in range(count):
        start=3*index+1
        mesh.nodes.update({start:np.asarray((2.*index,0.,0.)),
                           start+1:np.asarray((2.*index+1.,0.,0.)),
                           start+2:np.asarray((2.*index+.5,sqrt(3.)/2.,0.))})
        mesh.tris[index+1]=(start,start+1,start+2)
    # Repeated references within one Sheet have membership semantics, and an
    # association to an absent element contributes no owner to a live shell.
    declared=DeclaredElements([*range(1,count+1),1,count+2])
    mesh.elements_of_sheet={17:declared}
    report=assert_s3_admissible(mesh,element_owner_normals={i:(0.,0.,1.) for i in mesh.tris})
    assert report.admitted and len(report.elements)==count
    assert mesh.elements_of_sheet[17] is declared
    assert declared[-2:]==[1,count+2]
    assert mesh.shell_reads==1


def test_repair_shape_workspace_invalidates_coordinates_connectivity_normals_and_policy():
    from anymesher.s3_quality import _evaluate_s3_admission
    mesh=_equilateral()
    normals={11:(0.,0.,1.)}
    cache={}
    def compare(policy=DEFAULT_S3_QUALITY_POLICY):
        cached=_evaluate_s3_admission(mesh,element_owner_normals=normals,policy=policy,_element_cache=cache)
        full=evaluate_s3_admission(mesh,element_owner_normals=normals,policy=policy)
        assert cached==full
        return full
    first=compare()
    assert compare()==first
    mesh.nodes[3][:]=(.05,.01,0.)
    assert not compare().admitted
    mesh.nodes[3][:]=(.5,sqrt(3.)/2.,0.)
    mesh.tris[11]=(1,3,2)
    assert not compare().admitted
    normals[11]=(0.,0.,-1.)
    assert compare().admitted
    assert not compare(S3QualityPolicy(minimum_angle_deg=61.)).admitted


def test_qualified_s3_rejects_missing_authority_and_complete_reversal() -> None:
    with pytest.raises(S3QualityError, match="authoritative owner normal is missing"):
        assert_s3_admissible(_equilateral())

    report = evaluate_s3_admission(
        _equilateral(reversed_winding=True),
        element_owner_normals={11: (0.0, 0.0, 1.0)},
    )
    assert not report.admitted
    assert any("signed area ratio" in item for item in report.violations)


def test_quality_envelope_rejects_a_slender_triangle_without_fallback() -> None:
    mesh = Mesh(
        nodes={
            1: np.array([0.0, 0.0, 0.0]),
            2: np.array([4.0, 0.0, 0.0]),
            3: np.array([0.1, 0.05, 0.0]),
        },
        tris={7: (1, 2, 3)},
    )

    with pytest.raises(S3QualityError) as caught:
        assert_s3_admissible(mesh, element_owner_normals={7: (0.0, 0.0, 1.0)})

    message = str(caught.value)
    assert "minimum angle" in message
    assert "normalized area" in message


def test_t6_is_never_reported_as_qualified_s3() -> None:
    mesh = Mesh(
        nodes={
            1: np.asarray((0.0, 0.0, 0.0)),
            2: np.asarray((1.0, 0.0, 0.0)),
            3: np.asarray((0.5, sqrt(3.0) / 2.0, 0.0)),
            4: np.asarray((0.5, 0.0, 0.0)),
            5: np.asarray((0.75, sqrt(3.0) / 4.0, 0.0)),
            6: np.asarray((0.25, sqrt(3.0) / 4.0, 0.0)),
        },
        tris={7: (1, 2, 3, 4, 5, 6)},
    )

    report = evaluate_s3_admission(
        mesh, element_owner_normals={7: (0.0, 0.0, 1.0)}
    )

    assert not report.admitted
    assert report.elements == ()
    assert "exactly 3 required" in report.topology_violations[0]


def test_explicit_s3_scope_ignores_a_disconnected_legacy_t6() -> None:
    mesh = _equilateral()
    mesh.nodes.update(
        {
            20: np.asarray((4.0, 0.0, 0.0)),
            21: np.asarray((5.0, 0.0, 0.0)),
            22: np.asarray((4.5, sqrt(3.0) / 2.0, 0.0)),
            23: np.asarray((4.5, 0.0, 0.0)),
            24: np.asarray((4.75, sqrt(3.0) / 4.0, 0.0)),
            25: np.asarray((4.25, sqrt(3.0) / 4.0, 0.0)),
        }
    )
    mesh.tris[99] = (20, 21, 22, 23, 24, 25)

    report = evaluate_s3_admission(
        mesh,
        element_ids=(11,),
        element_owner_normals={11: (0.0, 0.0, 1.0)},
    )

    assert report.admitted
    assert tuple(item.element_id for item in report.elements) == (11,)


def test_directed_shared_edge_must_have_opposite_traversal() -> None:
    mesh = Mesh(
        nodes={
            1: np.array([0.0, 0.0, 0.0]),
            2: np.array([1.0, 0.0, 0.0]),
            3: np.array([0.5, 1.0, 0.0]),
            4: np.array([1.5, 1.0, 0.0]),
        },
        tris={10: (1, 2, 3), 20: (2, 3, 4)},
    )
    permissive = S3QualityPolicy(
        minimum_angle_deg=1.0,
        maximum_angle_deg=179.0,
        maximum_edge_ratio=100.0,
        minimum_scaled_jacobian=1.0e-6,
        minimum_normalized_area=1.0e-6,
    )

    report = evaluate_s3_admission(
        mesh,
        element_owner_normals={10: (0.0, 0.0, 1.0), 20: (0.0, 0.0, -1.0)},
        policy=permissive,
    )

    assert not report.admitted
    assert report.topology_violations == (
        "edge (2, 3) has equal traversal in elements 10 and 20",
    )


def test_declared_balanced_four_way_two_sheet_junction_is_qualified() -> None:
    mesh = Mesh(
        nodes={
            1: np.asarray((0.0, 0.0, 0.0)),
            2: np.asarray((1.0, 0.0, 0.0)),
            3: np.asarray((0.0, 1.0, 0.0)),
            4: np.asarray((1.0, -1.0, 0.0)),
            5: np.asarray((0.0, 0.0, 1.0)),
            6: np.asarray((1.0, 0.0, -1.0)),
            7: np.asarray((1.0, 0.0, 1.0)),
            8: np.asarray((0.0, 0.0, -1.0)),
        },
        tris={10: (1, 2, 3), 20: (2, 1, 4)},
        quads={30: (1, 2, 7, 5), 40: (2, 1, 8, 6)},
        elements_of_sheet={101: [10, 20], 202: [30, 40]},
        declared_plate_junction_edges=((1, 2),),
    )
    normals = {10: (0.0, 0.0, 1.0), 20: (0.0, 0.0, 1.0)}

    report = evaluate_s3_admission(mesh, element_owner_normals=normals)

    assert report.admitted
    assert report.topology_violations == ()
    assert report.qualified_junction_edges == ((1, 2),)

    mesh.declared_plate_junction_edges = ()
    rejected = evaluate_s3_admission(mesh, element_owner_normals=normals)
    assert not rejected.admitted
    assert rejected.qualified_junction_edges == ()
    assert "junction is not explicitly declared" in rejected.topology_violations[0]


def test_declared_three_way_sheet_t_junction_is_qualified() -> None:
    mesh = Mesh(
        nodes={
            1: np.asarray((0.0, 0.0, 0.0)),
            2: np.asarray((1.0, 0.0, 0.0)),
            3: np.asarray((0.0, 1.0, 0.0)),
            4: np.asarray((1.0, -1.0, 0.0)),
            5: np.asarray((0.0, 0.0, 1.0)),
            6: np.asarray((1.0, 0.0, 1.0)),
        },
        tris={
            10: (1, 2, 3),
            20: (2, 1, 4),
            30: (1, 2, 5),
        },
        elements_of_sheet={101: [10, 20], 202: [30]},
        declared_plate_junction_edges=((1, 2),),
    )
    permissive = S3QualityPolicy(
        minimum_angle_deg=1.0,
        maximum_angle_deg=179.0,
        maximum_edge_ratio=100.0,
        minimum_scaled_jacobian=1.0e-6,
        minimum_normalized_area=1.0e-6,
    )

    report = evaluate_s3_admission(
        mesh,
        element_owner_normals={
            10: (0.0, 0.0, 1.0),
            20: (0.0, 0.0, 1.0),
            30: (0.0, -1.0, 0.0),
        },
        policy=permissive,
    )

    assert report.admitted
    assert report.qualified_junction_edges == ((1, 2),)


def test_declared_two_sheet_fold_with_equal_traversal_is_qualified() -> None:
    mesh = Mesh(
        nodes={
            1: np.asarray((0.0, 0.0, 0.0)),
            2: np.asarray((1.0, 0.0, 0.0)),
            3: np.asarray((0.0, 1.0, 0.0)),
            4: np.asarray((0.0, 0.0, 1.0)),
        },
        tris={10: (1, 2, 3), 20: (1, 2, 4)},
        elements_of_sheet={101: [10], 202: [20]},
        declared_plate_junction_edges=((1, 2),),
    )
    permissive = S3QualityPolicy(
        minimum_angle_deg=1.0,
        maximum_angle_deg=179.0,
        maximum_edge_ratio=100.0,
        minimum_scaled_jacobian=1.0e-6,
        minimum_normalized_area=1.0e-6,
    )

    report = evaluate_s3_admission(
        mesh,
        element_owner_normals={
            10: (0.0, 0.0, 1.0),
            20: (0.0, -1.0, 0.0),
        },
        policy=permissive,
    )

    assert report.admitted
    assert report.qualified_junction_edges == ((1, 2),)

    mesh.declared_plate_junction_edges = ()
    rejected = evaluate_s3_admission(
        mesh,
        element_owner_normals={
            10: (0.0, 0.0, 1.0),
            20: (0.0, -1.0, 0.0),
        },
        policy=permissive,
    )
    assert not rejected.admitted
    assert "equal traversal" in rejected.topology_violations[0]


def test_declared_junction_rejects_three_traversals_from_one_sheet() -> None:
    mesh = Mesh(
        nodes={
            1: np.asarray((0.0, 0.0, 0.0)),
            2: np.asarray((1.0, 0.0, 0.0)),
            3: np.asarray((0.0, 1.0, 0.0)),
            4: np.asarray((1.0, -1.0, 0.0)),
            5: np.asarray((0.0, 0.0, 1.0)),
            6: np.asarray((1.0, 0.0, 1.0)),
            7: np.asarray((0.0, 0.0, -1.0)),
        },
        tris={
            10: (1, 2, 3),
            20: (2, 1, 4),
            30: (1, 2, 5),
            40: (2, 1, 7),
        },
        elements_of_sheet={101: [10, 20, 30], 202: [40]},
        declared_plate_junction_edges=((1, 2),),
    )
    permissive = S3QualityPolicy(
        minimum_angle_deg=1.0,
        maximum_angle_deg=179.0,
        maximum_edge_ratio=100.0,
        minimum_scaled_jacobian=1.0e-6,
        minimum_normalized_area=1.0e-6,
    )

    report = evaluate_s3_admission(
        mesh,
        element_owner_normals={
            10: (0.0, 0.0, 1.0),
            20: (0.0, 0.0, 1.0),
            30: (0.0, -1.0, 0.0),
            40: (0.0, 1.0, 0.0),
        },
        policy=permissive,
    )

    assert not report.admitted
    assert "one-or-two opposite traversals" in report.topology_violations[0]


def test_mixed_nodal_normals_include_triangles_and_follow_owner_normal() -> None:
    mesh = Mesh(
        nodes={
            1: np.array([0.0, 0.0, 0.0]),
            2: np.array([1.0, 0.0, 0.0]),
            3: np.array([1.0, 1.0, 0.0]),
            4: np.array([0.0, 1.0, 0.0]),
            5: np.array([2.0, 0.0, 0.0]),
            6: np.array([2.5, 1.0, 0.0]),
            7: np.array([3.0, 0.0, 0.0]),
        },
        quads={10: (1, 2, 3, 4)},
        tris={20: (5, 6, 7)},  # Wound toward -z on purpose.
    )

    normals = nodal_normals(mesh, element_owner_normals={20: (0.0, 0.0, 1.0)})

    assert set(normals) == set(mesh.nodes)
    for value in normals.values():
        np.testing.assert_allclose(value, np.array([0.0, 0.0, 1.0]))

    with pytest.raises(MeshError, match="ambiguous or tangential"):
        nodal_normals(mesh, element_owner_normals={20: (1.0, 0.0, 0.0)})


def test_legacy_nodal_normal_call_remains_quadrilateral_only() -> None:
    mesh = Mesh(
        nodes={
            1: np.asarray((0.0, 0.0, 0.0)),
            2: np.asarray((1.0, 0.0, 0.0)),
            3: np.asarray((0.0, 1.0, 0.0)),
        },
        tris={20: (1, 2, 3)},
    )

    assert nodal_normals(mesh) == {}
    assert set(nodal_normals(mesh, include_triangles=True)) == {1, 2, 3}


def test_scaled_jacobian_is_shape_only_with_orientation_checked_separately() -> None:
    mesh = _equilateral()
    tilted = np.asarray((np.sqrt(0.99), 0.0, 0.1))

    report = evaluate_s3_admission(
        mesh, element_owner_normals={11: tilted}
    )

    assert report.admitted
    assert report.elements[0].minimum_scaled_jacobian == pytest.approx(
        np.sqrt(3.0) / 2.0
    )


def test_nearly_tangential_owner_normal_fails_the_shared_contract() -> None:
    mesh = _equilateral()
    near_tangent = np.asarray((1.0, 0.0, 1.0e-9))

    report = evaluate_s3_admission(
        mesh, element_owner_normals={11: near_tangent}
    )

    assert not report.admitted
    assert any(
        "owner-normal alignment" in item
        for item in report.elements[0].violations
    )


def _triangle_from_angles(alpha: float, beta: float) -> Mesh:
    from math import cos, radians, sin

    gamma = 180.0 - alpha - beta
    side = sin(radians(beta)) / sin(radians(gamma))
    return Mesh(
        nodes={
            1: np.array([0.0, 0.0, 0.0]),
            2: np.array([1.0, 0.0, 0.0]),
            3: np.array([side * cos(radians(alpha)), side * sin(radians(alpha)), 0.0]),
        },
        tris={5: (1, 2, 3)},
    )


@pytest.mark.parametrize(
    ("alpha", "beta"),
    [
        (20.0, 80.0),  # acute isosceles, q = 0.559
        (20.0, 20.0),  # obtuse isosceles, q = 0.403
        (15.0, 82.5),  # acute isosceles, edge ratio 3.83
        (15.0, 90.0),  # right, edge ratio 3.86
        (15.0, 15.0 + 1e-9),  # obtuse isosceles on the 150 degree limit, q = 0.302
    ],
)
def test_floor_admits_reduced_angle_shapes_the_target_rejects(alpha: float, beta: float) -> None:
    mesh = _triangle_from_angles(alpha, beta)
    owners = {5: (0.0, 0.0, 1.0)}

    assert DEFAULT_S3_QUALITY_POLICY is S3_ADMISSION_FLOOR_POLICY
    assert assert_s3_admissible(mesh, element_owner_normals=owners).admitted
    target = evaluate_s3_admission(
        mesh, element_owner_normals=owners, policy=S3_TARGET_QUALITY_POLICY
    )
    assert not target.admitted
    assert any("minimum angle" in item for item in target.violations)


@pytest.mark.parametrize(("alpha", "beta"), [(14.0, 83.0), (14.0, 90.0), (14.0, 14.5), (10.0, 85.0)])
def test_floor_still_rejects_triangles_below_fifteen_degrees(alpha: float, beta: float) -> None:
    report = evaluate_s3_admission(
        _triangle_from_angles(alpha, beta), element_owner_normals={5: (0.0, 0.0, 1.0)}
    )
    assert not report.admitted
    assert any("minimum angle" in item and "below 15 degrees" in item for item in report.violations)


def test_floor_limits_beyond_the_angle_never_bind_before_it() -> None:
    """With min angle >= 15 and max <= 150, q, edge ratio and Jacobian pass."""

    floor = S3_ADMISSION_FLOOR_POLICY
    worst_q = worst_ratio = 1.0
    worst_jacobian = 1.0
    for alpha in np.linspace(15.0, 60.0, 91):
        for beta in np.linspace(15.0, 150.0, 271):
            gamma = 180.0 - alpha - beta
            if gamma < 15.0 or max(alpha, beta, gamma) > 150.0:
                continue
            item = evaluate_s3_admission(
                _triangle_from_angles(alpha, beta), element_owner_normals={5: (0.0, 0.0, 1.0)}
            ).elements[0]
            worst_q = min(worst_q, item.normalized_area)
            worst_ratio = max(worst_ratio, item.edge_ratio)
            worst_jacobian = min(worst_jacobian, item.minimum_scaled_jacobian)
    assert worst_q >= floor.minimum_normalized_area
    assert worst_q == pytest.approx(0.302169, abs=1e-6)
    assert worst_ratio <= floor.maximum_edge_ratio
    assert worst_jacobian >= floor.minimum_scaled_jacobian


@pytest.mark.parametrize("seed", range(12))
def test_edges_of_the_selected_triangles_are_judged_as_among_all_shells(seed: int) -> None:
    from anymesher.s3_quality import _directed_edge_violations

    rng = np.random.default_rng(seed)
    quads, tris, sheets = {}, {}, {1: [], 2: [], 3: []}
    for element in rng.permutation(60).tolist():
        corners = rng.choice(14, 4, replace=False).tolist()
        if rng.random() < 0.5:
            tris[element] = tuple(corners[:3])
        else:
            quads[element] = tuple(corners)
        for sheet in rng.choice(3, int(rng.choice((0, 1, 1, 1, 2))), replace=False).tolist():
            sheets[sheet + 1].append(element)
    lines = [tuple(rng.choice(14, 2, replace=False).tolist()) for _ in range(40)]
    mesh = Mesh(nodes={node: rng.random(3) for node in range(14)}, quads=quads, tris=tris,
                elements_of_sheet=sheets, declared_plate_junction_edges=lines)
    selected = frozenset(sorted(tris)[: 1 + seed % 5])
    judged = {tuple(sorted((mesh.tris[element][i], mesh.tris[element][(i + 1) % 3])))
              for element in selected for i in range(3)}
    everything, junctions = _directed_edge_violations(mesh, frozenset(mesh.shells))  # no shell is left out
    found = _directed_edge_violations(mesh, selected)
    assert found == (
        tuple(text for text in everything if any(text.startswith(f"edge {edge} ") for edge in judged)),
        tuple(edge for edge in junctions if edge in judged))
    assert found[0] or found[1]


def test_edge_check_reads_every_shell_as_before() -> None:
    from anymesher.s3_quality import _directed_edge_violations

    # One ID in both tables: the corners are those of the quad.
    both = Mesh(tris={10: (5, 6, 7)}, quads={10: (1, 2, 3, 4), 20: (1, 2, 8, 9)})
    found, _ = _directed_edge_violations(both, frozenset({10}))
    assert found == ("edge (1, 2) has equal traversal in elements 10 and 20",)
    text = Mesh(tris={10: (1, 2, 3)}, quads={20: ("1", "2", "4", "5")})
    assert len(_directed_edge_violations(text, frozenset({10}))[0]) == 1
    # A faulty shell away from the triangles is still an error.
    with pytest.raises(ValueError):
        _directed_edge_violations(Mesh(tris={10: (1, 2, 3)}, quads={20: ("bad", 4, 5, 6)}), frozenset({10}))
    with pytest.raises(ValueError):
        _directed_edge_violations(Mesh(tris={10: (1, 2, 3)}, quads={20: (7, 4, 5, 6)},
                                       elements_of_sheet={"bad": [20]}), frozenset({10}))
    with pytest.raises(ValueError):
        _directed_edge_violations(Mesh(tris={10: (1, 2, 3)}, quads={float("inf"): ("bad", 4, 5, 6)}), frozenset({10}))
    with pytest.raises(OverflowError):
        _directed_edge_violations(Mesh(tris={10: (1, 2, 3)}, quads={float("inf"): (7, 4, 5, 6)}), frozenset({10}))
    with pytest.raises(KeyError):
        _directed_edge_violations(Mesh(tris={20: (1, 2, 3)}, quads={10.5: (1, 2, 4, 5)}), frozenset({20}))
    same = Mesh(tris={10: (5, 6, 7)}, quads={10.5: (1, 2, 3, 4), 20: (1, 2, 8, 9)}, elements_of_sheet={1: [10, 10.5, 20]})
    with pytest.raises(KeyError):
        _directed_edge_violations(Mesh(quads=same.quads, tris={11: (5, 6, 7)}), frozenset({10}))
    assert _directed_edge_violations(same, frozenset({10}))[0] == (
        "edge (1, 2) has equal traversal in elements 10 and 20",)
    single = Mesh(tris={10: (1, 1, 2)}, quads={20: (1,)})
    assert _directed_edge_violations(single, frozenset({10}))[0] == (
        "edge (1, 1) has equal traversal in elements 10 and 20",)
    # The rows are sorted as pairs: IDs that compare equal are an error where their rows cannot be compared.
    pairs = {np.float32(0.1): (4, 5, 6, 7), 0.1: [8, 9, 10, 11]}
    if len(pairs) == 2 and np.float32(0.1) == 0.1:
        with pytest.raises(TypeError):
            _directed_edge_violations(Mesh(tris={100: (1, 2, 3)}, quads=pairs), frozenset({100}))
