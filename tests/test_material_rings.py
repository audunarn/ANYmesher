"""Non-orthogonal openings must keep their literal owner chains."""
from importlib.util import find_spec

import numpy as np
import pytest
from anygeometry import OrientedEdge, trim_face, to_dict
from anygeometry.nurbs import CurveOnSurface, NurbsCurve
from anymesher import generate_hybrid_mesh_result
from anymesher.quality import verify_mesh_quality
from anymesher.refinement import Refinement
from nurbs_patch_fixtures import K1, K2, patch_model
from test_qf_nurbs_s2_route import request


def openings(kind, centers=((.5, .5, .22),)):
    m, f = patch_model("warp_0.1")
    support = m.faces[f].surface
    loops = []
    for x, y, r in centers:
        uv = [(x-r, y), (x, y+r), (x+r, y), (x, y-r)]
        ids = m.add_points(support.evaluate(*p) for p in uv)
        loop = []
        for i, (a, b) in enumerate(zip(uv, uv[1:]+uv[:1])):
            control = (a[0]+b[0]-x, a[1]+b[1]-y)
            j = (i+1)%4
            if i % 2:
                a, b = b, a
            pc = (NurbsCurve(1, K1, (a, b)) if kind == "diamond"
                  else NurbsCurve(2, K2, (a, control, b),
                                  weights=(1., .5**.5, 1.) if kind == "circle" else None))
            start, end = (ids[i], ids[j]) if not i % 2 else (ids[j], ids[i])
            e = m.add_curve(start, end, CurveOnSurface(support, pc))
            loop.append(OrientedEdge(e, not i % 2))
        loops.append(tuple(loop))
    trim_face(m, f, tuple(loops))
    return m, f


@pytest.mark.parametrize("kind", ["diamond", "rounded", "circle", "paired", "quadratic", "graded"])
def test_material_ring(kind):
    high = kind == "quadratic"
    if high and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    centers = ((.5, .5, .25 if high else .22),)
    if kind == "paired":
        centers = ((.25, .5, .125), (.75, .5, .125))
    m, face = openings("diamond" if high else kind, centers)
    before = to_dict(m)
    options = {}
    if kind == "graded":
        options["refinements"] = [Refinement(size=.095, center=(0., 0., 0.), radius=.2)]
    result = generate_hybrid_mesh_result(m, **request(
        target_size=.085 if kind == "paired" else .13, geometry_approximation_error=.04,
        element_policy="all-quad", order="quadratic" if high else "linear", **options))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    reports = mesh.hybrid_diagnostics["triangulation_backend_by_face"]
    assert reports.get(face, reports.get(str(face)))["material_grid_candidate"] == "annular"
    check_openings(m, face, mesh, centers, high, kind)


def test_final_growth_limit_alone_does_not_resize_rings():
    from anymesher import MeshError

    m, _ = openings("diamond", ((.5, .5, .16),))
    before = to_dict(m)
    with pytest.raises(MeshError, match=r"growth violations=[1-9]") as caught:
        generate_hybrid_mesh_result(m, **request(
            target_size=.085, geometry_approximation_error=.04, element_policy="all-quad",
            quality_options={"max_element_growth": 1.30}))
    assert caught.value._requested_quality_rejection and before == to_dict(m)


@pytest.mark.parametrize("option", ["quality_options", "_native_surface_options"])
def test_tight_growth_around_diamond(option):
    from anymesher.structured import StructuredMeshingOptions

    centers = ((.5, .5, .16),)
    m, face = openings("diamond", centers)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        target_size=.085, geometry_approximation_error=.04, element_policy="all-quad",
        ring_growth_target=1.30 if option == "quality_options" else 1.5,
        **{option: StructuredMeshingOptions(max_element_growth=1.30)}))
    mesh = result.mesh
    assert before == to_dict(m) and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    check_openings(m, face, mesh, centers, False, "diamond")
    # Recompute adjacent size ratios directly from published corner positions.
    sizes = {}
    for cell in mesh.quads.values():
        xyz = np.array([mesh.nodes[n] for n in cell])
        size = np.linalg.norm(np.roll(xyz, -1, axis=0)-xyz, axis=1).mean()
        for a, b in zip(cell, (*cell[1:], cell[0])):
            other = sizes.setdefault(tuple(sorted((a, b))), size)
            assert max(size, other) <= 1.30*min(size, other)


@pytest.mark.parametrize("cancel", [False, True])
def test_graded_trials_preserve_stations_on_refusal_or_cancel(cancel):
    from anymesher.quad._annular_grid import fit_rings

    axis = np.linspace(0., 1., 13)
    grid = np.stack(np.meshgrid(axis, axis), axis=-1)
    vertices = np.array([[.34, .5], [.5, .66], [.66, .5], [.5, .34]])
    loop = [(i, True) for i in range(4)]
    stations = {10: (0., .5, 1.)}
    stages = []

    def sample(i, t):
        return vertices[i]+t[:, None]*(vertices[(i+1)%4]-vertices[i])

    def check(stage):
        if stage == "quad-first:annular-grading":
            stages.append(stage)
            if cancel:
                raise RuntimeError("cancel graded fit")

    def fit():
        return fit_rings(grid, [loop], sample, stations, 1000, check,
                         lift=lambda uv: np.column_stack((uv, np.zeros(len(uv)))),
                         accept=lambda layers, keys: False)

    if cancel:
        with pytest.raises(RuntimeError, match="cancel graded fit"):
            fit()
    else:
        assert fit() is None
    assert stages and stations == {10: (0., .5, 1.)}


def check_openings(m, face, mesh, centers, high, kind):
    incidence = {}
    area = 0.
    for cell in mesh.quads.values():
        assert len(cell) == (8 if high else 4)
        x, y, z = np.array([mesh.nodes[node] for node in cell[:4]]).T
        assert np.allclose(z, .1*x*y, rtol=0., atol=1.e-12)
        signed = .5*(x @ np.roll(y, -1)-y @ np.roll(x, -1))
        assert signed > 0.
        area += signed
        for cx, cy, radius in centers:
            assert abs(x.mean()-cx)+abs(y.mean()-cy) > radius
        for i in range(4):
            a, b = cell[i], cell[(i+1)%4]
            mid = cell[i+4] if high else None
            incidence.setdefault(tuple(sorted((a, b))), []).append((a, mid, b))
    expected = 1.
    step = 2 if high else 1
    for j, loop in enumerate((m.faces[face].loop, *m.faces[face].holes)):
        for use in loop:
            chain = mesh.nodes_of_edge[use.edge]
            for i in range(0, len(chain)-1, step):
                a, b = chain[i], chain[i+step]
                mid = chain[i+1] if high else None
                rows = incidence.pop(tuple(sorted((a, b))))
                assert rows in ([(a, mid, b)], [(b, mid, a)])
                if j and high:
                    cx, cy, radius = centers[j-1]
                    x, y, z = mesh.nodes[mid]
                    assert abs(x-cx)+abs(y-cy) == pytest.approx(radius, abs=1.e-12, rel=0.)
                    assert z == pytest.approx(.1*x*y, abs=1.e-12, rel=0.)
                if j:
                    cx, cy, radius = centers[j-1]
                    x, y, _ = mesh.nodes[a]
                    u, v, _ = mesh.nodes[b]
                    expected -= .5*abs((x-cx)*(v-cy)-(y-cy)*(u-cx))
                    if kind == "circle":
                        assert np.hypot(x-cx, y-cy) == pytest.approx(radius, abs=1.e-12, rel=0.)
    assert area == pytest.approx(expected, abs=1.e-12, rel=0.)
    for rows in incidence.values():
        assert len(rows) == 2 and rows[0] == rows[1][::-1]


@pytest.mark.parametrize("phase", ["quad-first:annular-quality", "NURBS ring boundary incidence"])
def test_cancel_ring_trial(phase):
    m, _ = openings("rounded")
    before = to_dict(m)
    stop = RuntimeError("ring cancellation")

    def cancel(stage):
        if stage == phase:
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, **request(
            target_size=.13, element_policy="all-quad", cancellation_check=cancel))
    assert caught.value is stop and before == to_dict(m)


def _sharp_opening():
    m, face = patch_model("warp_0.1")
    support = m.faces[face].surface
    uv = [(.25, .5), (.5, .625), (.75, .5), (.5, .375)]
    ids = m.add_points([support.evaluate(*x) for x in uv])
    uses = []
    for i, a in enumerate(uv):
        j = (i+1)%4
        side = CurveOnSurface(support, NurbsCurve(1, K1, (a, uv[j])))
        uses.append(OrientedEdge(m.add_curve(ids[i], ids[j], side), True))
    trim_face(m, face, (tuple(uses),))
    return m, face


@pytest.mark.parametrize("order", ["linear", "quadratic"])
def test_sharp_opening(order):
    if order == "quadratic" and find_spec("anygeometry._quadratic_source_cells") is None:
        pytest.skip("geometry provider lacks quadratic source cells")
    m, face = _sharp_opening()
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, **request(
        target_size=.115, geometry_approximation_error=.04, order=order, element_policy="all-quad"))
    mesh = result.mesh
    assert to_dict(m) == before and not result.connectivity.issues
    assert mesh.quads and not mesh.tris and verify_mesh_quality(mesh).ok
    assert mesh.hybrid_diagnostics["element_policy"]["faces"][face]["method"] == "parametric-tensor"
    for use in m.faces[face].holes[0][::2]:
        tip = mesh.nodes_of_edge[use.edge][0]
        assert sum(tip in cell[:4] for cell in mesh.quads.values()) == 3
    area = 0.
    for cell in mesh.quads.values():
        assert len(cell) == (4 if order == "linear" else 8)
        x, y, z = np.array([mesh.nodes[n] for n in cell[:4]]).T
        signed = .5*(x @ np.roll(y, -1)-y @ np.roll(x, -1))
        assert signed > 0. and abs(x.mean()-.5)+2*abs(y.mean()-.5) > .25
        area += signed
    assert area == pytest.approx(1.-.5*.25/2, rel=0., abs=1.e-12)


def test_cancel_sharp_opening_refinement():
    m, _ = _sharp_opening()
    before = to_dict(m)
    stop = RuntimeError("cancel station refinement")

    def cancel(stage):
        if stage == "material ring station refinement":
            raise stop

    with pytest.raises(RuntimeError) as caught:
        generate_hybrid_mesh_result(m, **request(
            target_size=.115, geometry_approximation_error=.04, element_policy="all-quad",
            cancellation_check=cancel))
    assert caught.value is stop and before == to_dict(m)
