"""Tests for anymesher.marine_panels (geometry/refusal only, no qualification)."""
from math import cos, sin, sqrt, tan

import numpy as np
import pytest

from anymesher.marine_panels import (MarinePanelError, build_prism_panels,
                                     refine_triangles)

L, B, T, D = 40.0, 10.0, 8.0, 3.0


def _kw(**over):
    kw = dict(length=L, beam=B, taper=T, draft=D, slope_x=0., slope_y=0.,
              rotation=np.eye(3), origin=(0., 0., -D), resolution=(3, 4, 4, 3),
              graded=False, max_panels=12288)
    kw.update(over)
    return kw


def _faces(mesh):
    for face, size in zip(mesh.faces, mesh.face_sizes):
        yield mesh.vertices[face[:size]]


def _area_and_moment(mesh):
    area, vol = 0., 0.
    for pts in _faces(mesh):
        for i in range(1, len(pts)-1):
            cross = np.cross(pts[i]-pts[0], pts[i+1]-pts[0])
            area += np.linalg.norm(cross)/2
            vol += pts[0] @ cross/6      # signed volume of origin-apex tetrahedron
    return area, vol


def _inclined(theta):
    c, s = cos(theta), sin(theta)
    rot = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return dict(rotation=rot, origin=(0., 0., -D*c), slope_x=tan(theta))


@pytest.mark.parametrize("graded", [False, True])
def test_upright_analytic_area_volume(graded):
    wet, lid = build_prism_panels(**_kw(graded=graded))
    plan = (L-T)*B
    slant = sqrt(T**2+(B/2)**2)
    wet_area, vol = _area_and_moment(wet)
    lid_area, _ = _area_and_moment(lid)
    assert wet_area == pytest.approx(plan+D*(2*(L-2*T)+4*slant), rel=1e-12)
    assert lid_area == pytest.approx(plan, rel=1e-12)
    assert vol == pytest.approx(plan*D, rel=1e-12)   # lid on z=0 adds nothing
    assert len(wet.faces)+len(lid.faces) == 2*(2*3+4)*(4+3)
    assert np.all(lid.vertices[:, 2] == 0.)


def test_inclined_plane_waterline_and_volume():
    theta = 0.08
    wet, lid = build_prism_panels(**_kw(**_inclined(theta)))
    assert np.all(lid.vertices[:, 2] == 0.)
    wet_area, vol = _area_and_moment(wet)
    assert vol == pytest.approx((L-T)*B*D, rel=1e-11)
    lid_area, _ = _area_and_moment(lid)
    # Cut plane is tilted by theta from the prism's local horizontal.
    assert lid_area == pytest.approx((L-T)*B/cos(theta), rel=1e-11)
    # Every wet vertex is at or below the waterline.
    assert wet.vertices[:, 2].max() == 0.


def test_collapsed_ends_have_triangles_and_three_points():
    wet, lid = build_prism_panels(**_kw())
    assert int(np.sum(wet.face_sizes == 3)) == 2*4
    assert int(np.sum(lid.face_sizes == 3)) == 2*4
    for mesh in (wet, lid):
        for face, size in zip(mesh.faces, mesh.face_sizes):
            assert len(set(face[:size])) == size
            assert np.all(face[size:] == -1)
    # Tip of the lid is a single shared point.
    tip = [v for v in lid.vertices if v[0] == -L/2]
    assert len(tip) == 1


def test_outputs_immutable_and_deterministic():
    one = build_prism_panels(**_kw(graded=True))
    two = build_prism_panels(**_kw(graded=True))
    for a, b in zip(one, two):
        assert np.array_equal(a.vertices, b.vertices)
        assert np.array_equal(a.faces, b.faces)
        assert not a.vertices.flags.writeable and not a.faces.flags.writeable
        with pytest.raises(ValueError):
            a.faces[0, 0] = 1


@pytest.mark.parametrize("over", [
    dict(resolution=(0, 4, 4, 3)), dict(resolution=(3, 4, 1, 3)),
    dict(resolution=(3, 257, 4, 3)), dict(resolution=(3.0, 4, 4, 3)),
    dict(resolution=(True, 4, 4, 3)), dict(resolution=(3, 4, 4)),
    dict(graded=1), dict(max_panels=10), dict(max_panels=True),
    dict(length=float("nan")), dict(beam=-1.), dict(taper=0.), dict(taper=20.),
    dict(draft=float("inf")), dict(slope_x=float("nan")),
    dict(rotation=np.diag([1., 1., -1.])), dict(rotation=np.eye(3)*1.01),
    dict(rotation=np.eye(2)), dict(origin=(0., 0.)), dict(origin=(0., 0., -D-0.01)),
    dict(slope_x=0.01),                       # inconsistent with upright waterline
    dict(slope_x=0.2, rotation=_inclined(0.2)["rotation"], origin=(0., 0., -D*cos(0.2))),
])
def test_refusals(over):
    with pytest.raises(MarinePanelError):
        build_prism_panels(**_kw(**over))


def test_dry_refused():
    with pytest.raises(MarinePanelError):
        build_prism_panels(**_kw(**{**_inclined(0.2), "draft": 3.0}))


def test_budget_checked_before_allocation():
    # 256^2*... would be enormous; must refuse on the count alone.
    with pytest.raises(MarinePanelError):
        build_prism_panels(**_kw(resolution=(256, 256, 256, 256)))


# --- refine_triangles -------------------------------------------------------

def _quad_plane():
    v = np.array([[0, 0, 0], [1, 0, 0.5], [1, 1, 1.0], [0, 1, 0.5]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    return v, f


def test_refine_shared_midpoints_and_geometry():
    v, f = _quad_plane()
    nv, nf = refine_triangles(v, f, max_panels=100)
    assert np.array_equal(nv[:4], v)
    assert len(nv) == 4+5 and len(nf) == 8        # 5 undirected edges, one midpoint each
    assert len({tuple(p) for p in nv}) == len(nv)
    assert np.array_equal(nv[4], 0.5*(v[0]+v[1]))
    assert np.array_equal(nv[5], 0.5*(v[1]+v[2]))
    def area(vv, ff):
        return sum(np.linalg.norm(np.cross(vv[b]-vv[a], vv[c]-vv[a]))/2 for a, b, c in ff)
    assert area(nv, nf) == pytest.approx(area(v, f), rel=1e-14)
    for a, b, c in nf:                              # winding preserved, coplanar plane
        n = np.cross(nv[b]-nv[a], nv[c]-nv[a])
        n0 = np.cross(v[1]-v[0], v[2]-v[0])
        assert n @ n0 > 0
        assert abs((nv[a]-v[0]) @ n0) < 1e-14
    again = refine_triangles(v, f, max_panels=100)
    assert np.array_equal(nv, again[0]) and np.array_equal(nf, again[1])


def test_refine_open_boundary_kept():
    v, f = _quad_plane()
    _, nf = refine_triangles(v, f, max_panels=100)
    counts = {}
    for tri in nf:
        for i in range(3):
            e = (int(tri[i]), int(tri[(i+1) % 3]))
            counts[e] = counts.get(e, 0)+1
    boundary = [e for e in counts if (e[1], e[0]) not in counts]
    assert len(boundary) == 8                       # 4 original boundary edges, each halved


@pytest.mark.parametrize("v,f,mp", [
    (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]), np.array([[0, 1, 2]]), 3),     # budget
    (np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.]]), np.array([[0, 1, 2]]), 10),    # collinear
    (np.array([[0, 0, 0], [1, 0, 0], [0, 1, np.nan]]), np.array([[0, 1, 2]]), 10),
    (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]), np.array([[0, 1, 1]]), 10),
    (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]), np.array([[0, 1, 3]]), 10),
    (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]), np.array([[0., 1, 2]]), 10),   # float idx
    (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0.]]), np.array([[0, 1, 2], [2, 0, 1]]), 10),
    (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0.]]),
     np.array([[0, 1, 2], [0, 1, 3]]), 10),                                      # same-direction edge
    (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1.]]),
     np.array([[0, 1, 2], [1, 0, 3], [0, 1, 4]]), 100),                          # non-manifold
])
def test_refine_refusals(v, f, mp):
    with pytest.raises(MarinePanelError):
        refine_triangles(v, f, max_panels=mp)


def test_inspection_trapezoid_centroid_and_index_types():
    from types import SimpleNamespace
    from anymesher.panel_inspection import panel_arrays, panel_geometry

    mesh = SimpleNamespace(vertices=[[0, 0, 0], [2, 0, 0], [1, 1, 0], [0, 1, 0]],
                           faces=[[0, 1, 2, 3]])
    geom = panel_geometry(panel_arrays(mesh))
    assert geom.centroids[0] == pytest.approx([7/9, 4/9, 0])
    mesh.faces = [[0, 1, 2.1, 3]]
    with pytest.raises(ValueError):
        panel_arrays(mesh)


def test_nominal_size_and_triangle_option():
    from anygeometry.marine_prism import WetPrism
    from anymesher.marine_panels import mesh_prism, nominal_resolution, panel_count

    shape = WetPrism(L, B, T, D, 0., 0., np.eye(3), [0., 0., -D])
    counts = nominal_resolution(shape, 2.)
    assert counts == (4, 12, 5, 2)
    opts = dict(resolution=counts, graded=True, max_panels=12288)
    base = mesh_prism(shape, **opts)
    triangles = mesh_prism(shape, **opts, topology="triangles")
    target = panel_count(*counts, topology="triangles")
    assert target == sum(len(m.faces) for m in triangles)
    for quad, tri in zip(base, triangles):
        assert tri.faces.shape[1] == 3 and np.all(tri.face_sizes == 3)
        assert _area_and_moment(quad) == pytest.approx(_area_and_moment(tri), rel=1e-12)
    with pytest.raises(MarinePanelError):
        mesh_prism(shape, **dict(opts, max_panels=target-1), topology="triangles")
    with pytest.raises(MarinePanelError):
        nominal_resolution(shape, 0.)


def test_import_symmetry_dry_panels_and_refusals():
    from anymesher.marine_panels import index_wet_panels
    # Starboard half of a 4 x 2 x 1 box, plus an above-water panel.
    raw = np.array([
        [[-2,0,-1], [-2,1,-1], [2,1,-1], [2,0,-1]],
        [[2,1,-1], [-2,1,-1], [-2,1,0], [2,1,0]],
        [[2,0,-1], [2,1,-1], [2,1,0], [2,0,0]],
        [[-2,1,-1], [-2,0,-1], [-2,0,0], [-2,1,0]],
        [[2,1,0], [-2,1,0], [-2,1,1], [2,1,1]],
    ], float)
    for triangles in (True, False):
        mesh = index_wet_panels(raw, (0,1), triangles=triangles)
        assert _area_and_moment(mesh) == pytest.approx((20., 8.))
        assert len(mesh.faces) == (16 if triangles else 8)
    with pytest.raises(MarinePanelError):
        index_wet_panels(raw)
    raw[1, 2, 2] = 1.
    with pytest.raises(MarinePanelError, match="cross"):
        index_wet_panels(raw, (0,1))
