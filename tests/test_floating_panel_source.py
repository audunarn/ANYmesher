import numpy as np
import pytest
from anymesher.floating_panel_source import build_faceted_source,normalise_profile
from anymesher.floating_source_mesh import SourceMeshError

PROFILE=dict(name='faceted_hull_v1',full_panel_limit=2500)


def plates():
    return [dict(label=str(i),polygon=np.array(p,dtype=float)) for i,p in enumerate([
        [(0,-1,-2),(0,1,-2),(4,1,-2),(4,-1,-2)],
        [(0,-1,-2),(4,-1,-2),(4,-1,0),(0,-1,0)],
        [(0,1,-2),(0,1,0),(4,1,0),(4,1,-2)],
        [(0,-1,-2),(0,-1,0),(0,1,0),(0,1,-2)],
        [(4,-1,-2),(4,1,-2),(4,1,0),(4,-1,0)]])]


def test_facets_are_retained_without_automatic_size_refinement():
    built=build_faceted_source(plates(),PROFILE)
    assert len(built['triangles'])==10
    assert built['provenance']['closed_hull_verified']
    assert built['provenance']['source_profile']==PROFILE
    T=np.array(built['triangles'])
    assert .5*np.linalg.norm(np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0]),axis=1).sum()==pytest.approx(32.)


@pytest.mark.parametrize('profile',[dict(PROFILE,extra=True),dict(PROFILE,full_panel_limit=True),dict(PROFILE,name='unknown')])
def test_unknown_profile_and_invalid_cap_refuse(profile):
    with pytest.raises(SourceMeshError):normalise_profile(profile)


def test_budget_and_open_hull_refuse():
    with pytest.raises(SourceMeshError,match='budget'):build_faceted_source(plates(),dict(PROFILE,full_panel_limit=4))
    with pytest.raises(SourceMeshError):build_faceted_source(plates()[1:],PROFILE)


def test_three_quad_partition_conserves_area_and_first_moment_of_every_parent_triangle():
    from anygeometry.floating_overlap import polygon_plane
    original=build_faceted_source(plates(),PROFILE)
    refined=build_faceted_source(plates(),dict(name='faceted_quad_hull_v1',full_panel_limit=4000))
    assert len(refined['faces'])==30
    for i,tri in enumerate(original['triangles']):
        parts=[polygon_plane(p) for p in refined['polygons'][3*i:3*i+3]]
        area=.5*np.linalg.norm(np.cross(tri[1]-tri[0],tri[2]-tri[0]))
        assert sum(p[2] for p in parts)==pytest.approx(area,rel=1e-13)
        np.testing.assert_allclose(sum(p[1]*p[2] for p in parts),area*tri.mean(axis=0),rtol=0,atol=1e-13)
