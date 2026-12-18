"""Explicit source profile retaining an already faceted hull through the existing owner assembly/conformance route."""
import numpy as np
from .floating_source_mesh import build_wet_source_mesh, SourceMeshError

PROFILE_NAME = 'faceted_hull_v1'
QUAD_PROFILE_NAME = 'faceted_quad_hull_v1'
CAPACITIES = {PROFILE_NAME:2500,QUAD_PROFILE_NAME:4000}


def normalise_profile(profile):
    if not isinstance(profile,dict) or set(profile)!={'name','full_panel_limit'} or profile['name'] not in CAPACITIES:
        raise SourceMeshError('unknown or invalid faceted hull source profile')
    limit=profile['full_panel_limit']
    ceiling=CAPACITIES[profile['name']]
    if isinstance(limit,bool) or not isinstance(limit,int) or not 4<=limit<=ceiling:
        raise SourceMeshError(f'faceted hull full_panel_limit must be an integer in 4..{ceiling}')
    return dict(name=profile['name'],full_panel_limit=limit)


def build_faceted_source(plates,profile):
    profile=normalise_profile(profile)
    if not plates: raise SourceMeshError('no faceted wet hull plates')
    # The maximum existing edge explicitly prevents extra size subdivision. Owner conformity still splits real T junctions,
    # and its unchanged area/closure/tolerance checks remain mandatory. No input face or pressure area is coarsened/dropped.
    largest=max(float(np.linalg.norm(np.roll(np.asarray(p['polygon']),-1,axis=0)-p['polygon'],axis=1).max()) for p in plates)
    if not np.isfinite(largest) or largest<=0: raise SourceMeshError('invalid faceted hull edge length')
    base_limit=profile['full_panel_limit']//3 if profile['name']==QUAD_PROFILE_NAME else profile['full_panel_limit']
    built=build_wet_source_mesh(plates,size=2*largest,max_panels=base_limit,require_closed=True)
    built['provenance'].update(generator='anymesher.floating_panel_source.v1',source_profile=profile,
                               subdivision='existing convex plate fans; owner conforming edge subdivision only')
    if profile['name']!=QUAD_PROFILE_NAME:return built
    vertices=[];index={};faces=[];polygons=[];labels=[]
    for tri,label in zip(built['triangles'],built['labels']):
        a,b,c=np.asarray(tri);ab,bc,ca,centre=(a+b)/2,(b+c)/2,(c+a)/2,(a+b+c)/3
        for points in ((a,ab,centre,ca),(b,bc,centre,ab),(c,ca,centre,bc)):
            face=[]
            for point in points:
                key=tuple(point)
                if key not in index:index[key]=len(vertices);vertices.append(point)
                face.append(index[key])
            faces.append(face);polygons.append(np.array(points));labels.append(label)
    provenance=dict(built['provenance'],generator='anymesher.floating_panel_source.quad.v1',native_panel='quad',
        panels=len(faces),base_triangles=len(built['triangles']),budget=profile['full_panel_limit'],source_profile=profile,
        subdivision='each conforming source triangle partitioned into three exact planar quads')
    return dict(vertices=np.array(vertices),faces=np.array(faces,dtype=np.int64),polygons=tuple(polygons),labels=tuple(labels),provenance=provenance)
