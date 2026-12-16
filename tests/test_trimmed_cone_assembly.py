from math import pi, cos, sin
from anygeometry import Cone, GeometryModel, OrientedEdge, trim_face, to_dict
from anymesher import generate_hybrid_mesh_result
from anymesher.refinement import Refinement
from anymesher.quality import verify_mesh_quality
import pytest


def _frustum(reverse=False):
    m = GeometryModel()
    pitch = pi/4
    angles = [i*pitch for i in range(8)]
    bottom = m.add_points([(2*cos(t), 2*sin(t), 0.) for t in angles])
    top = m.add_points([(cos(t), sin(t), 3.) for t in angles])
    generators = [m.add_line(a,b) if i%2 == 0 else m.add_line(b,a)
                  for i,(a,b) in enumerate(zip(bottom, top))]
    faces = []
    for i,t in enumerate(angles):
        j = (i+1)%8
        a = t+pitch/2
        lo = m.add_arc(bottom[i], m.add_point(2*cos(a),2*sin(a),0.), bottom[j])
        hi = m.add_arc(top[i], m.add_point(cos(a),sin(a),3.), top[j])
        loop = (OrientedEdge(lo, True), OrientedEdge(generators[j], j%2 == 0),
                OrientedEdge(hi, False), OrientedEdge(generators[i], i%2 == 1))
        surface = Cone((0.,0.,0.), (0.,0.,1.), (1.,0.,0.), 2.,1.,3.,t,pitch)
        if reverse and i%2:
            surface = Cone((0.,0.,3.), (0.,0.,-1.), (1.,0.,0.), 1.,2.,3.,-t,-pitch)
        faces.append(m.add_face_from_loop(loop[i%4:]+loop[:i%4], surface=surface))
    f = faces[0]
    s = m.faces[f].surface
    uv = [(.24,.25),(.24,.75),(.76,.75),(.76,.25)]
    p = [m.add_point(*s.evaluate(*a)) for a in uv]
    edges = [m.add_line(p[0],p[1]), m.add_arc(p[1],m.add_point(*s.evaluate(.5,.75)),p[2]),
             m.add_line(p[2],p[3]), m.add_arc(p[3],m.add_point(*s.evaluate(.5,.25)),p[0])]
    trim_face(m, f, (tuple(OrientedEdge(e,True) for e in edges),))
    m.add_sheet(tuple(faces))
    return m, faces, generators


@pytest.mark.parametrize("reverse", [False, True])
def test_assembly(reverse):
    m, faces, lines = _frustum(reverse)
    before = to_dict(m)
    result = generate_hybrid_mesh_result(m, target_size=.34, order="quadratic",
        element_policy="all-quad", face_element_policies={faces[-1]:"triangle-only",faces[1]:"quad-first"},
        beam_edges=[lines[0]], refinements=[Refinement(size=.19,radius=.44,center=(1.5,0.,1.5))])
    assert before == to_dict(m)
    mesh = result.mesh
    assert mesh.quads and mesh.tris and verify_mesh_quality(mesh).ok
    assert not result.connectivity.issues
    assert set(mesh.elements_of_face[faces[-1]]) <= mesh.tris.keys()
    assert set(mesh.elements_of_face[faces[1]]) <= mesh.quads.keys()
    for edge in lines:
        for face in m.faces_using_edge(edge):
            assert set(mesh.nodes_of_edge[edge]) <= {n for e in mesh.elements_of_face[face] for n in mesh.shells[e]}
    assert set(mesh.nodes_of_edge[lines[0]]) == {
        n for e in mesh.elements_of_edge[lines[0]] for n in mesh.beams[e]}
    for x, y, z in mesh.nodes.values():
        assert (x*x+y*y)**.5 == pytest.approx(2.-z/3, abs=1.e-9, rel=0.)
