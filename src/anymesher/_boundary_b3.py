"""Build B2s and straight-sided B3s directly on the final shared shell registry."""
import numpy as np

from anygeometry.curves import Arc, Straight

from ._stage_cancellation import check_stage
from .errors import MeshError
from ._independent_beams import CHORD_CURVES, curved_shell_parameters
from .mapped import _build_offset_nodes, _Counter
from .mesh import Coupling, Mesh


def all_boundary_beams(geometry, edges, faces, *, quadratic=True):
    """Only a topological edge use grants access to the shell stations."""
    selected = set(faces)
    return bool(edges) and all(
        (not quadratic or isinstance(geometry.edges[e].curve, (Straight, *CHORD_CURVES)))
        and selected.intersection(geometry.faces_using_edge(e))
        for e in edges
    )


def _affine_source(curve, check):
    """Prove that a material line is affine in its stored parameter."""
    from fractions import Fraction as Q
    from anygeometry.nurbs import CurveOnSurface

    if isinstance(curve, Straight):
        return True
    if not isinstance(curve, CurveOnSurface):
        return False
    pc, surface = curve.pcurve, curve.support
    if (pc.degree != 1 or len(pc.controls) != 2
            or (pc.weights is not None and pc.weights[0] != pc.weights[1])):
        return False
    start, end = pc.exact_point(0), pc.exact_point(1)
    if any(not 0 <= t <= 1 for t in (*start, *end)) or start == end:
        return False
    breaks = {Q(0), Q(1)}
    degree = 0
    for k, name in enumerate(("u", "v")):
        if start[k] == end[k]:
            continue
        degree += getattr(surface, "degree_"+name)
        low, high = map(Q, getattr(surface, name+"_range"))
        for knot in getattr(surface, "knots_"+name):
            t = ((Q(knot)-low)/(high-low)-start[k])/(end[k]-start[k])
            if 0 < t < 1:
                breaks.add(t)
    breaks = sorted(breaks)
    a, b = curve.exact_point(0), curve.exact_point(1)

    def on_line(t):
        return curve.exact_point(t) == tuple(x+t*(y-x) for x, y in zip(a, b))

    # In each knot span, numerator minus affine chord times denominator
    # has degree at most degree+1. Check degree+2 distinct interior roots
    # in exact rational arithmetic, plus the actual internal knot values.
    for lo, hi in zip(breaks, breaks[1:]):
        check_stage(check, "material beam affine proof")
        if lo and not on_line(lo):
            return False
        if not all(on_line(lo+(hi-lo)*Q(i, degree+3)) for i in range(1, degree+3)):
            return False
    return True


def build_boundary_beams(geometry, mesh, edges, offsets, check, *, material=False):
    """Append beams on final chains. Material offsets carry explicit nodal ties."""
    if mesh.beams or mesh.couplings:
        raise MeshError("boundary beam assembly requires an uncoupled shell")
    stride = 2 if mesh.is_quadratic else 1
    node_ids = _Counter()
    node_ids.take(max(mesh.nodes, default=0))
    element = max((*mesh.tris, *mesh.quads), default=0)
    # Only the end stations are offset along owner normals. The solver
    # requires a chord midpoint even for an eccentric beam on a circular arc.
    corners = Mesh(nodes=mesh.nodes)
    registry = {}
    arcs = []
    tied = {}
    for edge in edges:
        check_stage(check, "quad-first:boundary-beam-generation")
        axis = mesh.nodes_of_edge.get(edge, ())
        if len(axis) <= stride or (len(axis)-1) % stride:
            raise MeshError(f"edge {edge} lacks a complete shell chain")
        offset = np.asarray(offsets.get(edge, 0.), dtype=float)
        if offset.ndim > 1 or offset.size not in (1, 3) or not np.isfinite(offset).all():
            raise MeshError(f"beam offset for line {edge} must be a finite scalar or 3-vector")
        ends = axis[::stride]
        if np.any(offset):
            corners.nodes_of_edge[edge] = ends
            _build_offset_nodes(geometry, corners, edge, offset, node_ids, registry)
            ends = corners.offset_nodes_of_edge[edge]
        curved = mesh.is_quadratic and not material and isinstance(
            geometry.edges[edge].curve, CHORD_CURVES)
        if curved and not isinstance(geometry.edges[edge].curve, Arc):
            # Check the actual promoted shell chain before generating any
            # chords. An angular fraction need not be a source parameter.
            tol = geometry.tolerance.effective_length(geometry.edge_length(edge))
            parameters = curved_shell_parameters(geometry, mesh, edge, axis, tol)
            expected = geometry.sample_edge(edge, .5*(parameters[:-1:2]+parameters[2::2]))
            actual = np.asarray([mesh.nodes[n] for n in axis[1::2]])
            if not np.all(np.linalg.norm(expected-actual, axis=1) <= tol):
                raise MeshError(f"edge {edge} has inconsistent quadratic source stations")
        chord_axis = curved or edge in corners.offset_nodes_of_edge
        if mesh.is_quadratic and material and not chord_axis:
            chord_axis = not _affine_source(geometry.edges[edge].curve, check)
        if curved or (material and mesh.is_quadratic and chord_axis):
            arcs.append(edge)
        chain = [ends[0]]
        elements = []
        for i, (a, b) in enumerate(zip(ends, ends[1:])):
            if i % 128 == 0:
                check_stage(check, "quad-first:boundary-beam-segments")
            element += 1
            if mesh.is_quadratic:
                mid = axis[2*i+1]
                if chord_axis:
                    mid = node_ids.next()
                    mesh.nodes[mid] = .5 * (mesh.nodes[a] + mesh.nodes[b])
                chain.append(mid)
            chain.append(b)
            mesh.beams[element] = tuple(chain[-stride-1:])
            elements.append(element)
        mesh.elements_of_edge[edge] = elements
        if chord_axis:
            mesh.offset_nodes_of_edge[edge] = chain
            if material:
                for node, master in zip(chain, axis, strict=True):
                    if node == master:
                        continue
                    if node in tied:
                        if tied[node] != master:
                            raise MeshError("material beam station has conflicting shell masters")
                        continue
                    tied[node] = master
                    element += 1
                    mesh.couplings[element] = Coupling.node_to_node(
                        node, master, mesh.nodes[node]-mesh.nodes[master])

    if arcs:
        mesh.hybrid_diagnostics["curved_beam_b3"] = {
            "contract": "straight_sided_b3_chord_midside",
            "edges": arcs,
            "shell_midsides": ("source_material" if material else
                               "source_arc" if all(isinstance(geometry.edges[e].curve, Arc) for e in arcs)
                               else "source_curve"),
            "beam_midsides": "chord_midpoint_of_beam_end_nodes",
        }
    mesh.hybrid_diagnostics["boundary_beam_edges"] = list(edges)
