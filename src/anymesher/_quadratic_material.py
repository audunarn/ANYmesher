"""Promote material cells in a shared registry before final owner publication."""
import numpy as np

from .errors import MeshError
from ._stage_cancellation import check_stage


def require_quadratic_owner():
    # The first provider with this contract ships the whole-cell evaluator.
    # This check only selects a route. Every literal cell must pass the
    # public owner validator, including on future providers.
    from importlib.util import find_spec
    if find_spec("anygeometry._quadratic_source_cells") is None:
        raise MeshError("NURBS approximation requires linear frontal material regions. "
                        "Quadratic T6/Q8 material cells require owner proof of midside geometry.")


def align_oblique_stations(curve, parameters):
    """Propose binary fractions before owner sampling of straight UV trims.

    On a diagonal such as (t, 1-t), arbitrary binary64 t can make 1-t
    round independently at each endpoint and midside. Keep 40 fractional
    bits, leaving room for subsequent owner bisections and half intervals.
    Only free seed parameters can change. Never round owner coordinates.
    The owner still checks the final literal UV triples exactly.
    """
    pcurve = getattr(curve, "pcurve", None)
    if pcurve is None or pcurve.degree != 1 or len(pcurve.controls) != 2:
        return parameters
    a, b = pcurve.controls
    if a[0] == b[0] or a[1] == b[1]:
        return parameters
    return binary_stations(parameters)


def material_stations(curve, parameters):
    """Reserve precision for affine subinterval maps and world-to-plane offsets.

    An axis-aligned trim can still have a non-unit range. Even when t is
    exactly represented, a+t*(b-a) need not fit in a binary64 owner row.
    Reduce only free proposals, never a prescribed or authenticated chain.
    """
    from anygeometry.curves import Straight
    if type(curve) is Straight:
        return binary_stations(parameters)
    pcurve = getattr(curve, "pcurve", None)
    if (pcurve is not None and pcurve.degree == 1 and len(pcurve.controls) == 2
            and (pcurve.weights is None or pcurve.weights[0] == pcurve.weights[1])):
        # In each varying coordinate choose a power-of-two step that
        # can still encode the exact image of a half-step. With slope
        # n/2**d, a b-bit station midpoint uses at most b+d+1 fractional
        # bits. Budget against the coarsest ulp on the interval.
        from fractions import Fraction
        from math import ulp
        bits = 46
        for a, b in zip(*pcurve.controls):
            if a == b:
                continue
            unit = Fraction(ulp(max(abs(float(a)), abs(float(b)))))
            step = abs(Fraction(float(b))-Fraction(float(a)))/unit
            if step.denominator == 1:
                twos = (step.numerator & -step.numerator).bit_length()-1
                bits = min(bits, twos-1)
        # Do not displace a free proposal more than the existing 40-bit
        # alignment. Insufficient precision still requires owner refusal.
        return binary_stations(parameters, bits=max(40, bits))
    return align_oblique_stations(curve, parameters)


def binary_stations(parameters, *, bits=40):
    """Align only free proposals. Preserve the complete chain if two would coincide."""
    rounded = np.ldexp(np.rint(np.ldexp(parameters, bits)), -bits)
    return rounded if np.all(np.diff(rounded) > 0.) else parameters


def _side(a, b):
    return (a, b) if a < b else (b, a)


def promote_material(mesh, registry, bindings, reserved, check):
    from anygeometry import evaluate_material_surface_region
    from .hybrid import _validate_promoted_element_family

    # Read the source correspondence before replacing any corner chain.
    # Only the final high-order map must meet the approximation ceiling.
    corner_uv = {}
    parameters = {}
    targets = {}
    for binding in bindings:
        binding.validate(check)
        rows = dict(binding._curvilinear_state.get("uv_by_node", {}))
        for interval in binding.boundary_intervals(mesh, registry, check):
            for node, uv in zip(interval.nodes, interval.uv, strict=True):
                if rows.setdefault(node, uv) != uv:
                    raise MeshError("inconsistent material corner UV")
        corner_uv[binding.representative] = rows
        for loop in binding.region.boundaries:
            for path in loop:
                edge = int(path.source_edge)
                if edge in parameters:
                    continue
                corners = sorted(registry.parameters(edge))
                values = []
                for a, b in zip(corners, corners[1:]):
                    mid = a+(b-a)*.5
                    if not a < mid < b:
                        raise MeshError("NURBS interval cannot represent a distinct midside")
                    values.extend((a, mid))
                parameters[edge] = (*values, corners[-1])
        for edge, points in binding.prepare_curvilinear_seed(parameters, check, refine=False).items():
            if targets.setdefault(edge, points) != points:
                raise MeshError("NURBS shared quadratic source stations disagree")

    next_id = max(mesh.nodes, default=0)+1
    def add_node(xyz):
        nonlocal next_id
        while next_id in reserved:
            next_id += 1
        mesh.nodes[next_id] = np.asarray(xyz, dtype=float)
        next_id += 1
        return next_id-1

    mids = {}
    for edge, values in sorted(parameters.items()):
        check_stage(check, "NURBS quadratic boundary")
        chain = mesh.nodes_of_edge[edge]
        if tuple(chain) != tuple(registry.require(edge, t).node_id for t in values[::2]):
            raise MeshError("NURBS corner registry changed before promotion")
        expanded = [chain[0]]
        for a, b, t in zip(chain[:-1], chain[1:], values[1::2], strict=True):
            key = _side(a, b)
            if key in mids:
                raise MeshError("NURBS ambiguous quadratic boundary side")
            point = targets[edge][t]
            node = mids[key] = add_node(point)
            registry.register(edge, t, point, node_id=node,
                              owner=bindings[0].geometry.handle("edge", edge))
            expanded.extend((node, b))
        mesh.nodes_of_edge[edge] = expanded

    boundary = mids
    for binding in bindings:
        mids = {}
        check_stage(check, "NURBS quadratic interior")
        face = binding.representative
        rows = corner_uv[face]
        interior = {}
        for element in mesh.elements_of_face[face]:
            corners = mesh.tris.get(element, mesh.quads.get(element))
            if not corners or len(corners) not in (3, 4) or any(n not in rows for n in corners):
                raise MeshError("material promotion lost a corner or its source chart row")
            for a, b in zip(corners, (*corners[1:], corners[0])):
                key = _side(a, b)
                if key in boundary:
                    mids[key] = boundary[key]
                elif key not in interior:
                    interior[key] = .5*(np.asarray(rows[a])+np.asarray(rows[b]))
        if interior:
            uv = np.asarray(list(interior.values()))
            points = evaluate_material_surface_region(
                binding.geometry, binding.collection, face, uv, cancellation_check=check)
            local = {}
            for i, (side, point) in enumerate(zip(interior, points, strict=True)):
                local[i] = mids[side] = add_node(point)
            binding.record_curvilinear_rows(uv, local)

        for family, shells in (("T6", mesh.tris), ("Q8", mesh.quads)):
            elements = {}
            for element in mesh.elements_of_face[face]:
                if element not in shells:
                    continue
                corners = shells[element]
                extra = tuple(mids[_side(a, b)] for a, b in
                              zip(corners, (*corners[1:], corners[0])))
                elements[element] = shells[element] = (*corners, *extra)
            if elements:
                _validate_promoted_element_family(mesh.nodes, elements, family)
        binding.certify_curvilinear_published(mesh, registry, check)
