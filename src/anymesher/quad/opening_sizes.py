"""Local size requests for a rejected linear planar assembly."""
from __future__ import annotations

from collections import defaultdict
from math import ceil, dist, prod

import numpy as np
from anygeometry.curves import Arc, Straight
from anygeometry.entities import EntityRef

from .._stage_cancellation import check_stage
from ..refinement import SizeField, size_override
from .domain import PlanarQuadDomain


def _gap(points, ring):
    """Shortest vertex-to-segment distance in an orthonormal face frame."""
    starts = np.asarray(ring)
    vectors = np.roll(starts, -1, axis=0) - starts
    squared = np.sum(vectors * vectors, axis=1)
    if not np.all(squared > 0.):
        return 0.  # Decline this optional pitch on a degenerate projection.
    best = float("inf")
    for point in points:
        delta = point - starts
        t = np.clip(np.sum(delta * vectors, axis=1) / squared, 0., 1.)
        best = min(best, float(np.min(np.linalg.norm(delta - t[:, None]*vectors, axis=1))))
    return best


def _opening_pitch(geometry, domain, growth):
    from ..smart_mapped import _arc_radius_sweep

    # Two intervals across the narrowest web. Use both directions for
    # polygonal rims. The chord estimate for a fillet is also capped by
    # one growth step from its radius. Exact arc fidelity is independent.
    pitch = float("inf")
    rings = (domain.outer_chart, *domain.hole_charts)
    for i, hole in enumerate(rings[1:], 1):
        for other in rings[:i]:
            pitch = min(pitch, .5*_gap(hole, other), .5*_gap(other, hole))
    for loop in domain.hole_edge_uses:
        for edge, _ in loop:
            if isinstance(geometry.edges[edge].curve, Arc):
                radius, _ = _arc_radius_sweep(geometry, edge)
                pitch = min(pitch, min(1.4, growth)*radius)
    return pitch


def plan_opening_sizes(geometry, domains, field, retry, check):
    """Return a new scoped field. Never write to geometry or a station chain."""
    from .._smart_mapped_prototype import _DEFAULT_MAX_GRID_CELLS
    from ..smart_mapped import DEFAULT_MAX_CELLS

    if not all(type(d) is PlanarQuadDomain for d in domains):
        return field, {}
    users = defaultdict(list)
    for domain in domains:
        for edge, _ in domain.edge_uses:
            users[edge].append(domain)

    # Collect prospective patches first. If two openings share a strip,
    # its far side also changes. Close the set of affected owners before
    # placing any stations, independent of face enumeration order.
    patches = {}
    incident = defaultdict(list)
    for domain in domains:
        if not domain.hole_edge_uses:
            continue
        check_stage(check, "quad-first:opening-size")
        domain.assert_current(geometry)
        # A manifold shared rim can have a narrow adjacent bay between
        # stiffeners. Give that bay matching rows across its full width.
        # Multi-sheet intersections receive only their shared edge demand.
        neighbors = {}
        for edge, _ in domain.edge_uses:
            if len(users[edge]) != 2 or not isinstance(geometry.edges[edge].curve, Straight):
                continue
            for other in users[edge]:
                if other is not domain:
                    neighbors[edge] = other
        pitch = _opening_pitch(geometry, domain, retry.options.max_element_growth)
        if not 0. < pitch < field.face_target(domain.face_id)*(1. - 1.e-10):
            continue
        # Snap only arithmetic noise in a length derived from projected
        # coordinates, before integer demand and lattice rounding.
        pitch = float(format(pitch, ".13g"))
        patch = [domain]
        for edge, other in neighbors.items():
            if other.hole_edge_uses:
                incident[other.face_id].append(domain.face_id)
                continue
            line = geometry.edges[edge]
            a, b = (geometry.vertex_position(v) for v in (line.start, line.end))
            if other.outer_area <= (2. + 1.e-10)*pitch*dist(a, b):
                patch.append(other)
        patches[domain.face_id] = (pitch, patch)
        for owner in patch:
            incident[owner.face_id].append(domain.face_id)

    proposals = {}
    # An early refusal has no assembled measurements for the remaining
    # faces. Include unresolved openings, leaving completed components alone.
    pending = set(retry.faces)
    if retry.early:
        # An unfinished, disconnected assembly must not inherit this retry.
        by_face = {d.face_id: d for d in domains}
        connected = set(pending)
        stack = list(connected)
        while stack:
            for edge, _ in by_face[stack.pop()].edge_uses:
                for adjacent in users.pop(edge, ()):
                    if adjacent.face_id not in connected:
                        connected.add(adjacent.face_id)
                        stack.append(adjacent.face_id)
        pending.update((connected - retry.completed_faces).intersection(patches))
    cells = 0
    while pending:
        face_id = pending.pop()
        for opening in incident.pop(face_id, ()):
            if opening not in patches:
                continue
            pitch, patch = patches.pop(opening)
            pending.update(owner.face_id for owner in patch)
            for owner in patch:
                face = owner.face_id
                if pitch >= field.face_target(face):
                    continue
                proposals[face] = min(proposals.get(face, pitch), pitch)
    # Reject an oversized plan atomically before allocating any chains.
    for owner in domains:
        if owner.face_id not in proposals:
            continue
        pitch = proposals[owner.face_id]
        spans = np.ptp(np.asarray(owner.outer_chart), axis=0)
        if min(spans) <= 0. or max(spans) > _DEFAULT_MAX_GRID_CELLS*pitch:
            return field, {}
        count = prod(ceil(x/pitch) for x in spans)
        cells += count
        if count > _DEFAULT_MAX_GRID_CELLS or cells > DEFAULT_MAX_CELLS:
            return field, {}
    if not proposals:
        return field, {}
    sizes = tuple(size_override(EntityRef("face", f), h) for f, h in sorted(proposals.items()))
    planned = SizeField(geometry, field.target_size, (*field.zones, *field.overrides, *sizes),
                        active_faces=tuple(d.face_id for d in domains))
    return planned, proposals
