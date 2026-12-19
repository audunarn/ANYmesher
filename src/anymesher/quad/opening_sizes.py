"""Local size requests for a rejected linear planar assembly."""
from __future__ import annotations

from collections import defaultdict
from math import ceil, dist, prod

import numpy as np
from anygeometry.curves import Arc, Straight
from anygeometry.entities import EntityRef
from anygeometry.surfaces import Plane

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


def compound_web(domain):
    """Competing or off-axis boundaries need room for transition rows."""
    return len(domain.hole_charts) > 1 or has_oblique_corner(domain) or unaligned_rim(domain)


def unaligned_rim(domain):
    """A chord between curve endpoints cannot anchor a straight grid line."""
    for hole, uses in zip(domain.hole_charts, domain.hole_edge_uses):
        points = np.asarray(hole)
        chords = np.abs(np.roll(points, -1, axis=0) - points)
        spans = chords.max(axis=1)
        if not np.all(spans > 0.):
            continue
        aligned = chords.min(axis=1) <= 1.e-10 * spans
        if not any(aligned[i] and e not in domain.curved_hole_edges
                   for i, (e, _) in enumerate(uses)):
            return True
    return False


def has_oblique_corner(domain):
    return ring_has_oblique_corner(domain.outer_chart)


def ring_has_oblique_corner(points):
    """Ignore straight subdivisions and right angles, independent of scale."""
    ring = np.asarray(points)
    sides = np.roll(ring, -1, axis=0) - ring
    following = np.roll(sides, -1, axis=0)
    lengths = np.linalg.norm(sides, axis=1) * np.linalg.norm(following, axis=1)
    dot = np.abs(np.sum(sides * following, axis=1))
    cross = np.abs(sides[:, 0]*following[:, 1] - sides[:, 1]*following[:, 0])
    return bool(np.any(np.minimum(dot, cross) > 1.e-10 * lengths))


def native_strip_minima(geometry, faces, target, growth, check):
    """Avoid a single wide interval across a free strip beside a trimmed panel."""
    users = defaultdict(list)
    for face in faces:
        check_stage(check, "native:opening-strip")
        panel = geometry.faces[face]
        for loop in (panel.loop, *panel.holes):
            for use in loop:
                users[use.edge].append(face)
    minima = {}
    for face in faces:
        panel = geometry.faces[face]
        if type(panel.surface) is not Plane or panel.holes or len(panel.loop) != 4:
            continue
        ids = tuple(use.edge for use in panel.loop)
        if not all(type(geometry.edges[e].curve) is Straight for e in ids):
            continue
        for i, edge in enumerate(ids):
            if len(users[edge]) != 2:
                continue
            a, b = users[edge]
            other = geometry.faces[b if a == face else a]
            if (not other.holes or type(other.surface) is not Plane
                    or not any(use.edge == edge for use in other.loop)):
                continue
            # Use the actual longitudinal pitch implied by rounded demand.
            # Both transverse sides must admit two rows within one growth
            # step of that pitch. Leave other shared boundaries untouched.
            sides = ids[i-1], ids[(i+1) % 4]
            if any(len(users[e]) != 1 for e in sides):
                continue
            length = geometry.edge_length(edge)
            if length <= 0.:
                continue
            pitch = length / max(1, round(length / target))
            widths = [geometry.edge_length(e) for e in sides]
            if all(max(target, 2*pitch/growth) <= w < 1.5*target
                   and w <= 2*pitch*growth for w in widths):
                minima.update(dict.fromkeys(sides, 2))
    return minima


def _opening_pitch(geometry, domain, growth, rows):
    from ..smart_mapped import _arc_radius_sweep

    # Resolve the narrowest web in the face frame. Use both directions for
    # polygonal rims. The chord estimate for a fillet is also capped by
    # one growth step from its radius. Exact arc fidelity is independent.
    pitch = float("inf")
    rings = (domain.outer_chart, *domain.hole_charts)
    for i, hole in enumerate(rings[1:], 1):
        for other in rings[:i]:
            pitch = min(pitch, _gap(hole, other)/rows, _gap(other, hole)/rows)
    for loop in domain.hole_edge_uses:
        for edge, _ in loop:
            if isinstance(geometry.edges[edge].curve, Arc):
                radius, _ = _arc_radius_sweep(geometry, edge)
                pitch = min(pitch, min(1.4, growth)*radius)
    return pitch


def skew_junction(geometry, domains, check):
    """Classify a complete connected planar patch by shared source edges."""
    if len(domains) < 3 or len(domains) != len(geometry.faces):
        return None
    users = defaultdict(list)
    oblique = False
    for domain in domains:
        check_stage(check, "quad-first:junction-plan")
        face = geometry.faces[domain.face_id]
        if (type(domain) is not PlanarQuadDomain or domain.hole_edge_uses
                or type(face.surface) is not Plane or face.parameterization is not None):
            return None
        oblique |= has_oblique_corner(domain)
        for edge, _ in domain.edge_uses:
            if type(geometry.edges[edge].curve) is not Straight:
                return None
            users[edge].append(domain.face_id)
    degree = max(map(len, users.values()), default=0)
    if not oblique or degree < 3:
        return None
    # Connect a fan through its first owner without constructing all pairs.
    neighbors = defaultdict(set)
    for owners in users.values():
        for face in owners[1:]:
            neighbors[owners[0]].add(face)
            neighbors[face].add(owners[0])
    seen = set()
    pending = {domains[0].face_id}
    while pending:
        face = pending.pop()
        seen.add(face)
        pending.update(neighbors[face] - seen)
    if len(seen) != len(domains):
        return None
    return "crossing" if degree >= 4 else "branch"


def plan_opening_sizes(geometry, domains, field, retry, check, *, crossing=False):
    """Return a new scoped field. Never write to geometry or a station chain."""
    if not all(type(d) is PlanarQuadDomain for d in domains):
        return field, {}
    if crossing:
        # Crossing plates need the same finer pitch on both sides and
        # along their common line. Use the existing 4/5 recovery spacing.
        proposals = {d.face_id: .8 * field.face_target(d.face_id) for d in domains}
        return _bounded_plan(geometry, domains, field, proposals, check)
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
        # A third row separates two competing transitions. Continue the
        # pattern through a shared bay within one allowed growth step.
        growth = retry.options.max_element_growth
        rows = 3 if compound_web(domain) else 2
        pitch = _opening_pitch(geometry, domain, growth, rows)
        if not 0. < pitch < field.face_target(domain.face_id)*(1. - 1.e-10):
            continue
        # Snap only arithmetic noise in a length derived from projected
        # coordinates, before integer demand and lattice rounding.
        pitch = float(format(pitch, ".13g"))
        width = rows * pitch * (growth if rows == 3 else 1.)
        off_axis = unaligned_rim(domain)
        patch = [domain]
        for edge, other in neighbors.items():
            if other.hole_edge_uses:
                incident[other.face_id].append(domain.face_id)
                continue
            line = geometry.edges[edge]
            a, b = (geometry.vertex_position(v) for v in (line.start, line.end))
            if off_axis:
                # An area average hides the wide end of a taper. Extend
                # through a straight four-sided bay only if its full depth
                # fits three nominal rows, capped at two growth steps.
                if (len(other.edge_uses) != 4 or not all(
                        isinstance(geometry.edges[e].curve, Straight) for e, _ in other.edge_uses)):
                    continue
                reach = max(width, rows * min(field.face_target(other.face_id), pitch*growth*growth))
                offsets = np.asarray(other.outer_chart) - other.project(a)
                dx, dy = np.subtract(other.project(b), other.project(a))
                depth_area = np.max(np.abs(dx*offsets[:, 1] - dy*offsets[:, 0]))
                if depth_area <= (reach + 1.e-10*pitch)*dist(a, b):
                    patch.append(other)
            elif other.outer_area <= (width + 1.e-10*pitch)*dist(a, b):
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
    return _bounded_plan(geometry, domains, field, proposals, check)


def _bounded_plan(geometry, domains, field, proposals, check):
    from .._smart_mapped_prototype import _DEFAULT_MAX_GRID_CELLS
    from ..smart_mapped import DEFAULT_MAX_CELLS

    # Reject an oversized plan atomically before allocating any chains.
    if not proposals:
        return field, {}
    cells = 0
    for owner in domains:
        if owner.face_id not in proposals:
            continue
        check_stage(check, "quad-first:recovery-size")
        pitch = proposals[owner.face_id]
        spans = np.ptp(np.asarray(owner.outer_chart), axis=0)
        if min(spans) <= 0. or max(spans) > _DEFAULT_MAX_GRID_CELLS*pitch:
            return field, {}
        count = prod(ceil(x/pitch) for x in spans)
        cells += count
        if count > _DEFAULT_MAX_GRID_CELLS or cells > DEFAULT_MAX_CELLS:
            return field, {}
    sizes = tuple(size_override(EntityRef("face", f), h) for f, h in sorted(proposals.items()))
    planned = SizeField(geometry, field.target_size, (*field.zones, *field.overrides, *sizes),
                        active_faces=tuple(d.face_id for d in domains))
    return planned, proposals
