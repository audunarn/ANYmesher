"""Recover and mesh planar material components separated by physical joints."""
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from anygeometry import EntityRef, Plane, Straight


@dataclass(frozen=True)
class PlateRegion:
    faces: tuple
    loops: tuple


def _cycles(g, uses):
    outgoing = {}
    for use in uses:
        edge = g.edges[use.edge]
        a, b = (edge.start, edge.end) if use.forward else (edge.end, edge.start)
        if a in outgoing:
            return ()
        outgoing[a] = (b, use)
    loops = []
    while outgoing:
        start = vertex = next(iter(outgoing))
        loop = []
        while vertex in outgoing:
            vertex, use = outgoing.pop(vertex)
            loop.append(use)
        if vertex != start:
            return ()
        loops.append(tuple(loop))
    return tuple(loops)


def _partition(g, faces, rims, joints, protected, sheets):
    from ._interior_joint_inputs import face_interior_edges

    uses = defaultdict(list)
    neighbours = defaultdict(set)
    if len({tuple(sheets[f]) for f in faces}) != 1:
        return
    normal = None
    for f in faces:
        face = g.faces[f]
        if (not isinstance(face.surface, Plane) or face.parameterization is not None
                or face_interior_edges(g, f)):
            return
        n = np.cross(face.surface.u_vector, face.surface.v_vector)
        if normal is None:
            normal = n
        elif np.dot(normal, n) <= 0:
            return
        for loop in (face.loop, *face.holes):
            for use in loop:
                uses[use.edge].append((f, use))

    seams, traces = set(), set()
    perimeter = set().union(*rims)
    if not perimeter or not perimeter.issubset(uses):
        return
    for e, rows in uses.items():
        if e in perimeter:
            if len(rows) != 1 or e in joints:
                return
            continue
        if len(rows) != 2:
            return
        (a, u), (b, v) = rows
        if a == b or u.forward == v.forward:
            return
        if e in joints:
            traces.add(e)
            continue
        if (e in protected or not isinstance(g.edges[e].curve, Straight)
                or g.tags_for(EntityRef("edge", e)) != ("intersection_decomposition_seam",)
                or set(g.faces_using_edge(e)) != {a, b}):
            return
        seams.add(e)
        neighbours[a].add(b)
        neighbours[b].add(a)
    if not traces or not seams:
        return

    owners = {}
    members = defaultdict(list)
    boundaries = defaultdict(list)
    for f in sorted(faces):
        if f in owners:
            continue
        stack = [f]
        while stack:
            item = stack.pop()
            if item not in owners:
                owners[item] = f
                members[f].append(item)
                stack.extend(neighbours[item])
    for e, rows in uses.items():
        if e in seams:
            continue
        if e in traces and owners[rows[0][0]] == owners[rows[1][0]]:
            return
        for f, use in rows:
            boundaries[owners[f]].append(use)

    if set(boundaries) != set(owners.values()):
        return
    regions = _nested_regions(g, boundaries, members, rims, traces)
    if regions:
        return regions, seams


def _nested_regions(g, boundaries, members, rims, traces):
    """Orient the region tree by incidence, without sampling curved paths.

    Each node is one boundary cycle of a generated material region. Matching
    cycles through their common edges gives a network, possibly branched.
    The exterior network enters each incident region at its outer loop.
    Every other loop of the region bounds a nested network, including a
    trim with no material on the other side. Require a single traversal.
    """
    loops = {}
    incidence = defaultdict(list)
    links = defaultdict(set)
    for rep, rows in boundaries.items():
        loops[rep] = _cycles(g, rows)
        if not loops[rep]:
            return
        for index, loop in enumerate(loops[rep]):
            for use in loop:
                incidence[use.edge].append((rep, index))

    for e in traces:
        if len(incidence[e]) != 2:
            return
        a, b = incidence[e]
        if a[0] == b[0]:
            return
        links[a].add(b)
        links[b].add(a)
    # A web may divide an authored rim among several material regions.
    # Connect all of them to the same rim without merging their cell sets.
    for rim in rims:
        if not rim or any(len(incidence[e]) != 1 for e in rim):
            return
        anchor = incidence[min(rim)][0]
        for e in rim:
            side = incidence[e][0]
            links[side].add(anchor)
            links[anchor].add(side)

    regions = {}
    visited = set()
    stack = [(incidence[min(rims[0])][0], None)]
    while stack:
        start, parent = stack.pop()
        if start in visited:
            return
        pending = [start]
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            pending.extend(links[node] - visited)
            if node == parent:
                continue
            rep, outer = node
            if rep in regions:
                return
            ordered = [loops[rep][outer]]
            for i, loop in enumerate(loops[rep]):
                if i != outer:
                    ordered.append(loop)
                    child = (rep, i)
                    stack.append((child, child))
            regions[rep] = PlateRegion(tuple(sorted(members[rep])), tuple(ordered))
    if len(regions) == len(boundaries) and len(visited) == sum(map(len, loops.values())):
        return regions


def planar_regions(source, g, selected, descendants, edge_map, joints, beams, check):
    from ._stage_cancellation import check_stage

    protected = {e for chain in edge_map.values() for e in chain}
    protected.update(beams)
    protected.update(use.edge_id for use in g.member_edge_uses.values())
    protected.update(a.target_id for a in g.attachments.values() if str(a.target_kind) == "edge")
    sheets = defaultdict(list)
    for sid, sheet in g.sheets.items():
        for use in sheet.face_use_ids:
            sheets[g.face_uses[use].face_id].append(sid)
    result, cancelled = {}, set()
    for fid in selected:
        original = source.faces[fid]
        children = descendants[fid]
        if (len(children) < 2 or not isinstance(original.surface, Plane)
                or original.parameterization is not None):
            continue
        check_stage(check, "planar imprint partition")
        rims = tuple(frozenset(e for u in loop for e in edge_map[u.edge])
                     for loop in (original.loop, *original.holes))
        part = _partition(g, children, rims, joints, protected, sheets)
        if part:
            regions, seams = part
            result.update(regions)
            cancelled.update(seams)
    return result, cancelled


def release_crossed_webs(g, regions, selected, descendants, joints, target):
    """Keep slit topology intact while releasing narrow composite side equations."""
    from ._interior_joint_inputs import face_interior_edges

    # A trim can interrupt a joint inside a web. Its two sides then belong
    # to the same material component. Keep the prepared faces in that case.
    shared = {u.edge for region in regions.values() for loop in region.loops
              for u in loop if u.edge in joints and g.edge_length(u.edge) < target/4}
    if not shared:
        return {}
    extra = {}
    for source in selected:
        faces = descendants[source]
        if len(faces) < 2 or any(f in regions for f in faces):
            continue
        if not all(isinstance(g.faces[f].surface, Plane)
                   and g.faces[f].parameterization is None
                   and not face_interior_edges(g, f) for f in faces):
            continue
        if any(len(g.faces[f].loop) > 4 and any(u.edge in shared for u in g.faces[f].loop)
               for f in faces):
            for f in faces:
                face = g.faces[f]
                extra[f] = PlateRegion((f,), (face.loop, *face.holes))
    return extra


def free_edge_minima(g, regions, beams, h):
    """Limit successive widths at generated ports on free straight perimeters."""
    from math import ceil

    result = {}
    fixed = set(beams) | {u.edge_id for u in g.member_edge_uses.values()}
    for region in regions.values():
        for loop in region.loops:
            edges = [u.edge for u in loop]
            if any(e in fixed or len(g.faces_using_edge(e)) != 1 or
                   not isinstance(g.edges[e].curve, Straight) for e in edges):
                continue
            lengths = [g.edge_length(e) for e in edges]
            counts = [max(1, ceil(length / h)) for length in lengths]
            # Counts only increase. Beyond this bound defer to ordinary seeding.
            for _ in range(32):
                widths = [length / n for length, n in zip(lengths, counts)]
                update = [max(counts[i], ceil(length / (2 * min(widths[i-1], widths[(i+1) % len(edges)]))))
                          for i, length in enumerate(lengths)]
                if update == counts:
                    result.update(zip(edges, counts))
                    break
                if sum(update) > 8 * len(edges) + 2 * sum(lengths) / h:
                    break
                counts = update
    return result


def grade_lattice(outer, holes, lattice, h, limit, check, *, field=None, lift=None):
    """Grow inward rows from short intervals in the physical plane.

    Oriented boundaries put material on the left. Reject candidates crossing
    another front via its distance field, then thin the rows by local spacing.
    All accepted points remain optional interior seeds.
    """
    from ._stage_cancellation import check_stage

    graded = field is not None and not field.is_uniform
    if graded:
        from .quad.seed import _adaptive_interior_points
        from .errors import MeshError

        class Chart:
            def lift(self, point):
                return lift(np.asarray([point]))[0]

        lattice = _adaptive_interior_points(
            Chart(), outer, holes, field.target_size, field,
            lambda stage: check_stage(check, stage))
        if len(lattice) > limit:
            raise MeshError("adaptive plate seed exceeds lattice budget")
    loops = (outer, *holes)
    a = np.vstack(loops)
    b = np.vstack([np.roll(loop, -1, axis=0) for loop in loops])
    d = b - a
    length = np.linalg.norm(d, axis=1)
    if length.min() >= .25*h or length.min() <= 0 or len(a) > 10_000:
        return lattice
    middle = (a + b)*.5
    normal = np.column_stack((-d[:, 1], d[:, 0])) / length[:, None]
    proposals = []
    distance = .87 * length
    for _ in range(20):
        mask = distance < 2*h
        if not mask.any():
            break
        proposals.append(middle[mask] + distance[mask, None]*normal[mask])
        distance = distance*1.5 + length
    candidates = np.vstack([*proposals, lattice])
    # Bound the pairwise clearance and thinning passes independently of
    # the caller's lattice allocation limit.
    if len(candidates) > limit or len(candidates)*(len(a) + len(candidates)) > 100_000_000:
        return lattice
    # Distance includes endpoints. Apply the extra clearance of a long
    # chord only within its span so short neighbours can grow their rows.
    points, sizes = [], []
    for start in range(0, len(candidates), 128):
        check_stage(check, "planar imprint grading")
        p = candidates[start:start+128]
        x, y = (p[:, None, :] - a).transpose(2, 0, 1)
        cross = d[:, 0]*y - d[:, 1]*x
        inside = np.logical_xor.reduce(
            ((y > 0) != (y > d[:, 1])) & ((cross > 0) == (d[:, 1] > 0)), axis=1)
        t = np.clip((x*d[:, 0] + y*d[:, 1]) / length**2, 0., 1.)
        dist = np.sqrt((x-t*d[:, 0])**2 + (y-t*d[:, 1])**2)
        size = np.minimum(h, np.min(length + .48*dist, axis=1))
        if graded:
            size = np.minimum(size, field.size_at(lift(p)))
        clear = ((t == 0) | (t == 1) | (dist >= .5*length)).all(axis=1)
        valid = inside & clear & (dist.min(axis=1) >= .47*size)
        points.extend(p[valid])
        sizes.extend(size[valid])
    if not points:
        return lattice
    accepted = np.empty((len(points), 2))
    count = 0
    for k, index in enumerate(np.argsort(sizes, kind="stable")):
        if k % 128 == 0:
            check_stage(check, "planar imprint thinning")
        delta = accepted[:count] - points[index]
        if not np.any(np.einsum("ij,ij->i", delta, delta) < (.66*sizes[index])**2):
            accepted[count] = points[index]
            count += 1
    return accepted[:count]


def refine_component(g, mapped, seeding, regions, check):
    """Double only connected mapped blocks, preserving their seed equations."""
    from dataclasses import replace
    from .errors import MeshError
    from .seeding import _verify
    from ._stage_cancellation import check_stage

    incident = defaultdict(list)
    for f in mapped:
        sides = g.faces[f].sides()
        for axis in range(2):
            pair = tuple(use.edge for i in (axis, axis+2) for use in sides[i])
            for edge in pair:
                incident[edge].append((f, axis, pair))
    edges = {use.edge for region in regions for loop in region.loops for use in loop}
    todo = list(edges)
    seen = set()
    while todo:
        e = todo.pop()
        for f, axis, pair in incident[e]:
            if (f, axis) in seen:
                continue
            if len(seen) % 128 == 0:
                check_stage(check, "planar imprint mapped refinement")
            seen.add((f, axis))
            for edge in pair:
                if edge not in edges:
                    edges.add(edge)
                    todo.append(edge)
    # Free beam chains share this solve and have no nodes yet. Entity-size
    # overrides and supplied counts were excluded before region planning.
    counts = seeding.divisions.copy()
    for e in edges:
        counts[e] *= 2
        if counts[e] > 100_000:
            raise MeshError("all-quad imprint would exceed the edge division limit")
    _verify(g, [g.faces[f] for f in sorted({face for face, _ in seen})], counts)
    return replace(seeding, divisions=counts)


def subdivide_plate(core, loops, quadratic, check):
    """Subdivide a physical-chart mesh using exact fine boundary stations."""
    from .core import MeshCore
    from .errors import MeshError
    from .surface_mesh import insert_midside_nodes
    from ._stage_cancellation import check_stage

    points = list(np.vstack(loops))
    coarse_rows = []
    mid = {}
    offset = 0
    for loop in loops:
        if len(loop) < 6 or len(loop) % 2:
            raise MeshError("all-quad plate requires paired boundary intervals")
        for i in range(0, len(loop), 2):
            a, b = offset+i, offset+(i+2) % len(loop)
            mid[min(a, b), max(a, b)] = a+1
            coarse_rows.append(a)
        offset += len(loop)
    coords = core.node_coordinates[:, :2]
    if not np.array_equal(coords[:len(coarse_rows)], np.asarray(points)[coarse_rows]):
        raise MeshError("all-quad plate seed changed registered boundary rows")
    for point in coords[len(coarse_rows):]:
        coarse_rows.append(len(points))
        points.append(point)

    quads = []
    for cells in (core.triangle_connectivity[core.triangle_active],
                  core.quad_connectivity[core.quad_active]):
        for j, cell in enumerate(cells):
            if j % 128 == 0:
                check_stage(check, "planar imprint quad subdivision")
            corners = [coarse_rows[i] for i in cell]
            sides = []
            for a, b in zip(corners, corners[1:]+corners[:1]):
                key = min(a, b), max(a, b)
                if key not in mid:
                    mid[key] = len(points)
                    points.append((points[a] + points[b])*.5)
                sides.append(mid[key])
            center = len(points)
            children = [(a, sides[i], center, sides[i-1]) for i, a in enumerate(corners)]
            vertices = np.array([points[i] for i in corners])
            points.append(vertices.mean(axis=0))

            quads.extend(children)
    _require_coverage(quads, loops, check)
    _repair_children(points, quads, offset, check)
    xyz = np.column_stack((np.asarray(points), np.zeros(len(points))))
    result = MeshCore(xyz, quadrilaterals=np.asarray(quads))
    return insert_midside_nodes(result) if quadratic else result


def _repair_children(points, quads, fixed, check):
    from ._child_quality import repair_children
    from .errors import MeshError

    failed = repair_children(points, quads, fixed, check, stage="planar imprint")
    if failed:
        raise MeshError(f"all-quad imprint subdivision has {failed} unacceptable quads")


def _require_coverage(quads, loops, check):
    """Each boundary side occurs once and every interior side cancels."""
    from .errors import MeshError
    from ._stage_cancellation import check_stage

    boundary = set()
    offset = 0
    for loop in loops:
        boundary.update((offset+i, offset+(i+1) % len(loop)) for i in range(len(loop)))
        offset += len(loop)
    directed = set()
    for i, cell in enumerate(quads):
        if i % 256 == 0:
            check_stage(check, "planar imprint coverage")
        for a, b in zip(cell, cell[1:]+cell[:1]):
            if a == b or (a, b) in directed:
                raise MeshError("repeated or collapsed all-quad plate side")
            directed.add((a, b))
    exposed = {(a, b) for a, b in directed if (b, a) not in directed}
    if exposed != boundary:
        raise MeshError("all-quad plate coverage does not match registered boundaries")


def grade_joint_ports(g, regions, seeding, beams, check, solve, released, minima):
    """Grade free straight chains at a mixed joint without refining mapped axes."""
    from dataclasses import replace
    from ._stage_cancellation import check_stage
    from .errors import MeshError
    from .quality import ASPECT_RATIO_LIMIT

    faces = {f for region in regions.values() for f in region.faces}
    fixed = set(beams) | {use.edge_id for use in g.member_edge_uses.values()}
    lengths = {}
    step = defaultdict(lambda: float("inf"))
    for region in regions.values():
        for loop in region.loops:
            for use in loop:
                e = use.edge
                if e in lengths:
                    continue
                length = lengths[e] = g.edge_length(e)
                edge = g.edges[e]
                for v in (edge.start, edge.end):
                    step[v] = min(step[v], length/seeding[e])
    # A mapped curved side cannot take a nonuniform station chain. Supply
    # only its count to the solver, before grading free straight intervals.
    minimum = dict(minima)
    for _ in range(4):
        changed = False
        for e, length in lengths.items():
            edge = g.edges[e]
            if e in fixed or isinstance(edge.curve, Straight):
                continue
            # Bound curved counts by the aspect limit. Straight neighbours
            # can absorb the transition through variable station spacing.
            width = ASPECT_RATIO_LIMIT*min(step[edge.start], step[edge.end])
            if length > width*seeding[e]:
                minimum[e] = int(np.ceil(length/width))
                changed = True
        if not changed:
            break
        check_stage(check, "planar imprint curved port sizing")
        seeding = solve(unstructured_face_ids=released, minimum_divisions=minimum)
        for e, length in lengths.items():
            edge = g.edges[e]
            for v in (edge.start, edge.end):
                step[v] = min(step[v], length/seeding[e])
    parameters = {}
    counts = seeding.divisions.copy()
    for e, length in lengths.items():
        edge = g.edges[e]
        if (e in fixed or not isinstance(edge.curve, Straight)
                or not set(g.faces_using_edge(e)) <= faces):
            continue
        start, end = step[edge.start], step[edge.end]
        nominal = min(length/counts[e], seeding.size_field.target_size)
        if nominal <= 2.25*min(start, end):
            continue
        check_stage(check, "planar imprint joint spacing")
        # The minimum number of intervals whose two growth envelopes span
        # the chain. Normalize once, preserving both adjacent size ratios.
        left, right = [min(nominal, 1.65*start)], [min(nominal, 1.65*end)]
        while left[-1] < nominal or right[-1] < nominal:
            left.append(min(nominal, 1.65*left[-1]))
            right.append(min(nominal, 1.65*right[-1]))
            if len(left) > 128:
                raise MeshError("planar joint grading exceeds the supported scale range")
        n = counts[e]
        while True:
            if n > 100_000:
                raise MeshError("planar joint grading exceeds edge division limit")
            widths = np.full(n, nominal)
            k = min(n, len(left))
            widths[:k] = left[:k]
            widths[-k:] = np.minimum(widths[-k:], right[:k][::-1])
            total = float(np.sum(widths))
            if total >= length:
                break
            n += max(1, int((length-total)/nominal))
        chain = np.concatenate(([0.], np.cumsum(widths)))
        chain /= chain[-1]
        if not np.all(np.diff(chain) > 0):
            raise MeshError("planar joint grading collapsed stations")
        parameters[e] = chain
        counts[e] = n
    return replace(seeding, divisions=counts), parameters
