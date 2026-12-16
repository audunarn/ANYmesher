"""Bound propagation of small imprint intervals through mapped shell blocks."""
from dataclasses import replace
from math import ceil, isfinite

from anygeometry.surfaces import Plane

from ._stage_cancellation import check_stage, preserve_stage_cancellation
from .seeding import SeedingConflict, _verify


def localize_imprint_seeds(geometry, mapped_faces, baseline, solve, *, released,
                           protected, cancellation_check, max_sweeps=200):
    """Reconcile localized sizing with the original mapped compatibility graph.

    A shared class has one count. Its existing feasible count is an upper
    bound, so no repair can propagate more divisions than the default solve.
    Widths are seeding estimates. The caller still owns actual shape gates.
    """
    # Match the seed solver's geometry traversal regardless of selection
    # order. Composite residuals otherwise depend on which source was first.
    mapped = frozenset(mapped_faces)
    mapped_faces = tuple(f for f in geometry.faces if f in mapped)
    planar = [f for f in mapped_faces if type(geometry.faces[f].surface) is Plane]
    if not planar:
        return baseline, None
    check_stage(cancellation_check, "imprint local sizing")
    try:
        local = solve(
            unstructured_face_ids=released, localized_structured_face_ids=planar,
            cancellation_check=lambda stage: check_stage(cancellation_check, stage),
        )
    except SeedingConflict as error:
        preserve_stage_cancellation(error)
        return baseline, None
    classes = baseline.classes
    if classes != local.classes:
        return baseline, None
    upper = {classes[e]: count for e, count in baseline.divisions.items()}
    counts = {classes[e]: min(count, upper[classes[e]]) for e, count in local.divisions.items()}
    fixed = set(protected)
    # Preserve compatibility equations of active, nonmapped faces retained
    # by the original solver. Released native faces impose no equations.
    released = frozenset(released)
    for f, face in geometry.faces.items():
        if f not in mapped and f not in released and len(face.corners) == 4 and not face.holes:
            if all(item.edge in classes for item in face.loop):
                fixed.update(item.edge for item in face.loop)
    for e in fixed:
        counts[classes[e]] = upper[classes[e]]
    if counts == upper:
        return baseline, None

    lengths = {}
    blocks = []
    for i, face in enumerate(mapped_faces):
        if i % 128 == 0:
            check_stage(cancellation_check, "imprint mapped blocks")
        sides = tuple(tuple(item.edge for item in side) for side in geometry.faces[face].sides())
        edges = tuple(e for side in sides for e in side)
        for e in edges:
            if e not in lengths:
                lengths[e] = geometry.edge_length(e)
                if not isfinite(lengths[e]) or lengths[e] <= 0.:
                    return baseline, None
        widths = [lengths[e] / baseline.divisions[e] for e in edges]
        # Match localized structured seeding's 3:1 axis estimate. Do not
        # require a ratio the feasible upper bounds cannot achieve.
        blocks.append((edges, sides, max(3., max(widths) / min(widths))))

    for sweep in range(1, max_sweeps + 1):
        previous = counts.copy()
        for i, (edges, sides, ratio) in enumerate(blocks):
            if i % 128 == 0:
                check_stage(cancellation_check, "imprint seed compatibility")
            longest = ratio * min(lengths[e] / counts[classes[e]] for e in edges)
            for e in edges:
                key = classes[e]
                counts[key] = min(upper[key], max(counts[key], ceil(lengths[e] / longest)))
            for a, b in zip(sides[:2], sides[2:]):
                delta = sum(counts[classes[e]] for e in a) - sum(counts[classes[e]] for e in b)
                if not delta:
                    continue
                short = a if delta < 0 else b
                # Repeated or overlapping classes need the general solver.
                # A failed proposal leaves its previously proved result intact.
                if len(set(classes[e] for e in a + b)) != len(a) + len(b):
                    return baseline, None
                for j in range(abs(delta)):
                    if j and j % 128 == 0:
                        check_stage(cancellation_check, "imprint composite repair")
                    choices = (e for e in short if counts[classes[e]] < upper[classes[e]])
                    edge = max(choices, key=lambda e: lengths[e] / counts[classes[e]], default=None)
                    if edge is None:
                        return baseline, None
                    counts[classes[edge]] += 1
        if previous == counts:
            break
    else:
        return baseline, None

    divisions = {e: counts[root] for e, root in classes.items()}
    _verify(geometry, [geometry.faces[f] for f in mapped_faces], divisions)

    def estimate(table):
        return sum(sum(table[e] for e in sides[0]) * sum(table[e] for e in sides[1])
                   for _, sides, _ in blocks)

    before, after = estimate(baseline.divisions), estimate(divisions)
    if after >= before:
        return baseline, None
    result = replace(baseline, divisions=divisions, sweeps=baseline.sweeps + local.sweeps + sweep)
    return result, {
        "mapped_elements_before": before, "mapped_elements_after": after,
        "changed_edges": sum(n != baseline.divisions[e] for e, n in divisions.items()),
        "compatibility_sweeps": sweep,
    }
