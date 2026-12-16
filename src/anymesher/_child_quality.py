"""Fixed-boundary shape repair for detached chart and plate subdivisions."""
from collections import defaultdict

import numpy as np


def repair_children(points, quads, fixed, check, *, stage):
    """Repair only failed stars in a detached subdivision with fixed rims."""
    from math import isfinite, log
    from .quality import ASPECT_RATIO_LIMIT
    from .quad.quality_gate import QUAD_FIRST_Q4_POLICY as policy, corner_metrics, quad_metrics_violation
    from ._stage_cancellation import check_stage

    def penalty(cell, metrics=None):
        if metrics is None:
            metrics = corner_metrics([points[i] for i in cell])
        lo, hi, jac, aspect = metrics
        if not all(map(isfinite, metrics)):
            return float('inf')
        if not quad_metrics_violation(metrics) and aspect <= ASPECT_RATIO_LIMIT:
            return 0.
        return max(1-lo/policy.minimum_angle, (hi-policy.maximum_angle)/(180-policy.maximum_angle),
                   1-jac/policy.minimum_scaled_jacobian, aspect/ASPECT_RATIO_LIMIT-1)

    scores = []
    for i, cell in enumerate(quads):
        if i % 256 == 0:
            check_stage(check, f"{stage} child validation")
        scores.append(penalty(cell))
    bad = {i for i, cost in enumerate(scores) if cost > 0}
    if not bad:
        return 0
    stars = defaultdict(list)
    for i, cell in enumerate(quads):
        for node in cell:
            if node >= fixed:
                stars[node].append(i)
    angles = np.arange(12)*np.pi/6
    directions = np.column_stack((np.cos(angles), np.sin(angles)))
    for sweep in range(12):
        check_stage(check, f"{stage} quality repair")
        active = sorted({node for i in bad for node in quads[i] if node >= fixed})
        for sequence, node in enumerate(active):
            if sequence % 64 == 0:
                check_stage(check, f"{stage} quality repair")
            star = stars[node]
            if not any(scores[i] > 0 for i in star):
                continue
            origin = points[node]
            scale = min(np.linalg.norm(points[k]-origin)
                        for i in star for k in quads[i] if k != node)
            best = origin
            costs = [scores[i] for i in star]
            rank = max(costs), sum(x*x for x in costs)
            for trial in origin + directions*scale*(.25 / 2**(sweep//2)):
                points[node] = trial
                values = [penalty(quads[i]) for i in star]
                if any(v > 0 and scores[i] == 0 for i, v in zip(star, values)):
                    continue
                candidate = max(values), sum(x*x for x in values)
                if candidate < rank:
                    best, costs, rank = trial, values, candidate
                    if rank[0] == 0:
                        break
            points[node] = best
            for i, value in zip(star, costs):
                scores[i] = value
                if value == 0:
                    bad.discard(i)
        if not bad:
            return 0
    # A short, shared interior edge may require a coordinated motion of
    # several stars. Work on the detached patch only and admit it as a unit.
    def energy(i):
        metrics = corner_metrics([points[k] for k in quads[i]])
        _, _, jac, aspect = metrics
        if jac <= 0. or not isfinite(aspect):
            return float('inf')
        return log(aspect)**2 + 2*log(jac)**2 + 1000*penalty(quads[i], metrics)**2

    patch = set(bad)
    for _ in range(2):
        patch.update(j for i in tuple(patch) for k in quads[i] for j in stars.get(k, ()))
    active = sorted({k for i in patch for k in quads[i] if k >= fixed})
    affected = sorted(bad.union(i for k in active for i in stars[k]))
    costs = {i: energy(i) for i in affected}
    for sweep in range(18):
        for sequence, node in enumerate(active):
            if sequence % 64 == 0:
                check_stage(check, f"{stage} patch relaxation")
            star = stars[node]
            origin = points[node]
            scale = min(np.linalg.norm(points[k]-origin)
                        for i in star for k in quads[i] if k != node)
            best = origin
            best_cost = sum(costs[i] for i in star)
            for trial in origin + directions*scale*(.3 / 2**(sweep//4)):
                points[node] = trial
                value = sum(energy(i) for i in star)
                if value < best_cost:
                    best, best_cost = trial, value
            points[node] = best
            for i in star:
                costs[i] = energy(i)
        bad = {i for i in affected if penalty(quads[i]) > 0}
        if not bad:
            return 0
    return len(bad)
