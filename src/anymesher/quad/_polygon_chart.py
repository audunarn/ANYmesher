"""Boundary-fitted logical rows for a straight-sided planar panel."""
import numpy as np

from .._stage_cancellation import check_stage


MAX_PANEL_EDGES = 64


def needs_fitted_rows(domain):
    """An unsplit parallelogram already has an affine grid."""
    from .domain import PlanarQuadDomain
    if type(domain) is not PlanarQuadDomain or domain.hole_edge_uses:
        return False
    if len(domain.edge_uses) != 4:
        return 4 < len(domain.edge_uses) <= MAX_PANEL_EDGES
    p = np.asarray(domain.outer_chart)
    return bool(np.linalg.norm((p[1]-p[0]) - (p[2]-p[3])) > 1.e-10*np.ptp(p, axis=0).max())


def logical_outline(points):
    """Group consecutive sides by their dominant axis in a fitted frame.

    Fit a source direction by minimum total transverse projection. Parallel
    and perpendicular runs vote together, keeping aligned ledges at one level.
    Only the logical outline is straightened. Every corner and every split
    along a run remains a mandatory grid line.
    """
    if not 4 <= len(points) <= MAX_PANEL_EDGES or not np.isfinite(points).all():
        return None
    delta = np.roll(points, -1, axis=0) - points
    length = np.linalg.norm(delta, axis=1)
    if not np.all(length > 0.):
        return None
    directions = delta / length[:, None]
    projections = abs(delta @ directions.T)
    transverse = abs(delta @ (directions[:, ::-1]*[1., -1.]).T)
    c, s = directions[np.argmin(np.minimum(projections, transverse).sum(axis=0))]
    frame = np.array(((c, -s), (s, c)))
    local = points @ frame
    steps = delta @ frame
    along = np.argmax(abs(steps), axis=1)
    outline = local.copy()
    for k in (0, 1):
        # A run can wrap through vertex zero. Partition at the edges
        # which actually advance this coordinate.
        breaks = np.flatnonzero(along == k)
        if len(breaks) < 2:
            return None
        for a, b in zip(breaks, np.r_[breaks[1:], breaks[0]+len(points)]):
            row = np.arange(a+1, b+1) % len(points)
            outline[row, k] = np.mean(local[row, k])
    span = np.ptp(outline, axis=0)
    if min(span) <= 1.e-10*max(span):
        return None
    uv = (outline - outline.min(axis=0))/span
    move = np.roll(uv, -1, axis=0) - uv
    if np.any((move*steps).sum(axis=1) <= 1.e-10*length):
        return None
    if np.any((move*np.roll(move, 1, axis=0)).sum(axis=1) < 0.):
        return None
    # Reject crossings and contacts before the discrete station walk.
    lo, hi = np.minimum(uv, uv+move), np.maximum(uv, uv+move)
    for i in range(len(uv)):
        overlap = np.all(np.maximum(lo[i], lo) <= np.minimum(hi[i], hi)+1.e-10, axis=1)
        overlap[[i-1, i, (i+1) % len(uv)]] = False
        if overlap.any():
            return None
    return uv, outline.min(axis=0), span, frame


class PolygonChart:
    """Extend edge displacements into a panel by inverse squared distance."""

    def __init__(self, domain, layout, check):
        self.domain = domain
        self.axes = np.array((domain.x_hat, domain.y_hat))
        self.uv, self.lo, self.span, self.frame = layout
        self.check = check
        self.offset = np.asarray(domain.outer_chart) - self._base(self.uv)

    def _base(self, uv):
        return (self.lo + uv*self.span) @ self.frame.T

    def to_chart(self, uv):
        rows = uv.reshape(-1, 2)
        xy = self._base(rows)
        # Clamp projections at the ends of each segment. On the segment
        # itself the limiting correction is its linear displacement.
        for start in range(0, len(rows), 4096):
            check_stage(self.check, "quad-first:polygon-interpolation")
            block = rows[start:start+4096]
            total = np.zeros((len(block), 1))
            shift = np.zeros_like(block)
            for i, end in enumerate(self.uv):
                step = end - self.uv[i-1]
                diff = block - self.uv[i-1]
                t = np.clip(diff @ step / (step @ step), 0., 1.)[:, None]
                gap = diff - t*step
                weight = 1./np.maximum((gap*gap).sum(axis=1, keepdims=True), 1.e-30)
                shift += weight*((1.-t)*self.offset[i-1] + t*self.offset[i])
                total += weight
            xy[start:start+len(block)] += shift/total
        return xy.reshape(uv.shape)

    def evaluate(self, uv):
        return self.domain.origin + self.to_chart(uv) @ self.axes
