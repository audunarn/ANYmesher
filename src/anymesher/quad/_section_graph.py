"""Ordered, single-valued source traces on a common cylindrical support."""
from dataclasses import dataclass

import numpy as np
from anygeometry.curves import Arc, Straight
from anygeometry.exact_curves import CylinderIntersectionCurve, EllipticArc

from .._stage_cancellation import check_stage


def angular_parameters(curve, fractions):
    """Invert the owner's angular regularization on a selected branch."""
    if not isinstance(curve, CylinderIntersectionCurve):
        return fractions
    s = np.clip(fractions, 0., 1.)
    if curve.parameterization == "left_square":
        return np.sqrt(s)
    if curve.parameterization == "right_square":
        return s/(1.+np.sqrt(1.-s))
    if curve.parameterization == "both_sine":
        return 2*np.arcsin(np.sqrt(s))/np.pi
    return s


def _angle(first, xyz):
    return np.arctan2(xyz @ first.circumferential_direction, xyz @ first.radial_direction)


@dataclass(frozen=True)
class _Span:
    edge: int
    start: float
    sweep: float
    elevations: tuple


def _row(geometry, first, spans, angles):
    """Use only the owning interval, even if the curve has another real branch."""
    values = np.full(len(angles), np.nan)
    for span in spans:
        distance = ((angles-span.start)*np.sign(span.sweep)) % (2*np.pi)
        distance[distance >= 2*np.pi-1.e-12] = 0.
        inside = distance <= abs(span.sweep)+1.e-12
        if not inside.any():
            continue
        t = np.minimum(1., distance[inside]/abs(span.sweep))
        parameters = angular_parameters(geometry.edges[span.edge].curve, t)
        xyz = geometry.sample_edge(span.edge, parameters) - first.origin
        heights = xyz @ first.axis
        # Different branches may meet at a generator. Never use the last
        # branch visited to resolve an ambiguous or multivalued interval.
        if np.any(abs(values[inside]-heights) > 1.e-10*max(1., first.radius)):
            return None
        values[inside] = heights
    return values


@dataclass(frozen=True)
class SectionGraph:
    geometry: object
    first: object
    rows: tuple
    extensions: tuple

    def heights(self, surface, x):
        angle = surface.start_angle + np.sign(surface.sweep_angle)*x/surface.radius
        radial = (np.cos(angle)[:, None]*surface.radial_direction
                  + np.sin(angle)[:, None]*surface.circumferential_direction)
        azimuth = _angle(self.first, radial)
        z = [_row(self.geometry, self.first, row, azimuth) for row in self.rows]
        if any(row is None for row in z):
            return None
        for y, (anchors, fractions) in zip(z[1:-1], self.extensions, strict=True):
            # Continue a partial opening around the uncut material only.
            missing = np.isnan(y)
            if missing.any():
                t = np.interp(azimuth[missing], anchors, fractions, period=2*np.pi)
                y[missing] = (1.-t)*z[0][missing]+t*z[-1][missing]
        offset = (surface.origin-self.first.origin) @ self.first.axis
        direction = np.sign(surface.height)*(surface.axis @ self.first.axis)
        values = (np.asarray(z)-offset)/direction
        if not np.isfinite(values).all():
            return None
        return values if direction > 0. else values[::-1]


def section_graph(geometry, domains, check):
    """Connect adjacent trace segments by vertex identity, never proximity."""
    first = geometry.faces[domains[0].face_id].surface
    spans = {}
    incidence = {}
    for d in domains:
        surface = geometry.faces[d.face_id].surface
        if (abs(surface.sweep_angle) >= 2*np.pi
                or abs(surface.radius-first.radius) > 1.e-12*first.radius
                or np.linalg.norm(np.cross(surface.axis, first.axis)) > 1.e-12
                or np.linalg.norm(np.cross(surface.origin-first.origin, first.axis))
                > 1.e-12*max(1., first.radius)):
            return None
        for loop in (d.edge_uses, *d.hole_edge_uses):
            for e, _ in loop:
                edge = geometry.edges[e]
                if e in spans or type(edge.curve) is Straight:
                    continue
                check_stage(check, "quad-first:section-graph")
                if type(edge.curve) not in (Arc, EllipticArc, CylinderIntersectionCurve):
                    return None
                fractions = np.linspace(0., 1., 9)
                parameters = angular_parameters(edge.curve, fractions)
                xyz = geometry.sample_edge(e, parameters)-first.origin
                angles = np.unwrap(_angle(first, xyz))
                sweep = angles[-1]-angles[0]
                # This proposal assumes an affine angular sweep after the
                # regularization is inverted. The station pass subsequently
                # checks every actual parameter against its source in XYZ.
                if (abs(sweep) <= 1.e-12 or abs(sweep) >= 2*np.pi
                        or np.max(abs(angles-angles[0]-sweep*fractions)) > 1.e-10):
                    return None
                spans[e] = _Span(e, angles[0], sweep, tuple(xyz[::8] @ first.axis))
                for vertex in (edge.start, edge.end):
                    incidence.setdefault(vertex, []).append(e)
                    if len(incidence[vertex]) > 2:
                        return None

    rows = []
    while spans:
        pending = [next(iter(spans))]
        row = []
        while pending:
            e = pending.pop()
            if e not in spans:
                continue
            row.append(spans.pop(e))
            edge = geometry.edges[e]
            pending.extend(incidence[edge.start])
            pending.extend(incidence[edge.end])
        rows.append(tuple(row))
    if len(rows) < 2:
        return None
    rows.sort(key=lambda row: np.mean([s.elevations for s in row]))
    extensions = []
    for row in rows[1:-1]:
        check_stage(check, "quad-first:section-graph")
        angles = np.array([a for s in row for a in (s.start, s.start+s.sweep)])
        elevations = np.array([z for s in row for z in s.elevations])
        lo = _row(geometry, first, rows[0], angles)
        hi = _row(geometry, first, rows[-1], angles)
        if lo is None or hi is None or not np.all((lo < elevations) & (elevations < hi)):
            return None
        extensions.append((angles, (elevations-lo)/(hi-lo)))
    return SectionGraph(geometry, first, tuple(rows), tuple(extensions))
