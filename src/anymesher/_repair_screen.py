"""Whole-face screen in front of the quad-first quality repair (execution only).

``_repair_quad_first_quality`` asks three questions of every element: is its sampled quality at least the floor, is its
largest angle to the owner normal within the limit, and is its longest edge at most 20 times the shortest.  On an ordinary
mesh every answer is "nothing to do".  :class:`RepairScreen` computes the same three quantities for many elements at once
and marks the *clear* ones, which are far from every limit.  The repair then skips its scalar work for a clear element.
Everything else, and every doubt, runs the unchanged scalar code.

The screen only ever says "nothing to do here".  No number computed here is stored in the mesh, reported or reused.

Why a clear element would pass the scalar code too
--------------------------------------------------
Both routes evaluate the same formulas for the same element, but not bit for bit.  Two things differ.

* Rounding.  ``scale`` is the largest size of a number that enters an element: its coordinates and, on a cylinder, the
  origin and the radius.  The rounding error of a mapped point or of a tangent is a small multiple of ``eps * scale``.  A
  clear element has every sampled tangent and every edge longer than ``1e-5 * scale`` (``_RESOLVED``), so a tangent's
  relative error is at most about 1e-9.  With a quality of at least 0.1 the direction of the element normal is wrong by at
  most about ten times that.
* The reference normal at the element centre on a cylinder.  The scalar one is a forward difference with step 1e-6 in the
  face parameters.  It is off by at most half the angle of that step (pi * 1e-6) and by rounding, at most about 1e-3 for an
  element resolved as above.  Within one step of the end of the parameter range the step shrinks and the difference can be
  noise, so such a centre is never clear (``_STEP_CLEARANCE``).

The margins are far wider: twice the quality floor (and at least 0.05 above it), one degree (0.017) inside the angle limit
and 19 instead of 20 for the edge ratio.

A mark holds only while the element still has the same corner tuple and every corner still has the same position object.
The repair always replaces a position and never writes into one, and a split gives the kept element id a new tuple.
"""

from __future__ import annotations

import math

import numpy as np
from anygeometry.errors import GeometryError
from anygeometry.model import GeometryModel
from anygeometry.surfaces import Cylinder

from ._cylindrical_chart import CylindricalMetricChart
from .charts import FaceChart
from .errors import MeshError
from .quad.domain import CylindricalQuadDomain, PlanarQuadDomain
from .quad.high_order import _family, shape_gradients, shape_values

CHUNK = 256            # elements looked at together: also the most work between two cancellation polls
_RESOLVED = 1e-5
_STEP_CLEARANCE = 2e-6
_RATIO = 19.0          # the repair acts above 20
_LARGEST = float(2**200)  # squares of cross products stay finite below this
_DEFAULT_ERRORS = {"divide": "warn", "over": "warn", "under": "ignore", "invalid": "warn"}
# A failure while screening leaves the elements to the scalar code, which then raises where it always did.
_FAILURES = (GeometryError, MeshError, ValueError, TypeError, LookupError, ArithmeticError, AttributeError, Warning,
             np.linalg.LinAlgError)
# Methods whose replacement on the class (or on the model or a cylinder domain itself) keeps the scalar route.  They are
# compared with their import-time versions when the screen opens and again before every chunk.
_METHODS = (
    (GeometryModel, ("face_local_uv", "face_local_uv_many", "face_normal", "face_normal_many", "face_point",
                     "evaluate_face_many", "face_derivatives_many", "project_to_face_many")),
    (CylindricalQuadDomain, ("project", "project_many", "lift")),
    (CylindricalMetricChart, ("evaluate", "to_chart", "to_parameters", "_current")),
    (FaceChart, ("project",)),
    (Cylinder, ("evaluate", "local_uv")),
)
_NATIVE = tuple((owner, name, vars(owner).get(name)) for owner, names in _METHODS for name in names)
_GAUSS, _WEIGHTS = np.polynomial.legendre.leggauss(8)


def _reference(family, samples):
    family = _family(family)
    values = np.asarray(shape_values(family, samples), dtype=float)
    gradients = np.asarray(shape_gradients(family, samples), dtype=float)
    return values, gradients[:, :, 0], gradients[:, :, 1]


def _methods_are_native(geometry):
    shadow = vars(geometry)
    return (all(vars(owner).get(name) is function for owner, name, function in _NATIVE)
            and not any(name in shadow for name in _METHODS[0][1]))


def open_screen(mesh, geometry, domains, boundary_midpoints, chart_positions, quad_samples, floor, limit,
                preserve_cancellation):
    """A screen for this repair call, or None when anything it relies on is customised."""
    if (type(geometry) is not GeometryModel or type(domains) is not dict or np.geterr() != _DEFAULT_ERRORS
            or np.geterrcall() is not None or not _methods_are_native(geometry)):
        return None
    from ._projection_batches import _ambient, native_mesh
    if _ambient() or not native_mesh(mesh, "nodes", "quads", "tris", "elements_of_face"):
        return None
    return RepairScreen(mesh, geometry, domains, boundary_midpoints, chart_positions, quad_samples, floor, limit,
                        preserve_cancellation)


class RepairScreen:
    """Clear marks for the elements of one repair call, made chunk by chunk as the repair reaches them."""

    def __init__(self, mesh, geometry, domains, boundary_midpoints, chart_positions, quad_samples, floor, limit,
                 preserve_cancellation):
        self._mesh, self._geometry, self._domains = mesh, geometry, domains
        self._midpoints, self._known = boundary_midpoints, chart_positions
        self._quality = max(2.0*floor, floor + 0.05)
        self._cosine = math.cos(math.radians(limit - 1.0)) if limit > 1.0 else math.inf
        self._basis = _reference("Q8", quad_samples)
        self._preserve = preserve_cancellation
        self._marks = {}
        self._face = self._domain = self._cylinder = None
        self._charts = {}
        self._end = 0

    def is_clear(self, element, body):
        """Whether ``element`` was found far from every limit and nothing about it changed since."""
        mark = self._marks.get(element)
        if mark is None or mark[0] is not body:
            return False
        nodes = self._mesh.nodes
        return all(nodes[node] is position for node, position in zip(body, mark[1]))

    def advance(self, face, elements, index):
        """Look at the next chunk of ``elements`` once the repair reaches it (after its cancellation poll)."""
        if face != self._face:
            self._start_face(face)
        if self._domain is None or index < self._end:
            return
        self._end = index + CHUNK
        try:
            if _methods_are_native(self._geometry):
                self._look(elements[index:self._end])
        except _FAILURES as error:
            self._preserve(error)
            self._domain = None  # the rest of this face is left to the scalar code

    def _start_face(self, face):
        self._face, self._end, self._charts = face, 0, {}
        domain, self._cylinder = self._domains.get(face), None
        if type(domain) is CylindricalQuadDomain:
            record = self._geometry.faces.get(face)
            surface = getattr(record, "surface", None)
            if (type(surface) is Cylinder and record.parameterization is None
                    and not any(name in vars(domain) for name in _METHODS[1][1])
                    and type(domain.chart) is CylindricalMetricChart and domain.chart.support_view is None):
                self._cylinder = surface
            else:
                domain = None
        elif type(domain) is not PlanarQuadDomain:
            domain = None
        self._domain = domain

    def _look(self, elements):
        mesh = self._mesh
        for cells, width in ((mesh.quads, 4), (mesh.tris, 3)):
            found = [(element, cells[element]) for element in elements if element in cells]
            found = [(element, body) for element, body in found if type(body) is tuple and len(body) == width]
            if found:
                self._look_at(found, width)

    def _look_at(self, found, width):
        nodes = self._mesh.nodes
        order = {}
        for _, body in found:
            for node in body:
                order.setdefault(node, len(order))
        positions = [nodes[node] for node in order]
        if any(type(p) is not np.ndarray or p.dtype != np.float64 or p.shape != (3,) for p in positions):
            return
        table = np.array(positions)
        rows = np.array([[order[node] for node in body] for _, body in found])
        corners = table[rows]
        middles, owned = self._middles(found, width, corners)
        if self._cylinder is not None and not owned.all():
            self._lift_middles(order, positions, rows, middles, owned)
        shapes = np.concatenate([corners, middles], axis=1)
        clear = self._judge(shapes, width)
        for (element, body), good in zip(found, clear.tolist()):
            if good:
                self._marks[element] = body, tuple(nodes[node] for node in body)

    def _middles(self, found, width, corners):
        """Edge midpoints: the source ones where an edge has one, chords elsewhere."""
        middles = .5*(corners + np.roll(corners, -1, axis=1))
        owned = np.zeros((len(found), width), dtype=bool)
        for row, (_, body) in enumerate(found):
            for side in range(width):
                first, second = body[side], body[(side+1) % width]
                source = self._midpoints.get((first, second) if first < second else (second, first))
                if source is not None:
                    middles[row, side], owned[row, side] = source, True
        return middles, owned

    def _lift_middles(self, order, positions, rows, middles, owned):
        """On a cylinder the other midpoints lie on the surface, halfway in its chart."""
        needed = np.zeros(len(order), dtype=bool)
        ends = np.roll(rows, -1, axis=1)
        needed[rows[~owned]] = needed[ends[~owned]] = True
        domain, charts = self._domain, np.full((len(order), 2), np.nan)
        ask = []
        for row, node in enumerate(order):
            if not needed[row]:
                continue
            position = positions[row]
            known = self._charts.get(node)
            if known is not None and known[0] is position:
                charts[row] = known[1]
                continue
            known = self._known.get((self._face, node))
            if known is not None and np.array_equal(known[0], position):
                charts[row] = known[1]
                continue
            ask.append((row, node))
        if ask:
            for (row, node), chart in zip(ask, domain.project_many(np.array([positions[row] for row, _ in ask]))):
                charts[row] = chart
                self._charts[node] = positions[row], chart
        middles[~owned] = domain.chart.evaluate(.5*(charts[rows[~owned]] + charts[ends[~owned]]))

    def _judge(self, shapes, width):
        """The three questions with their margins; every comparison is written so that NaN is not clear."""
        with np.errstate(all="ignore"):
            scale = np.abs(shapes).max(axis=(1, 2))
            if self._cylinder is not None:
                scale = np.maximum(scale, max(float(np.abs(self._cylinder.origin).max()), self._cylinder.radius))
            smallest = _RESOLVED*scale
            corners, middles = shapes[:, :width, None], shapes[:, width:, None]
            tangents = ((_GAUSS-.5)[:, None]*corners - 2*_GAUSS[:, None]*middles
                        + (_GAUSS+.5)[:, None]*np.roll(corners, -1, axis=1))
            lengths = np.sqrt((tangents**2).sum(axis=-1)) @ _WEIGHTS
            clear = ((scale <= _LARGEST) & (lengths.min(axis=1) > smallest)
                     & (lengths.max(axis=1) <= _RATIO*lengths.min(axis=1)))
        if width == 3:
            # The repair asks only the edge ratio here; its own loop judges the quality of every triangle.
            return clear
        if clear.any():
            clear[clear] = self._judge_mapping(shapes[clear], smallest[clear])
        return clear

    def _judge_mapping(self, shapes, smallest):
        values, along, across = self._basis
        face, geometry, count = self._face, self._geometry, len(shapes)
        if self._cylinder is None:
            normal = np.asarray(self._domain.normal, dtype=float)
            reference, owner, inside = np.broadcast_to(normal, (count, 3)), normal, np.ones(count, dtype=bool)
        else:
            centres = geometry.face_local_uv_many(face, shapes[:, :4].mean(axis=1))
            inside = ((centres >= _STEP_CLEARANCE) & (centres <= 1.0-_STEP_CLEARANCE)).all(axis=1)
            reference = geometry.face_normal_many(face, centres)
            points = np.matmul(values, shapes)
            owner = geometry.face_normal_many(face, geometry.face_local_uv_many(face, points.reshape(-1, 3)))
            owner = owner.reshape(points.shape)
        with np.errstate(all="ignore"):
            first, second = np.matmul(along, shapes), np.matmul(across, shapes)
            first_length = np.sqrt((first**2).sum(axis=-1))
            second_length = np.sqrt((second**2).sum(axis=-1))
            cross = np.cross(first, second)
            reference = reference/np.sqrt((reference**2).sum(axis=-1))[:, None]
            quality = (cross*reference[:, None]).sum(axis=-1)/(first_length*second_length)
            cosine = (cross*owner).sum(axis=-1)/np.sqrt((cross**2).sum(axis=-1))
            return (inside & (np.minimum(first_length, second_length).min(axis=1) > smallest)
                    & (quality.min(axis=1) >= self._quality) & (cosine.min(axis=1) >= self._cosine))
