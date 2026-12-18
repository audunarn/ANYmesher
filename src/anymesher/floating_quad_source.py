"""Explicit refined quad BEM source of a mean-wet axis-aligned rectangular hull, independent of the structural FE mesh.

Profile ``refined_direct_quad_v1`` is a versioned, explicit request: ``resolution`` [nx, ny, nz] cells along the world axes and
``full_panel_limit``, the budget of FULL physical hull panels (never unique symmetry panels), at most 2500.  Input is the planar wet
plates of the geometry owner (world axes, outward normals, clipped at z = 0).  The admitted scope is exactly one flat bottom and four
vertical walls of one world-axis box reaching the waterplane; anything else, including heel, trim or yaw above the declared tolerance,
is refused and never adjusted.  Panels are native quads on one shared grid, so plate seams conform by construction; the check still
runs.  Consumers keep one pressure per returned face.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np

PROFILE_NAME = 'refined_direct_quad_v1'
GENERATOR = 'anymesher.floating_quad_source.v1'
FULL_PANEL_CEILING = 2500
AXIS_TOLERANCE_RELATIVE = 1e-9            # relative to the larger of 1 m and the longest box edge


class QuadSourceError(ValueError):
    """The requested profile or wet hull is outside the admitted refined quad source."""


def full_panel_count(resolution) -> int:
    nx, ny, nz = resolution
    return nx * ny + 2 * nx * nz + 2 * ny * nz


def normalise_profile(profile) -> dict:
    """Canonical JSON-safe controls; an unknown, missing or non-integer control refuses."""
    if not isinstance(profile, Mapping):
        raise QuadSourceError('the quad source profile must be a mapping of explicit controls')
    keys = {'name', 'resolution', 'full_panel_limit'}
    if set(profile) != keys:
        raise QuadSourceError(f'quad source profile controls must be exactly {sorted(keys)}, got {sorted(map(str, profile))}')
    if profile['name'] != PROFILE_NAME:
        raise QuadSourceError(f"unknown quad source profile {profile['name']!r}")
    resolution, limit = profile['resolution'], profile['full_panel_limit']
    if not isinstance(resolution, (list, tuple)) or len(resolution) != 3 or any(type(n) is not int or n < 1 for n in resolution):
        raise QuadSourceError('resolution must be three positive integers [nx, ny, nz]')
    if type(limit) is not int or not 4 <= limit <= FULL_PANEL_CEILING:
        raise QuadSourceError(f'full_panel_limit={limit!r} is outside 4..{FULL_PANEL_CEILING}')
    count = full_panel_count(resolution)
    if count > limit:
        raise QuadSourceError(f'resolution {list(resolution)} gives {count} full hull panels, above the limit {limit}; '
                              'the request is not coarsened')
    return dict(name=PROFILE_NAME, resolution=list(resolution), full_panel_limit=limit)


def _box_plates(plates):
    """Each plate as (axis, side, label) of one world-axis box, its bounds and the tolerance; refuses every other hull."""
    from anygeometry import floating_overlap as ov
    if not plates:
        raise QuadSourceError('no wet plates')
    polygons = [np.asarray(p['polygon'], dtype=float) for p in plates]
    if any(q.ndim != 2 or q.shape != (4, 3) or not np.isfinite(q).all() for q in polygons):
        raise QuadSourceError('the quad source admits rectangular wet plates of exactly four finite corners')
    every = np.concatenate(polygons)
    lo, hi = every.min(axis=0), every.max(axis=0)
    tolerance = AXIS_TOLERANCE_RELATIVE * max(1.0, float((hi - lo).max()))
    if abs(hi[2]) > tolerance or lo[2] >= -tolerance:
        raise QuadSourceError('the wet box must reach the waterplane z = 0 from a keel below it')
    found = {}
    for polygon, plate in zip(polygons, plates):
        flat = np.nonzero(np.ptp(polygon, axis=0) <= tolerance)[0]
        if len(flat) != 1:
            raise QuadSourceError(f"plate {plate['label']!r} is not in a world-axis plane (heel, trim or yaw is outside this profile)")
        axis = int(flat[0])
        value = float(polygon[:, axis].mean())
        side = 0 if abs(value - lo[axis]) <= tolerance else 1 if abs(value - hi[axis]) <= tolerance else None
        if side is None or (axis, side) == (2, 1) or (axis, side) in found:
            raise QuadSourceError(f"plate {plate['label']!r} is not one distinct bottom or wall of the wet box")
        u, v = (axis + 1) % 3, (axis + 2) % 3
        at = np.abs(polygon[:, [u, v]][:, None, :] - np.array([[lo[u], lo[v]], [hi[u], hi[v]]])[None]) <= tolerance
        if not at.any(axis=1).all() or len({tuple(row) for row in at[:, 1].tolist()}) != 4:
            raise QuadSourceError(f"plate {plate['label']!r} does not span the full rectangular box face")
        if ov.polygon_plane(polygon)[0][axis] * (1 if side else -1) <= 0:
            raise QuadSourceError(f"plate {plate['label']!r} is not oriented outward")
        found[(axis, side)] = str(plate['label'])
    if len(found) != 5:
        raise QuadSourceError('the quad source needs exactly one bottom and four walls of a closed wet box')
    return found, lo, hi, tolerance


def _require_closed(faces):
    uses = {}
    for face in faces:
        for a, b in zip(face, np.roll(face, -1)):
            uses.setdefault((min(a, b), max(a, b)), []).append((a, b))
    return sum(len(u) == 1 for u in uses.values()), all(len(u) == 1 or (len(u) == 2 and u[0] == u[1][::-1]) for u in uses.values())


def build_wet_quad_source(plates, profile) -> dict:
    """``plates``: list of dict(label=str, polygon=(4,3)).  Returns vertices, faces, labels, panel polygons and provenance."""
    controls = normalise_profile(profile)
    found, lo, hi, tolerance = _box_plates(plates)
    n = controls['resolution']
    lines = [np.linspace(lo[a], hi[a], n[a] + 1) for a in range(3)]
    lines[2][-1] = 0.0
    ids, vertices, faces, labels = {}, [], [], []

    def vertex(index):
        if index not in ids:
            ids[index] = len(vertices)
            vertices.append([lines[a][index[a]] for a in range(3)])
        return ids[index]

    for (axis, side), label in sorted(found.items(), key=lambda item: (item[0][0] != 2, item[0])):
        u, v = (axis + 1) % 3, (axis + 2) % 3
        fixed = side * n[axis]
        for i in range(n[u]):
            for j in range(n[v]):
                ring = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]          # right-handed about +axis
                corners = []
                for a, b in ring if side else ring[::-1]:
                    index = [0, 0, 0]
                    index[axis], index[u], index[v] = fixed, a, b
                    corners.append(vertex(tuple(index)))
                faces.append(corners); labels.append(label)
    open_edges, oriented = _require_closed(faces)
    if not oriented or open_edges != 2 * (n[0] + n[1]):
        raise QuadSourceError('quad panels are not closed below the waterplane')
    v = np.array(vertices, dtype=float); f = np.array(faces, dtype=np.int64)
    provenance = dict(generator=GENERATOR, profile=controls, panels=len(faces), full_panels=len(faces),
                      scope='axis-aligned rectangular wet box', box_lower_m=lo.tolist(), box_upper_m=hi.tolist(),
                      cell_size_m=[float((hi[a] - lo[a]) / n[a]) for a in range(3)], axis_tolerance_m=tolerance,
                      closed_hull_verified=True, native_panel='quad', one_pressure_per_panel=True)
    return dict(vertices=v, faces=f, labels=labels, polygons=[v[face] for face in f], provenance=provenance)
