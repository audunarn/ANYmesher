"""A repeatable solid mesh for joints of flat plates: a flat picture of the joint, drawn out along the weld in layers.

:func:`mesh_plate_joint` takes the body that ``anygeometry.joined_plates.join_plates`` gives and returns a
:class:`VolumeMesh`. It works when one direction exists such that every plate contains it or stands square to it, and the
section does not change between two levels along it. The section is meshed once with triangles, every triangle becomes a
prism in every layer where the body has material, and every prism becomes three tetrahedra. The columns of the picture have a fixed
order, and a side of a prism is always divided from the lower node of the earlier column to the upper node of the later one, so
neighbours agree. Nothing is random or iterated, so one body gives one mesh.

This first step takes sections made of rectangles: a square T, and plates that stand square on one another. A joint that it does not
cover is refused with :class:`PlateJointRefused` and a fixed ``code``. There is no fallback to another method or a coarser mesh.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from numbers import Integral

import numpy as np

from .volume import (InvalidVolumeMesh, JointSurface, VolumeMesh, VolumeMeshError, VolumeMeshingCancelled, _cancelled,
                     _integers, _positive)

__all__ = ["MAX_UNKNOWNS", "PlateJointRefused", "mesh_plate_joint", "validate_plate_joint_mesh"]

MAX_UNKNOWNS = 120_000             # displacement unknowns with quadratic tetrahedra: 3 x (corners + edges)
FINGERPRINT_VERSION = "anymesher.plate_joint/1"
LEAST_ANGLE = 15.0                 # degrees between two faces of a tetrahedron
LONGEST_TO_SHORTEST = 3.5          # of the sides of a brick: atan(1 / 3.5) is 15.9 degrees
GROWTH = 1.3                       # of the element size away from the toe
READ_AT = (0.5, 1.5)               # thicknesses from the toe: the reading points of method A
READ_DEPTH = 1.0e-5                # m below the surface
LEAST_CLEARANCE = 0.1              # of the element size: from a reading point to the nearest border between elements
SAME = 1.0e-9                      # m: levels and lines this close are one
STATION_PLACES = tuple(k / 40 for k in range(4, 37))   # where in its layer a station is tried
GRID = 1.0e-9                      # m: sizes and layers are chosen on values rounded to this, so a moved joint gets the same ones


class PlateJointRefused(VolumeMeshError):
    """The joint is not meshed; ``code`` says why, ``details`` where."""

    def __init__(self, code, message, details=None):
        super().__init__(f"{code}: {message}")
        self.code, self.message, self.details = code, message, dict(details or {})

    def __reduce__(self):
        return type(self), (self.code, self.message, self.details)


def _refuse(code, message, **details):
    raise PlateJointRefused(code, message, details)


# -- the body, read once
def _joined(body):
    try:
        from anygeometry.joined_plates import JoinedPlates
    except ImportError as error:
        raise PlateJointRefused("GEOMETRY_TOO_OLD", "the installed ANYgeometry has no joined_plates; a version with "
                                "anygeometry.joined_plates is needed") from error
    if not isinstance(body, JoinedPlates):
        raise TypeError("body must be the JoinedPlates of anygeometry.joined_plates.join_plates")
    if body.parts != 1:
        _refuse("NOT_ONE_BODY", f"the plates form {body.parts} bodies; parts that touch in a point or along an edge are not one")
    return body


@dataclass(frozen=True)
class _Prism:
    """A convex part of a plate between two levels, with its rectangle in the section (low and high corner)."""
    plate: str
    levels: tuple
    low: tuple
    high: tuple


def _direction(body):
    """The axis along which the joint is drawn out: most plates contain it, the others stand square to it."""
    ways = []
    for axis in range(3):
        along = [abs(plate.normal[axis]) for plate in body.plates]
        if all(a <= 1e-12 or a >= 1 - 1e-12 for a in along):
            levels = len(_merged([p[axis] for p in body.points]))
            ways.append((-sum(a <= 1e-12 for a in along), levels, axis))
    if ways:
        return min(ways)[2]
    normals = np.array([plate.normal for plate in body.plates])
    for i, one in enumerate(normals):
        for two in normals[i + 1:]:
            line = np.cross(one, two)
            if np.linalg.norm(line) > 1e-6:
                along = np.abs(normals @ (line / np.linalg.norm(line)))
                if np.all((along < 1e-9) | (along > 1 - 1e-9)):
                    _refuse("BOX_NOT_ALIGNED", "the plates have a common direction, but the sides of the box are not along or "
                            "square to it", direction=tuple(map(float, line / np.linalg.norm(line))))
    if len(normals) == 1:
        _refuse("BOX_NOT_ALIGNED", "the sides of the box are not along or square to the plate")
    _refuse("NO_COMMON_DIRECTION", "no direction exists that every plate contains or stands square to")


def _merged(values):
    """Values without those that differ by rounding only, in order."""
    out = []
    for value in sorted(map(float, values)):
        if not out or value - out[-1] > SAME:
            out.append(value)
    return out


def _at(values, value):
    """The number of a value in such a list."""
    i = int(np.argmin(np.abs(np.asarray(values) - value)))
    return i if abs(values[i] - value) <= SAME else None


def _prisms(body, points):
    """Every cell of the body as a prism along the first coordinate of ``points`` with a rectangle for a section."""
    prisms = []
    for cell in body.cells:
        corners = points[sorted({v for loop in cell.faces for v in loop})]
        levels = _merged(corners[:, 0])
        sections = [corners[np.abs(corners[:, 0] - level) <= SAME, 1:] for level in levels]
        if len(levels) != 2 or len(sections[0]) != len(sections[1]) or any(
                np.linalg.norm(sections[1] - p, axis=1).min() > SAME for p in sections[0]):
            _refuse("SECTION_NOT_CONSTANT", f"the section of plate {cell.plate} changes between levels {levels[0]:g} and "
                    f"{levels[-1]:g} m along the joint", plate=cell.plate)
        lines = _merged(sections[0][:, 0]), _merged(sections[0][:, 1])
        if len(sections[0]) != 4 or [len(v) for v in lines] != [2, 2]:
            normals = np.array([plate.normal for plate in body.plates])
            if np.abs(np.abs(normals @ normals.T) - 0.5).min() > 0.5 - 1e-9:
                _refuse("BOX_NOT_ALIGNED", "the plates are square to each other, but not to the sides of the box")
            _refuse("UNSUPPORTED_JOINT_ANGLE", f"plate {cell.plate} is not square to the others and to the box; only right "
                    "angles are supported yet", plate=cell.plate)
        prisms.append(_Prism(cell.plate, tuple(levels), (lines[0][0], lines[1][0]), (lines[0][1], lines[1][1])))
    return prisms


def _frame(body, axis, stations):
    """The turn that puts the joint in its own position: rows are the joint's axes, whole numbers, right-handed, ``axis`` first.
    It is chosen by the body (and the stations, if the body is the same seen from both ends) alone, so a joint that is moved or turned in quarter
    turns is meshed the same. If the joint with its stations is symmetric, two positions are equally good, and the mesh is the same up to that symmetry."""
    center, half = np.array(body.box.center), np.array(body.box.half_sizes)
    sides = {side: i for i, side in enumerate(("xm", "xp", "ym", "yp", "zm", "zp"))}
    best = None
    for way in (1, -1):
        for turn in range(4):
            rows = np.zeros((3, 3), dtype=np.int64)
            rows[0, axis] = way
            second, third = (axis + 1) % 3, (axis + 2) % 3
            u, v = [(1, 0), (0, 1), (-1, 0), (0, -1)][turn]
            rows[1, second], rows[1, third] = u, v
            rows[2] = np.cross(rows[0], rows[1])
            points = np.rint((body.points - center) @ rows.T / (SAME * 10)).astype(np.int64)
            story = [tuple(np.rint(np.abs(rows) @ half / (SAME * 10)).astype(np.int64).tolist())]
            for surface in body.surfaces:
                side = None
                if surface.side is not None:
                    k = sides[surface.side]
                    out = rows[:, k // 2] * (1 if k % 2 else -1)
                    side = int(np.argmax(np.abs(out))) * 2 + int(out.sum() > 0)
                corners = sorted(map(tuple, points[sorted({v for loop in surface.loops for v in loop})].tolist()))
                story.append((surface.plate, surface.kind in ("top", "bottom"), surface.kind, -1 if side is None else side, corners))
            # Which face of a plate is its top depends on the global axes, so it has no say here.
            story = story[:1] + sorted((p, flat, "flat" if flat else kind, side, c) for p, flat, kind, side, c in story[1:])
            story.append(sorted(np.rint((stations - center[axis]) * way / (SAME * 10)).astype(np.int64).tolist()))
            if best is None or story < best[0]:
                best = story, rows
    return best[1]


# -- lines, levels and sizes
def _rows(length, start, end, largest, even=5):
    """Sizes of the elements along a length: from ``start`` at one end and ``end`` at the other (None: free), growing between.

    The first ``even`` rows from a toe are equal, so that the reading points lie in the middle of a row."""
    if start is None and end is None:
        count = max(1, math.ceil(length / largest - 1e-9))
        return [length / count] * count
    if start is None:
        return _rows(length, end, None, largest, even)[::-1]
    if end is not None:
        half = _rows(length / 2, start, None, largest, even), _rows(length / 2, end, None, largest, even)
        return half[0] + half[1][::-1]
    top = max(largest, start)
    full = int(length / start + 1e-9)
    if full <= even:                                                  # the last row takes what is left
        if full < 1:
            return [length]
        last = length - (full - 1) * start
        return [start] * (full - 1) + ([last] if last <= top * (1 + 1e-9) else [last / 2] * 2)
    rest = length - even * start

    def reach(ratio, count):
        total, size = 0.0, start
        for _ in range(count):
            size = min(size * ratio, top)
            total += size
        return total

    count = 1
    while reach(GROWTH, count) < rest * (1 - 1e-9):
        count += 1
    low, high = 1.0, GROWTH
    if reach(low, count) >= rest:                                     # equal rows are nearest
        if count > 1 and rest / (count - 1) <= top:
            count -= 1
        return [start] * even + [rest / count] * count
    for _ in range(60):
        ratio = (low + high) / 2
        if reach(ratio, count) < rest:
            low = ratio
        else:
            high = ratio
    sizes, size = [], start
    for _ in range(count):
        size = min(size * high, top)
        sizes.append(size)
    scale = rest / sum(sizes)
    return [start] * even + [s * scale for s in sizes]


def _places(a, b, sizes):
    """Positions from ``a`` to ``b`` (both exactly) with these sizes between, the same seen from either end."""
    count = len(sizes)
    if max(sizes) - min(sizes) <= 1e-12 * max(sizes):
        return [a] + [((count - i) * a + i * b) / count for i in range(1, count)] + [b]
    total, at, out = math.fsum(sizes), 0.0, [a]
    for size in sizes[:-1]:
        at += size
        out.append(a + (b - a) * (at / total))
    return out + [b]


def _thickness_lines(prisms, lines, plates, thickness):
    """Per section axis and interval between lines: the thickness of the plate that lies across it, or None."""
    across = [[None] * (len(line) - 1) for line in lines]
    for prism in prisms:
        k = plates[prism.plate]
        if k == 0:
            continue
        t = thickness[prism.plate]
        if abs(prism.high[k - 1] - prism.low[k - 1] - t) <= SAME:
            first, last = (_at(lines[k - 1], v) for v in (prism.low[k - 1], prism.high[k - 1]))
            for i in range(first, last):
                across[k - 1][i] = t if across[k - 1][i] is None else min(across[k - 1][i], t)
    return across


def _toes(filled, owner, lines, plates, thickness):
    """Inner corners of the section: ``(line numbers, surface axis, way, thickness, plate)`` for each plate surface at one."""
    toes = []
    ny, nz = filled.shape
    for i in range(1, ny):
        for j in range(1, nz):
            around = {(a, b): filled[i - 1 + a, j - 1 + b] for a in (0, 1) for b in (0, 1)}
            if sum(around.values()) != 3:
                continue
            (a, b), = [place for place, full in around.items() if not full]
            # The empty quarter is bounded by the surface below or above it (axis 1) and the one beside it (axis 2).
            for axis, way, place in ((1, 1 if a else -1, (i - 1 + a, j - b)), (2, 1 if b else -1, (i - a, j - 1 + b))):
                plate = owner[place]
                if plates[plate] == 3 - axis:                         # the surface of the plate itself, not its end
                    toes.append(((i, j), axis, way, thickness[plate], plate))
    return toes


def _sizes(lines, across, toes, divisions, largest):
    """The element sizes in every interval of both section axes, and the smallest of them."""
    thin = {}
    for values in across:
        for t in values:
            if t is not None:
                thin[t] = t / divisions
    for _places_at, _axis, _way, t, _plate in toes:
        thin.setdefault(t, t / divisions)
    count = dict.fromkeys(thin, divisions)
    while thin and max(thin.values()) > 2 * min(thin.values()) * (1 + 1e-9):   # finer, and still an odd number
        t = max(thin, key=thin.get)
        count[t] += 2
        thin[t] = t / count[t]
    least = min(thin.values()) if thin else largest
    top = min(largest, LONGEST_TO_SHORTEST * least)
    if thin and largest < max(thin.values()) * (1 - 1e-9):
        _refuse("QUALITY_NOT_REACHED", f"elements of at most {largest:g} m do not fit beside elements of {max(thin.values()):g} m at the toe; "
                "use more divisions at the toe or a larger size", largest=largest, toe=max(thin.values()))
    out = []
    for k, line in enumerate(lines):
        sizes = []
        for i, (a, b) in enumerate(zip(line, line[1:])):
            length = b - a
            if across[k][i] is not None:
                n = max(1, math.ceil(length / thin[across[k][i]] - 1e-6))
                sizes.append([length / n] * n)
                continue
            ends, even = [None, None], 5
            for (p, q), axis, way, t, _plate in toes:
                if axis == k + 1 and (p, q)[k] == (i if way > 0 else i + 1):
                    end = 0 if way > 0 else 1
                    ends[end] = thin[t] if ends[end] is None else min(ends[end], thin[t])
                    even = max(even, math.ceil(READ_AT[-1] * count[t]))
            sizes.append(_rows(length, *ends, top, even))
        out.append(sizes)
    return out, count, top


def _check_gap(name, a, b, size, least):
    if size < least * (1 - 1e-9):
        _refuse("THIN_GAP", f"{name} {a:.9g} and {b:.9g} m are {abs(b - a):.3e} m apart, too close for elements with angles of at "
                f"least {LEAST_ANGLE:g} degrees beside the others", first=a, second=b)


def _layers(levels, stations, least, most, clearance):
    """Levels of all layers, none thinner than ``least`` or thicker than ``most``, and every station well inside its layer.

    ``clearance(thickness, shares)`` says how far (in element sizes) the reading points are from a border between elements when
    the station is at those shares of the layer above its lower level. Stations close together may share a layer. One list of levels for
    every interval between ``levels``."""
    out = []
    for a, b in zip(levels, levels[1:]):
        inside = [s for s in stations if a + SAME < s < b - SAME]
        fixed = _round_stations(a, b, inside, least, most, clearance)
        if fixed is None:
            what = "the stations between levels" if inside else "the levels at"
            _refuse("THIN_GAP", f"{what} {a:g} and {b:g} m lie too close to each other or to a level: no layers of {least:.3g} to {most:.3g} m "
                    "were found with every reading point well inside an element", first=a, second=b, stations=inside)
        out.append([a])
        for p, q in zip(fixed, fixed[1:]):
            out[-1] += _places(p, q, _rows(q - p, None, None, most))[1:]
    return out


def _round_stations(a, b, stations, least, most, clearance):
    """Levels from ``a`` to ``b`` with a layer round every station and as few layers as possible, or None if none were found."""
    def gap(length):
        """Layers that fill a length, or None."""
        if abs(length) <= SAME:
            return 0
        layers = math.ceil(length / most - 1e-9)
        return layers if length > 0 and length / layers >= least * (1 - 1e-9) else None

    if gap(b - a) is None:
        return None
    return _few_layers(a, b, stations, least, most, clearance, gap) or _fine_layers(a, b, stations, least, most, clearance, gap)


def _few_layers(a, b, stations, least, most, clearance, gap):
    """A quick search with few sizes, which finds nearly always something."""
    count = max(1, math.ceil(math.log(most / least) / math.log(1.1) - 1e-9)) if most > least else 1
    sizes = [most * (least / most) ** (k / count) for k in range(count + 1)]
    good = [(size, share, near) for size in sizes for share, near in zip(STATION_PLACES, clearance(size, STATION_PLACES)) if near >= LEAST_CLEARANCE]

    # Ways to come past the first stations: number of stations passed -> {last level: (layers, -least clearance, levels)}.
    # Only the best ones are followed; a way that is not seen is refused, never wrong.
    ways = {0: {a: (0, -1.0, (a,))}}
    for first, station in enumerate(stations):
        for layers, clear, chain in sorted(ways.pop(first, {}).values())[:60]:
            at = chain[-1]
            tries = [(station - share * size, size, near) for size, share, near in good]
            tries += [(at, size, None) for size in sizes] + [(b - size, size, None) for size in sizes] + [(at, b - at, None)]
            for low, size, near in tries:
                before, after = gap(low - at), gap(b - low - size)
                if before is None or after is None or not least * (1 - 1e-9) <= size <= most * (1 + 1e-9) or not low < station < low + size:
                    continue
                last = first
                while last < len(stations) and stations[last] < low + size + SAME:
                    last += 1
                if near is None or last > first + 1:
                    near = min(clearance(size, [(s - low) / size for s in stations[first:last]]))
                if near < LEAST_CLEARANCE:
                    continue
                low, high = at if before == 0 else low, b if after == 0 else low + size
                way = layers + before + 1, max(clear, -round(near, 6)), chain + ((low, high) if before else (high,))
                known = ways.setdefault(last, {})
                key = round(high / GRID)
                known[key] = min(known.get(key, way), way)
    return _best(ways.get(len(stations), {}), b, gap)


def _best(ways, b, gap):
    found = [(layers + gap(b - chain[-1]), clear, chain if chain[-1] == b else chain + (b,)) for layers, clear, chain in ways.values()]
    return min(found)[2] if found else None


def _fine_layers(a, b, stations, least, most, clearance, gap):
    """The same with many more sizes and places, for stations so close that only a few layers fit round them."""
    if not stations:
        return None
    count = math.ceil(math.log(most / least) / math.log(1.02)) if most > least else 1
    sizes = [most * (least / most) ** (k / count) for k in range(count + 1)]
    shares = np.arange(20, 181) / 200
    good = [shares[clearance(size, shares) >= LEAST_CLEARANCE] for size in sizes]

    def fills(length):
        """What :func:`gap` says, for an array: the number of layers, or -1."""
        layers = np.ceil(length / most - 1e-9)
        return np.where(np.abs(length) <= SAME, 0, np.where((length > 0) & (length >= least * (1 - 1e-9) * np.maximum(layers, 1)), layers, -1)).astype(int)

    ways = {0: {0: (0, -1.0, (a,))}}
    for first, station in enumerate(stations):
        for layers, clear, chain in sorted(ways.pop(first, {}).values()):
            at = chain[-1]
            for size, free in zip(sizes, good):
                low = np.concatenate([station - free * size, [at, b - size]])
                before, after = fills(low - at), fills(b - low - size)
                keep = (before >= 0) & (after >= 0) & (low < station) & (station < low + size)
                low, before, after = low[keep], before[keep], after[keep]
                if not len(low):
                    continue
                near, last = np.ones(len(low)), np.full(len(low), first)
                for s in stations[first:]:
                    inside = s < low + size + SAME
                    if not inside.any():
                        break
                    near[inside] = np.minimum(near[inside], clearance(size, (s - low[inside]) / size))
                    last += inside
                for k in np.flatnonzero(near >= LEAST_CLEARANCE).tolist():
                    start, high = at if before[k] == 0 else float(low[k]), b if after[k] == 0 else float(low[k]) + size
                    way = layers + int(before[k]) + 1, max(clear, -round(float(near[k]), 6)), chain + ((start, high) if before[k] else (high,))
                    known = ways.setdefault(int(last[k]), {})
                    # The best way to each of 60 parts of the length is followed: where a way ends decides what fits after it.
                    key = int(60 * (high - a) / (b - a))
                    known[key] = min(known.get(key, way), way)
    return _best(ways.get(len(stations), {}), b, gap)


def _clearance(toes, lines, picture, divisions, filled):
    """The function that :func:`_layers` asks: how far all reading points of a station are from a border between elements."""
    readings = []
    for (i, j), axis, sign, t, _plate in toes:
        other = 3 - axis
        for share in READ_AT:
            point = np.array([0.0, lines[0][i], lines[1][j]])
            point[axis] += sign * share * t
            point[other] += READ_DEPTH * _inward(filled, lines, (i, j), axis, sign)
            brick = []
            for k in (0, 1):
                n = int(np.searchsorted(picture[k], point[k + 1])) - 1
                if not 0 <= n < len(picture[k]) - 1:
                    break                                             # beyond the box: nothing is read there
                brick.append(picture[k][n:n + 2])
            else:
                readings.append((point, brick, axis, other, t / divisions[t]))
    # The six elements of each such brick, one unit thick, and which of their sides is the free surface.
    bricks, one = {}, np.full((1, 1, 1), "", dtype=object)
    for point, brick, axis, other, unit in readings:
        place = [round(v / GRID) for v in (brick[0][1] - brick[0][0], brick[1][1] - brick[1][0], point[1] - brick[0][0], point[2] - brick[1][0], unit)]
        if (*place, axis) not in bricks:                              # the same on both sides of a web
            x, cells, _ = _tetrahedra([0.0, 1.0], brick, one)
            corners = x[cells]
            outer = [[np.ptp(c[[m for m in range(4) if m != k], other]) <= 1e-12 and abs(c[k - 1, other] - point[other]) <= 2 * READ_DEPTH
                      for k in range(4)] for c in corners]
            bricks[*place, axis] = corners - [0, *point[1:]], np.array(outer), unit
    if not bricks:
        return lambda size, shares: np.ones(len(shares))
    corners, outer, units = (np.array(v) for v in zip(*bricks.values()))   # (brick, element, corner, xyz), (brick, element, side), (brick)
    planes, known = {}, {}

    def clearance(size, shares):
        """The least distance over all reading points, for each share of a layer of this thickness."""
        if size not in planes:
            p = corners * [size, 1.0, 1.0]
            sides = []
            for k in range(4):                                        # opposite corner k, turned inward
                a, b, c = (p[:, :, m] for m in range(4) if m != k)
                normal = np.cross(b - a, c - a)
                normal = normal / np.linalg.norm(normal, axis=-1, keepdims=True) * np.sign(np.einsum("bei,bei->be", p[:, :, k] - a, normal))[..., None]
                sides.append((normal[..., 0] * size, np.einsum("bei,bei->be", normal, a)))
            planes[size] = [np.stack(v, axis=2)[..., None] for v in zip(*sides)]
        key = size, tuple(shares)
        if key not in known:
            slope, start = planes[size]
            off = slope * np.asarray(shares, dtype=float) - start      # (brick, element, side, share): the distance inside each side
            held = (off >= -1e-15).all(axis=2)
            near = np.where(outer[..., None], np.inf, off).min(axis=2)
            known[key] = (np.where(held, near, 0.0).max(axis=1) / units[:, None]).min(axis=0)
        return known[key]
    return clearance


# -- the mesh
def mesh_plate_joint(body, *, toe_divisions=3, largest_size=None, stations=(), max_unknowns=MAX_UNKNOWNS, cancel=None):
    """Mesh the joined body of flat plates; the same body always gives the same mesh.

    ``toe_divisions`` is the number of elements through a plate, an odd number: the size at a weld toe is the thickness of the plate
    whose surface is read there, divided by it. Where plates of very different thickness meet, the thicker one gets more
    (``provenance["toe_sizes"]``). ``largest_size`` (m) limits the elements far from the toe; the angles limit them
    too. ``stations`` are places along the weld, as global coordinates, where stress will be read; a layer is put round each one.

    Cell groups are ``plate:<name>``; boundary groups ``plate:<name>``, ``top:<name>``,
    ``bottom:<name>``, ``edge:<name>`` and ``cut:<name>:<side>``.
    """
    body = _joined(body)
    if isinstance(toe_divisions, (bool, np.bool_)) or not isinstance(toe_divisions, Integral) or toe_divisions < 1 or toe_divisions % 2 == 0:
        raise InvalidVolumeMesh("toe_divisions must be an odd whole number")
    largest = math.inf if largest_size is None else _positive(largest_size, "largest_size")
    if isinstance(max_unknowns, (bool, np.bool_)) or not isinstance(max_unknowns, Integral) or not 0 < max_unknowns <= MAX_UNKNOWNS:
        raise InvalidVolumeMesh(f"max_unknowns must be a whole number up to {MAX_UNKNOWNS}")
    given = np.array([_finite(s) for s in stations], dtype=float)

    axis = _direction(body)
    frame = _frame(body, axis, given)
    points = body.points @ frame.T + 0.0                              # signs and order only: no rounding
    prisms = _prisms(body, points)
    plates = {plate.name: int(np.argmax(np.abs(frame @ np.array(plate.normal)))) for plate in body.plates}
    thickness = {plate.name: plate.thickness for plate in body.plates}
    levels = _merged([v for prism in prisms for v in prism.levels])
    lines = [_merged([v for prism in prisms for v in (prism.low[k], prism.high[k])]) for k in (0, 1)]

    # Which block of the picture has material between which levels, and whose it is.
    shape = len(levels) - 1, len(lines[0]) - 1, len(lines[1]) - 1
    owner = np.full(shape, None, dtype=object)
    for prism in prisms:
        ends = [(_at(values, a), _at(values, b)) for values, a, b in zip(
            (levels, *lines), (prism.levels[0], *prism.low), (prism.levels[1], *prism.high))]
        block = tuple(slice(a, b) for a, b in ends)
        if any(v is not None for v in owner[block].ravel()):
            _refuse("SECTION_NOT_CONSTANT", f"parts of plates overlap at plate {prism.plate}")
        owner[block] = prism.plate
    filled = owner != None  # noqa: E711

    # Every choice is made on values from the centre of the box, rounded to a nanometre: a moved joint gets the same mesh.
    middle = frame @ np.array(body.box.center)
    def rounded(values, k):  # noqa: E301
        return [round((v - middle[k]) / GRID) * GRID for v in values]
    near_lines, near_levels = [rounded(lines[0], 1), rounded(lines[1], 2)], rounded(levels, 0)
    across = _thickness_lines(prisms, lines, plates, thickness)
    toes = []
    for layer in range(shape[0]):
        for toe in _toes(filled[layer], owner[layer], lines, plates, thickness):
            if toe not in toes:
                toes.append(toe)
    sizes, divisions, top = _sizes(near_lines, across, toes, int(toe_divisions), largest)
    if math.isinf(top):
        top = max(b - a for a, b in zip(near_levels, near_levels[1:]))
    picture, near_picture = ([[line[0]] + [v for a, b, row in zip(line, line[1:], sizes[k]) for v in _places(a, b, row)[1:]]
                              for k, line in enumerate(of)] for of in (lines, near_lines))
    flat = [s for k in (0, 1) for row in sizes[k] for s in row]
    for k in (0, 1):
        for a, b, row in zip(lines[k], lines[k][1:], sizes[k]):
            _check_gap("the lines at", a, b, min(row), max(flat) / 3.72)
    layer_size = min(top, LONGEST_TO_SHORTEST * min(flat))
    if 0 in plates.values():                                          # a plate square to the joint lies between two levels
        layer_size = min(layer_size, min(t for name, t in thickness.items() if plates[name] == 0))
    way = int(frame[0, axis])
    found = _layers(near_levels, rounded(sorted({float(way * s) for s in given}), 0), max(flat) / LONGEST_TO_SHORTEST, layer_size,
                    _clearance(toes, near_lines, near_picture, divisions, filled))
    layered = levels[:1]
    for a, b, near in zip(levels, levels[1:], found):
        layered += [a + (v - near[0]) for v in near[1:-1]] + [b]
    for a, b in zip(layered, layered[1:]):
        _check_gap("the levels at", a, b, b - a, max(flat) / 3.72)

    if _cancelled(cancel):
        raise VolumeMeshingCancelled("cancelled before the mesh was made")
    # The blocks of the fine picture and the layers, each in its coarse block.
    place = [np.clip(np.searchsorted(coarse, (np.array(fine[1:]) + np.array(fine[:-1])) / 2) - 1, 0, None)
             for coarse, fine in zip((levels, *lines), (layered, *picture))]
    counts = filled[np.ix_(place[0], place[1], place[2])].sum(axis=(1, 2)).astype(int)
    # Each brick has a corner, three sides, three diagonals in its faces and one through it that no brick before it has.
    if 3 * 8 * int(counts.sum()) > max_unknowns:
        _refuse("TOO_MANY_ELEMENTS", f"at least {3 * 8 * int(counts.sum())} unknowns, more than {max_unknowns}",
                unknowns=3 * 8 * int(counts.sum()), limit=int(max_unknowns))
    coordinates, cells, cell_plate = _tetrahedra(layered, picture, owner[np.ix_(*place)])
    unknowns = 3 * (len(coordinates) + _edges(cells))
    if unknowns > max_unknowns:
        _refuse("TOO_MANY_ELEMENTS", f"{unknowns} unknowns, more than {max_unknowns}", unknowns=unknowns, limit=int(max_unknowns))
    angle = _least_angles(coordinates, cells)
    worst = int(np.argmin(angle))
    if angle[worst] < LEAST_ANGLE:
        _refuse("QUALITY_NOT_REACHED", f"cell {worst + 1} has an angle of {angle[worst]:.2f} degrees between two faces, below "
                f"{LEAST_ANGLE:g}", cell=worst + 1, angle=float(angle[worst]))
    reading = _reading_points(coordinates, cells, toes, lines, divisions, [way * s for s in given], levels, filled, frame, way)
    coordinates = coordinates @ frame + 0.0
    return _publish(body, coordinates, cells, cell_plate, cancel, dict(
        backend="plate_joint", provider="none; layers along the joint", contract="plate_joint_mesh_v1",
        direction=[int(v) for v in frame[0]], frame=[[int(v) for v in row] for row in frame],
        levels=[way * v for v in layered], toe_divisions=int(toe_divisions), largest_size=None if largest_size is None else float(largest_size),
        toe_sizes={name: t / divisions[t] for name, t in sorted(thickness.items()) if t in divisions},
        sizes=dict(smallest=min(flat), largest=max(flat), layer=max(b - a for a, b in zip(layered, layered[1:]))),
        unknowns=unknowns, least_angle=float(angle[worst]), least_angle_cell=worst + 1, reading_points=reading))


def _finite(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)) or not math.isfinite(value):
        raise InvalidVolumeMesh("stations must be finite numbers")
    return float(value)


def _tetrahedra(levels, picture, owner):
    """Nodes, positive tetrahedra and their plates. Nodes are numbered by level, then along the two axes of the section."""
    ny, nz = len(picture[0]), len(picture[1])
    i, j = (v.ravel() for v in np.meshgrid(np.arange(ny - 1), np.arange(nz - 1), indexing="ij"))
    corner = lambda a, b: (i + a) * nz + (j + b)  # noqa: E731
    # Each rectangle in two triangles over the diagonal from its first corner; columns in rising order in each.
    triangles = np.stack([np.column_stack([corner(0, 0), corner(0, 1), corner(1, 1)]),
                          np.column_stack([corner(0, 0), corner(1, 0), corner(1, 1)])], axis=1)
    columns, cells, plates = ny * nz, [], []
    for layer in range(len(levels) - 1):
        name = owner[layer].ravel()
        full = np.flatnonzero(name != None)  # noqa: E711
        a, b, c = np.moveaxis(triangles[full].reshape(-1, 3), 1, 0)
        low, high = layer * columns, (layer + 1) * columns
        cells.append(np.stack([np.column_stack([a + low, b + low, c + low, c + high]),
                               np.column_stack([a + low, b + low, b + high, c + high]),
                               np.column_stack([a + low, a + high, b + high, c + high])], axis=1).reshape(-1, 4))
        plates.append(np.repeat(name[full], 6))
    cells, plates = np.concatenate(cells), np.concatenate(plates)
    used = np.unique(cells)
    cells = np.searchsorted(used, cells)
    coordinates = np.column_stack([np.array(levels)[used // columns], np.array(picture[0])[used % columns // nz],
                                   np.array(picture[1])[used % nz]])
    edges = coordinates[cells[:, 1:]] - coordinates[cells[:, :1]]
    turned = np.einsum("ij,ij->i", np.cross(edges[:, 0], edges[:, 1]), edges[:, 2]) < 0
    cells[turned, 2], cells[turned, 3] = cells[turned, 3].copy(), cells[turned, 2].copy()
    return coordinates, cells, plates


def _edges(cells):
    pairs = np.sort(np.concatenate([cells[:, [a, b]] for a in range(4) for b in range(a)]), axis=1)
    return len(np.unique(pairs[:, 0] * (int(cells.max()) + 1) + pairs[:, 1]))


def _least_angles(x, cells):
    """The smallest angle between two faces of each tetrahedron, in degrees."""
    p = x[cells]
    normals = []
    for i in range(4):
        a, b, c = (p[:, j] for j in range(4) if j != i)
        normal = np.cross(b - a, c - a)
        away = np.einsum("ij,ij->i", normal, p[:, i] - a) > 0
        normal[away] *= -1
        normals.append(normal / np.linalg.norm(normal, axis=1)[:, None])
    cosine = np.max([-np.einsum("ij,ij->i", normals[i], normals[j]) for i in range(4) for j in range(i)], axis=0)
    return np.degrees(np.arccos(np.clip(cosine, -1, 1)))


def _reading_points(x, cells, toes, lines, divisions, stations, levels, filled, frame, way):
    """The points where method A reads, each with its distance to the nearest border between elements."""
    out = []
    p = None
    for (i, j), axis, sign, t, plate in toes:
        size = t / divisions[t]
        for station in stations:
            for share in READ_AT:
                point = np.array([station, lines[0][i], lines[1][j]])
                point[axis] += sign * share * t
                inward = np.zeros(3)
                # The empty side of the surface is where the corner has no material.
                other = 3 - axis
                inward[other] = _inward(filled, lines, (i, j), axis, sign)
                point += READ_DEPTH * inward
                row = dict(plate=plate, station=float(way * station), thicknesses=share,
                           point=[float(v) + 0.0 for v in point @ frame], inward=[int(v) for v in inward @ frame])
                out.append(row)
                if p is None:
                    p = x[cells]
                    low, high = p.min(axis=1), p.max(axis=1)
                near = np.flatnonzero(np.all((low <= point) & (high >= point), axis=1))
                found = _distance_to_borders(p[near], point, axis, other)
                if found is None or not levels[0] + SAME < station < levels[-1] - SAME:
                    row.update(inside=False, clearance=None)
                    continue
                row.update(inside=True, clearance=float(found / size))
                if found < LEAST_CLEARANCE * size * (1 - 1e-9):
                    _refuse("QUALITY_NOT_REACHED", f"the reading point {share:g} thicknesses from the toe on plate {plate} at {way * station:g} "
                            f"m is {found / size:.3f} element sizes from a border between two elements, below {LEAST_CLEARANCE:g}",
                            plate=plate, station=float(way * station), clearance=float(found / size))
    return out


def _inward(filled, lines, corner, axis, way):
    """Into the material from the surface beside a toe: -1 or 1 along the other section axis."""
    for layer in filled:
        a = corner[axis - 1] - (way < 0)
        b = corner[2 - axis]
        beside = [layer[(a, c) if axis == 1 else (c, a)] for c in (b - 1, b)]
        if beside[0] != beside[1]:
            return -1 if beside[0] else 1
    raise AssertionError("a toe without a surface")


def _distance_to_borders(p, point, axis, other):
    """From a point to the sides of its tetrahedron, without the side in the surface just outside it; None outside all."""
    best = None
    for corners in p:
        weights = np.linalg.solve(np.vstack([corners.T, np.ones(4)]), np.append(point, 1.0))
        if weights.min() < -1e-12:
            continue
        distances = []
        for k in range(4):
            a, b, c = corners[[m for m in range(4) if m != k]]
            if np.ptp([a[other], b[other], c[other]]) <= 1e-12 and abs(a[other] - point[other]) <= 2 * READ_DEPTH:
                continue
            normal = np.cross(b - a, c - a)
            distances.append(abs((point - a) @ normal) / np.linalg.norm(normal))
        here = min(distances)
        best = here if best is None else min(best, here)
    return best


# -- from arrays to an admitted mesh
def _publish(body, x, cells, cell_plate, cancel, metadata):
    from ._volume_validation import validate_cells
    exterior = validate_cells(x, cells, cancel=cancel, layers=True)
    owners, report = _cover(body, x, exterior)
    ids, rows = np.arange(1, len(exterior) + 1), np.arange(1, len(cells) + 1)
    metadata.update(source_kind="joined_plates", source_signature=body.signature, validation=report,
                    fingerprints=_fingerprints(x, cells, cell_plate, exterior, owners))
    mesh = VolumeMesh(x, cells, boundary_facets=exterior, boundary_ids=ids,
                      cell_groups={f"plate:{name}": rows[cell_plate == name] for name in sorted(set(cell_plate))},
                      boundary_groups=_named(owners, ids), face_owners=dict(zip(map(int, ids), owners)),
                      provenance=metadata, _cancel=cancel)
    if _cancelled(cancel):
        raise VolumeMeshingCancelled("cancelled before publication")
    return mesh


def _named(owners, ids):
    groups = defaultdict(list)
    for key, owner in zip(ids, owners):
        groups[f"plate:{owner.plate}"].append(key)
        groups[f"cut:{owner.plate}:{owner.side}" if owner.kind == "cut" else f"{owner.kind}:{owner.plate}"].append(key)
    return {name: np.array(groups[name]) for name in sorted(groups)}


def _fingerprints(x, cells, cell_plate, exterior, owners):
    """SHA-256 of connectivity with all names, and of the coordinates, on little-endian bytes."""
    names = json.dumps([FINGERPRINT_VERSION, list(map(str, cell_plate)), [[o.plate, o.kind, o.side] for o in owners]],
                       separators=(",", ":"))
    topology = hashlib.sha256(names.encode())
    for rows in (cells, exterior):
        topology.update(np.ascontiguousarray(rows, dtype="<i8").tobytes())
    return dict(version=FINGERPRINT_VERSION, connectivity=topology.hexdigest(),
                coordinates=hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest())


def _cover(body, x, exterior):
    """The surface of the body under every outer triangle, and a proof that the triangles cover every surface exactly once.

    The triangles of a surface all face its way, and the steps between them cancel except for a chain that runs exactly along the loops of the
    surface. Then the number of triangles over a point of its plane is the winding number of the loops: one on the surface, none beside
    it. All surfaces together close the body, and all tetrahedra are positive, so by the same argument in space they
    fill the body once: no gaps, no overlap, and nothing outside it.
    """
    size = float(np.linalg.norm(np.ptp(x, axis=0)))
    near = 4 * np.finfo(float).eps * np.maximum(size, np.abs(x).max(axis=0))   # rounding of the coordinates, along each axis
    p = x[exterior]
    turned = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(turned, axis=1)
    normal, middle = turned / area[:, None], p.mean(axis=1)
    of = np.full(len(exterior), -1)
    for number, surface in enumerate(body.surfaces):
        out = np.array(surface.normal)
        start = body.points[surface.loops[0][0]]
        rows = np.flatnonzero((normal @ out > 1 - 1e-9) & (np.abs((p - start) @ out).max(axis=1) <= np.abs(out) @ near))
        rows = rows[_inside(body.points, surface.loops, out, middle[rows])]
        if np.any(of[rows] >= 0):
            raise InvalidVolumeMesh("an outer triangle lies on two surfaces of the body")
        of[rows] = number
        beside = float(near[np.abs(out) < 1 - 1e-9].max())            # in the plane of the surface
        _along_loops(body, surface, x, exterior[rows], near)
        covered = float(area[rows].sum()) / 2
        round_it = sum(np.linalg.norm(body.points[a] - body.points[b]) for loop in surface.loops for a, b in zip(loop, [*loop[1:], loop[0]]))
        if abs(covered - sum(surface.area) / 2) > 1e-12 * surface.area[1] + beside * round_it:
            raise InvalidVolumeMesh(f"the area of a surface of plate {surface.plate} is not covered")
    if np.any(of < 0):
        raise InvalidVolumeMesh("an outer triangle lies on no surface of the body")
    volume = float(np.einsum("ij,ij->i", p[:, 0] - x[0], turned).sum()) / 6
    exact = sum(body.volume) / 2
    if abs(volume - exact) > 1e-12 * exact + float(np.abs(turned).sum(axis=0) @ near) / 2:
        raise InvalidVolumeMesh("the volume of the mesh is not that of the body")
    owners = [JointSurface(body.signature, int(n), body.surfaces[n].plate, body.surfaces[n].kind, body.surfaces[n].side) for n in of]
    return owners, dict(volume=volume, volume_bounds=list(body.volume), surfaces=len(body.surfaces), distance_allowed=float(near.max()))


def _inside(points, loops, normal, places):
    """Whether points in the plane of a surface lie inside its loops, by counting crossings."""
    drop = int(np.argmax(np.abs(normal)))
    u, v = [k for k in range(3) if k != drop]
    inside = np.zeros(len(places), dtype=bool)
    for loop in loops:
        for a, b in zip(points[list(loop)], points[[*loop[1:], loop[0]]]):
            if a[v] == b[v]:
                continue
            crosses = (a[v] > places[:, v]) != (b[v] > places[:, v])
            inside ^= crosses & (places[:, u] < (b[u] - a[u]) * (places[:, v] - a[v]) / (b[v] - a[v]) + a[u])
    return inside


def _along_loops(body, surface, x, triangles, near):
    """The open sides of the triangles run once along the loops of a surface, up to ``near`` along each axis."""
    steps = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    count = len(x)
    forward, backward = steps[:, 0] * count + steps[:, 1], steps[:, 1] * count + steps[:, 0]
    if len(np.unique(forward)) != len(forward):
        raise InvalidVolumeMesh("outer triangles of one surface do not fit together")
    left = steps[~np.isin(forward, backward)]
    a, b = x[left[:, 0]], x[left[:, 1]]
    taken = np.zeros(len(left), dtype=bool)
    for loop in surface.loops:
        for i, v in enumerate(loop):
            start, end = body.points[v], body.points[loop[(i + 1) % len(loop)]]
            way = end - start
            length = np.linalg.norm(way)
            way = way / length
            at, to = (a - start) @ way, (b - start) @ way
            on = np.all((np.abs(a - start - at[:, None] * way) <= near) & (np.abs(b - start - to[:, None] * way) <= near), axis=1)
            end = float(np.abs(way) @ near)
            rows = np.flatnonzero(on & (at >= -end) & (to <= length + end) & (to > at) & ~taken)
            rows = rows[np.argsort(at[rows], kind="stable")]
            ends = left[rows]
            if not len(rows) or abs(at[rows[0]]) > end or abs(to[rows[-1]] - length) > end or np.any(ends[1:, 0] != ends[:-1, 1]):
                raise InvalidVolumeMesh(f"the outer triangles do not follow the outline of a surface of plate {surface.plate}")
            taken[rows] = True
    if not taken.all():
        raise InvalidVolumeMesh(f"the outer triangles leave a gap in a surface of plate {surface.plate}")


def validate_plate_joint_mesh(mesh, body):
    """Check a mesh again against its body: cells, cover of every surface, owners, groups and fingerprints. Gives the report."""
    body = _joined(body)
    names = ("coordinates", "cells", "node_ids", "cell_ids", "boundary_facets", "boundary_ids", "node_groups", "cell_groups",
             "boundary_groups", "units", "geometry_order", "provenance", "face_owners")
    try:
        mesh = VolumeMesh(**{name: getattr(mesh, name) for name in names})
    except AttributeError as error:
        raise InvalidVolumeMesh("object does not implement the VolumeMesh protocol") from error
    if mesh.provenance.get("source_kind") != "joined_plates" or mesh.provenance.get("source_signature") != body.signature:
        raise InvalidVolumeMesh("the mesh was made from another body")
    owners, report = _cover(body, mesh.coordinates, mesh.boundary_facets)
    if [mesh.face_owners[int(key)] for key in mesh.boundary_ids] != owners:
        raise InvalidVolumeMesh("the owners of the outer triangles are not the surfaces under them")
    expected = _named(owners, mesh.boundary_ids)
    if set(expected) != set(mesh.boundary_groups) or any(
            set(map(int, expected[name])) != set(map(int, mesh.boundary_groups[name])) for name in expected):
        raise InvalidVolumeMesh("the boundary groups are not those of the surfaces")
    plate = np.full(len(mesh.cells), None, dtype=object)
    for name, ids in mesh.cell_groups.items():
        rows = np.isin(mesh.cell_ids, ids)
        if not name.startswith("plate:") or any(v is not None for v in plate[rows]):
            raise InvalidVolumeMesh("the cell groups must give every cell one plate")
        plate[rows] = name[len("plate:"):]
    _cells_in_plates(body, mesh.coordinates, mesh.cells, plate)
    if dict(mesh.provenance.get("fingerprints", {})) != _fingerprints(mesh.coordinates, mesh.cells, plate, mesh.boundary_facets, owners):
        raise InvalidVolumeMesh("the fingerprints are not those of the mesh")
    return report


def _cells_in_plates(body, x, cells, plate):
    """Every tetrahedron lies in the plate that it is named after."""
    near = 1e-12 * max(float(np.linalg.norm(np.ptp(x, axis=0))), float(np.abs(x).max()))
    corners = x[cells]
    found = np.zeros(len(cells), dtype=bool)
    for cell in body.cells:
        rows = np.flatnonzero((plate == cell.plate) & ~found)
        inside = np.ones(len(rows), dtype=bool)
        for loop in cell.faces:
            p = body.points[list(loop)]
            normal = sum(np.cross(a - p[0], b - p[0]) for a, b in zip(p[1:], p[2:]))
            normal = normal / np.linalg.norm(normal)
            inside &= ((corners[rows] - p[0]) @ normal).max(axis=1) <= near
        found[rows[inside]] = True
    if not found.all():
        raise InvalidVolumeMesh("a cell does not lie in one convex part of its plate")
