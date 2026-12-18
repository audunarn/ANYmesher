"""Canonical target-size boundary stations for planar quad domains."""
from __future__ import annotations
from dataclasses import dataclass, field
from math import ceil, floor, isfinite
from numbers import Integral
from types import MappingProxyType
from typing import Iterable, Mapping, Sequence
from anygeometry.model import GeometryModel
from anygeometry.curves import Arc, Straight
from ..errors import MeshError
from ..refinement import SizeField
from ..seeding import (
    _apply_face_boundary_minimums, _apply_face_shape_minimums,
    edge_demand, edge_distribution, solve_seeding,
)
from .domain import (ConicalQuadDomain, CylindricalQuadDomain, ParametricQuadDomain,
                     PlanarQuadDomain, Vec3)
from .ring_stations import ring_station_parameters

@dataclass(frozen=True, order=True)
class BoundaryStationKey:
    kind: str
    entity_id: int
    ordinal: int = 0
    divisions: int = 0

@dataclass(frozen=True)
class BoundaryStation:
    key: BoundaryStationKey
    parameter: float
    vertex_id: int | None
    position: Vec3

@dataclass(frozen=True)
class BoundaryStationRegistry:
    model_id: str
    revision: int
    target_size: float
    divisions: Mapping[int, int]
    chains: Mapping[int, tuple[BoundaryStation, ...]]
    # Edges whose stations lie on the shared rings of trimmed cylinder faces.
    ring_edges: frozenset[int] = frozenset()
    graded_faces: frozenset[int] = frozenset()
    strip_faces: frozenset[int] = frozenset()
    cut_grids: Mapping = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "cut_grids", MappingProxyType(dict(self.cut_grids)))
        object.__setattr__(self, "divisions", MappingProxyType(dict(self.divisions)))
        object.__setattr__(self, "chains", MappingProxyType(dict(self.chains)))

    @classmethod
    def for_domains(
        cls,
        geometry: GeometryModel,
        domains: Iterable[PlanarQuadDomain],
        target_size: float,
        *,
        size_field: SizeField | None = None,
        overrides: Mapping[int, int] | None = None,
        _canonical_stations: Mapping[int, Sequence[float]] | None = None,
        _independent_refined_counts: bool = False,
        _adaptive_independent_counts: bool = False,
        _transition_budget: int = 0,
        _all_quad_faces: frozenset[int] = frozenset(),
        _prefer_cylindrical_grid: bool = False,
        _annular_growth_limit: float = 1.5,
        _ring_stations: bool = True,
        _cancellation_check=None,
    ) -> "BoundaryStationRegistry":
        domains = tuple(domains)
        if not domains:
            raise MeshError("boundary station registry needs at least one domain")
        for domain in domains:
            domain.assert_current(geometry)
        edge_ids = sorted({edge_id for d in domains for loop in (d.edge_uses, *d.hole_edge_uses) for edge_id, _ in loop})
        field = size_field if size_field is not None else SizeField(geometry, float(target_size))
        if abs(float(field.target_size) - float(target_size)) > 1.0e-12 * max(1.0, abs(float(target_size))):
            raise MeshError("provided size field target_size differs from registry target_size")
        selected_overrides = {
            int(edge_id): count for edge_id, count in (overrides or {}).items()
            if int(edge_id) in edge_ids
        }
        for edge_id, count in selected_overrides.items():
            if isinstance(count, bool) or not isinstance(count, Integral) or count < 1:
                raise MeshError(f"edge {edge_id} override must be a positive integer division count")
        # Private opt-in: pin exact nonuniform station parameters on selected
        # edges (owner-certified member carrier stations).  Absent the option,
        # every route keeps its existing seeding behaviour unchanged.
        canonical_stations: dict[int, tuple[float, ...]] = {}
        for raw_edge_id, raw_parameters in (_canonical_stations or {}).items():
            edge_id = int(raw_edge_id)
            if edge_id not in edge_ids:
                raise MeshError(
                    f"canonical station override references unknown edge {edge_id}"
                )
            parameters = tuple(float(value) for value in tuple(raw_parameters))
            if (
                len(parameters) < 2
                or parameters[0] != 0.0
                or parameters[-1] != 1.0
                or any(not isfinite(value) for value in parameters)
                or any(not 0.0 <= value <= 1.0 for value in parameters)
                or any(second <= first for first, second in zip(parameters, parameters[1:]))
            ):
                raise MeshError(
                    f"edge {edge_id} canonical stations must be increasing finite "
                    "parameters from 0 to 1"
                )
            if edge_id in selected_overrides and int(selected_overrides[edge_id]) != len(parameters) - 1:
                raise MeshError(
                    f"edge {edge_id} division override conflicts with its canonical stations"
                )
            canonical_stations[edge_id] = parameters
        curved_edges = {
            edge_id for domain in domains if isinstance(domain, CylindricalQuadDomain)
            for loop in (domain.edge_uses, *domain.hole_edge_uses)
            for edge_id, _ in loop
            if isinstance(geometry.edges[edge_id].curve, Arc)
        }
        # A source arc just longer than one requested interval must advance
        # to two spans. Rounded edge demand otherwise holds the same Q8 arc
        # approximation at adjacent resolutions (the RA1 deck plateau).
        curved_minimums = {}
        for edge_id in curved_edges:
            if edge_id in selected_overrides:
                continue
            demand = edge_demand(geometry, edge_id, field)
            if 1e-12 < demand-floor(demand) <= 0.1:
                curved_minimums[edge_id] = ceil(demand - 1e-12)
        ring_edges: frozenset[int] = frozenset()
        if _adaptive_independent_counts:
            # Irregular quad fronts do not require opposite mapped sides to
            # carry equal counts. Size each source edge in physical units and
            # retain one canonical chain for every incident face.
            counts = {
                edge_id: max(1, int(round(edge_demand(geometry, edge_id, field))),
                             curved_minimums.get(edge_id, 1))
                for edge_id in edge_ids
            }
            counts.update({edge_id: int(count) for edge_id, count in selected_overrides.items()})
            if _ring_stations and field.is_uniform:
                rings = ring_station_parameters(
                    geometry, domains, float(target_size),
                    skip=frozenset(selected_overrides) | frozenset(canonical_stations),
                    cancellation_check=_cancellation_check)
                canonical_stations.update(rings)
                ring_edges = frozenset(rings)
        elif _independent_refined_counts and not field.is_uniform:
            # The quad-first seed can transition between unequal opposite
            # boundary counts. Mapped-face equalities otherwise carry a local
            # shared-edge refinement all the way to remote exterior edges.
            counts = {
                edge_id: max(1, int(round(edge_demand(geometry, edge_id, field))),
                             curved_minimums.get(edge_id, 1))
                for edge_id in edge_ids
            }
            if curved_minimums:
                # Match uniform face-local station balance around a newly
                # split narrow source arc, without propagating a local zone's
                # counts around the whole connected assembly.
                affected = [geometry.faces[domain.face_id] for domain in domains
                            if isinstance(domain, CylindricalQuadDomain)
                            and any(edge_id in curved_minimums
                                    for edge_id, _ in domain.edge_uses)]
                demands = {edge_id: edge_demand(geometry, edge_id, field)
                           for edge_id in edge_ids}
                _apply_face_boundary_minimums(
                    affected, desired=counts, demands=demands,
                    maximum_step_ratio=1.2,
                )
                _apply_face_shape_minimums(affected, desired=counts, demands=demands)
            counts.update({edge_id: int(count) for edge_id, count in selected_overrides.items()})
        else:
            seeding = solve_seeding(geometry, size_field=field, edge_ids=edge_ids,
                                    overrides=selected_overrides,
                                    minimum_divisions=curved_minimums)
            counts = dict(seeding.divisions)
            # Mapped opposite-side equalities only make sense when each mapped
            # side is a single source edge.  A face whose declared corners
            # group several edges into one side (e.g. an L-shaped polyline
            # face) would otherwise force one short edge to carry the whole
            # opposite chain, fanning thin slivers off it.  Relax that only on
            # edges owned exclusively by quad-first faces, so any legacy
            # neighbour keeps its own seeding contract.
            quad_faces = {int(domain.face_id) for domain in domains}
            composite = {face_id for face_id in quad_faces
                         if _has_composite_mapped_side(geometry, face_id)}
            for edge_id in edge_ids:
                if edge_id in selected_overrides:
                    continue
                users = {int(face) for face in geometry.faces_using_edge(edge_id)}
                if users and users <= quad_faces and users & composite:
                    counts[edge_id] = max(
                        1, int(round(edge_demand(geometry, edge_id, field))),
                        curved_minimums.get(edge_id, 1),
                    )
        grid, strips, lattices = {}, {}, {}
        grid_domains = (CylindricalQuadDomain, ConicalQuadDomain, ParametricQuadDomain)
        candidates = ({d.face_id for d in domains}
                      if _prefer_cylindrical_grid else _all_quad_faces)
        if _adaptive_independent_counts and candidates and any(
                type(d) in grid_domains and d.face_id in candidates for d in domains):
            from ._graded_grid import graded_grid
            from .seed import _FINE_CANDIDATE_BUDGET
            grid, strips, lattices = graded_grid(
                geometry, domains, candidates, field,
                set(selected_overrides) | (set(canonical_stations) - ring_edges),
                _FINE_CANDIDATE_BUDGET, _cancellation_check, growth_limit=_annular_growth_limit)
            # Only replace automatically proposed rings. Explicit protections
            # have already excluded their entire connected component.
            ring_edges = ring_edges.difference(strips, grid)
            canonical_stations.update(strips)
            canonical_stations.update(grid)
        if (_transition_budget and _adaptive_independent_counts and not candidates
                and not selected_overrides and not canonical_stations and not field.is_uniform):
            from ._surface_grid import local_transition
            from .seed import _FINE_CANDIDATE_BUDGET
            grid, lattices = local_transition(
                geometry, domains, field, min(_transition_budget, _FINE_CANDIDATE_BUDGET),
                _cancellation_check)
            canonical_stations.update(grid)
        for edge_id, parameters in canonical_stations.items():
            counts[edge_id] = len(parameters) - 1
        if _all_quad_faces:
            fixed = set(selected_overrides) | set(canonical_stations)
            requested = counts.copy()
            _balance_quad_parity(domains, _all_quad_faces, counts, fixed)
            if _adaptive_independent_counts:
                _prefer_split_chains(geometry, domains, _all_quad_faces, counts, fixed, requested, uniform=field.is_uniform)
        chains: dict[int, tuple[BoundaryStation, ...]] = {}
        for edge_id in edge_ids:
            edge = geometry.edges[edge_id]
            divisions = int(counts[edge_id])
            if edge_id in canonical_stations:
                params = canonical_stations[edge_id]
            else:
                interior = tuple(float(v) for v in edge_distribution(geometry, edge_id, divisions, field))
                params = (0.0, *interior, 1.0)
            xyz = geometry.sample_edge(edge_id, params)
            stations: list[BoundaryStation] = []
            for ordinal, (parameter, point) in enumerate(zip(params, xyz)):
                if ordinal == 0:
                    key = BoundaryStationKey("vertex", int(edge.start))
                    vertex_id = int(edge.start)
                elif ordinal == divisions:
                    key = BoundaryStationKey("vertex", int(edge.end))
                    vertex_id = int(edge.end)
                else:
                    key = BoundaryStationKey("edge", int(edge_id), ordinal, divisions)
                    vertex_id = None
                stations.append(BoundaryStation(key, parameter, vertex_id, tuple(map(float, point))))
            chains[edge_id] = tuple(stations)
        result = cls(
            str(geometry.model_id), int(geometry.revision), float(target_size),
            {eid: int(counts[eid]) for eid in edge_ids}, chains, ring_edges,
            frozenset(d.face_id for d in domains if d.edge_uses[0][0] in grid),
            frozenset(d.face_id for d in domains if d.edge_uses[0][0] in strips), lattices,
        )
        for domain in domains:
            domain.assert_current(geometry)
        return result

    @classmethod
    def for_domain(
        cls,
        geometry: GeometryModel,
        domain: PlanarQuadDomain,
        target_size: float,
        *,
        size_field: SizeField | None = None,
    ) -> "BoundaryStationRegistry":
        return cls.for_domains(geometry, (domain,), target_size, size_field=size_field)

    def loop_stations(self, domain: PlanarQuadDomain, loop_uses: tuple[tuple[int, bool], ...]) -> tuple[BoundaryStation, ...]:
        self._check_domain(domain)
        out: list[BoundaryStation] = []
        for edge_id, forward in loop_uses:
            if int(edge_id) not in self.chains:
                raise MeshError("boundary registry is missing a loop edge")
            chain = self.chain(int(edge_id), forward)
            out.extend(chain[:-1])
        if len(out) < 3:
            raise MeshError("loop boundary has fewer than three stations")
        return tuple(out)

    def outer_stations(self, domain: PlanarQuadDomain) -> tuple[BoundaryStation, ...]:
        return self.loop_stations(domain, domain.edge_uses)

    def hole_stations(self, domain: PlanarQuadDomain, index: int = 0) -> tuple[BoundaryStation, ...]:
        index = int(index)
        if index < 0 or index >= len(domain.hole_edge_uses):
            raise MeshError(f"domain has no hole {index}")
        return self.loop_stations(domain, domain.hole_edge_uses[index])

    def all_loop_stations(self, domain: PlanarQuadDomain) -> tuple[BoundaryStation, ...]:
        out: list[BoundaryStation] = []
        out.extend(self.outer_stations(domain))
        for index in range(len(domain.hole_edge_uses)):
            out.extend(self.hole_stations(domain, index))
        return tuple(out)

    def _check_domain(self, domain: PlanarQuadDomain) -> None:
        if domain.model_id != self.model_id or domain.revision != self.revision:
            raise MeshError("domain and boundary registry are from different geometry revisions")

    def assert_current(self, geometry: GeometryModel) -> None:
        if str(geometry.model_id) != self.model_id or int(geometry.revision) != self.revision:
            raise MeshError("source geometry changed after boundary-station capture")

    def edge_divisions(self, edge_id: int) -> int:
        return int(self.divisions[int(edge_id)])

    def chain(self, edge_id: int, forward: bool = True) -> tuple[BoundaryStation, ...]:
        chain = self.chains[int(edge_id)]
        return chain if forward else tuple(reversed(chain))

    def face_stations(self, domain: PlanarQuadDomain) -> tuple[BoundaryStation, ...]:
        if domain.model_id != self.model_id or domain.revision != self.revision:
            raise MeshError("domain and boundary registry are from different geometry revisions")
        out: list[BoundaryStation] = []
        for edge_id, forward in domain.edge_uses:
            chain = self.chain(edge_id, forward)
            out.extend(chain[:-1])
        if len(out) < 3:
            raise MeshError("face boundary has fewer than three stations")
        return tuple(out)


def _has_composite_mapped_side(geometry: GeometryModel, face_id: int) -> bool:
    """True when solve_seeding would equate a side made of several edges."""
    face = geometry.faces[int(face_id)]
    if len(face.corners) != 4 or face.holes:
        return False
    return any(len(side) != 1 for side in face.sides())


def _split_chart_chains(geometry, domain, *, graded):
    """Supported boundaries for a coarse seed with exact fine stations.

    Cone arcs need not be straight in the chart. The coarse chord is only
    used to propose cells. Each child uses the actual registry midpoint.
    """
    if graded and type(domain) is ParametricQuadDomain:
        allowed = (Straight,)
    elif type(domain) is PlanarQuadDomain or (
            graded and type(domain) in (CylindricalQuadDomain, ConicalQuadDomain)):
        allowed = (Straight, Arc)
    else:
        return False
    return all(type(geometry.edges[e].curve) in allowed
               for loop in (domain.edge_uses, *domain.hole_edge_uses) for e, _ in loop)


def _prefer_split_chains(geometry, domains, hard_faces, counts, fixed, requested, *, uniform=True):
    """Enable coarse refinement without disturbing other owners or parity.

    Compare the parity solution with rounding each original count up to
    even. Switch a whole group or none, so no edge grows twice and no
    ineligible neighbor loses its existing station or parity constraints.
    """
    users = {}
    eligible = set()
    even = {e: n + n % 2 for e, n in requested.items()}
    changes = {}
    for domain in domains:
        face = domain.face_id
        edges = {e for loop in (domain.edge_uses, *domain.hole_edge_uses) for e, _ in loop}
        changes[face] = {e for e in edges if counts[e] != even[e]}
        for e in changes[face]:
            users.setdefault(e, set()).add(face)
        if (face in hard_faces and not changes[face] & fixed
                and (len(domain.edge_uses) != 4 or domain.hole_edge_uses or not uniform)
                and _split_chart_chains(geometry, domain, graded=not uniform)):
            eligible.add(face)
    blocked = list(changes.keys() - eligible)
    while blocked:
        for e in changes[blocked.pop()]:
            for neighbor in users[e] & eligible:
                eligible.remove(neighbor)
                blocked.append(neighbor)
    for e in {e for face in eligible for e in changes[face]}:
        counts[e] = even[e]


def _balance_quad_parity(domains, hard_faces, counts, fixed):
    """Solve boundary parity over GF(2), adding at most one station per free edge.

    Shared edges are one variable across faces. Reversed uses and holes count
    identically. Repeated uses of the same edge cancel in a parity equation.
    """
    pivots = {}
    for domain in sorted(domains, key=lambda d: d.face_id):
        if domain.face_id not in hard_faces:
            continue
        odd = set()
        for loop in (domain.edge_uses, *domain.hole_edge_uses):
            for edge, _ in loop:
                odd.symmetric_difference_update((edge,))
        rhs = sum(counts[e] for e in odd) % 2
        free = odd - fixed
        while free:
            pivot = min(free)
            if pivot not in pivots:
                pivots[pivot] = free, rhs
                break
            row, bit = pivots[pivot]
            free ^= row
            rhs ^= bit
        else:
            if rhs:
                raise MeshError(f"all-quad boundary parity conflicts with fixed stations near face {domain.face_id}")
    extra = set()
    for pivot in sorted(pivots, reverse=True):
        row, rhs = pivots[pivot]
        if len(extra & row) % 2 != rhs:
            extra.add(pivot)
    for edge in extra:
        counts[edge] += 1
