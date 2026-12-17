# Quadratic material cells

Use the [Python API](API.md) with `order="quadratic"` and the appropriate
[surface policy](GENERAL_SURFACE_POLICIES.md). This contract covers the
material-cell route. It does not certify every quadratic surface or beam.

## Provider integration as of 17 December 2026

The [qualification run on fff8df0](https://github.com/audunarn/ANYmesher/actions/runs/49996215162)
used ANYgeometry `f2393043`. The delivered owner API accepts
`query_prepared_material_boundary_chords(..., exact_stations=True)`.
ANYmesher requests it before allocating quadratic corners and again at
promotion. Sampling determines the parameters. The exact chord query
provides the once-rounded UV and XYZ rows. A cached receipt from a different
station mode must be refreshed. Linear requests retain ordinary sampling.

Each quadratic boundary side k has two ordered half-side references,
`2*k` and `2*k+1`, with a common midside. Preserve the owner's
`station_correspondence` in the issued proof. An empty correspondence
is valid when the stations are representable. Source transfer must
authenticate the original proof.

| Area | Evidence and remaining limits |
| --- | --- |
| Straight UV sides | [Direct and transferred Q8/T6](../tests/test_quadratic_material.py) and [plate assemblies](../tests/test_material_plate_assembly.py) passed, including the rotated and skewed fold fixtures. |
| Partial loops | Ordinary cap and opening checks passed. Strict bounds for `EllipticArc` and `CylinderIntersectionCurve` remain unavailable on affected fixtures. |
| Seam and web | The [circular seam](../tests/test_material_plate_rings.py) remains an expected refusal on `f2393043`. Both linear seam controls passed on candidate `aa536e6`. Quadratic seam support remains unverified. Sector endpoint incidence is experimental and off by default. |
| Preparation and transfer | The [exact clone route](ARCHITECTURE.md) needs provider support to retain lineage across temporary sheet declarations. Shared trim clearance alone does not certify spatial contact between incident faces. Identity maps alone confer no authority. |
| Split and reversed curves | The provider now handles retired split-arc controls and tracks authored reversal in memory. Reversal provenance is lost on document round-trip. |

## Owner contract

1. Distinguish T6 and Q8 from T3 and Q4. Require canonical corner-first ordering with one distinct shared midside per side. Inversion of a neighbor's orientation must reverse the endpoint order and preserve the midside ID.
2. Report source parameters for boundary midsides. Bind a quadratic side to the complete ordered source interval including its midpoint station and incident owners. Keep trim-loop orientation, periodic branch and material-region identity. Include both half intervals when checking boundary coverage.
3. Certify the actual quadratic reference map and physical approximation over the whole element. Account for the cross terms in serendipity Q8 and the quadratic triangle basis. Preserve the local approximation field, source binding and existing error ceiling. Point sampling and chord-only triangle decompositions are insufficient.
4. Reject folded maps, missing or repeated stations, inconsistent shared node rows, stale or mutated certificates and ambiguous periodic representatives. Retain cancellation and owner evidence through publication and two-model transport.

## ANYmesher integration status

The native and tensor generators supply corner topology and source UV.
The owner samples each half of every boundary side and the registry
shares its midpoint across incident faces. Interior midsides are evaluated
on the owner surface at the mean of the two corner UVs. For a straight
diagonal UV trim, unconstrained seed fractions are rounded to a binary
grid before owner sampling to reduce independent rounding of the two UV
coordinates. User divisions and owner-issued rows are never rounded by
this step. Exact collinearity and monotone side checks remain with the owner.

The mesher validates the physical mapping, then submits the complete
corner-first cells with interleaved boundary references. A single face
is promoted after its read-only corner evaluation and inside the retry
snapshot. A recognized resolution request can restore the registry and
rebuild the face. Multiple regions complete their common corner registry
before promotion. Whole-component retry on a late multi-region refusal
remains open. The preliminary corner mesh no longer needs a linear
approximation proof. The final owner proof is mandatory.

The final quality core keeps one row per element. Angle, aspect, warp
and neighbor growth use the corner polygon. The physical mapping test,
owner proof and publication checks use all six or eight nodes. The new
source-transfer code follows the interleaved half-side index when
checking station identities. Tests cover direct and cloned geometry,
post-publication tampering, cancellation and mixed policies on separate
regions. The original transfer failure in the historical section below concerns an earlier candidate.

The provider currently signals support by shipping its quadratic evaluator
module. This enables an attempt only. Older providers refuse quadratic
material requests. A public capability flag would remove the packaging
dependency. This route requires straight sides in UV. Curved
trim certificates, arbitrary connected material traces and full
multi-chart qualification remain open.

## Historical evidence

The dated requests and reproducers below describe earlier provider revisions.
Use the current integration section above for the active behavior. The old
requests, failures and proposed priorities are retained for traceability.

### R4 handoff for the geometry owner, 15 December 2026

### Original request and interface decision

**Please take only item 1 as the next new design task.** Continue the existing review and suite gates separately. Items 2–7 are in priority order for later planning.

1. **Exact rational station references for straight UV sides.** Offset openings fail even on an axis-aligned plate and a straight-sided opening on a NURBS patch. A required midside can have no exact binary64 UV representation.
2. **Plane-chart consistency for rotated and skewed bases.** Preserve the same station identity through the chart transformation so ordinary oriented plates can use the proof.
3. **Strict audit of adjacent rectangular trims.** This blocks strict admission of connected panels independently of cell order.
4. **Strict audit of rings and loops.** Resolve `curve_on_nurbs_pair_not_certified` for the supplied openings.
5. **Authenticated lineage across structural-only preparation.** Preserve the proof when preparing an attached boundary member without changing the surface.
6. **Curved trim sides on NURBS faces, including quadratic cells.** This needs a separate proof for the curved boundary and its element map.
7. **Implicit planar Coons webs.** Explicit Plane supports cover the immediate web cases.

**Quadratic interface confirmed.** For each source-bound quadratic side k, use two references indexed `2*k` and `2*k+1`, from corner k to midside k and then to the next corner, wrapping at the end. The index ranges are 0–5 for T6 and 0–7 for Q8. Keep corners first in connectivity. Both references must identify the same source edge and contiguous oriented intervals with one shared exact midside station.

For item 1, carry the true rational station separately from the rounded UV and XYZ rows. Certify their correspondence, the element map, shared stations, conforming partition and material coverage. Reject missing or inconsistent evidence. Please keep existing tolerances and strict gates. The first acceptance cases are the offset plate and patch, including a reversed traversal and a deliberately mismatched midpoint that must fail. Curved UV sides are outside this first request.

**Delivery confirmed.** ANYmesher has no dependency on `6698446`. We withdraw the combined snapshot’s 288-quad result from qualification. Keep strict oblique shells refused with the two incoming bounds (`b452d25`, `fcab948`) until the shared solver and elliptic bound are sound. No request to schedule that slice now. Leave `experimental_sector_endpoint_incidence()` off. We accept the default centred-web refusal with `ruling_count` (published 1, exact 0).

For split arcs, I recommend that the geometry split operation retire the replaced control role and retain provenance. Leave deletion of any authored point to the model author. ANYmesher will never delete it.

Please send the delivered revision hash once the independent reviews and full suites pass. We will recheck that revision with default settings against the R4 baseline `1372aae`, including partial loops, split arcs, quadratic transfer, oblique cuts and centred webs. The mixed snapshot is historical evidence only. We treat `8ef8d5c` as a development candidate with known station and curved-side refusals.

### Historical development snapshot results

The R4 baseline is `1372aae`. A disposable integration snapshot included
the committed elliptic bounds and support changes through `6698446`,
sector incidence from `329ebaa`, arc roles from `2bcd37d`, and the
quadratic and partial-loop worker sources as observed on 15 December.
This combination is a test input. It is not a released ANYgeometry
version. No sibling repository was edited.

| Case | Result on the development candidates |
| --- | --- |
| Partial loops | Both rounded slot queries and all three closed saddle, pierced and branch intersection plans returned successfully. |
| Quadratic material | Owner proofs and transfer passed on T6 and Q8. Strict quad-first produced 100 Q8s on a warped patch and 36 on a rational cone. |
| Oblique cuts | Withdrawn from qualification. The run depended on the parked ellipse-on-cylinder bound. |
| Centered web | Experimental incidence only. Default settings retain the ruling-count refusal. |
| Split arcs | With the unused original via point removed by the fixture author, strict generation published 255 Q8s, 112 T6s and 22 B3s. The mesher does not delete authored points. |

The individual changes and the combined snapshot were tested separately.
Recheck against the delivered integration revision before declaring the
dependencies closed. The reproductions below describe the earlier failures.

### Historical baseline findings in original order

| Priority | Geometry capability needed | Original behavior on R4 | Affected work |
| --- | --- | --- | --- |
| 1 | Certify partial material loops in bounded projection and intersection planning | Two slot queries and three connected assemblies refuse with `partial_trim_source` | Rounded slots, saddles, pierced tubes and branch windows |
| 2 | Certify literal T6 and Q8 source cells | `source_cell_complex.py` line 453 accepts only 3 or 4 IDs | Higher-order material-region elements, including trimmed rational patches |
| 3 | Repair strict spatial-index coverage of oblique cuts | The eight-sector shell has 24 `spatial_index_inconsistent` issues | Strict certification even for linear shells |
| 4 | Resolve sector-endpoint incidence consistently | Centered web on faces 3 and 10 gives one published ruling and zero exact rulings | Connected webs on a sector boundary |
| 5 | Resolve arc control ownership after splitting | Four vertex-face audit errors persist after isolating the old control | Strict certification of split arc models |

These original gaps do not prevent
ordinary supported Q8/T6 shells, split-edge sizing or B3 station sharing.
Performance improvements are useful separately. A faster projection
cannot supply a missing material proof.

### How to verify the owner changes

Run the direct geometry checks below against each candidate, before
calling the mesher. Confirm positive material membership and incident
owner identities on the intended cases, and rejection of ambiguous,
out-of-material and stale inputs. Check adjacent sectors with both edge
orientations. A green test that explicitly expects a refusal only checks
that the refusal reaches the caller. It does not show successful generation.

The read-only probe in the sweep evidence folder is `test_owner_status.py`.
It uses the ANYmesher test builders, records decisions in `owner.json`
and checks that all seven decisions were captured. The recorded results
are in `ownerBase/owner.json` and `ownerPerf/owner.json`. The cell-arity
restriction was checked directly in both providers. The required cell
contract, adversarial checks and model builders follow below.

### Original transfer failure for item 2

The candidate in wt-quadratic was tested with a singleton bilinear
NURBS patch, warp 0.1, target 0.5, geometry error 0.01, quadratic
all-quad, structural preparation disabled. After the fresh Q8 proof,
source transfer raised `source transfer shared station has different
global node IDs` at prepared_material_source_transfer.py line 630.

At line 628 the candidate indexes the corner-first cell.node_ids with
a half-side endpoint index. Use the same interleaved side traversal
as source_cell_complex. For half-side h and offset j, let
k = (h+j) modulo the node count. For a quadratic cell the stored index
is floor(k/2) + (k modulo 2) times the corner count. Keep the linear
rule for T3/Q4. Exercise adjacent sides of one cell, incident cells,
opposite edge uses, both polynomial orders and distinct source and
prepared models. Check for consistent station identities at each
endpoint and midside, and preserve refusal of conflicting IDs.

### Earlier integration boundary

ANYgeometry ff37b48 and bdfb23b both require three or four literal node IDs per material cell in `src/anygeometry/source_cell_complex.py`, function `certify_source_cells`. This is a restriction on finite element connectivity. A quadratic NURBS support can already have linear elements. A linear geometry receipt does not cover six-node or eight-node connectivity.

ANYmesher passes full UV, XYZ, node IDs and boundary intervals to the owner from `MaterialRegionBinding.certify_curvilinear_published` in `src/anymesher/_material_region_binding.py`. Publication requires a fresh owner check on those literal rows. Serialization, a geometry clone and a higher-order promotion cannot inherit an old binding.

### Separate R4 dependency for webs on sector boundaries

The centered-web case in `tests/test_planar_imprint.py` places a radius-one
eight-sector cylinder along Z, an X = 0 web, and a square plate at Z = 0
with a square central opening. The cylinder has radial direction (1, 0, 0).
Use `plan_intersections` with all authored faces and CONNECT intent before
attempting any meshing.

On bdfb23b, the legacy parallel plane/cylinder certificate for faces 3 and
10 reports one published ruling and zero exact rulings. The local ff37b48
preparation completes. The geometry owner needs to reconcile sector
endpoint inclusion between the published and exact paths. Verify that
each physical interval has the right incident owners at the shared sector
endpoint, including opposite orientations and offsets on either side of
the endpoint. Keep the ruling-count refusal if the owner cannot establish
the interval. ANYmesher must not move the web or reinterpret the tolerance
to obtain a mesh.

The regression compares the public request with the owner plan. When
the plan refuses, the test requires the same cause and an unchanged model.
When the plan succeeds, the test requires four plate regions, all Q8 cells,
shared web stations and no quality warnings. A refusal check provides no
evidence of mesh generation on that provider.


### Exact cut edges and strict spatial bounds

The independently authored cylinder in `tests/test_oblique_strip.py`
has eight sectors of radius one along Z. The lower plane is z = 0.25y
and the upper plane is z = 3 + 0.5x. Both cuts use exact EllipticArc
edges. The ff37b48 and bdfb23b full source audits each return 24
SPATIAL_INDEX_INCONSISTENT issues. The mesher can construct the shell
under ordinary validation. Strict mode propagates the failed source audit.

ANYgeometry needs conservative bounds for the full affine ellipse interval
and its incident trimmed faces in the spatial index, including extrema on
reversed and wrapped intervals. Exercise the full source audit before and
after index rebuild. Keep the current strict refusal until the source
passes. This dependency applies to linear meshes too.

For the separate saddle case, the exact upper rim intersects the unit
cylinder with y² + (z − 2)² = 2.25 on the positive branch. At one third
of the first sector, ff37b48 bounded projection returned a distance of
9.89e-10 despite a zero residual through Cylinder.local_uv and evaluate.
A source-station projection that preserves exact incidence and the bounded
branch would avoid that discrepancy. For registered rim stations on a
simple sweep, the mesher can instead invert the known position, check a
machine-precision round trip and ask the owner to evaluate the bound chart
with `require_material=True`. The returned coordinates must match. A failed
owner decision stops this path.

The R4 partial saddle domain accepts these exact boundary checks but
reports `partial_trim_source` when asked to certify general interior UV
membership with the same evaluator. ANYgeometry needs to admit or diagnose
this partial material loop with a complete source certificate. Interior
corners and final interior midsides in ANYmesher use the owner's bounded
face projections. Support evaluation alone cannot certify material.

#### Connected saddle reproduction

Use `_oblique_shell(saddle=True)` from `tests/test_oblique_strip.py`. Apply
`plan_intersections(m, tuple(m.faces), policy="connect")` to the eight
authored faces. On bdfb23b, faces 1 and 2 fail during coplanar arrangement
with `partial_trim_source`. This happens before meshing, including on
models with explicit shared generator edges. The owner needs to bind the
partial loop containing a CylinderIntersectionCurve to its admitted
source certificate, including reversed uses and the periodic seam.
Check that the plan retains the eight shared generators and does not add
duplicate incidences. On ff37b48, the same graded Q8 assembly retains
every shared endpoint and midside on both incident owners. The single
sector works on both providers. Its success does not certify the closed
assembly.

### R4 material membership for an interior pipe cutout

Use _pierced() from tests/test_nonplanar_openings.py. Its hole has four
CylinderIntersectionCurve intervals, with left_square and right_square
parameterizations at the two tangencies. The independent call
`m.project_to_face_many(min(m.faces), [(cos(pi/8), sin(pi/8), 1.)])`
queries an interior shell point below the cutout. On bdfb23b it raises
`partial_trim_source`. This prevents the bounded interior projections
needed to promote the sector to Q8 or T6. The three linear policies
can mesh this single sector.

For _pierced(closed=True), the independent call
`plan_intersections(m, tuple(m.faces), policy="connect")` gives the same
refusal for faces 1 and 2 before generation. Extend the owner's admitted
partial-loop certificate to this closed trace. Verify both tangencies,
the inside-hole point at the same angle and z = 1.6, reversed uses,
the material query at z = 1, and the shared generators of the closed
assembly. Require consistency between chart evaluation, bounded projection
and intersection planning. Keep refusals for ambiguous and stale sources.
This membership work is separate from the T6/Q8 source-cell proof above.

The same independent plan also refuses _branch_window(closed=True)
with partial_trim_source. Include its two generator edges and the
ordered upper and lower branches in the owner regression. Single-sector
generation succeeds on this model. The mixed-family, two-owner beam
expectations are in tests/test_nonplanar_mixed.py.

### Rounded axial slots with straight flanks

In tests/test_graded_slots.py, use _slots(LONG) and _slots(PAIR). Each
slot joins straight generators to two CylinderIntersectionCurve caps
with both_sine regularization. Two source uses run backwards.
The owner query
`m.project_to_face_many(min(m.faces), [(cos(pi/8), sin(pi/8), .6)])`
is below all openings. On bdfb23b both models return partial_trim_source.
Include both tangencies of each cap, the narrow material between the
paired slots and the reversed edge intervals in the membership proof.
Linear shells with boundary beams already mesh on both revisions.
Quadratic shell generation for these slots succeeds locally on ff37b48.

### Strict audit after splitting an arc

Use `_split_joint("trimmed")` in `tests/test_split_surface_joint.py`.
The original high rim is split at source parameter 0.55. In the fixture
the original via point (vertex 6) remains on the replaced arc. The full
audit reports one vertex-edge T junction and six vertex-face issues.
Retaining a user-authored point can be appropriate. Clarify who owns
retirement of an unreferenced user point without deleting authored data.

The second issue persists when the unused original point is removed in a
disposable model after checking that it has no edge uses. Both new via
points (14 and 15) have a single arc control use and no endpoint uses.
The owner reports `mixed` and four vertex-face issues remain. The same
physical seam authored as two arcs from the start reports `curve_control`
and passes strict audit. Both R4 branches produced identical role reports.

Review `GeometryModel.vertex_role` and the control-only test in
`strict_audit.py` together. Distinguish construction plus control use
from genuine mixed topological use. Preserve the error for an actual
unshared vertex and for a control that also serves as an endpoint.
Compare directly authored and split arcs in both orientations, including
save and reload. ANYmesher must leave the input and the strict audit intact.
