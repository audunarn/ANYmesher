# Surface element policies

Use the [hybrid result API](API.md#generate-and-inspect-a-surface) for a model default and optional source-face overrides.
Leaving both arguments unset preserves legacy route selection. Supplying only
overrides selects `quad-first` as the default for the other selected faces.

```python
from anymesher import generate_hybrid_mesh_result

result = generate_hybrid_mesh_result(
    model,
    face_ids=[deck, web, flange],
    target_size=0.5,
    order="quadratic",
    element_policy="quad-first",
    face_element_policies={web: "triangle-only", flange: "all-quad"},
    certification_mode="strict",
)
report = result.mesh.hybrid_diagnostics["element_policy"]
print(report["fallback_faces"], report["faces"])
```

| Selection | Published cells | Refusal and fallback |
| --- | --- | --- |
| all-quad | Q4 or Q8 | Reject remaining triangles, including those introduced by repair. |
| quad-first | Q4/T3 or Q8/T6 | A recoverable front or quad quality failure can trigger a native triangle retry. A face with no quads is reported even when the entire selection is triangular. |
| triangle-only | T3 or T6 | Use native triangulation without recombination. This is an ordinary selection. |

Use automatic strategy selection with these options. A conflicting explicit method,
legacy quad face selector or unselected override is an error. A quality retry
retains element order, caller quality checks and certification. Failure of the
triangle candidate ends the request. The diagnostic area fraction uses physical
corner triangles, splitting quads along the first-to-third diagonal. It measures
chordal coverage, not integrated curved area.

## Construction and limits

Shared edges use a canonical station order. Mixed calls pin common counts before
seeding. For all-quad patches, the station registry solves the even-boundary
condition over GF(2) using flexible edges. A fixed odd count is impossible since
four times the cell count equals twice the internal edge count plus the boundary
edge count. Even parity alone does not guarantee a quality mesh.

Uniform planar patches may use a transfinite grid on four compatible sides or
a rectilinear grid on aligned concavities and holes. For adaptive all-quad
requests on planar polygons with lines and circular arcs, the registry can
round flexible source counts up to even. This decision applies across shared chains
and leaves pinned counts and neighboring grids intact.

When each chain has an even number of segments, a coarse triangulation uses
every second boundary station. Each triangle supplies three quads. The inserted
boundary points come from the original registry, including hole loops. Adjacent
triangles share an interior midpoint. The center starts at the centroid and
can move inside the triangle if needed to meet the same quad quality limits.
The route reports `triangle-split` in
`mesh.hybrid_diagnostics["front"]["faces"][face]["seed_triangulation_backend"]`.
A quality refusal discards the entire proposed split before the ordinary
triangular seed is built. Graded planar, cylindrical, conical and
straight-edged parametric charts sample the physical size field at twice
the requested spacing for the coarse triangulation. Subdivision restores the local scale. When a size transition
would produce an invalid child, up to six damped relaxation steps move only
coarse interior vertices. The same quality checks apply after relaxation.
Explicit interior cuts retain their dedicated seed path.

Curved sides retain their registered intermediate stations even where a
coarse chord leaves the source curve. On planar arcs, candidates are first
placed along the material-side normal of a pair of intervals. The loop
orientation and whether the loop is a hole determine the normal. Clearance
uses the fine boundary. Interior candidates must lie inside both the fine
and coarse material polygons. No boundary station is moved. The coarse
triangle is a construction aid and grants no material-cell certification.

## Trimmed surfaces and periodic assemblies

For an owner-qualified cylindrical, conical or parametric four-sided chart,
the all-quad policy can interpolate the four registered chains when opposite
counts agree. It checks the orientation and quality of every chart cell.
A cylinder without a FaceUse can use structural preparation to declare a
temporary sheet on a detached model. An explicit front-only request still
requires an existing owner.

Orthogonal trims and openings can use a logical grid in a planar or unrolled
cylindrical chart. Each boundary interval advances one grid step. New interior
points interpolate between fixed stations in each column. This spreads changes
in circumferential spacing across several rings near a notch. The grid is
declined if the boundary walk cannot close, stations collide, a hole does
not fit or the resulting perimeter differs from the registered loops.
The published method for this seed is `chart-grid`. A periodic cylinder uses
the model's shared edges across several qualified faces, including where a
cutout crosses the reference seam. No coincident positions are welded.

With spatial grading, compatible cylindrical sectors share axial
levels across each common generator. The mesher samples the physical size
field and integrates reciprocal spacing along each chart axis between trim
vertices. It takes the finest demand across a row or column. This can add
elements outside the refinement zone. Angular stations remain local to a
sector unless it shares the corresponding arc. Interior grid points use
the actual nonuniform levels, including around holes.

This proposal requires orthogonal trims, compatible chart coordinates and
free station counts throughout the connected component. Locked stations,
excessive aspect ratios
or an oversized grid retain the existing adaptive route. The proposal
does not change the source topology or the owner's certification rules.

If coarse triangle relaxation leaves unacceptable children in a graded
chart or planar arc subdivision, the mesher can move interior points of
a detached candidate. It keeps every registered boundary row fixed.
It first moves nodes incident to failed cells, then tries a bounded
neighborhood relaxation. A failed repair discards the candidate.
The same shape repair is used for subdivided planar joint regions.
Chart checks precede physical mapping and cannot establish physical
quality on their own.

The tests in `tests/test_quad_chart_construction.py` exercise the two orders,
local sizing, a cylinder with two openings, a rotated eight-sector assembly,
per-face policies and strict certification. These cases do not establish
support for every freeform trim, singular pole or periodic parameterization.

## Pairing and material cells

For triangular seeds the all-quad policy uses Edmonds' blossom algorithm to
seek a perfect matching across admissible triangle pairs, including odd cycles.
Protected sides cannot be removed. Only a complete matching is committed.
A failed match rules out this particular pairing graph. Front recovery can
still change the triangulation. The method does not optimize total pair cost
or guarantee all-quad output for every quadrangulable region. See
`tests/test_quad_construction.py`.

On linear NURBS material, the policy dispatcher uses the existing owner-bound
tensor and constrained material routes. Tensor admission is checked per eligible
face. A triangle-only face bypasses tensor construction. The final policy checks
still apply if a tensor was declined. Explicit quad worker options retain their
existing method lock. Arbitrary multichart
decomposition and all-quad construction for every feasible topology remain open.
See [quadratic material integration requirements](QUADRATIC_MATERIAL_CONTRACT.md)
for the T6/Q8 route, provider requirements and transfer limits.

The advancing front requires a recovery split to advance one of its own two
children. Accepting a neighboring retile alone can add nodes without resolving
the queued edge. The lower-level repair operation can still advance an adjacent
retile atomically when called independently.

## Structural models

With automatic preparation enabled, a multi-face policy request or a request
with beams checks the complete selection before separating front and triangle
work. Existing shared boundaries can still use the front. New splits, interior
traces and member connections use one prepared assembly. The mapped and native
routes share the same working topology. Triangle-only descendants stay native
without recombination. The final check counts cells by original source face,
including all descendants. A prepared all-quad request can fail if any triangle
remains. Explicit front controls that cannot be honored on a new connection
cause a refusal.

The per-face diagnostic method distinguishes mapped grids, constrained
recombination and a combination of the two. A beam-only selection keeps the
structural connectivity and offset handling and returns an empty face report.
Face overrides must reference selected faces. Disabling structural preparation
requires the caller to supply the intended connections.

For quadratic cylinder components, shared edge refinement and midside
promotion still run across the whole component. Late recombination skips
triangle-only descendants. The regression in
`tests/test_cylindrical_public_quadratic.py` uses a seam opening, automatic
structural ownership and both `legacy` and `isotropic_spatial` metrics.
When quadratic boundary stations are staged, both fields limit off-centre
placement by the circumcentre and check proposed points for segment
encroachment before insertion. The uniform legacy metric itself is unchanged.
No production work limits or quality thresholds have been changed.

### Local sizing after structural intersections

On a uniform automatic policy request, an intersection can turn a plate into
many mapped faces. A short interval on one face can then drive division counts
far from that intersection. ANYmesher first solves the original compatibility
problem, then tries localized planar sizing. Each shared class has one count,
capped at the original solution. Explicit pins and beam classes retain the
original counts. On each mapped face the algorithm limits the estimated
longest step to three times the shortest, or the original ratio when it
already exceeds three. It raises counts on shorter opposite chains until
their totals agree. The original solution remains available if the proposal
cannot settle or would not reduce the mapped element count.

This optimization requires actual face splitting and a uniform field. It
leaves supplied seeding, structured planning, explicit geometry approximation
and the native surface quality route alone. A changed solution adds
`imprint_sizing` to `mesh.hybrid_diagnostics`. Its before and after counts
cover mapped blocks only. They exclude native triangles and recombined cells.

Read `mesh.hybrid_diagnostics["element_policy"]["faces"][face]["corner_quality"]`
for separate quad and triangle statistics. Each nonempty family reports
the maximum aspect ratio, minimum unsigned corner angle in degrees, the
corresponding final element IDs and a count exceeding the advisory aspect
limit. These metrics use corner chords even for quadratic elements. They
cannot certify curved geometry, orientation or solver suitability. Use
the requested quality and certification gates for acceptance.

Policy selection retains the authored source for descendant comparisons
and retries, including when given a disposable working copy. The legacy
working-copy route can still restore topology during preparation. Source
changes made by callbacks before that restore prevent publication.

### Trimmed plates crossed by webs and closed joints

For automatic structural requests, the legacy geometry preparation can create
thousands of temporary planar faces around a handful of physical joints.
ANYmesher can now mesh through the temporary partitions. It retains every
authored perimeter fragment and every declared joint station. A removable
edge must be a tagged, straight decomposition seam with two opposing uses in
one source plate and no independent edge, member or attachment obligation.
All children must have the same sheet ownership. The mesher traces directed
boundary cycles in each connected region. It follows common edges from the
authored exterior to find each region's outer loop. This supports nested
shells, openings and webs that divide a rim. An authored hole terminates
the traversal. Ambiguous branches, repeated visits and incomplete coverage
leave the ordinary prepared route in control.

On free straight perimeters the seeder tries to limit adjacent interval
widths to a factor of two. When boundary intervals are fine relative to
the target, the native filler grows rows into the material and filters them
against all loops and previously accepted points. These points are optional.
Spatial refinement zones also seed the interior in physical coordinates.
Supplied seeding, fixed edge counts and entity size overrides keep the
ordinary route.

For an all-quad source plate, the mesher doubles free counts on each loop
and propagates them along opposite sides of adjacent mapped blocks. This
keeps a common edge chain across connected shells and boundary beams.
The native mesher uses alternate stations for a coarse fill. Each triangle
becomes three quads and each quad becomes four. Children reuse the original
fine stations along the boundaries and share one midpoint per interior
side. Every internal side must cancel and the exposed directed sides must
match all registered loops exactly.

When a hole interrupts a web joint, both sides of a slit can lie in the
same connected region. The mesher retains the prepared web faces where
short composite sides need independent interior spacing. For uniform
requests it uses the mapped count solver for adjacent arcs. Free straight
edges can grade from both ends. Fixed member stations remain protected.

If a child fails the quad gate or exceeds aspect ratio 5, the mesher tries
bounded interior moves with fixed boundary nodes. The first pass protects
every passing cell. Where two or more nodes need to move together, the
second pass optimizes a detached patch. All affected cells must pass before
the patch can be published. Unresolved cells prevent publication. A request can still fail when the protected station
layout cannot admit a good quadrangulation. Other faces keep their own
element policies.

The connectivity pipeline resolves prepared faces to the generated regions
before returning elements to the original source IDs. Each plate side must
match its own complete chain, including midside identities. The two sides
cannot share a representative. A separately certified material region can
contain an interior joint only when its owner identifies that constraint
and the mesh supplies both sides. Quadratic plate runs additionally require
positive T6 and Q8 mapping certificates across the final shell mesh.
The `planar_imprint` record counts prepared faces, generated regions, removed
seams, retained web faces, graded chains, subdivided regions and, for
quadratic meshes, certified mappings. This checks element
validity. Source approximation on NURBS still requires the separate
[quadratic material contract](QUADRATIC_MATERIAL_CONTRACT.md).

For linear frontal meshing, separately authored spline sweeps and plates
can intersect without sharing authored vertices. A geometry intersection
plan can identify these cuts before independent surface approximation.
This route requires a prepared extrusion region for every affected sweep,
with an actual interior constraint. Explicit approximation policies,
supplied seeds and disabled automatic face connections retain their own
routing.

## Boundary beams on linear and quadratic shells

With automatic element policies, beams can use the ordered stations of
the final shell. All selected beams must follow edges bounding selected
shells, and preparation must retain the original edge and face identities.
Linear B2 members use adjacent Q4 or T3 corners. This preserves grading
on shared generators and on curved boundaries such as slot ends. Each
offset station requires its own declared attachment. The completed mesh
must have exactly one incident boundary side per selected owner and one
beam segment per station interval. See [linear structural tests](../tests/test_policy_boundary_b2.py).

Quadratic B3 members can follow straight and curved boundary edges of
Q8 and T6 shells, including mixed families and reversed traversal. The
automatic boundary route considers circular arcs and ANYgeometry's exact
curve families. On noncircular curved boundaries it verifies increasing
source parameters, projection residuals and the literal shell midsides at
the half-parameters of the enclosing source intervals. Membership in a
curve family alone does not qualify a face, trim or attachment. Prescribed
seeding and jobs requiring topology splits retain their existing routes.
Explicit front-only requests retain their previous scope.

With a separate beam target on an admitted boundary, the
automatic policy can build independent B2 or B3 intervals after the shell
grid is final. This also applies when a plate target changes and the beam
keeps the global target. A beam corner at a shell station can reuse the
node. Other stations need coupling to the shell side by linear or quadratic
interpolation. The final check compares beam connectivity with the planned
station parameters and verifies weights, eccentricities and shell incidence
on every selected face.

A B3 is a straight-sided three-node beam. Its midpoint lies halfway between
the two final beam ends, including their offsets. The shell keeps its own
midsides on the source curve. With matching stations a distinct chord
midpoint has one shell master with unit weight. When a beam interval spans
multiple shell sides, the coupling uses the shell side containing the
beam's source half-parameter. The measured eccentricity joins the interpolated
shell position to the chord midpoint.

For an independent curved member, the interpolated position can lie off
the exact source curve. To recover a station after serialization the mesher uses
the shell parameters and the coupling weights. Their weighted sum reproduces
the source parameter. The mesher verifies the masters and shape weights on
the corresponding shell side before using that parameter for a same-edge
attachment. Direct projection of the chord midpoint can give another
parameter. The [circular member tests](../tests/test_independent_arc_beams.py)
exercise both orders, reversed traversal, offsets, a declared point,
a shared cone and cylinder edge, cancellation and damaged records.

The [trim boundary tests](../tests/test_cut_boundary_beams.py) cover
elliptic arcs, a cylinder intersection, a periodic oblique rim and
quadratic spline edges of a window in a ruled sheet. The window case
uses an authored attachment with automatic preparation explicitly off.
ANYgeometry 1372aae refuses automatic intersection preparation for this
ruled support. The separate material-cell route retains its own source
proof and affine-curve test. These examples do not qualify all exact
curve families or establish strict certification for oblique cuts.

The attachment must come from the model or from structural preparation.
Turning preparation off can leave a curved beam without the required
attachments. An explicitly unverified attachment still fails strict
source audit. See the [entity sizing tests](../tests/test_surface_entity_sizes.py).

The final check verifies B3 order, chord geometry, every incident shell side,
and all required couplings. The diagnostic `boundary_beam_edges` lists the
edges built from the shell chains. `curved_beam_b3` records the chord contract.
See `tests/test_policy_boundary_b3.py` for reversed members, mixed surface
policies, grading, offsets, serialization, cancellation and damaged connectivity.
A successful connectivity check does not override a source audit failure.

## R4 joints and certification

The policy API and native strategy accept persistent interior traces with
automatic preparation. The incoming R4 provider can reject reapplying a saved
junction to both sheets. For an already connected model, explicitly setting
`structural_preparation=False` avoids reapplying that junction. The mesher never
retries with preparation disabled on its own.
The constrained route builds all selected owners in one registry and honors
individual triangle-only requests. Linear and quadratic meshes use the same
corner constraints. The quadratic route binds the registry midside on every
incident shell and certifies the resulting physical Q8 and T6 maps.

A representable partial plate-cylinder trace works in both sweep directions.
The saved shifted-sector example still refuses the quadratic pair when the
projected endpoint splits a boundary segment without a matching source midside.
Coincident protected IDs are never welded, even if this prevents generation at
a particular size. Explicit front-only requests still refuse unsupported joints.

Strict quad requests require a full-model geometry audit with the caller policy,
current model identity and revision, final shape and quality checks, and coverage
of declared joints. The geometry provider may refuse unverified classifications
even for apparently simple adjacent plates. A normal run's quality eligibility
flag is not proof of a strict audit. Check the certification mode and audit
report. Solver qualification remains a separate request. When requested on a mixed
mesh, it runs after assembly and covers the entire final triangle set.

The policy API is experimental. Structural tests are in
`tests/test_element_policy_structure.py`. The reference tests are in
`tests/test_general_quad.py`, `tests/test_joint_coverage.py` and
`tests/test_persistent_interior_joint.py`. Material dispatch is exercised by
`tests/test_surface_policy_nurbs.py`. The closed shell tests check opposing
directed sides and shared midsides on a box with and without face overrides.

## Oblique cylindrical strips

For a connected component of four-sided cylindrical patches with
exact elliptical or cylinder-intersection trims, the adaptive route can
coordinate opposite station parameters. It samples the developed patch,
uses its two tangent lengths and the physical size field to determine
station density, and shares the finest requested density along each chain
of opposite edges. Reversed source edges reverse the fractions. Inconsistent
orientation cycles and explicit station locks prevent this proposal.
Components with openings use a separate construction below.

The construction checks the developed cells, physical chord aspect and
generator alignment before changing automatic stations. It blends the
registered sides at the actual graded fractions. A long strip can have
well-shaped cells even when the aspect ratio of its whole outline is high.
Each generated cell still passes the existing individual checks. The
proposal leaves owner projection, source audits and final assembly checks
in force. See [owner requirements](QUADRATIC_MATERIAL_CONTRACT.md) for
the remaining source audit issue on elliptic cuts.

## Inclined openings and mixed policies

A cylindrical shell can have multiple openings bounded by generators,
circular arcs and inclined elliptical cuts, including a notch split across
a periodic seam. The mesher places a row on each physical plane section
over its actual span. Beyond a local opening it interpolates the relative
height between the surrounding rims. This avoids forcing an artificial
extension of the cutting plane through a remote face.

The construction samples the size field in physical coordinates. It
coordinates axial fractions in each band across connected sectors and
retains angular cuts at every source vertex. Before installing a grid it
checks cell shapes, the physical chord aspect and agreement between the
proposed and authored stations. It walks the resulting logical boundary
to exclude openings. Boundary coordinates continue to come from the
registered source edges. Multiple revolutions, crossing levels, sliver
bands and nonplanar cut curves with openings can decline the proposal.

For automatic policy selection on compatible graded or oblique cylindrical
charts, all three element policies can share the grid. Triangle-only
owners split each cell on the diagonal that maximizes the smaller triangle
angle. The published method is `chart-triangles`. The normal triangle
angle, incidence, promotion and assembly checks still apply. A requested
triangle-only face does not count as a quad-first fallback. When no common
grid is available, ordinary per-policy dispatch remains available. Explicit
mesh controls can preclude a common grid.

See `tests/test_oblique_openings.py` for coverage of the developed material
area, ordered quadratic sides, shared beam stations and inclined openings.
These checks use discrete corner polygons. They do not establish exact
continuum area or a high-order material certificate.

## Intersection branches and tangential penetrations

A cylindrical component can use rows that follow exact intersection
branches. The mesher connects intervals through source vertex IDs,
inverts the angular regularization on each branch and checks station
positions against the owner in XYZ. Only uncut spans can interpolate
between the relative heights of adjacent trim endpoints.

A closed penetration can have two heights at one angle. For a
star-shaped opening inside a four-sided sector, the mesher can
remove a rectangular block of the graded grid and fill the gap with
rings of quads. Authored trim vertices stay fixed. New boundary
stations follow the owning curves. The proposal checks chart angles,
orientation, physical chord aspect and warp. Intersecting blocks,
ambiguous winding, incompatible station counts and failed shape checks
can prevent this construction. Explicit edge controls take precedence.
The checked graded rows on adjacent sectors are protected from local
smoothing. Every accepted grid still goes through the ordinary
coverage, material and element checks.

For elongated openings with straight flanks and curved caps, the mesher
also tries equal physical clearance along both axes and fits trim
stations to the developed lengths along the outer block. For nearby
openings it can place a common grid line in the gap between their
sampled envelopes. That line limits both blocks. A proposed partition
does not prove material membership or admit overlapping cells. The same
coverage and quality checks apply to each accepted layout. Large
grids use physical row and column bounds to find the nearest available
vertices with the same tie order as exhaustive search.

For annular cylinder layouts the sizing search also compares mean
physical edge lengths across radial layers, adjacent background cells and
shared edges. It uses cylinder chord lengths and orders the neighbor
cells by the direction of the source edge. For a perforated neighbor it
reads the actual cells on the fitted perimeter, including the closing
segment. A second sector must match the first across the whole seam,
including portions made from background cells. A missing or duplicate
perimeter segment rejects the trial.
The preferred growth ratio defaults to 1.5. To tighten it during construction
use [ring_growth_target](QUALITY_TARGETS.md#growth-around-openings).
If the first grid misses the target, the
search can tighten spatial refinement growth to 1.12 and then 1.06 across
the component. These are trial sizing factors. The original field and
explicit station controls remain unchanged.

If those trials fail, a further search uses the narrow span of each
opening in the developed chart. It tries local element sizes of one
fifth, one seventh and one ninth of that span with a sizing growth
factor of 1.08, followed by 1.05 if necessary. Existing finer requests
take precedence. Samples for
estimating span and radius do not replace the actual source boundary.
A finer grid can increase the element count on neighboring sectors
because they share axial stations.

When none of those trials fits, the original shape-checked layout remains
eligible under the existing policy. Final requested quality checks still
apply. The bounded search does not guarantee the preferred growth ratio
for every model. The closed pierced-tube regressions measure published
linear cell pairs across all eight seams independently of the local trial
checks. They cover a single opening and adjacent openings at equal and
unequal heights.

See [rounded slots](../tests/test_graded_slots.py) and
[nonplanar opening tests](../tests/test_nonplanar_openings.py).
The pierced model is a cutout on a shell. It does not include the
intersecting pipe as a second meshed member. The closed example includes
a seam beam. R4 has [owner limitations](QUADRATIC_MATERIAL_CONTRACT.md)
for the quadratic and closed examples.

## Concave openings on cylindrical strips

The fallback for four-sided strips can fit an opening with reentrant
corners, including a U-shaped cut whose two tips lie at different
heights. It retains the generator direction of the cylinder. Trim
vertices introduce mandatory angular stations that propagate across
opposite and shared edges with the source orientation.

Each transverse trim interval pins one row over only its own columns.
Joined intervals share a row by source vertex identity. Two traces
that occur in the same column must keep their axial order. A directed
graph records those constraints. The mesher reserves sufficient rows
for later traces before rounding each target row in the graded grid.
Disjoint tips can use the same logical row at different physical heights.
The remaining stations interpolate between fixed positions along their
own generator.

Crossing orders, insufficient rows, incompatible source parameterizations,
a failed shape check or inconsistent shared stations discard the proposal.
The method still needs a usable angular grid and a single height per
connected transverse trace at each column. It can decline when very close
angular cuts would force a thin column. It does not authorize geometry
changes. See [reentrant opening tests](../tests/test_reentrant_trim.py).

## Cones and parametric patches with or without openings

A cone, ruled surface or Coons patch can use a fitted grid when the
material loops follow the two surface coordinates. The mesh takes its
spacing from physical lengths on the evaluated surface and the requested
size field. Each loop endpoint introduces a station. Connected full-span
edges use the finest incident demand, including when the adjacent chart
runs in the opposite direction. Partial edge chains must agree point for
point. The source curve must reproduce every proposed station in XYZ.

The mesher walks the logical loops to omit the openings. It checks the
actual chart cells and their lifted chord aspect and warp before accepting
the proposal. An aligned grid has up to three physical quality retries.
For a cell with excessive aspect ratio, a side of physical length L and
logical width h gives a minimum station density estimate of
`L / (h * ASPECT_RATIO_LIMIT * shortest_side)` along that axis. The mesher
takes the largest such estimate per axis across the material spans and
raises only those profile values below it. That keeps a local fine zone
from being repeatedly subdivided to fix a distant coarse interval.
Warp alone can raise demand on both axes to 1.2, 1.5 and 2 times the
original profile. These are spacing proposals. Each trial is lifted and
checked again against the existing physical limits.

Each attempt recomputes shared intervals, including reversed
edges and swaps of U and V. It accepts the connected component
only when every grid passes. The shell seed retains the projected
boundary coordinates.
The method still requires regular charts, compatible source parameters,
sufficient spacing and a viable common grid. Explicit divisions and
independently planned native surfaces can preclude it.

A face size override changes that face's physical sizing profile. Connected
axes take the maximum incident demand, so a finer shared edge can increase
the count on an opposite edge. Other directions retain their own target.
For example, the pipe and reducer share angular stations while each chooses
its own generator spacing. An edge size override controls the beam.
It never becomes a shell refinement zone.

On cones and cylinders, the seed projects the boundary coordinates
selected by the common station registry. This avoids projecting two
different last-bit representations of the same incident vertex. The
quality and promotion passes can reuse a bounded projection within the
same generation call only for the same face, node and literal position.
A changed chart position invalidates reuse at assembly. Fitted strips
retain their separate material checks. Interior midsides still receive independent owner projections.
These tests exercise ordinary trimmed surfaces. They do not establish
the owner proof for quadratic material-region cells.

See [trimmed grids](../tests/test_trimmed_surface_grid.py) and
[periodic conical assemblies](../tests/test_trimmed_cone_assembly.py).

### Oblique and sharp openings

When a trim side changes both chart coordinates, the planner can fit
rings inside a rectangular exterior. It retains the common outer grid
and recovers its starting corner by cyclic index, including for rotated
source loops. It estimates relative chart lengths from evaluated surface
rows. Actual owner samples supply the trim positions. After a failed fit,
it can increase the sizing demand on perforated charts by factors of
1.2, 1.5 and 2, propagating shared intervals to their neighbors.
Every trial must respect the existing grid budget.

A sharp opening tip leaves a reflex angle in the surrounding material.
For example, a 54-degree opening leaves 306 degrees. Two incident cells
would require at least one angle of 153 degrees, exceeding a 150-degree
limit. Where the local patches are disjoint and at least two layers are
available, the planner can replace four quads with five, keeping the
eight patch boundary segments fixed. Three cells then meet the tip. The
candidate must pass the chart, physical shape, growth and coverage checks.
For material rings, an unsuccessful fit can also retry automatic station
sizing twice, aiming at even side counts with shared edges coordinated
again. The planner retains explicit stations and source identities.

[Oblique window tests](../tests/test_surface_ring_grid.py) cover plane
sections of a cone and a sharp opening on a warped ruled patch. A curved
inner loop on an explicit warped Coons surface can still be refused by
the geometry owner before generation. Nonrectangular exteriors, overlapping
tip patches and holes with no acceptable star-shaped fit may need another
method. An unsuccessful all-quad search remains a refusal.

### Mixed supports at a shared edge

The same station calculation can span a cylinder and a cone under
uniform or graded sizing, including assemblies without openings. The cylindrical side uses the certified metric chart's own
parameterization. The two faces independently reproduce the source arc
at the common stations. In quadratic meshes each incident side must
include the same shell midside. A straight B3 uses its chord midpoint
and a unit-weight offset tie to the shell midside.

The [pipe and reducer tests](../tests/test_trimmed_reducer.py) cover both
opening states and all three pipe policies with an all-quad reducer.
They check side incidence, couplings, quality and input immutability.
The [untrimmed tests](../tests/test_untrimmed_surface_grid.py) also check
a uniform reducer and a warped Coons patch sharing a straight member
with a ruled patch. The latter uses an explicitly attached member with
automatic preparation disabled. ANYgeometry 1372aae refuses automatic
intersection preparation for that ruled support.
A shared edge alone does not guarantee eligibility. For example, a
non-coordinate trim can require a different meshing method.

### Split interfaces

One chart can share a portion of an axis with another chart. Each
incident owner maps the shared edge into its own coordinates in source
edge order. The mesher propagates required cuts in both directions until
the partitions match. Within each matched interval the sizing density
is multiplied by the local interval length before combining it with the
other owners' densities. An opening on the reducer can therefore place a
station on the far pipe rim without refining the entire pipe to the
smallest size in a neighboring sector.

The fit still requires coordinate-aligned edges and independent source
agreement at every station. Inconsistent orientation, excessive cut
propagation or a failed shape check discards the grid proposal. The
existing fallback and element policy still apply. See the [split shell
and beam models](../tests/test_split_surface_joint.py) and the
[interval tests](../tests/test_interval_grid.py).

## Physical sizing of rectangular material patches

For automatic material policies, freely sized four-sided NURBS patches
with affine isoparametric sides can propose common counts along opposite
edges. The same calculation is available for the quadratic tensor route.
It starts from the larger count on each axis. It checks physical edge
ratios at the four corners and the aspect and normalized warp of lifted
cells. Excess warp predicts a finer grid on both axes. Every new proposal
is evaluated again. Each strip of opposite sides has one count, including
where the local U and V directions swap across a seam. The largest initial
seed on the strip applies before the first quality check. Each pass takes
the largest requested count per strip across the incident charts.
The existing tensor budget and twelve proposal passes bound each solve.
If a chart cannot meet those limits, all charts linked to it by shared
tensor edges retain their original seeds. Independent groups keep their
verified proposals. See the [strip tests](../tests/test_material_sizing_guards.py)
and [two-sheet publication test](../tests/test_material_component_public.py).

This step only proposes divisions. Owner sampling can refine a source
edge further, and the tensor consumer checks the resulting chart rows,
physical quality and growth. A declined tensor keeps the existing policy
fallback or explicit refusal. Fixed seeding, overrides, beam edges and
nonuniform size controls retain their own station plans. A nonrectangular
region does not prevent an independent rectangular region from using
this proposal.

For free, straight diagonal UV trims the quadratic route aligns initial
station parameters on a binary grid before owner sampling. Adjacent
distinct values that would collapse retain their original parameters.
Owner-issued chart rows, registered points, final cell membership and
error limits are checked without adjustments. The final physical quality
core uses one T6 or Q8 row per cell. Neighbor growth uses the corresponding
corner polygon. Full high-order validity and material-cell coverage are
required separately.

Tests cover [curved grids](../tests/test_curved_material_grid.py),
[material policies on different regions](../tests/test_mixed_material_policies.py)
and [direct and transferred quadratic cells](../tests/test_quadratic_material.py).
See [the geometry integration status](QUADRATIC_MATERIAL_CONTRACT.md)
for the required owner revisions.

### Rectangular trims on a shared NURBS support

For owner-bound material generation, a four-sided rectangular trim can
occupy a subinterval in each UV direction. The geometry check requires
iso-parametric pcurves, two distinct constant values per direction,
and endpoints spanning the four sides. The original unit-box query
remains available by default. The physical sizing trial evaluates the
actual subintervals. The tensor core uses local UV coordinates only to
identify corners and sides. The original registered boundaries, chart
coordinates and owner evidence govern lifting and publication.

The [adjacent trim fixture](../tests/test_trimmed_tensor_strip.py) checks
Q4 and Q8 seam identity and strict audit behavior. A successful element
quality check cannot clear an unresolved geometry classification.
This path does not admit general curved pcurves, holes or collapsed poles.

### Four-sided material trims with curved sides

For automatic tensor selection the mesher can also construct a Coons grid
from four declared NURBS trim sides. It identifies each side from registered
node IDs and the protected boundary row map. The side chains must cover
the entire loop once, with matching counts on opposite sides. The ruled
interpolants are blended in the face chart and corrected for their shared
corners. Every boundary row retains its original owner coordinates and ID.

The physical sizing trial can propose extra stations on a curved edge and
its opposite when a midpoint chord deviation approaches the owner sampling
threshold. This estimate only affects free seeds. The owner still samples
the declared edges and verifies the actual cells. Every proposed chart cell
must have positive orientation at all four corners. This checks the bilinear
chart map before physical lifting. Physical quality, growth, material proof
and the requested certification policy still apply. Explicit legacy tensor
admission and mapped routes retain their own requirements.

[Generation and owner guards](../tests/test_curved_trim_tensor.py) cover a
piecewise quadratic trim on a plane and a smooth quadratic trim on a warped
support. [Grid guards](../tests/test_registered_trim_grid.py) cover reversed
chains, folds, identity errors and unmatched counts. These fixtures qualify
linear generation only. The development owner currently requires straight UV
sides for quadratic material cells and leaves some curve pairs unclassified
during strict audit. Holes, interior constraints, collapsed sides and
unmatched counts need a different construction.

### Graded material grids with openings

With automatic element policy selection, an orthogonal NURBS trim can use
a grid aligned to both the outer boundary and the openings. Eligible sides
are affine UV segments parallel to a chart axis. The mesher samples physical
length and the spatial size field across the support. It integrates the
largest demand along each family of grid lines between consecutive trim
corners. Every corner is a mandatory station. Keeping the same levels on
opposite edges can extend local refinement along an entire strip.

Before owner sampling, the planner compares adjacent physical chords and
chords meeting at a vertex. Where the longer chord exceeds the growth limit
it increases local station density and grades the transition in both
directions. At most eight layout passes are attempted within the existing
tensor grid budget. Only the final proposal is sent for owner sampling.
The owner can still add stations. The chart grid checks the resulting
ordered rows and verifies that the exposed cell sides match every loop.
The mesher retains the original boundary coordinates and global IDs,
then applies the physical growth, quality and literal material-cell gates.

Free station planning accepts coordinate-centered spatial refinement on
the prepared policy route. Explicit seeding, overrides, beams, unsupported
options and interior constraints retain the existing guards. A failed
proposal leaves the normal policy fallback or all-quad refusal available.
The grid does not cover arbitrary curved openings. A passing cell proof
also leaves strict model audit requirements in force.

The [opening tests](../tests/test_material_holes.py) check area, support
residuals, orientation, boundary segments and interior side cancellation,
including the Q8 midside IDs. The [grading tests](../tests/test_graded_material_grid.py)
compare actual station spacing against the selected local field.

### Rings around openings on plates and NURBS surfaces

When an orthogonal grid cannot represent the hole sides, automatic policy
selection can fit annular layers within a rectangular outer chart. The
planner reuses the cylindrical strip mesher's ring search. It scales the
UV chart by physical edge lengths, partitions space around disjoint
openings and connects each trim to a perimeter in the background grid.
A rectangular perimeter can have multiple source edges per side. The
planner coordinates exterior stations with adjoining grids before fitting
rings and retains the proposed stations only if the fit succeeds. It checks
the lifted ring and surrounding grid cells for physical shape and growth
during the search. If uniform layers pass the geometric checks but fail
the physical thresholds, the planner retries those layouts with geometric
progressions of radial widths. The ratio comes from the mean tangential
spacing on the opening and the surrounding perimeter. The planner tries
half and full logarithmic contrast, preserving both boundary rows and the
layer count. Each trial must pass the same checks as a uniform layout.
Sampled traces guide the search only.

[Plate and seam cases](../tests/test_material_plate_rings.py) cover split
perimeters, rotated plates, connected webs and shared material boundaries.
A circular opening beside a shared seam still requires the geometry owner
to establish disjoint interiors before meshing can proceed.

The owner still samples the proposed parameters. At publication, the
mesher checks chain lengths, global node IDs and every segment of each
boundary loop, including the closing endpoints. It remaps the proposed
cells by registry identity and retains the actual protected coordinates.
A changed chain invalidates the candidate. Physical cell quality, growth,
material proofs and the selected strict audit still apply.
The per-face diagnostic field `material_grid_candidate` distinguishes
`annular` and `orthogonal` candidates. The element policy report indicates
whether the tensor route was used.

The [opening cases](../tests/test_material_rings.py) include a rotated
square, piecewise quadratic and rational circular trims, two openings
on one support, local refinement and a Q8 diamond with straight UV sides.
[Registry checks](../tests/test_material_ring_identity.py) exercise reversed
loops and inconsistent endpoint IDs. The circular fixture is circular
in UV. Its lifted boundary follows the warped physical support.

This search requires compatible, star-shaped loops and a feasible set
of perimeter stations. Concave holes, close-fitting openings and changes
to the owner sampling may defeat it. The quadratic owner still requires
straight UV sides, and successful mesh generation is separate from strict
classification of all curve pairs.

### Structural beams on NURBS boundaries

The prepared policy route can assemble beams after owner boundary sampling,
shell construction and quadratic material promotion. This applies when all
selected beams lie on selected material boundaries, the source topology
remains unchanged, and the selection has no interior traces, independently
sized beams or supplied seeding. Member groups use the authored direction.
The existing explicit tensor option restrictions still apply.

B2 beams share the shell endpoints unless an offset is requested.
B3 elements must be straight-sided. For an affine UV segment the mesher
partitions its parameter range at all crossed surface knots. On each span
the rational surface numerator minus its denominator times the proposed
affine chord is a polynomial. Its degree is bounded by one plus the sum of
the varying surface degrees. The mesher verifies the identity with one
more exact rational evaluation than this degree, and checks internal knot
values. Proven affine edges can share their shell midsides. The final beam
coverage check still tests the actual coordinates.

For other curves, B3 uses separate chord midpoints. Eccentric beams also
use offset end stations. Each separate beam node has one coupling to its
specific registered shell station with the actual displacement. The shell
midsides retain their source geometry. Final coverage verifies the chain on
each incident shell, the B2 or B3 connectivity, straight B3 midpoints and
all required ties.

See [boundary beam checks](../tests/test_material_boundary_beams.py) and
[mixed shell seams](../tests/test_material_beam_seam.py). The reversed
source member passes with automatic preparation disabled. Preparation
that adds attachments or junctions still requires geometry audit and
source-transfer authority. Internal structural traces and beams spanning
a mixture of mapped and material faces need separate qualification.

### Straight plates in mixed material assemblies

When a selected surface needs a material source proof, a straight-edged
literal Plane can join that proof, including plates with inner loops.
At a shared vertex all incident faces must be selected and connected
through edges at that vertex. Contact at a point alone is insufficient.
Generation still requires a fresh owner proof for each material region.
The rules for reusing existing meshes are unchanged.

For automatic all-quad generation, orthogonal plane trims can contribute
mandatory levels to the physical size field. The plane chart can extend
outside the unit square. The grid keeps the actual owner boundary rows.
On an unperforated plate with a declared junction it checks that every
registered segment has one incident quad and that the adjacent rows are
normal to the segment. The physical quality and growth checks still apply.
The mesher assembles eligible beams from the final chains and records the
shared plate junctions before sealing source associations.

[Mixed assembly tests](../tests/test_material_plate_assembly.py) cover Q4
and Q8, openings on either support, an off-centre graded opening and a
folded pair of plates with a beam on the fold. They use explicit Plane
supports, a separate NURBS patch and disabled structural preparation.
They check source correspondence and mesh quality. They do not establish
strict model certification, a curved-to-planar weld or support for
arbitrary interior traces.

### Graded grids across plate folds

On straight, orthogonally trimmed planes, complete shared edges link
the corresponding chart axes. The mesher follows these links across
multiple folds, reversing the normalized coordinate where necessary.
At the union of metric sample points it takes the highest requested
division density. It integrates that demand between all mandatory
opening levels and balances the resulting physical chords. Each
shared edge gets one parameter sequence before owner sampling.
Disconnected components are balanced separately.

A declared fold may also bound a plate with holes. Each junction segment
must have its incident quad and normal row. The grid must preserve every
owner boundary row, including opening rims. Requested overrides, supplied
seeding and internal traces retain their previous restrictions. A partial
shared span does not establish a whole-axis relation. A failed layout
leaves the independent proposals and existing quality and policy checks
in force.

The [fold tests](../tests/test_material_plate_assembly.py) include
a three-plate assembly with refinement on opposing ends, a reversed
web chart and a scaled flange chart. Automatic structural preparation
remains a separate qualification.

### Plane coordinates and diagonal openings

For straight plates the grid uses the two independent rim directions,
including when they differ from the axes of the stored plane. Direction
classification uses exact rational determinants. A third direction
declines this grid candidate. The local basis is used for spacing and
interpolation only. Boundary rows come from the original owner chart.
The junction check restores the physical plane metric before measuring
the quad rows against the normal to the shared side.

In the mixed overlap audit, the support box may include an unused unit
square far from the actual trim. After counting broad-phase candidates,
the mesher can query the owner index again with the rim vertex box if
every edge is straight and every vertex is exactly on the plane. The
same spatial padding applies. Candidate pairs that survive still undergo
the normal overlap audit.

For quadratic material cells the free seed planner can propose binary
fractions for straight edges oblique in any incident plane chart. This
does not make rounded UV samples exact. The [plate suite](../tests/test_material_plate_assembly.py)
checks a diagonal plate and opening in both orders. The rotated and skew
support cases record an expected failure only for the known exact
midside refusal from the development geometry provider. If that refusal
is resolved, those tests require full strict certification.

### Split plate folds and neighboring material trims

A short web can share an edge with the middle of a longer flange. The
planner maps each use into its normalized chart interval in source edge
order. It propagates mandatory trim levels across the affected intervals
and checks that every original cut remains present. A common sequence is
assigned by shared edge ID and station ordinal before owner sampling.
Disagreement in count, order or physical grading rejects the proposal.
The [partial fold checks](../tests/test_material_partial_fold.py) cover
both orientations, a beam, a web opening, a distant flange edge and
cancellation during partitioning.

The same sizing step can continue from a perforated material region
into adjacent rectangular NURBS trims. A triangle-only neighbor can use
the fitted boundary distribution without using the quad grid for its
interior. This avoids adding two independently spaced sets of free
stations to a single shared seam. Prescribed seeding and per-edge
overrides remain outside this automatic operation. Independent owner
sampling, seam identity, element policy, quality and source checks remain
in force. See the [perforated strip](../tests/test_perforated_strip.py).

Free quadratic parameters on affine pcurves use a binary step with
40 to 46 fractional bits. The choice reserves space for a half-step
under the actual affine slope. A proposed chain that would lose a
station through rounding is left untouched. The owner supplies
the exact rational station correspondence and rounds the published UV and
XYZ coordinates once. The mesher requests this mode for quadratic corners
as well as midsides. A station, receipt or whole-cell refusal still stops
publication. Linear requests keep the ordinary sampling path.
