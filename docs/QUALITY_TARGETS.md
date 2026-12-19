# Quality targets and explicit enforcement

The general minimum angle for surface element admission is **15 degrees**.
This applies to triangle and quadrilateral angle checks, including quad-first
construction, direct triangle pairing, structured policies, analytic material
validation and source trim reuse. The maximum-angle, scaled Jacobian, aspect
ratio, warpage and growth checks still apply independently. A cell can pass
the angle floor and fail another check.

Native refinement and S3 repair still aim for **30 degrees**.
`SurfaceMeshOptions()` describes the preferred targets. Its default
`enforce_quality=False` keeps target misses visible in diagnostics.
`SurfaceMeshOptions.for_admission()` uses the general 15-degree minimum.
Both accept an explicit `min_angle`. A caller can still request and enforce
a stricter limit.

The quad-first `quad_t3_minimum_angle` setting applies to residual triangles
and triangles from a failed quad-first face retried on the native route.
It leaves the Q4 limits and explicitly requested triangle-only faces alone.
The default action is an error. With `quad_t3_angle_action="warning"`, a
miss records the count and up to 20 final cell IDs per face and prevents
certification. Strict certification rejects warning-only requests.

Mesh validity is always required. Invalid topology, non-finite or inverted
elements, invalid owner projection, broken conformity, and changed protected
boundary or midside identities remain errors regardless of target enforcement.

For cylindrical quadratic components, `quality_enforced` reports the internal
component's `SurfaceMeshOptions.enforce_quality` setting. The public final
whole-result validator independently enforces explicit `quality_options`.
`target_met` combines the component's
physical/per-face targets with the promoted mesh's quality report. A valid
default result can be accepted with `target_met=False`; its reported violations
are retained. `accepted` does not mean every advisory target was met.

`SurfaceMeshOptions(enforce_quality=True)` explicitly enforces its targets,
including 30 degrees unless overridden. Public `quality_options` invokes
the final owner validation of all five shape fields and adjacency growth.
For example, `quality_options={"quality_policy": {"minimum_angle": 25.0}}`
requires a minimum of 25 degrees.

The private eight-sector trial fixture exercises default target behavior. Its
topology, coordinates, protected nodes, midsides, source immutability and exact
compiled-insertion/Python-oracle comparisons remain required. Explicit-policy
refusal and invalid-mesh contracts are tested separately.

## Growth around openings

Use `ring_growth_target` on `generate_hybrid_mesh_result` to guide annular
grid construction on supported material openings and cylindrical strips.
It accepts a Python number from 1 through 1.5 and defaults to 1.5.
A smaller target can increase the number of cells across connected charts.
The search compares mean physical edge lengths of adjacent corner cells.
Periodic trials with a tighter target also check the background strip
against the default structured aspect ratio before accepting a layout.

To request both sizing and final validation, pass both options.

```python
result = generate_hybrid_mesh_result(
    model,
    target_size=0.17,
    element_policy="all-quad",
    ring_growth_target=1.45,
    quality_options={"max_element_growth": 1.45},
)
```

The sizing target is a preference. It cannot guarantee a fit, change
explicit boundary counts or validate the whole mesh. Other construction
methods may still be selected. The first attempt uses the ordinary grid search.
The final validator retains its existing chart-merge tolerance. For a strict numerical comparison with no
merge tolerance, the [periodic tests](../tests/test_nonplanar_openings.py)
and [material tests](../tests/test_material_rings.py) also recompute
neighbor ratios from the published nodes.

## Recovery after explicit quality rejection

An explicit `quality_options` request on a complete linear planar quad route
can make one more attempt after the ordinary result fails admission. An
accepted result returns immediately. Both attempts use the requested
strategy, boundary registry rules and quality limits. The standalone
`validate_mesh_quality` function only measures and rejects.

Shape and growth failures can occur together. Recovery uses every failed
shape and, when growth fails, both cells of every pair above the requested
growth limit. This includes pairs inside the existing chart-merge allowance.
The final acceptance rules are unchanged.

For a linear planar assembly with openings, a final face validator can
reject a cell before assembly or during revalidation after repair. A measured shape refusal
on a perforated face can use the same single recovery attempt. There is
no separate retry allowance for a later assembled failure. Callback
exceptions, cancellation and stale geometry are terminal.

On recovery both strategies use the same size field and boundary registry.

* The planner estimates web clearance between polygonal loops in physical
  face coordinates. It requests two intervals across the narrowest web,
  or three for multiple openings, oblique outer corners or a hole without
  any straight edge aligned with a chart axis. The endpoints of a curved
  edge cannot anchor a straight grid line. Local smoothing on those panels targets nominal
  adjacent growth of 1.5 before the assembled chart-merge check.
  For rounded openings it also caps the pitch at the arc radius times the
  smaller of 1.4 and the requested growth limit. Chordal clearance is an
  estimate. Arc fidelity checks still apply independently.
* The request extends across a two-owner straight rim into a neighboring
  solid bay when its mean width (area divided by rim length) is at most
  two pitches for the two-row plan. For three rows, the mean width can
  reach three pitches times the requested growth limit. A hole without
  an aligned straight edge uses a separate rule. The adjacent bay must
  have four straight sides. With finer pitch `p`, neighboring target `h`
  and growth limit `g`, its maximum depth perpendicular to the shared
  line must fit `3 max(pg, min(h, pg²))`. This allows a second growth step
  while bounding the extent of refinement even at coarse nominal sizes.
  Openings linked by these strips are planned together.
  When an early refusal leaves faces unmeasured, the planner includes
  unfinished openings in the same edge-connected assembly.
* The finest incident face demand sizes each shared edge once. Explicit
  edge counts and canonical parameters remain binding. Finer entity
  requests and spatial refinement zones still apply. An oversized
  background grid cancels the optional size plan before allocation.
  The existing route can still try interior recovery on the original field.
* `mesh.hybrid_diagnostics["q5"]["planned_face_sizes"]` is present when
  recovery requests local sizes. Its keys are working face IDs and its
  values are target lengths, not measured element lengths. The retry
  rebuilds the complete mesh. Unpinned stations and IDs can change.
  Acceptance still requires conformity and all existing quality gates.

* Adaptive Quad First can interpolate a refined oblique solid neighbor between
  compatible opposing station chains. The tensor must pass the existing
  cell checks. Incompatible counts retain the adaptive seed path.
* SmartMapped (used by ANYfem Automatic on eligible plates) can reseed
  rectangular faces from registered rim spacing. Around holes it aims for
  80% spacing rounded to whole intervals. Matching short-side midpoints
  can anchor a center row on a two-bay strip, including a strip sharing
  an edge with a refined opening face. On convex four-sided strips with
  sloping stiffeners, ordered stations on opposing long sides can anchor
  interior rows if the station counts differ by at most one. This can
  extend to directly adjacent skew strips. The grid budget, rim stations,
  arc fidelity and protection of regular seed rectangles still apply.
* Both SmartMapped and Quad First can smooth planar transitions on affected
  faces. The search prioritizes hard violations, then aims for angles of
  20–145 degrees, aspect ratio at most 3.5 and growth at most 1.40.
  Stricter requested bounds take priority. These are search targets.
  Passing meshes return immediately even when they miss these targets.
  Protected nodes, physical quality checks and assembled rollback still
  constrain the search.
* An unavailable Q5 worker retains its status. Explicit worker disable or
  zero remaining budget disables transition smoothing during recovery.
  SmartMapped can still reseed the interior.
* For a linear Quad First request with an explicit quality policy and
  multiple planar faces, one unit of a positive Q5 budget is reserved
  for local transition search. With the usual cap of eight, at most seven
  external calls can run across both attempts. The reserved unit permits
  up to 512 local evaluations per affected face when no other units remain.
  The retry starts from fresh seeds, so it also rechecks faces that moved
  on the first attempt without adding them to the sizing plan. A worker
  status of `DISABLED` can accompany a local `transition_quality` report
  when only the reserve remains. Single-face and SmartMapped requests
  retain their existing worker allocation.

The two attempts share the global Q5 call budget. On recovery,
`mesh.hybrid_diagnostics["q5"]` records `quality_recovery` and
`previous_worker_calls`. The retry's `budget` excludes calls already spent.
Failure of the second attempt is terminal. Changing the interior layout may
change element and node IDs. See the [barge regressions](../tests/test_barge_quality_recovery.py).

## Automatic transitions around planar openings

On an irregular opening panel, SmartMapped reserves a transition band
during recovery. It expands each proposed background rectangle by half
the local grid target in each chart direction when checking intersections
with holes, outer rims and constraints. Only optional rectangles compete
for this space. The boundary
stations, existing constraints and protection of admitted rectangles
remain unchanged.

On a rectangular panel the same band applies around holes without
axis-aligned straight edges. For an oblique polygon, SmartMapped uses
the skew-panel background spacing instead of rounding the background
to the outer rectangle. A circular rim keeps the rectangular spacing.

For linear native frontal meshing of a uniformly sized assembly, a
straight four-sided planar strip beside a perforated plane can request
two divisions across its width. Both transverse edges must be unshared
within the selection. Their lengths must fall between one target size
and 1.5 target sizes (exclusive upper bound), and the half-width must
fit the growth limit in both directions against the estimated shared
edge pitch. This is a minimum in the existing seeding solve. Supplied
seeding, overrides and refinement requests skip the rule. The existing
analytic trim route retains ownership of elliptical arcs.

On a rectangular strip with matching midpoint stations on the short
sides, a center row can halve the transverse width of a quad. For width
`w` and registered longitudinal step `s`, the estimated ratio of mean
side lengths is `(s + w) / (s + w/2)`. When this exceeds the requested
growth limit, the planner continues the midpoint row through compatible
four-edge strips connected along their long rims. The estimate only
selects candidates. The assembled physical quality checks remain decisive.

These rules address the [oblique member and adjacent deck strip examples](../tests/test_opening_sizes.py).
The [rim transition tests](../tests/test_opening_rim_transitions.py) cover
curved and rotated openings, taper, pin precedence and cancellation.
They do not guarantee feasibility for arbitrary openings or pinned counts.
The public chart-merge allowance is unchanged. The focused planar examples
also check raw neighboring growth without that allowance.

## Local sizes across flat and cylindrical panels

With explicit linear quality admission, adaptive Quad First can coordinate
the first seed on a connected patch of untrimmed planar panels and
four-edge cylinder sectors with different targets or a spatial refinement.
SmartMapped uses the same planner on its planar quality retry, or on the
first attempt when the patch contains a tapered or multi-edge outline.
Each edge has one station chain. Opposite sides carry matching counts,
so a fine target can propagate along a row. Spacing across rows can grow
toward the coarser face target. A spatial refinement zone is sampled in
physical coordinates, including on cylinders.

The grid must fit the aggregate candidate budget and every face must fit
its chart. Pinned chains, edge size overrides, attachment cuts,
disconnected selections and holes keep their existing seed paths.
SmartMapped checks the station coordinates, exact material area and edge
incidence and reports the grid as `shared_surface_grid` in `repair_scope`.
The ordinary final shape, growth and solver admission limits still apply.

An eligible non-strict Automatic request can hand a measured local quality
or S3 repair failure to adaptive Quad First once. The rejection reason
belongs to the discarded candidate. Its element IDs cannot be translated
through the numbering of the published mesh. The
[panel regressions](../tests/test_local_panel_transitions.py) exercise
shared seams, target changes, chart radius, refusal and publication reports.

### Tapers, split edges and reentrant corners

Tapered or multi-edge planes can also use fitted rows with a uniform
target, either alone or in a connected patch. A turn on one panel may
require matching stations on its neighbor. The planner coordinates the
whole selection through shared source edges. Disconnected selections,
holes and explicit station overrides retain their existing paths.
A straight-sided outline may have 4 to 64 source edges.
The limit bounds the pairwise direction fit and intersection checks.
For a non-affine outline the planner chooses a source direction that
minimizes total edge projection across the two preferred axes. Runs of
edges define rows and columns, including turns into a notch. Inverse
squared distance weighting extends the boundary displacements to interior
points. The original vertices and sampled edge stations remain authoritative.

This construction requires a simple logical outline. Backtracking, collapsed
steps, overlapping rows, failed station comparisons and poor proposed cells
decline the grid. The ordinary seed remains available. A concave grid only
reports cells inside the material as retained. Its bounding rectangle may
contain additional empty cells. The [polygon tests](../tests/test_polygon_panel_grading.py)
check area, incidence, winding, split rows, protected stations and cancellation.

### Polynomial spline boundaries on a plane

With an ANYgeometry owner that supports planar spline references, the
material generation path requests curved boundary sampling for a Plane
bounded by a Spline. The prepared region must retain its Bézier path.
The owner checks degree, exact coplanarity, source lineage, chords and
cells. A routing decision alone supplies no evidence for source transfer.
Older owners keep their previous behavior. This does not enable strict
joint admission or add a Quad First tensor chart. See the
[owner routing tests](../tests/test_planar_spline_routing.py).

After a constrained patch leaves only growth violations across several
cells in one movable component, mixed repair tries a coupled descent step
before computing another patch Jacobian. If the step stalls, constrained
repair resumes. Both searches charge the same trial budget and keep the
same fixed nodes, orientation checks and physical quality limits. The
[captured planar case](../tests/test_targeted_physical_growth.py) uses a
2 m square with a quadratic edge whose control point lies 0.45 m outside
the square. ANYfem exercises publication at a nominal size of 0.32 m in
`tests/test_planar_spline_publication.py` with a spline-capable owner.

### Skew plate junctions

An adaptive linear request with an explicit quality policy can recognize
a connected set of straight-sided planes with an oblique corner and an
edge shared by at least three faces. The decision uses imprinted source
edges. It requires a complete selection without holes, refinements,
division overrides or canonical station lists.

* On Smart Mapped quality recovery, a three-face branch reserves half a
  background cell beside constrained edges on the affected patch before
  fixing regular rectangles. At a crossing with four or more incident
  faces, the retry requests 80% of nominal spacing across the connected
  component. The existing grid limits apply to the whole proposal.
* Both methods use nominal growth for the local transition search and
  the assembled comparison. During recovery it checks all directions at
  the first improving radius before moving to another node. The evaluation
  budget, worker cap, protected stations and final quality gates still apply.

The [junction tests](../tests/test_skew_junction_recovery.py) cover
selection, ownership, cancellation and size bounds. ANYfem exercises
publication with eccentric stiffeners in `tests/test_skew_frame_publication.py`.

When Quad First builds boundary beams separately, scalar offsets use the
shell's ordered stations and the normalized sum of incident cell normals,
each oriented by its owner face. At a deck and web junction both plates
contribute. A nearby face with no incident cell contributes nothing.
Explicit global vectors retain their direction. Quadratic offset beams
in this pass keep each B3 midside at the chord midpoint. See the
[offset tests](../tests/test_scalar_offset_side.py).
