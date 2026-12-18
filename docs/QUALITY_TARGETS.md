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

The two attempts share the global Q5 call budget. On recovery,
`mesh.hybrid_diagnostics["q5"]` records `quality_recovery` and
`previous_worker_calls`. The retry's `budget` excludes calls already spent.
Failure of the second attempt is terminal. Changing the interior layout may
change element and node IDs. See the [barge regressions](../tests/test_barge_quality_recovery.py).
