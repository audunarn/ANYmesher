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
methods may still be selected. Passing only `quality_options` leaves the
grid search unchanged and applies the existing final validator, including
its chart-merge tolerance. For a strict numerical comparison with no
merge tolerance, the [periodic tests](../tests/test_nonplanar_openings.py)
and [material tests](../tests/test_material_rings.py) also recompute
neighbor ratios from the published nodes.
