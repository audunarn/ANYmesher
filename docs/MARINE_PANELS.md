# Marine panels (`anymesher.marine_panels`)

NumPy discretisation of a structured wetted hull plus a downward-facing lid for a
tapered prism, and a uniform triangle refinement helper. No hydrodynamic, stability
or application imports. ANYgeometry supplies the physical shape. Mesh checks do not establish solver accuracy.

## Structured options

Use `mesh_prism(shape, resolution=counts, graded=True, topology="quad_first",
max_panels=12288)` with an ANYgeometry WetPrism. Use
`nominal_resolution(shape, spacing)` for counts from a nominal local interval
in metres. Grading redistributes those intervals. Diagonals and sloping
panels may exceed the target. The default keeps natural tip triangles.
With `topology="triangles"`, each quad is split along its shorter diagonal,
in parent order. The triangle budget is twice the base count minus four
times the beam strip count. Both routes check boundary conformity.
`anymesher.panel_inspection` provides panel metrics and topology diagnostics.

## `build_prism_panels`

```python
wet, lid = build_prism_panels(length=, beam=, taper=, draft=, slope_x=, slope_y=,
                              rotation=, origin=, resolution=(ends, middle, across, vertical),
                              graded=False, max_panels=12288)
```

* Local frame: x along length (centred), y across, z from the keel plane (0) to the
  inclined waterline `draft + slope_x*x + slope_y*y` (legacy `a`, `b`). World points
  are `origin + rotation @ local`; the waterline is then set to exactly world z = 0.
* Outputs are immutable `PanelMesh` objects with read-only `.vertices` (float64, n x 3),
  `.faces` (int64, width 3 or 4, mixed triangles padded with -1) and `.face_sizes` (3 or 4).
* The recipe, cosine spacing (`graded=True`), panel order, first-seen vertex order and
  winding follow the legacy ANYmarine `panel_body`/`_mesh`, so mesh hashes are intended
  to be preserved. Ends collapse to a single tip: affected quads become triangles with
  three distinct points. Only outer skin and the lid are built, never an interior lattice.
* Panel count is `2*(2*ends+middle)*(across+vertical)` and is checked against
  `max_panels` before any allocation.

### Refusals (`MarinePanelError`, a `ValueError`)

Non-finite or non-positive dimensions; `taper >= length/2`; non-rigid rotation or
`rotation[2,2] <= 0`; counts that are not plain `int` in 1..256, `across < 2`, non-`bool`
`graded`; budget exceeded; dry or too shallow plan corners; waterline inconsistent with
slopes/rotation/origin (checked by ANYgeometry before snapping);
degenerate, non-convex, non-planar or wrongly wound panels; non-conforming or
inconsistently oriented shared edges; wet and lid waterline boundaries that differ.
Nothing is repaired silently.

The lid normal points down, so the lid traverses the shared waterline edges in the same
direction as the wet hull; the check requires the directed boundary edge sets to be equal.

## `refine_triangles(vertices, faces, *, max_panels)`

One uniform 1-to-4 linear subdivision pass. Returns `(vertices, faces)`: original vertices
unchanged and first, then one midpoint per undirected edge in first-use order. Children keep
parent winding; open boundaries stay open. Refuses non-finite vertices, non-integer or
out-of-range faces, degenerate/sliver or duplicate faces, edges used by more than two
faces, shared edges with incompatible orientation, and `4*faces > max_panels` (before
expansion).
