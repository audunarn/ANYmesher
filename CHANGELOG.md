# Changelog

## Unreleased

- Nodes inside a mapped face on a cylinder, cone or extrusion now lie on that surface. They were filled in from the four
  sides alone, which is a little off where an end is cut aslant or is divided in two by another member, and where a
  refinement zone divides opposite sides differently. **Such meshes change by what they were off** (on an extrusion
  that runs aslant from its profile, by more than that), mid-side nodes included: 0.63 mm on a pipe panel of radius 2 m with one divided end, at 0.2 m elements; 0.3, 1.8 and 6.3 mm on a
  quarter of that pipe with an end cut at 30, 45 and 60 degrees, at 0.5 m; 78 mm where a zone of 0.05 m elements stands
  at one corner of 0.8 m ones. Nodes on edges, elements and numbering are unchanged, and so are, to the last bit, panels
  between straight undivided ends with even elements, and flat faces. A beam with a scalar offset along such a face can
  move with the directions of the elements beside it. Where a place cannot be told with certainty the filling is kept
  and a `RuntimeWarning` says why: sides that do not lie on the surface within the tolerance of the model, a distance
  above a quarter of the radius there (on an extrusion, 5 % of the size of the face), an extruded profile that comes
  back close to itself, or a mesh that would fold. Nodes no farther off than twice what the sides of their face are stay
  as they were, without a warning. Ruled, Coons and NURBS faces are filled as before.
- New: `mesh_plate_joint` makes a repeatable solid mesh of a joint of flat plates, from the body that
  `anygeometry.joined_plates.join_plates` gives. It covers plates at right angles, such as a square T, and refuses other joints by name.
  `validate_plate_joint_mesh` checks such a mesh against its body. `VolumeMesh.face_owners` also accepts `JointSurface`
  records of one joined body; face handles work as before. See `docs/PLATE_JOINT_MESH.md`.
- Quad-first could stop with `UnboundLocalError` when it repaired a plate element whose four corners all lie on edges or other
  fixed points. If a corner of another element had been moved before, such an element was instead left out of the element
  list of its face, and the finished mesh was refused with "final boundary changed". The element is now divided into two
  triangles or reported, like any other. Other meshes are unchanged.
- A mapped mesh is compared with the surface of its face. It is filled from the four sides alone, and nothing checked the
  result: **a cone stored as one face, or a cylinder wall with only one of its rims, was meshed as a flat disc across that
  rim, without a message.** A face whose single rim goes round its cylinder, cone or closed extrusion is now refused by
  name in every strategy; divide it into panels. A face with four declared corners that bulges between its sides, such as a
  round piece cut out of a pipe wall, was filled too flat. Where the filling is more than 0.5 % of the size of the face
  off its surface, Automatic now meshes the face natively, on the surface, and `strategy="mapped"` and `generate_mesh`
  refuse it. `check_mappable` reports such faces. Other meshes are unchanged.
- `remap_mesh_ids` and `remap_source_mesh_ids` carry every record that Automatic, Native and Quad-first write in ordinary
  use. A mesh whose junctions, pipes or plates had been repaired, replaced or sized by such a step could not be given
  permanent numbers, so ANYfem refused to mesh the same project a second time. Node and element numbers in records of the
  published mesh are translated. **Records of a refused candidate (`rejected_candidate`, `aligned_quality`,
  `rejected_fallback_quality`, rejected attempts and the like) keep that candidate's own numbers**: they were refused, or
  translated by mistake where a number happened to occur in the published mesh too. Unknown, malformed and stale records
  are refused as before. Generated meshes are unchanged. Two records are corrected. In a mesh that mixes Quad-first and
  Native faces, the shared stations of the opt-in frontal route kept the node numbers from before the merge; merged rows
  now carry `"numbering": "merged"`. An inspection-only mesh could list problem elements of a mesh that was
  thrown away; its triangles are now measured on the published mesh.
  Still refused: `boundary_orientation`, `cylindrical_refinement` and `deferred_cylindrical_recombination` (evidence bound
  to one exact mesh), joined parallel meshes with triangles, and curved material faces without their live source.
- Automatic has a last step for a mesh that misses `structured_options` only because a few neighbouring elements differ
  too much in size. (A mesh that meets those limits and misses stricter `quality_options` is refused as before.)
  When every method has been refused, it makes the best mostly four-sided candidate again and moves a few free points
  beside those pairs along their own plane or cylinder. All limits are unchanged, and points on edges, joints, members
  and mapped grids stay put. **Some models that were refused now get a mesh**, for instance pipes through plates; a model
  that got one keeps it. The mesh carries a `growth_point_repair` record.
- A failed triangle repair (`S3RepairError`) is refused without first evaluating the surface direction of every plate
  element, which took from seconds to many minutes on cut pipes. A plate element whose surface direction cannot be
  evaluated is then no longer reported instead. The full check still runs and decides as before where a plate element has
  a missing or conflicting owner or too few or missing nodes; where a number in the mesh or the geometry is not finite or,
  unless zero, not between 1e-50 and 1e50; where NumPy or the warning settings let a calculation stop with an error, or
  NumPy is set to report underflow; where the geometry model holds a table of the caller's own; for several owners under an angular tolerance of one; and where the kind of refusal
  decides what Automatic tries next (refined panels) or offers for inspection (quad-first). A function that a program has
  put in the place of one of ANYmesher, ANYgeometry or NumPy may be called for fewer elements.
- An ANYgeometry `CancellationSignal` no longer changes the mesh of a NURBS face or slows it down: it is meshed as
  without one, and the signal is checked beside it. **Meshes and refusals made with a signal change.** Ordinary callbacks, and
  requests with a metric provider or a registered triangulator, keep their path and results.
- Meshing a NURBS face whose chart is stretched more than 1.25 to 1 now ends. The refinement chose and placed points in
  chart coordinates, kept repairing one spot and ran to its insertion limit, for instance on an ordinary clamped
  12 x 6 m panel. It now works in the true shape there. **Meshes of such faces change**; planes, cylinders, cones,
  extrusions and less stretched NURBS faces keep theirs.
- The triangle stage (S3 qualification) of a large mesh is faster. The surface directions of plate elements, and of
  elements on trimmed full-turn cylinders, are evaluated by face where the installed ANYgeometry has
  `closest_point_normals`; the repair copies the mesh only for an edge flip that passes its local check; and the edge
  check looks only at the shells around the triangles. Meshes, records and refusals are unchanged.
- With `ANYMESHER_PROJECTION_WORKERS` set, the S3 surface-direction pass no longer sends trimmed full-turn cylinder
  faces to the workers. ANYgeometry now answers them faster than the workers start. Part-turn cylinders and faces with
  holes are sent as before. Meshes and reports are unchanged.
- The quad-first quality repair looks at whole faces first. Cells far from every limit skip the scalar evaluation; cells
  near a limit, repairs, refusals and cancellation polls are unchanged, and so are meshes and records. The repair no
  longer starts projection workers when this applies, because starting them cost more than it saved.
- Planar validation decides cells that clearly pass every shape gate in batches. Cells near a limit, refusals and the
  reported extremes still come from the scalar code. Reports are unchanged.
- The guided front commits a plain "two triangles become one quad" step directly, and candidate reads of edge
  incidence no longer rebuild the map of all staged changes. Meshes, reports and refusals are unchanged.
- The Q4 pair graph and the guided front share one batched test of which triangle pairs form an admissible quad.
  Pairs close to a quality limit still use the scalar test. Meshes, reports and refusals are unchanged.
- The quad optimizer checks each node move on the cells around that node once the whole face has passed, instead of
  validating the whole face after every move. Meshes and reports are unchanged.
- Planar triangulation checks its domain, hull certificate and finished cells in batches, and decides exactly
  cocircular points in integers. Cells, order, refusals and cancellation polls are unchanged.
- New `anymesher.mcp_provider`: the `mesh` domain for the `anyxmcp` host, registered as an
  `anyxmcp.providers` entry point. It wraps `MeshAutomationSession`; no mesh changes.
- `save_mesh` can store the hash of the geometry document (`geometry_sha256`). `mesh_from_dict` refuses ids and
  coordinates that it used to convert: fractional or text ids, one id written twice, wrong node counts, NaN.
- The adaptive quad-first interior seed and its reseed audit settle most distance decisions in batches and
  leave the rest to the original scalar code, so points, order, refusals and cancellation polls are unchanged for
  meshes built through the public mesher. Callbacks that change NumPy error settings during a mesh call are not
  covered.
- The [Python API](docs/API.md) now exposes `GeometryMutationPolicy`,
  `OverlapPolicy` and `QuadQualityRejected` from the package root. These are
  the existing classes. Regional exports appear in `dir(anymesher)` and
  still load on demand.
- Quadratic material generation requests exact provider stations for both
  corners and midsides. Switching station modes refreshes the chord receipt.
  Linear sampling keeps its ordinary station contract.
- Parameterized cylinder projections use the native support on a detached
  evaluator. Ownership and orientation remain with the original model.
- Qualification builds handle exited compiler processes during supervision.
  Linux controller tests run in dedicated child interpreters.

- Planar native faces: the parameter-chart fallback is skipped when it would subdivide the boundary, which could end
  in "mutable T3 topology lost splittable edges" (typically Plane vectors shorter than one), and its result is
  rejected if a boundary node is not a registered station; the physical-chart mesh is kept. Such requests can still
  fail later with other errors, and the same message remains possible if the uv chart merges very short segments.
  A request that succeeded before while the discarded fallback had reserved a shared-edge node id may now get
  different node numbering.
- **Changed result for requests that refused before (owner decision 2026-12-04):** when mapped-face seeding is proven
  to have no solution, an explicit non-strict `native` request retries once with its planar faces released (recorded
  in `hybrid_diagnostics["seeding_release"]`), and non-strict linear Automatic recovery tries `quad_first` instead
  of continuing to its triangle recipe. Strict-method requests and direct `auto` hybrid calls still refuse.
  The Automatic fallback applies only when the request turns the automatic structural connections off (quad-first makes
  none) and holds no one-shot values. Like the existing recovery routes it drops `structured_options`; an explicit
  `quality_options` still applies. A request with any control quad-first would not
  honour (strict certification, audit policy, change set, supplied seeding, non-default native options,
  `recombine=False`, a native backend other than `auto`/`python`) keeps the refusal.
  So does any request value that is not an exact built-in type or a library option class (NumPy values included).
  - **Known limits (owner accepted 2026-12-04).** With cylinder ring stations, the ringed attempt is retried without rings
    only before the final quality gate, so the fallback can refuse a requested quality policy that the unringed mesh would
    meet (follow-up: move the ring retry past that gate). Library option objects are trusted as built: the value check does
    not look inside them, and a `quality_options` mapping holding a `MeshQualityPolicy` keeps the refusal.
  Automatic's `layout_policy="existing"` counts as no choice: the fallback uses quad-first's adaptive layout.
- Edge seeding that cannot settle is now checked exactly for contradictory opposite-side equations. When they have
  no solution the refusal is `SeedingInfeasible` (a `SeedingConflict`) naming the faces and edges, instead of
  "did not settle within N sweeps". The check runs only after the repair has given up; successful requests are
  unchanged, and a system not proven infeasible keeps the previous refusal.
- **Changed meshes (owner decision 2026-12-04):** on the adaptive quad-first route with a uniform size, straight
  lines parallel to a cylinder axis now share axial ring positions when a cylinder face's two sides end at
  different positions (mitres and other oblique trims). Plates on those lines get the same rings; end cells are
  0.35 to 1.35 target sizes. The strips are seeded on the rings, which are mandatory edges, and have
  round(width / size) elements across instead of cell-centred points. Node numbering and mesh hashes of such
  models change. Faces whose sides end together are unchanged. Rings apply only when every meshed face is
  quad-first and no beam edges or members are selected. If a ringed attempt is refused,
  the call is repeated without rings and records `ring_stations_fallback`.
- **Changed result (owner decision 2026-12-04):** with `allow_inspection=True`, a mesh carried out of a qualified-S3
  refusal is now checked against the requested quality policy (`quality_options`, or `structured_options` on a
  quad request) before it is published as `inspection_only`. If it fails, the request raises the original refusal
  with a note naming the violations; a regenerated candidate that fails now does the same instead of raising the
  quality error alone. Requests without a quality policy, or that meet it, are unchanged.

- Native point location failures ("native point location did not converge" / "left the super-triangle"): the
  compiled in-circle and orientation filters now bound roundoff from the determinant they evaluate, before any
  cancellation, so almost collinear stations are no longer certified with a wrong sign.
- **New refusal (contract, owner decision 2026-12-02):** the native predicates and triangulator raise
  `CoordinateRangeError` for a coordinate with `|x| > 2**200` or `0 < |x| < 2**-200`; zero stays allowed.
  Private `_native` bindings other than `constrained_triangulate` are not entries of this contract.

- Qualified-S3 preparation checks quad owner authority after repair (contract P1b, owner decisions 2026-11-28/29).
  The owner-authority pass before repair evaluates only the triangles' owner normals, the only ones repair
  uses; quads are checked by the existing pass after repair.
  - **When it applies:** only for library inputs: an exact `Mesh` and `GeometryModel` outside a transaction, exact
    `S3RepairPolicy`/`S3QualityPolicy` types, a NumPy error state without `"call"`, and library or plain data
    throughout (every mesh attribute, the geometry tolerance, and the used faces, surfaces and boundary curves).
    All other inputs take the original route unchanged.
  - **How it stays exact:** before any evaluation, the raw owner inputs of every shell (kind, face, exact corner
    coordinates in order) and the face-use records (by identity, so orientation and sheet are included) are
    snapshotted. Every quad must reach the pass after repair on those same inputs and on the same routed UV, with
    the geometry revision unchanged. If a quad does not, or anything after the snapshot raises, the original full
    pass over the input mesh is replayed first and its refusal wins.
  - **Results:** for library inputs, meshes, owner normals, sources and S3 records are bit-identical. Refusals keep
    their type, message, element, cause and context; **only their timing changes**: a model whose quad lacks owner
    authority is refused after the repair request instead of before it. Side effects of that earlier repair work,
    such as NumPy or Python warnings emitted before the late refusal, are part of the accepted timing change.
  - **Inputs changed during the call:** if the caller's mesh or the prepared geometry no longer matches the snapshot,
    the result is a typed refusal (`S3OwnerAuthorityError`, "qualified-S3 inputs changed during preparation") and
    never an admission.
  - **Scope of "a refusal never becomes an admission":** inputs without caller hooks, the same scope as the
    2026-11-25 identity contract (library types and plain containers).
  - **Not defended:** caller hooks. Subclasses of library types, custom surfaces or maps, metaclasses, copy hooks,
    warning handlers, custom policies, NumPy error callbacks, monkeypatching and concurrent mutation may observe
    the new evaluation order. They may then see a different refusal, a different exception, or a different
    admission decision. As defence in depth, the gate compares types by identity, checks a type before reading
    attributes, and runs no caller code. The snapshot, taken before any evaluation, turns a mid-call change of the
    caller's mesh or the face-use records into the typed refusal above.
  - **Measured** on the tripod (86,311 shells, 2,553 triangles, development PC): the pass before repair goes from
    27 s to 1.8 s, and the mesh job from 330 s to 308 s, with an identical digest.
- Automatic recovery: an explicit quad-first request is now attempted first when the analytic-trim hint
  would have put the native frontal recipe in front of it (ANYfem GUI tripod, 2026-11-28: the GUI's
  quad_first request with method recovery on failed after ~975 s on a native frontal mesh, while the same
  request without recovery meshed). The recipe list is unchanged; the request (quad_options given and
  valid, not strict) runs once before it. Contract (owner decision C1): outcomes are identical to the
  previous order except (a) a successful speculative attempt is the result, (b) the attempts list gains
  one leading entry marked `"speculative": true`, and (c) time and cancellation belong to the explicit
  request that runs first: a cancel during it cancels the job and its time counts against `max_seconds`.
  After a failed speculative attempt the previous recipe list and bookkeeping run unchanged, and their own
  quad-first step replays the remembered outcome (any exception, by identity) instead of meshing again.
  The speculative attempt runs only for plain request values that reading cannot use up (None, numbers,
  str/bytes, enums, mappings, options objects, tuple, list, range, frozenset, numpy arrays; contract D1);
  any other value, a bare `strategy="quad_first"` without quad_options, invalid quad_options and strict
  requests keep the previous order exactly. Scope: "identical to the previous order" covers plain-type
  inputs; contrived inputs (custom iterables, overflowing numbers, shared iterators, raising streams,
  hooks) are out of scope.
- Native frontal refinement refuses a proposed point that would join a vertex closer than 1e-3 of the
  local metric target (checked on the proposed cavity before commit, rolled back on refusal, counted in
  `report["near_duplicate_rejections"]` only when it fires). On a 0.319 m x 19 m strip meshed on a
  unit-square chart, refinement had inserted points 1e-7 m apart and published zero-area triangles.
  Results where the guard does not fire are unchanged; an invalid budget-limited frontal mesh is still a
  plain `MeshValidityError`.

- CI: the full-profile pytest legs run the whole suite (no `--maxfail=1`, `--continue-on-collection-errors`) and list failed test ids per leg
  (`tools/ci_failed_ids.py`, job summary and artifact), so a red leg can be compared with `main` by test id.
- CI: the S0 frozen-source baseline step is reported but no longer stops the test legs. A failed S0
  (currently the compiler proof, frozen mesher ref `aa19c0f` predates `native_cpp.py` up to `210e56a`)
  used to end every full-matrix pytest leg before any test ran. Tests that need the baseline are now
  skipped with the reported reason, and the baseline is required exactly when S0 succeeded. How a
  reviewed build-file change moves the frozen reference: `docs/ci-s0-baseline.md`.
- Build the native extension with value-safe floating point: `-fno-fast-math
  -fno-unsafe-math-optimizations -fno-associative-math -fno-reciprocal-math -fno-finite-math-only
  -ffp-contract=off`
  after any inherited `CFLAGS` on non-Windows platforms, and pin MSVC's
  default `/fp:precise`. The exact orientation and in-circle expansions rely on separately rounded
  operations (Dekker split, two_sum, two_product). GCC's default cross-statement contraction on an
  FMA target (`-march=haswell`, aarch64 Linux) made `split` wrong for every tested input. Builds
  under `-ffast-math`, `-fassociative-math` or `/fp:fast` now fail to compile. Measured: GCC 13 at
  the default x86-64 target compiles `_native.cpp` to byte-identical machine code with and without
  the flag, and MSVC defaults are unchanged. On FMA targets that contracted before (for example
  macOS arm64 with Apple clang's within-statement default, not measured here), raw float values of
  `_native.orient2d`/`incircle`, filtered predicate decisions and native-v2 metric arithmetic can
  change in the last bits, and with them near-degenerate connectivity. A new probe
  (`_native.exact_arithmetic_probe`), `tests/test_exact_arithmetic_contraction.py` and the release
  wheel smoke (native-required) check the compiled transforms against exact rational arithmetic.
  Supported: the default GCC, Clang and MSVC floating-point semantics. Builds under
  `-ffinite-math-only` or x87 excess precision (`FLT_EVAL_METHOD != 0`) also fail to compile, and
  the check fails when subnormals are flushed after import. Inherited options that are neither
  reset nor detectable are unsupported, for example Clang's `-fdenormal-fp-math=positive-zero`.
- **Speed, results unchanged.** The finite-hull triangulation fallback runs natively: when the
  compiled extension provides `finite_hull_seed`, `_finite_hull_seed` hands the fan seed, exact
  point insertion and Lawson flips to C++ (`_finite_hull_native.hpp`) for exact float64 (n, 2)
  finite ndarrays with distinct hull rows and n < 2**28; the hull, the completeness check and the
  refusals stay in Python, and without the extension the Python routine runs unchanged. The C++
  predicates use the Python predicates' float filters (same IEEE operations, no FP contraction)
  and exact integer arithmetic otherwise, so every orientation/in-circle sign is the Python one.
  Callbacks: the same stage objects at the same points, the same snapshot check after each call,
  and on a change the routine continues on the live array through the original Python
  predicate expressions. Floating tripod, 615 captured calls: identical results, 10.2 s native
  replay on the development PC (312.9 s Python capture on the bench PC). Same identity contract as
  the entry below. Added to "not defended" (owner, 2026-11-25): the Python frames between the
  routine and its callback (the engine calls the callback from C), and so `RecursionError` near
  the recursion limit, caller-frame inspection, warnings attributed by `stacklevel` (and
  module-based filtering of them), traceback contents, and tracing/profiling hooks. Also (owner,
  2026-11-25): direct calls of private native functions and interpreter-level hooks (gc
  callbacks, `gc.get_objects` tampering) are not defended for results; memory safety is kept. Also
  (owner, 2026-11-25): finalizer timing of user objects attached to inputs (for example dtype
  metadata). Tests: `tests/test_native_finite_hull_seed.py`,
  `tests/test_tripod_speed_identity.py` (both routes); scale harness `tools/fhs_native_harness.py`.

- **Speed, results unchanged.** A quad-first shortcut, measured on the floating tripod example
  (48 webs, 0.5 m): the Python finite-hull triangulation fallback (615 of 1005 planar seeds) skips
  cells whose closed bounding box excludes the point being located and feeds its predicates Python
  float tuples (313 -> 167 s over the 615 captured calls, identical results). Identity contract (owner, 2026-11-25): bit-identical results, refusals,
  exception types and messages and callback order for every input built from the library's own
  types (exact `GeometryModel`, `Mesh`, anygeometry surface classes, `TolerancePolicy`) and plain
  containers (dict, tuple, list, int, float, exact float64/integer ndarrays), under NumPy's default
  error handling and Python's default warning filters; cancellation callbacks may raise and may
  change array contents or shape. Every shortcut is guarded by a total allow-list that never calls
  user code and declines to the original route otherwise. Not defended: observing how many times
  internal predicates or evaluations run (call counts, repeated identical warnings), buffer reads,
  monkeypatching of library internals, metaclass tricks on library classes. Tests:
  `tests/test_tripod_speed_identity.py`.

- **Behaviour change.** A scalar beam eccentricity now stands a stiffener off on the side of its
  plate's surface normal (`GeometryModel.face_normal`) on every meshing route. The nodal normal
  averaged raw element normals, so the mapped route took the face loop's side, while nodes
  without quads fell back to the face normal. A plate whose loop opposes its explicit surface
  (for example a clockwise loop on a +z `Plane`) therefore got its stiffener on the opposite side
  depending on the route. Element normals at a beam line are now aligned with their owner face's
  normal, and triangles count. An element there without an owner face refuses. Vector
  eccentricities are unchanged. See MIGRATION.md.

- Mesh a face created without a surface in its physical chart when its
  topology Coons map is exactly affine (four straight sides, parallelogram
  corners). Such a face with a neutral hole was meshed in its unit parameter
  square, so a 2 x 0.5 m strip produced 4:1 stretched cells and qualified-S3
  admission refused its slivers (minimum angles down to 5.7 degrees). The face
  now meshes exactly like the same plate built with `add_plate`. Trapezoids,
  curved sides and explicit Coons boundaries keep their parameter chart.

- End the structured route's fallback chain with one growth-limited native
  candidate. Native selection prefers a boundary-collar candidate for its
  alignment even when its recombined cells break the element-growth limit;
  the collar corners of rectangular plates reach growth 1.56-1.88. A plate
  with a circular hole, which always goes native, was therefore often rejected
  on growth (the 2 x 0.5 m strip at every size tried) although the baseline
  candidate (growth about 1.2) was admissible. When the chain would otherwise
  raise `StructuredQualityRejected` on growth, it now meshes once more with a
  selection in which such a collar cannot outrank a baseline that meets the
  limit, and accepts that candidate only if it passes the same gate.
  `mesh.hybrid_diagnostics["growth_limited_native_candidate"]` records it.
  Meshes the chain already accepted are unchanged. Candidate diagnostics also
  report each candidate's `published_growth`.

- Give `punch_circular_hole` patches the planar support of their parent: the
  parent's Plane, or for a face without one a Plane in the validated face plane
  that keeps the face orientation and covers the face. The patches previously
  had topology Coons markers, which an arc side leaves without analytic or
  bilinear support, so structural intersection planning refused any model with
  more than one face.

- Require ANYgeometry 0.4.5, the version that ANYgeometry commit a534b0d declares
  in source and in its independently built wheel. The authored-root and
  material-surface paths import owner APIs that the earlier pins (26e7e3c,
  830220b, 2879048) do not provide. The release wheel check and all CI jobs
  pin that same commit.

- Declare threadpoolctl as the optional `diagnostics` extra for the per-worker
  thread-count report. Without it the report records the counts as unknown.
  The private authored-project adapter no longer imports ANYfem; its two ANYfem
  checks are passed in as a `ProjectReferenceScope`.

- Keep stations that lie exactly on a hull edge in the boundary used by the
  finite-hull completeness check (`_convex_hull(..., retain_collinear=True)`).
  The monotone chain had dropped them, so the Python backend could not mesh
  the thin hybrid triangle case. The quad-first MCF expectations in
  `tests/quad_first_planar/test_pq6_geometry_mcf.py` are re-baselined to the
  complete 81-triangle seed; the public area stays 8.5. Four tests that need an
  installed or pinned ANYgeometry wheel now skip with a stated reason when this
  environment imports a source checkout.

- Skip element candidates that cannot satisfy the parametric inversion when a
  curved attachment station lies on a linear host face, and cache face-local
  coordinates for one connectivity application. Results are identical; on the
  15 m barge single pass the connectivity stage drops by about a fifth
  (27.1 s -> 21.0 s wall, interleaved, identical mesh digest).

- Mesh a planar face in its physical chart whatever else the model contains.
  Previously a face that was the only face of its model was meshed in raw
  parameter units, so a plate with sides other than one metre was sized
  incorrectly (a 2 x 1 m plate had a mean edge of 0.29 m instead of 0.18 m as
  in a larger model). The face-count condition and its parallel-route
  workaround are removed. Unit-square plates and multi-face models are
  unchanged.

- Add opt-in component-parallel meshing: `generate_hybrid_mesh_result_parallel`
  meshes components that ANYgeometry's `plan_independent_components` certifies
  as independent in separate processes and joins them. Components travel as
  `ModelClosure` transport messages. Anything not certified (older ANYgeometry
  without the planner, a refused partition, one component, unsupported options)
  runs on the serial route, with the reason in
  `mesh.hybrid_diagnostics["parallel"]`. Node and element numbering differs from
  the serial run and no audit or structural-preparation report is produced.
  The route accepts `working_copy`, selections naming every face and member,
  `interactive` certification without a change set, and a precomputed seeding.
  `ParallelOptions.executor` accepts a warm spawn pool. See
  `docs/PARALLEL_MESHING_STUDY.md`.
- Compute the shell-node set once per connectivity pass instead of once per
  junction. Results are identical; the connectivity phase of a 48-member
  crossing grid drops from 5.7 s to 0.6 s.
- Speed up the experimental quad-first route and the shared pure-Python
  triangulator. Results are unchanged. Five whole-mesh scans are gone:
  - Bowyer-Watson now finds cavity candidates through a uniform grid instead
    of scanning every live triangle per inserted point, and it keeps
    triangles in reusable slots.
  - Constrained triangulation no longer rebuilds the full edge incidence for
    every segment that already is an edge.
  - PSLG segment splitting prefilters points by bounding box.
  - `QuadMeshState.cells_at` reads the node/edge maps instead of scanning
    every cell.
  - Seed-lattice containment (uniform, graded and adaptive) is decided for
    the whole candidate grid at once.

  On the 10 m x 6 m plate benchmark, 6,000 Q4 now take 4-5 s instead of
  12-16 s, and 12,298 Q4 take 10 s instead of 52 s. The adaptive layout at
  about 6,000 Q4, with or without a hole, drops from 19-24 s to 5-6 s.
  Scaling is now close to linear. The quad-first output is identical to 0.5.1
  on 86 planar, curved, refined, quadratic and adaptive cases.
- Speed up curved quad-first repair and quadratic promotion without changing
  results:
  - Face-chart dispatch resolves the optional `anygeometry.meshing` import
    and method signatures once per process, instead of a failed import
    search on every chart call.
  - High-order validity certification evaluates its Jacobian from exact
    single-point shape gradients and reuses repeated parameters.
- ANYmesher gains more from the next ANYgeometry release (0.4.5 candidate,
  `claude/projection-perf`), which makes projection, topology Coons
  evaluation and cylinder-atlas qualification faster with bit-identical
  results. No dependency change is needed; meshes are identical with 0.4.4.
  With both, the 72-case IS1 curved corpus drops from 104 s to 32 s, and
  meshing a hole-punched plate drops from 646 s to 165 s.

## 0.5.1 - 2026-09-28

- Fix mapped meshing of faces whose four declared sides fold under the
  transfinite map, such as an L-shaped plate with its re-entrant corner inside
  one mapped side. Through 0.5.0 the automatic strategy published such a mesh
  with nodes outside the face and overlapping elements, and native meshing of
  the same Plane face failed. The automatic strategy now meshes these faces
  natively, the explicit mapped strategy refuses them, and `check_mappable`
  reports the fold. Native meshing of a Plane face uses the plane's exact
  chart instead of the clipped four-corner patch. A face without a surface
  whose derived Coons surface folds now fails with an actionable error.
- Add an experimental, opt-in quad-first route (`QuadMeshingOptions`,
  `quad_options=` and `layout_policy=` on `generate_hybrid_mesh_result`).
  It covers planar faces with holes and concavity, owner-certified cylinders,
  analytic cones and ruled/Coons surfaces, linear Q4/T3 and quadratic Q8/T6
  output, and straight B3 members. It preserves exact source-edge station
  identity, transactional publication and cancellation. The default
  `quad_options=None` path is unchanged. The quad-first route was not part of
  the 0.5.0 release; its output and diagnostics may still change.
- Quad-first publishes only shape-admissible elements. Every Q4 needs a corner
  scaled Jacobian of at least 0.20, corners within 20-160 degrees and an edge
  ratio of at most 10. Residual triangles need a smallest angle of at least 15
  degrees. Tolerances are scale-free. Near-degenerate candidates stay
  triangles, residual triangles are improved by bounded diagonal flips, and a
  final element that still fails raises `QuadQualityRejected` instead of being
  published. Validation diagnostics report the worst element metrics and the
  active gates.
- Speed up the quad-first route and the shared pure-Python triangulator
  without changing any result. The Bowyer-Watson cavity search uses a
  conservative circumcircle pre-filter in front of the exact `incircle`
  predicate, ring containment is vectorized, the front driver keeps O(1)
  cell-kind counts, and seeding uses bucketed spacing checks. A 6,000-quad
  plate now takes about 31 s instead of several minutes. Quad-first seeds stay
  on the Python reference triangulation because the compiled backend breaks
  cocircular ties differently.
- Add `tools/build_quad_workers.py`, a cross-platform build for the optional
  quad-first MCF and TinyAD worker executables. The workers are not shipped in
  wheels; without them those stages report `UNAVAILABLE_SKIPPED`. CI builds them
  and runs the worker-dependent tests with `ANYMESHER_REQUIRE_QUAD_WORKERS=1`.
- Qualified-S3 admission now fails only below the solver's requirement. The
  new `S3_ADMISSION_FLOOR_POLICY` (smallest angle 15 degrees, normalized area
  0.30; other limits unchanged) is `DEFAULT_S3_QUALITY_POLICY`, backed by
  ANYsolver's reduced-angle qualification of the E4-PL S3 V2D element. The
  previous 30 degree envelope stays as `S3_TARGET_QUALITY_POLICY`: bounded
  repair and `prepare_qualified_s3_mesh` still work towards it and report any
  shortfall (`S3RepairResult.target_met`, record `quality_target`) instead of
  raising. Pass `quality_policy=S3_TARGET_QUALITY_POLICY` to keep the strict
  behavior. The production record is now
  `ANYMESHER_QUALIFIED_S3_PRODUCTION_PREPARATION_V2` and carries both
  policies. Shape limits are compared with a 1e-12 tolerance, so a triangle
  built exactly on a limit is no longer rejected by rounding.

## 0.5.0 - 2026-09-04

Alpha preparation: final source, platform, installed-wheel, performance and
hosted-CI qualification remains pending. This entry is not release approval.

- Add immutable native-v2 options and serializable spatial metric controls while
  retaining the byte-compatible legacy lattice and metric defaults.
- Add deterministic SPD metric evaluation, physical/chart pullback, gradation
  limiting, and optional GIL-releasing C++17 kernels with Python oracles.
- Add an atomic mutable T3 topology, protected-edge contracts, component-owned
  shared seed identities, and deterministic canonical export.
- Add opt-in planar Frontal-Delaunay insertion with bounded queues, metric-aware
  off-centres, cancellation, geometry-limited diagnostics, and quality guarding.
- Extend the opt-in route to owner-certified cylindrical patches and connected
  sector assemblies using physical chart lengths and topology-owned shared
  boundaries. Full-cylinder support uses connected sectors, not new single-face
  periodic topology. Other curved surface types remain outside this extension.
- Retain Python reference behavior while introducing persistent native topology
  storage and immutable local incidence, geometry, row and export caches.
  Keep protected identities, failed-candidate isolation and existing defaults.
- Add the frozen native-v2 baseline corpus and performance acceptance envelope.
- Require ANYgeometry 0.4.3 or newer within the qualified 0.4 line so clean
  production installs cannot resolve an older, unqualified geometry runtime.
- Defer field-guided quad-first meshing to a later release. Existing boundary
  collars and triangle recombination do not implement orientation-field solving
  or advancing quad fronts; no `field_guided_front` option is included.

## 0.4.0 - 2026-09-03

- Change the project license prospectively to the Mozilla Public License 2.0.
  Earlier published versions retain their historical license terms.
- Declare original project documentation under Creative Commons Attribution
  4.0 and add an explicit third-party dependency notice inventory.
- Add release-time assertions for the MPL SPDX expression and required license
  and notice files in source and binary distributions.

- Bind qualified triangle admission and deterministic bounded repair to the
  accepted S3 V2D formulation identity for the coordinated 0.3.2 activation
  candidate. Failed admission remains a typed failure with no legacy fallback.

- Score and refine native surface candidates against angle, scaled-Jacobian, and adjacent-element-growth limits in addition to aspect ratio, preventing quality-invalid slivers from being selected for automatic fallback.

- Propagate short imprint-edge spacing across arbitrary native face boundaries before triangulation, preventing acute and rapid-growth transitions without moving topology-owned nodes or relaxing quality policy.

- Allow automatic native fallback to refine edges from rejected structured faces instead of retaining their structured seed solution as hard overrides; mapped/native interface seeds remain locked and conformal.

- Preserve declared transverse plate-junction edges through upstream imprinting and structured-layout edge descendants so valid three- and four-shell junctions pass strict quality validation.

- Refine native seeding across thin four-sided imprint fragments so opposite intersection curves retain compatible divisions without relaxing structured quality limits.

- Preserve declared plate-junction incidence when meshing geometry that an upstream owner has already imprinted along an exact shared transverse boundary.

## 0.3.1 - 2026-08-27

- Permit structured shell edges with more than two attached shell elements only when they are exact node segments derived from an explicitly applied plate/plate intersection; undeclared non-manifold edges remain hard failures.
- Preserve declared plate-junction edge evidence through mesh serialization and add structured crossing-plate and fail-closed regressions.

## 0.3.0 - 2026-08-25

- Add a provider-neutral, strict JSON mesh command protocol with capability
  discovery, geometry selection, bounded mesh queries, revision-bound planning,
  atomic candidate publication, and typed failures.
- Add qualified commands for mesh controls, scope, edge divisions, local
  refinement, generation, and bounded in-memory undo/redo without exposing raw
  node or element mutation.
- Add a long-lived `anymesher automation` JSON Lines transport. Natural-language
  interpretation, model clients, credentials, network access, and filesystem
  paths remain outside command payloads.
- Require ANYgeometry 0.4 for its provider-neutral quantities, selectors,
  canonical entity handles, errors, and automation protocol primitives.

## 0.2.5 - 2026-08-22

- Add a bounded global structured-layout planner with exact shared-edge seed
  equations, mapped promotion, planar radial and O-grid partitions, immutable
  preview/application reports, and deterministic semantic hashes.
- Enforce the public `quality_v2` policy on the generated mesh. Explicit
  mapped requests now fail closed; automatic requests may use the recorded
  native fallback when the structured candidate violates quality or growth
  limits.
- Prepare plate/plate, beam/beam, and beam/shell connectivity on a detached
  geometry clone through ANYgeometry's public query/plan/apply contract.
  Coplanar positive-area overlaps are blocked until the user runs the explicit
  Fragment Overlaps geometry operation.
- Preserve face metadata, parameterization, exact topology lineage, edge seed
  intent, refinements, structural preparation provenance, and source-bound
  mesh associations across detached partitioning and meshing.
- Bound candidate, face, edge, block, and element work; add cooperative
  cancellation checkpoints; keep GUI, hardware, and long-running tests
  explicitly opt-in.
- This is the next public release after 0.2.3. Version 0.2.4 was used only as
  an internal integration milestone and was not published.

## 0.2.3 - 2026-08-21

- Replace the native rectangular interior-point grid with a deterministic
  staggered triangular lattice that stays clear of protected segments.
- Add bounded protected-edge flips, constrained smoothing, and at most two
  local refinement rounds while preserving boundary, shared, and explicit
  node coordinates.
- Report scaled Jacobian, angle, poor-element, point-budget, and per-face
  optimization diagnostics without rejecting an unavoidable valid mesh.

## 0.2.2 - 2026-08-21

- Require ANYgeometry 0.2.2 and consume its exact boundary-curve CONNECT for
  nonplanar extrusion walls on convex hole-free planar supports.
- Preserve the geometry-owned shared Edge, FaceUse, and Coedge identities
  through hybrid meshing without coordinate-inferred connection or healing.
- Keep unsupported partial, ambiguous, holed, nonconvex, and general
  nonplanar intersections fail-closed, with no backend-default or mesh-format
  change.

## 0.2.1 - 2026-08-21

- Require ANYgeometry 0.2.1 or newer within the qualified 0.2 line, pin the
  accepted geometry source in CI/release workflows, and add a disabled-native
  cell proving absence-only Python fallback and fail-hard explicit native use.
- Change the six native-triangulation public defaults to `auto` for 0.2.1 while
  preserving explicit `python`, fail-hard `native`, and Python fallback only
  when native capability is absent. ANYfem format 6 persists the selector so
  legacy projects remain explicitly Python-backed after migration.
- Depend on ANYgeometry as the single owner of `GeometryModel`, `EntityRef`,
  topology entities, curves, chain sampling and general geometry operations.
- Keep `anymesher.geometry` as exact-identity compatibility imports.
- Keep mapped-face checks, triangle-to-quad conversion and butterfly-hole
  decomposition in `anymesher.decomposition`.
- Preserve the historical mapped `split_face_at`, `split_face_between` and
  `strip_face` behavior in that module while ANYgeometry owns the neutral,
  general-purpose variants.
- Reject neutral triangular and trimmed faces at the mapped-backend boundary
  with a mesh-specific diagnostic instead of restricting neutral topology.
- Rebuild ANYgeometry Bezier splines exactly in the optional Gmsh backend and
  preserve edge association on their generated nodes. Exclude Gmsh's isolated
  circle-centre and spline-control construction nodes from the neutral mesh.
- Verify mapped and Gmsh remeshing from an ANYgeometry generator through owner
  replacement history and semantic groups.

Added:

- **Embeddable mesh selection.** `MesherWindow(on_apply=...)` adds a **Use mesh**
  button, and `open_mesher` opens the same live mesher inside a host Tk
  application.

## 0.1.0

First feature release. The geometry kernel and mapped mesher come from ANYfem,
the primitives from ANYsolver; see [MIGRATION.md](MIGRATION.md) for provenance.

Added:

- **Geometry** — vertices, edges carrying a straight or arc curve, four-sided
  faces, and the decomposition operations (`split_face_at`,
  `split_face_between`, `strip_face`, `triangle_to_quads`,
  `punch_circular_hole`, `check_mappable`).
- **Mapped meshing** — the transfinite Coons mesher, seeding with per-edge
  overrides, and local size-field refinement.
- **Neutral mesh** — `Mesh` with nodes, quads, tris, beams, coupling records and
  the geometry association; `Coupling`, which generalizes the old
  `(beam_node, plate_node)` pair to weighted interpolation over several plate
  nodes.
- **Primitives** — `stiffened_panel_mesh`, `simple_panel_mesh`, `beam_mesh`,
  `StiffenedPanel`, `PanelMeshConfig`, `StiffenerCrossSection`, and
  `panel_edge_nodes` for reading the four panel edges back.
- **Coupling** — Q4 and Q8 shape functions, a reusable structured cell index, and
  `locate_shell_element_at_xy`.
- **Quality** — `verify_mesh_quality` returning a `MeshQuality` record; aspect
  ratio and warp, advisory rather than enforced.
- **Backends** — `generate_mesh(..., backend=...)` dispatching to the built-in
  mapped mesher or to gmsh behind the `[gmsh]` extra.
- **Serialization** — `mesh_to_dict`/`mesh_from_dict`/`save_mesh`/`load_mesh`,
  round-tripping the association as well as the coordinates.
- **Mesher window** — a tkinter form for the primitives with live re-meshing, a
  plan-view preview on a plain `Canvas` and a quality report; entry point
  `anymesher-gui`.
- **CLI** — `anymesher panel|plate|beam|quality|backends`, each with `--json`.

Verified against both sources with both importable at once, and exact rather than
merely close:

- 18 mapped-mesher configurations against `anyfem` at
  `245b82ec68496fde1f8880c6a360f69973208bca` — node IDs and coordinates, quads,
  beams, offset nodes, the structured grid, every association map, the seeding
  divisions, the coupling pairs, and the text of every error raised. Plus the
  refinement path and the split, triangle and butterfly-hole decompositions.
- 96 stiffened-panel configurations against `anysolver` 0.1.3 at
  `8b4553cc680ff925df850e627165fc336615eaba`, over division counts, stiffener
  counts, beam divisions, Q4/Q8 and aligned/uniform transverse grids — node and
  element IDs, coordinates, connectivity, every coupling's masters, shape weights
  and eccentricity, the four panel edge node sets, and the quality report.
  Plus 4 plates, 3 beams and all 5 stiffener profile families.

Changed from the sources:

- **`Mesh.couplings` values are `Coupling` records, not `(beam, plate)` tuples.**
  The interpolated case needs several plate nodes with weights, which a pair
  cannot express. `Coupling.node_to_node` builds the single-master case and
  `coupling.plate_node` reads it back, so the ANYfem edit at strip time is one
  function in `solve/build.py` plus two test lines.
- **`Mesh` gained `tris` and `thickness_of_face`.** The mapped mesher never
  produces a triangle, so both stay empty for it; gmsh does, and dropping them to
  keep the container tidy would silently delete part of the mesh.
- **The chain-sampling helpers moved into the geometry package**
  (`anymesher.geometry.chains`). In ANYfem they lived with the mesher, which the
  geometry package then imported from — so geometry depended on the mesher while
  the mesher depended on geometry. The move removes that cycle with no behaviour
  change. `GeometryError` and `MeshError` moved to `anymesher.errors` for the
  same reason, and are still importable from where they were.
- **`GeometryModel.arc_frame(edge_id)` is now public.** A backend rebuilding the
  model in another kernel needs the circle, not just samples along it; reaching
  into `_arc_frame` from outside the module would have been a naming bug.
- **`PanelGeometry` and `MeshConfig` became `StiffenedPanel` and
  `PanelMeshConfig`**, and lost their material, support-condition and load fields.
  A material name is not a meshing decision and interpreting `"Integrated"` is
  structural convention, so both belong to the consumer. Renamed rather than
  trimmed in place, so a same-named class with different fields cannot be
  mistaken for the original.

Historical limitations in the 0.1.0 implementation, stated rather than worked
around:

- The gmsh backend meshes **planar** faces only, refuses arcs sweeping 180
  degrees or more (gmsh's built-in kernel cannot express one as a single circle
  arc), and does not support eccentric beam offsets. Each refusal names the
  mapped backend, which handles all three exactly.
- `GeometryModel.add_face` required four sides, so the gmsh backend could only
  mesh faces the mapped mesher also accepted. The Unreleased ANYgeometry
  extraction supersedes this restriction: neutral faces may have arbitrary
  valid loops and holes, while the mapped backend still requires mapped
  partitioning.
- Meshing a geometry model from the command line lacked an owner serialization
  format. ANYgeometry now owns that format; ANYmesher's CLI remains focused on
  mesh primitives and saved meshes, while the API accepts a shared model.

## 0.0.1

- Repository scaffolding: packaging metadata under the distribution name
  `ANYmesher`, CI across Python 3.11-3.14 on Windows and Linux, and the layering
  checks that keep the package a leaf of the dependency graph.
