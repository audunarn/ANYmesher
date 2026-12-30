# C++17 meshing core

The first migration covers the in-process C++ core and the existing extension.
The reference for this split is ANYmesher commit `7dc6a45`. The headers are
internal source interfaces. They have no public binary compatibility guarantee.

## Dependencies and entry points

`src/anymesher/native_cpp.py` selects the extension or the existing Python
implementation. `src/anymesher/_native.cpp` registers the CPython methods.
The binding headers beside it own buffers, capsules, Python callbacks, the
GIL, exception translation and result construction. They call the same C++17
headers as the standalone target in `src/cpp`. The core has no Python, NumPy
or third-party library dependency.

| Core headers under `src/cpp/include/anymesher` | Responsibility |
| --- | --- |
| `operation.hpp`, `mesh.hpp`, `topology.hpp` | Owned working mesh, stable indexing, incidence, orientation batches and cancellation |
| `ieee.hpp`, `predicates.hpp`, `triangulation.hpp` | FP guards, scalar predicates, exact expansions and constrained triangulation |
| `ghost_seed.hpp`, `finite_hull_predicates.hpp` | Ghost seed and exact finite-hull sign decisions |
| `quality.hpp`, `quality_operations.hpp` | Planar classification, coverage validation, element metrics and recombination |
| `surface.hpp`, `surface_operations.hpp`, `t3_storage.hpp` | Metric operations, gradation, insertion, flipping, smoothing and persistent triangle incidence |

The finite-hull engine still uses live Python sets, input snapshots and
Python helpers after callback mutation. That traversal stays in the binding.
Its predicates are independent. The T3 capsule name and snapshot layout are
unchanged. General geometric operations belong to ANYgeometry.

## Opt-in mapped Q4 and Q8 generation

Use `generate_mesh(model, backend="mapped", target_size=h, mapped_kernel="native")`
after rebuilding the extension. The default `mapped_kernel="python"` retains
the NumPy path. Forced native selection requires all four mapped operations.
Missing methods raise `MeshError`. The hybrid selector and surface backend
keep their existing behavior.

ANYgeometry supplies edge samples. Python owns seeding constraints, target
sizes, interpolation, edge orientation and shared node IDs. The C++ routines
in `mapped.hpp` accumulate sampled demand, blend the four sampled sides on
NumPy station axes, and emit local offsets in batches of up to 2,048 cells.
The host checks the full grid for folds before reserving interior IDs. It
keeps the existing numbering order, skips Q8 centres and resolves local
offsets against the seeded grid. The private `_mapped_cpp.corner_quality`
diagnostic reports the six existing corner metrics on an XYZ grid, with
step 1 for Q4 and 2 for Q8. It has no role in acceptance or high-order checks.

Mapped kernel validation raises Python `MeshError` after restoring the GIL.
Pending Python exceptions, including signals, take precedence.
The private binding uses immutable native-endian byte strings for float64
samples and results and int64 offsets. The adapter copies the Coons output
into writable storage for mesh node views. A cancelled call publishes no
result to its caller. Verify this route with the standalone core tests,
`tests/test_mapped_cpp.py` and `tests/test_mapped_batch_contract.py` in
fresh required-native and disabled-native environments. See the [restart notes](#resuming-the-c-migration)
for the scope of completed checks.

## Storage and publication

* `anymesher::Mesh` is a private working representation. Python `Mesh` still
  owns public associations, couplings, metadata, numbering and serialization.
  No Python mesh conversion is required by this step.
* Input order sets dense rows. Node and element IDs are independent nonnegative
  signed integers. Sparse IDs remain intact. All element kinds share one ID
  space. Duplicate IDs, repeated nodes in an element, unknown references,
  nonfinite coordinates and wrong arity fail construction. Lookup of an absent
  ID throws `std::out_of_range`.
* The object owns contiguous nodes, elements and flat node-row connectivity.
  Element ranges are half-open, starting at `first` with length `count`.
  Linear and quadratic shells keep corners first, then midsides in edge order.
  Quadratic beams keep start, middle, end. References are borrowed for the
  lifetime of the owning mesh and must not survive a move.
* `shell_edges()` uses external corner IDs and incident element IDs. It skips
  beams and checks edge multiplicity. It does not certify geometric validity,
  midside conformity or orientation. Coincident coordinates never merge IDs.
* The existing `triangle_adjacency` entry point uses the same ordered edge
  accumulation with zero-based row indices. It retains repeated-index behaviour,
  sorted endpoint pairs, incident traversal order and the boundary sentinel
  `-1`. Negative indices take precedence over nonmanifold edges.

## Cancellation and errors

The new mesh and topology interfaces check a borrowed synchronous cancellation
callback during traversal and before returning a complete result. Callers keep
inputs stable until return. A true result raises `MeshError` with
`ErrorCode::cancelled`. The operation owns its unfinished result. A caller
can replace an existing mesh or table after successful construction.

The public metric gradation route snapshots coordinates, connections and
targets before invoking a cancellation callback. Both the compiled and
Python sweeps and their convergence checks use that same snapshot. All
other borrowed buffers, including direct calls to private extension entry
points, require stable inputs through return. Callers must synchronize
concurrent writers.

For a nondegenerate triangle, choose the in-circle function according to
the sign the caller needs. Both return zero for a point on the circle.

| Function | Interior, counterclockwise | Interior, clockwise | Exterior |
| --- | --- | --- | --- |
| `native_cpp.incircle` (raw determinant) | Positive | Negative | Opposite of the interior sign |
| `triangulation.incircle` (winding normalized) | Positive | Positive | Negative |

The native wrapper restores the raw sign after adaptive evaluation. This
keeps its compiled and Python paths consistent when the input order changes.

Batch orientation uses the scalar orientation uncertainty bound. The public
wrapper evaluates uncertain rows with the same adaptive Python predicate,
including when an older extension supplies the initial estimates. The C++
batch kernel also resolves uncertain signs with the triangulation predicate
within the supported coordinate range.

The orientation and adjacency bindings release the GIL for computation and
restore it to check signals. A pending Python exception takes precedence over
C++ translation. Invalid adjacency raises `ValueError` and missing orientation
points raise `IndexError`. Allocation and size failures are translated at
these entry points. Existing surface and quality kernels retain their own
interruption protocols and callback positions. They operate on validated,
private scratch data that the binding must discard on refusal or interruption.
The low-level helpers assume validated input and are not public mesh builders.

## Build and verification

Setuptools remains the extension build route. Its include path and header
dependencies cover the core. The source distribution includes the headers,
CMake configuration and standalone tests. Keeping them under `src` also
preserves existing source-only build exports. The CMake interface target
`ANYmesher::core` requires C++17. Both build paths must preserve the strict
floating-point options required by the exact arithmetic probe.

When compilation and testing are permitted, use a fresh build directory.
The standalone tests need no Python installation.

```powershell
cmake -S src/cpp -B build/core -DANYMESHER_CORE_TESTS=ON
cmake --build build/core --config Release --parallel 1
ctest --test-dir build/core -C Release --output-on-failure
```

For extension verification, follow [the repository testing procedure](TESTING.md).
Use fresh required-native and disabled-native builds separately. Check the
loaded module path and capabilities before testing. Cover the direct raw
buffers in `tests/test_native_core_boundary.py`, the public path in
`tests/test_native_cpp_boundary.py`, exact arithmetic, finite-hull mutation,
T3 snapshots, cancellation, validation, recombination, quality, and source
distribution and installed-wheel tests. Preserve the frozen evidence and
existing release gates. Static review does not establish numerical equivalence,
performance or release readiness.


## Resuming the C++ migration

Development paused after the first mapped kernels and projection-worker
integration. The reviewed source is in ANYmesher commit
`ab95c0981803d654ad679acff03e8e6595c4fff7`, including the projection work
in `95493542888f4cf603bb382163defc6c994afd15`. The corresponding dependencies
were ANYgeometry `985ccb8ed8f40c9e4042539d0c9f94da3cf847d5` and ANYfem
`3cd1fbb5647532a87a2ce0ebe0ce90eb917c5494`. A fresh clone and clean builds
suffice. Keep local binaries and build directories out of the source tree.

1. Use the revisions above to reproduce the baseline, or compare them with
   current main before extending the code. Follow the build steps above.
   Set `ANYMESHER_REQUIRE_NATIVE=1` for the native build and
   `ANYMESHER_DISABLE_NATIVE=1` in a separate environment for the Python
   control. Verify the imported paths and `anygeometry.backend_info()`.
2. Recheck the mapped tests above and the projection cases in
   `test_projection_runtime.py`, `test_quad_projection_batches.py`,
   `test_repair_projection_batches.py` and `test_s3_projection_batches.py`.
   Keep the existing refusal, cancellation and ordering checks.
3. Before changing defaults, compare `mapped_kernel="python"` and
   `mapped_kernel="native"` on the same representative Q4 and Q8 inputs.
   Hold geometry backend, projection workers and thread counts fixed.
   Verify coordinates, IDs, connectivity, quality and refusals before timing.

The original Windows CPython 3.14.2 verification passed standalone CTest
1/1, fresh build and wheel checks, and 2,765 selected pytest executions
with 509 skips across configurations. These counts include overlapping
selections. The [tripod comparison](TRIPOD_PROJECTION_BATCHES.md#four-configuration-tripod-check)
kept the mapped kernel at its Python default. Performance of the opt-in
C++ mapped path remains an open question. Release qualification is separate.
