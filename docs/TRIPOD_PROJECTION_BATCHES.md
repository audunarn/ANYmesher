# Parallel cylinder projections in the quad-first route

The default remains serial. In a process that can create workers, set `ANYMESHER_PROJECTION_WORKERS` to an integer from 2 through 8 to request projection workers. On the standard build, protect the Python entry point with `if __name__ == "__main__"` when spawning processes.

The GIL-enabled route uses the existing contained spawn pool. A free-threaded CPython with its GIL disabled uses threads. Each worker reconstructs an independent model from a public ANYgeometry document and checks the exact round trip. Jobs keep all requests for a face together. Each phase closes its pool before the next one. Counts are upper bounds and depend on eligible faces.

## Scope and safety

Three phases may precompute answers. The parent still owns the decisions, including chart projection checks, triangulation, repair trials, physical normals and S3 qualification.

| Phase | Work sent to workers | Eligibility floor |
| --- | --- | --- |
| Seeding | Original rim batches on eligible cylindrical faces | 1,536 points and eight eligible faces |
| Repair | Initial single-row projections of eligible quad corners, only when the whole-face screen does not serve the repair (customised owner or context) | 4,096 positions and two eligible faces |
| S3 | Scalar centroid projections for ordinary cylinders in the full owner pass, except full-turn cylinders with one boundary loop (ANYgeometry answers those faster than a worker starts) | 4,096 positions and two eligible faces |

A phase with more than 400,000 eligible points stays serial. A smaller eligible set still requires the standard geometry model, an eligible geometry backend, supported projection methods and compatible context. Unsupported configurations, custom methods and open geometry edits use the existing owner path. Each reply is consumed at most once, at the original call site. The live owner and query must still match, including the model ID, committed revision, tolerance, face and exact float64 coordinates. The first triangle-only pass and certified UV inputs keep their original routes.

### Cancellation and refusal

The process pool bounds cleanup. Python geometry on a free-threaded build
uses cooperative thread cancellation between batches. Shutdown waits for
any active owner call to finish and has no time limit. The S3 scalar pass
has no per-query cancellation callback. Its pool still checks for worker
failures. Unexpected exceptions while constructing rim requests can surface
during prefetch, before the original serial loop.

### Native ANYgeometry eligibility

The Python geometry backend retains both pool modes. Native geometry can use
the spawn pool on standard GIL-enabled CPython. Free-threaded builds stay
serial for native geometry even if an extension has enabled the GIL. The
current ANYgeometry core targets the stable ABI. Use separate compatible
installations for standard and free-threaded interpreters. An unloadable
geometry extension remains an import error.

For either backend, spawned workers must match the parent's geometry Python
sources and mesher projection sources. With native geometry they must also
match interpreter, ABI, core build and path, binary contents and loaded
entry points. The native proof checks the core's build_info method against
the public backend report and checks the five kernel bindings. ANYgeometry
selects its own backend. Keep installed files stable throughout a run. Job boundaries check
file contents and live bindings. Per-query checks use in-memory bindings
only. Unknown builds, missing evidence or a mismatch decline prefetch.
The worker validates its independent model and keeps the original query
order. A worker that loses its runtime identity refuses the job.

Verify with the projection batch suites and `tests/test_projection_runtime.py`.
On the supported native install, require the two-worker spawn parity test
in `tests/test_s3_projection_batches.py` to run without a skip. It compares
ordered points, UVs and distances with serial owner calls. Also verify the
Python backend separately. The two-worker fixture passed with ANYgeometry
985ccb8e on standard CPython 3.14.2 for Windows. This check covers two
small cylinders. See the [four-configuration check](#four-configuration-tripod-check) for the larger case.

If an ordinary speculative query refuses, the entire speculative set is discarded. The original ordered calls reproduce the authoritative result or refusal. Cancellation, a crashed worker, a pool failure or incomplete cleanup aborts the operation. No worker publishes a mesh.

## Running the tripod check

Use a fresh PowerShell session with the intended ANYfem checkout and verified ANYgeometry and ANYmesher revisions on the Python path. Adjust the free-threaded runtime location. The standard interpreter needs the ANYfem GUI dependencies. The child requires the supported free-threaded ANYgeometry environment. Keep the mesh cap at the test default.

```powershell
$workers = "4"
$env:ANYFEM_THREAD_ROUTE = "1"
$env:ANYFEM_THREAD_COUNT = $workers
$env:ANYGEOMETRY_THREAD_RUNTIME = "C:\Python\anyfem-314t"
$env:ANYMESHER_PROJECTION_WORKERS = $workers
$env:ANYFEM_RUN_TRIPOD_MESH = "1"
$env:QT_QPA_PLATFORM = "offscreen"
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:BLIS_NUM_THREADS = "1"
$env:VECLIB_MAXIMUM_THREADS = "1"
python -m pytest -x -q -s tests/test_tripod_example.py::test_tripod_example_meshes_through_the_gui_route_with_method_recovery_on
```

Start with four workers. The campaign used eight when the preceding one-minute average system CPU load was below 85%. To request eight, set `$workers` to `"8"` before assigning the two worker variables. The load check was part of the benchmark harness. ANYmesher uses the requested count directly. The ANYfem switch controls the planning child independently. Verify that the child result was adopted and that the projection workers ran before drawing conclusions about scaling.

For focused checks, run from the ANYmesher root in a fresh shell with each supported interpreter.

```powershell
python -m pytest -x -q tests/test_quad_projection_batches.py tests/test_repair_projection_batches.py tests/test_s3_projection_batches.py
```

## Tripod measurements on 22 December 2026

The eight-worker profile passed the unchanged 1,000 s cap in **971.4 s**. The direct eight-worker test also passed in **923.5 s**, 76.5 s under the limit. Four workers exceeded the limit by 199.3 s. Every GUI test selected quad-first on the first attempt at size 0.5 with automatic execution policy and default method recovery. Qualified S3 reported `ADMITTED`, with legacy fallback `FORBIDDEN`.

| Run | GUI mesh wall (s) | Planning child (s) | Entire process tree wall (s) | Host CPU median / peak | Test |
| --- | ---: | ---: | ---: | ---: | --- |
| Four, direct | 1,199.3 | 276.28 | 1,224.304 | 54.4% / 99.7% | Cap exceeded |
| Eight, profiled | 971.4 | 267.52 | 989.960 | 49.2% / 98.4% | Pass |
| Eight, direct | 923.5 | 246.67 | 944.452 | 48.3% / 99.0% | Pass |

The GUI mesh timer includes structural preparation. Process wall time includes interpreter startup, the child health check, test setup and shutdown. All runs adopted the free-threaded plan with the same fingerprint. The parent launched the three projection process pools sequentially, after planning. Before the direct eight-worker run started each pool, the one-minute system CPU averages were 32.0%, 31.6% and 35.0% for seeding, repair and S3 respectively.

The direct eight-worker test took 275.8 s (23.0%) less time than the direct four-worker test. Other jobs were running throughout. The size of the reduction can vary with host load. An earlier GUI run on ANYgeometry PR 95 with two planner threads and serial mesher projections took 2,726.4 s. That comparison spans geometry revisions, mesher changes and different worker counts.

### Inside the eight-worker profile

| Stage | Wall (s) | Projection pool within stage (s) | Points from workers |
| --- | ---: | ---: | ---: |
| Structural preparation, including the planner | 295.88 |  |  |
| Setup | 12.94 |  |  |
| Chart qualification | 179.13 |  |  |
| Binding and seeding | 234.98 | 136.87 | 40,880 |
| Repair | 81.05 | 46.43 | 19,142 |
| Qualified S3 | 157.23 | 83.20 | 39,315 |
| Submission, publication and post-processing | 9.50 |  |  |

The stage measurements total 970.69 s before rounding. The outer test measured 971.4 s. Pool times are included in their stage. The parent consumed 59,969 replies covering 99,337 points across 24 successful worker jobs. Combining the replies at their original call sites with the remaining local work reproduced the serial reference's 86,339 calls and 103,185 walk records, including operation counts.

The comparison covered all 17 serialized mesh fields (12,865,695 bytes). Each new source project receives a fresh UUID. All 29 differing bytes were within `qualified_s3.authority_model.source_model_id`. The source and authority identities and revisions were verified against the live models before substituting the reference UUID in the comparison only. The remaining bytes matched exactly. Production retains the original live identifiers.

### Revisions and runtime

| Source | Tested version |
| --- | --- |
| ANYmesher | Source and test tree `a8c67274d6db12dd86973fde41ad31f0645edb61` based on `b8aaee7` |
| ANYgeometry | Source and test tree `c8f05beddf35a9558f7645d50258456bbca27861` based on `0bb7d24` |
| ANYfem | Main `a63e4f23b5f4ff30815b79e94617f5a45c92311b` |
| Parent | Windows, CPython 3.14.2, NumPy 2.4.6, Python geometry backend, BLAS 1 |
| Planner | CPython 3.14.10t with the GIL disabled, exact route with `ring_split` |

The harness enabled the planning child through `anyfem.thread_route.configure` and verified adoption. The shell settings above request the same route and count. The ANYmesher dependency pin is unchanged. Use the matching geometry revision for this combination.

## Isolated phase checks on the original projection patch

Before PRs 49 and 50, the same projection patch on mesher main `793e946` and the paired geometry on `98bfe1a` were tested with recorded requests from the GUI route. Each configuration ran once in a fresh process. The timed region includes pool startup, transfer, validation, owner consumption and shutdown. Constructing the model, charts and test inputs was outside that region. These samples measure different subsets of the job and should not be added to the GUI timings.

| Operation | Faces | Positions | Serial (s) | 4 processes (s) | 8 processes (s) | Time saved at 8 vs serial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seeding projections | 48 | 4,487 | 79.946 | 35.921 | 31.838 | 60.2% |
| Initial repair rows | 144 | 6,382 | 44.211 | 26.682 | 25.966 | 41.3% |
| S3 owner pass | 96 | 6,671 | 61.241 | 29.875 | 30.045 | 50.9% |

The seeding sample took 48 evenly spaced faces from the original cylinder request order, keeping all 165 batches and their row order. The repair and S3 samples took the first 144 and 96 cylinder face IDs in sorted order. Owner output, individual replies and the original geometry walks matched for every sample. For S3 this included the normal vectors, owner map and trace. Eight processes saved little over four for repair and showed no additional benefit for S3. Host CPU load varied, including 82.9% median for the eight-process S3 check.

Separate free-threaded checks covered the first 24 seed faces (1,974 points, four threads), the same repair sample and the same S3 sample (eight threads). The 15,027 walk records matched. The workers ran in one process with distinct thread IDs, the GIL disabled and BLAS limited to one thread. With the GIL enabled the workers ran in separate processes. Do not compare wall times across these two builds as scaling measurements.

## Validation and remaining failures

The integrated candidate uses geometry main `0bb7d24` plus the cylinder changes and mesher main `b8aaee7` plus this projection change. Standalone and combined checks ran on Windows. Their counts overlap.

* All 499 targeted tests passed with the paired sources on CPython 3.14.2. These covered the new projection tests, adaptive seed screening, triangulation and public mesh callers.
* Of those, 383 projection, seed screening and triangulation tests also passed on CPython 3.14.10t with the GIL disabled, and on standard Python with ANYmesher's unchanged CI geometry revision `65a6b25`.
* The projection checks included discarding incomplete replies, preserving the first refusal, changed inputs, ordered reads and cancellation. Additional process and thread exercises on the original projection patch checked real cancellation, a worker death, recovery after refusal or cancellation and pool cleanup.

### Standard suite on the original projection branch

The complete Windows run started on the projection patch based on `793e946`, with pinned geometry `65a6b25`, before the independent seed and triangulation changes in PRs 49 and 50 landed. It used the default serial projection setting. All 7,941 collected tests finished. All 325 new tests passed. Pytest reported **7,830 passed, 5 failed, 105 skipped and 2 expected failures**. One of those skips was the optional gmsh module at collection. The Windows process took 12,209.600 s.

All five failing IDs reproduced with matching causes on unchanged `793e946`, on PR 49 main `e13eee7`, on PR 50 main `b8aaee7` and on the integrated candidate. The updated combination received the targeted checks above and the full GUI checks. The full repository suite ran once on the original projection patch.

| Failure | Check |
| --- | --- |
| Beam offset on a stiffened cylinder | The base reproduced all three numerical differences, including the same maximum error at the original tolerance. |
| Nonplanar boundary connection | Both versions refused the same missing prepared cell receipts during source transfer. |
| Parallel warm closure | The pinned source export lacked the Windows planning resource helper. Both receipts recorded the same serial fallback reason. A separate pinned export with the matching helper passed this test using eight workers. It exercised the pair and face stages and confirmed worker retirement. |
| Two thin-volume reuse tests | The historical frozen study inputs described in [Testing](TESTING.md) were unavailable. No replacement was generated. |

The observed differences in failure logs were source line offsets in `hybrid.py` and time-dependent receipt fields. The unchanged policy, tolerance and refusal checks stayed in force.


## Four-configuration tripod check

The [recorded revisions](CPP_CORE.md#resuming-the-c-migration) used the
same native ANYmesher wheel with the default Python mapped kernel. The
offscreen ANYfem test above used target size 0.5, method recovery, eight
planner threads, single-threaded BLAS and the original 1,000 s guard.
Change only the projection worker count and the ANYgeometry backend.
Keep the native extension isolated from the free-threaded planner.

| Geometry backend | Serial | Eight projection workers |
| --- | ---: | ---: |
| Python | 753.4 s | 350.0 s |
| Native | 761.1 s | 360.6 s |

Each cell is a single observation on a shared host. Both parallel runs
used eight processes and 1,512 batches. The improvement tracked projection
concurrency. The small backend differences are inconclusive.

All four runs adopted the same plan and produced identical ordered
projection records. All 28 serialized mesh fields agreed after normalizing
two verified per-run geometry UUID references and excluding the elapsed
intersection-application time. No coordinates were rounded. Aspect and
warp warnings remained and the meshes reported `certifiable=false`.
